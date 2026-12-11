"""Static gravity screening for final BrickForma layouts.

This is the contact-equilibrium LP of `Train/algorithms/voxel_assembly_q3/gravity_audit.py`
with one deliberate change: the generation-order geometry gate (`independent_audit`)
is replaced by an order-free geometry precheck.  The gate enforces a 10% lower-support
fraction and a cantilever distance for bricks in generation order; a finished layout
can satisfy static equilibrium through stud tension even when some placements violate
those generation-time heuristics, so applying the gate would answer a different
question (and would reject most refined layouts before the LP is ever built).

All physical assumptions, contact construction, and the compression-only /
bounded-clutch LP are unchanged from the audited implementation.
"""
import json
import math
import sys
from pathlib import Path

Q3 = Path(__file__).resolve().parents[3] / 'Train/algorithms/voxel_assembly_q3'
sys.path.insert(0, str(Q3))

import numpy as np
import scipy
from scipy.optimize import linprog as scipy_linprog
from scipy.sparse import coo_matrix, hstack

import gravity_audit as g
import joint_cover as j


def geometry_precheck(bricks, target):
    """Order-free version of the checks that matter for the LP: exact cover,
    no overlaps, one stud component, in bounds."""
    occupied = {}
    for i, b in enumerate(bricks):
        cells = [(b['x'] + dx, b['y'] + dy, b['z'])
                 for dx in range(b['h']) for dy in range(b['w'])]
        if any(p in occupied for p in cells):
            return False, f'brick_{i}:collision'
        for p in cells:
            occupied[p] = i
    if set(occupied) != set(target):
        return False, 'coverage_mismatch'
    labels = j.q.brick_component_labels(bricks)
    if len(set(labels.values())) != 1:
        return False, 'multiple_stud_components'
    return True, 'ok'


def audit_static(bricks, target, seconds=8):
    def linprog(*args, **kwargs):
        import warnings
        kwargs['options'] = {**kwargs.get('options', {}), 'threads': 1}
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Unrecognized options detected.*threads.*')
            return scipy_linprog(*args, **kwargs)

    base = {'auditorVersion': g.VERSION + '+order_free_gate',
            'assumptions': g.ASSUMPTIONS.copy(),
            'fullPhysics': False, 'staticVerified': None, 'calibratedPhysicalVerified': None,
            'gravityEquilibriumPassed': False, 'solver': 'scipy.optimize.linprog/HiGHS',
            'scipyVersion': scipy.__version__}
    ok, reason = geometry_precheck(bricks, target)
    if not ok:
        return dict(base, status='not_evaluated_geometry_failed', geometryReason=reason)

    masses = [b['h'] * b['w'] for b in bricks]
    total = sum(masses)
    center = [sum(m * (b['x'] + b['h'] / 2) for b, m in zip(bricks, masses)) / total,
              sum(m * (b['y'] + b['w'] / 2) for b, m in zip(bricks, masses)) / total,
              sum(m * (b['z'] + .5) for b, m in zip(bricks, masses)) / total]
    ground = [(x, y) for b in bricks if b['z'] == 0
              for x in (b['x'] + .05, b['x'] + b['h'] - .05)
              for y in (b['y'] + .05, b['y'] + b['w'] - .05)]
    polygon = g.hull(ground)
    margin = min(((bb[0] - aa[0]) * (center[1] - aa[1]) - (bb[1] - aa[1]) * (center[0] - aa[0]))
                 / math.hypot(bb[0] - aa[0], bb[1] - aa[1])
                 for aa, bb in zip(polygon, polygon[1:] + polygon[:1])) if len(polygon) > 2 else -math.inf
    base.update(centerOfMassInternalStudBrick=center,
                groundSupportPolygonStuds=[list(p) for p in polygon],
                groundTippingMarginMeters=margin * .008,
                gravityOnlyTippingAngleDegrees=math.degrees(math.atan2(max(0, margin) * .008, center[2] * .0096)),
                assumedMassKilograms=total * .001)
    if margin <= 1e-7:
        return dict(base, status='global_tipping_or_zero_margin',
                    minimumRequiredClutchNewtonsPerStud=None)

    contacts, groups = g.expected_contacts(bricks)
    ri, ci, values = [], [], []
    for column, (lower, upper, x, y) in enumerate(contacts):
        for index, sign in ((upper, 1), (lower, -1)):
            if index is None:
                continue
            b = bricks[index]
            for axis, v in enumerate((sign, sign * (x - b['x'] - b['h'] / 2), sign * (y - b['y'] - b['w'] / 2))):
                if v:
                    ri.append(3 * index + axis); ci.append(column); values.append(v)
    matrix = coo_matrix((values, (ri, ci)), shape=(3 * len(bricks), len(contacts))).tocsc()
    rhs = np.zeros(3 * len(bricks)); rhs[::3] = masses
    solved = linprog(np.zeros(len(contacts)), A_eq=matrix, b_eq=rhs,
                     bounds=(0, None), method='highs', options={'time_limit': seconds})
    base.update(compressionSolverStatus=int(solved.status), contactPointCount=len(contacts))
    if solved.success:
        forces = solved.x.tolist()
        residual = g.witness_residual(bricks, contacts, forces, masses)
        verified = residual <= 1e-6 and min(forces, default=0) >= -1e-7
        return dict(base, status='gravity_equilibrium_passed' if verified else 'solver_witness_rejected',
                    gravityEquilibriumPassed=verified,
                    minimumRequiredClutchNewtonsPerStud=0 if verified else None,
                    maximumBalanceResidualUnitWeights=residual,
                    equilibriumWitness={'contacts': [list(c) for c in contacts],
                                        'signedForcesUnitWeights': forces})
    if solved.status != 2:
        return dict(base, status='physics_solver_inconclusive',
                    minimumRequiredClutchNewtonsPerStud=None)

    internal = 4 * len(groups)
    negative = matrix[:, :internal]
    eq = hstack((matrix, -negative, coo_matrix((matrix.shape[0], 1)))).tocsc()
    r, c, v = [], [], []
    for k, group in enumerate(groups):
        for index in group:
            r.append(k); c.append(len(contacts) + index); v.append(1)
        r.append(k); c.append(len(contacts) + internal); v.append(-1)
    ub = coo_matrix((v, (r, c)), shape=(len(groups), len(contacts) + internal + 1)).tocsc()
    objective = np.zeros(eq.shape[1]); objective[-1] = 1
    tensile = linprog(objective, A_eq=eq, b_eq=rhs, A_ub=ub, b_ub=np.zeros(len(groups)),
                      bounds=(0, None), method='highs', options={'time_limit': seconds})
    base['tensionSolverStatus'] = int(tensile.status)
    if not tensile.success:
        return dict(base, status='clutch_requirement_inconclusive',
                    minimumRequiredClutchNewtonsPerStud=None)
    signed = tensile.x[:len(contacts)].copy()
    signed[:internal] -= tensile.x[len(contacts):len(contacts) + internal]
    residual = g.witness_residual(bricks, contacts, signed, masses)
    required = tensile.x[-1] * .001 * 9.80665
    return dict(base, status='requires_uncalibrated_clutch' if residual <= 1e-6 else 'solver_witness_rejected',
                minimumRequiredClutchNewtonsPerStud=float(required) if residual <= 1e-6 else None,
                maximumBalanceResidualUnitWeights=residual,
                equilibriumWitness={'contacts': [list(c) for c in contacts],
                                    'signedForcesUnitWeights': signed.tolist()})


def load_layout(record_root, row):
    folder = record_root / row['source_folder']
    data = json.loads((folder / 'refined.json').read_text(encoding='utf-8'))
    bricks = [{'h': b['h'], 'w': b['w'], 'x': b['x'], 'y': b['y'], 'z': b['z'], 'color': 0}
              for b in data['bricks']]
    target = {(b['x'] + i, b['y'] + j, b['z']): 0
              for b in bricks for i in range(b['h']) for j in range(b['w'])}
    return bricks, target
