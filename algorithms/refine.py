"""Exact-cover MILP with a flow constraint over vertical stud runs."""

from collections import Counter, defaultdict
import hashlib, json, time, warnings
import bricks as review


def brick_stud_components(bricks):
    """Return components linked by vertical stud contacts."""
    owner = {}
    for i, b in enumerate(bricks):
        for x in range(b["x"], b["x"] + b["h"]):
            for y in range(b["y"], b["y"] + b["w"]):
                owner.setdefault((x, y, b["z"]), i)
    parent = list(range(len(bricks)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (x, y, z), i in owner.items():
        j = owner.get((x, y, z + 1))
        if j is not None and j != i:
            ra, rb = find(i), find(j)
            if ra != rb:
                parent[ra] = rb
    comps = {}
    for i, b in enumerate(bricks):
        comps.setdefault(find(i), []).append(b)
    return comps


def voxel_hash(cells):
    return hashlib.sha256(
        json.dumps(sorted(cells), separators=(",", ":")).encode()
    ).hexdigest()


def normalize(bricks):
    """Match the original union_cells whitelist and 48-cube clipping policy."""
    original, cells = set(), set()
    dropped, clipped = [], []
    for index, brick in enumerate(bricks):
        occupied = review.footprint(brick)
        original.update(occupied)
        if (brick["h"], brick["w"]) not in review.DIMS:
            dropped.append(index)
            continue
        retained = {
            p for p in occupied if all(0 <= coordinate < 48 for coordinate in p)
        }
        cells.update(retained)
        if not retained:
            dropped.append(index)
        elif retained != occupied:
            clipped.append(index)
    return cells, dict(
        original_voxels=len(original),
        target_voxels=len(cells),
        duplicate_cell_occupancies=sum(b["h"] * b["w"] for b in bricks) - len(original),
        dropped_brick_indices=dropped,
        clipped_brick_indices=clipped,
        removed_voxels=len(original - cells),
        added_voxels=len(cells - original),
        original_voxel_sha256=voxel_hash(original),
        target_voxel_sha256=voxel_hash(cells),
    )


def voxel_components(cells):
    unseen = set(cells)
    components = []
    while unseen:
        pending = [unseen.pop()]
        size = 0
        while pending:
            x, y, z = pending.pop()
            size += 1
            for point in (
                (x - 1, y, z),
                (x + 1, y, z),
                (x, y - 1, z),
                (x, y + 1, z),
                (x, y, z - 1),
                (x, y, z + 1),
            ):
                if point in unseen:
                    unseen.remove(point)
                    pending.append(point)
        components.append(size)
    return sorted(components, reverse=True)


def independent_audit(bricks, cells):
    counts = Counter(point for brick in bricks for point in review.footprint(brick))
    actual = set(counts)
    components = len(brick_stud_components(bricks)) if bricks else 0
    report, _ = review.audit(bricks)
    good_dimensions = all((b["h"], b["w"]) in review.DIMS for b in bricks)
    checks = dict(
        exact_coverage=actual == set(cells),
        no_overlaps=all(n == 1 for n in counts.values()),
        allowed_dimensions=good_dimensions,
        in_bounds=report["out_of_bounds_bricks"] == 0,
        one_stud_component=components == 1,
        graph_auditors_agree=components == report["stud_components"],
    )
    return dict(
        passed=bool(bricks) and all(checks.values()),
        checks=checks,
        brick_count=len(bricks),
        voxels=len(actual),
        stud_components=components,
        missing_voxels=len(set(cells) - actual),
        added_voxels=len(actual - set(cells)),
        duplicate_cell_occupancies=sum(n - 1 for n in counts.values()),
        unsupported_from_below=report["unsupported_from_below"],
        target_voxel_sha256=voxel_hash(cells),
        physical_stability_tested=False,
    )


def solve(cells, seconds):
    """Select exact-cover bricks and connect their real vertical runs by flow.

    Consecutive cells in a vertical column are necessarily stud-connected under
    any exact cover. A selected horizontal brick connects the runs it spans.
    A single root supplies one unit to every other run. No floor union occurs.
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    start = time.monotonic()
    labels = {}
    for point in sorted(cells):
        below = (point[0], point[1], point[2] - 1)
        labels[point] = labels[below] if below in labels else len(set(labels.values()))
    run_count = len(set(labels.values()))
    if run_count == 1:
        chosen = [dict(h=1, w=1, x=x, y=y, z=z) for x, y, z in sorted(cells)]
        return chosen, dict(
            method="single_vertical_run", seconds=time.monotonic() - start
        )

    points = sorted(cells)
    point_index = {p: i for i, p in enumerate(points)}
    candidates = []
    cover = defaultdict(list)
    edges = defaultdict(set)
    for x, y, z in points:
        for h, w in review.DIMS:
            footprint = tuple(
                (xx, yy, z) for xx in range(x, x + h) for yy in range(y, y + w)
            )
            if not all(p in cells for p in footprint):
                continue
            if len(footprint) != len(cells) and not any(
                (xx, yy, z + dz) in cells for xx, yy, _ in footprint for dz in (-1, 1)
            ):
                continue
            index = len(candidates)
            candidates.append(dict(h=h, w=w, x=x, y=y, z=z))
            for point in footprint:
                cover[point_index[point]].append(index)
            runs = sorted({labels[p] for p in footprint})
            for other in runs[1:]:
                edges[runs[0], other].add(index)

    n = len(candidates)
    edge_list = sorted(edges)
    variables = n + 2 * len(edge_list)
    info = dict(
        method="exact_cover_single_real_stud_run_flow",
        candidate_count=n,
        run_count=run_count,
        flow_edges=len(edge_list),
        budget_seconds=seconds,
    )
    if len(cover) != len(cells):
        return None, dict(
            info,
            reason="cell_has_no_brick_with_a_real_vertical_contact",
            seconds=time.monotonic() - start,
            certified_infeasible=True,
        )
    root = max(Counter(labels.values()), key=Counter(labels.values()).get)
    row_indices, columns, values, lower, upper = [], [], [], [], []

    def add_row(terms, lo, hi):
        row_index = len(lower)
        for column, value in terms.items():
            row_indices.append(row_index)
            columns.append(column)
            values.append(value)
        lower.append(lo)
        upper.append(hi)

    for i in range(len(cells)):
        add_row({j: 1.0 for j in cover[i]}, 1.0, 1.0)
    balances = [defaultdict(float) for _ in range(run_count)]
    capacity = run_count - 1
    for k, (a, b) in enumerate(edge_list):
        forward, backward = n + 2 * k, n + 2 * k + 1
        terms = {j: -float(capacity) for j in edges[a, b]}
        terms.update({forward: 1.0, backward: 1.0})
        add_row(terms, -np.inf, 0.0)
        balances[a][forward] -= 1.0
        balances[a][backward] += 1.0
        balances[b][forward] += 1.0
        balances[b][backward] -= 1.0
    for i, terms in enumerate(balances):
        demand = -float(capacity) if i == root else 1.0
        add_row(terms, demand, demand)
    remaining = seconds - (time.monotonic() - start)
    if remaining <= 0:
        return None, dict(
            info, reason="matrix_budget_exhausted", seconds=time.monotonic() - start
        )
    matrix = coo_matrix(
        (values, (row_indices, columns)), shape=(len(lower), variables)
    ).tocsc()
    objective = np.zeros(variables)
    objective[:n] = 1.0
    integer = np.zeros(variables)
    integer[:n] = 1.0
    bounds_upper = np.full(variables, float(capacity))
    bounds_upper[:n] = 1.0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        result = milp(
            objective,
            integrality=integer,
            bounds=Bounds(0.0, bounds_upper),
            constraints=LinearConstraint(matrix, np.asarray(lower), np.asarray(upper)),
            options=dict(time_limit=remaining, mip_rel_gap=0.08, threads=1),
        )
    info.update(
        seconds=time.monotonic() - start,
        solver_status=int(result.status),
        solver_message=str(result.message),
        has_incumbent=result.x is not None,
        certified_infeasible=result.status == 2,
    )
    if result.x is None:
        return None, info
    if not np.all(np.abs(result.x[:n] - np.round(result.x[:n])) < 1e-5):
        return None, dict(info, reason="fractional_incumbent")
    chosen = [candidates[i] for i in range(n) if result.x[i] > 0.5]
    chosen.sort(key=lambda b: tuple(b[k] for k in ("z", "x", "y", "h", "w")))
    if not independent_audit(chosen, cells)["passed"]:
        return None, dict(info, reason="independent_audit_rejected")
    return chosen, info
