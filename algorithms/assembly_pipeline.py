"""Exact-grid LEGO assembly of either shard, with independent exported-file audits.

The sealed voxel dataset is read-only. Failure drafts never become successes.
No force solver, generated geometry repair, recoloring, or virtual ground union.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = HERE.parent / "voxel_B_20261010"
ORIGINAL_TOOLKIT = HERE.parent / "brick_assembly_toolkit"
TOOLKIT_FILES = (
    "optimized_geometry.py",
    "brick_catalog.py",
    "voxel_io.py",
    "interlocking.py",
    "voxel_assembly.py",
)
SNAPSHOT = HERE / "toolkit_snapshot"
sys.path.insert(0, str(SNAPSHOT if SNAPSHOT.exists() else ORIGINAL_TOOLKIT))
from optimized_geometry import GeometryConfig, GeometryState, Placement
from voxel_io import VoxelModel
from voxel_assembly import assemble, candidate_tiles, to_ldr
from interlocking import layout_metrics
from brick_catalog import EXTENDED_PARTS, dimensions_for_library

VERSION = "exact_grid_assembly_v3"
_DATASET = None
_RUN = None
_POLICY = None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def manifest_jobs(manifest):
    """Read either original shard layout without rewriting sealed manifests."""
    jobs = []
    seen = set()
    for row in manifest["models"]:
        relative = row.get("modelPath")
        if not relative:
            relative = str(Path(row["modelJsonPath"]).parent).replace("\\", "/")
        relative = relative.replace("\\", "/")
        if ":" in relative or relative.startswith("/") or ".." in relative.split("/"):
            raise ValueError("unsafe_model_path")
        if row["modelId"] in seen:
            raise ValueError("duplicate_manifest_model_id")
        seen.add(row["modelId"])
        jobs.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "modelId",
                        "category",
                        "modelSeed",
                        "exactOccupancyHash",
                        "canonicalGeometryHash",
                    )
                },
                "modelPath": relative,
            }
        )
    return jobs


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def exact_hash(cells):
    return sha(";".join(",".join(map(str, p)) for p in sorted(cells)).encode("utf8"))


def dataset_model(value):
    """Explicit Y-up -> Z-up and RGB triplet adapter; reject rather than clean."""
    cells = {}
    original = {}
    for voxel in value["voxels"]:
        p = tuple(voxel[k] for k in ("x", "y", "z"))
        rgb = voxel["color"]
        if any(type(v) is not int or not 0 <= v < 48 for v in p):
            raise ValueError("non_integer_or_out_of_bounds_coordinate")
        if (
            not isinstance(rgb, list)
            or len(rgb) != 3
            or any(type(v) is not int or not 0 <= v <= 255 for v in rgb)
        ):
            raise ValueError("invalid_rgb_triplet")
        if p in original:
            raise ValueError("duplicate_source_coordinate")
        color = (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]
        original[p] = color
        cells[(p[0], p[2], p[1])] = color
    if not cells or min(p[2] for p in cells) != 0:
        raise ValueError("missing_ground_contact")
    if value.get("actualVoxelCount", len(cells)) != len(cells):
        raise ValueError("source_count_mismatch")
    return VoxelModel(
        cells,
        {
            "source_up_axis": "y",
            "internal_up_axis": "z",
            "axis_transform": "[x,y,z] -> [x,z,y]",
            "origin_shift_xyz": [0, 0, 0],
            "source_model_id": value.get("modelId"),
        },
    ), original


def feasibility(model, cfg):
    """Necessary conditions, independent of the bounded tiling search.

    This graph OVER-approximates possible brick connections. Horizontal edges
    exist only within same-color potential bricks; vertical studs may mix color.
    A disconnected graph certifies impossibility only for this rectangular,
    single-height, monochrome brick library with vertical stud connections.
    """
    cells = model.cells
    remaining = set(cells)
    groups = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        stack = [start]
        size = 0
        while stack:
            p = stack.pop()
            size += 1
            for dx, dy, dz in (
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ):
                q = (p[0] + dx, p[1] + dy, p[2] + dz)
                if q in remaining and (dz or cells[p] == cells[q]):
                    remaining.remove(q)
                    stack.append(q)
        groups.append({"voxelCount": size, "witnessInternalXYZ": list(start)})
    result = {
        "necessaryConnectionGraphComponents": len(groups),
        "componentWitnesses": groups,
        "unsupportedVoxelWitnesses": [],
        "scope": "selected monochrome rectangular unit-height stud library and bottom-up policy",
    }
    if len(groups) != 1:
        result.update(passed=False, reason="disconnected_possible_stud_graph")
        return result
    # With previous layers completely covered, every target cell must admit
    # SOME supported same-color rectangle. Search choices cannot improve this.
    for p in sorted(cells):
        x, y, z = p
        if z == 0 or (x, y, z - 1) in cells:
            continue
        possible = False
        for h, w in cfg.dimensions:
            if possible:
                break
            for dx in range(h):
                if possible:
                    break
                for dy in range(w):
                    b = Placement(h, w, x - dx, y - dy, z)
                    footprint = tuple(b.cells())
                    if not all(q in cells and cells[q] == cells[p] for q in footprint):
                        continue
                    supports = [
                        (q[0], q[1]) for q in footprint if (q[0], q[1], z - 1) in cells
                    ]
                    if (
                        not supports
                        or len(supports) / (h * w) < cfg.min_support_fraction
                    ):
                        continue
                    if cfg.max_cantilever_distance is not None:
                        distance = max(
                            min(abs(q[0] - a) + abs(q[1] - b) for a, b in supports)
                            for q in footprint
                        )
                        if distance > cfg.max_cantilever_distance:
                            continue
                    possible = True
                    break
        if not possible:
            result["unsupportedVoxelWitnesses"].append(list(p))
            # A single witness proves the necessary condition fails.
            break
    result.update(
        passed=not result["unsupportedVoxelWitnesses"],
        reason="necessary_conditions_passed"
        if not result["unsupportedVoxelWitnesses"]
        else "no_supported_same_color_brick_for_voxel",
    )
    return result


def independent_audit(raw_bricks, target, policy):
    """Reconstruct cells and a separate DSU, without GeometryState or flags."""
    issues = []
    occupied = {}
    parent = []
    ground = []
    support_fractions = []
    distances = []
    last_z = 0
    dimensions = set(dimensions_for_library(policy["brick_library"]))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, b in enumerate(raw_bricks):
        keys = ("h", "w", "x", "y", "z", "color")
        if any(type(b.get(k)) is not int for k in keys):
            issues.append(f"brick_{i}:invalid_integer_fields")
            continue
        h, w, x, y, z, c = (b[k] for k in keys)
        if (h, w) not in dimensions or not 0 <= c <= 0xFFFFFF:
            issues.append(f"brick_{i}:invalid_library_or_color")
            continue
        if not (
            0 <= x <= policy["world_dim"] - h
            and 0 <= y <= policy["world_dim"] - w
            and 0 <= z < policy["world_dim"]
        ):
            issues.append(f"brick_{i}:out_of_bounds")
            continue
        positions = [(a, b, z) for a in range(x, x + h) for b in range(y, y + w)]
        if any(p in occupied for p in positions):
            issues.append(f"brick_{i}:collision")
            continue
        if z < last_z or z > last_z + 1:
            issues.append(f"brick_{i}:layer_order_or_jump")
        last_z = z
        lower = [(p[0], p[1]) for p in positions if (p[0], p[1], z - 1) in occupied]
        fraction = len(lower) / (h * w) if z else 1.0
        distance = (
            max(min(abs(p[0] - a) + abs(p[1] - b) for a, b in lower) for p in positions)
            if lower
            else (0 if z == 0 else None)
        )
        support_fractions.append(fraction)
        distances.append(distance)
        if z and (not lower or fraction < policy["min_support_fraction"]):
            issues.append(f"brick_{i}:lower_support")
        if (
            z
            and policy["max_cantilever_distance"] is not None
            and (distance is None or distance > policy["max_cantilever_distance"])
        ):
            issues.append(f"brick_{i}:cantilever")
        index = len(parent)
        parent.append(index)
        ground.append(z == 0)
        contacts = {
            occupied[q][0]
            for p in positions
            for q in ((p[0], p[1], z - 1), (p[0], p[1], z + 1))
            if q in occupied
        }
        for j in contacts:
            parent[find(j)] = find(index)
        if len({find(j) for j in range(len(parent))}) > policy["max_components"]:
            issues.append(f"brick_{i}:prefix_component_budget")
        for p in positions:
            occupied[p] = (index, c)
    output = {p: v[1] for p, v in occupied.items()}
    missing = set(target) - set(output)
    added = set(output) - set(target)
    recolored = [p for p in set(output) & set(target) if output[p] != target[p]]
    roots = {find(j) for j in range(len(parent))}
    grounded_roots = {find(j) for j in range(len(parent)) if ground[j]}
    if len(roots) != 1:
        issues.append("multiple_or_zero_stud_components")
    if not roots or roots != grounded_roots:
        issues.append("not_ground_reachable")
    if missing or added or recolored:
        issues.append("shape_or_color_mismatch")
    # Source coordinates are Y-up, independent of the toolkit's input hash.
    source_cells = {(x, z, y): c for (x, y, z), c in target.items()}
    output_cells = {(x, z, y): c for (x, y, z), c in output.items()}
    return {
        "passed": not issues,
        "issues": issues,
        "brickCount": len(raw_bricks),
        "studComponentCount": len(roots),
        "groundReachable": bool(roots) and roots == grounded_roots,
        "inputVoxelCount": len(target),
        "outputVoxelCount": len(output),
        "missingVoxelCount": len(missing),
        "addedVoxelCount": len(added),
        "recoloredVoxelCount": len(recolored),
        "exactCoverage": not missing and not added,
        "colorPreserved": not recolored,
        "minimumPrefixSupportFraction": min(support_fractions, default=0),
        "maximumCantileverDistance": max(
            (d for d in distances if d is not None), default=0
        ),
        "sourceExactOccupancyHash": exact_hash(source_cells),
        "assembledExactOccupancyHash": exact_hash(output_cells),
        "staticVerified": None,
        "fullPhysics": False,
        "semanticVerified": False,
    }


def parse_ldr(text):
    reverse = {part: dims for dims, part in EXTENDED_PARTS.items()}
    out = []
    for line in text.splitlines():
        fields = line.split()
        if not fields or fields[0] == "0":
            continue
        if len(fields) != 15 or fields[0] != "1" or fields[-1] not in reverse:
            raise ValueError("unsupported_or_malformed_ldr_record")
        if len(fields[1]) != 9 or not fields[1].startswith("0x2"):
            raise ValueError("expected_direct_rgb_ldr_color")
        c = int(fields[1][3:], 16)
        matrix = tuple(float(v) for v in fields[5:14])
        small, large = reverse[fields[-1]]
        if matrix == (0, 0, 1, 0, 1, 0, -1, 0, 0):
            h, w = small, large
        elif matrix == (-1, 0, 0, 0, 1, 0, 0, 0, -1):
            h, w = large, small
        else:
            raise ValueError("unexpected_ldr_orientation")
        coords = (
            float(fields[2]) / 20 - h / 2,
            float(fields[4]) / 20 - w / 2,
            -float(fields[3]) / 24,
        )
        if any(not v.is_integer() for v in coords):
            raise ValueError("off_grid_ldr_translation")
        out.append(
            dict(
                h=h, w=w, x=int(coords[0]), y=int(coords[1]), z=int(coords[2]), color=c
            )
        )
    return out


def exported_audit(folder, source, policy):
    """Actual disk readback of assembly JSON, TXT, LDR, and original voxels."""
    value = json.loads((Path(folder) / "assembly.json").read_text(encoding="utf8"))
    raw = value["bricks"]
    suffix = "" if value["status"] == "success" else ".draft"
    txt = [
        Placement.parse(line)
        for line in (Path(folder) / f"model{suffix}.txt")
        .read_text(encoding="utf8")
        .splitlines()
        if line.strip()
    ]
    ldr = parse_ldr((Path(folder) / f"model{suffix}.ldr").read_text(encoding="utf8"))
    geometry_keys = ("h", "w", "x", "y", "z")
    json_geometry = [tuple(b[k] for k in geometry_keys) for b in raw]
    txt_equal = [
        tuple(getattr(b, k) for k in geometry_keys) for b in txt
    ] == json_geometry
    ldr_equal = ldr == raw
    model, original = dataset_model(source)
    result = independent_audit(raw, model.cells, policy)
    result.update(
        txtReadbackMatches=txt_equal,
        ldrReadbackMatches=ldr_equal,
        sourceModelId=source["modelId"],
        sourceCanonicalGeometryHash=source.get("canonicalGeometryHash"),
        canonicalPreservedByExactCoordinateEquality=result["exactCoverage"],
        readbackPerformed=True,
    )
    if not txt_equal or not ldr_equal:
        result["passed"] = False
        result["issues"].append("export_readback_mismatch")
    return result


def greedy(model, cfg, seed, max_seconds=3):
    """One exact candidate path; every brick uses existing checked placement."""
    state = GeometryState(cfg)
    remaining = set(model.cells)
    rng = random.Random(seed)
    stats = Counter()
    deadline = time.monotonic() + max_seconds
    while remaining:
        if time.monotonic() >= deadline:
            stats["time_budget"] += 1
            break
        choices = candidate_tiles(state, remaining, model.cells, rng, 6, stats)
        if not choices:
            break
        _, brick, cells = choices[0]
        state.add(brick)
        remaining.difference_update(cells)
    raw = [{**asdict(b), "color": model.cells[(b.x, b.y, b.z)]} for b in state.bricks]
    return raw, {
        "candidateStats": dict(stats),
        "layoutQuality": layout_metrics(state),
        "remainingVoxels": len(remaining),
    }
