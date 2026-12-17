"""Prompt format, parsing, occupancy checks and LDraw export."""

import json, re
from pathlib import Path
import assembly_pipeline as assembly

REVISION = "92d1c595f5fe076971cc2633d6844f097a84eef3"
REPOSITORY = "Kyle308666/BrickGPT-Qwen3-1.7B-BrickMore-48"
DIMS = (
    (2, 4),
    (4, 2),
    (2, 6),
    (6, 2),
    (1, 2),
    (2, 1),
    (1, 4),
    (4, 1),
    (1, 6),
    (6, 1),
    (1, 8),
    (8, 1),
    (1, 1),
    (2, 2),
    (1, 3),
    (3, 1),
    (2, 3),
    (3, 2),
    (2, 8),
    (8, 2),
)
PATTERN = re.compile(r"(\d+)x(\d+)\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def instruction(caption):
    return (
        "Create a LEGO model of the input. Format your response as a list of bricks: "
        "<brick dimensions> <brick position>, where the brick position is (x,y,z).\n"
        "Allowed brick dimensions are " + ", ".join(f"{h}x{w}" for h, w in DIMS) + ".\n"
        "All bricks are 1 unit tall.\n"
        "The world is a 48x48x48 grid. All brick cells must have coordinates from 0 to 47.\n\n"
        "### Input:\n" + caption
    )


def footprint(b):
    return {
        (x, y, b["z"])
        for x in range(b["x"], b["x"] + b["h"])
        for y in range(b["y"], b["y"] + b["w"])
    }


def audit(bricks):
    owner = {}
    parent = list(range(len(bricks)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    overlaps = 0
    out_of_bounds = 0
    unsupported = []
    for i, b in enumerate(bricks):
        if (b["h"], b["w"]) not in DIMS or not (
            0 <= b["x"] <= 48 - b["h"]
            and 0 <= b["y"] <= 48 - b["w"]
            and 0 <= b["z"] < 48
        ):
            out_of_bounds += 1
            continue
        for p in footprint(b):
            if p in owner:
                overlaps += 1
            owner[p] = i
    for (x, y, z), i in owner.items():
        j = owner.get((x, y, z + 1))
        if j is not None:
            parent[find(i)] = find(j)
    for i, b in enumerate(bricks):
        if b["z"] and not any((x, y, z - 1) in owner for x, y, z in footprint(b)):
            unsupported.append(i)
    labels = {p: find(i) for p, i in owner.items()}
    unseen = set(owner)
    voxel_components = 0
    while unseen:
        voxel_components += 1
        stack = [unseen.pop()]
        while stack:
            x, y, z = stack.pop()
            for p in (
                (x - 1, y, z),
                (x + 1, y, z),
                (x, y - 1, z),
                (x, y + 1, z),
                (x, y, z - 1),
                (x, y, z + 1),
            ):
                if p in unseen:
                    unseen.remove(p)
                    stack.append(p)
    components = len(set(labels.values()))
    return dict(
        brick_count=len(bricks),
        occupied_voxels=len(owner),
        overlap_voxels=overlaps,
        out_of_bounds_bricks=out_of_bounds,
        voxel_components=voxel_components,
        stud_components=components,
        unsupported_from_below=len(unsupported),
        geometry_valid=bool(bricks)
        and not overlaps
        and not out_of_bounds
        and voxel_components == 1,
        single_stud_component=bool(bricks)
        and not overlaps
        and not out_of_bounds
        and components == 1,
        physical_stability_tested=False,
    ), labels


def parse(text):
    bricks, errors = [], []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line in ("<think>", "</think>"):
            continue
        m = PATTERN.fullmatch(line)
        if not m:
            errors.append(f"Line {number}: malformed record: {line[:120]}")
            continue
        a, b, x, y, z = map(int, m.groups())
        if (a, b) not in DIMS:
            errors.append(f"Line {number}: unsupported footprint")
            continue
        # Same documented YX convention as the previous 630-model review pipeline.
        bricks.append(dict(h=b, w=a, x=x, y=y, z=z))
    report, _ = audit(bricks)
    report.update(
        format_errors=errors,
        raw_dimension_order="yx",
        dimension_convention_source="existing 630-model pipeline; training converter not verified",
    )
    report["geometry_valid"] &= not errors
    return bricks, report


def export(folder, name, bricks):
    folder = Path(folder)
    cells = {p: 0xE8B42B for b in bricks for p in footprint(b)}
    dump(
        folder / (name + ".json"),
        {"bricks": bricks, "up_axis": "z", "dimension_order": "xy"},
    )
    (folder / (name + ".txt")).write_text(
        "".join(f"{b['h']}x{b['w']} ({b['x']},{b['y']},{b['z']})\n" for b in bricks),
        encoding="utf-8",
    )
    (folder / (name + ".ldr")).write_text(
        assembly.to_ldr({"status": name, "bricks": bricks}, cells), encoding="utf-8"
    )
    back = assembly.parse_ldr((folder / (name + ".ldr")).read_text(encoding="utf-8"))
    expected = [tuple(b[k] for k in ("h", "w", "x", "y", "z")) for b in bricks]
    actual = [tuple(b[k] for k in ("h", "w", "x", "y", "z")) for b in back]
    if actual != expected:
        raise RuntimeError("LDR round-trip mismatch")
