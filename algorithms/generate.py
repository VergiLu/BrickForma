"""Generate one Y-up RGB voxel input for the conversion pipeline."""

import argparse, json
from pathlib import Path
from geometry import CATEGORIES, COLORS, plan, build
from checks import canonical


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("category", choices=CATEGORIES)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--family", type=int, choices=range(1, 41), default=1)
    p.add_argument("--instance", type=int, default=1)
    p.add_argument("--scale", type=float, default=1)
    args = p.parse_args()
    spec = plan(args.category, args.family, args.instance)
    coords, labels, parts, colors, expected = build(spec, args.scale)
    if expected["samplingBoundaryTouched"]:
        p.error("Shape clipped. Try a smaller scale")
    voxels = [
        dict(x=int(x), y=int(y), z=int(z), color=COLORS[colors[parts[k]]])
        for (x, y, z), k in zip(coords, labels)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(voxels=voxels, canonical=canonical(coords)), f)


if __name__ == "__main__":
    main()
