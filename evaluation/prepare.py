"""Build a file-order evaluation manifest from local LDraw exports."""

import argparse, json, os, re, time
from pathlib import Path
from common import ROOT, dump, sha, write_rows
from assemblies import parse_ldr


def ensure_render_parts(assembly):
    """Build only new part meshes from the same official inset archive as the bundled meshes."""
    import numpy as np
    import meshlib.mrmeshpy as mm
    import meshlib.mrmeshnumpy as mn

    for stem in sorted({part["part_stem"] for part in assembly["instances"]}):
        collider = ROOT / "Assets/inset" / (stem + ".ply")
        target = ROOT / "Assets/render_meshes" / (stem + ".npz")
        if not collider.is_file():
            raise ValueError(f"Missing official collider for {stem}")
        if target.is_file():
            continue
        mesh = mm.loadMesh(str(collider))
        vertices = mn.getNumpyVerts(mesh).astype(np.float32, copy=True)
        faces = mn.getNumpyFaces(mesh.topology).astype(np.int32, copy=True)
        vertices[:, 2] *= -1
        temp = target.with_name(f"{target.stem}.{time.time_ns()}.tmp.npz")
        np.savez_compressed(temp, vertices=vertices, faces=faces)
        temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    os.environ["BRICKNET_DATA"] = str(ROOT / "Assets")
    from bricknet.data import load_catalog

    catalog = load_catalog()
    (ROOT / "Assets/render_meshes").mkdir(parents=True, exist_ok=True)
    dump(ROOT / "Assets/catalog.json", dict(catalog.stem_to_id))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    seen = set()
    for line in args.manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row["sample_id"]
        if not re.fullmatch("[A-Za-z0-9_-]+", sid) or sid.lower() in seen:
            raise ValueError(f"Unsafe or duplicate sample ID: {sid}")
        seen.add(sid.lower())
        source = args.manifest.parent / row["ldr"]
        assembly = parse_ldr(source.read_text(encoding="utf-8-sig"), catalog, {})
        ensure_render_parts(assembly)
        path = out / (sid + ".json")
        dump(path, assembly)
        rows.append(
            dict(
                sample_id=sid,
                caption=row["caption"],
                assembly_path=str(path),
                source_sha256=sha(source),
                assembly_sha256=sha(path),
                order_provenance=assembly["order_provenance"],
            )
        )
    if not rows:
        raise ValueError("Empty manifest")
    write_rows(out / "inputs.jsonl", rows)


if __name__ == "__main__":
    main()
