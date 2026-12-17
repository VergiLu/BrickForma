from pathlib import Path
from paper_common import sha256


def validated_views(row, base):
    paths = [Path(base) / p for p in row["view_paths"]]
    if len(paths) != 8 or len(set(p.resolve() for p in paths)) != 8:
        raise ValueError(
            f"{row['sample_id']}: exactly eight distinct view files required"
        )
    hashes = [sha256(p) for p in paths]
    if row.get("view_sha256") is not None and hashes != row["view_sha256"]:
        raise ValueError(f"{row['sample_id']}: render hash mismatch")
    return paths, hashes
