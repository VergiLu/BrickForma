"""Supplemental MRV exact-cover search; never loosens assembly policies.

Keeps the initial run immutable. Only independently read-back successful
refinements can replace its search-failed entries in the final selection.
"""

from dataclasses import asdict
import time

import assembly_pipeline as a


VERSION = "B_layer_mrv_exact_cover_v1"
_BASE = None
_OUT = None
_DATASET = None
_POLICY = None


def solve(model, cfg, max_seconds=3, max_nodes=10000):
    """Exact-cover each complete layer, branching on the most constrained cell.

    Supported candidate rectangles are precomputed. The same-color source
    footprint and lower studs cannot change during a layer, so bitset coverage
    avoids consuming the only feasible anchor of a narrow unsupported region.
    The first layer solution is retained; this is not complete global search.
    """
    started = time.monotonic()
    deadline = started + max_seconds
    nodes = 0
    state = a.GeometryState(cfg)
    best = state
    stop = "complete"
    for z in sorted({p[2] for p in model.cells}):
        points = sorted(p for p in model.cells if p[2] == z)
        indices = {p: i for i, p in enumerate(points)}
        candidates = []
        by_point = [[] for _ in points]
        for x, y, _ in points:
            for h, w in cfg.dimensions:
                b = a.Placement(h, w, x, y, z)
                cells = tuple(b.cells())
                if not all(
                    p in indices and model.cells[p] == model.cells[(x, y, z)]
                    for p in cells
                ):
                    continue
                # Eligibility ignores only temporary component budget; it is
                # checked again on the actual prefix before each commit.
                supports = [
                    (p[0], p[1]) for p in cells if (p[0], p[1], z - 1) in state.occupied
                ]
                if z and (
                    not supports
                    or len(supports) / len(cells) < cfg.min_support_fraction
                ):
                    continue
                if (
                    z
                    and cfg.max_cantilever_distance is not None
                    and max(
                        min(abs(p[0] - x0) + abs(p[1] - y0) for x0, y0 in supports)
                        for p in cells
                    )
                    > cfg.max_cantilever_distance
                ):
                    continue
                mask = sum(1 << indices[p] for p in cells)
                index = len(candidates)
                candidates.append((mask, b))
                for p in cells:
                    by_point[indices[p]].append(index)
        full = (1 << len(points)) - 1

        def search(current, remaining):
            nonlocal nodes, best, stop
            if len(current.occupied) > len(best.occupied):
                best = current
            if not remaining:
                return current
            nodes += 1
            if nodes > max_nodes or time.monotonic() >= deadline:
                stop = "node_budget" if nodes > max_nodes else "time_budget"
                return None
            smallest = None
            bits = remaining
            while bits:
                bit = bits & -bits
                i = bit.bit_length() - 1
                bits -= bit
                # Geometry/support are precomputed against the fixed preceding
                # layer. Component budget depends on brick partitions and is
                # checked at the actual commit, not in every MRV cell scan.
                live = [
                    j
                    for j in by_point[i]
                    if candidates[j][0] & remaining == candidates[j][0]
                ]
                if not live:
                    return None
                if smallest is None or len(live) < len(smallest):
                    smallest = live
                    if len(live) == 1:
                        break

            def rank(j):
                mask, b = candidates[j]
                support, contacts = current.contact(b)
                roots = {current.find(i) for i in contacts}
                from interlocking import seam_metrics

                seam = seam_metrics(b, current)
                return (
                    max(0, len(roots) - 1) * 100
                    + mask.bit_count() * 2
                    + support * 2
                    + seam["crossed_seams"] * 4
                    - seam["aligned_seams"] * 3,
                    int((b.h > b.w) == (z % 2 == 0)),
                    -b.x,
                    -b.y,
                )

            for j in sorted(smallest, key=rank, reverse=True):
                mask, b = candidates[j]
                if current.check(b) != "success":
                    continue
                child = current.clone()
                child.add(b)
                found = search(child, remaining ^ mask)
                if found is not None:
                    return found
                if stop in ("node_budget", "time_budget"):
                    return None
            return None

        next_state = search(state, full)
        if next_state is None:
            if stop == "complete":
                stop = "layer_search_exhausted"
            break
        state = next_state
        best = state
    raw = [{**asdict(b), "color": model.cells[(b.x, b.y, b.z)]} for b in best.bricks]
    return raw, {
        "algorithmVersion": VERSION,
        "nodes": nodes,
        "termination": stop,
        "elapsedSeconds": time.monotonic() - started,
        "maxSeconds": max_seconds,
        "maxNodes": max_nodes,
        "scope": "layer exact cover with fixed previous layer, not complete global search",
    }
