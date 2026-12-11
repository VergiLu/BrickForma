"""Run the order-free static gravity screen on all 525 final BrickForma layouts."""
import json
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'Results/camera_ready_20261206/analysis'
RECORD_ROOT = ROOT / 'BrickMore_Comparision/BrickMore_refined_20261119'
sys.path.insert(0, str(OUT))
import gravity_static as gs


def one(row):
    bricks, target = gs.load_layout(RECORD_ROOT, row)
    out = gs.audit_static(bricks, target, seconds=8)
    return {
        'prompt_id': row['prompt_id'], 'batch': row['batch'], 'category': row['category'],
        'level': row['level'], 'origin': row['origin'], 'bricks': len(bricks),
        'voxels': len(target), 'unsupported_from_below': row['validation'].get('unsupported_from_below'),
        'status': out['status'], 'passed': out['gravityEquilibriumPassed'],
        'margin_mm': out.get('groundTippingMarginMeters'),
        'clutch_n': out.get('minimumRequiredClutchNewtonsPerStud'),
        'contacts': out.get('contactPointCount'),
    }


def main():
    rows = json.loads((RECORD_ROOT / 'final_results.json').read_text(encoding='utf-8'))
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(one, rows, chunksize=4))
    (OUT / 'gravity_525.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')

    def q(vals, p):
        vals = sorted(vals)
        if not vals: return float('nan')
        k = (len(vals) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
        return vals[lo] * (hi - k) + vals[hi] * (k - lo)

    statuses = Counter(r['status'] for r in results)
    margins = [r['margin_mm'] * 1000 for r in results if r['margin_mm'] is not None]
    clutch = [r['clutch_n'] for r in results if r['clutch_n']]
    lines = ['# Static gravity screen, 525 final BrickForma layouts', '',
             'Order-free gate; compression-only LP first, then bounded stud tension.', '',
             '| Status | n |', '|---|---:|']
    for s, n in statuses.most_common():
        lines.append(f'| {s} | {n} |')
    lines += ['', f"Compression-only pass: {sum(r['passed'] for r in results)}/{len(results)}", '',
              f"Tipping margin (mm): min {min(margins):.2f}, p5 {q(margins,.05):.2f}, median {statistics.median(margins):.2f}, max {max(margins):.2f}", '',
              f"Required clutch (N/stud) among {len(clutch)} tension cases: min {min(clutch):.4f}, median {statistics.median(clutch):.4f}, p95 {q(clutch,.95):.4f}, max {max(clutch):.4f}", '',
              '| Level | n | compression pass | median clutch N/stud | median margin mm |', '|---|---:|---:|---:|---:|']
    for L in range(1, 6):
        sub = [r for r in results if r['level'] == L]
        cl = [r['clutch_n'] for r in sub if r['clutch_n']]
        mg = [r['margin_mm'] * 1000 for r in sub]
        lines.append(f"| L{L} | {len(sub)} | {sum(r['passed'] for r in sub)} | {statistics.median(cl) if cl else float('nan'):.4f} | {statistics.median(mg):.2f} |")
    lines += ['', '| Category | n | compression pass | median clutch N/stud |', '|---|---:|---:|---:|']
    for cat in sorted({r['category'] for r in results}):
        sub = [r for r in results if r['category'] == cat]
        cl = [r['clutch_n'] for r in sub if r['clutch_n']]
        lines.append(f"| {cat} | {len(sub)} | {sum(r['passed'] for r in sub)} | {statistics.median(cl) if cl else float('nan'):.4f} |")
    (OUT / 'gravity_525.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
