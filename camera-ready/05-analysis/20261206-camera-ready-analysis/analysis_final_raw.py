"""Camera-ready statistics for the final paper's 525-prompt raw-output benchmark."""
import csv, json, math, random, statistics
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'Essay/BrickMore/V5_revision/data/20261117'
OUT = ROOT / 'Results/camera_ready_20261206/analysis'
OUT.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(open(DATA / 'scores.csv', encoding='utf-8-sig')))
P = defaultdict(dict)
for r in rows:
    P[r['prompt_id']][r['system']] = r
prompts = sorted(P)
levels = sorted({int(P[p]['BrickForma']['level']) for p in prompts})
metrics = [('vqa', 'VQAScore'), ('pe', 'PE'), ('siglip2', 'SigLIP2')]
systems = ['BrickForma', 'BrickGPT', 'BrickNet']

def f(x):
    try: return float(x)
    except Exception: return float('nan')
def mean(xs): return sum(xs) / len(xs) if xs else float('nan')
def percentile(xs, q):
    xs = sorted(xs)
    if not xs: return float('nan')
    pos = (len(xs) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return xs[lo] if lo == hi else xs[lo] * (hi - pos) + xs[hi] * (pos - lo)
def boot_ci(diffs, n=10000, seed=42):
    rng = random.Random(seed); N = len(diffs); stats = []
    for _ in range(n):
        s = 0.0
        for _ in range(N): s += diffs[rng.randrange(N)]
        stats.append(s / N)
    return percentile(stats, .025), percentile(stats, .975)

res = {'per_level': {}, 'batch': {}, 'truncation': {}}
for L in levels:
    ps = [p for p in prompts if int(P[p]['BrickForma']['level']) == L]
    res['per_level'][L] = {}
    for base in ['BrickGPT', 'BrickNet']:
        res['per_level'][L][base] = {}
        for key, label in metrics:
            diffs = [f(P[p]['BrickForma'][key]) - f(P[p][base][key]) for p in ps]
            diffs = [d for d in diffs if not math.isnan(d)]
            lo, hi = boot_ci(diffs)
            res['per_level'][L][base][label] = dict(
                n=len(diffs), mean_diff=mean(diffs), ci95=[lo, hi],
                wins=sum(d > 1e-12 for d in diffs), losses=sum(d < -1e-12 for d in diffs),
                ties=sum(abs(d) <= 1e-12 for d in diffs),
                forma_mean=mean([f(P[p]['BrickForma'][key]) for p in ps]),
                base_mean=mean([f(P[p][base][key]) for p in ps]))

for B in ['A', 'B']:
    ps = [p for p in prompts if P[p]['BrickForma']['batch'] == B]
    res['batch'][B] = {'n': len(ps), 'systems': {}}
    for s in systems:
        res['batch'][B]['systems'][s] = {label: mean([f(P[p][s][key]) for p in ps]) for key, label in metrics}
        res['batch'][B]['systems'][s]['P_inv'] = mean([f(P[p][s]['pinv']) for p in ps])
    res['batch'][B]['forma_minus_gpt'] = {label: mean([f(P[p]['BrickForma'][key]) - f(P[p]['BrickGPT'][key]) for p in ps]) for key, label in metrics}
    res['batch'][B]['forma_minus_net'] = {label: mean([f(P[p]['BrickForma'][key]) - f(P[p]['BrickNet'][key]) for p in ps]) for key, label in metrics}
    res['batch'][B]['by_level'] = {}
    for L in levels:
        pl = [p for p in ps if int(P[p]['BrickForma']['level']) == L]
        res['batch'][B]['by_level'][L] = {label: {s: mean([f(P[p][s][key]) for p in pl]) for s in systems} for key, label in metrics}
    res['batch'][B]['ordering_violations'] = []
    for L in levels:
        for key, label in metrics:
            vals = res['batch'][B]['by_level'][L][label]
            if vals['BrickForma'] < max(vals['BrickGPT'], vals['BrickNet']) - 1e-12:
                res['batch'][B]['ordering_violations'].append([L, label, vals])

# Truncation flags come from the 20261119 JSONL files; captions and prompt IDs are shared.
trunc = {}
for metric in ['pe', 'siglip2']:
    s = set()
    src = ROOT / 'Essay/BrickMore/V6_nonexistent'
    candidate = ROOT / 'Essay/BrickMore/V2.6/data/20261119' / f'{metric}.jsonl'
    if candidate.exists():
        for line in candidate.read_text(encoding='utf-8').splitlines():
            r = json.loads(line); ds = r.get('diagnostics') or []
            if any(d.get('text_truncated') for d in ds): s.add(r['prompt_id'])
    trunc[metric] = s
    per_level = {}
    for L in levels:
        ps = [p for p in prompts if int(P[p]['BrickForma']['level']) == L]
        kept = [p for p in ps if p not in s]
        per_level[L] = {'n_all': len(ps), 'n_truncated': len(ps) - len(kept), 'n_kept': len(kept),
                        'means_all': {sy: mean([f(P[p][sy][metric]) for p in ps]) for sy in systems},
                        'means_kept': {sy: (mean([f(P[p][sy][metric]) for p in kept]) if kept else None) for sy in systems}}
    res['truncation'][metric] = {'truncated_prompts': len(s), 'per_level': per_level}

(OUT / 'final_raw_stats.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
lines = ['# Final paper raw benchmark: per-level paired gaps', '',
         '| Level | Baseline | Metric | Gap [95% CI] | W/L/T | Forma | Base |', '|---:|---|---|---:|---:|---:|---:|']
for L in levels:
    for base in ['BrickGPT', 'BrickNet']:
        for key, label in metrics:
            d = res['per_level'][L][base][label]
            lines.append(f"| L{L} | {base} | {label} | {d['mean_diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {d['wins']}/{d['losses']}/{d['ties']} | {d['forma_mean']:.4f} | {d['base_mean']:.4f} |")
lines += ['', '## Batch split', '', '| Batch | n | System | P_inv | VQAScore | PE | SigLIP2 |', '|---|---:|---|---:|---:|---:|---:|']
for B in ['A', 'B']:
    for sy in systems:
        m = res['batch'][B]['systems'][sy]
        lines.append(f"| {B} | {res['batch'][B]['n']} | {sy} | {m['P_inv']:.4f} | {m['VQAScore']:.4f} | {m['PE']:.4f} | {m['SigLIP2']:.4f} |")
lines += ['', '## Truncation', '', '| Metric | Level | n trunc | n kept | Forma kept | GPT kept | Net kept |', '|---|---:|---:|---:|---:|---:|---:|']
for metric in ['pe', 'siglip2']:
    for L in levels:
        d = res['truncation'][metric]['per_level'][L]; mk = d['means_kept']
        def show(x): return 'n/a' if x is None else f'{x:.4f}'
        lines.append(f"| {metric.upper()} | L{L} | {d['n_truncated']} | {d['n_kept']} | {show(mk['BrickForma'])} | {show(mk['BrickGPT'])} | {show(mk['BrickNet'])} |")
(OUT / 'final_raw_stats.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
