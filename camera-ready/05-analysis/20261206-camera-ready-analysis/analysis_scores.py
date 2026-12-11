"""Camera-ready statistics: per-level bootstrap CIs, batch split, truncation re-check."""
import csv, json, math, random
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT/'Essay/BrickMore/V2.6/data/20261119'
OUT = ROOT/'Results/camera_ready_20261206/analysis'
OUT.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

rows = read_csv(DATA/'scores.csv')
P = defaultdict(dict)
for r in rows:
    P[r['prompt_id']][r['system']] = r
prompts = sorted(P)
levels = sorted({int(P[p]['BrickForma']['level']) for p in prompts})
metrics = [('vqa','VQAScore'),('pe','PE'),('siglip2','SigLIP2')]
systems = ['BrickForma','BrickGPT','BrickNet']

def f(x):
    try: return float(x)
    except Exception: return float('nan')

def mean(xs): return sum(xs)/len(xs) if xs else float('nan')

def percentile(xs, q):
    xs = sorted(xs)
    if not xs: return float('nan')
    pos = (len(xs)-1)*q
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi: return xs[lo]
    return xs[lo]*(hi-pos)+xs[hi]*(pos-lo)

def boot_ci(diffs, n=10000, seed=42):
    rng = random.Random(seed)
    N = len(diffs)
    stats = []
    for _ in range(n):
        s = 0.0
        for _ in range(N):
            s += diffs[rng.randrange(N)]
        stats.append(s/N)
    return percentile(stats,.025), percentile(stats,.975)

results = {'per_level':{}, 'batch':{}, 'truncation':{}}
for L in levels:
    ps = [p for p in prompts if int(P[p]['BrickForma']['level']) == L]
    results['per_level'][L] = {}
    for base in ['BrickGPT','BrickNet']:
        results['per_level'][L][base] = {}
        for key,label in metrics:
            diffs = [f(P[p]['BrickForma'][key]) - f(P[p][base][key]) for p in ps]
            diffs = [d for d in diffs if not math.isnan(d)]
            lo,hi = boot_ci(diffs)
            results['per_level'][L][base][label] = dict(
                n=len(diffs), mean_diff=mean(diffs), ci95=[lo,hi],
                wins=sum(d>1e-12 for d in diffs), losses=sum(d<-1e-12 for d in diffs),
                ties=sum(abs(d)<=1e-12 for d in diffs),
                forma_mean=mean([f(P[p]['BrickForma'][key]) for p in ps]),
                base_mean=mean([f(P[p][base][key]) for p in ps]))

for B in ['A','B']:
    ps = [p for p in prompts if P[p]['BrickForma']['batch'] == B]
    results['batch'][B] = {'n':len(ps), 'systems':{}}
    for s in systems:
        results['batch'][B]['systems'][s] = {label:mean([f(P[p][s][key]) for p in ps]) for key,label in metrics}
    results['batch'][B]['forma_minus_gpt'] = {
        label: mean([f(P[p]['BrickForma'][key])-f(P[p]['BrickGPT'][key]) for p in ps]) for key,label in metrics}
    results['batch'][B]['forma_minus_net'] = {
        label: mean([f(P[p]['BrickForma'][key])-f(P[p]['BrickNet'][key]) for p in ps]) for key,label in metrics}
    results['batch'][B]['by_level'] = {}
    for L in levels:
        pl = [p for p in ps if int(P[p]['BrickForma']['level']) == L]
        results['batch'][B]['by_level'][L] = {
            label: {s: mean([f(P[p][s][key]) for p in pl]) for s in systems} for key,label in metrics}
    results['batch'][B]['ordering_violations'] = []
    for L in levels:
        for key,label in metrics:
            vals = results['batch'][B]['by_level'][L][label]
            if vals['BrickForma'] < max(vals['BrickGPT'], vals['BrickNet']) - 1e-12:
                results['batch'][B]['ordering_violations'].append([L,label,vals])

# truncation diagnostics: BrickForma rows carry per-caption token diagnostics;
# captions are shared, so the truncated prompt set applies to every system.
for metric in ['pe','siglip2']:
    trunc = set()
    tokens = {}
    with open(DATA/f'{metric}.jsonl', encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            pid = r['prompt_id']
            ds = r.get('diagnostics') or []
            tokens[pid] = max((d.get('text_tokens',0) for d in ds), default=0)
            if any(d.get('text_truncated') for d in ds):
                trunc.add(pid)
    per_level = {}
    for L in levels:
        ps = [p for p in prompts if int(P[p]['BrickForma']['level']) == L]
        kept = [p for p in ps if p not in trunc]
        per_level[L] = {'n_all':len(ps), 'n_truncated':len(ps)-len(kept), 'n_kept':len(kept),
            'means_all':{s:mean([f(P[p][s][metric]) for p in ps]) for s in systems},
            'means_kept':{s:mean([f(P[p][s][metric]) for p in kept]) if kept else None for s in systems}}
    results['truncation'][metric] = {'truncated_prompts':len(trunc), 'per_level':per_level,
                                     'token_range':[min(tokens.values()),max(tokens.values())]}

(OUT/'stats.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')

lines = ['# Camera-ready statistics', '',
         '## Per-level paired gaps (BrickForma refined minus baseline, mean [95% bootstrap CI])', '',
         '| Level | Baseline | Metric | Gap [95% CI] | W/L/T | Forma | Base |', '|---:|---|---|---:|---:|---:|---:|']
for L in levels:
    for base in ['BrickGPT','BrickNet']:
        for key,label in metrics:
            d = results['per_level'][L][base][label]
            lines.append(f"| L{L} | {base} | {label} | {d['mean_diff']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {d['wins']}/{d['losses']}/{d['ties']} | {d['forma_mean']:.4f} | {d['base_mean']:.4f} |")
lines += ['', '## Batch split', '', '| Batch | n | System | VQAScore | PE | SigLIP2 |', '|---|---:|---|---:|---:|---:|']
for B in ['A','B']:
    for s in systems:
        m = results['batch'][B]['systems'][s]
        lines.append(f"| {B} | {results['batch'][B]['n']} | {s} | {m['VQAScore']:.4f} | {m['PE']:.4f} | {m['SigLIP2']:.4f} |")
lines += ['', '## Batch-wise ordering check', '']
for B in ['A','B']:
    v = results['batch'][B]['ordering_violations']
    lines.append(f"- Batch {B}: {len(v)} level-metric reversals" + ('' if not v else ' -> ' + json.dumps(v)))
lines += ['', '## Truncation re-check', '', '| Metric | Level | n trunc | n kept | Forma all | Forma kept | BrickGPT all | BrickGPT kept | BrickNet all | BrickNet kept |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for metric in ['pe','siglip2']:
    for L in levels:
        d = results['truncation'][metric]['per_level'][L]
        ma, mk = d['means_all'], d['means_kept']
        def show(x): return 'n/a' if x is None else f'{x:.4f}'
        lines.append(f"| {metric.upper()} | L{L} | {d['n_truncated']} | {d['n_kept']} | {show(ma['BrickForma'])} | {show(mk['BrickForma'])} | {show(ma['BrickGPT'])} | {show(mk['BrickGPT'])} | {show(ma['BrickNet'])} | {show(mk['BrickNet'])} |")
(OUT/'stats.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print('\n'.join(lines))
