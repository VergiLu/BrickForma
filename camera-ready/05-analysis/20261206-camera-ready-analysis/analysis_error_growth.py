"""Prefix analysis of raw BrickForma sequences: do structural errors grow with sequence position?"""
import json, math, re, statistics, csv
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT/'BrickMore_Comparision/BrickMore_refined_20261119/records'
OUT = ROOT/'Results/camera_ready_20261206/analysis'
OUT.mkdir(parents=True, exist_ok=True)
PAT = re.compile(r'(\d+)x(\d+)\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)')

def parse(path):
    txt = path/'raw_sequence.txt'
    if txt.exists():
        bricks=[]
        for line in txt.read_text(encoding='utf-8').splitlines():
            m=PAT.fullmatch(line.strip())
            if m:
                a,b,x,y,z=map(int,m.groups()); bricks.append((b,a,x,y,z))  # raw order is width x height
        return bricks
    data=json.loads((path/'raw.json').read_text(encoding='utf-8'))
    return [(b['h'],b['w'],b['x'],b['y'],b['z']) for b in data['bricks']]

def cells(b):
    h,w,x,y,z=b
    return {(x+i,y+j,z) for i in range(h) for j in range(w)}

def stud_overlap(a,b):
    ca, cb = cells(a), cells(b)
    return any((x,y,z+1) in cb for x,y,z in ca) or any((x,y,z+1) in ca for x,y,z in cb)

def prefix_stats(bricks, k):
    """Stats for the first k bricks, using stud overlap between adjacent layers."""
    sub=bricks[:k]
    n=len(sub)
    parent=list(range(n))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(i,j):
        ri,rj=find(i),find(j)
        if ri!=rj: parent[ri]=rj
    occupied=set(); overlap_bricks=0
    for i,b in enumerate(sub):
        c=cells(b)
        if c & occupied: overlap_bricks+=1
        occupied |= c
    # stud adjacency: only check pairs whose layers differ by 1 and footprints overlap
    by_z=defaultdict(list)
    for i,b in enumerate(sub): by_z[b[4]].append(i)
    for z,ids in by_z.items():
        for i in ids:
            hi,wi,xi,yi,_=sub[i]
            for j in by_z.get(z-1,[]):
                hj,wj,xj,yj,_=sub[j]
                if xi < xj+hj and xj < xi+hi and yi < yj+wj and yj < yi+wi:
                    union(i,j)
    roots=[find(i) for i in range(n)]
    comps=defaultdict(int)
    for r in roots: comps[r]+=1
    sizes=sorted(comps.values(),reverse=True)
    # unsupported: z>0 and no stud overlap with any lower-layer brick
    unsupported=0
    if n:
        occupied_by_z=defaultdict(set)
        for b in sub:
            h,w,x,y,z=b
            for i in range(h):
                for j in range(w): occupied_by_z[z].add((x+i,y+j))
        for b in sub:
            h,w,x,y,z=b
            if z==0: continue
            below=occupied_by_z.get(z-1,set())
            if not any((x+i,y+j) in below for i in range(h) for j in range(w)):
                unsupported+=1
    return dict(n=n, components=len(comps), largest=(sizes[0] if sizes else 0),
                isolated=sum(1 for s in sizes if s==1), overlaps=overlap_bricks,
                unsupported=unsupported)

rows=[]
paths=sorted(p for p in SRC.iterdir() if p.is_dir() and (p/'raw_sequence.txt').exists() or (p/'raw.json').exists())
for path in paths:
    pid=path.name
    bricks=parse(path)
    if not bricks: continue
    rec=dict(prompt_id=pid, level=int(pid.split('_L')[1]), n=len(bricks),
             has_sequence=(path/'raw_sequence.txt').exists())
    if rec['has_sequence']:
        for pct in range(10,101,10):
            k=max(1,round(len(bricks)*pct/100))
            s=prefix_stats(bricks,k)
            for key,val in s.items(): rec[f'{key}@{pct}']=val
    rec['final']=prefix_stats(bricks,len(bricks))
    rows.append(rec)
seq_rows=[r for r in rows if r['has_sequence']]

with open(OUT/'error_growth.csv','w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# aggregates
agg={}
for pct in range(10,101,10):
    agg[pct]={k:statistics.mean(r[f'{k}@{pct}'] for r in seq_rows) for k in ('components','largest','isolated','overlaps','unsupported')}
    agg[pct]['n']=statistics.mean(r[f'n@{pct}'] for r in seq_rows)
agg['final']={k:statistics.mean(r['final'][k] for r in rows) for k in ('components','largest','isolated','overlaps','unsupported')}

# final component distribution
from collections import Counter
fc=Counter(r['final']['components'] for r in rows)
single=sum(1 for r in rows if r['final']['components']==1)
median=statistics.median(r['final']['components'] for r in rows)
mx=max(r['final']['components'] for r in rows)

# correlation between length and final components; and prefix position vs attachment
def corr(xs,ys):
    n=len(xs); mx=sum(xs)/n; my=sum(ys)/n
    num=sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    den=math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
    return num/den if den else float('nan')
length_comp=corr([r['n'] for r in rows],[r['final']['components'] for r in rows])
# growth slope: mean components at 10% vs 100%
growth=[agg[p]['components'] for p in range(10,101,10)]
# new-brick isolation rate per decile: (isolated count difference) not direct; approximate via components delta per brick
rates=[]
for i,p in enumerate(range(10,101,10)):
    if i==0: rates.append(None)
    else:
        rates.append((agg[p]['components']-agg[prev]['components'])/(agg[p]['n']-agg[prev]['n']))
    prev=p

summary=dict(models=len(rows), single_component=single, single_fraction=single/len(rows),
             median_components=median, max_components=mx, final_distribution=dict(sorted(fc.items())),
             correlation_length_components=length_comp, aggregate=agg)
(OUT/'error_growth.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')

lines=['# Error growth with sequence position (BrickForma raw outputs, n=%d)'%len(rows),'',
       '| Prefix | Bricks | Mean stud components | Largest comp. | Isolated bricks | Overlapping bricks | Unsupported bricks |',
       '|---:|---:|---:|---:|---:|---:|---:|']
for p in range(10,101,10):
    a=agg[p]; n=statistics.mean(r[f'n@{p}'] for r in seq_rows)
    lines.append(f"| {p}% | {n:.1f} | {a['components']:.2f} | {a['largest']:.1f} | {a['isolated']:.2f} | {a['overlaps']:.2f} | {a['unsupported']:.2f} |")
a=agg['final']
lines+=['',f"Final: {single}/{len(rows)} single-component ({100*single/len(rows):.2f}%), median {median}, max {mx}; "
            f"corr(length, final components) = {length_comp:.3f}.",'']
(OUT/'error_growth.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines))
