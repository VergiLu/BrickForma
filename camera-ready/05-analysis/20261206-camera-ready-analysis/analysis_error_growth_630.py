"""Prefix analysis on the 525 diagnostic BrickForma generations referenced as Table 6."""
import json, math, re, statistics, csv
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT/'brickmore48_eval_630/models'
OUT = ROOT/'Results/camera_ready_20261206/analysis'
PAT = re.compile(r'(\d+)x(\d+)\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)')

def parse(path):
    bricks=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        m=PAT.fullmatch(line.strip())
        if m:
            a,b,x,y,z=map(int,m.groups()); bricks.append((b,a,x,y,z))  # raw order is width x height
    return bricks

def prefix_stats(bricks, k):
    sub=bricks[:k]; n=len(sub); parent=list(range(n))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(i,j):
        ri,rj=find(i),find(j)
        if ri!=rj: parent[ri]=rj
    occupied=set(); overlap_bricks=0
    for b in sub:
        h,w,x,y,z=b; c={(x+i,y+j,z) for i in range(h) for j in range(w)}
        if c & occupied: overlap_bricks+=1
        occupied |= c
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
    comps=Counter(roots); sizes=sorted(comps.values(),reverse=True)
    unsupported=0
    if n:
        occ_z=defaultdict(set)
        for b in sub:
            h,w,x,y,z=b
            for i in range(h):
                for j in range(w): occ_z[z].add((x+i,y+j))
        for b in sub:
            h,w,x,y,z=b
            if z==0: continue
            below=occ_z.get(z-1,set())
            if not any((x+i,y+j) in below for i in range(h) for j in range(w)): unsupported+=1
    return dict(n=n, components=len(comps), largest=(sizes[0] if sizes else 0),
                isolated=sum(1 for s in sizes if s==1), overlaps=overlap_bricks, unsupported=unsupported)

def attachment_stats(bricks):
    """For each brick, classify whether it attaches to any earlier brick and whether it
    attaches to the largest earlier component. Uses a per-layer owner map."""
    n=len(bricks); parent=list(range(n)); size=[1]*n
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(i,j):
        ri,rj=find(i),find(j)
        if ri!=rj:
            if size[ri]<size[rj]: ri,rj=rj,ri
            parent[rj]=ri; size[ri]+=size[rj]
    owner={}; attached=[]; to_largest=[]
    for i,(h,w,x,y,z) in enumerate(bricks):
        neigh=set()
        for dx in range(h):
            for dy in range(w):
                for zz in (z-1,z+1):
                    j=owner.get((x+dx,y+dy,zz))
                    if j is not None: neigh.add(find(j))
        if not neigh:
            attached.append(False); to_largest.append(False)
        else:
            attached.append(True)
            largest=max(size[r] for r in neigh)
            to_largest.append(any(size[r]==largest for r in neigh))
        for j in neigh: union(i,j)
        root=find(i)
        for dx in range(h):
            for dy in range(w): owner[(x+dx,y+dy,z)]=root
    return attached, to_largest

rows=[]
for cat in sorted(p for p in SRC.iterdir() if p.is_dir()):
    for d in sorted(p for p in cat.iterdir() if p.is_dir()):
        # diagnostic variants V1..V5
        m=re.fullmatch(r'L(\d+)V(\d+)', d.name)
        if not m: continue
        raw=d/'raw.txt'
        if not raw.exists(): continue
        bricks=parse(raw)
        if not bricks: continue
        rec=dict(prompt_id=f'{cat.name}_{d.name}', category=cat.name, level=int(m.group(1)), variant=int(m.group(2)), n=len(bricks))
        attached,to_largest=attachment_stats(bricks)
        for pct in range(10,101,10):
            k=max(1,round(len(bricks)*pct/100)); s=prefix_stats(bricks,k)
            for key,val in s.items(): rec[f'{key}@{pct}']=val
            tail=slice(1,k)
            rec[f'attach@{pct}']=statistics.mean(attached[tail]) if k>1 else 0.0
            rec[f'to_largest@{pct}']=statistics.mean(to_largest[tail]) if k>1 else 0.0
        rec['final']=prefix_stats(bricks,len(bricks))
        rows.append(rec)

with open(OUT/'error_growth_630.csv','w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

agg={}
for pct in range(10,101,10):
    agg[pct]={k:statistics.mean(r[f'{k}@{pct}'] for r in rows) for k in ('components','largest','isolated','overlaps','unsupported','attach')}
    agg[pct]['n']=statistics.mean(r[f'n@{pct}'] for r in rows)
agg['final']={k:statistics.mean(r['final'][k] for r in rows) for k in ('components','largest','isolated','overlaps','unsupported')}
by_level={}
for L in range(1,6):
    sub=[r for r in rows if r['level']==L]
    by_level[L]={pct:statistics.mean(r[f'components@{pct}'] for r in sub) for pct in range(10,101,10)}
    by_level[L]['single']=sum(1 for r in sub if r['final']['components']==1)

fc=Counter(r['final']['components'] for r in rows)
single=sum(1 for r in rows if r['final']['components']==1)
median=statistics.median(r['final']['components'] for r in rows)
failing_median=statistics.median(r['final']['components'] for r in rows if r['final']['components']>1)
mx=max(r['final']['components'] for r in rows)
def corr(xs,ys):
    n=len(xs); mx=sum(xs)/n; my=sum(ys)/n
    num=sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    den=math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
    return num/den if den else float('nan')
cor=corr([r['n'] for r in rows],[r['final']['components'] for r in rows])
summary=dict(models=len(rows), single_component=single, single_fraction=single/len(rows), median_components=median,
             failing_median_components=failing_median, max_components=mx,
             final_distribution=dict(sorted(fc.items())), correlation_length_components=cor,
             aggregate=agg, by_level=by_level)
(OUT/'error_growth_630.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
lines=['# Error growth with sequence position (525 diagnostic BrickForma raw outputs)','',
       '| Prefix | Bricks | Mean stud components | Largest comp. | New brick attached | Isolated bricks | Overlapping bricks | Unsupported bricks |',
       '|---:|---:|---:|---:|---:|---:|---:|---:|']
for p in range(10,101,10):
    a=agg[p]; lines.append(f"| {p}% | {a['n']:.1f} | {a['components']:.2f} | {a['largest']:.1f} | {100*a['attach']:.1f}% | {a['isolated']:.2f} | {a['overlaps']:.2f} | {a['unsupported']:.2f} |")
lines+=['',f"Final: {single}/{len(rows)} single-component ({100*single/len(rows):.2f}%), median {median} overall / {failing_median} among failing layouts, max {mx}; corr(length, final components) = {cor:.3f}.",'',
        '| Level | Raw single-component | Mean components at 100% |','|---:|---:|---:|']
for L in range(1,6):
    lines.append(f"| L{L} | {by_level[L]['single']}/105 | {by_level[L][100]:.2f} |")
(OUT/'error_growth_630.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines))
