import sys
"""Predeclared family error .01 across both samplers and three looks."""
import random, math, itertools, json, statistics, tracemalloc, time, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from p5.starter import sample,distinct
from collections import Counter
data=dict(memory=[],tests=[],users=[],counts=[])
for n in (1000,10000,100000,1000000):
    tracemalloc.start()
    t=time.perf_counter()
    out=sample(iter(range(n)),32,7)
    data['memory'].append([n,len(out),time.perf_counter()-t,tracemalloc.get_traced_memory()[1]])
    tracemalloc.stop()
for kind in ('A','B'):
    counts=Counter()
    for seed in range(10000):
        i=random.Random(seed).randrange(10)
        s=sorted(sample(iter(range(10)),3,seed) if kind=='B' else [(i+j)%10 for j in range(3)])
        for k in (1,2,3): counts.update(itertools.combinations(s,k))
        n=seed+1
        if n in (100,1000,10000):
            bound=math.sqrt(math.log(2*175*6/.01)/(2*n))
            for k in (1,2,3):
                p=math.comb(3,k)/math.comb(10,k)
                freq=[counts[c]/n for c in itertools.combinations(range(10),k)]
                data['tests'].append([kind,n,k,p,bound,max(abs(x-p) for x in freq),freq])
logs=[0]*900+list(range(1,101))
for population in (logs,list(range(101))):
    data['users'].append([population.count(0)/len(population),statistics.mean(sample(population,32,i).count(0)/32 for i in range(1000))])
for kind in ('constant','uniform','hot'):
    for seed in range(10):
        r=random.Random(seed)
        xs=[1 if kind=='constant' else r.randrange(10 if kind=='hot' and r.random()<.9 else 10000) for _ in range(50000)]
        truth=len(set(xs))
        for shuffled in (False,True):
            if shuffled:r.shuffle(xs)
            for budget,method in itertools.product((256,1024,4096),('own','hll')):
                for salt in (range(10) if seed==0 else [0]):
                    if seed==salt==0 and not shuffled:tracemalloc.start()
                    t=time.perf_counter()
                    value=distinct(iter(xs),budget,salt,method)
                    elapsed=time.perf_counter()-t
                    peak=None
                    if tracemalloc.is_tracing():
                        peak=tracemalloc.get_traced_memory()[1]
                        tracemalloc.stop()
                    data['counts'].append([kind,seed,salt,shuffled,budget,method,truth,value,(value-truth)/truth,elapsed,peak])
    print(kind,flush=True)
    (root/('recheck' if '--recheck' in sys.argv else 'results')/'p5_cpu.json').write_text(json.dumps(data))
