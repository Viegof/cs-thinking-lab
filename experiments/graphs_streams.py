import sys
import math, json, random, tracemalloc, time, sys
from pathlib import Path
from decimal import Decimal as D, getcontext
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from p3.starter import evaluate,gradients,profile,_order
from p4.starter import stats,weighted,attention,merge
getcontext().prec=60
data=dict(finite=[],profiles=[],dynamics=[],copies=[],stats=[],weighted=[],attention=[],memory=[])
for seed in range(20):
    r=random.Random(seed)
    x=dict(a=-.2,b=0 if seed%2 else .35,c=.1)
    g={}
    last='a'
    for j in range(8):
        g[str(j)]=(r.choice(['mul','add']),last,last if j==0 else r.choice(['a','b',*g]))
        last=str(j)
    for target in g:
        grad=gradients(g,x,target)
        for key in x:
            for power in range(2,8):
                h=10**-power
                def f(delta):return evaluate(g,{**x,key:x[key]+delta},target)
                diff=(f(h)-f(-h))/(2*h)
                data['finite'].append([seed,target,key,h,grad[key],diff,abs(diff-grad[key])])
for depth in (10,20):
    calls=[0]
    def duplicate(i):
        if not i:return 1
        calls[0]+=1
        return duplicate(i-1)+duplicate(i-1)
    t=time.perf_counter()
    assert duplicate(depth)==2**depth
    data['copies'].append([depth,calls[0],time.perf_counter()-t])
for branches in (1,8):
    g={}
    x={'x':.5,'w':.99}
    for j in range(branches):
        last='x'
        for i in range(64//branches):
            name=f'{j}.{i}'
            g[name]=('mul',last,'w')
            last=name
        if j:
            g[f's{j}']=('add',total,last)
            last=f's{j}'
        total=last
    truth=gradients(g,x,total)
    for policy in ('all','keep','recompute'):
        for limit in ([None] if policy=='all' else [8,16,32]):
            tracemalloc.start()
            t=time.perf_counter()
            try:
                grad,peak,count=profile(g,x,total,limit,policy)
                assert grad==truth and (limit is None or peak<=limit)
                result=[peak,len(g),count-len(g)]
            except ValueError as exc:result=str(exc)
            data['profiles'].append([branches,policy,limit,result,time.perf_counter()-t,tracemalloc.get_traced_memory()[1]])
            tracemalloc.stop()
for n in (5,50):
    for a in (.9,1.5):
        g={}
        last='x'
        for i in range(n):
            g[str(i)]=('mul',last,'a')
            last=str(i)
        g.update(e=('add',last,'obs'),loss=('mul','e','e'))
        x=dict(x=1/a**n,a=a,obs=-.75)
        data['dynamics'].append([n,a,evaluate(g,x,'loss'),gradients(g,x,'loss'),.5*a**n,.5*n/a])
for xs in ([3.]*101,[(-1.)**i for i in range(101)],[1e12+i%7*.001 for i in range(101)]):
    mu=sum(map(D,xs))/len(xs)
    var=sum((D(x)-mu)**2 for x in xs)/len(xs)
    chunks=[stats(iter(xs[i:i+9])) for i in range(0,len(xs),9)]
    from functools import reduce
    for mode,result in enumerate([stats(iter(xs)),reduce(merge,chunks),reduce(merge,chunks[::-1]),reduce(merge,sorted(chunks))]):
        data['stats'].append([xs[0],mode,result,float(D(result[1])-mu),float(D(result[2])-var)])
for n in (1000,100000):
    tracemalloc.start()
    summary=stats(i%7 for i in range(n))
    data['memory'].append([n,sys.getsizeof(summary)+sum(map(sys.getsizeof,summary)),tracemalloc.get_traced_memory()[1]])
    tracemalloc.stop()
for pairs in ([(0,1),(0,-1),(0,3)],[(-1000,3),(0,1),(1000,-2)],[(2,1e8),(2,-1e8),(1,1)]):
    truth=sum(D(s).exp()*D(v) for s,v in pairs)/sum(D(s).exp() for s,v in pairs)
    for seq in (pairs,pairs[::-1],[(s+1000,v) for s,v in pairs]):
        for width in (1,2,3):
            out=weighted(iter(seq[i:i+width] for i in range(0,len(seq),width)))
            data['weighted'].append([seq,width,out,float(abs(D(out)-truth))])
r=random.Random(7)
q,k,v=[[[r.gauss(0,1) for _ in range(d)] for _ in range(n)] for n,d in [(7,8),(37,8),(37,3)]]
for width in (1,8,37,64):
    errors=[]
    for row,out in zip(q,attention(q,k,v,width)):
        w=[math.exp(math.fsum(x*y for x,y in zip(row,key))/math.sqrt(8)) for key in k]
        errors.extend(abs(z-math.fsum(a*b for a,b in zip(w,col))/sum(w)) for z,col in zip(out,zip(*v)))
    data['attention'].append([width,max(errors)])
(root/('recheck' if '--recheck' in sys.argv else 'results')/'graphs_streams.json').write_text(json.dumps(data))
print([x[:4] for x in data['profiles']])
