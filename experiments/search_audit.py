import sys
from p2_cpu import *
from itertools import permutations,product
def label(cards):
    # Five binary tree shapes, all permutations and operations.
    def combine(a,b,k):
        if a is None or b is None:return None
        if k==0:return a+b
        if k==1:return a-b
        if k==2:return a*b
        if b:return a/b
    f=combine
    for a,b,c,d in set(permutations(map(Fraction,cards))):
        for i,j,k in product(range(4),repeat=3):
            ab,bc,cd=f(a,b,i),f(b,c,j),f(c,d,k)
            if 24 in (f(ab,cd,j),f(f(ab,c,j),d,k),f(f(a,bc,i),d,k),
                      f(a,f(bc,d,k),i),f(a,f(b,cd,j),i)):return True
    return False
out=dict(numbers=[],timed=[],traces=[],labels=[],challenge=[])
def moves(x):return [y for y in (x+1,2*x,x-1) if 0<=y<=31]
reachable={1}
for t in range(32):
    path,count=search(1,t,moves,32,'bfs')
    layer={1}
    for _ in path[1:]:
        assert t not in layer
        layer.update(y for x in list(layer) for y in moves(x))
    assert t in layer
    out['numbers'].append([t,path,count])
for steps,seed,s in starts():
    for mode,hname,width in scenarios():
        trace=[]
        def expand(x):
            if time.perf_counter()>=deadline:raise TimeoutError
            trace.append(x)
            return neighbors(x)
        t=time.perf_counter()
        deadline=t+.002
        try:
            path,_=search(s,GOAL,expand,100000,mode,h=manhattan if hname=='manhattan' else misplaced,width=width)
        except TimeoutError:path=[]
        elapsed=time.perf_counter()-t
        out['timed'].append([steps,seed,mode,hname,width,bool(path),elapsed,max(0,elapsed-.002)])
        if seed==0 and steps==16:out['traces'].append([mode,hname,width,trace[:10]])
for seed in range(10,20):
    r=random.Random(seed)
    s=GOAL
    prev=None
    for i in range(32):prev,s=s,r.choice([c for c in neighbors(s) if c!=prev])
    for h,width in [(misplaced,8),(manhattan,8),(misplaced,32)]:
        p,u=search(s,GOAL,neighbors,128,'beam',h=h,width=width)
        out['challenge'].append([seed,h.__name__,width,bool(p),u])
for seed in range(-1,30):
    r=random.Random(seed)
    cards=[1,3,4,6] if seed<0 else [r.randint(1,9) for _ in range(4)]
    truth=label(cards)
    start,fn,labels=make_expression_search(cards)
    assert truth==exhaustive(start)
    path,_=search(start,(Fraction(24),),fn,10000,'bfs')
    assert bool(path)==truth
    expr=labels[path[-1]][0][1] if path else None
    if expr:assert verify_expr(expr,cards)
    out['labels'].append([cards,truth,expr])
(ROOT/('recheck' if '--recheck' in sys.argv else 'results')/'search_audit.json').write_text(json.dumps(out))
