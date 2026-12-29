import sys
"""Paired puzzle and expression-search experiments; output every raw result."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import time

ROOT=Path(__file__).resolve().parents[1]
search=runpy.run_path(str(ROOT/'p2/starter.py'))['search']
GOAL=(1,2,3,4,5,6,7,8,0)


def neighbors(state):
    i=state.index(0)
    row,col=divmod(i,3)
    result=[]
    for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):
        r,c=row+dr,col+dc
        if 0<=r<3 and 0<=c<3:
            target=3*r+c
            value=list(state)
            value[i],value[target]=value[target],value[i]
            result.append(tuple(value))
    return result


def starts():
    result=[]
    for steps in (8,16,32):
        for seed in range(10):
            rng=random.Random(seed)
            current=GOAL
            previous=None
            for _ in range(steps):
                choices=[x for x in neighbors(current) if x!=previous]
                previous,current=current,rng.choice(choices)
            result.append((steps,seed,current))
    return result


def misplaced(state):
    return sum(value!=0 and value!=GOAL[i] for i,value in enumerate(state))


def manhattan(state):
    return sum(abs(i//3-(value-1)//3)+abs(i%3-(value-1)%3)
               for i,value in enumerate(state) if value)


def scenarios():
    yield 'bfs',None,None
    for heuristic in ('misplaced','manhattan'):
        yield 'astar',heuristic,None
        for width in (2,8,32):
            yield 'beam',heuristic,width


def puzzle_experiment():
    data=[]
    for steps,seed,start in starts():
        for budget in (16,128,1024):
            for mode,hname,width in scenarios():
                metrics={}
                options={'metrics':metrics}
                if hname: options['h']={'misplaced':misplaced,'manhattan':manhattan}[hname]
                if width: options['width']=width
                t=time.perf_counter()
                path,used=search(start,GOAL,neighbors,budget,mode,**options)
                elapsed=time.perf_counter()-t
                if path:
                    assert path[0]==start and path[-1]==GOAL
                    assert all(b in neighbors(a) for a,b in zip(path,path[1:]))
                data.append({'generation_steps':steps,'seed':seed,'start':list(start),'budget':budget,
                             'mode':mode,'heuristic':hname,'width':width,'success':bool(path),
                             'path_length':len(path)-1 if path else None,'elapsed_seconds':elapsed,
                             'expanded':used,**metrics})
    return data


def options_for(values):
    for i in range(len(values)):
        for j in range(i+1,len(values)):
            a,b=values[i],values[j]
            rest=[v for k,v in enumerate(values) if k not in (i,j)]
            for v in (a+b,a-b,b-a,a*b,*([a/b] if b else []),*([b/a] if a else [])):
                yield tuple(sorted(rest+[v]))


@lru_cache(None)
def exhaustive(values):
    if len(values)==1:
        return values[0]==24
    return any(exhaustive(next_state) for next_state in set(options_for(values)))


def verify_expr(text,cards):
    seen=[]
    def evaluate(node):
        if isinstance(node,ast.Constant) and type(node.value) is int:
            seen.append(node.value)
            return Fraction(node.value)
        if not isinstance(node,ast.BinOp): raise ValueError('invalid expression')
        a,b=evaluate(node.left),evaluate(node.right)
        if isinstance(node.op,ast.Add): return a+b
        if isinstance(node.op,ast.Sub): return a-b
        if isinstance(node.op,ast.Mult): return a*b
        if isinstance(node.op,ast.Div) and b: return a/b
        raise ValueError('invalid operation')
    return evaluate(ast.parse(text,mode='eval').body)==24 and Counter(seen)==Counter(cards)


def make_expression_search(cards):
    start=tuple(sorted(Fraction(c) for c in cards))
    labels={start:tuple((Fraction(c),str(c)) for c in sorted(cards))}
    def successors(state):
        values=labels[state]
        result=[]
        for i in range(len(values)):
            for j in range(i+1,len(values)):
                a,sa=values[i]; b,sb=values[j]
                remaining=[x for k,x in enumerate(values) if k not in (i,j)]
                pairs=[(a+b,f'({sa}+{sb})'),(a-b,f'({sa}-{sb})'),(b-a,f'({sb}-{sa})'),
                       (a*b,f'({sa}*{sb})')]
                if b: pairs.append((a/b,f'({sa}/{sb})'))
                if a: pairs.append((b/a,f'({sb}/{sa})'))
                for pair in pairs:
                    updated=tuple(sorted(remaining+[pair],key=lambda x:(x[0],x[1])))
                    state2=tuple(x[0] for x in updated)
                    if state2 not in labels: labels[state2]=updated
                    result.append(state2)
        return result
    return start,successors,labels


def expression_experiment():
    data=[]
    for seed in range(30):
        rng=random.Random(seed)
        cards=[rng.randint(1,9) for _ in range(4)]
        start0=tuple(sorted(Fraction(c) for c in cards))
        solvable=exhaustive(start0)
        for budget in (16,128,1024):
            for mode,hname,width in scenarios():
                start,successors,labels=make_expression_search(cards)
                metrics={}
                options={'metrics':metrics}
                if hname:
                    options['h']=(lambda state: min(abs(float(x)-24) for x in state)) if hname=='misplaced' else (lambda state: len(state)-1)
                if width: options['width']=width
                t=time.perf_counter()
                path,used=search(start,(Fraction(24),),successors,budget,mode,**options)
                elapsed=time.perf_counter()-t
                expression=labels[path[-1]][0][1] if path else None
                if expression: assert verify_expr(expression,cards)
                data.append({'seed':seed,'cards':cards,'solvable':solvable,'budget':budget,'mode':mode,
                             'heuristic':hname,'width':width,'success':bool(path),'expression':expression,
                             'elapsed_seconds':elapsed,'expanded':used,**metrics})
    return data


def main():
    path=ROOT/('recheck' if '--recheck' in sys.argv else 'results')/'p2_cpu.json'
    data={'metadata':{'source_sha256':hashlib.sha256((ROOT/'p2/starter.py').read_bytes()).hexdigest(),
                      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      'command':'taskset -c 63 python3 experiments/p2_cpu.py',
                      'cpu_affinity':sorted(os.sched_getaffinity(0)), 'device_shared':True,
                      'elapsed_includes_search_only':True},
          'puzzle':puzzle_experiment()}
    path.write_text(json.dumps(data,indent=2)+'\n')
    print('puzzle cases:',len(data['puzzle']),flush=True)
    data['expression']=expression_experiment()
    path.write_text(json.dumps(data,indent=2)+'\n')
    print('expression cases:',len(data['expression']),flush=True)


if __name__=='__main__': main()
