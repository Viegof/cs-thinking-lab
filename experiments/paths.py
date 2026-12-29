import sys
"""Prediction: increased smoothing reduces mean absolute change of cell occupancy."""
import sys, math, random, itertools, time, tracemalloc, json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from p1.starter import *
def replay(a,b,ops):
    i=j=c=0
    for op in ops:
        if op not in 'MIDR' or (op!='I' and i>=len(a)) or (op!='D' and j>=len(b)):raise ValueError
        if op=='M' and a[i]!=b[j]:raise ValueError
        i+=op!='I'
        j+=op!='D'
        c+=op!='M'
    if (i,j)!=(len(a),len(b)):raise ValueError
    return c
def brute(a,b):
    if not a or not b:return len(a)+len(b)
    return min(1+brute(a[1:],b),1+brute(a,b[1:]),(a[0]!=b[0])+brute(a[1:],b[1:]))
def edit_graph(a,b):
    w=len(b)+1
    edges=[]
    for i in range(len(a)+1):
        for j in range(w):
            u=i*w+j
            if i<len(a):edges.append((u,u+w,1))
            if j<w-1:edges.append((u,u+1,1))
            if i<len(a) and j<w-1:edges.append((u,u+w+1,int(a[i]!=b[j])))
    c,path=shortest(u+1,edges,0,u)
    return c,''.join('I' if y-x==1 and w>1 else 'D' if y-x==w else 'M' if a[x//w]==b[x%w] else 'R' for x,y in zip(path,path[1:]))
def seam_graph(e):
    w=len(e[0])
    t=len(e)*w+1
    edges=[(0,j+1,x) for j,x in enumerate(e[0])]
    for i,row in enumerate(e[1:],1):
        for j,x in enumerate(row):
            for k in range(max(0,j-1),min(w,j+2)):
                edges.append(((i-1)*w+k+1,i*w+j+1,x))
    edges.extend((t-j-1,t,0) for j in range(w))
    c,path=shortest(t+1,edges,0,t)
    return c,[(x-1)%w for x in path[1:-1]]
def measure(fn,*args):
    tracemalloc.start()
    t=time.perf_counter()
    value=fn(*args)
    res=[time.perf_counter()-t,tracemalloc.get_traced_memory()[1]]
    tracemalloc.stop()
    return res
def wave(freq,seed,noise):
    r=random.Random(seed)
    a=[math.sin(freq*math.pi*i/23) for i in range(24)]
    b=[math.sin(freq*math.pi*(j/30)**1.4)+(r.gauss(0,noise) if 10<=j<17 else 0) for j in range(31)]
    return [[(x-y)**2 for y in b] for x in a]
def sensitivity(a,b):
    return sum(abs(x-y) for row,col in zip(a,b) for x,y in zip(row,col))/(len(a)*len(a[0]))
if __name__=='__main__':
    import torch
    data=dict(waves=[],gpu=[],curve=[],errors=[])
    words=[''.join(s) for n in range(5) for s in itertools.product('ab',repeat=n)]
    for a,b in itertools.product(words,repeat=2):
        for fn in (edit,edit_graph):
            c,ops=fn(a,b)
            assert replay(a,b,ops)==c==brute(a,b)
    e=[[abs(j-10-i//3) for j in range(30)] for i in range(20)]
    assert seam(e)==seam_graph(e)
    data.update(pattern=e,path=seam(e)[1],deleted=[row[:j]+row[j+1:] for row,j in zip(e,seam(e)[1])])
    data['measurements']=[measure(f,'ab'*150,'ba'*150) for f in (edit,edit_graph)]+[measure(f,e) for f in (seam,seam_graph)]
    data['candidate_count']=3*300**2+600
    for i in range(-50,51):
        data['curve'].append([i/50,dtw([[0,i/50],[2,0]])])
    for gamma in (.01,1.):
        c=[[1000.,0.,2.],[0.,0.,1000.]]
        g=gradient(c,gamma)
        for i,j in itertools.product(range(2),range(3)):
            x=c[i][j]
            h=1e-5
            c[i][j]=x+h
            a=soft_dtw(c,gamma)
            c[i][j]=x-h
            d=(a-soft_dtw(c,gamma))/(2*h)
            c[i][j]=x
            data['errors'].append([gamma,i,j,d,g[i][j],abs(d-g[i][j]),abs(d-g[i][j])/max(1e-12,abs(d))])
        data['measurements'].append(measure(gradient,[[.2]*96 for _ in range(64)],gamma))
    for freq,gamma,noise in itertools.product((2,8),(.01,.1,1.),(.02,.2)):
        clean=wave(freq,0,0)
        base=gradient(clean,gamma)
        noisy=[wave(freq,i,noise) for i in range(10)]
        for seed,c in enumerate(noisy):
            data['waves'].append([freq,gamma,noise,seed,sensitivity(base,gradient(c,gamma))])
        if freq==2:
            _,grad=align_gpu(torch.tensor([clean,*noisy],device='cuda'),gamma)
            gs=grad.cpu().tolist()
            data['gpu'].append([gamma,noise,[sensitivity(gs[0],g) for g in gs[1:]]])
    from gpu import measure as benchmark
    data['fixed']=[]
    for shape in [(1,32,48),(6,16,16),(3,16,32)]:
        x=torch.rand(shape,generator=torch.Generator().manual_seed(7)).cuda()
        data['fixed'].append([shape,benchmark(lambda:align_gpu(x,.1))])
    for m,n in [(1,1),(1,7),(7,11),(2,2)]:
        x=torch.rand((3,m,n),generator=torch.Generator().manual_seed(7)).cuda()
        x[0]=0
        a=align_gpu(x,1.)
        b=align_gpu(x.flip(0),1.)
        x[1]+=1
        c=align_gpu(x,1.)
        for u,v,w in zip(a,b,c):
            torch.testing.assert_close(u,v.flip(0))
            torch.testing.assert_close(u[::2],w[::2])
    (root/('recheck' if '--recheck' in sys.argv else 'results')/'paths.json').write_text(json.dumps(data))
