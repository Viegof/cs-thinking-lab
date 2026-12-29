"""Frozen replay and online beam. Run from the repository root."""
from p2_cpu import ROOT, GOAL, neighbors, starts, manhattan, search
import torch, json, sys, time, statistics
sys.path.insert(0,str(ROOT))
from gpu import measure
from p2.starter import score_gpu

torch.set_num_threads(1)
torch.manual_seed(7)
w=torch.randn(81,128)
v=torch.randn(128,1)
W,V=w.cuda(),v.cuda()
eye=torch.eye(9)
def encode(states):
    return eye[torch.tensor(states)].flatten(1)
trace=[]
def collect(s):
    trace.append(s)
    return manhattan(s)
for _,_,s in starts():
    search(s,GOAL,neighbors,128,'beam',width=8,h=collect)
states=(trace*(4096//len(trace)+1))[:4096]
x=encode(states)
X=x.cuda()
ref=(torch.nn.functional.linear(torch.nn.functional.linear(x.double(),w.double().T).relu(),v.double().T)).flatten()
data=dict(seed=7,shared=True,gpu=torch.cuda.get_device_name(),torch=torch.__version__,trace=states,replay=[],online=[])
def record(fn,gpu):
    if gpu: return measure(fn,1,3)
    fn()
    ms=[]
    for _ in range(3):
        t=time.perf_counter()
        fn()
        ms.append((time.perf_counter()-t)*1000)
    return dict(ms=ms,median_ms=statistics.median(ms))
for device,z,a,b in [('cpu',x,w,v),('cuda',X,W,V)]:
    for size in (1,32,256):
        def replay():
            return torch.cat([score_gpu(part,a,b) for part in z.split(size)])
        y=replay().cpu().double()
        assert torch.isfinite(y).all()
        def order(t):
            return t.view(-1,32).argsort(stable=True)
        changed=(order(y)[:,:8].sort().values!=order(ref)[:,:8].sort().values).any(1)
        row=dict(device=device,size=size,error=float((y-ref).abs().max()),
                 rank_changes=int((order(y)!=order(ref)).sum()),changed_sets=int(changed.sum()),
                 tied=int((ref.view(-1,32).sort().values.diff()==0).sum()),**record(replay,device=='cuda'))
        print(row,flush=True)
        data['replay'].append(row)
for steps,seed,s in starts():
    for mode in ('cpu','single','batch','transfer_only'):
        metrics={}
        scores=[]
        def batch(states):
            z=encode(states)
            if mode=='transfer_only': z=z.cuda().cpu()
            if mode in ('cpu','transfer_only'): return score_gpu(z,w,v).tolist()
            return score_gpu(z.cuda(),W,V).tolist()
        def solve():
            return search(s,GOAL,neighbors,128,'beam',width=8,metrics=metrics,
                          h=lambda t:batch([t])[0],h_batch=None if mode=='single' else batch)
        path,calls=solve()
        timing=record(solve,mode!='cpu')
        data['online'].append(dict(mode=mode,steps=steps,seed=seed,path=path,**metrics,**timing))
(ROOT/('recheck' if '--recheck' in sys.argv else 'results')/'p2_gpu.json').write_text(json.dumps(data))
