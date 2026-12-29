"""P5 exploration and a predeclared, frozen holdout selection."""
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import runpy
import subprocess
import sys

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gpu import measure
impl=runpy.run_path(str(ROOT/'p5/starter.py'))


def dataset(kind):
    g=torch.Generator().manual_seed(42)
    if kind=='gaussian':
        db=torch.randn((8192,256),generator=g)
        q=torch.randn((128,256),generator=g)
    else:
        centers=torch.randn((32,256),generator=g)
        di=torch.randint(32,(8192,),generator=g)
        qi=torch.randint(32,(128,),generator=g)
        db=centers[di]+.1*torch.randn((8192,256),generator=g)
        q=centers[qi]+.1*torch.randn((128,256),generator=g)
    return db.cuda(),q.cuda()


def exact(q,db):
    distance=torch.cdist(q,db,p=2,compute_mode='donot_use_mm_for_euclid_dist')
    order=torch.argsort(distance,dim=1,stable=True)
    return order[:,:11],distance.gather(1,order[:,:11])


def main():
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    torch.set_grad_enabled(False)
    gpu=torch.cuda.get_device_properties(0)
    path=ROOT/('recheck' if '--recheck' in sys.argv else 'results')/'p5_gpu.json'
    if path.exists(): raise SystemExit('Use a fresh results directory; do not tune on holdout')
    data={'metadata':{'gpu':gpu.name,'gpu_total_bytes':gpu.total_memory,'torch':torch.__version__,
          'compiled_cuda':torch.version.cuda,'python':platform.python_version(),
          'driver':subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.splitlines()[0],
          'device_shared':True,'data_seed':42,'exploration_seeds':[0,1,2,3],'holdout_seed':4,
          'dtype':'float32','warmup':3,'repeats':10,'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
          'projection_dimensions':[32,64,128],'max_index_plus_projection_bytes':5*1024*1024,
          'minimum_mean_exploration_recall':.7,'selection':'smallest dimension meeting both constraints, otherwise evaluate largest within memory once for diagnosis only',
          'source_sha256':hashlib.sha256((ROOT/'p5/starter.py').read_bytes()).hexdigest(),
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'command':'python experiments/p5_gpu.py'},'exploration':[],'selection':{},'holdout':[],'exact':[]}
    rng=random.Random(13579)
    pairs=[(rng.randrange(8192),rng.randrange(8192)) for _ in range(1000)]
    pairs=[(a,b if b!=a else (b+1)%8192) for a,b in pairs]
    a=torch.tensor([x[0] for x in pairs],device='cuda')
    b=torch.tensor([x[1] for x in pairs],device='cuda')
    datasets={}
    for kind in ('gaussian','clustered'):
        db,q=dataset(kind)
        ids,dists=exact(q,db)
        truth=ids[:,:10].cpu()
        gaps=(dists[:,10]-dists[:,9]).cpu().tolist()
        cpu_dist=torch.cdist(q[:8].cpu().double(),db.cpu().double())
        assert torch.equal(cpu_dist.argsort(stable=True)[:,:10],truth[:8])
        original=(db[a]-db[b]).norm(dim=1)
        exact_record={'dataset':kind,'method':'exact',**measure(lambda:exact(q,db),warmup=3,repeats=10)}
        data['exact'].append(exact_record)
        datasets[kind]=(db,q,truth,gaps,original)
        del ids,dists
        path.write_text(json.dumps(data,indent=2)+'\n')
        print(f'{kind} exact median_ms={exact_record["median_ms"]}',flush=True)
    def run(kind,dim,seed):
        db,q,truth,gaps,original=datasets[kind]
        gen=torch.Generator().manual_seed(seed)
        proj=(torch.randn((256,dim),generator=gen)/math.sqrt(dim)).cuda()
        index=impl['build_index'](db,proj)
        predicted=impl['query_index'](q,proj,index,10).cpu()
        overlap=(predicted[:,:,None]==truth[:,None,:]).any(dim=2).sum(dim=1).double()/10
        projected=(index[a]-index[b]).norm(dim=1)
        distortion=((projected-original).abs()/original).cpu()
        local=((q[:,None]-db[truth]).norm(dim=2))
        projected_local=((q@proj)[:,None]-index[truth]).norm(dim=2)
        local_error=((local-projected_local).abs()/local).mean(1).cpu().tolist()
        worst=sorted(range(len(overlap)),key=lambda i:(overlap[i].item(),i))[:2]
        row={'dataset':kind,'dimension':dim,'projection_seed':seed,
             'index_bytes':index.numel()*index.element_size(),'projection_bytes':proj.numel()*proj.element_size(),
             'query_and_db_input_bytes':(q.numel()+db.numel())*q.element_size(),
             'mean_recall_at_10':overlap.mean().item(),'recall_by_query':overlap.tolist(),
             'neighbor_error':local_error,'gap_10_11_by_query':gaps,'distance_relative_errors':distortion.tolist(),
             'worst_examples':[{'query':i,'recall':overlap[i].item(),'true':truth[i].tolist(),
                                 'predicted':predicted[i].tolist()} for i in worst]}
        del predicted,overlap,projected,distortion
        row['build']=measure(lambda:impl['build_index'](db,proj),warmup=3,repeats=10)
        row['query_reused_index']=measure(lambda:impl['query_index'](q,proj,index,10),warmup=3,repeats=10)
        del index
        row['one_shot']=measure(lambda:impl['retrieve_gpu'](q,db,proj,10),warmup=3,repeats=10)
        return row
    for kind in ('gaussian','clustered'):
      for dim in (32,64,128):
       for seed in (0,1,2,3):
        row=run(kind,dim,seed)
        data['exploration'].append(row)
        path.write_text(json.dumps(data,indent=2)+'\n')
        print(f'explore {kind} d={dim} seed={seed} recall={row["mean_recall_at_10"]:.4f}',flush=True)
    for kind in ('gaussian','clustered'):
        qualifying=[]
        for dim in (32,64,128):
            rows=[r for r in data['exploration'] if r['dataset']==kind and r['dimension']==dim]
            mean=sum(r['mean_recall_at_10'] for r in rows)/len(rows)
            if mean>=.7 and rows[0]['index_bytes']+rows[0]['projection_bytes']<=5*1024*1024:
                qualifying.append(dim)
        data['selection'][kind]={'dimension':min(qualifying) if qualifying else 128,'decision':'test_holdout' if qualifying else 'reject'}
    # Persist the frozen decision before the holdout projection is generated.
    path.write_text(json.dumps(data,indent=2)+'\n')
    if '--explore-only' in sys.argv: return
    for kind in ('gaussian','clustered'):
        dim=data['selection'][kind]['dimension']
        if dim is not None:
            row=run(kind,dim,4)
            row['accepted']=data['selection'][kind]['decision']=='test_holdout' and row['mean_recall_at_10']>=.7
            data['holdout'].append(row)
            path.write_text(json.dumps(data,indent=2)+'\n')
            print(f'holdout {kind} d={dim} recall={row["mean_recall_at_10"]:.4f}',flush=True)


if __name__=='__main__': main()
