"""P1 soft-DTW GPU measurements; preserve each completed configuration."""
import hashlib
import json
from pathlib import Path
import platform
import runpy
import statistics
import subprocess
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpu import measure
ref = runpy.run_path(str(ROOT/'p1/starter.py'))


def cpu_batch(cost, gamma):
    vals, grads = [], []
    for sample in cost:
        c = sample.tolist()
        vals.append(ref['soft_dtw'](c,gamma))
        grads.append(ref['gradient'](c,gamma))
    return torch.tensor(vals,dtype=torch.float64),torch.tensor(grads,dtype=torch.float64)


def gpu_individual(cost,gamma):
    result = [ref['align_gpu'](cost[i:i+1],gamma) for i in range(cost.shape[0])]
    return torch.cat([x[0] for x in result]),torch.cat([x[1] for x in result])


def host_transfer(cost,gamma):
    x = cost.cuda()
    values, gradients = ref['align_gpu'](x,gamma)
    return values.cpu(), gradients.cpu()


def measure_cpu(fn):
    for _ in range(3): fn()
    times=[]
    for _ in range(10):
        t=time.perf_counter()
        value=fn()
        times.append(1000*(time.perf_counter()-t))
        del value
    return {'ms':times,'median_ms':statistics.median(times),'warmup':3,'repeats':10}


def main():
    repeats=3 if '--recheck' in sys.argv else 10
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    torch.set_grad_enabled(False)
    gpu=torch.cuda.get_device_properties(0)
    output=ROOT/('recheck' if '--recheck' in sys.argv else 'results')/'p1_gpu.json'
    data={'metadata':{'gpu':gpu.name,'gpu_total_bytes':gpu.total_memory,'torch':torch.__version__,
          'compiled_cuda':torch.version.cuda,'python':platform.python_version(),
          'driver':subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.splitlines()[0],
          'device_shared':True,'seed':7,'dtype':'float32','warmup':3,'repeats':repeats,
          'validation':'all entries compared with CPU float64 implementation; independent path and autograd tests separate',
          'source_sha256':hashlib.sha256((ROOT/'p1/starter.py').read_bytes()).hexdigest(),
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'command':'python experiments/p1_gpu.py'},'cases':[]}
    for m,n in ((16,16),(32,48)):
      for b in (1,8,32):
       for gamma in (.1,1.):
        gen=torch.Generator().manual_seed(7)
        cpu=torch.rand((b,m,n),generator=gen)
        expected=cpu_batch(cpu,gamma)
        gpu_cost=cpu.cuda()
        variants=[('cpu',lambda:cpu_batch(cpu,gamma)),('gpu_individual',lambda:gpu_individual(gpu_cost,gamma)),
                  ('gpu_batch',lambda:ref['align_gpu'](gpu_cost,gamma)),('gpu_batch_with_transfer',lambda:host_transfer(cpu,gamma))]
        for method,fn in variants:
            row={'batch':b,'m':m,'n':n,'gamma':gamma,'method':method,'input_bytes':cpu.numel()*cpu.element_size()}
            try:
                result=fn()
                check=[x.detach().cpu().double() for x in result]
                row['max_abs_errors']=[float((x-y).abs().max()) for x,y in zip(check,expected)]
                row['max_rel_errors']=[float(((x-y).abs()/y.abs().clamp_min(1e-12)).max()) for x,y in zip(check,expected)]
                row['finite']=all(torch.isfinite(x).all().item() for x in check)
                if not row['finite']: raise ValueError('non-finite result')
                del result,check
                if method=='cpu': row.update(measure_cpu(fn))
                else: row.update(measure(fn,warmup=3,repeats=repeats))
                row['alignments_per_second']=b*1000/row['median_ms']
                row['status']='ok'
            except torch.cuda.OutOfMemoryError as exc:
                row.update(status='oom',error=str(exc))
                torch.cuda.empty_cache()
            data['cases'].append(row)
            output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            print(f'{b=} {m=} {n=} {gamma=} {method=} {row["status"]} median_ms={row.get("median_ms")}',flush=True)
        del cpu,gpu_cost,expected
        torch.cuda.empty_cache()


if __name__=='__main__': main()
