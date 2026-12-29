"""P3 tensor-chain GPU measurements with independent autograd comparison."""
import hashlib
import json
import math
from pathlib import Path
import platform
import runpy
import subprocess
import sys

import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpu import measure
chain = runpy.run_path(str(ROOT/'p3/starter.py'))['chain_gpu']


def framework(x, weights):
    with torch.enable_grad():
        xx = x.detach().requires_grad_()
        ww = weights.detach().requires_grad_()
        y = xx
        for w in ww:
            y = torch.tanh(y @ w)
        loss = y.mean()
        dx, dw = torch.autograd.grad(loss, (xx, ww))
    return loss.detach(), dx.detach(), dw.detach()


def counted(fn):
    count = 0
    tanh = torch.tanh
    def wrapper(*args, **kwargs):
        nonlocal count
        count += 1
        return tanh(*args, **kwargs)
    try:
        torch.tanh = wrapper
        result = fn()
        torch.cuda.synchronize()
        del result
    finally:
        torch.tanh = tanh
    return count


def main():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required')
    gpu = torch.cuda.get_device_properties(0)
    target = ROOT/('recheck' if '--recheck' in sys.argv else 'results')/'p3_gpu.json'
    data = {'metadata': {'gpu':gpu.name,'gpu_total_bytes':gpu.total_memory,
            'torch':torch.__version__,'compiled_cuda':torch.version.cuda,'python':platform.python_version(),
            'driver':subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.splitlines()[0],
            'device_shared':True,'seed':7,'dtype':'float32','matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
            'matmul_precision':torch.get_float32_matmul_precision(),'warmup':3,'repeats':10,
            'input_resident_in_peak_baseline':True,
            'source_sha256':hashlib.sha256((ROOT/'p3/starter.py').read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'validation':'same inputs against framework autograd; separate double-precision CPU micro test',
            'command':'python experiments/p3_gpu.py'},'cases':[]}
    for depth in (8,32,64):
        for batch in (128,256):
            gen = torch.Generator(device='cpu').manual_seed(7)
            x = torch.randn((batch,128),generator=gen).cuda()
            w = (torch.randn((depth,128,128),generator=gen)/math.sqrt(128)).cuda()
            expected = tuple(y.cpu().double() for y in framework(x,w))
            variants = [('framework',lambda:framework(x,w)),('all',lambda:chain(x,w,'all')),
                        ('limited',lambda:chain(x,w,'limited'))]
            for method, fn in variants:
                row = {'depth':depth,'batch':batch,'d':128,'method':method,
                       'input_bytes':sum(a.numel()*a.element_size() for a in (x,w))}
                try:
                    output = fn()
                    selected = [a.detach().cpu().double() for a in output]
                    row['max_abs_errors'] = [float((a-b).abs().max()) for a,b in zip(selected,expected)]
                    row['max_rel_errors'] = [float(((a-b).abs()/b.abs().clamp_min(1e-12)).max()) for a,b in zip(selected,expected)]
                    row['finite'] = all(torch.isfinite(a).all().item() for a in output)
                    if not row['finite']:
                        raise ValueError('non-finite result')
                    del output, selected
                    torch.cuda.synchronize()
                    row['tanh_calls_actual'] = counted(fn)
                    row['recomputed_forward_ops'] = row['tanh_calls_actual']-depth
                    row['forward_cache_bytes_expected'] = None if method == 'framework' else (depth if method == 'all' else 1)*batch*128*4
                    row.update(measure(fn,warmup=3,repeats=10))
                    row['status']='ok'
                except torch.cuda.OutOfMemoryError as exc:
                    row.update(status='oom', error=str(exc))
                    torch.cuda.empty_cache()
                data['cases'].append(row)
                target.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
                print(f'{depth=} {batch=} {method=} {row["status"]} median_ms={row.get("median_ms")}',flush=True)
            del x,w,expected
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
