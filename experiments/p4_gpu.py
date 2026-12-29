"""P4 prescribed GPU measurements. Writes data incrementally after every case."""
import hashlib
import json
import math
from pathlib import Path
import platform
import runpy
import subprocess
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpu import measure
attention = runpy.run_path(str(ROOT/'p4/starter.py'))['attention_gpu']


def full(q,k,v):
    return torch.softmax(q @ k.T / math.sqrt(q.shape[-1]), dim=-1) @ v


def sdpa(q,k,v):
    return F.scaled_dot_product_attention(q[None,None], k[None,None], v[None,None])[0,0]


def main():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required')
    torch.set_grad_enabled(False)
    gpu = torch.cuda.get_device_properties(0)
    target = ROOT/('recheck' if '--recheck' in sys.argv else 'results')/'p4_gpu.json'
    data = {'metadata': {'gpu': gpu.name, 'gpu_total_bytes': gpu.total_memory,
              'torch': torch.__version__, 'compiled_cuda': torch.version.cuda,
              'python': platform.python_version(), 'device_shared': True, 'seed': 7,
              'dtype': 'float32', 'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
              'matmul_precision': torch.get_float32_matmul_precision(),
              'driver': subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                      capture_output=True, text=True, check=True).stdout.splitlines()[0],
              'source_sha256': hashlib.sha256((ROOT/'p4/starter.py').read_bytes()).hexdigest(),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'command': 'python experiments/p4_gpu.py', 'warmup': 3, 'repeats': 10,
              'validation': '8 fixed query rows compared with CPU float64 full-matrix softmax',
              'input_resident_in_peak_baseline': True, 'sdpa_backend': 'automatic'}, 'cases': []}
    for m in (1, 256, 1024, 2048):
        for n in (256, 1024, 2048):
            if m != 1 and m != n:
                continue
            gen = torch.Generator(device='cpu').manual_seed(7)
            qcpu = torch.randn((m,64), generator=gen)
            kcpu = torch.randn((n,64), generator=gen)
            vcpu = torch.randn((n,64), generator=gen)
            q,k,v = qcpu.cuda(), kcpu.cuda(), vcpu.cuda()
            rows = list(range(min(8,m)))
            reference = full(qcpu[rows].double(), kcpu.double(), vcpu.double())
            resident_bytes = sum(x.numel()*x.element_size() for x in (q,k,v))
            variants = [('full', None, lambda: full(q,k,v)),
                        ('sdpa_auto', None, lambda: sdpa(q,k,v))]
            variants += [('blocked', block, lambda block=block: attention(q,k,v,block)) for block in (32,128,256)]
            for name, block, fn in variants:
                row = {'m': m, 'n': n, 'd':64, 'v':64, 'method':name, 'block':block,
                       'input_bytes': resident_bytes, 'checked_rows':rows}
                try:
                    with torch.inference_mode():
                        out = fn()
                        selected = out[rows].double().cpu()
                        if not torch.isfinite(out).all().item():
                            raise ValueError('non-finite result')
                        error = (selected-reference).abs()
                        row['max_abs_error'] = error.max().item()
                        row['max_rel_error'] = (error/reference.abs().clamp_min(1e-12)).max().item()
                        del out, selected, error
                        torch.cuda.synchronize()
                        measurement = measure(fn, warmup=3, repeats=10)
                        row.update(measurement)
                        row['queries_per_second'] = 1000*m/row['median_ms']
                        row['status'] = 'ok'
                except torch.cuda.OutOfMemoryError as exc:
                    row.update(status='oom', error=str(exc))
                    torch.cuda.empty_cache()
                data['cases'].append(row)
                target.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
                print(f'{m=} {n=} {name=} {block=} {row["status"]} median_ms={row.get("median_ms")}', flush=True)
            del q,k,v,qcpu,kcpu,vcpu,reference
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
