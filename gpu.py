"""CUDA preflight, public contract examples and synchronized timing."""
import argparse
import inspect
import json
import runpy
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABS = {
    1: ("align_gpu", 2),
    2: ("score_gpu", 3),
    3: ("chain_gpu", 3),
    4: ("attention_gpu", 4),
    5: ("retrieve_gpu", 4),
}


def load(number):
    fn, arity = LABS[number]
    implementation = runpy.run_path(str(ROOT / f"p{number}" / "starter.py"))[fn]
    inspect.signature(implementation).bind(*([None] * arity))
    return implementation


def measure(fn, warmup=3, repeats=10):
    """Synchronized wall time of fn() on the current CUDA device, discarding outputs."""
    import torch

    if warmup < 0 or repeats < 1:
        raise ValueError("Invalid measurement count")
    cuda = torch.cuda
    for _ in range(warmup):
        fn()
    cuda.synchronize()
    baseline = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        cuda.synchronize()
        durations.append(1000 * (time.perf_counter() - start))
        del result
    return dict(ms=durations, median_ms=statistics.median(durations),
                baseline_bytes=baseline, peak_extra_bytes=cuda.max_memory_allocated() - baseline,
                warmup=warmup, repeats=repeats)


def examples(torch, number):
    def t(values):
        return torch.tensor(values, device="cuda", dtype=torch.float32)

    if number == 1:
        yield (t([[[2.]], [[5.]]]), 1.), (t([2., 5.]), t([[[1.]], [[1.]]]))
        yield (t([[[0., 0.], [0., 0.]]]), 1.), (
            t([-1.09861229]), t([[[1., 0.33333333], [0.33333333, 1.]]]))
    elif number == 2:
        x = t([[int(i == j) for i in range(9) for j in range(9)]])
        w = torch.ones((81, 128), device="cuda", dtype=x.dtype)
        v = torch.ones((128, 1), device="cuda", dtype=x.dtype)
        yield (x, w, v), t([1152.])
        yield (x, -w, v), t([0.])
    elif number == 3:
        for policy in ("all", "limited"):
            yield (t([[0., 0.]]), t([[[1., 0.], [0., 1.]]]), policy), (
                t(0.), t([[0.5, 0.5]]), t([[[0., 0.], [0., 0.]]]))
    elif number == 4:
        for width in (1, 2):
            yield (t([[0.], [1.]]), t([[1.], [1.], [1.]]),
                   t([[1., 0.], [2., 2.], [3., 4.]]), width), t([[2., 2.], [2., 2.]])
    else:
        for query, order in [(0., [1, 2]), (2., [0, 2])]:
            yield (t([[query, 0.]]), t([[2., 0.], [-1., 2.], [1., 1.]]),
                   t([[1.], [0.]]), 2), torch.tensor([order], device="cuda", dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=int, choices=LABS)
    args = parser.parse_args()
    try:
        import torch
    except ImportError:
        raise SystemExit("PyTorch unavailable. See GPU.md")
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise SystemExit("NVIDIA CUDA unavailable. See GPU.md")
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    print(json.dumps(dict(torch=torch.__version__, cuda=torch.version.cuda,
                          gpu=device.name, bytes=device.total_memory)))
    if args.project is None:
        a = torch.ones((16, 16), device="cuda")
        torch.testing.assert_close(a @ a, torch.full_like(a, 16.))
        print(json.dumps(measure(lambda: a @ a)))
        return
    fn = load(args.project)
    failures = 0
    for i, (inputs, expected) in enumerate(examples(torch, args.project), 1):
        try:
            actual = fn(*inputs)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        except NotImplementedError:
            print(f"TODO p{args.project} GPU example {i} {fn.__name__}")
            failures += 1
        except Exception as error:
            print(f"FAIL p{args.project} GPU example {i}: {type(error).__name__}: {error}")
            failures += 1
        else:
            print(f"PASS p{args.project} GPU example {i}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
