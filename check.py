"""Check the handouts or run selected public examples."""
import argparse
import inspect
import math
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from gpu import load as gpu_interface
graph = {"out": ("add", "u", "x"), "u": ("mul", "x", "x")}
inputs = {"x": 2.0, "y": 1.0}
CASES = {
    1: [
        ("edit", ("", ""), (0, "")),
        ("edit", ("", "xy"), (2, "II")),
        ("edit", ("book", "back"), (2, "MRRM")),
        ("seam", ([[4], [-2]],), (2, [0, 0])),
        ("seam", ([[0, 8, 7], [3, 2, 0]],), (2, [0, 1])),
        ("shortest", (3, [(2, 0, -1), (0, 1, 2), (2, 1, 4)], 2, 1), (1, [2, 0, 1])),
        ("shortest", (2, [], 1, 0), (math.inf, [])),
        ("dtw", ([[1, 3], [4, 2]],), 3),
        ("dtw", ([[1, 2, 4]],), 7),
        ("soft_dtw", ([[5]], 1.0), 5.0),
        ("soft_dtw", ([[0, 0], [0, 0]], 1.0), -1.0986122886681098),
        ("soft_dtw", ([[1]], 0), ValueError),
        ("gradient", ([[5]], 0.5), [[1.0]]),
        ("gradient", ([[1, 2]], 1.0), [[1.0, 1.0]]),
    ],
    2: [
        ("search", (0, 0, lambda _: [], 0, "bfs"), ([0], 0)),
        ("search", (0, 1, lambda v: [v + 1], 0, "bfs"), ([], 0)),
        ("search", (0, 2, lambda v: [v + 1], 2, "bfs"), ([0, 1, 2], 2)),
        ("search", (0, 1, lambda v: [v, v, 1], 1, "bfs"), ([0, 1], 1)),
        ("search", (0, 1, lambda _: [], 3, "bfs"), ([], 1)),
        ("search", (0, 0, lambda _: [], 0, "astar"), ([0], 0)),
        ("search", (0, 0, lambda _: [], 0, "beam"), ([0], 0)),
    ],
    3: [
        ("evaluate", (graph, inputs, "out"), 6),
        ("evaluate", ({"a": ("add", "a", "x")}, inputs, "a"), ValueError),
        ("gradients", (graph, inputs, "out"), {"x": 5.0, "y": 0.0}),
        ("evaluate", ({}, inputs, "x"), 2.0),
        ("evaluate", ({"a": ("add", "x", "z")}, inputs, "a"), ValueError),
        ("evaluate", ({"a": ("mul", "a", "a")}, inputs, "x"), 2.0),
        ("gradients", ({"a": ("mul", "x", "x")}, {"x": -2.0}, "a"), {"x": -4.0}),
        ("profile", (graph, inputs, "out", None, "all"), ({"x": 5., "y": 0.}, 1, 2)),
    ],
    4: [
        ("stats", (iter([1, 3]),), (2, 2.0, 1.0)),
        ("weighted", (iter([[(1000, 1)], [], [(1000, 3)]]),), 2.0),
        ("weighted", (iter([]),), ValueError),
        ("stats", (iter([]),), ValueError),
        ("stats", (iter([42]),), (1, 42., 0.)),
        ("weighted", (iter([[], [(-1000, 4)], [], [(-1000, -2)]]),), 1.),
        ("attention", ([[0.]], [[1.], [2.]], [[1., 3.], [3., 5.]], 1), [[2., 4.]]),
        ("attention", ([[1.]], [[0.], [1.]], [[0.], [1.]], 3), [[0.73105857863]]),
    ],
    5: [
        ("sample", (iter([3]), 0, 7), []),
        ("sample", (iter([4, 4]), 3, 0), [4, 4]),
        ("sample", (iter([]), 2, 1), []),
        ("sample", (iter([0]), -1, 1), ValueError),
        ("sample", (iter([7, 7, 7]), 2, 7), [7, 7]),
        ("distinct", (iter([]), 256, 0, "own"), 0),
        ("distinct", (iter([]), 256, 0, "hll"), 0),
    ],
}


def matches(actual, expected):
    if isinstance(expected, (list, tuple)):
        return (isinstance(actual, type(expected)) and len(actual) == len(expected)
                and all(matches(a, b) for a, b in zip(actual, expected)))
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(matches(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, (float, int)):
        return math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-7)
    return actual == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=int, choices=CASES, nargs="?")
    project = parser.parse_args().project
    failures = 0
    for number, cases in CASES.items():
        if project and project != number:
            continue
        folder = ROOT / f"p{number}"
        gpu_interface(number)
        (folder / "README.md").read_text(encoding="utf-8")
        namespace = runpy.run_path(str(folder / "starter.py"))
        for index, (name, args, expected) in enumerate(cases, 1):
            fn = namespace[name]
            inspect.signature(fn).bind(*args)
            if not project:
                continue
            label = f"{index:02} {name}"
            try:
                result = fn(*args)
                if expected is ValueError or not matches(result, expected):
                    raise AssertionError(f"expected {expected!r}, got {result!r}")
            except NotImplementedError:
                print("TODO", label)
                failures += 1
                continue
            except Exception as error:
                if expected is not ValueError or not isinstance(error, ValueError):
                    print("FAIL", label, repr(error))
                    failures += 1
                    continue
            print("PASS", label)
        if not project:
            print(f"OK p{number} | interfaces only | {len(cases)} CPU examples + GPU signature")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
