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

EXTRA = {
    1: [('A','edit',('同','同'),(0,'M')),('B','seam',([[3,-2,4]],),(-2,[1])),
        ('C','shortest',(1,[],0,0),(0,[0])),('D','gradient',([[1]],-1),ValueError)],
    2: [('A','search',(None,2,lambda x:[2],1,'bfs'),([None,2],1)),
        ('B','search',(0,1,lambda x:[1],1,'astar'),([0,1],1),dict(h=lambda x:0)),
        ('B','search',(0,2,lambda x:[x+1],2,'beam'),([0,1,2],2),dict(h=lambda x:0,width=1))],
    3: [('A','evaluate',({'z':('mul','x','x')},inputs,'z'),4),
        ('B','gradients',({},inputs,'y'),{'x':0,'y':1}),
        ('C','profile',({},inputs,'x',None,'all'),({'x':1,'y':0},0,0))],
    4: [('A','stats',(iter([-2,0,2]),),(3,0,8/3)),
        ('B','weighted',(iter([[(0,0)],[(0,3),(0,6)]]),),3.),
        ('C','attention',([[0.],[0.]],[[1.],[2.],[3.]],[[0.],[0.],[9.]],2),[[3.],[3.]])],
    5: [('A','sample',(iter([6]*12),3,1),[6]*3)]
}

# One-based public example numbers. Levels without an entry need other evidence;
# in particular, GPU examples are run by gpu.py rather than by this CPU checker.
LEVEL_CASES = {
    1: {"A": (1, 2, 3), "B": (4, 5), "C": (6, 7),
        "D": (8, 9, 10, 11, 12, 13, 14)},
    2: {"A": (1, 2, 3, 4, 5), "B": (6, 7)},
    3: {"A": (1, 2, 4, 5, 6), "B": (3, 7), "C": (8,)},
    4: {"A": (1, 4, 5), "B": (2, 3, 6), "C": (7, 8)},
    5: {"A": (1, 2, 3, 4, 5), "C": (6, 7)},
}


OPTIONS = {}
for project_id, additions in EXTRA.items():
    for level_id, function, params, output, *kwargs in additions:
        CASES[project_id].append((function, params, output))
        index = len(CASES[project_id])
        LEVEL_CASES[project_id][level_id] += (index,)
        OPTIONS[project_id, index] = kwargs[0] if kwargs else {}


def matches(actual, expected):
    if isinstance(expected, (list, tuple)):
        return (isinstance(actual, type(expected)) and len(actual) == len(expected)
                and all(matches(a, b) for a, b in zip(actual, expected)))
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(matches(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, (float, int)):
        return type(actual) in (int, float) and math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-7)
    return actual == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=int, choices=CASES, nargs="?")
    parser.add_argument("--level", type=str.upper, choices="ABCDEF",
                        help="run the selected level's public CPU examples")
    args = parser.parse_args()
    project, level = args.project, args.level
    if level and not project:
        parser.error("--level requires a project number")
    if level == "F" and project != 1:
        parser.error("only project 1 has level F")
    failures = 0
    for number, cases in CASES.items():
        if project and project != number:
            continue
        folder = ROOT / f"p{number}"
        gpu_interface(number)
        (folder / "README.md").read_text(encoding="utf-8")
        namespace = runpy.run_path(str(folder / "starter.py"))
        for index, (name, args, expected) in enumerate(cases, 1):
            if level and index not in LEVEL_CASES[number].get(level, ()):
                continue
            fn = namespace[name]
            options = OPTIONS.get((number, index), {})
            inspect.signature(fn).bind(*args, **options)
            if not project:
                continue
            label = f"{index:02} {name}"
            try:
                result = fn(*args, **options)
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
        elif level and not LEVEL_CASES[number].get(level):
            print(f"p{number} {level}: no public CPU examples; consult the handout for required evidence")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
