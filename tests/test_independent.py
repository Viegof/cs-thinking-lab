import itertools
import math
from pathlib import Path
import random
import runpy
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]
p1 = runpy.run_path(str(ROOT / 'p1/starter.py'))
p4 = runpy.run_path(str(ROOT / 'p4/starter.py'))


def path_costs(c, i=0, j=0):
    if i == len(c)-1 and j == len(c[0])-1:
        return [c[i][j]]
    result = []
    for di, dj in ((1, 0), (0, 1), (1, 1)):
        if i+di < len(c) and j+dj < len(c[0]):
            result.extend(c[i][j]+v for v in path_costs(c, i+di, j+dj))
    return result


class IndependentTests(unittest.TestCase):
    def test_soft_dtw_path_enumeration_and_finite_difference(self):
        rng = random.Random(7)
        for m, n in ((1, 1), (1, 4), (3, 2), (3, 3)):
            for gamma in (0.1, 1.0):
                c = [[rng.uniform(-2, 2) for _ in range(n)] for _ in range(m)]
                costs = path_costs(c)
                minimum = min(costs)
                baseline = minimum-gamma*math.log(sum(math.exp(-(x-minimum)/gamma) for x in costs))
                self.assertAlmostEqual(p1['soft_dtw'](c, gamma), baseline, places=11)
                self.assertAlmostEqual(p1['dtw'](c), minimum, places=11)
                g = p1['gradient'](c, gamma)
                for i in range(m):
                    for j in range(n):
                        h = 1e-5
                        plus = [row[:] for row in c]
                        minus = [row[:] for row in c]
                        plus[i][j] += h
                        minus[i][j] -= h
                        d = (p1['soft_dtw'](plus, gamma)-p1['soft_dtw'](minus, gamma))/(2*h)
                        self.assertAlmostEqual(g[i][j], d, delta=1e-7)

    def test_seam_exhaustive(self):
        rng = random.Random(8)
        for _ in range(20):
            a = [[rng.randrange(-4, 5) for _ in range(4)] for _ in range(4)]
            paths = [p for p in itertools.product(range(4), repeat=4)
                     if all(abs(x-y) <= 1 for x, y in zip(p, p[1:]))]
            expected = min(sum(a[i][x] for i, x in enumerate(p)) for p in paths)
            actual, path = p1['seam'](a)
            self.assertEqual(actual, expected)
            self.assertIn(tuple(path), paths)
            self.assertEqual(actual, sum(a[i][x] for i, x in enumerate(path)))

    def test_streaming_against_offline(self):
        rng = random.Random(9)
        xs = [rng.uniform(-100, 100) for _ in range(100)]
        n, mean, var = p4['stats'](iter(xs))
        self.assertEqual(n, len(xs))
        self.assertAlmostEqual(mean, statistics.mean(xs), places=12)
        self.assertAlmostEqual(var, statistics.pvariance(xs), places=10)
        pairs = [(rng.uniform(-1000, 1000), rng.uniform(-5, 5)) for _ in range(71)]
        maximum = max(x for x, _ in pairs)
        weights = [math.exp(x-maximum) for x, _ in pairs]
        expected = sum(w*y for w, (_, y) in zip(weights, pairs))/sum(weights)
        for width in (1, 8, 37, 100):
            blocks = (pairs[i:i+width] for i in range(0, len(pairs), width))
            self.assertAlmostEqual(p4['weighted'](blocks), expected, places=12)

    def test_attention_against_offline(self):
        rng = random.Random(7)
        q = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(7)]
        k = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(37)]
        v = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(37)]
        expected = []
        for query in q:
            scores = [sum(a*b for a, b in zip(query, key))/math.sqrt(8) for key in k]
            weights = [math.exp(x-max(scores)) for x in scores]
            expected.append([sum(w*row[j] for w, row in zip(weights, v))/sum(weights)
                             for j in range(3)])
        for width in (1, 8, 37, 64):
            result = p4['attention'](q, k, v, width)
            for actual, ref in zip(result, expected):
                for x, y in zip(actual, ref):
                    self.assertAlmostEqual(x, y, places=12)


if __name__ == '__main__':
    unittest.main()
