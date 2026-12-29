from collections import deque
import math
from pathlib import Path
import random
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
LAB = {i: runpy.run_path(str(ROOT / f'p{i}/starter.py')) for i in (2,3,5)}


class MoreIndependentTests(unittest.TestCase):
    def test_p2_search_against_bfs_and_budget(self):
        rng = random.Random(19)
        for _ in range(30):
            n = 14
            graph = {i: [j for j in range(n) if rng.random() < .12] for i in range(n)}
            queue = deque([(0, 0)])
            seen = {0}
            expected = None
            while queue:
                node, depth = queue.popleft()
                if node == n-1:
                    expected = depth
                    break
                for child in graph[node]:
                    if child not in seen:
                        seen.add(child)
                        queue.append((child, depth+1))
            for mode, options in [('bfs', {}), ('astar', {'h': lambda _: 0})]:
                calls = []
                def neighbors(node):
                    calls.append(node)
                    return graph[node]
                path, used = LAB[2]['search'](0, n-1, neighbors, n*2, mode, **options)
                self.assertEqual(used, len(calls))
                self.assertEqual(len(path)-1 if path else None, expected)
                for a, b in zip(path, path[1:]):
                    self.assertIn(b, graph[a])
                calls.clear()
                _, used = LAB[2]['search'](0, n-1, neighbors, 2, mode, **options)
                self.assertLessEqual(used, 2)
                self.assertEqual(used, len(calls))
        result, _ = LAB[2]['search'](None, 'goal', lambda _: ['goal'], 1, 'bfs')
        self.assertEqual(result, [None, 'goal'])

    def test_p3_gradients_finite_difference_and_limits(self):
        rng = random.Random(7)
        for _ in range(20):
            inputs = {'x': rng.uniform(-1, 1), 'y': rng.uniform(-1, 1), 'unused': 2.0}
            names = ['x', 'y']
            nodes = {}
            for i in range(8):
                node = f'n{i}'
                a, b = rng.choice(names), rng.choice(names)
                nodes[node] = (rng.choice(['add', 'mul']), a, b)
                names.append(node)
            grad = LAB[3]['gradients'](nodes, inputs, 'n7')
            for name in inputs:
                plus, minus = dict(inputs), dict(inputs)
                plus[name] += 1e-5
                minus[name] -= 1e-5
                finite = (LAB[3]['evaluate'](nodes, plus, 'n7')-
                          LAB[3]['evaluate'](nodes, minus, 'n7'))/2e-5
                self.assertAlmostEqual(grad[name], finite, delta=1e-6)
            for policy, limit in [('all', None), ('keep', 50), ('recompute', 50)]:
                actual, peak, operations = LAB[3]['profile'](nodes, inputs, 'n7', limit, policy)
                self.assertEqual(actual, grad)
                self.assertLessEqual(peak, 50)
                self.assertGreaterEqual(operations, 1)
        nodes = {'a': ('add', 'x', 'x'), 'b': ('mul', 'a', 'a'), 'c': ('add', 'b', 'a')}
        with self.assertRaises(ValueError):
            LAB[3]['profile'](nodes, {'x': 1}, 'c', 0, 'recompute')
        chain = {f'n{i}': ('add', 'x' if i == 0 else f'n{i-1}', 'x') for i in range(2000)}
        self.assertEqual(LAB[3]['evaluate'](chain, {'x': 1}, 'n1999'), 2001)

    def test_p5_sampling_distribution_and_global_state(self):
        py_random_state = random.getstate()
        counts = [0]*10
        pairs = [[0]*10 for _ in range(10)]
        for seed in range(10000):
            chosen = LAB[5]['sample'](iter(range(10)), 3, seed)
            self.assertEqual(len(set(chosen)), 3)
            for a in chosen:
                counts[a] += 1
                for b in chosen:
                    if a < b:
                        pairs[a][b] += 1
        self.assertEqual(random.getstate(), py_random_state)
        self.assertLess(max(abs(c/10000-.3) for c in counts), .02)
        self.assertLess(max(abs(pairs[a][b]/10000-1/15) for a in range(10) for b in range(a+1,10)), .015)

    def test_p5_distinct_sanity(self):
        for method in ('own', 'hll'):
            for budget in (256,1024,4096):
                for seed in range(3):
                    values = list(range(1000))*2
                    estimate = LAB[5]['distinct'](iter(values), budget, seed, method)
                    self.assertTrue(math.isfinite(estimate))
                    self.assertLess(abs(estimate-1000)/1000, .35)
                    self.assertEqual(estimate, LAB[5]['distinct'](iter(reversed(values)), budget, seed, method))


if __name__ == '__main__':
    unittest.main()
