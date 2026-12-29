"""Reference search policies for project 2."""
from collections import deque
import heapq
import itertools


def search(start, goal, neighbors, budget, mode, **options):
    if budget < 0:
        raise ValueError('budget must be nonnegative')
    if mode not in {'bfs', 'astar', 'beam'}:
        raise ValueError('unknown search mode')
    metrics = options.get('metrics')
    if metrics is not None:
        metrics.clear()
        metrics.update(expanded=0, evaluations=0, peak_candidates=1, batch_sizes=[], stop_reason=None)
    if start == goal:
        if metrics is not None:
            metrics['stop_reason'] = 'found'
        return [start], 0
    if mode != 'bfs':
        h = options['h']
        h_batch = options.get('h_batch')
        def score(state):
            if metrics is not None:
                metrics['evaluations'] += 1
                metrics['batch_sizes'].append(1)
            return h(state)
    if mode == 'beam':
        width = options['width']
        if width < 1:
            raise ValueError('width must be positive')
    root = object()
    parent = {start: root}
    def path(state):
        result = []
        while state is not root:
            result.append(state)
            state = parent[state]
        return result[::-1]
    used = 0
    def done(result, reason):
        if metrics is not None:
            metrics['expanded'] = used
            metrics['stop_reason'] = reason
        return result, used
    def peak(size):
        if metrics is not None:
            metrics['peak_candidates'] = max(metrics['peak_candidates'], size)
    if mode == 'bfs':
        queue = deque([start])
        while queue and used < budget:
            state = queue.popleft()
            successors = neighbors(state)
            used += 1
            for child in successors:
                if child not in parent:
                    parent[child] = state
                    if child == goal:
                        return done(path(child), 'found')
                    queue.append(child)
                    peak(len(queue))
        return done([], 'budget' if queue and used >= budget else 'exhausted')
    if mode == 'astar':
        order = itertools.count()
        best = {start: 0}
        heap = [(score(start), next(order), 0, start)]
        while heap:
            _, _, distance, state = heapq.heappop(heap)
            if distance != best[state]:
                continue
            if state == goal:
                return done(path(state), 'found')
            if used >= budget:
                return done([], 'budget')
            children = neighbors(state)
            used += 1
            for child in children:
                new = distance + 1
                if new < best.get(child, float('inf')):
                    best[child] = new
                    parent[child] = state
                    heapq.heappush(heap, (new + score(child), next(order), new, child))
                    peak(len(heap))
        return done([], 'exhausted')
    current = [start]
    seen = {start}
    while current and used < budget:
        candidates = []
        interrupted = False
        for state in current:
            if used >= budget:
                interrupted = True
                break
            children = neighbors(state)
            used += 1
            for child in children:
                if child not in seen:
                    seen.add(child)
                    parent[child] = state
                    if child == goal:
                        return done(path(child), 'found')
                    candidates.append(child)
        peak(len(candidates))
        if interrupted:
            return done([], 'budget')
        if candidates and h_batch is not None:
            scores = list(h_batch(candidates))
            if len(scores) != len(candidates):
                raise ValueError('h_batch returned the wrong number of scores')
            if metrics is not None:
                metrics['evaluations'] += len(candidates)
                metrics['batch_sizes'].append(len(candidates))
            current = [state for _, state in sorted(zip(scores, candidates), key=lambda x: x[0])[:width]]
        else:
            current = sorted(candidates, key=score)[:width]
    return done([], 'budget' if current and used >= budget else 'frontier_empty')


def score_gpu(x, w1, w2):
    import torch
    return (torch.relu(x @ w1) @ w2).squeeze(-1)
