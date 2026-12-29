"""Reference implementation for project 1."""
from collections import deque
import math


def edit(a, b):
    m, n = len(a), len(b)
    dist = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dist[i][0] = i
    for j in range(n + 1):
        dist[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dist[i][j] = min(dist[i-1][j] + 1, dist[i][j-1] + 1,
                             dist[i-1][j-1] + (a[i-1] != b[j-1]))
    operations = []
    i, j = m, n
    while i or j:
        if i and j and dist[i][j] == dist[i-1][j-1] + (a[i-1] != b[j-1]):
            operations.append('M' if a[i-1] == b[j-1] else 'R')
            i -= 1
            j -= 1
        elif i and dist[i][j] == dist[i-1][j] + 1:
            operations.append('D')
            i -= 1
        else:
            operations.append('I')
            j -= 1
    return dist[m][n], ''.join(reversed(operations))


def seam(energy):
    m, n = len(energy), len(energy[0])
    costs = list(energy[0])
    parents = []
    for row in energy[1:]:
        chosen = [min(range(max(0, j-1), min(n, j+2)), key=lambda k: (costs[k], k))
                  for j in range(n)]
        costs = [row[j] + costs[chosen[j]] for j in range(n)]
        parents.append(chosen)
    col = min(range(n), key=lambda j: (costs[j], j))
    total = costs[col]
    path = [col]
    for chosen in reversed(parents):
        col = chosen[col]
        path.append(col)
    return total, list(reversed(path))


def shortest(n, edges, s, t):
    graph = [[] for _ in range(n)]
    indegree = [0] * n
    for u, v, w in edges:
        graph[u].append((v, w))
        indegree[v] += 1
    queue = deque(i for i, degree in enumerate(indegree) if degree == 0)
    distances = [math.inf] * n
    distances[s] = 0
    parent = [None] * n
    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        for v, weight in graph[u]:
            if distances[u] + weight < distances[v]:
                distances[v] = distances[u] + weight
                parent[v] = u
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)
    if visited != n:
        raise ValueError('graph is not acyclic')
    if distances[t] == math.inf:
        return math.inf, []
    path = []
    node = t
    while node is not None:
        path.append(node)
        node = parent[node]
    return distances[t], list(reversed(path))


def dtw(cost):
    m, n = len(cost), len(cost[0])
    d = [[math.inf] * (n+1) for _ in range(m+1)]
    d[0][0] = 0.0
    for i in range(1, m+1):
        for j in range(1, n+1):
            d[i][j] = cost[i-1][j-1] + min(d[i-1][j], d[i][j-1], d[i-1][j-1])
    return d[m][n]


def _soft_table(cost, gamma):
    if gamma <= 0:
        raise ValueError('gamma must be positive')
    m, n = len(cost), len(cost[0])
    r = [[math.inf] * (n+1) for _ in range(m+1)]
    r[0][0] = 0.0
    for i in range(1, m+1):
        for j in range(1, n+1):
            values = (r[i-1][j], r[i][j-1], r[i-1][j-1])
            minimum = min(values)
            r[i][j] = cost[i-1][j-1] + minimum - gamma * math.log(
                sum(math.exp(-(x-minimum)/gamma) for x in values))
    return r


def soft_dtw(cost, gamma):
    return _soft_table(cost, gamma)[-1][-1]


def gradient(cost, gamma):
    r = _soft_table(cost, gamma)
    m, n = len(cost), len(cost[0])
    adj = [[0.0] * (n+1) for _ in range(m+1)]
    adj[m][n] = 1.0
    for i in range(m, 0, -1):
        for j in range(n, 0, -1):
            base = r[i][j] - cost[i-1][j-1]
            for u, v in ((i-1, j), (i, j-1), (i-1, j-1)):
                if math.isfinite(r[u][v]):
                    adj[u][v] += adj[i][j] * math.exp((base - r[u][v]) / gamma)
    return [row[1:] for row in adj[1:]]


def align_gpu(cost, gamma):
    import torch
    if gamma <= 0:
        raise ValueError('gamma must be positive')
    batch, m, n = cost.shape
    r = torch.full((batch, m+1, n+1), float('inf'), device=cost.device, dtype=cost.dtype)
    r[:, 0, 0] = 0
    for diagonal in range(2, m+n+1):
        i = torch.arange(max(1, diagonal-n), min(m, diagonal-1)+1, device=cost.device)
        j = diagonal-i
        previous = torch.stack((r[:, i-1, j], r[:, i, j-1], r[:, i-1, j-1]), dim=-1)
        r[:, i, j] = cost[:, i-1, j-1] - gamma * torch.logsumexp(-previous / gamma, dim=-1)
    adj = torch.zeros_like(r)
    adj[:, m, n] = 1
    for diagonal in range(m+n, 1, -1):
        i = torch.arange(max(1, diagonal-n), min(m, diagonal-1)+1, device=cost.device)
        j = diagonal-i
        base = r[:, i, j] - cost[:, i-1, j-1]
        for u, v in ((i-1, j), (i, j-1), (i-1, j-1)):
            adj[:, u, v] += adj[:, i, j] * torch.exp((base-r[:, u, v])/gamma)
    return r[:, m, n], adj[:, 1:, 1:]
