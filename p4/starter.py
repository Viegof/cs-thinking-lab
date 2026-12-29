"""Reference implementation for project 4."""
import math


def stats(stream):
    n = 0
    mean = m2 = 0.0
    for x in stream:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    if not n:
        raise ValueError("empty stream")
    return n, mean, m2 / n


def weighted(blocks):
    maximum = -math.inf
    denominator = numerator = 0.0
    for block in blocks:
        for score, value in block:
            if score > maximum:
                factor = math.exp(maximum - score)
                denominator = denominator * factor + 1.0
                numerator = numerator * factor + value
                maximum = score
            else:
                factor = math.exp(score - maximum)
                denominator += factor
                numerator += factor * value
    if not denominator:
        raise ValueError("empty stream")
    return numerator / denominator


def attention(q, k, v, block):
    if block <= 0:
        raise ValueError("block must be positive")
    scale = math.sqrt(len(q[0]))
    result = []
    for row in q:
        maximum = -math.inf
        denominator = 0.0
        numerator = [0.0] * len(v[0])
        for start in range(0, len(k), block):
            keys, values = k[start:start + block], v[start:start + block]
            scores = [sum(a * b for a, b in zip(row, key)) / scale for key in keys]
            updated = max(maximum, max(scores))
            old_scale = math.exp(maximum - updated)
            weights = [math.exp(score - updated) for score in scores]
            denominator = denominator * old_scale + sum(weights)
            numerator = [x * old_scale + sum(w * value[j] for w, value in zip(weights, values))
                         for j, x in enumerate(numerator)]
            maximum = updated
        result.append([x / denominator for x in numerator])
    return result


def attention_gpu(q, k, v, block):
    import torch

    if block <= 0:
        raise ValueError("block must be positive")
    maximum = torch.full((q.shape[0], 1), -torch.inf, device=q.device, dtype=q.dtype)
    denominator = torch.zeros_like(maximum)
    numerator = torch.zeros((q.shape[0], v.shape[1]), device=q.device, dtype=q.dtype)
    scale = math.sqrt(q.shape[1])
    for start in range(0, k.shape[0], block):
        scores = q @ k[start:start + block].T / scale
        updated = torch.maximum(maximum, scores.max(dim=1, keepdim=True).values)
        old_scale = torch.exp(maximum - updated)
        weights = torch.exp(scores - updated)
        denominator = denominator * old_scale + weights.sum(dim=1, keepdim=True)
        numerator = numerator * old_scale + weights @ v[start:start + block]
        maximum = updated
    return numerator / denominator


def merge(left, right):
    """Merge two (count, mean, population variance) summaries."""
    n, x, v = left
    m, y, w = right
    if not n:
        return right
    if not m:
        return left
    total = n + m
    return total, x + (y - x)*m/total, (n*v + m*w + (y-x)**2*n*m/total)/total
