"""Reference implementation for project 5."""
import hashlib
import math
import random


def sample(stream, k, seed):
    if k < 0:
        raise ValueError('k must be nonnegative')
    rng = random.Random(seed)
    reservoir = []
    for index, value in enumerate(stream):
        if index < k:
            reservoir.append(value)
        else:
            j = rng.randrange(index + 1)
            if j < k:
                reservoir[j] = value
    return reservoir


def _hash(value, seed):
    raw = f'{seed}:{value}'.encode('ascii')
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), 'big')


def distinct(stream, budget, seed, method):
    if method not in ('own', 'hll') or budget < 128:
        raise ValueError('unsupported method or budget')
    payload = budget - 64
    if method == 'own':
        bitmap = bytearray(payload)
        bits = len(bitmap) * 8
        for value in stream:
            position = _hash(value, seed) % bits
            bitmap[position // 8] |= 1 << (position % 8)
        occupied = sum(byte.bit_count() for byte in bitmap)
        if occupied == 0:
            return 0
        return -bits * math.log(max(0.5, bits - occupied) / bits)
    p = payload.bit_length() - 1
    m = 1 << p
    registers = bytearray(m)
    for value in stream:
        hashed = _hash(value, seed)
        index = hashed >> (64-p)
        remainder = hashed & ((1 << (64-p))-1)
        rank = (64-p) - remainder.bit_length() + 1
        registers[index] = max(registers[index], rank)
    zeros = registers.count(0)
    if zeros == m:
        return 0
    alpha = 0.7213 / (1 + 1.079/m)
    estimate = alpha * m * m / sum(2.0**(-x) for x in registers)
    if estimate <= 2.5*m and zeros:
        estimate = m * math.log(m / zeros)
    return estimate


def build_index(db, proj):
    return db @ proj


def query_index(q, proj, index, k):
    import torch
    if k < 1 or k > index.shape[0]:
        raise ValueError('k out of range')
    projected = q @ proj
    distances = torch.cdist(projected, index, p=2, compute_mode='donot_use_mm_for_euclid_dist')
    return torch.argsort(distances, dim=1, stable=True)[:, :k]


def retrieve_gpu(q, db, proj, k):
    return query_index(q, proj, build_index(db, proj), k)
