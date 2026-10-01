"""Connected k-partitions of a block adjacency graph.

A partition is a label vector; its canonical form relabels districts in order
of their smallest block index, so label permutations are the same design
(plan section 3, "district-label permutations are the same design").
"""
from __future__ import annotations

from collections import deque
from typing import Iterator, List, Sequence, Tuple

import numpy as np


def canonical(labels) -> Tuple[int, ...]:
    mp = {}
    out = []
    for l in labels:
        l = int(l)
        if l not in mp:
            mp[l] = len(mp)
        out.append(mp[l])
    return tuple(out)


def districts(labels) -> List[Tuple[int, ...]]:
    lab = canonical(labels)
    k = max(lab) + 1 if lab else 0
    out = [[] for _ in range(k)]
    for b, l in enumerate(lab):
        out[l].append(b)
    return [tuple(d) for d in out]


def is_connected(members: Sequence[int], neighbors) -> bool:
    ms = set(int(m) for m in members)
    if not ms:
        return False
    start = next(iter(ms))
    seen = {start}
    dq = deque([start])
    while dq:
        u = dq.popleft()
        for v in neighbors[u]:
            if v in ms and v not in seen:
                seen.add(v)
                dq.append(v)
    return len(seen) == len(ms)


def valid_partition(labels, neighbors, k: int) -> bool:
    ds = districts(labels)
    return len(ds) == k and all(is_connected(d, neighbors) for d in ds)


def random_connected_partition(n: int, neighbors, k: int, rng) -> Tuple[int, ...]:
    """Grow k districts from distinct random seeds by random frontier steps."""
    if k < 1 or k > n:
        raise ValueError(f"cannot split {n} blocks into {k} districts")
    lab = -np.ones(n, dtype=int)
    seeds = rng.choice(n, size=k, replace=False)
    for d, s in enumerate(seeds):
        lab[s] = d
    unassigned = n - k
    while unassigned > 0:
        frontier = [(b, lab[a]) for a in range(n) if lab[a] >= 0
                    for b in neighbors[a] if lab[b] < 0]
        b, d = frontier[rng.integers(len(frontier))]
        lab[b] = d
        unassigned -= 1
    return canonical(lab)


def removal_keeps_connected(labels, b: int, neighbors) -> bool:
    d = labels[b]
    rest = [i for i, l in enumerate(labels) if l == d and i != b]
    return len(rest) > 0 and is_connected(rest, neighbors)


def boundary_moves(labels, neighbors) -> List[Tuple[int, int]]:
    """(block, target district) pairs with the target adjacent to the block."""
    out = []
    for b, l in enumerate(labels):
        seen = set()
        for v in neighbors[b]:
            t = labels[v]
            if t != l and t not in seen:
                seen.add(t)
                out.append((b, int(t)))
    return out


def apply_move(labels, b: int, target: int) -> Tuple[int, ...]:
    lab = list(labels)
    lab[b] = target
    return canonical(lab)


def neighbor_partitions(labels, neighbors, rng) -> Iterator[Tuple[int, ...]]:
    """Connected single-block reassignments in random order."""
    moves = boundary_moves(labels, neighbors)
    rng.shuffle(moves)
    for b, t in moves:
        if removal_keeps_connected(labels, b, neighbors):
            yield apply_move(labels, b, t)


def enumerate_connected_partitions(n: int, neighbors, k: int) -> List[Tuple[int, ...]]:
    """All connected k-partitions, by restricted-growth strings (small n only)."""
    if n > 16:
        raise ValueError("exhaustive enumeration is meant for tiny instances")
    out = []
    lab = [0] * n

    def rec(i, m):
        if n - i < k - m:
            return
        if i == n:
            if m == k:
                t = tuple(lab)
                if valid_partition(t, neighbors, k):
                    out.append(t)
            return
        for l in range(min(m + 1, k)):
            lab[i] = l
            rec(i + 1, max(m, l + 1))

    lab[0] = 0
    rec(1, 1)
    return out
