"""Budgeted randomized local search over connected partitions.

One engine serves every optimized arm: the workload reference, Track M (the
fixed-partition scheduler is exact, so the search moves only boundaries) and
Track E (the fixed-partition (c, V) problem is solved exactly from option
tables, validation note B4).  Budget per arm and seed: at most ``max_restarts``
local searches or ``time_cap`` seconds, whichever comes first, with warm starts
counted as restarts and their scoring charged to the budget.

Restricted incumbents passed as warm starts are kept: a larger policy class
never returns a worse design than the best start it was given.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lib.campaign.partition import canonical, neighbor_partitions, random_connected_partition


@dataclass
class Candidate:
    score: float
    labels: Tuple[int, ...]
    info: object = None


@dataclass
class SearchResult:
    best: Optional[Candidate]
    top: List[Candidate]
    history: List[Dict]
    n_evals: int
    n_unique: int
    cache_hits: int
    n_restarts: int
    runtime_s: float
    status: str                 # completed_restarts | time_cap | no_incumbent
    improvements: List[Dict] = field(default_factory=list)
    # plan v4: "no evaluated incumbent" and "no feasible incumbent" differ
    n_feasible: int = 0
    detail: str = ""            # no_evaluated_partition | no_feasible_partition | ""


def budgeted_search(evaluate: Callable, n: int, neighbors, k: int, rng,
                    warm_starts: Sequence = (), max_restarts: int = 100,
                    time_cap: float = 300.0, keep_top: int = 5,
                    tol: float = 1e-9, feasible_below: float = np.inf) -> SearchResult:
    """Minimise ``evaluate(labels) -> (score, info)``; inf means infeasible.

    With ``feasible_below`` finite, scores at or above it are infeasible but
    still ordered (a penalty the descent can follow); they never become the
    incumbent or enter the shortlist.
    """

    def feasible(s):
        return np.isfinite(s) and s < feasible_below
    t0 = time.perf_counter()
    cache: Dict[Tuple[int, ...], Tuple[float, object]] = {}
    stats = {"evals": 0, "hits": 0}
    best: Optional[Candidate] = None
    history: List[Dict] = []
    improvements: List[Dict] = []

    def out_of_time():
        return time.perf_counter() - t0 >= time_cap

    def score(lab):
        nonlocal best
        lab = canonical(lab)
        hit = cache.get(lab)
        if hit is not None:
            stats["hits"] += 1
            return hit[0]
        s, info = evaluate(lab)
        s = float(s) if s is not None and np.isfinite(s) else np.inf
        cache[lab] = (s, info)
        stats["evals"] += 1
        if feasible(s) and (best is None or s < best.score - tol or
                            (abs(s - best.score) <= tol and lab < best.labels)):
            best = Candidate(s, lab, info)
            improvements.append({"t": time.perf_counter() - t0, "evals": stats["evals"],
                                 "score": s})
        return s

    starts = [("warm", canonical(w)) for w in warm_starts]
    restarts = 0
    status = "completed_restarts"
    while restarts < max_restarts:
        if out_of_time():
            status = "time_cap"
            break
        if starts:
            kind, cur = starts.pop(0)
        else:
            kind, cur = "random", random_connected_partition(n, neighbors, k, rng)
        restarts += 1
        s0 = score(cur)
        cur_s = s0
        steps = 0
        local_opt = False
        while True:
            improved = False
            for cand in neighbor_partitions(cur, neighbors, rng):
                if out_of_time():
                    break
                s = score(cand)
                if s < cur_s - tol:
                    cur, cur_s = cand, s
                    improved = True
                    steps += 1
                    break
            if not improved:
                local_opt = not out_of_time()
                break
        history.append({"restart": restarts, "kind": kind, "start_score": s0,
                        "final_score": cur_s, "steps": steps,
                        "local_optimum": local_opt,
                        "t": time.perf_counter() - t0, "evals": stats["evals"]})
        if not local_opt:
            status = "time_cap"
            break

    feas = sorted(((v[0], lab, v[1]) for lab, v in cache.items() if feasible(v[0])),
                  key=lambda r: (round(r[0], 9), r[1]))
    top = [Candidate(s, lab, info) for s, lab, info in feas[:keep_top]]
    detail = ""
    if best is None:
        status = "no_incumbent"
        detail = "no_evaluated_partition" if stats["evals"] == 0 else "no_feasible_partition"
    return SearchResult(best=best, top=top, history=history, n_evals=stats["evals"],
                        n_unique=len(cache), cache_hits=stats["hits"],
                        n_restarts=restarts, runtime_s=time.perf_counter() - t0,
                        status=status, improvements=improvements, n_feasible=len(feas),
                        detail=detail)
