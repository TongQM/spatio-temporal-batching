"""Candidate libraries, historical injections and validation selection (plan v4 6.2, 6.3).

A regime keeps POOLS of complete fixed designs keyed by (family, k):

    "R"       our recurring designs (common and differentiated alike)
    "Q"       our count designs with full batches b = Q = 12 (the primary count)
    "Qb3" ... count variants of the architecture audit (batch b, timeout t)
    "XR","XQ" Carlsson-inspired territories with recurring D / count dispatch
    "X1"      the same territories, count dispatch, one vehicle per territory
    "R@a30", "R@a120", "Rfine"   separately labelled audit domains

Arms are VIEWS of a pool, so the plan's transfers hold by construction: the
common-schedule arm sees every recurring design with equal headways (any source),
the differentiated arm sees every recurring design (so every C design, every B
design and the reference designs), a B library is every recurring design on the
selected A's partition, and a best-over-K arm is the union over k, U included.
Provenance tags record where each design came from; per-seed and
no-historical views filter on them.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from lib.campaign.csp import ServiceLimits, allowed, passes
from lib.campaign.operational import TIE_TOL, rank_tol
from lib.campaign.partition import canonical, districts, valid_partition

COUNT_FAMILIES = {"Q": (12, 0.0), "Qb3": (3, 0.0), "Qb6": (6, 0.0),
                  "Qb12t15": (12, 15.0), "Qb12t30": (12, 30.0)}
RECURRING_FAMILIES = ("R", "XR", "R@a30", "R@a120", "Rfine")


def is_count(family: str) -> bool:
    return family.startswith("Q") or family in ("XQ", "X1")


def count_variant(family: str) -> Tuple[int, float]:
    if family in COUNT_FAMILIES:
        return COUNT_FAMILIES[family]
    if family in ("XQ", "X1"):
        return COUNT_FAMILIES["Q"]
    raise ValueError(f"{family} is not a count family")


def _cm(x) -> Optional[float]:
    return None if x is None else round(float(x), 6)


@dataclass
class Cand:
    family: str
    labels: Tuple[int, ...]
    c_min: Tuple[Optional[float], ...]
    V: Tuple[int, ...]
    tags: set = field(default_factory=set)

    @property
    def k(self) -> int:
        return len(self.V)

    @property
    def fleet(self) -> int:
        return int(sum(self.V))

    @property
    def key(self) -> Tuple:
        return (self.family, self.labels, self.c_min, self.V)

    @property
    def equal_c(self) -> bool:
        return len(set(self.c_min)) == 1

    def order(self) -> Tuple:
        """Lexicographic canonical design, the last tie rule (plan 6.3)."""
        return (self.labels, tuple(-1.0 if c is None else c for c in self.c_min), self.V)

    def to_json(self) -> Dict:
        return {"family": self.family, "labels": list(self.labels), "c_min": list(self.c_min),
                "V": list(self.V), "k": self.k, "fleet": self.fleet, "tags": sorted(self.tags)}

    @staticmethod
    def from_json(d: Dict) -> "Cand":
        return Cand(d["family"], tuple(d["labels"]), tuple(_cm(c) for c in d["c_min"]),
                    tuple(int(v) for v in d["V"]), set(d.get("tags", ())))


class Library:
    def __init__(self):
        self.pools: Dict[Tuple[str, int], Dict[Tuple, Cand]] = {}

    def add(self, family: str, labels, c_min, V, tag: str) -> Cand:
        labels = canonical(labels)
        c = tuple(_cm(x) for x in c_min)
        V = tuple(int(v) for v in V)
        if len(c) != len(V) or len(V) != max(labels) + 1:
            raise ValueError("per-district lists must match the partition")
        if is_count(family) and any(x is not None for x in c):
            raise ValueError("count designs have no headway")
        if not is_count(family) and any(x is None for x in c):
            raise ValueError("recurring designs need a headway in every district")
        pool = self.pools.setdefault((family, len(V)), {})
        key = (family, labels, c, V)
        cand = pool.get(key)
        if cand is None:
            cand = pool[key] = Cand(family, labels, c, V, set())
        cand.tags.add(tag)
        return cand

    def all(self) -> List[Cand]:
        return [c for pool in self.pools.values() for c in pool.values()]

    def view(self, family: str, ks: Iterable[int], partition=None, equal_c: bool = False,
             require_tags: Optional[Sequence[str]] = None,
             exclude_historical_only: bool = False) -> List[Cand]:
        out = []
        for k in ks:
            for c in self.pools.get((family, k), {}).values():
                if partition is not None and c.labels != partition:
                    continue
                if equal_c and not c.equal_c:
                    continue
                if require_tags is not None and not any(
                        t.startswith(p) for t in c.tags for p in require_tags):
                    continue
                if exclude_historical_only and all(t.startswith("historical") for t in c.tags):
                    continue
                out.append(c)
        return out

    def digest(self) -> str:
        h = hashlib.sha256()
        for c in sorted(self.all(), key=lambda c: (c.family, c.k, c.order())):
            h.update(repr((c.family, c.order())).encode())
        return h.hexdigest()[:20]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rows = [c.to_json() for c in sorted(self.all(), key=lambda c: (c.family, c.k, c.order()))]
        with gzip.open(path, "wt") as fh:
            json.dump({"digest": self.digest(), "n": len(rows), "candidates": rows}, fh)

    @staticmethod
    def load(path: str) -> "Library":
        with gzip.open(path, "rt") as fh:
            d = json.load(fh)
        lib = Library()
        for r in d["candidates"]:
            c = Cand.from_json(r)
            lib.pools.setdefault((c.family, c.k), {})[c.key] = c
        return lib


# ---------------------------------------------------------------------------
# selection (plan 6.3)
# ---------------------------------------------------------------------------

def select(cands: Sequence[Cand], scores: Dict[Tuple, Dict], limits: ServiceLimits) -> Dict:
    """Lowest validation provider cost among candidates passing both limits in every
    district; ties within 1e-9 go to smaller fleet, smaller k, canonical design."""
    if not cands:
        return {"status": "no design-feasible candidate discovered", "n_candidates": 0,
                "n_admissible": 0}
    ok, why = [], {"domain": 0, "insufficient": 0, "service": 0}
    for c in cands:
        s = scores.get(c.key)
        if s is None or s.get("domain"):
            why["domain"] += 1
        elif s.get("insufficient"):
            why["insufficient"] += 1
        elif passes(s, limits):
            ok.append(c)
        else:
            why["service"] += 1
    out = {"n_candidates": len(cands), "n_admissible": len(ok), "rejected": why}
    if not ok:
        out["status"] = "no validation-admissible candidate"
        return out
    ranked = rank_tol(ok, lambda c: scores[c.key]["cost"], lambda c: (c.fleet, c.k, c.order()),
                      limit=3)
    out.update(status="selected", winner=ranked[0],
               runner_up=[r.key for r in ranked[1:3]])
    return out


# ---------------------------------------------------------------------------
# historical complete configurations (plan 6.2.4)
# ---------------------------------------------------------------------------

def _sha(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def _map_locked(d: Dict) -> Optional[Tuple[str, Tuple, Tuple, Tuple, str]]:
    """(family, labels, c_min, V, note) of a saved LockedDesign, or None."""
    pol = d.get("policy")
    V = tuple(int(v) for v in d["V"])
    lab = tuple(int(x) for x in d["labels"])
    if pol == "Q":
        b = d.get("batch") or 12
        t = float(d.get("timeout_h") or 0.0) * 60.0
        fam = next((f for f, (bb, tt) in COUNT_FAMILIES.items() if bb == b and abs(tt - t) < 1e-9), None)
        if fam is None:
            return None
        return fam, lab, (None,) * len(V), V, ""
    if pol in ("C", "D"):
        c = tuple(None if x is None else 60.0 * float(x) for x in d["c_h"])
        if any(x is None for x in c):
            return None
        return "R", lab, c, V, ""
    return None


def build_historical_index(repo_root: str, sources: Sequence[str]) -> Dict:
    """Every frozen M/E/S design and CSP-pilot candidate under the named roots."""
    designs, files, skipped = [], [], []
    for src in sources:
        root = os.path.join(repo_root, src)
        if not os.path.isdir(root):
            skipped.append({"path": src, "reason": "missing root"})
            continue
        if os.path.isdir(os.path.join(root, "cells")) and \
                os.path.exists(os.path.join(root, "manifest.json")) and \
                "three_points" in src:
            for cell in sorted(os.listdir(os.path.join(root, "cells"))):
                cdir = os.path.join(root, "cells", cell)
                cj = os.path.join(cdir, "cell.json")
                if not os.path.exists(cj):
                    continue
                with open(cj) as fh:
                    meta = json.load(fh)
                gh = meta["instance"]["geometry_hash"]
                for track in ("M", "E", "S"):
                    ldir = os.path.join(cdir, track, "locked")
                    if not os.path.isdir(ldir):
                        continue
                    for arm in sorted(os.listdir(ldir)):
                        p = os.path.join(ldir, arm, "design.json")
                        if not os.path.exists(p):
                            continue
                        rel = os.path.relpath(p, repo_root)
                        with open(p) as fh:
                            d = json.load(fh)
                        files.append({"path": rel, "sha256": _sha(p)})
                        m = _map_locked(d)
                        if m is None:
                            skipped.append({"path": rel, "reason": "policy/batch outside v4 families"})
                            continue
                        designs.append({"geometry_hash": gh, "instance": meta["instance"]["name"],
                                        "Lambda": float(meta["Lambda"]), "family": m[0],
                                        "labels": list(m[1]), "c_min": list(m[2]), "V": list(m[3]),
                                        "source": rel, "arm": arm, "track": track})
        else:  # CSP pilot: one folder per instance and rate
            for run in sorted(os.listdir(root)):
                rdir = os.path.join(root, run)
                man = os.path.join(rdir, "manifest.json")
                if not os.path.exists(man):
                    continue
                with open(man) as fh:
                    meta = json.load(fh)
                gh = meta["instance"]["geometry_hash"]
                cells = os.path.join(rdir, "cells")
                for cell in sorted(os.listdir(cells)) if os.path.isdir(cells) else ():
                    p = os.path.join(cells, cell, "candidates.json")
                    if not os.path.exists(p):
                        continue
                    rel = os.path.relpath(p, repo_root)
                    files.append({"path": rel, "sha256": _sha(p)})
                    with open(p) as fh:
                        rows = json.load(fh)
                    for i, r in enumerate(rows):
                        m = _map_locked(r["design"])
                        if m is None:
                            skipped.append({"path": f"{rel}#{i}", "reason": "outside v4 families"})
                            continue
                        designs.append({"geometry_hash": gh, "instance": meta["instance"]["name"],
                                        "Lambda": float(meta["Lambda"]), "family": m[0],
                                        "labels": list(m[1]), "c_min": list(m[2]), "V": list(m[3]),
                                        "source": f"{rel}#{i}", "arm": r["design"].get("arm"),
                                        "track": "CSP-pilot"})
    h = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:20]
    return {"sources": list(sources), "files": files, "files_digest": h,
            "designs": designs, "skipped": skipped}


def historical_for(index: Dict, geometry_hash: str, n_blocks: int,
                   Lambda: Optional[float] = None) -> List[Dict]:
    """Designs of one geometry (and optionally one rate), deduplicated by design.

    Each returned record lists every source file and arm that saved the same
    design ("sources"), so benchmark tables keep their original labels."""
    seen: Dict[Tuple, Dict] = {}
    out = []
    for d in index["designs"]:
        if d["geometry_hash"] != geometry_hash or len(d["labels"]) != n_blocks:
            continue
        if Lambda is not None and abs(d["Lambda"] - Lambda) > 1e-9:
            continue
        key = (d["family"], tuple(canonical(d["labels"])), tuple(_cm(c) for c in d["c_min"]),
               tuple(d["V"]))
        src = {"source": d["source"], "arm": d.get("arm"), "track": d.get("track"),
               "Lambda": d["Lambda"]}
        if key in seen:
            seen[key]["sources"].append(src)
            continue
        rec = dict(d, sources=[src])
        seen[key] = rec
        out.append(rec)
    return out


def legacy_starts(index: Dict, inst, Lambda: float, k: int, cap: int = 10) -> List[Tuple[int, ...]]:
    """Compatible legacy partitions for search initialisation (plan 6.1), same rate."""
    labs = []
    for d in historical_for(index, inst.geometry_hash(), inst.n, Lambda):
        lab = canonical(d["labels"])
        if max(lab) + 1 == k and valid_partition(lab, inst.neighbors, k) and lab not in labs:
            labs.append(lab)
    return labs[:cap]


# ---------------------------------------------------------------------------
# exhaustive one-district library (plan 6.2.4)
# ---------------------------------------------------------------------------

def u_library(model, family: str) -> List[Tuple[Tuple, Tuple, Tuple]]:
    """EVERY physical/planning-admissible one-district schedule and fleet.

    No fleet stops at the design sample's no-delay point: the library is scored
    on independent validation demand, where that dominance need not hold.
    """
    n = model.inst.n
    lab = (0,) * n
    vtop = min(model.P.vmax, model.P.fleet_cap)
    if is_count(family):
        return [(lab, (None,), (v,)) for v in range(1, vtop + 1)]
    vmin = model.m.curves(tuple(range(n))).v
    out = []
    for ci, c in enumerate(model.P.menu_min):
        if not np.isfinite(vmin[ci]):
            continue
        for v in range(int(vmin[ci]), vtop + 1):
            out.append((lab, (float(c),), (v,)))
    return out
