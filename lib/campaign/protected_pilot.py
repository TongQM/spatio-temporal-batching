"""Exploratory cost-with-service-protection experiment, separate from v3.2.

Optimize SUM provider cost with empirical limits in EVERY district. Planning
BHH/capacity filters and operational simulation are unchanged. A held-out
violation is reported, never repaired with test data. No statistical service
certificate or global partition optimum is claimed.
"""
from __future__ import annotations

import json
import math
import time
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from lib.campaign.evaluate import LockedDesign, evaluate_locked
from lib.campaign.model import Params
from lib.campaign.partition import canonical, districts, valid_partition
from lib.campaign.protected import ProtectedModel, ProtectedStore, ServiceLimits
from lib.campaign.scenarios import make_scenarios
from lib.campaign.search import budgeted_search


@dataclass
class PilotConfig:
    ks: tuple = (1, 3)
    horizon_h: float = 6.0
    n_design: int = 20
    n_validation: int = 50
    n_test: int = 200
    menu_min: tuple = tuple(float(x) for x in range(1, 181))
    seeds: tuple = (11,)
    max_restarts: int = 5
    time_cap: float = 8.0
    keep_top: int = 5
    fleet_cap: int = 12
    vmax: int = 12
    ell: float = 4.0
    Q: int = 12
    eps: float = .05
    speed: float = 30.0
    # A design-set buffer supplies conservative alternatives; selection still
    # uses the user's ORIGINAL limits. This is not a confidence correction.
    safety_factors: tuple = (1.0, .9)
    save_records: bool = True

    def params(self, Lambda):
        return Params(Lambda=float(Lambda), wr=1.0, ell=self.ell, Q=self.Q,
                      eps=self.eps, speed=self.speed, fleet_cap=self.fleet_cap,
                      vmax=self.vmax, menu_min=tuple(self.menu_min))


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(data), indent=2, allow_nan=False) + "\n")


def assess_protection(mean_minutes, p95_wait_minutes, limits):
    mean = np.asarray(mean_minutes, float)
    tail = np.asarray(p95_wait_minutes, float)
    sufficient = bool(mean.size and mean.shape == tail.shape and
                      np.isfinite(mean).all() and np.isfinite(tail).all())
    ok = sufficient and bool(np.all(mean <= limits.mean_total_min + 1e-9) and
                             np.all(tail <= limits.p95_wait_min + 1e-9))
    return {"passed": ok, "sufficient": sufficient,
            "district_mean_total_min": mean.tolist(),
            "district_p95_wait_min": tail.tolist(),
            "max_district_mean_total_min": float(mean.max()) if sufficient else None,
            "max_district_p95_wait_min": float(tail.max()) if sufficient else None,
            "limits": asdict(limits), "interpretation": "empirical; not a probability certificate"}


def evaluate(inst, sset, locked, P, limits, records=None):
    ev = evaluate_locked(inst, sset, locked, P)
    metrics = ev.metrics()
    means = [float(r.p_total.mean() * 60) if r.p_total.size else np.nan for r in ev.runs]
    tails = [float(np.quantile(r.p_wait, .95, method="inverted_cdf") * 60)
             if r.p_wait.size else np.nan for r in ev.runs]
    out = {"metrics": metrics, "protection": assess_protection(means, tails, limits),
           "within_fleet_domain": bool(locked.fleet <= P.fleet_cap and
                                        all(1 <= v <= P.vmax for v in locked.V))}
    if records is not None:
        ev.save(str(records))
        dump(Path(records) / "design.json", locked.to_json())
        dump(Path(records) / "test_metrics.json", out)
    return out


def _locked(d, P, limits, cell_id):
    return LockedDesign(cell_id, "CSP", d.policy, tuple(d.labels),
                        [None if ci < 0 else float(P.menu_h[ci]) for ci in d.c_idx],
                        list(d.V), batch=P.Q if d.policy == "Q" else None,
                        meta={"objective": "sum provider cost with service protection",
                              "limits": asdict(limits),
                              "selection": "validation provider cost among service-feasible candidates",
                              "design_provider_cost": d.provider_cost,
                              "planning_constraints": "BHH return and Poisson capacity retained for recurring"})


def load_legacy(inst, Lambda, ks, root):
    """Read frozen configurations only; old results never enter new selection."""
    if root is None:
        return []
    root = Path(root)
    name = inst.name.replace("|", "_")
    # Verify geometry before importing indexed district labels.
    src = root / "inputs" / f"{name}.json"
    if not src.exists() or json.loads(src.read_text())["geometry_hash"] != inst.geometry_hash():
        raise ValueError(f"missing or mismatched legacy geometry: {src}")
    found = []
    arms = {"M": ("A", "D", "D+cal"),
            "E": ("UC_E", "UQ", "OC_E", "OD_E", "OQ"),
            "S": ("UC_S", "UQ_S", "OC_S", "OD_S", "OQ_S")}
    # All available weights contribute the same warm-start partition pool.
    for k in ks:
        for cell in sorted((root / "cells").glob(f"{name}__L{Lambda:g}__wr*__k{k}")):
            for track, names in arms.items():
                for arm in names:
                    p = cell / track / "locked" / arm / "design.json"
                    if p.exists():
                        d = LockedDesign.from_json(json.loads(p.read_text()))
                        if len(d.labels) != inst.n or not valid_partition(d.labels, inst.neighbors, k):
                            raise ValueError(f"invalid imported partition: {p}")
                        found.append({"source": str(p.resolve()), "design": d})
    return found


def _key(d):
    return (round(d.provider_cost, 9), d.fleet, d.key())


def run_pilot(inst, Lambda, limits, cfg, output, baseline_root=None, log=print):
    """Search, lock on validation, then test. Refuse to overwrite any run."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError(f"existing run; choose a fresh output directory: {output}")
    if not limits or not cfg.ks or any(k < 1 or k > inst.n for k in cfg.ks):
        raise ValueError("positive valid district counts and nonempty service limits required")
    if min(cfg.n_design, cfg.n_validation, cfg.n_test) < 1:
        raise ValueError("all three scenario sets must be nonempty")
    if any(not 0 < f <= 1 for f in cfg.safety_factors):
        raise ValueError("safety factors must be in (0,1]")
    if not cfg.safety_factors or not cfg.seeds or cfg.max_restarts < 1 or cfg.time_cap <= 0:
        raise ValueError("nonempty safety factors/seeds and positive search budget required")
    P = cfg.params(Lambda)
    legacy = load_legacy(inst, Lambda, cfg.ks, baseline_root)
    manifest = {"version": "csp-pilot-1", "exploratory": True, "instance": inst.describe(),
                "Lambda": Lambda, "config": asdict(cfg), "limits": [asdict(x) for x in limits],
                "objective": "ell * sum(V) + sum(nonfleet provider cost per hour)",
                "protection": "every district: pooled mean total time and inverted-CDF p95 wait",
                "planning": "unchanged BHH return and Poisson capacity filters for recurring; Q physical only",
                "selection": "design shortlist, independent validation; frozen before test generation",
                "claim_scope": "empirical protection, local partition search; not certified reliability or Pareto optimality",
                "cache": "district option tables shared across limits and policies; actual search effort recorded",
                "legacy_sources": [r["source"] for r in legacy]}
    manifest["source_sha256"] = {
        str(p.relative_to(Path(__file__).parents[2])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))}
    dump(output / "manifest.json", manifest)
    ds = make_scenarios(inst, "protected-design", Lambda, cfg.horizon_h, cfg.n_design)
    vs = make_scenarios(inst, "protected-validation", Lambda, cfg.horizon_h, cfg.n_validation)
    store = ProtectedStore()
    cells = []
    previous = {}
    # Candidate pools are built without validation or test outcomes.
    for lim in limits:
        models = [ProtectedModel(inst, ds, P,
                                 ServiceLimits(lim.mean_total_min * f, lim.p95_wait_min * f),
                                 store=store) for f in cfg.safety_factors]
        for k in cfg.ks:
            starts = sorted({canonical(r["design"].labels) for r in legacy if r["design"].k == k})
            by_policy = {}
            for policy in ("C", "D", "Q"):
                started = time.perf_counter()
                cid = f"mean{lim.mean_total_min:g}_wait{lim.p95_wait_min:g}__k{k}__{policy}"
                candidates = {}
                histories = []

                def add(d):
                    if d.feasible:
                        candidates[d.key()] = d

                # Warm-start scores are always recomputed using this objective.
                # Score all imported partitions outside the local-search budget
                # so a short time cap cannot silently omit a reference design.
                trial_starts = [(0,) * inst.n] if k == 1 else starts
                for lab in trial_starts:
                    for model in models:
                        add(model.solve(lab, districts(lab), policy))
                imported_runtime = time.perf_counter() - started
                if policy == "D":
                    for d in by_policy.get("C", []):
                        add(replace(d, policy="D"))
                if k > 1:
                    def objective(lab):
                        d = models[0].solve(lab, districts(lab), policy)
                        return d.provider_cost, d
                    warm = [d.labels for d in sorted(candidates.values(), key=_key)[:cfg.keep_top]]
                    for seed in cfg.seeds:
                        res = budgeted_search(objective, inst.n, inst.neighbors, k,
                                              np.random.default_rng(seed), warm_starts=warm,
                                              max_restarts=cfg.max_restarts, time_cap=cfg.time_cap,
                                              keep_top=cfg.keep_top)
                        histories.append({"seed": seed, "status": res.status,
                                          "n_evals": res.n_evals, "n_unique": res.n_unique,
                                          "n_restarts": res.n_restarts, "runtime_s": res.runtime_s,
                                          "history": res.history})
                        for c in res.top:
                            add(c.info)
                            for model in models[1:]:
                                add(model.solve(c.labels, districts(c.labels), policy))
                # Never discard a known feasible stricter-limit configuration
                # when relaxing protection. Transfer uses DESIGN metrics only.
                pool = previous.setdefault((k, policy), {})
                for d in pool.values():
                    if assess_protection(np.asarray(d.district_mean_total_h) * 60,
                                         np.asarray(d.district_p95_wait_h) * 60, lim)["passed"]:
                        add(d)
                pool.update(candidates)
                # Keep original and buffered designs, not only the cheapest
                # original-limit designs that might all sit on a sample boundary.
                by_policy[policy] = list(candidates.values())
                cell = {"id": cid, "k": k, "policy": policy, "limits": asdict(lim),
                        "n_candidates": len(candidates), "search": histories,
                        "n_imported_partitions": len(trial_starts),
                        "imported_partition_scoring_s": imported_runtime,
                        "candidate_generation_s": time.perf_counter() - started,
                        "selected": None, "validation": None,
                        "status": "pending_validation"}
                # A finite candidate pool is frozen here. Re-score, never refit,
                # on validation; test scenarios do not yet exist in this run.
                eligible = []
                vals = []
                for d in sorted(candidates.values(), key=_key):
                    lock = _locked(d, P, lim, cid)
                    v = evaluate(inst, vs, lock, P, lim)
                    vals.append({"design": lock.to_json(), "validation": v})
                    if v["protection"]["passed"] and v["within_fleet_domain"]:
                        eligible.append((v["metrics"]["provider_total_rate"], d.fleet, d.key(), lock, v))
                if eligible:
                    _, _, _, lock, val = min(eligible, key=lambda x: (round(x[0], 9), x[1], x[2]))
                    cell.update(selected=lock.to_json(), validation=val, status="locked")
                else:
                    cell.update(status="no_validated_candidate",
                                reason="no design-feasible candidate found" if not candidates else
                                       "validation rejected every frozen candidate")
                dump(output / "cells" / cid / "candidates.json", vals)
                cells.append(cell)
                log(f"{inst.name} L{Lambda:g} {cid}: {cell['status']} ({len(candidates)} candidates)")
    scenario_info = lambda s: {"namespace": s.namespace, "seed": s.seed, "digest": s.digest,
                               "n_scen": s.n_scen, "n_pax": s.n_pax}
    result = {"status": "locked", "instance": inst.describe(), "Lambda": Lambda,
              "scenario_sets": {"design": scenario_info(ds), "validation": scenario_info(vs)},
              "cells": cells}
    dump(output / "selection.json", result)
    # All service requirements, candidates, and selected configurations are now frozen.
    ts = make_scenarios(inst, "protected-test", Lambda, cfg.horizon_h, cfg.n_test)
    result["scenario_sets"]["test"] = scenario_info(ts)
    for cell in cells:
        cell["test"] = None
        if cell["selected"]:
            lim = ServiceLimits(**cell["limits"])
            lock = LockedDesign.from_json(cell["selected"])
            folder = output / "cells" / cell["id"] / "test" if cfg.save_records else None
            cell["test"] = evaluate(inst, ts, lock, P, lim, records=folder)
            protection = cell["test"]["protection"]
            cell["status"] = ("test_insufficient_evidence" if not protection["sufficient"] else
                              "test_pass" if protection["passed"] else "test_service_violation")
    # Same fresh test demand for the frozen old methods; do not use these
    # outcomes to revise selection or thresholds.
    result["legacy"] = []
    cache = {}
    for rec in legacy:
        lock = rec["design"]
        key = (lock.policy, tuple(lock.labels), tuple(lock.c_h), tuple(lock.V), lock.batch, lock.timeout_h)
        if key not in cache:
            cache[key] = evaluate(inst, ts, lock, P, limits[0])
        raw = cache[key]
        metrics = dict(raw["metrics"], arm=lock.arm, track=lock.track, policy=lock.policy)
        result["legacy"].append({"source": rec["source"], "design": lock.to_json(),
                                 "metrics": metrics, "within_fleet_domain": raw["within_fleet_domain"],
                                 "protection": [assess_protection(
                                     raw["protection"]["district_mean_total_min"],
                                     raw["protection"]["district_p95_wait_min"], lim) for lim in limits]})
    result["status"] = "complete"
    dump(output / "result.json", result)
    write_report(result, output / "report.md")
    return result


def write_report(result, path):
    lines = [f"# Cost with service protection: {result['instance']['name']}, Lambda={result['Lambda']:g}",
             "", "Exploratory pilot. Provider cost is summed over districts. Both limits apply in every district.",
             "BHH planning filters are unchanged. Test violations are reported without resizing fleets.",
             "Search-found candidates and empirical pass rates are not global optima or reliability certificates.",
             "", "| Mean / p95 wait limits (min) | k | Policy | Fleet | Cost/h | Mean trip (min) | Worst district mean / p95 wait (min) | Held-out protection |",
             "|---|---:|---|---:|---:|---:|---|---|"]
    for c in result["cells"]:
        l = c["limits"]
        prefix = f"| {l['mean_total_min']:g} / {l['p95_wait_min']:g} | {c['k']} | {c['policy']}"
        if c["test"] is None:
            lines.append(prefix + " | — | — | — | — | No validated candidate |")
            continue
        m, p = c["test"]["metrics"], c["test"]["protection"]
        fmt = lambda x: f"{x:.2f}" if x is not None and np.isfinite(x) else "—"
        status = "Insufficient evidence" if not p["sufficient"] else "Pass" if p["passed"] else "FAIL"
        lines.append(prefix + f" | {m['fleet']} | {m['provider_total_rate']:.2f} | {fmt(60*m['mean_total_h'])} | "
                     f"{fmt(p['max_district_mean_total_min'])} / {fmt(p['max_district_p95_wait_min'])} | "
                     f"{status} |")
    lines += ["", "C = common recurring interval; D = district-specific recurring intervals; Q = full count batches.",
              "C and D coincide at k=1. Test outcomes never select winners. See result.json for all legacy benchmarks and validation outcomes."]
    Path(path).write_text("\n".join(lines) + "\n")
