#!/usr/bin/env python3
"""Baseline comparison sweep — two views of the service-mode performance cloud.

This script reuses the baseline-comparison evaluation pipeline so each service
is still evaluated with its own intended design/simulation logic. It supports
two sweep views:

Regime view (``--view regime``, the default, main comparison)
--------------------------------------------------------------
Sweep the shared system inputs ``(Λ, wr)`` on a small grid and let each
baseline re-optimize at its library defaults. Every cloud point means
"method M's best design at system regime ``(Λ, wr)``" — same axes, same
interpretation, directly comparable across baselines.

Hyperparameter view (``--view hyper``, diagnostic)
--------------------------------------------------
Sweep per-baseline hyperparameters (fleet for FR, T for Spatial-only, K for Joint,
etc.). Useful to see each method's own Pareto shape, but NOT apples-to-apples
across baselines: different knobs span different axes of the cost plane.

Shared parameters (used by both views)
--------------------------------------
``Λ`` — total arrival rate [passengers / hour]
    Poisson arrival rate summed over the whole service area. Spatial
    distribution is fixed by ``prob_dict`` so the per-block rate is
    ``Λ · p_b``. A system input, not a design choice. Every baseline
    receives the same ``Λ`` and must design a service that handles it.

``wr`` — rider time cost weight [cost / rider-hour]
    Weight on total user time (``wait + in-vehicle + walk``) in the design
    objective and in the reported ``EvaluationResult.user_cost =
    wr · total_user_time_per_rider · expected demand``.

``wv`` — vehicle operating cost weight [cost / vehicle-km]
    Weight on provider travel distance (linehaul + in-district + detour).
    **Pinned to 1.0 in regime view** because ``evaluate_design`` /
    ``simulate_design`` build ``provider_cost`` in km/hour without multiplying
    by ``wv``, while the optimization side (e.g. ``_newton_T_star``, the
    FR-Detour master) uses ``wv`` explicitly. Fixing ``wv = 1`` keeps the two
    sides on the same scale without touching the shared evaluation helpers.

Regime-responsiveness of each baseline at design time
-----------------------------------------------------
Not every baseline re-optimizes its design when ``(Λ, wr)`` changes:

  Multi-FR / Multi-FR-Detour   : Λ ✓   wr/wv ✓   (Benders master)
  Spatial-only (Carlsson)            : Λ ✗   wr/wv ✗   (uses fixed T_fixed)
  Temporal-only (Liu)                 : Λ ✓   wr/wv ~   (Λ·T drives fleet sizing)
  Joint-Nom / Joint-DRO        : Λ ✓   wr/wv ✓   (Newton T* uses wr/wv)
  VCC                          : Λ ✓   wr/wv ✗   (Λ drives planning horizon)
  OD (FullyOD)                 : Λ ✗   wr/wv ✗   (fixed T_min)

For regime-insensitive designs the cloud shows "how does a fixed design
behave as the world around it changes" — a legitimate and informative data
point, not a bug.

Outputs
-------
``results/baseline_clouds/<view>_<descriptor>/``
    ``experiment.json``           — sweep metadata including view, grid, pinned wv
    ``aggregate_results.json``    — all rows + metadata
    ``aggregate_summary.csv``     — flat CSV with Lambda, wr columns populated
    ``scatter_user_provider_cloud.png``
    ``<baseline_slug>/``
        ``settings.json``         — the sweep settings for this baseline
        ``summary.csv``
        ``setting_01.json`` … setting_NN.json   — per-setting cache (resumable)

See ``.claude/rules/baseline_sweep.md`` for the full methodology reference.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import textwrap
import traceback
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from scripts.experiments.baseline_comparison import (
    build_geodata,
    build_omega_dict,
    build_prob_dict,
    build_road_network,
    identity_J,
    run_baseline,
    zero_J,
)
from lib.baselines import (
    BalancedPartition,
    CarlssonPartition,
    FullyOD,
    FRDetour,
    JointDRO,
    JointNom,
    TemporalOnly,
    VCC,
)


SERVICE_STYLES = {
    "Multi-FR (Jacquillat)": dict(color="#1f77b4", marker="s"),
    "Multi-FR-Detour (Jacquillat)": dict(color="#2ca02c", marker="D"),
    "Spatial-only (Carlsson)": dict(color="#ff7f0e", marker="^"),
    "Carlsson cuts + our intervals": dict(color="#ffbb78", marker="<"),
    "Carlsson cuts + our timetable": dict(color="#d95f02", marker=">"),
    "Temporal-only (Liu)": dict(color="#d62728", marker="v"),
    "Joint-Nom": dict(color="#9467bd", marker="o"),
    "Joint-DRO": dict(color="#8c564b", marker="p"),
    "VCC": dict(color="#e377c2", marker="*"),
    "OD": dict(color="#7f7f7f", marker="X"),
}


_WORKER_ARGS: argparse.Namespace | None = None
_WORKER_DATA_CTX: Dict[str, Any] | None = None
_WORKER_SERVICE_SPECS: Dict[str, Dict[str, Any]] | None = None
_WORKER_J_FUNCTION = None


def _slugify(name: str) -> str:
    out = []
    for ch in name.lower():
        if ch.isalnum():
            out.append(ch)
        elif out and out[-1] != "_":
            out.append("_")
    return "".join(out).strip("_")


def _label_value(value: Any) -> str:
    if isinstance(value, float):
        if value == 0.0:
            return "0"
        if abs(value) >= 1e-2 and abs(value) < 1e3:
            return f"{value:.4f}".rstrip("0").rstrip(".")
        return f"{value:.2e}"
    return str(value)


def _primary_settings(primary_name: str, primary_values: List[Any]) -> List[Dict[str, Any]]:
    return [
        {
            primary_name: primary_value,
            "setting_label": f"{primary_name}={_label_value(primary_value)}",
        }
        for primary_value in primary_values
    ]


def _cartesian_settings(param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = list(param_grid.keys())
    settings: List[Dict[str, Any]] = []
    for combo in product(*(param_grid[key] for key in keys)):
        setting = {key: value for key, value in zip(keys, combo)}
        setting["setting_label"] = ", ".join(
            f"{key}={_label_value(value)}" for key, value in zip(keys, combo)
        )
        settings.append(setting)
    return settings


def _spread_int_values(max_value: int, count: int) -> List[int]:
    if max_value <= 0:
        return [1]
    if max_value <= count:
        return list(range(1, max_value + 1))
    return sorted(set(int(round(v)) for v in np.linspace(1, max_value, count)))


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Monotone chain convex hull for 2D points."""
    if len(points) <= 1:
        return points
    pts = np.unique(points, axis=0)
    if len(pts) <= 2:
        return pts

    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = np.array(lower[:-1] + upper[:-1], dtype=float)
    return hull


def _filter_cloud_outliers(group: pd.DataFrame) -> pd.DataFrame:
    """Drop extreme cloud outliers per baseline for plotting only."""
    if len(group) < 5:
        return group

    x = np.log10(group["Provider cost"].to_numpy(dtype=float))
    y = group["User Total (h)"].to_numpy(dtype=float)

    def mod_z(arr: np.ndarray) -> np.ndarray:
        med = np.median(arr)
        mad = np.median(np.abs(arr - med))
        if mad < 1e-12:
            return np.zeros_like(arr)
        return 0.6745 * (arr - med) / mad

    zx = np.abs(mod_z(x))
    zy = np.abs(mod_z(y))
    keep = (zx <= 2.5) & (zy <= 2.5)
    if keep.sum() >= max(3, len(group) - 2):
        return group.loc[group.index[keep]]

    # Fallback: trim the most extreme high-user-time point if it is clearly
    # separated from the rest. This keeps a single runaway point from
    # dominating the cloud hull.
    y_vals = group["User Total (h)"].to_numpy(dtype=float)
    order = np.argsort(y_vals)
    if len(order) >= 4:
        y_sorted = y_vals[order]
        top_gap = y_sorted[-1] - y_sorted[-2]
        baseline_gap = y_sorted[-2] - y_sorted[-3]
        if top_gap > max(0.15, 2.0 * baseline_gap):
            return group.drop(group.index[order[-1]])
    return group


def _result_row(
    baseline_name: str,
    setting_index: int,
    lambda_value: float,
    wr_value: float,
    setting: Dict[str, Any],
    result,
) -> Dict[str, Any]:
    row = {
        "baseline": baseline_name,
        "setting_index": setting_index,
        "setting_label": setting["setting_label"],
        "Lambda": lambda_value,
        "wr": wr_value,
        "Wait (h)": result.avg_wait_time,
        "In-vehicle (h)": result.avg_invehicle_time,
        "Walk (h)": result.avg_walk_time,
        "User Total (h)": result.total_user_time,
        "Linehaul": result.linehaul_cost,
        "In-district": result.in_district_cost,
        "Total travel": result.total_travel_cost,
        "Fleet": result.fleet_size,
        "Raw fleet": result.raw_fleet_size,
        # What Proposition thm:fleet_lb's closed form asked for, when the
        # evaluated fleet came from the realised tours instead.
        "Model fleet": getattr(result, "model_raw_fleet_size", None),
        "Dispatch interval (h)": result.avg_dispatch_interval,
        "ODD cost": result.odd_cost,
        "Provider cost": result.provider_cost,
        "User cost": result.user_cost,
        "Total cost": result.total_cost,
    }
    # Only the best-of-grid wrappers set this. Carrying it lets the same run be
    # scored under the paper's per-rider objective as well as the aggregate one.
    cands = getattr(result, "selection_candidates", None)
    if cands:
        row["selection_candidates"] = cands
    # Always written, never omitted: absence of a flag must not be readable as
    # "feasible".
    row["capacity_infeasible"] = bool(getattr(result, "capacity_infeasible", False))
    if row["capacity_infeasible"]:
        row["capacity_max_load"] = getattr(result, "capacity_max_load", None)
        row["infeasible_reason"] = getattr(result, "infeasible_reason", None)
    # Same rule for a method that produced no design at all. Recorded from the
    # method's own flag where it sets one, and otherwise inferred: a row with no
    # fleet and no travel against positive demand is not a cheap service, it is
    # a failed solve, and scored as a service it wins every cell it appears in.
    failure = getattr(result, "design_failed", None)
    if not failure and lambda_value > 0:
        no_fleet = not (result.raw_fleet_size or 0)
        no_travel = abs(result.total_travel_cost or 0.0) < 1e-12
        if no_fleet and no_travel:
            failure = ("zero fleet and zero travel against positive demand -- "
                       "no design was produced")
    row["design_failed"] = failure or None
    for key, value in setting.items():
        if key == "setting_label":
            continue
        row[key] = value
    return row


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def _load_valid_resume_payload(setting_path: Path, setting: Dict[str, Any]):
    """Load a cached setting payload only if it was computed for the SAME setting.

    The cache is keyed by (baseline slug, setting index) on disk; after a grid,
    view, or ordering change the same index can denote a different (Lambda, wr)
    point, so blindly reusing the file would silently mis-attribute old results
    to the new sweep. Returns the payload dict, or None if missing/stale.
    """
    try:
        with setting_path.open() as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    # Normalize the current setting through a JSON round-trip so tuples/ints
    # compare the way the cache stored them.
    current = json.loads(json.dumps(setting))
    if payload.get("setting") != current:
        print(
            f"  [resume] {setting_path} was computed for a different setting "
            f"— recomputing instead of reusing it."
        )
        return None
    return payload


def _worker_init(args_dict: Dict[str, Any]) -> None:
    global _WORKER_ARGS, _WORKER_DATA_CTX, _WORKER_SERVICE_SPECS, _WORKER_J_FUNCTION
    _WORKER_ARGS = argparse.Namespace(**args_dict)
    _WORKER_J_FUNCTION = identity_J if _WORKER_ARGS.use_odd else zero_J
    _WORKER_DATA_CTX = _build_data_context(_WORKER_ARGS, use_odd=_WORKER_ARGS.use_odd)
    _WORKER_SERVICE_SPECS = _build_specs_for_view(_WORKER_ARGS)


def _build_specs_for_view(args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    """Dispatch to the regime or hyper spec builder based on `args.view`."""
    if getattr(args, "view", "regime") == "regime":
        return _build_regime_specs(args)
    return _build_service_specs(args)


def _worker_state(
    args_dict: Dict[str, Any],
) -> Tuple[argparse.Namespace, Dict[str, Any], Dict[str, Dict[str, Any]], Any]:
    global _WORKER_ARGS, _WORKER_DATA_CTX, _WORKER_SERVICE_SPECS, _WORKER_J_FUNCTION
    if _WORKER_ARGS is None:
        _worker_init(args_dict)
    assert _WORKER_ARGS is not None
    assert _WORKER_DATA_CTX is not None
    assert _WORKER_SERVICE_SPECS is not None
    assert _WORKER_J_FUNCTION is not None
    return _WORKER_ARGS, _WORKER_DATA_CTX, _WORKER_SERVICE_SPECS, _WORKER_J_FUNCTION


def _run_setting_task(task: Dict[str, Any]) -> Dict[str, Any]:
    args, data_ctx, service_specs, J_function = _worker_state(task["args"])

    service_key = task["service_key"]
    setting_index = int(task["setting_index"])
    spec = service_specs[service_key]
    setting = spec["settings"][setting_index - 1]
    baseline_dir = Path(task["baseline_dir"])
    setting_path = baseline_dir / f"setting_{setting_index:02d}.json"

    if task["resume"] and setting_path.exists():
        payload = _load_valid_resume_payload(setting_path, setting)
        if payload is not None:
            return {
                "status": "resumed",
                "service_key": service_key,
                "baseline_name": spec["display_name"],
                "setting_index": setting_index,
                "setting_label": setting["setting_label"],
                "row": payload["row"],
            }

    geodata, prob_dict, omega_dict = data_ctx[spec["data_group"]]
    method = spec["make_method"](setting)
    # Per-setting Lambda / wr overrides let regime view sweep the shared
    # (Lambda, wr) grid through the same infrastructure as hyper view.
    lambda_value = float(setting.get("Lambda", spec["base_lambda"]))
    wr_value = float(setting.get("wr", spec["base_wr"]))
    result = run_baseline(
        method=method,
        name=spec["display_name"],
        geodata=geodata,
        prob_dict=prob_dict,
        Omega_dict=omega_dict,
        J_function=J_function,
        num_districts=int(setting.get("num_districts", args.districts)),
        Lambda=lambda_value,
        wr=wr_value,
        wv=args.wv,
        road_network=data_ctx["road_network"],
        fleet_cost_rate=args.fleet_cost_rate,
    )
    if result is None:
        return {
            "status": "skipped",
            "service_key": service_key,
            "baseline_name": spec["display_name"],
            "setting_index": setting_index,
            "setting_label": setting["setting_label"],
            "row": None,
        }

    row = _result_row(
        baseline_name=spec["display_name"],
        setting_index=setting_index,
        lambda_value=lambda_value,
        wr_value=wr_value,
        setting=setting,
        result=result,
    )
    payload = {
        "experiment": task["experiment_meta"],
        "baseline": spec["display_name"],
        "service_key": service_key,
        "setting_index": setting_index,
        "setting": setting,
        "row": row,
        "result": result.to_dict(),
    }
    # The partition itself, so the partition diagnosis -- do joint districts
    # balance a time-adjusted burden rather than demand mass? -- can be run off
    # the artifacts instead of re-solving every cell.  That diagnosis is the
    # falsifiable half of the joint-design claim: it predicts deliberately
    # unequal districts.
    _design = getattr(result, "selected_design", None)
    if _design is not None:
        from lib.baselines.base import serialize_design
        try:
            # Serialize against the geodata the design was SOLVED on. The joint
            # baselines refine the grid first, so their assignment is in the
            # refined space and matching it to the original block list silently
            # produced an empty partition -- the same mismatch that made the
            # capacity screen index a 100x100 matrix with 25 ids.
            _meta = getattr(_design, "service_metadata", None) or {}
            _sg = _meta.get("refined_geodata", geodata)
            _blocks = list(getattr(_sg, "short_geoid_list", []) or [])
            payload["design"] = serialize_design(_design, _blocks)
            payload["design"]["refined"] = _sg is not geodata
        except Exception as exc:      # never lose a result over a diagnostic
            payload["design"] = {"error": f"{type(exc).__name__}: {exc}"}
    _save_json(setting_path, payload)
    return {
        "status": "completed",
        "service_key": service_key,
        "baseline_name": spec["display_name"],
        "setting_index": setting_index,
        "setting_label": setting["setting_label"],
        "row": row,
    }


def _build_output_dir(args: argparse.Namespace) -> Path:
    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    descriptor = f"grid{args.grid_size}x{args.grid_size}" if args.mode == "synthetic" else "real"
    folder = (
        f"{args.view}"
        f"_{args.mode}_{descriptor}"
        f"_K{args.districts}"
        f"_L{int(args.Lambda)}"
        f"_wr{args.wr}_wv{args.wv}"
        f"_cloud_{timestamp}"
    )
    out_dir = Path("results") / "baseline_clouds" / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--grid_size", type=int, default=5)
    parser.add_argument("--districts", type=int, default=3)
    parser.add_argument("--shapefile", type=str, default=None)
    parser.add_argument("--geoid_list", type=str, default=None)
    parser.add_argument("--bbox", type=float, nargs=4, metavar=("NORTH", "SOUTH", "EAST", "WEST"))
    parser.add_argument("--road_network", action="store_true")
    parser.add_argument("--Lambda", type=float, default=300.0)
    parser.add_argument("--wr", type=float, default=1.0)
    parser.add_argument("--wv", type=float, default=10.0)
    parser.add_argument("--fleet_cost_rate", type=float, default=0.0)
    parser.add_argument("--epsilon", type=float, default=1e-2)
    parser.add_argument("--use_odd", action="store_true")
    parser.add_argument("--rs_iters", type=int, default=100)
    parser.add_argument("--tp_candidates", type=int, default=25)
    parser.add_argument("--tp_region_km", type=float, default=4.5)
    parser.add_argument("--tp_region_low", type=float, default=-0.5)
    parser.add_argument("--services", nargs="*", default=None,
                        choices=[
                            "multi_fr", "multi_fr_detour",
                            "sp_lit", "sp_lit_per", "sp_lit_count",
                            "tp_lit", "joint_nom",
                            "joint_dro", "vcc", "od",
                            "balanced", "joint_one_headway", "balanced_one_headway",
                        ])
    parser.add_argument("--settings_per_baseline", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--view",
        choices=["regime", "hyper"],
        default="regime",
        help=(
            "regime: sweep shared (Lambda, wr) grid at method defaults "
            "(main comparison view). "
            "hyper: sweep per-baseline hyperparameters (diagnostic)."
        ),
    )
    parser.add_argument(
        "--vcc_fleet_grid", type=float, nargs="+", default=[5, 10, 20, 30, 50],
        help=(
            "VCC fleet sizes to sweep. VCC prunes its insertion search with "
            "`len(events) > vehicle_capacity`, so raising its capacity from the "
            "old default of 3 to a shared 12 removed most of that pruning and "
            "made each cell 1-2.5 h. Cut this grid rather than the capacity: the "
            "capacity is the fairness fix, the grid size is just cost."
        ),
    )
    parser.add_argument(
        "--vcc_walk_grid", type=float, nargs="+", default=[0.1, 0.3, 0.5],
        help="VCC max-walk values to sweep. See --vcc_fleet_grid.",
    )
    parser.add_argument(
        "--vehicle_capacity",
        type=float,
        default=12.0,
        help=(
            "Seats per vehicle, applied to EVERY service. Each baseline used to "
            "carry its own value (Temporal-only 20, FR-Detour 15, Joint 12, VCC 3, and "
            "Spatial-only / spatial-only / fixed-route none at all), which made the "
            "comparison partly a comparison of vehicle sizes. Methods that take "
            "the interval as exogenous are screened against this instead: any "
            "swept combo implying more than lambda_bar(Q,eps) users per dispatch "
            "is rejected."
        ),
    )
    parser.add_argument(
        "--vcc_capacity",
        type=int,
        default=3,
        help=(
            "Seats per vehicle for VCC only. --vehicle_capacity exists to "
            "constrain services that have NO capacity concept: Carlsson's "
            "method says nothing about how many fit in a van, so at Lambda=300 "
            "its T=0.5 h implied 50 users in one dispatch, and pinning 12 there "
            "enforces a constraint it ignored. VCC is different. It models "
            "capacity explicitly as route feasibility, and its 3 is the vehicle "
            "the paper is about -- Zhang et al. open on Uber Express Pool and "
            "Lyft Shared Saver, pooled cars rather than vans. Forcing 12 on it "
            "does not add a missing constraint, it swaps the vehicle. Fully "
            "on-demand is already effectively 1 (one vehicle per user), so the "
            "comparison spans three vehicle types by design, not by drift."
        ),
    )
    parser.add_argument(
        "--tp_t_grid", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5, 0.8, 1.0],
        help=(
            "Temporal-only's T_fixed grid. Together with --tp_fleet_grid this "
            "is 30 designs per cell, each an APT LP over a pre-computed H^s(K), "
            "which makes Temporal-only the critical path of every sweep it is "
            "in. Cut it for a smoke run; leave it alone for a real one, because "
            "its width is the search-budget fairness fix."
        ),
    )
    parser.add_argument(
        "--tp_fleet_grid", type=float, nargs="+", default=[3, 5, 8, 12, 20],
        help="Temporal-only's Kbar grid. See --tp_t_grid.",
    )
    parser.add_argument(
        "--capacity_eps",
        type=float,
        default=0.05,
        help="Violation probability for the capacity chance constraint.",
    )
    parser.add_argument(
        "--no_queueing",
        dest="queueing",
        action="store_false",
        help=(
            "Evaluate partition designs assuming a vehicle is always free at "
            "the dispatch boundary, so every rider waits exactly T/2. Default "
            "is OFF: the shared evaluator runs consecutive windows over "
            "--horizon_h and holds a dispatch until one of the district's V_i "
            "vehicles is back, which is what makes the reported wait reflect "
            "the fleet the return-time chance constraint actually bought. "
            "Turn this on only to reproduce pre-2026-08 numbers."
        ),
    )
    parser.set_defaults(queueing=True)
    parser.add_argument(
        "--joint_t_multipliers", type=float, nargs="+",
        default=[0.5, 0.75, 1.0, 1.5, 2.0],
        help=(
            "Intervals offered to Joint-Nom / Joint-DRO around each design's own "
            "T*, as multipliers of it. Spatial-only and Temporal-only take their "
            "interval as exogenous and already sweep a T grid, so after screening "
            "they searched about 17 designs per regime cell while Joint searched "
            "about 3. The winner is picked by aggregate cost -- the rule those "
            "grids are searched under, and not the rule T* optimises -- so the "
            "comparison was partly best-of-17 against best-of-3. Pass '1.0' alone "
            "to restore one interval per K."
        ),
    )
    parser.add_argument(
        "--joint_k_grid", type=int, nargs="+", default=[2, 3, 4, 5, 6],
        help=(
            "District counts searched by Joint-DRO in the regime view. The "
            "Carlsson arms search 2..12; on large rural footprints 2..6 can leave "
            "Joint-DRO with no design whose vehicle returns in time. Pass "
            "'2 3 4 5 6 7 8 9 10 11 12' for the same grid as Carlsson."
        ),
    )
    parser.add_argument(
        "--sp_t_grid", type=float, nargs="+",
        default=[0.1, 0.2, 0.3, 0.5, 0.8, 1.0],
        help=(
            "Intervals (hours) searched by Workload-Balanced Regions (Carlsson). "
            "With one vehicle per district the feasible intervals form a narrow "
            "band: too short and the single vehicle cannot return, too long and "
            "the batch overfills it. A coarse grid can step over the whole band "
            "and report a cell infeasible that is not -- on Pittsburgh at "
            "Lambda=100 the switch from one failure to the other falls between "
            "0.3 and 0.5, which the default grid never tests."
        ),
    )
    parser.add_argument(
        "--balance_tol", type=float, default=0.15,
        help=(
            "Demand-mass tolerance for the `balanced` service: each district "
            "holds within this fraction of an equal share. This is Hess et al. "
            "(1965) as originally formulated -- the assignment step inside "
            "random_search is the same model with the balance constraint "
            "dropped -- so it is the spatial lever of the policy ablation, a "
            "literature baseline rather than a strawman. Too tight and no "
            "partition exists; the search says so instead of silently "
            "returning an unbalanced one."
        ),
    )
    parser.add_argument(
        "--common_interval_grid", type=float, nargs="+",
        default=[0.1, 0.2, 0.35, 0.6, 1.0, 1.75, 3.0],
        help=(
            "Shared headways searched by the *-one-headway services. Those "
            "services optimise the partition UNDER a uniform-headway policy: "
            "every candidate partition is scored at the best single interval "
            "for it, inside the search. Scoring candidates with per-district "
            "C_i and only afterwards forcing one headway measures a partition "
            "designed for differentiated timing being run on uniform timing -- "
            "a mis-specification penalty, not the value of the partition. A "
            "grid value some district cannot absorb is skipped: capacity clips "
            "each district to lambda_bar/(Lambda*mass_i), so an interval the "
            "busiest district cannot hold is not a uniform policy at all."
        ),
    )
    parser.add_argument(
        "--horizon_h",
        type=float,
        default=6.0,
        help="Hours simulated per scenario when queueing is on.",
    )
    parser.add_argument(
        "--crn_seed",
        type=int,
        default=20260830,
        help=(
            "Seed for the shared demand draws. Fixed by the regime, not the "
            "method, so services compared at the same (Lambda, horizon) see "
            "identical arrivals."
        ),
    )
    parser.add_argument(
        "--regime_lambdas",
        type=float,
        nargs="+",
        default=[25.0, 50.0, 100.0],
        help="Arrival rates (passengers/hour) for regime view.",
    )
    parser.add_argument(
        "--regime_wrs",
        type=float,
        nargs="+",
        default=[1.0, 3.0, 10.0],
        help="Rider-time weights for regime view. wv is pinned to 1.0.",
    )
    parser.add_argument(
        "--fr_t_max",
        type=float,
        default=3.0,
        help=(
            "Max dispatch interval (hours) in Multi-FR / Multi-FR-Detour's "
            "internal T_values grid. Default 3.0 extends the grid to "
            "[0.1, ..., 1.0, 1.5, 2.0, 3.0] so FR can explore longer "
            "headways comparable to partition methods' T*."
        ),
    )
    parser.add_argument(
        "--fr_t_dense",
        action="store_true",
        help=(
            "Use a denser T grid for Multi-FR / Multi-FR-Detour by inserting "
            "midpoints between every pair of adjacent values. Roughly doubles "
            "the number of grid points and lets FR approximate a continuous "
            "T* more precisely, at the cost of ~2x Benders runtime."
        ),
    )
    parser.add_argument(
        "--real_subset_size",
        type=int,
        default=25,
        help=(
            "When --mode real, use the N centermost block groups from "
            "config.BG_GEOID_LIST instead of all 130. Set to 0 to use all. "
            "Default 25 keeps real-data sweeps comparable to the synthetic 5x5."
        ),
    )
    parser.add_argument(
        "--real_use_population_prob",
        action="store_true",
        help=(
            "When --mode real, use ACS population to weight prob_dict instead "
            "of uniform."
        ),
    )
    parser.add_argument(
        "--population_json",
        type=str,
        default=None,
        help=(
            "Path to a per-city {GEOID -> population} JSON (produced by "
            "fetch_city_populations.py). Used when "
            "--real_use_population_prob is set; falls back to "
            "real_case.inputs (Pittsburgh) if not provided."
        ),
    )
    parser.add_argument(
        "--regime_fr_max_fleet",
        type=float,
        default=None,
        help=(
            "Override max_fleet for Multi-FR / Multi-FR-Detour in regime view. "
            "Default (None) lets FRDetour fall back to num_districts for "
            "fleet-parity with partition baselines. Set explicitly (e.g. 30) "
            "when comparing FR's routing flexibility under a larger fleet."
        ),
    )
    return parser.parse_args()


def _build_data_context(args: argparse.Namespace, use_odd: bool) -> Dict[str, Any]:
    if args.mode == "real":
        return _build_data_context_real(args, use_odd)

    road_network = build_road_network(args) if args.mode == "real" else None

    grid_geodata = build_geodata(args)
    grid_prob = build_prob_dict(grid_geodata)
    grid_omega = build_omega_dict(grid_geodata, use_odd=use_odd)

    return {
        "road_network": road_network,
        "fr": (grid_geodata, grid_prob, grid_omega),
        "grid": (grid_geodata, grid_prob, grid_omega),
        "tp": (grid_geodata, grid_prob, grid_omega),
        "od": (grid_geodata, grid_prob, grid_omega),
    }


def _real_population_prob(geodata, args) -> Dict[str, float]:
    """Build a population-weighted prob_dict for the loaded geodata.

    Source priority:
      1. ``--population_json <file>`` (per-city ACS dump from
         ``fetch_city_populations.py``).
      2. ``real_case.inputs.load_probability_from_population`` (Pittsburgh
         legacy path).
      3. Uniform fallback if neither is available.
    """
    # Path 1: explicit JSON dump
    pop_json = getattr(args, "population_json", None)
    if pop_json:
        with open(pop_json) as f:
            pop_full = json.load(f)
        # Map full GEOID → short_GEOID (last 7 chars after stripping prefix)
        full_to_short = {}
        for full_id, pop in pop_full.items():
            raw = full_id.replace("1500000US", "")
            short = raw[-7:]
            full_to_short[short] = float(pop)
        total = sum(full_to_short.get(b, 0.0)
                    for b in geodata.short_geoid_list)
        if total > 0:
            prob = {b: full_to_short.get(b, 0.0) / total
                    for b in geodata.short_geoid_list}
            print(f"[real-data] population prob from {pop_json}: "
                  f"{sum(1 for v in prob.values() if v > 0)}/{len(prob)} non-zero")
            return prob
        print(f"[real-data] population JSON {pop_json} has zero total; falling back")

    # Path 2: Pittsburgh legacy
    try:
        from real_case.inputs import load_probability_from_population
        return load_probability_from_population(geodata)
    except Exception as e:
        print(f"[real-data] population prob unavailable ({e}); using uniform")
        return build_prob_dict(geodata)


def _build_data_context_real(args: argparse.Namespace, use_odd: bool) -> Dict[str, Any]:
    """Real-data variant.

    Three ways to specify the geodata, in priority order:
      1. ``--geoid_list <file>`` — pre-built list (one GEOID per line);
         use this for non-Pittsburgh cities. Requires ``--shapefile``.
      2. ``--shapefile`` + Pittsburgh ``BG_GEOID_LIST`` (legacy path):
         loads the full Pittsburgh list and optionally subsets by
         centroid distance.
      3. Default: ``real_case.inputs.load_geodata()`` (Pittsburgh).
    """
    import numpy as np
    from lib.data import GeoData
    from lib.road_network import RoadNetwork

    n_subset = int(args.real_subset_size)

    if args.geoid_list:
        # Path 1: explicit per-city list
        if not args.shapefile:
            raise ValueError("--geoid_list requires --shapefile")
        with open(args.geoid_list) as f:
            geoid_list = [l.strip() for l in f if l.strip()]
        if n_subset > 0 and n_subset < len(geoid_list):
            geoid_list = geoid_list[:n_subset]
        geodata = GeoData(args.shapefile, geoid_list, level="block_group")
    else:
        # Path 2/3: Pittsburgh-only legacy path
        from real_case.inputs import load_geodata
        from config import DATA_PATHS
        g_full = load_geodata()
        if n_subset > 0 and n_subset < len(g_full.short_geoid_list):
            positions = np.array([g_full.pos[b] for b in g_full.short_geoid_list])
            center = positions.mean(axis=0)
            order = np.argsort(np.linalg.norm(positions - center, axis=1))
            subset_geoids = [g_full.short_geoid_list[i] for i in order[:n_subset]]
            geodata = GeoData(DATA_PATHS["shapefile"], subset_geoids, level="block_group")
        else:
            geodata = g_full

    if args.real_use_population_prob:
        prob = _real_population_prob(geodata, args)
    else:
        prob = build_prob_dict(geodata)
    omega = build_omega_dict(geodata, use_odd=use_odd)

    road_network = None
    if args.road_network:
        bounds = geodata.gdf.to_crs("EPSG:4326").total_bounds
        west, south, east, north = bounds
        pad = 0.005
        print(f"[real-data] Auto-bbox: N={north + pad:.4f} S={south - pad:.4f} "
              f"E={east + pad:.4f} W={west - pad:.4f}")
        road_network = RoadNetwork.from_bbox(
            north + pad, south - pad, east + pad, west - pad,
        )
        # Pre-compute road-network shortest-path distances between BG
        # centroids so geodata.get_dist returns road km. This makes
        # linehaul (K_i) and any baseline routing that calls get_dist
        # use real road distances instead of Euclidean.
        if hasattr(geodata, "attach_road_distances"):
            try:
                geodata.attach_road_distances(road_network)
                print(f"[real-data] road distance matrix attached "
                      f"({len(geodata.short_geoid_list)}^2 centroid pairs)")
            except Exception as e:
                print(f"[real-data] road distance matrix attach failed: {e}")

    print(f"[real-data] {len(geodata.short_geoid_list)} BGs | "
          f"prob source={'population' if args.real_use_population_prob else 'uniform'} | "
          f"road_network={'yes' if road_network is not None else 'no'}")

    return {
        "road_network": road_network,
        "fr": (geodata, prob, omega),
        "grid": (geodata, prob, omega),
        "tp": (geodata, prob, omega),
        "od": (geodata, prob, omega),
    }


def _build_service_specs(args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    max_joint_k = min(20, args.grid_size * args.grid_size) if args.mode == "synthetic" else 20
    joint_k_values = list(range(1, max_joint_k + 1))
    paired_k_values = _spread_int_values(max_joint_k, 4)
    fr_fleet_values = list(range(1, 21))
    fr_detour_fleet_values = _spread_int_values(20, 5)
    sp_t_values = [0.10, 0.20, 0.30, 0.50, 0.80]
    tp_t_values = [0.05, 0.10, 0.15, 0.25, 0.40]
    tp_max_fleet_values = [20, 40, 80, 120]
    vcc_fleet_values = [5, 10, 20, 35, 50]
    vcc_walk_values = [0.10, 0.20, 0.30, 0.50]
    dro_eps_values = [1e-3, 3e-3, 1e-2, 3e-2]
    fr_delta_values = [0.25, 0.50, 1.00, 1.50]
    od_tmin_values = list(np.geomspace(1.0 / 300.0, 1.0 / 30.0, 20))

    specs: Dict[str, Dict[str, Any]] = {
        "multi_fr": {
            "display_name": "Multi-FR (Jacquillat)",
            "data_group": "fr",
            "base_lambda": args.Lambda,
            "base_wr": args.wr,
            "varying_note": "vary route/fleet budget (delta=0)",
            "settings": _primary_settings(
                "max_fleet", fr_fleet_values
            ),
            "make_method": lambda s: FRDetour(
                delta=0.0,
                max_iters=args.rs_iters,
                max_fleet=float(s["max_fleet"]),
                name="Multi-FR (Jacquillat)",
            ),
        },
        "multi_fr_detour": {
            "display_name": "Multi-FR-Detour (Jacquillat)",
            "data_group": "fr",
            "base_lambda": args.Lambda,
            "base_wr": args.wr,
            "varying_note": "vary route/fleet budget and detour allowance",
            "settings": _cartesian_settings(
                {
                    "max_fleet": fr_detour_fleet_values,
                    "delta": fr_delta_values,
                }
            ),
            "make_method": lambda s: FRDetour(
                delta=float(s["delta"]),
                max_iters=args.rs_iters,
                max_fleet=float(s["max_fleet"]),
            ),
        },
        "sp_lit": {
            # The hyper view is a per-method diagnostic, and this one sweeps a
            # timetable his paper does not have, so it is named for what it is.
            "display_name": "Carlsson cuts + our timetable",
            "data_group": "grid",
            "base_lambda": args.Lambda,
            "base_wr": args.wr,
            "varying_note": "vary T_fixed and num_districts",
            "settings": _cartesian_settings(
                {
                    "num_districts": paired_k_values,
                    "T_fixed": sp_t_values,
                }
            ),
            "make_method": lambda s: CarlssonPartition(T_fixed=float(s["T_fixed"])),
        },
        "tp_lit": {
            "display_name": "Temporal-only (Liu)",
            "data_group": "tp",
            "base_lambda": args.Lambda,
            "base_wr": args.wr,
            "varying_note": "vary T_fixed and max_fleet",
            "settings": _cartesian_settings(
                {
                    "T_fixed": tp_t_values,
                    "max_fleet": tp_max_fleet_values,
                }
            ),
            "make_method": lambda s: TemporalOnly(
                T_fixed=float(s["T_fixed"]),
                max_fleet=int(s["max_fleet"]),
                n_candidates=args.tp_candidates,
                region_km=args.tp_region_km,
                region_low=args.tp_region_low,
            ),
        },
        "joint_nom": {
            "display_name": "Joint-Nom",
            "data_group": "grid",
            "base_lambda": args.Lambda,
            "base_wr": args.wr,
            "varying_note": "vary num_districts",
            "settings": _primary_settings(
                "num_districts", joint_k_values
            ),
            "make_method": lambda s: JointNom(
                max_iters=args.rs_iters,
            ),
        },
        "joint_dro": {
            "display_name": "Joint-DRO",
            "data_group": "grid",
            "base_lambda": args.Lambda,
            "base_wr": args.wr,
            # epsilon (Wasserstein radius) is a robustness knob, not a
            # provider-vs-user Pareto knob — sweeping it mixes a different
            # effect into the cloud. Keep Joint-DRO at the CLI --epsilon and
            # only sweep num_districts here. Put epsilon in a dedicated
            # robustness plot instead.
            "varying_note": "vary num_districts (epsilon fixed at --epsilon; not a Pareto knob)",
            "settings": _primary_settings(
                "num_districts",
                [v for v in _spread_int_values(max_joint_k, 5) if v >= 1],
            ),
            "make_method": lambda s: JointDRO(
                epsilon=float(args.epsilon),
                max_iters=args.rs_iters,
            ),
        },
        "vcc": {
            "display_name": "VCC",
            "data_group": "od",
            "base_lambda": args.Lambda,
            "base_wr": args.wr,
            "varying_note": "vary fleet_size and max_walk_km",
            "settings": _cartesian_settings(
                {
                    "fleet_size": vcc_fleet_values,
                    "max_walk_km": vcc_walk_values,
                }
            ),
            "make_method": lambda s: VCC(
                fleet_size=int(s["fleet_size"]),
                max_walk_km=float(s["max_walk_km"]),
            ),
        },
        "od": {
            "display_name": "OD",
            "data_group": "od",
            "base_lambda": args.Lambda,
            "base_wr": args.wr,
            "varying_note": "vary T_min",
            "settings": _primary_settings(
                "T_min", od_tmin_values
            ),
            "make_method": lambda s: FullyOD(T_min=float(s["T_min"])),
        },
    }

    selected = args.services or [
        "multi_fr", "multi_fr_detour",
        "sp_lit", "tp_lit", "joint_nom", "joint_dro", "vcc", "od"
    ]
    for key in selected:
        specs[key]["settings"] = specs[key]["settings"][:args.settings_per_baseline]
    return {key: specs[key] for key in selected}


def _od_fleet_grid(Lambda: float) -> List[int]:
    """Lambda-scaled fleet-size candidates for OD's queueing optimization.

    Sizes the grid so the minimum vehicle count keeps utilisation below
    ~85% at the given arrival rate. Rough calculation:
        required_fleet ≈ ceil(Lambda · round_trip_h / 0.85)
    where round_trip ≈ 4 km at 30 km/h = 0.133 h. Candidates span from
    near-saturation (cheap, moderate queue) to large-fleet (near-zero queue).
    """
    round_trip_h = 4.0 / 30.0
    min_fleet = max(3, int(np.ceil(Lambda * round_trip_h / 0.85)))
    raw = [
        min_fleet,
        int(np.ceil(min_fleet * 1.25)),
        int(np.ceil(min_fleet * 1.5)),
        int(np.ceil(min_fleet * 2.0)),
        int(np.ceil(min_fleet * 3.0)),
    ]
    return sorted(set(raw))


def _shared_sim_kwargs(args) -> Dict[str, Any]:
    """Evaluation settings every partition baseline is scored under.

    One dict, built once from the CLI, handed to Spatial-only, Joint-Nom and
    Joint-DRO alike.  Services may design differently; they are not allowed to
    be evaluated differently.
    """
    return {
        "queueing": bool(getattr(args, "queueing", True)),
        "horizon_h": float(getattr(args, "horizon_h", 6.0)),
        "crn_seed": int(getattr(args, "crn_seed", 20260830)),
        "vehicle_capacity": float(args.vehicle_capacity),
        "chance_eps": float(args.capacity_eps),
    }


# Designs for regime-insensitive baselines (design ignores Lambda/wr/wv) are
# memoized per process so the regime grid re-simulates but does not re-solve.
_REGIME_INSENSITIVE_DESIGN_MEMO: Dict[Any, Any] = {}


def _infeasible_reason(candidates) -> str:
    """Name what would have to give for a cell to have ANY feasible pair.

    Called only when no candidate passes both screens.

      capacity                  seats fail everywhere, and some pair would
                                return in time -- relaxing seats alone helps
      return_time               return time fails everywhere, and some pair
                                fits the vehicle -- relaxing it alone helps
      capacity_and_return_time  each is satisfiable on its own but never
                                together, or every pair fails both

    The third is not a tie-break. On Pittsburgh at Lambda=100, short intervals
    failed only on return time and long ones only on seats, with no pair in
    between; labelling that "a batch does not fit the vehicle" named half of
    the problem and pointed at the wrong fix.
    """
    seats_ok = any(c.get("seats_feasible", True) for c in candidates)
    return_ok = any(c.get("return_time_feasible", True) for c in candidates)
    if return_ok and not seats_ok:
        return "capacity"
    if seats_ok and not return_ok:
        return "return_time"
    return "capacity_and_return_time"


class _PartitionKSweep:
    """Wrapper that sweeps num_districts for a partition baseline.

    For each call to custom_simulate, tries each K in ``k_grid``,
    runs design + simulate for each, and returns the result with the
    lowest aggregate cost (provider + wr * user_time * Lambda).
    The reported EvaluationResult uses per-rider metrics as usual.
    """

    def __init__(self, base_cls, k_grid, ctor_grid=None,
                 regime_insensitive=False, screen_capacity=None, screen_eps=0.05,
                 sim_kwargs=None, t_multipliers=None,
                 **base_kwargs):
        """Sweep partition method over K and (optionally) a constructor-arg grid.

        ``ctor_grid`` is an optional dict mapping constructor-arg name to
        list of values. The wrapper sweeps the Cartesian product of K and
        those values, re-instantiating the baseline for each combo.

        ``regime_insensitive=True`` declares that ``base_cls.design`` ignores
        (Lambda, wr, wv) — e.g. CarlssonPartition with a fixed ``T_fixed`` —
        so identical designs can be memoized across regime points within a
        process instead of being re-solved at every (Lambda, wr) grid point.
        Only the simulation step depends on the regime in that case.
        """
        self.base_cls = base_cls
        self.k_grid = list(k_grid)
        self.ctor_grid = dict(ctor_grid) if ctor_grid else {}
        # Shared capacity screen.  Methods that take their interval as exogenous
        # (Spatial-only's T_fixed, Temporal-only's) never check whether the resulting batch
        # fits in a vehicle, so at Lambda=300 Spatial-only's T=0.5 h implies 50 users
        # per dispatch against a 12-seat vehicle.  Screening every combo at one
        # capacity is what makes the sweep a comparison of designs rather than
        # of whose vehicle was biggest.  None disables the screen.
        # Named screen_* so they cannot be confused with a baseline's own
        # capacity argument: everything else here lands in **base_kwargs and is
        # forwarded to base_cls, so a bare `capacity` would be swallowed by the
        # screen instead of reaching TemporalOnly(capacity=...).
        self.screen_capacity = screen_capacity
        self.screen_eps = float(screen_eps)
        self.regime_insensitive = bool(regime_insensitive)
        # Evaluation-side settings for the shared `simulate_design` (queueing,
        # speed, horizon, CRN seed).  Kept apart from base_kwargs, which are
        # constructor arguments of the DESIGN class: the whole point is that
        # every partition method is scored by the same evaluator under the same
        # settings while designing however it likes.  Not forwarded to a
        # baseline that brings its own custom_simulate (Temporal-only), which
        # models vehicle availability its own way.
        self.sim_kwargs = dict(sim_kwargs or {})
        # Intervals to offer around the one the method computes, as multipliers
        # of its own T*.  A method whose T is EXOGENOUS (Spatial-only's T_fixed,
        # Temporal-only's) already gets a grid through ctor_grid and searched
        # ~17 designs a cell after screening; a method that computes T* offered
        # one interval per K searched ~3.  The winner is then chosen by
        # aggregate cost -- the rule the exogenous method's grid is searched
        # under, and NOT the rule T* optimises -- so the comparison was partly
        # best-of-17 against best-of-3.  Offering neighbouring intervals evens
        # the search budget.  T* is unchanged and is still what the method
        # proposes; this only stops the aggregate panel from being a statement
        # about grid sizes.  None keeps one interval per K.
        self.t_multipliers = list(t_multipliers) if t_multipliers else None
        # Absolute headways to ALSO evaluate with every district sharing one
        # interval.  This is the temporal lever of the 2x2: the joint model
        # gives each district its own C_i, and whether that differentiation is
        # worth anything is a separate question from whether optimising the
        # partition is.  Comparing against an external method with a fixed
        # headway confounds the two, because that headway was chosen by someone
        # else and may simply be bad.  Same partition, one OPTIMISED c_bar,
        # recorded alongside -- so the gap is differentiation and nothing else.
        # Set from base_kwargs so the recorded controls name the policy.
        self._one_headway = bool(base_kwargs.get("common_interval_grid"))
        # The uniform-headway policy is NOT applied here. It belongs inside the
        # partition search -- see Partition.random_search(common_interval_grid=)
        # -- because a partition must be optimised UNDER the policy it will run
        # under. Restricting a finished design instead prices a
        # mis-specification and inflated this ablation's interaction term.
        self._warned_sim_kwargs = False
        self.base_kwargs = base_kwargs

    def _iter_ctor_combos(self):
        import itertools
        if not self.ctor_grid:
            yield {}
            return
        keys = list(self.ctor_grid.keys())
        for vals in itertools.product(*(self.ctor_grid[k] for k in keys)):
            yield dict(zip(keys, vals))

    def design(self, geodata, prob_dict, Omega_dict, J_function,
               num_districts, **kwargs):
        # No solve here: run_baseline passes the returned design straight into
        # custom_simulate, which sweeps and re-designs every combo itself. A
        # real solve here was pure discarded work.
        self._design_extra = kwargs
        return None

    @staticmethod
    def _scaled(design, mult):
        """The same design with every dispatch interval scaled by ``mult``.

        The partition, depot and roots are untouched; only the headway moves.
        A shallow copy is enough because dispatch_intervals is replaced with a
        fresh dict rather than mutated -- mutating it would rewrite the design
        the memo hands out and every later multiplier would compound.
        """
        import copy
        if mult == 1.0:
            return design
        d = copy.copy(design)
        d.dispatch_intervals = {k: float(v) * float(mult)
                                for k, v in (design.dispatch_intervals or {}).items()}
        # vehicles_by_district was sized for the ORIGINAL headway; leaving it
        # would hand the evaluator a stale fleet for a different interval.
        d.vehicles_by_district = {}
        return d

    def custom_simulate(self, design, geodata, prob_dict, Omega_dict,
                        J_function, Lambda, wr, wv,
                        fleet_cost_rate=0.0, **kwargs):
        from lib.baselines.base import (simulate_design, aggregate_selection_cost,
                                        candidate_record, with_common_interval,
                                        per_rider_selection_cost)

        from lib.capacity import feasibility

        best_result = None
        best_sel = float("inf")
        best_design = None
        # Fallback if the screen rejects everything: keep the least-overloaded
        # combo rather than crashing, but never let it pass as feasible.
        fallback_result = None
        fallback_design = None
        # A second fallback for cells where the batch FITS but a fixed fleet
        # cannot keep up. Kept apart from the capacity fallback, which picks
        # the least-overloaded design; here the cheapest one is reported.
        return_fallback = None
        return_fallback_design = None
        return_fallback_cost = float("inf")
        n_return_screened = 0
        fallback_load = float("inf")
        n_screened = 0
        n_total = 0
        # Every candidate, so the same grid can be re-scored under a different
        # selection rule later without re-solving.  Selection here stays
        # aggregate -- that is what a provider pays and it is the honest
        # cross-method standard -- but the paper's own objective is per-rider,
        # and a reader should be able to see both from one run.
        candidates = []
        design_kw = dict(self._design_extra) if hasattr(self, "_design_extra") else {}
        for key in ("Lambda", "wr", "wv"):
            design_kw.pop(key, None)

        mults = self.t_multipliers or [1.0]

        for k in self.k_grid:
            for ctor_extra in self._iter_ctor_combos():
                method = self.base_cls(**{**self.base_kwargs, **ctor_extra})
                memo_key = None
                if self.regime_insensitive:
                    memo_key = (
                        self.base_cls.__name__, k,
                        tuple(sorted(ctor_extra.items())),
                        tuple(sorted(design_kw.items())),
                    )
                if memo_key is not None and memo_key in _REGIME_INSENSITIVE_DESIGN_MEMO:
                    d_base = _REGIME_INSENSITIVE_DESIGN_MEMO[memo_key]
                else:
                    d_base = method.design(geodata, prob_dict, Omega_dict, J_function, k,
                                           Lambda=Lambda, wr=wr, wv=wv, **design_kw)
                    if memo_key is not None:
                        _REGIME_INSENSITIVE_DESIGN_MEMO[memo_key] = d_base

                # One solve per (K, ctor); the variants only re-evaluate it at
                # other headways, so this costs simulation and not optimisation.
                # Two policies share that solve: the method's own per-district
                # intervals scaled by each multiplier, and -- when a grid is
                # given -- the same partition with ONE headway for every
                # district.  Recording both against one partition is what makes
                # the temporal lever separable from the spatial one.
                # These re-evaluate ONE solved design at neighbouring headways;
                # they even the search budget against methods whose interval is
                # exogenous. The uniform-headway POLICY is a different thing and
                # lives inside the partition search, not here.
                _policy = ("one_headway" if getattr(self, "_one_headway", False)
                           else "per_district")
                variants = [(self._scaled(d_base, m),
                             {"policy": _policy, "t_multiplier": float(m)})
                            for m in mults]
                for d, variant_ctl in variants:
                    mult = variant_ctl.get("t_multiplier", 1.0)
                    if hasattr(method, "custom_simulate"):
                        # A baseline's own custom_simulate takes the shared
                        # evaluator settings only if it declares **kwargs to
                        # pass them down.  Temporal-only does not: it models
                        # driver availability its own way (Liu and Luo's
                        # carryover), so `queueing` has no meaning there.  Say
                        # so rather than dropping the settings quietly.
                        import inspect as _inspect
                        _accepts = any(
                            q.kind is q.VAR_KEYWORD
                            for q in _inspect.signature(
                                method.custom_simulate).parameters.values()
                        )
                        if self.sim_kwargs and not _accepts and not self._warned_sim_kwargs:
                            self._warned_sim_kwargs = True
                            print(f"      [eval] {self.base_cls.__name__}.custom_simulate "
                                  f"does not take the shared evaluator settings "
                                  f"({', '.join(sorted(self.sim_kwargs))}); it simulates "
                                  f"on its own terms")
                        r = method.custom_simulate(
                            d, geodata, prob_dict, Omega_dict, J_function,
                            Lambda, wr, wv, fleet_cost_rate,
                            **(self.sim_kwargs if _accepts else {}),
                        )
                    else:
                        r = simulate_design(
                            d, geodata, prob_dict, Omega_dict, J_function,
                            Lambda, wr, wv, fleet_cost_rate=fleet_cost_rate,
                            **self.sim_kwargs,
                        )
                    n_total += 1
                    combo_feasible = True
                    if self.screen_capacity is not None:
                        # Screen on the geodata the design was SOLVED on.  The
                        # joint baselines refine a synthetic grid first, so
                        # their assignment is in the refined space; screening it
                        # against the original 25-block geodata indexed a
                        # 100x100 matrix with the wrong ids and silently scored
                        # different districts.
                        _meta = getattr(d, "service_metadata", None) or {}
                        _sg = _meta.get("refined_geodata", geodata)
                        _sp = _meta.get("refined_prob_dict", prob_dict)
                        chk = feasibility(d, _sg, _sp, Lambda,
                                          self.screen_capacity, self.screen_eps)
                        if chk.applicable and not chk.feasible:
                            n_screened += 1
                            combo_feasible = False
                            if chk.max_load < fallback_load:
                                fallback_load = chk.max_load
                                fallback_result = r
                                fallback_design = d

                    seats_ok = combo_feasible
                    sel_cost = aggregate_selection_cost(r, Lambda, wr)
                    # A service run with a FIXED fleet per district is feasible
                    # only if that fleet keeps up. It is folded into the same
                    # feasibility flag the capacity screen sets, deliberately:
                    # about twenty call sites across the report, the per-rider
                    # panel, the frontier plot, the checker and the ablation
                    # already exclude candidates on that flag, and a second,
                    # separately named flag would be silently ignored by every
                    # one of them. Which constraint failed is recorded too.
                    return_ok = getattr(r, "fleet_requirement_met", None) is not False
                    if not return_ok:
                        n_return_screened += 1
                        combo_feasible = False
                        if seats_ok and sel_cost < return_fallback_cost:
                            return_fallback_cost = sel_cost
                            return_fallback = r
                            return_fallback_design = d
                    # Every combo is recorded, feasible or not.  Recording only
                    # the screened-in ones meant a cell where the screen
                    # rejected EVERYTHING produced an empty list, the row then
                    # carried no candidates at all, and a downstream panel that
                    # keys on their presence silently skipped the cell instead
                    # of reporting that the design does not fit in the vehicle.
                    rec = candidate_record(
                        r, Lambda, wr,
                        controls={
                            "K": int(k),
                            **variant_ctl,
                            **{kk: vv for kk, vv in ctor_extra.items()},
                        },
                        capacity_feasible=combo_feasible,
                    )
                    # How different this design's per-district headways are.
                    # The ablation's precondition -- whether the model
                    # differentiates C_i at all -- cannot be read off the
                    # persisted design, because the design persisted is the
                    # WINNER, and if a common-interval variant wins its spread
                    # is zero by construction. It has to be recorded per
                    # candidate.
                    rec["seats_feasible"] = bool(seats_ok)
                    rec["return_time_feasible"] = bool(return_ok)
                    # Districts actually produced, which can be fewer than K:
                    # Carlsson's cuts drop any region containing no block
                    # centroid, so asking for 12 on 25 block groups may yield
                    # fewer, and the fleet is charged for the realised count.
                    rec["n_districts"] = len(getattr(d, "district_roots", []) or [])
                    _iv = sorted((d.dispatch_intervals or {}).values())
                    rec["interval_spread"] = (
                        float((_iv[-1] - _iv[0]) / _iv[-1])
                        if len(_iv) > 1 and _iv[-1] > 0 else 0.0
                    )
                    # Also at top level, so artifacts written before `controls`
                    # existed and artifacts written after it read the same way.
                    rec["K"] = int(k)
                    rec["t_multiplier"] = float(mult)
                    rec["ctor"] = {kk: (float(vv) if isinstance(vv, (int, float)) else vv)
                                   for kk, vv in ctor_extra.items()}
                    candidates.append(rec)
                    if not combo_feasible:
                        continue
                    if sel_cost < best_sel:
                        best_sel = sel_cost
                        best_result = r
                        best_design = d

        # Never drop coverage silently: say what the screen removed.
        if n_screened:
            print(f"      [capacity] {self.base_cls.__name__}: {n_screened}/{n_total} "
                  f"combos exceed Q={self.screen_capacity} at Lambda={Lambda:g}")
        if n_return_screened:
            print(f"      [return-time] {self.base_cls.__name__}: {n_return_screened}/"
                  f"{n_total} combos need more vehicles than the fixed fleet "
                  f"at Lambda={Lambda:g}")
        if best_result is None and fallback_result is not None:
            print(f"      [capacity] {self.base_cls.__name__}: NO feasible combo at "
                  f"Q={self.screen_capacity}, Lambda={Lambda:g}; reporting the least "
                  f"overloaded (max load {fallback_load:.1f}) -- this row is INFEASIBLE")
            # The flag has to travel with the row.  It used to exist only as a
            # line on stdout, and the launcher piped that through `tail -10`, so
            # four of Chicago's nine Joint-Nom cells were capacity-infeasible
            # designs reported as ordinary results -- one of them scored as a
            # win.  A reader of the JSON had no way to know.
            fallback_result.selection_candidates = candidates
            fallback_result.capacity_infeasible = True
            fallback_result.infeasible_reason = _infeasible_reason(candidates)
            fallback_result.capacity_max_load = float(fallback_load)
            fallback_result.selected_design = fallback_design
            return fallback_result
        if best_result is None and return_fallback is not None:
            print(f"      [return-time] {self.base_cls.__name__}: NO combo at "
                  f"Lambda={Lambda:g} where the fixed fleet keeps up; reporting "
                  f"the cheapest -- this row is INFEASIBLE")
            return_fallback.selection_candidates = candidates
            return_fallback.capacity_infeasible = True
            return_fallback.infeasible_reason = _infeasible_reason(candidates)
            return_fallback.selected_design = return_fallback_design
            return return_fallback
        if best_result is None:
            raise RuntimeError("No partition sweep combo produced a result.")
        best_result.selection_candidates = candidates
        best_result.capacity_infeasible = False
        best_result.infeasible_reason = None
        # The design that WON, not the one design() happened to return: the
        # wrapper re-solves every combo, so those are different objects.
        best_result.selected_design = best_design
        return best_result


class _FRDetourSweep:
    """Wrapper that sweeps delta and max_fleet for FR-Detour.

    For each call to custom_simulate, tries each (delta, fleet) combo,
    runs design + custom_simulate, and returns the result with the lowest
    aggregate cost. Uses reduced solver params for memory safety.

    If ``combos`` is provided, only those (delta, fleet) pairs are tried
    instead of the full Cartesian product of delta_grid × fleet_grid.
    """

    def __init__(self, delta_grid=None, fleet_grid=None, combos=None,
                 T_values=None,
                 max_iters=5, n_saa=15, max_cg_iters=15, **extra_kw):
        if combos is not None:
            self.combos = [(float(d), float(f)) for d, f in combos]
        else:
            self.combos = [
                (float(d), float(f))
                for d in (delta_grid or [0.5])
                for f in (fleet_grid or [3])
            ]
        self.T_values = T_values
        self.max_iters = max_iters
        self.n_saa = n_saa
        self.max_cg_iters = max_cg_iters
        self.extra_kw = extra_kw

    def design(self, geodata, prob_dict, Omega_dict, J_function,
               num_districts, **kwargs):
        self._design_args = (geodata, prob_dict, Omega_dict, J_function,
                             num_districts)
        self._design_kw = {k: v for k, v in kwargs.items()
                           if k not in ("Lambda", "wr", "wv")}
        self._design_regime = {k: kwargs[k] for k in ("Lambda", "wr", "wv")
                               if k in kwargs}
        # No solve here: custom_simulate re-designs every combo (including the
        # first) and ignores the design passed in, so a full Benders/CG solve
        # here was pure discarded work.
        return None

    def custom_simulate(self, design, geodata, prob_dict, Omega_dict,
                        J_function, Lambda, wr, wv,
                        fleet_cost_rate=0.0, **kwargs):
        from lib.baselines.base import aggregate_selection_cost, candidate_record

        args = self._design_args
        extra = dict(self._design_kw)

        best_result = None
        best_sel = float("inf")
        best_design = None
        candidates = []

        for delta, fleet in self.combos:
                try:
                    method = FRDetour(
                        delta=delta,
                        max_fleet=float(fleet),
                        max_iters=self.max_iters,
                        n_saa=self.n_saa,
                        max_cg_iters=self.max_cg_iters,
                        T_values=self.T_values,
                        **self.extra_kw,
                    )
                    d = method.design(
                        *args, Lambda=Lambda, wr=wr, wv=wv, **extra,
                    )
                    r = method.custom_simulate(
                        d, geodata, prob_dict, Omega_dict, J_function,
                        Lambda, wr, wv, fleet_cost_rate=fleet_cost_rate,
                    )
                    sel = aggregate_selection_cost(r, Lambda, wr)
                    candidates.append(candidate_record(
                        r, Lambda, wr,
                        controls={"delta": float(delta), "max_fleet": float(fleet)},
                    ))
                    if sel < best_sel:
                        best_sel = sel
                        best_result = r
                        best_design = d
                except Exception as exc:
                    print(f"    [FR sweep] delta={delta}, fleet={fleet} "
                          f"failed: {exc}")
        if best_result is None:
            raise RuntimeError("All FR configs failed.")
        best_result.selection_candidates = candidates
        best_result.selected_design = best_design
        return best_result


def _regime_settings(lambdas: List[float], wrs: List[float]) -> List[Dict[str, Any]]:
    """Shared (Lambda, wr) grid reused across every baseline in regime view."""
    settings: List[Dict[str, Any]] = []
    for lam in lambdas:
        for wr in wrs:
            settings.append(
                {
                    "Lambda": float(lam),
                    "wr": float(wr),
                    "setting_label": f"Λ={_label_value(lam)}, wr={_label_value(wr)}",
                }
            )
    return settings


def _build_regime_specs(args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    """Service specs for the regime view.

    Each baseline sweeps the same shared (Lambda, wr) grid at its own
    library defaults. `make_method` ignores the setting dict (Lambda / wr
    are applied by `_run_setting_task` as per-setting overrides passed into
    `run_baseline`). Every cloud point therefore represents "method M's best
    design at system regime (Λ, wr)" — same axes, same interpretation.
    """
    shared_settings = _regime_settings(args.regime_lambdas, args.regime_wrs)
    first_lambda = float(args.regime_lambdas[0]) if args.regime_lambdas else float(args.Lambda)
    first_wr = float(args.regime_wrs[0]) if args.regime_wrs else float(args.wr)
    regime_note = (
        "shared (Λ, wr) regime sweep at method library defaults; "
        "wv pinned to 1.0"
    )

    fr_max_fleet = (
        float(args.regime_fr_max_fleet)
        if getattr(args, "regime_fr_max_fleet", None) is not None
        else None
    )
    fr_fleet_note = (
        f" (max_fleet={fr_max_fleet:g})"
        if fr_max_fleet is not None
        else " (max_fleet falls back to num_districts)"
    )

    # Build extended T_values grid for FR so it can explore longer
    # dispatch intervals comparable to partition methods' Newton T*.
    # Denser grid in [0.1, 1.0] so FR can approximate Joint's continuous T*
    # (which lands near 0.11, 0.33, 0.88 in our regime sweep).
    fr_t_max = float(getattr(args, "fr_t_max", 3.0))
    base_t = [0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
              0.5, 0.625, 0.75, 0.875, 1.0]
    extended_t = [1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    fr_t_values = sorted(set(t for t in base_t + extended_t if t <= fr_t_max + 1e-9))

    if getattr(args, "fr_t_dense", False):
        # Insert midpoints between every adjacent pair → roughly doubles density.
        midpoints = [(fr_t_values[i] + fr_t_values[i + 1]) / 2.0
                     for i in range(len(fr_t_values) - 1)]
        fr_t_values = sorted(set(fr_t_values + [round(m, 6) for m in midpoints]))

    fr_t_note = f" (T_values up to {fr_t_max:g}h, {len(fr_t_values)} values)"

    specs: Dict[str, Dict[str, Any]] = {
        "multi_fr": {
            "display_name": "Multi-FR (Jacquillat)",
            "data_group": "fr",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": regime_note + " (sweep fleet ∈ {3, 5, 8, 12} at delta=0; best by aggregate cost)",
            "settings": list(shared_settings),
            "make_method": lambda s: _FRDetourSweep(
                combos=[(0.0, 3), (0.0, 5), (0.0, 8), (0.0, 12)],
                T_values=fr_t_values,
                max_iters=8, n_saa=20, max_cg_iters=20,
                capacity=int(args.vehicle_capacity),
            ),
        },
        "multi_fr_detour": {
            "display_name": "Multi-FR-Detour (Jacquillat)",
            "data_group": "fr",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": regime_note + " (4 combos: delta∈{0.5,1.0} × fleet∈{3,5}; best by aggregate cost)",
            "settings": list(shared_settings),
            "make_method": lambda s: _FRDetourSweep(
                combos=[(0.5, 3), (0.5, 5), (1.0, 3), (1.0, 5)],
                T_values=fr_t_values,
                max_iters=8, n_saa=20, max_cg_iters=20,
                capacity=int(args.vehicle_capacity),
            ),
        },
        "sp_lit_per": {
            "display_name": "Carlsson cuts + our intervals",
            "data_group": "grid",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": regime_note + (
                " (Carlsson's partition with OUR per-district interval rule, "
                "one vehicle per district; sweep K, best by aggregate cost)"),
            "settings": list(shared_settings),
            # NOT Carlsson's method.  His partition balances workload so that
            # ONE deadline works everywhere; this arm hands that partition our
            # temporal lever instead.  It answers the obvious objection to the
            # feasibility result -- that he could simply give each district its
            # own interval -- and it isolates how much of the joint method's
            # advantage is the partition rather than the schedule.
            "make_method": lambda s: _PartitionKSweep(
                CarlssonPartition,
                k_grid=list(range(2, 13)),
                ctor_grid={"T_fixed": [None]},
                chance_eps=args.capacity_eps,
                vehicle_capacity=args.vehicle_capacity,
                screen_capacity=args.vehicle_capacity, screen_eps=args.capacity_eps,
                sim_kwargs={**_shared_sim_kwargs(args), "vehicles_per_district": 1},
                # T* now responds to (Lambda, wr, wv), so designs cannot be
                # memoized across regime points the way the fixed-T arm's are.
                regime_insensitive=False,
                t_multipliers=list(args.joint_t_multipliers),
            ),
        },
        "sp_lit_count": {
            # His method, whole: his cuts, one vehicle per district, and his own
            # dispatching rule.  It carries the canonical name because it is the
            # only arm that should be read as "what Carlsson et al. would do".
            "display_name": "Spatial-only (Carlsson)",
            "data_group": "grid",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": regime_note + (
                " (his own dispatching rule: one vehicle per district leaves "
                "when a vehicle's worth of orders has accumulated; sweep K "
                "only, best by aggregate cost)"),
            "settings": list(shared_settings),
            # The faithful version of his service.  There is no headway in his
            # paper: inside a region the driver runs Bertsimas and Van Ryzin's
            # MTP policy, collecting a batch and routing a TSP tour through it.
            # The batch is the VEHICLE, not a swept parameter, so that both
            # methods are given the same 12 seats and his rule simply fills
            # them; the number of districts stays his only design knob.
            #
            # No capacity screen: a batch of exactly q riders cannot overflow a
            # q-seat vehicle, so the chance constraint that closes his feasible
            # window under a clock does not apply to his own rule.  The
            # stability check still runs through fleet_requirement_met, which
            # for this rule is his workload factor rather than a return time.
            "make_method": lambda s: _PartitionKSweep(
                CarlssonPartition,
                k_grid=list(range(2, 13)),
                ctor_grid={"count_triggered": [True]},
                chance_eps=args.capacity_eps,
                vehicle_capacity=args.vehicle_capacity,
                screen_capacity=None,
                sim_kwargs={**_shared_sim_kwargs(args), "vehicles_per_district": 1},
                regime_insensitive=False,
            ),
        },
        "tp_lit": {
            "display_name": "Temporal-only (Liu)",
            "data_group": "tp",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": regime_note + " (reduced T_fixed x max_fleet; best by aggregate cost)",
            "settings": list(shared_settings),
            "make_method": lambda s: _PartitionKSweep(
                TemporalOnly,
                k_grid=[int(args.districts)],  # Temporal-only ignores K, pass once
                ctor_grid={
                    # Both of Temporal-only's design parameters are exogenous in
                    # Liu and Luo -- the dispatch interval AND the shift schedule
                    # -- so both are swept, on the same grid Spatial-only gets.
                    # Two interval values against Spatial-only's six was the same
                    # search-budget asymmetry that made Joint look bad on Chicago
                    # and pinned VCC to ten vehicles: it withheld the short 0.1
                    # the aggregate rule wants at Lambda=100 and the long 0.8/1.0
                    # it wants at low wr.
                    "T_fixed": list(args.tp_t_grid),
                    # Kbar, the shift schedule, swept rather than derived. The
                    # APT LP prices delivery time only, so left to choose it the
                    # LP takes the largest option available and Temporal-only
                    # ends up owning 15 vehicles to do 3 vehicles' work. Liu and
                    # Luo take Kbar as given and study different fleet sizes;
                    # sweeping it here puts the choice under the same
                    # aggregate-cost rule that picks every other method's
                    # hyperparameters, and that rule prices the fleet.
                    "fleet_size": [int(f) for f in args.tp_fleet_grid],
                },
                screen_capacity=args.vehicle_capacity, screen_eps=args.capacity_eps,
                # TemporalOnly's own argument is `capacity`, not
                # `vehicle_capacity`; the wrong name here failed all nine Temporal-only
                # cells with a TypeError partway through a sweep.
                capacity=int(args.vehicle_capacity),
                # n_candidates=0 → fall back to real BG centroids and
                # population-weighted prob_dict (instead of random uniform points).
                n_candidates=(0 if args.mode == "real" else args.tp_candidates),
                region_km=args.tp_region_km,
                region_low=args.tp_region_low,
            ),
        },
        "joint_nom": {
            "display_name": "Joint-Nom",
            "data_group": "grid",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": regime_note + " (K swept; best K by aggregate cost)",
            "settings": list(shared_settings),
            "make_method": lambda s: _PartitionKSweep(
                JointNom, k_grid=[2, 3, 4, 5, 6],
                max_iters=args.rs_iters,
                screen_capacity=args.vehicle_capacity, screen_eps=args.capacity_eps,
                # Constructor args: these drive the DESIGN's fleet binary search.
                vehicle_capacity=args.vehicle_capacity,
                chance_eps=args.capacity_eps,
                sim_kwargs=_shared_sim_kwargs(args),
                t_multipliers=list(args.joint_t_multipliers),
            ),
        },
        "joint_one_headway": {
            "display_name": "CostAware-OneHeadway",
            "data_group": "grid",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": (regime_note + " (cost-aware territories optimised "
                             "UNDER one shared headway; Z10 of the 2x2)"),
            "settings": list(shared_settings),
            "make_method": lambda s: _PartitionKSweep(
                JointNom, k_grid=[2, 3, 4, 5, 6],
                max_iters=args.rs_iters,
                screen_capacity=args.vehicle_capacity, screen_eps=args.capacity_eps,
                vehicle_capacity=args.vehicle_capacity,
                chance_eps=args.capacity_eps,
                common_interval_grid=list(args.common_interval_grid),
                sim_kwargs=_shared_sim_kwargs(args),
                t_multipliers=list(args.joint_t_multipliers),
            ),
        },
        "balanced_one_headway": {
            "display_name": "Balanced-OneHeadway",
            "data_group": "grid",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": (regime_note + " (balanced territories under one "
                             "shared headway; Z00 of the 2x2)"),
            "settings": list(shared_settings),
            "make_method": lambda s: _PartitionKSweep(
                BalancedPartition, k_grid=[2, 3, 4, 5, 6],
                max_iters=args.rs_iters,
                screen_capacity=args.vehicle_capacity, screen_eps=args.capacity_eps,
                vehicle_capacity=args.vehicle_capacity,
                chance_eps=args.capacity_eps,
                balance_tol=args.balance_tol,
                common_interval_grid=list(args.common_interval_grid),
                sim_kwargs=_shared_sim_kwargs(args),
                t_multipliers=list(args.joint_t_multipliers),
            ),
        },
        "balanced": {
            "display_name": "Balanced-PerDistrict",
            "data_group": "grid",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": (regime_note + " (balanced territories, "
                             "per-district headways; Hess et al. 1965 "
                             "assignment; Z01 of the 2x2)"),
            "settings": list(shared_settings),
            # Deliberately identical to joint_nom's wrapper below the method
            # class: same K grid, same restarts, same capacity screen, same
            # evaluator settings, same interval grids. The arms must differ in
            # the partition rule and in nothing else, or the ablation measures
            # something other than the partition.
            "make_method": lambda s: _PartitionKSweep(
                BalancedPartition, k_grid=[2, 3, 4, 5, 6],
                max_iters=args.rs_iters,
                screen_capacity=args.vehicle_capacity, screen_eps=args.capacity_eps,
                vehicle_capacity=args.vehicle_capacity,
                chance_eps=args.capacity_eps,
                balance_tol=args.balance_tol,
                sim_kwargs=_shared_sim_kwargs(args),
                t_multipliers=list(args.joint_t_multipliers),
            ),
        },
        "joint_dro": {
            "display_name": "Joint-DRO",
            "data_group": "grid",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": regime_note + f" (K swept, epsilon={args.epsilon}; best K by aggregate cost)",
            "settings": list(shared_settings),
            "make_method": lambda s: _PartitionKSweep(
                JointDRO, k_grid=list(args.joint_k_grid),
                epsilon=float(args.epsilon),
                max_iters=args.rs_iters,
                screen_capacity=args.vehicle_capacity, screen_eps=args.capacity_eps,
                vehicle_capacity=args.vehicle_capacity,
                chance_eps=args.capacity_eps,
                sim_kwargs=_shared_sim_kwargs(args),
                t_multipliers=list(args.joint_t_multipliers),
            ),
        },
        "vcc": {
            "display_name": "VCC",
            "data_group": "od",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": regime_note + " (fleet × walk grid; best picked per regime by aggregate cost)",
            "settings": list(shared_settings),
            "make_method": lambda s: VCC(
                fleet_size_grid=[int(f) for f in args.vcc_fleet_grid],
                max_walk_grid=list(args.vcc_walk_grid),
                # Its own vehicle, not the shared van. See --vcc_capacity.
                vehicle_capacity=int(args.vcc_capacity),
            ),
        },
        "od": {
            "display_name": "OD",
            "data_group": "od",
            "base_lambda": first_lambda,
            "base_wr": first_wr,
            "varying_note": regime_note + " (queueing, fixed fleet grid; best picked per regime)",
            "settings": list(shared_settings),
            # Fixed fleet grid across all (Λ, wr) settings. At low Λ the
            # smallest fleet suffices; at high Λ it's undersized and queueing
            # pushes cost into user time. The optimizer trades fleet cost vs
            # queue wait, producing a genuine Pareto curve for OD.
            "make_method": lambda s: FullyOD(
                fleet_size_grid=[5, 10, 15, 20, 30, 50, 80],
            ),
        },
    }

    selected = args.services or [
        "multi_fr", "multi_fr_detour",
        # His own dispatching rule, not his partition on our clock.  The clock
        # arms (sp_lit, sp_lit_per) are controls that separate his partition
        # from his schedule, and are opt-in.
        "sp_lit_count", "tp_lit", "joint_nom", "joint_dro", "vcc", "od",
    ]
    missing = [k for k in selected if k not in specs]
    if missing:
        raise SystemExit(
            f"no regime-view service named {', '.join(missing)}; available: "
            f"{', '.join(sorted(specs))}")
    return {key: specs[key] for key in selected}


def _plot_cloud(df: pd.DataFrame, out_path: Path, meta: Dict[str, Any]) -> None:
    fig = plt.figure(figsize=(10.5, 8.8))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[12, 1.8], hspace=0.18)
    ax = fig.add_subplot(gs[0, 0])
    notes_ax = fig.add_subplot(gs[1, 0])
    notes_ax.axis("off")

    is_regime = meta.get("view") == "regime"
    regime_lambdas = sorted(set(meta.get("regime_lambdas") or [])) if is_regime else []
    # Marker size per Lambda (small / medium / large) so within-cloud
    # structure is visible in regime view.
    size_for_lambda: Dict[float, float] = {}
    if regime_lambdas:
        min_s, max_s = 28.0, 110.0
        if len(regime_lambdas) == 1:
            size_for_lambda[regime_lambdas[0]] = 0.5 * (min_s + max_s)
        else:
            for i, lam in enumerate(regime_lambdas):
                frac = i / (len(regime_lambdas) - 1)
                size_for_lambda[float(lam)] = min_s + frac * (max_s - min_s)

    def _sizes_for_group(group: pd.DataFrame) -> np.ndarray:
        if not is_regime or "Lambda" not in group.columns or not size_for_lambda:
            return np.full(len(group), 52.0)
        return np.array(
            [size_for_lambda.get(float(lam), 52.0) for lam in group["Lambda"].to_numpy()],
            dtype=float,
        )

    for baseline_name, group in df.groupby("baseline", sort=False):
        group = _filter_cloud_outliers(group)
        style = SERVICE_STYLES.get(baseline_name, {"color": "#333333", "marker": "o"})
        x = group["Provider cost"].to_numpy(dtype=float)
        y = group["User Total (h)"].to_numpy(dtype=float)
        valid = x > 0
        x = x[valid]
        y = y[valid]
        if len(x) >= 3:
            hull_xy = np.column_stack([np.log10(x), y])
            hull = _convex_hull(hull_xy)
            if len(hull) >= 3:
                ax.fill(
                    10 ** hull[:, 0],
                    hull[:, 1],
                    facecolor=style["color"],
                    edgecolor=style["color"],
                    alpha=0.08,
                    linewidth=1.0,
                    zorder=1,
                )
        elif len(x) == 2:
            ax.plot(x, y, "-", color=style["color"], alpha=0.20, linewidth=2.0, zorder=1)

        ax.scatter(
            group["Provider cost"],
            group["User Total (h)"],
            s=_sizes_for_group(group),
            alpha=0.78,
            color=style["color"],
            marker=style["marker"],
            edgecolors="white",
            linewidths=0.6,
            label=baseline_name,
            zorder=3,
        )
        cx = float(group["Provider cost"].median())
        cy = float(group["User Total (h)"].median())
        ax.annotate(
            baseline_name,
            (cx, cy),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            color=style["color"],
            fontweight="semibold",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Provider cost rate")
    ax.set_ylabel("User time (hours per rider)")
    if is_regime:
        lambdas_txt = ", ".join(f"{l:g}" for l in regime_lambdas) if regime_lambdas else "-"
        wrs_txt = ", ".join(f"{w:g}" for w in (meta.get("regime_wrs") or [])) or "-"
        title = (
            "Baseline Performance Clouds — shared regime sweep\n"
            f"Λ∈{{{lambdas_txt}}}, wr∈{{{wrs_txt}}}, wv={meta['wv']} (pinned); "
            f"each baseline picks best K (FR fleet fallback K={meta['districts']}); "
            f"marker size ∝ Λ"
        )
    else:
        title = (
            "Baseline Performance Clouds — per-method hyperparameter sweep\n"
            f"FR fleet fallback K={meta['districts']}, Λ={meta['Lambda']}, "
            f"wr={meta['wr']}, wv={meta['wv']}"
        )
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.2, linestyle="--", which="both")
    ax.legend(loc="best", framealpha=0.92, fontsize=8)

    notes = [
        f"{name}: {meta['varying_notes'].get(name, 'vary setting')}"
        for name in meta["display_services"]
    ]
    footer = textwrap.fill(
        "Clouds use light convex hulls in log-provider-cost space. "
        + "Varying by baseline: " + " | ".join(notes),
        width=115,
        break_long_words=False,
        break_on_hyphens=False,
    )
    notes_ax.text(
        0.0, 0.95, footer,
        ha="left", va="top", fontsize=8.2, color="#444444",
        transform=notes_ax.transAxes,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()

    # Regime view pins wv=1 so the optimization side (uses wv explicitly)
    # matches the evaluation side (builds provider_cost in km/hour with
    # implicit wv=1). See module docstring for the full rationale.
    if args.view == "regime" and args.wv != 1.0:
        print(
            f"[regime view] pinning wv=1.0 (was {args.wv}) so design-time and "
            f"evaluation-time provider costing are on the same scale."
        )
        args.wv = 1.0

    out_dir = _build_output_dir(args)
    service_specs = _build_specs_for_view(args)

    aggregate_rows: List[Dict[str, Any]] = []
    failed_settings: List[Dict[str, Any]] = []
    if args.resume and args.out_dir is None:
        print(
            "WARNING: --resume has no effect without --out_dir — the default "
            "output folder is timestamped, so no cached settings can exist in "
            "it. Pass --out_dir pointing at the previous sweep folder to "
            "actually resume."
        )
    experiment_meta = {
        "timestamp": datetime.now().isoformat(),
        "view": args.view,
        "mode": args.mode,
        "districts": args.districts,
        "grid_size": args.grid_size if args.mode == "synthetic" else None,
        "Lambda": args.Lambda,
        "wr": args.wr,
        "wv": args.wv,
        "regime_lambdas": list(args.regime_lambdas) if args.view == "regime" else None,
        "regime_wrs": list(args.regime_wrs) if args.view == "regime" else None,
        "regime_fr_max_fleet": (
            float(args.regime_fr_max_fleet)
            if args.view == "regime" and args.regime_fr_max_fleet is not None
            else None
        ),
        "fleet_cost_rate": args.fleet_cost_rate,
        # The evaluation standard every partition service was scored under.
        # Without these the numbers cannot be told apart from a run where
        # riders were never held up by a busy vehicle.
        "queueing": bool(args.queueing),
        "joint_t_multipliers": list(args.joint_t_multipliers),
        "common_interval_grid": list(args.common_interval_grid),
        "horizon_h": float(args.horizon_h),
        "crn_seed": int(args.crn_seed),
        "vehicle_capacity": float(args.vehicle_capacity),
        "vcc_capacity": int(args.vcc_capacity),
        "capacity_eps": float(args.capacity_eps),
        "epsilon": args.epsilon,
        "use_odd": args.use_odd,
        "services": list(service_specs.keys()),
        "display_services": [spec["display_name"] for spec in service_specs.values()],
        "varying_notes": {
            spec["display_name"]: spec.get("varying_note", "vary setting")
            for spec in service_specs.values()
        },
        "settings_per_baseline": args.settings_per_baseline,
        "jobs": args.jobs,
        "fixed_lambda": args.view != "regime",
        "tp_candidates": args.tp_candidates,
        "tp_region_km": args.tp_region_km,
        "tp_region_low": args.tp_region_low,
        "shapefile": getattr(args, "shapefile", None),
        "road_network": getattr(args, "road_network", False),
        "real_subset_size": getattr(args, "real_subset_size", None),
        "real_use_population_prob": getattr(args, "real_use_population_prob", False),
    }

    _save_json(out_dir / "experiment.json", experiment_meta)

    baseline_rows_map: Dict[str, List[Dict[str, Any]]] = {
        service_key: [] for service_key in service_specs
    }
    tasks: List[Dict[str, Any]] = []
    args_dict = vars(args).copy()

    for service_key, spec in service_specs.items():
        baseline_dir = out_dir / _slugify(spec["display_name"])
        baseline_dir.mkdir(parents=True, exist_ok=True)
        _save_json(baseline_dir / "settings.json", {"settings": spec["settings"]})

        print(f"\n=== {spec['display_name']} — {len(spec['settings'])} settings ===")
        for setting_index, setting in enumerate(spec["settings"], start=1):
            setting_path = baseline_dir / f"setting_{setting_index:02d}.json"

            if args.resume and setting_path.exists():
                payload = _load_valid_resume_payload(setting_path, setting)
                if payload is not None:
                    baseline_rows_map[service_key].append(payload["row"])
                    aggregate_rows.append(payload["row"])
                    print(f"  [{setting_index:02d}] resumed {setting['setting_label']}")
                    continue

            print(f"  [{setting_index:02d}] queued {setting['setting_label']}")
            tasks.append(
                {
                    "args": args_dict,
                    "experiment_meta": experiment_meta,
                    "service_key": service_key,
                    "setting_index": setting_index,
                    "baseline_dir": str(baseline_dir),
                    "resume": args.resume,
                }
            )

    if args.jobs == 1:
        import time as _time
        n_tasks = len(tasks)
        t0 = _time.monotonic()
        for task_i, task in enumerate(tasks):
            setting_index = task["setting_index"]
            service_key = task["service_key"]
            spec = service_specs[service_key]
            setting = spec["settings"][setting_index - 1]
            elapsed = _time.monotonic() - t0
            if task_i > 0:
                avg = elapsed / task_i
                eta = avg * (n_tasks - task_i)
                eta_str = f"ETA {eta / 60:.0f}m"
            else:
                eta_str = "ETA --"
            print(
                f"  [{task_i + 1}/{n_tasks}] "
                f"{spec['display_name']} #{setting_index:02d} "
                f"| {setting['setting_label']} "
                f"| elapsed {elapsed / 60:.1f}m, {eta_str}",
                flush=True,
            )
            task_result = _run_setting_task(task)
            if task_result["status"] in ("completed", "resumed"):
                baseline_rows_map[service_key].append(task_result["row"])
                aggregate_rows.append(task_result["row"])
            else:
                failed_settings.append({
                    "baseline": spec["display_name"],
                    "setting_index": setting_index,
                    "setting_label": setting["setting_label"],
                    "reason": "run_baseline returned None (see traceback above)",
                })
                print(
                    f"  [{spec['display_name']} #{setting_index:02d}] "
                    f"FAILED {setting['setting_label']} — recorded, not plotted"
                )
    else:
        print(f"\nRunning {len(tasks)} sweep settings with {args.jobs} worker processes.")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.jobs,
            initializer=_worker_init,
            initargs=(args_dict,),
        ) as executor:
            future_map = {executor.submit(_run_setting_task, task): task for task in tasks}
            for future in concurrent.futures.as_completed(future_map):
                task = future_map[future]
                service_key = task["service_key"]
                spec = service_specs[service_key]
                setting_index = task["setting_index"]
                setting = spec["settings"][setting_index - 1]
                try:
                    task_result = future.result()
                except Exception as exc:
                    print(
                        f"  [{spec['display_name']} #{setting_index:02d}] "
                        f"ERROR — {setting['setting_label']} — {exc}"
                    )
                    traceback.print_exc()
                    failed_settings.append({
                        "baseline": spec["display_name"],
                        "setting_index": setting_index,
                        "setting_label": setting["setting_label"],
                        "reason": f"worker raised: {exc}",
                    })
                    continue

                status = task_result["status"]
                if status == "completed":
                    baseline_rows_map[service_key].append(task_result["row"])
                    aggregate_rows.append(task_result["row"])
                    print(
                        f"  [{spec['display_name']} #{setting_index:02d}] "
                        f"done {setting['setting_label']}"
                    )
                elif status == "resumed":
                    baseline_rows_map[service_key].append(task_result["row"])
                    aggregate_rows.append(task_result["row"])
                    print(
                        f"  [{spec['display_name']} #{setting_index:02d}] "
                        f"resumed {setting['setting_label']}"
                    )
                else:
                    failed_settings.append({
                        "baseline": spec["display_name"],
                        "setting_index": setting_index,
                        "setting_label": setting["setting_label"],
                        "reason": "run_baseline returned None (see worker traceback)",
                    })
                    print(
                        f"  [{spec['display_name']} #{setting_index:02d}] "
                        f"FAILED {setting['setting_label']} — recorded, not plotted"
                    )

    for service_key, spec in service_specs.items():
        baseline_rows = sorted(
            baseline_rows_map[service_key],
            key=lambda row: int(row["setting_index"]),
        )
        if baseline_rows:
            baseline_dir = out_dir / _slugify(spec["display_name"])
            pd.DataFrame(baseline_rows).to_csv(baseline_dir / "summary.csv", index=False)

    if failed_settings:
        print(
            f"\nWARNING: {len(failed_settings)} sweep setting(s) FAILED and are "
            f"missing from the CSV/plot (recorded in aggregate_results.json):"
        )
        for fs in failed_settings:
            print(
                f"  - {fs['baseline']} #{fs['setting_index']:02d} "
                f"{fs['setting_label']}: {fs['reason']}"
            )

    if not aggregate_rows:
        raise RuntimeError("No sweep results were produced.")

    aggregate_df = pd.DataFrame(aggregate_rows)
    aggregate_df.to_csv(out_dir / "aggregate_summary.csv", index=False)
    _save_json(
        out_dir / "aggregate_results.json",
        {
            "experiment": experiment_meta,
            "rows": aggregate_rows,
            "failed_settings": failed_settings,
        },
    )
    _plot_cloud(aggregate_df, out_dir / "scatter_user_provider_cloud.png", experiment_meta)

    print("\nSaved baseline cloud outputs to:")
    print(f"  {out_dir}")
    print("Artifacts:")
    print("  experiment.json")
    print("  aggregate_results.json")
    print("  aggregate_summary.csv")
    print("  scatter_user_provider_cloud.png")


if __name__ == "__main__":
    main()
