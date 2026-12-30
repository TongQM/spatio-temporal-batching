"""Shared loader for the regime_pilot.py cells used by the regime plots.

A cell is one (region, theta, Lambda) run.  Pittsburgh files are named
theta<t>_L<L>.json, the other regions <region>_theta<t>_L<L>.json.  Cells are
collected from every folder in DIRS; a later folder wins if two hold the same cell.

Design rule under a fleet cap B (None = no cap): a service keeps its system-cost
choice (vehicles priced at $54.13/h) if that design's fleet is at most B, else its
fleet-budget choice (shortest mean trip with at most B vehicles).  Both are chosen
on validation days; the batches are the shared test batches.
"""
import glob
import json
import os

import numpy as np

DIRS = ["results/regime_pilot", "results/regime_rural", "results/regime_rural_low", "results/regime_fine"]
REGIONS = [("pittsburgh", "Pittsburgh", 24.5), ("beaver", "Beaver County", 47.8),
           ("indiana", "Indiana", 162.8), ("kiski", "Kiski Valley", 200.1)]
SERVICES = ("ours", "od", "fr")
OVERLOAD_MIN = 120.0
T975 = 2.093                    # t quantile, 19 degrees of freedom (20 test batches)


def load_cells(region, theta, dirs=DIRS):
    stem = f"theta{theta:g}_L*.json" if region == "pittsburgh" else f"{region}_theta{theta:g}_L*.json"
    cells = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, stem)):
            if os.path.basename(f).startswith("theta") != (region == "pittsburgh"):
                continue
            r = json.load(open(f))
            cells[float(r["Lambda"])] = r
    return dict(sorted(cells.items()))


def design(cell, k, cap):
    """(batches, source) of service k under fleet cap `cap`."""
    s = cell["system"][k]
    if cap is not None and s["batches"][0]["fleet"] > cap:
        return cell["budget"][str(cap)][k]["batches"], "cap"
    return s["batches"], "priced"


def per_batch(batches, L):
    """Per-batch arrays of the measures, all per rider (times in minutes)."""
    g = lambda k: np.array([b[k] for b in batches], dtype=float)
    return {"cost": g("S_dollars_per_h") / L, "provider": g("provider_dollars_per_h") / L,
            "rider_cost": (g("S_dollars_per_h") - g("provider_dollars_per_h")) / L,
            "wait": g("wait_min"), "ride": g("ride_min"), "walk": g("walk_min"), "trip": g("trip_min"),
            "worst": g("day_worst_trip_min"), "fleet": g("fleet"), "km": g("km_per_h") / L}


def best(vals, metric):
    """Lowest-mean service on `metric` and whether the runner-up ties (paired 95% interval reaches 0)."""
    m = {k: v[metric].mean() for k, v in vals.items()}
    o = sorted(m, key=m.get)
    d = vals[o[1]][metric] - vals[o[0]][metric]
    sd = d.std(ddof=1) if len(d) > 1 else 0.0
    tie = (d.mean() - T975 * sd / np.sqrt(len(d)) <= 0) if sd > 0 else (d.mean() <= 0)
    return o[0], bool(tie), o[1]
