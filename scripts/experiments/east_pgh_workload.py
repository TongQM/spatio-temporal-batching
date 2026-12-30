#!/usr/bin/env python3
"""Workload balance and riders aboard for the East Pittsburgh case study.

Reads a real_case summary (python -m real_case.experiment ...) and reports, for
the incumbent districts and the robust districts (both demand-responsive), and for
the fixed routes where the summary allows:

  workload     each district's driving hours per service hour (tour time /
               dispatch interval); balance = busiest district / mean, and the
               same per vehicle (driving hours / vehicles in the district);
  aboard       expected riders per dispatch = Lambda x district share x interval;
               average riders in a moving vehicle = rider-hours aboard / driving hours;
  distance     km per dispatch and km per rider.

All from the summary's per-district EXPECTED block (nominal demand) and its
worst-case block (worst-case distribution).  These are the model's own per-district
quantities, not a rider-by-rider simulation.

Usage: python scripts/experiments/east_pgh_workload.py results/real_case_summary_<ts>.json --arrival-rate 100
"""
import argparse
import json

SPEED_KMH = 18.710765208297367      # real_case.experiment vehicle speed

DESIGNS = [("Demand-responsive, existing districts", "TSP_original_constrained"),
           ("Demand-responsive, robust districts", "TSP_opt_constrained")]


def district_rows(block, L):
    rows = []
    for root, d in block.items():
        C = d["dispatch_interval_h"]
        drive_h = d["fleet_continuous"]                     # driving hours per service hour
        lam = L * d["mass"]
        rows.append({"district": root, "vehicles": d["fleet_vehicles"], "interval_min": 60 * C,
                     "drive_h_per_h": drive_h, "drive_per_vehicle": drive_h / d["fleet_vehicles"],
                     "riders_per_dispatch": lam * C, "km_per_dispatch": d["tour_km_per_dispatch"],
                     "km_per_h": d["provider_travel_kmph"],
                     "rider_h_aboard_per_h": lam * d["rider_transit_h"], "riders_per_h": lam})
    return rows


def summary(rows):
    def spread(k):
        v = [r[k] for r in rows]
        m = sum(v) / len(v)
        return max(v) / m, min(v), max(v)
    drive = sum(r["drive_h_per_h"] for r in rows)
    aboard = sum(r["rider_h_aboard_per_h"] for r in rows)
    riders = sum(r["riders_per_h"] for r in rows)
    disp = sum(r["riders_per_h"] / r["riders_per_dispatch"] for r in rows)   # dispatches per hour
    return {"vehicles": sum(r["vehicles"] for r in rows),
            "district_drive_max_over_mean": spread("drive_h_per_h"),
            "vehicle_drive_max_over_mean": spread("drive_per_vehicle"),
            "riders_per_dispatch_mean": riders / disp,
            "riders_per_dispatch_range": (min(r["riders_per_dispatch"] for r in rows),
                                          max(r["riders_per_dispatch"] for r in rows)),
            "riders_aboard_moving": aboard / drive,
            "km_per_rider": sum(r["km_per_h"] for r in rows) / riders}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--arrival-rate", type=float, required=True)
    a = ap.parse_args()
    ev = json.load(open(a.summary))["evaluations"]
    out = {}
    for name, key in DESIGNS:
        if key not in ev:
            continue
        out[name] = {}
        for view in ("expected", "worst"):
            rows = district_rows(ev[key][f"per_district_{view}"], a.arrival_rate)
            out[name][view] = {"districts": rows, **summary(rows)}
    fr = ev.get("FR_original", {})
    if fr:
        km = fr["provider"]["expected"]["travel_kmph"]
        V = fr["provider"]["expected"]["fleet_vehicles"]
        ride_h = fr["rider"]["expected_min"]["transit_min"] / 60
        out["Fixed routes, today"] = {"expected": {
            "vehicles": V, "km_per_rider": km / a.arrival_rate,
            # every vehicle drives its loop all hour
            "riders_aboard_moving": a.arrival_rate * ride_h / V}}
    for name, v in out.items():
        e = v["expected"]
        print(f"\n{name}  (nominal demand)")
        print(f"  vehicles {e['vehicles']}, km per rider {e['km_per_rider']:.2f}, "
              f"riders in a moving vehicle {e['riders_aboard_moving']:.2f}")
        if "districts" in e:
            print(f"  district driving load max/mean {e['district_drive_max_over_mean'][0]:.2f}, "
                  f"per vehicle {e['vehicle_drive_max_over_mean'][0]:.2f}; riders per dispatch "
                  f"{e['riders_per_dispatch_mean']:.1f} ({e['riders_per_dispatch_range'][0]:.1f}"
                  f"..{e['riders_per_dispatch_range'][1]:.1f})")
            for r in e["districts"]:
                print(f"    {r['district']}: {r['vehicles']} veh, every {r['interval_min']:.0f} min, "
                      f"drive {r['drive_h_per_h']:.2f} h/h ({r['drive_per_vehicle']:.2f} per vehicle), "
                      f"{r['riders_per_dispatch']:.1f} riders/dispatch, {r['km_per_dispatch']:.1f} km/dispatch")
            w = v["worst"]
            print(f"  worst-case demand: district load max/mean {w['district_drive_max_over_mean'][0]:.2f}, "
                  f"per vehicle {w['vehicle_drive_max_over_mean'][0]:.2f}, riders in a moving vehicle "
                  f"{w['riders_aboard_moving']:.2f}")
    with open(a.summary.replace(".json", "_workload.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
