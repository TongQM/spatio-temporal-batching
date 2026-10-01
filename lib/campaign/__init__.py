"""Three-point experiment campaign (plan v3.2).

The modules here implement the campaign specified in
experiment-design-three-points.md.  They are kept apart from lib/baselines so
the historical ablations keep their own semantics; nothing here changes the
evaluation of an existing baseline.

Layers, as elsewhere in the repo:

* design layer: ``model`` (Track M, the manuscript objective on a finite
  headway menu) and ``reference`` (the workload reference partition);
* evaluation layer: ``sim`` (slot and count simulators with physical capacity,
  FIFO carryover and full clearance) and ``operational`` (Track E scores built
  from simulated records only).
"""

EVALUATOR_VERSION = "tp-eval-2"   # slot/count semantics of sim.py, capacity on;
                                  # -2: inverted-CDF percentiles, UTM positions for real footprints
MODEL_VERSION = "tp-model-1"      # finite-menu manuscript objective of model.py
