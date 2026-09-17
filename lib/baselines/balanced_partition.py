"""Classic districting as the spatial lever of the policy ablation.

Hess et al. (1965) choose districts to be compact subject to balanced demand.
`Partition._Hess_model` -- the assignment step inside `random_search` -- is that
same model with the balance constraint dropped, so this baseline is the textbook
model with the constraint our formulation omits put back, not a strawman built
to lose.

Note this compares against the HEURISTIC the sweep actually runs (random search
plus local search), not against LBBD: no baseline in the comparison calls
`benders_decomposition`.

APPLES TO APPLES.  Everything below is deliberately borrowed from the joint
method rather than reimplemented, so that a difference between the two arms is
the partition and nothing else:

  * the same geodata, including the synthetic refinement (`_refine_synthetic_inputs`)
  * the same `Partition` object, so the same vehicle capacity, chance-constraint
    epsilon and Wasserstein radius
  * the same restart count
  * the same assign/recenter loop
  * the same depot optimisation (`optimize_depot_location`)
  * the same root relocation (`relocate_roots_to_depot_closest`)
  * the same per-district interval solve (`evaluate_partition_objective`)
  * the same `ServiceDesign` shape, so the same evaluator, fleet rule and
    demand draws downstream

Exactly two things differ, and both are the point:

  1. blocks are grouped by compactness AND demand balance, not compactness alone;
  2. the best restart is chosen by the districting objective, not by the
     spatio-temporal cost.

KNOWN ASYMMETRY, stated rather than hidden.  `random_search` follows its
restarts with `local_search`, a further center-perturbation stage on the joint
objective; this arm has no equivalent, because the only honest counterpart would
perturb centers against the DISTRICTING objective and that stage does not exist.
Each restart here still runs the classic assign/recenter loop to a fixed point,
which is Hess's own algorithm, so the arm is fully optimised on its own
criterion per restart -- but the joint arm gets one refinement stage more.  Any
reported gap is therefore an upper bound on the value of the joint partition.
"""

from __future__ import annotations

from typing import Callable, Dict

from lib.baselines.base import BaselineMethod, EvaluationResult, ServiceDesign, simulate_design
from lib.baselines.spatio_temporal import _refine_synthetic_inputs
from lib.constants import DEFAULT_FLEET_COST_RATE


class BalancedPartition(BaselineMethod):
    """Compact, demand-balanced districts; intervals then solved as usual."""

    def __init__(self, max_iters: int = 50, synthetic_refine_factor: int = 2,
                 chance_eps: float = 0.05, vehicle_capacity: float = 12.0,
                 balance_tol: float = 0.15,
                 common_interval_grid=None,
                 name: str = None):
        self.max_iters = max_iters
        self.synthetic_refine_factor = synthetic_refine_factor
        self.chance_eps = chance_eps
        self.vehicle_capacity = vehicle_capacity
        self.balance_tol = balance_tol
        # None -> per-district headways. A grid -> one shared headway, chosen
        # inside the search rather than imposed on it afterwards.
        self.common_interval_grid = common_interval_grid
        self._name = name or ("Balanced-OneHeadway" if common_interval_grid
                              else "Balanced-PerDistrict")

    def design(self, geodata, prob_dict, Omega_dict, J_function,
               num_districts, Lambda=1.0, wr=1.0, wv=10.0, **kwargs) -> ServiceDesign:
        from lib.algorithm import Partition

        opt_geodata, opt_prob, opt_omega = geodata, prob_dict, Omega_dict
        service_metadata: Dict = {}
        # The SAME refinement the joint method applies. Skipping it would make
        # the two arms solve on different block universes, and the partition
        # comparison would be meaningless.
        if (self.synthetic_refine_factor > 1
                and hasattr(geodata, "grid_size")
                and hasattr(geodata, "short_geoid_list")):
            opt_geodata, opt_prob, opt_omega, service_metadata = \
                _refine_synthetic_inputs(geodata, prob_dict, Omega_dict,
                                         self.synthetic_refine_factor)

        partition = Partition(opt_geodata, num_districts, opt_prob,
                              epsilon=0.0, chance_eps=self.chance_eps,
                              vehicle_capacity=self.vehicle_capacity)
        depot_id, roots, assignment, _, district_info = partition.balanced_search(
            max_iters=self.max_iters, prob_dict=opt_prob,
            Lambda=Lambda, wr=wr, wv=wv, Omega_dict=opt_omega,
            J_function=J_function, tol=self.balance_tol,
            common_interval_grid=self.common_interval_grid,
        )
        # district_info: (cost, root, K_i, F_i, T_star, x_star) -- the same
        # tuple random_search returns, from the same routine.
        dispatch_intervals = {info[1]: info[4] for info in district_info}
        # root -> what the objective saw. info is
        # (cost, root, K_i, F_i, T_star, x_star, alpha_i).
        _block_ids = list(getattr(opt_geodata, "short_geoid_list", []) or [])
        _mass = {}
        if assignment is not None and len(_block_ids) == assignment.shape[0]:
            import numpy as _np
            for _j, _b in enumerate(_block_ids):
                _i = int(_np.argmax(assignment[_j]))
                if assignment[_j, _i] > 0:
                    _r = _block_ids[_i]
                    _mass[_r] = _mass.get(_r, 0.0) + float(opt_prob.get(_b, 0.0))
        district_diagnostics = {
            info[1]: {"cost": float(info[0]), "K_i": float(info[2]),
                      "F_i": float(info[3]), "alpha_i": float(info[6]),
                      # The quantity the whole claim is about. Block COUNT is a
                      # poor stand-in once demand is population-weighted, which
                      # is exactly the setting the diagnosis runs in.
                      "mass": float(_mass.get(info[1], 0.0))}
            for info in district_info if len(info) > 6
        }
        return ServiceDesign(
            name=self._name,
            assignment=assignment,
            depot_id=depot_id,
            district_roots=list(roots),
            dispatch_intervals=dispatch_intervals,
            district_diagnostics=district_diagnostics,
            service_mode="partition",
            service_metadata=service_metadata,
        )

    def evaluate(self, design, geodata, prob_dict, Omega_dict, J_function,
                 Lambda, wr, wv, fleet_cost_rate: float = DEFAULT_FLEET_COST_RATE,
                 **kwargs):
        """The closed-form evaluator, for parity with the joint method's own.

        The sweep calls custom_simulate; this exists so the two arms expose the
        same interface and a caller cannot accidentally score one of them
        through a different path.
        """
        from lib.baselines.base import evaluate_design
        sim_geodata = design.service_metadata.get("refined_geodata", geodata)
        sim_prob = design.service_metadata.get("refined_prob_dict", prob_dict)
        sim_omega = design.service_metadata.get("refined_Omega_dict", Omega_dict)
        result = evaluate_design(design, sim_geodata, sim_prob, sim_omega,
                                 J_function, Lambda, wr, wv, fleet_cost_rate)
        import dataclasses as _dc
        _fields = {f.name for f in _dc.fields(EvaluationResult)}
        return EvaluationResult(
            name=self._name,
            **{k: v for k, v in result.__dict__.items()
               if k != "name" and k in _fields},
        )

    def custom_simulate(self, design, geodata, prob_dict, Omega_dict, J_function,
                        Lambda, wr, wv,
                        fleet_cost_rate: float = DEFAULT_FLEET_COST_RATE, **kwargs):
        sim_geodata = design.service_metadata.get("refined_geodata", geodata)
        sim_prob = design.service_metadata.get("refined_prob_dict", prob_dict)
        sim_omega = design.service_metadata.get("refined_Omega_dict", Omega_dict)
        sim_kw = dict(chance_eps=self.chance_eps,
                      vehicle_capacity=self.vehicle_capacity)
        sim_kw.update(kwargs)
        result = simulate_design(
            design, sim_geodata, sim_prob, sim_omega, J_function, Lambda, wr, wv,
            fleet_cost_rate=fleet_cost_rate, **sim_kw,
        )
        import dataclasses as _dc
        _fields = {f.name for f in _dc.fields(EvaluationResult)}
        return EvaluationResult(
            name=self._name,
            **{k: v for k, v in result.__dict__.items()
               if k != "name" and k in _fields},
        )
