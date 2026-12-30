# Worst-case continuous road demand for a fixed cut bound

The adversary chooses a vector of chain probabilities, including roads with zero nominal demand. The point on a selected chain is uniform in arc length. Probabilities come from a histogram of address or building counts in the nominal case. The illustration holds the depot and weights fixed, uses the full county as one district, and sets batch size to four and the Wasserstein radius to **one road mile**. The radius illustrates the formulation and has no empirical calibration. Road distances use the two-way graph on the depot component. Data provenance and limitations are in the adjacent validation folder.

## What is optimized

For a chain of length \(L_e\), write \(f_e(s)=p_e/L_e\). A swept cut \(C_t\) has demand mass
\[
q_C(t)=\sum_e p_e\,|C_t\cap e|/L_e=(1-t)a_C^\top p+t c_C^\top p.
\]
Lengths here refer to arc length. This linear sweep holds by construction, with orientations and any subdivisions fixed from the nominal law. All subsegments inherit probability in proportion to length. The vectors are computed once from geometry, incidence and sweep directions. The objective is
\[
B_b(p)=2\sum_C\omega_C\int_0^1[1-(1-q_C(t))^b]dt .
\]
It is concave in \(p\) since the scalar hit function is concave and each weight is nonnegative. The integral is polynomial of degree at most \(b\) in \(t\). The implementation evaluates it by a finite sum and computes its derivatives by Gaussian quadrature exact through that degree. A distribution that maximizes this lower bound need not maximize expected TSP mileage. Optimizing weights again at each trial distribution can destroy concavity.

## The transport budget on actual road lengths

Use \(W_1\) with the shortest-path distance of the metric graph. For the continuous transport identity see Mazón, Rossi and Toledo, [Optimal Mass Transport on Metric Graphs, Theorem 3.9](https://www.uv.es/toledojj/papers/SIOPT%282015%29.pdf). Orient each undirected edge arbitrarily and write \(\delta_e=p_e-\hat p_e\). Transit-only links retain both zero masses. A signed flux satisfying the corresponding constant divergence on an edge has the form \(j_e(t)=r_e+(t-1/2)\delta_e\), with \(0\le t\le1\). The sum of outgoing start fluxes equals the sum of incoming end fluxes at each junction, including the depot. In matrix notation
\[
(U-V)r=(U+V)\delta/2,
\]
where U marks tails and V marks heads. The continuous transport cost is the minimum over such flows of
\[
\sum_e L_e\int_0^1 |r_e+(t-1/2)\delta_e|dt.
\]
The code constrains this sum to be at most the radius. Only one signed mean flux per edge is necessary, including in networks with cycles. There is no matrix of all pairs of road segments, and there is no midpoint discretization of travel.

Integrating the absolute value yields \(|r|\) for \(2|r|\ge|\delta|\), and \(|\delta|/4+r^2/|\delta|\) otherwise. Equivalently minimize \(a/4+r^2/a\) over \(a\ge|\delta|\) using the closed perspective at zero. This gives a second-order cone formulation. The fixed-batch objective can also use power cones or repeated second-order cones for integral powers.

## Districts and the scope of convexity

In a district D use \(s_D=\sum_{e\in D}p_e>0\) and conditional road probabilities \(p_e/s_D\) within D. With variable district mass this ratio is generally nonlinear. For fixed-count service set \(t=1/s_D\) and scale the entire law, including other districts, by \(y=tp\). Impose \(\sum_{e\in D}y_e=1\), \(\sum_e y_e=t\), and scale the nominal vector, flow and budget by t. The flux constraints remain convex by homogeneity. Evaluate the cut objective only on the restricted vector \(y_D\). For Poisson arrivals of rate \(\lambda\), the mean formation time becomes \((b-1)t/(2\lambda)\). If positive district mass can approach zero, this wait is unbounded when \(b>1\). A separate minimum mass check can detect this. The example solves only the countywide tour objective. It leaves district-specific dispatch, capacity, queueing and optimization of boundaries outside the calculation.

## Numerical verification

The solver uses adaptive linear outer approximations. Tangents to concave cut terms give upper estimates. Tangents to convex road charges give lower estimates and relax the transport budget. Each LP optimum therefore supplies a numerical upper bound on the maximum of the surrogate. If a candidate exceeds the true integrated budget, interpolate its law and flow toward the nominal law and zero flow until feasible. Evaluating the exact surrogate at that point supplies a numerical lower bound. Iteration stops when the difference falls below 0.001 mile. All checks use floating point. Reported wall times include rebuilding the incidence matrices from the stored cut libraries and constructing and solving the inner problem. They exclude extracting the graph, generating cuts, fitting the nominal weights and auditing TSP tours. Times are individual runs on this computer.

The audit independently verifies conservation and integrates every absolute flux by its endpoint formula. It samples 65,536 iid batches per county at the feasible adversarial candidate and solves each realized TSP exactly. It uses the same radial control variate as the original validation. These samples check performance at one candidate, not optimality for the true TSP.

The nominal law in this experiment is an address/building proxy. If an empirical distribution has point masses instead, split at those points and include atomic supplies at the corresponding vertices. The comparison requires a common metric and support across the two laws.

## Reproduction

The solver needs a licensed Gurobi installation, NumPy, SciPy and pandas. The independent audit uses Numba. To run Esmeralda from a clean checkout, build the reference and fixed weights first. From this directory run

    cd ../general-road-cut-validation
    python reference.py E
    python runfit.py E 6 highs-ipm
    cd ../road-wasserstein
    python worst.py E 1
    python audit.py E

Repeat all four scripts with the same county letter for other counties. Run `python audit.py` without arguments only after producing all five sets of files. The CSV uses zero-based indices into the compressed network. The [network study](../general-road-cut-validation/) documents the county codes, inputs and units.
