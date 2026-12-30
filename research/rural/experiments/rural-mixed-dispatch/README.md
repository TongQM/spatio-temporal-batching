# Dispatch timing and the value of a second district

Run `python dispatch.py` with NumPy, SciPy and Matplotlib to reproduce `comparison.csv` and `dispatch.png`. This is an illustrative calculation with two point clusters. No geographic data or fitted parameters enter it.

## Comparison

- The regional Poisson rate runs from 1 to 60 riders/hour in integer steps. Each iid destination belongs to either of two clusters with equal probability. Trips begin and end at the same hub, 10 minutes from each cluster. Travel between clusters takes 14 minutes in the figure. The CSV also includes 10 minutes. The plot displays rates through 45/hour.
- One district groups everybody. Two districts form batches independently by destination. The vehicle takes 20 minutes for a single-cluster trip and 20 plus the cross time if both clusters are visited. It chooses which cluster to visit first by a fair coin. There is no stop time, vehicle queue, seat constraint or closing time. All riders are served. The count threshold is a dispatch decision.
- The objective is expected **vehicle minutes per hour** subject to both a mean of formation plus ride time at most 20 minutes and at most 5% of riders waiting more than 10 minutes for batch formation. Symmetry gives the same rider averages in both clusters. This use of a percentile allows a longer wait than a hard deadline would. No vehicle congestion is included.
- Panel A subtracts each indicated rule's work from the lowest work feasible with periodic or fixed-count service. Each policy chooses its own district count. The fixed 4-or-10 rule is never retuned. Panel B separately computes work at K=1 minus work at K=2 for each indicated policy, with tuning at each K. Threshold labels denote the first integer rate in the sweep. They are illustrative and depend on the service constraints and geometry.

## Policy definitions and search

Empty periods generate no trips. Periodic service checks every h minutes and clears the waiting riders. The first-rider timer starts a clock only after the first rider arrives and clears the queue at expiry. Both use the largest feasible continuous duration, which minimizes work for the travel times used here. Fixed-count service releases at the b-th rider. All positive integer counts allowed by the mean formation bound are searched. The hybrid releases at the earlier of count b and the first rider's timeout. Its grid covers b from 2 to 24 and timeout from 0.05 to 20 in increments of 0.05 minute. The best grid point can effectively operate as a timer when b is high. For the separate fixed 4-or-10 policy, check the feasible flag before comparing rows. A blank or nan parameter means it does not apply.

## Evaluation

For a local arrival rate l in riders per minute, a hybrid batch has size B = min(b, 1 + Poisson(l times timeout)). A first-rider timer has no count cap. For a periodic window, B is Poisson(l times h), conditioned on a nonempty window when reporting trip sizes. Fixed-count batches have B = b.

The expected formation wait per rider is E[B(B-1)] / (2 l E[B]). This follows by stopping the compensated Poisson process for N(t)(N(t)-1) at release. Its drift is 2 l N(t), whose integral measures accumulated rider waiting. For global service, conditional on size n, a trip visits both clusters with probability 1 - 2^(1-n). Expected vehicle work per hour is the regional arrival rate times expected trip duration divided by mean trip size. Mean ride time is half the trip duration averaged with rider weights. The exact formation tail calculation counts the first rider and integrates over later arrival times. See the functions in dispatch.py.

The formulas evaluate each candidate directly. Only the hybrid search uses a finite parameter grid. The reported workload is a long-run average and cannot establish a required fleet size or a delay guarantee under vehicle congestion.

## Why the choice of performance measure matters

Consider a fixed district with iid destinations, independent Poisson arrivals and a release rule that uses counts and arrival times alone. Assume each release empties the batch, vehicles are immediately available, and the cycle has finite second moments. Write m = E[B]. The formula above gives

    mean formation = (m - 1)/(2 l) + Var(B)/(2 l m).

For integer m the fixed count m achieves the lowest mean formation time at that mean trip size. In particular a timeout can improve the upper tail at the cost of smaller or more variable batches.

There is also a useful limiting benchmark. For a linear combination J of mean formation, mean ride, and vehicle work per rider, with no separate service constraints, write J(n) for the fixed-count policy with n riders. Since the stopping rule does not use destinations, a batch of n has exactly the fixed-count conditional route and ride distributions. The formation formula provides the same decomposition for mean formation. Thus

    J(rule) = sum over n of [n P(B=n) / m] J(n) >= inf over n of J(n).

This comparison holds within one fixed geography and for separable district decisions. A mixed rule cannot strictly improve on the best pure count in that benchmark. The experiment here imposes separate service constraints. Individual fixed counts appearing in the mixture may violate those constraints. Under finite fleet queues the vehicle wait can also depend on the sequence and timing of batches. The benchmark does not resolve those cases.
