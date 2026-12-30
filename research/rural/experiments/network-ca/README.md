# A network approximation for tactical transit design

The files in this directory work offline using panels.json. The original maps are needed only to redo the optional data extraction. All road lengths in the county tests are miles.

## Reproduce

Tested on Python 3.10 with numpy 1.24.3, scipy 1.11.1, numba 0.57.1, networkx 3.1 and matplotlib 3.7.2. Run from this directory.

    python tests.py
    python run.py
    python grid.py
    python figure.py

The second and fourth commands replace the CSV files and charts. The deterministic grid reference uses 288 candidate midpoints and enumerates all four-stop multisets with multiplicity. Allow time for this step. The chart uses the reported grid reference value as a marker. The grid test independently recomputes it. The TeX document quotes this run's results.

## Road model

* continuous.py constructs a cut program on a general undirected network with demand uniform along each segment. Split segments at changes in density. A fixed family of cuts is reusable. For a large graph, supply a restricted family of vertex sets excluding node 0. The implementation in figure.py enumerates all sets on a nine-vertex example, solves a separate program at each displayed batch size and freezes the sweep signs. A larger family can improve a bound, at additional cost.
* cpp.py evaluates the full-coverage postman length and the expected largest-gap correction. grid_bounds.csv reports the cut lower bound, postman lower bound and full-coverage cap on twelve unit roads. The postman lower bound can be negative for small batches.
* model.py implements the terminal-road model. fit uses just distances. evaluate takes raw road masses, normalizes them, and evaluates the mean with either the lower approximation or an exact reference. A zero weight excludes a road as a destination. The backbone remains traversable. Exact reference and design validation are exponential in the number of entrances. Their role here is verification on small panels.
* tests.py checks the postman calculation, the gap integral against quadrature, the cycle and path laws, all subset cut bounds and exact reconstruction, selected brute-force route values and a small minimax design by enumeration.

## County panels and limitations

Roads and distances derived from © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under ODbL. The original five-county road notes and the USDOT NAD and Overture building source documentation accompany this archive as road-sources.md and address-sources.md. Paths in these two source notes refer to the original project. The code extract.py optionally rebuilds panels.json using ../../geography/rural-road-connectivity and its cached source files.

Only links traversable in both directions are retained, using the smaller stored cost for the pair. Each degree-one endpoint gives a candidate access road up to the first junction of degree at least three. Roads containing the depot are excluded. Each original cluster center in order receives the nearest unused entrance by shortest-path distance, preferring longer access roads on ties. One disconnected Woodward center is omitted. The hub is the earlier illustrative reference center. Each selected road receives uniform continuous demand conditional on choosing that road. Site counts are synthetic weighting inputs. No transit demand was observed.

* counts.csv lists the cut library, active weights and sizes of exact tables. A single set of cut weights per county maximizes the bound at equal shares and four riders. No TSP values enter the fit.
* distances.csv and errors.csv compare every subset of at least two access roads at batch sizes 3 through 8. Within a subset the three laws use equal weights, square roots of local site counts, or site counts. Cases receive equal weight and can repeat the same distribution. The relative shortfall is (exact minus lower) divided by exact. These exploratory cases reuse locations and geometry. They offer no general error guarantee.
* designs.csv compares three arrival rates per county calibrated to regional four-rider service with four vehicles, at utilization 0.40, 0.65 and 0.90 under the highest-workload law. Calibration uses the exact reference solely to construct stress tests. A district must be connected on the entrance minimum spanning tree augmented with each entrance's two nearest neighbors. A mask uses bit i for the i-th road in panels.json, starting at zero. Each design entry reports mask, vehicle count and batch size in that order.
* Each design minimizes the maximum district mean over the three regional laws. The speed is 30 mph, batches have 1 to 8 riders, and each district uses at least one dedicated vehicle from a fleet of at most four. Utilization must be below 0.85 in each scenario. Formation plus ride excludes waiting for a vehicle. The utilization constraint does not guarantee short queues. Full distributional ambiguity and queueing remain open.
* The initial solve uses exact formulas for one and two riders. The refinement loop evaluates only the selected district and batch pairs across all scenarios and vehicle allocations before solving again. It checked 25 pairs across the 15 designs, including 12 with at least three riders. The full table was separately computed to audit the result. Counts of replacements do not measure wall-clock speedup. The finite certificate requires exact local values and globally solved relaxed problems.
