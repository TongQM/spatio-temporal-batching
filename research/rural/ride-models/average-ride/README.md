# Average ride time in joint rural transit design

This earlier experiment uses numerical route coefficients and three finite demand scenarios. Build the road and rectangle tables using the commands below before running the example.

## Use the tables

Python 3.10 or later with NumPy is sufficient for the following example. Run from the directory containing this file.

    from ride_kernel import load_road, road_metadata, rectangles
    county, blocks, hub = road_metadata("A")
    k = load_road("A", 4)
    mass = [1.0] * len(blocks)
    print(k(mass))                      # 37.46000651606645 minutes
    mass[0] = 0.0
    minutes, gradient = k.value_gradient(mass)
    print(rectangles(alpha=.5, d=12, w=2., rule="nn"))

A–E denote Woodward, Montgomery, Sanilac, Tillamook and Esmeralda. The road tables support batch sizes 1–8. For b through 4, pass exact=True for the finite-panel reference. Set masses to zero outside a candidate district. For marginal changes, use regional probability masses before normalizing within the district. The gradient returned by the routine covers ride time alone. The rectangles example supports four riders, nearest neighbor (nn) and a minimum closed tour with random orientation (cycle). Its distances use miles. All ride outputs use minutes from departure to drop-off.

## Reproduce

Install NumPy, SciPy, Numba and Matplotlib. Run from this directory. The commands generate coefficient tables and validation outputs in place.

    python build_roads.py
    python check_roads.py
    python build_rectangles.py
    python joint_check.py
    python verify.py
    python make_figure.py

The bundled inputs suffice. The optional road_inputs.py script is for rebuilding road matrices within the source project with its original geographic caches. It skips existing inputs. Rebuild tables in a fresh folder if inputs or routing rules change. The service tables are cached and created when absent.

## Files and interpretation

- inputs/A.npz through E.npz hold district building blocks, 16 sampled sites per block, travel times and counts. inputs/controlled.npz contains the archived two-dimensional comparison. tables/ contains coefficients for rides and vehicle round trips.
- roads_b4.csv covers all nonempty subsets under three weighting schemes. roads_check.csv compares against independently simulated routes. rectangles.csv and rectangles_nn.csv cover the two continuous examples. Numerical errors condition on the same input law and routing assumptions.
- joint_check.csv reports 15 finite instances. Each local option combines a connected set of blocks, dedicated vehicles and a fixed batch size. A design such as 1+3/v2/b4 groups blocks 1 and 3 with two vehicles and four riders per batch. A vertical bar separates districts. The graph joins a minimum spanning tree and the two nearest neighbors of each block, using symmetrized center times. Rates set the highest four-rider regional utilization across three demand laws to 40%, 65% or 90% of four vehicles.
- One queue evaluation covers the three demand laws for one local option. Each law uses 512 warm-up and 4,096 retained batches. Methods use the same frozen samples. The 608 to 522 comparison isolates the improvement over the pair bound under the same refinement algorithm. Counts exclude preprocessing. The benchmark uses reference coefficients to certify approximation errors on these panels. A new dataset needs valid error bounds for guaranteed pruning.
- With shared vehicles the queue generally couples the districts. The dedicated-fleet optimization guarantee does not extend automatically. Restricting uncertainty to three mass scenarios also leaves a continuous ambiguity set open.

## Geographic inputs

Roads © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under ODbL. Sites come from the USDOT National Address Database and [Overture Maps](https://overturemaps.org/). See the [site](../../experiments/network-ca/address-sources.md) and [road](../../experiments/network-ca/road-sources.md) notes for the original project methodology and credits. Paths in those two documents refer to the parent project. Passenger demand and operating assumptions are hypothetical.
