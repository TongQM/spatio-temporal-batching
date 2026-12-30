# Rural last-mile service

These studies examine how destination geography, passenger arrivals and dispatch rules affect travel and waiting. Use the [main experiment guide](../../docs/experiments.md) for the shared simulator and fleet campaigns. These standalone studies have their own assumptions and units.

## Verify a clean checkout

From the repository root, run the following in Python 3.10 with NumPy, SciPy, pandas, NetworkX, Numba and Matplotlib.

```sh
python research/rural/verify.py
```

The command works offline in a temporary directory. It checks 3,355 nonempty gateway sets across five county panels, the terminal-road calculations, analytical ride rules, district-count and waiting examples, and the geometry used in the dashboard. It requires neither a Gurobi license nor raw address records. Leave Python assertions enabled.

## Where to start

| Question | Entry point | What the calculation measures |
|---|---|---|
| How much travel does a batch require to reach its clusters? | [Backbone](backbone/) | Closed depot tours on gateway subsets and a reusable approximation with panel-specific bounds |
| How does the timing rule affect the cost of forming batches? | [Dispatch](experiments/rural-mixed-dispatch/) | Vehicle minutes per hour subject to service limits, with vehicles immediately available |
| How do arrival rate and geography affect the full passenger experience? | [Controlled experiments](batching/partition-overlap-interactive/controlled/) | Formation, waiting for a vehicle and riding, with geographic district assignment and fixed demand centers |
| Which constraints affect district count? | [Theory checks](theory/) | Small analytical examples for district count, finite batches and the worst district |
| How much does the visit order matter? | [Analytic routes](ride-models/analytic-rides/) and [earlier coefficient tables](ride-models/average-ride/) | Passenger time until drop-off, under specific routing rules |
| How does selective service affect access? | [Equity](equity/) | Finite candidate sets on a corridor and in the plane, with exact subsets and continuous estimates |

### Road-network studies

1. [Terminal roads](experiments/network-ca/) uses a depot, gateways and local road segments. Run `tests.py` for deterministic checks. Run `run.py` before the [weight reuse study](experiments/network-weight-audit/).
2. [Continuous roads](experiments/general-road-cut-validation/) uses a distribution along road segments. The cut LP uses edge lengths as budgets. Its maximizing weights can change with demand and batch size.
3. [Road Wasserstein model](experiments/road-wasserstein/) varies the demand law with fixed cut weights. Its README gives a single-county run from scratch. Only the optimizer requires Gurobi.

The first study of gateway access uses the same five county panels as the terminal-road study. The maximum rounded bound of 4.124% applies only to the two-sided backbone estimate on these panels. Local routing, passenger waiting and the objective of the joint design problem require separate validation.

### Run individual studies

Run each script from its own directory. Scripts write tables and figures alongside their sources. Generated files are ignored. Preserve a run separately before reusing a directory with different settings.

- For the dashboard, run `compute.py`, optionally `validate.py`, then `publish.py` in the controlled directory. Open the resulting `index.html`. With Node.js, run `node validate_dashboard.cjs` and `node validate_controls.cjs`. The latter needs the computed data. The sibling `geographic-refined` and earlier batching folders preserve prior experiments.
- For equity, run `corridor/build_example.py` and `planar/build_case.py` before `planar/fit_bhh_backbone.py`. The comparison figures also use the controlled experiment's replicate file.
- `theory/check_prior_results.py` accepts the path to an existing campaign results JSON. The default path is under `results/three_points/v4_csp_main/analysis/` at the repository root.

### Inputs and attribution

The five panels are A Woodward (OK), B Montgomery (MO), C Sanilac (MI), D Tillamook (OR) and E Esmeralda (NV). The repository includes small distance matrices, compressed road graphs and numerical study inputs. Addresses and buildings serve as demand proxies. The panels contain no passenger records.

[Road provenance](experiments/network-ca/road-sources.md) and [site provenance](experiments/network-ca/address-sources.md) describe the source snapshots. Roads © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). Building inputs from [Overture Maps](https://docs.overturemaps.org/guides/buildings/) include Microsoft and OpenStreetMap contributions. Other sources include USDOT's National Address Database and U.S. Census geography. Derived road and building databases are available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).

[Geography scripts](geography/) support optional data preparation. These need external source layers, additional geospatial packages and, for download steps, network access. The HCT overlay reads local `data/hct_routes.json` and Census boundary layers. The offline checks above use only the packaged inputs.
