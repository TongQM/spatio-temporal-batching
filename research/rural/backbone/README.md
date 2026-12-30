# Backbone correction — reproducible analytical note

This study fits the cost of reaching a set of gateways from a common depot.
The model excludes local tours inside the clusters. For optional illustrations,
run `python diagrams.py` with ReportLab installed.

Python 3.10+, NumPy and SciPy suffice for the numerical study. From this folder run

    python check.py
    python witness.py
    python fit.py

check.py verifies the unit graph example by enumeration, searches cyclic
orders, checks the eigenvalue and coverage criteria on all nonempty gateway
subsets, and writes districts.csv. The absolute tolerance is 1e-8 miles.
Matrix index 0 is the depot. The least significant bit of every mask is
gateway 1. A district mask restricts eligible stops, not the traversable roads.

witness.py finds strictly positive demand distributions giving violations at
mean four or batch size four and verifies them by direct enumeration. Null in
witnesses.json means that a limited search found no example, not a certificate.

fit.py solves the full finite LP and checks the resulting approximation on
every nonempty active set using floating-point distances. bounds.json stores
the lower weights indexed by subset mask, the minimum ratio rho and one-sided
errors. Multiply weights by 2/(1+rho) to obtain the two-sided approximation,
with relative bound (1-rho)/(1+rho), or by 1/rho for an upper bound. Restrict
to new districts by setting the other gateway masses to zero. Keep the depot
and network fixed. The bounds cover backbone distance only.

matrices.json is a subset of [the terminal-road inputs](../experiments/network-ca/panels.json). The original two-way road sample snapped cluster
locations to distinct selected access-road entrances. The hub is illustrative.
No passenger observations are used. Distances are in miles.
Road data © OpenStreetMap contributors, ODbL, https://www.openstreetmap.org/copyright
The included road-derived matrices are made available under the ODbL.
