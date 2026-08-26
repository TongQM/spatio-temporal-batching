"""
Shared constants used across the transit partitioning project.
"""

# Use the same per-km provider travel scaling across modes.
# No autonomous-vehicle mileage discount is applied in the current experiments.
TSP_TRAVEL_DISCOUNT = 1.0

# Default provider-side operating cost per active vehicle-equivalent.
DEFAULT_FLEET_COST_RATE = 0.0

# Physical vehicle speed. This is a SPEED (km/h), distinct from the provider
# cost weight `wv` [cost / vehicle-km]: see .claude/rules/baseline_sweep.md,
# which states plainly that wv must not be read as a speed. The design
# objective was dividing its rider distance terms by wv, so with wv pinned to
# 1.0 in regime view those terms stayed in KILOMETRES and were summed with a
# wait term in HOURS. On the toy grid that made rider travel 6.1x rider wait
# where it should have been about 0.2x, so the first-order condition was driven
# almost entirely by tour length.
VEHICLE_SPEED_KMH = 30.0
