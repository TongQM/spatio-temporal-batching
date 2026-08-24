"""Shared synthetic-grid fixtures for the toy simulation experiment scripts
(simulate_service_designs, design_perf, pareto_frontier_analysis).
Extracted from simulate_service_designs.py; behavior-identical to the previous
per-script copies.
"""

import numpy as np
import networkx as nx
from typing import List, Dict, Tuple, Optional
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree

from lib.data import GeoData

# Try to import python_tsp, fallback to MST if not available
try:
    from python_tsp.heuristics import solve_tsp_local_search, solve_tsp_simulated_annealing
    from python_tsp.exact import solve_tsp_dynamic_programming
    PYTHON_TSP_AVAILABLE = True
except ImportError:
    PYTHON_TSP_AVAILABLE = False
    print("Warning: python_tsp not available, using MST approximation only")


# ===== CENTRALIZED MIXED-GAUSSIAN PARAMETERS =====
class MixedGaussianConfig:
    """Centralized configuration for truncated mixed-Gaussian distribution"""

    @staticmethod
    def get_cluster_centers(grid_size: int):
        """Get cluster centers scaled to grid size"""
        return [
            (grid_size * 0.25, grid_size * 0.25),  # Top-left cluster
            (grid_size * 0.75, grid_size * 0.25),  # Top-right cluster
            (grid_size * 0.50, grid_size * 0.75)   # Bottom-center cluster
        ]

    @staticmethod
    def get_cluster_weights():
        """Get cluster mixing weights"""
        return [0.4, 0.35, 0.25]

    @staticmethod
    def get_cluster_sigmas(grid_size: int):
        """Get cluster standard deviations scaled to grid size"""
        return [grid_size * 0.15 * 0.5, grid_size * 0.16 * 0.5, grid_size * 0.12 * 0.5]


class ToyGeoData(GeoData):
    """Toy geographic data for simulation testing with fixed service region"""

    def __init__(self, n_blocks, grid_size, service_region_miles=10.0, seed=42):
        np.random.seed(seed)
        self.n_blocks = n_blocks
        self.grid_size = grid_size
        self.service_region_miles = service_region_miles  # Fixed service region size
        self.miles_per_grid_unit = service_region_miles / grid_size  # Resolution scaling
        self.short_geoid_list = [f"BLK{i:03d}" for i in range(n_blocks)]
        # O(1) block-id -> index lookup (replaces list.index() scans; same results)
        self._block_index = {block_id: i for i, block_id in enumerate(self.short_geoid_list)}

        # Create block graph using block IDs as nodes
        self.G = nx.Graph()
        self.block_to_coord = {i: (i // grid_size, i % grid_size) for i in range(n_blocks)}

        # Add all block IDs as nodes
        for block_id in self.short_geoid_list:
            self.G.add_node(block_id)

        # Add edges between adjacent blocks
        for i in range(n_blocks):
            for j in range(i+1, n_blocks):
                coord1 = self.block_to_coord[i]
                coord2 = self.block_to_coord[j]
                if abs(coord1[0] - coord2[0]) + abs(coord1[1] - coord2[1]) == 1:
                    self.G.add_edge(self.short_geoid_list[i], self.short_geoid_list[j])

        # Block graph for contiguity: identical nodes/edges to self.G, so copy
        # instead of rebuilding with the same nested loops (behavior-identical)
        self.block_graph = self.G.copy()

        # Set attributes
        self.areas = {block_id: 1.0 for block_id in self.short_geoid_list}
        self.gdf = None

    def get_dist(self, block1, block2):
        if block1 == block2:
            return 0.0
        try:
            i1 = self._block_index[block1]
            i2 = self._block_index[block2]
            coord1 = self.block_to_coord[i1]
            coord2 = self.block_to_coord[i2]
            # Convert grid distance to miles
            grid_distance = np.sqrt((coord1[0] - coord2[0])**2 + (coord1[1] - coord2[1])**2)
            return grid_distance * self.miles_per_grid_unit
        except:
            return float('inf')

    def get_coord_in_miles(self, block_id):
        """Get block center coordinates in miles"""
        try:
            idx = self._block_index[block_id]
            grid_coord = self.block_to_coord[idx]
            # Convert to miles (block centers are at +0.5 offset)
            x_miles = (grid_coord[1] + 0.5) * self.miles_per_grid_unit
            y_miles = (grid_coord[0] + 0.5) * self.miles_per_grid_unit
            return (x_miles, y_miles)
        except:
            return (0.0, 0.0)

    def get_area(self, block_id):
        # Area per block = total service region area / number of blocks
        # Service region: 10 miles × 10 miles = 100 square miles
        return 100.0 / self.n_blocks

    def get_K(self, block_id):
        return 2.0


def create_true_distribution_sampler(grid_size: int, seed: int = 42):
    """Create sampler for properly truncated mixed-Gaussian distribution"""
    from scipy.stats import multivariate_normal

    np.random.seed(seed)

    # Use centralized configuration
    cluster_centers = MixedGaussianConfig.get_cluster_centers(grid_size)
    cluster_weights = MixedGaussianConfig.get_cluster_weights()
    cluster_sigmas = MixedGaussianConfig.get_cluster_sigmas(grid_size)

    # Calculate truncation probabilities for each cluster
    truncated_weights = []

    for i, (center, sigma) in enumerate(zip(cluster_centers, cluster_sigmas)):
        # Create 2D Gaussian distribution for this cluster
        cov_matrix = [[sigma**2, 0], [0, sigma**2]]  # Independent x,y
        mvn = multivariate_normal(mean=center, cov=cov_matrix)

        # Calculate probability mass within service region
        # Use numerical integration over the rectangle [0, grid_size-1] x [0, grid_size-1]
        prob_inside = mvn.cdf([grid_size-1, grid_size-1]) - mvn.cdf([grid_size-1, 0]) - mvn.cdf([0, grid_size-1]) + mvn.cdf([0, 0])

        # Renormalized weight = original_weight * prob_inside / sum(all prob_inside)
        truncated_weights.append(cluster_weights[i] * prob_inside)

    # Normalize truncated weights
    total_truncated_weight = sum(truncated_weights)
    truncated_weights = [w / total_truncated_weight for w in truncated_weights]

    def sample_from_true_distribution(n_samples: int, random_seed: Optional[int] = None):
        """Sample from properly truncated mixed-Gaussian distribution"""
        if random_seed is not None:
            np.random.seed(random_seed)

        samples = []
        max_attempts = n_samples * 5  # Prevent infinite loops
        attempts = 0

        while len(samples) < n_samples and attempts < max_attempts:
            # Choose cluster according to truncated weights
            cluster_idx = np.random.choice(len(cluster_centers), p=truncated_weights)
            center = cluster_centers[cluster_idx]
            sigma = cluster_sigmas[cluster_idx]

            # Sample from chosen Gaussian cluster
            x = np.random.normal(center[0], sigma)
            y = np.random.normal(center[1], sigma)

            # Accept only if within service region (proper truncation)
            if 0 <= x <= grid_size - 1 and 0 <= y <= grid_size - 1:
                samples.append((x, y))

            attempts += 1

        if len(samples) < n_samples:
            print(f"Warning: Only generated {len(samples)} out of {n_samples} samples")

        return samples

    return sample_from_true_distribution


def create_nominal_distribution(grid_size: int, n_samples: int = 100, seed: int = 42) -> Dict[str, float]:
    """
    Create nominal distribution by sampling from true distribution and aggregating by blocks

    Returns:
    - nominal_prob: Block-based nominal distribution (same for both DRO and Non-DRO)
    """
    np.random.seed(seed)
    n_blocks = grid_size * grid_size
    short_geoid_list = [f"BLK{i:03d}" for i in range(n_blocks)]

    # Sample from true distribution
    sampler = create_true_distribution_sampler(grid_size, seed)
    demand_samples = sampler(n_samples, seed)

    # Aggregate samples by block to create nominal distribution
    nominal_prob = {block_id: 0.0 for block_id in short_geoid_list}

    for x, y in demand_samples:
        # Determine which block this sample falls into
        block_row = int(np.clip(np.floor(x), 0, grid_size - 1))
        block_col = int(np.clip(np.floor(y), 0, grid_size - 1))
        block_idx = block_row * grid_size + block_col
        block_id = short_geoid_list[block_idx]

        nominal_prob[block_id] += 1.0 / n_samples

    return nominal_prob


def calculate_tsp_length(points: List[Tuple[float, float]], use_exact: bool = True) -> float:
    """
    Calculate TSP tour length using python_tsp package when available, with MST fallback

    Args:
        points: List of (x, y) coordinates
        use_exact: Whether to use exact/advanced TSP solvers vs MST approximation

    Returns:
        TSP tour length through all points
    """
    if len(points) <= 1:
        return 0.0

    if len(points) == 2:
        x1, y1 = points[0]
        x2, y2 = points[1]
        return 2.0 * np.sqrt((x1 - x2)**2 + (y1 - y2)**2)

    # Compute distance matrix
    coords = np.array(points)
    dist_matrix = squareform(pdist(coords, 'euclidean'))

    if use_exact and PYTHON_TSP_AVAILABLE:
        try:
            # Choose TSP method based on problem size
            if len(points) <= 12:
                # Exact solution for small instances (≤12 points for reasonable time)
                _, distance = solve_tsp_dynamic_programming(dist_matrix)
                return distance
            elif len(points) <= 30:
                # Simulated annealing for medium instances
                _, distance = solve_tsp_simulated_annealing(dist_matrix, max_processing_time=2.0)
                return distance
            else:
                # Local search for larger instances
                _, distance = solve_tsp_local_search(dist_matrix)
                return distance
        except Exception as e:
            # Fallback to MST if TSP solver fails
            print(f"Warning: TSP solver failed ({e}), using MST fallback")

    # MST-based approximation (fallback or when use_exact=False)
    mst = minimum_spanning_tree(dist_matrix)
    mst_length = mst.sum()

    # Christofides bound: TSP ≤ 1.5 * MST for metric spaces
    # We use 2 * MST as a conservative upper bound
    return 2.0 * mst_length


def sample_demand_points_in_district(geo_data: ToyGeoData,
                                   district_blocks: List[str],
                                   district_demand: int,
                                   true_sampler: callable) -> List[Tuple[float, float]]:
    """
    Sample actual demand points within a district's boundaries
    """
    if district_demand == 0:
        return []

    # Sample many points and filter to district
    oversample_factor = 5  # Sample more points than needed
    candidate_samples = true_sampler(district_demand * oversample_factor)

    district_points = []
    grid_size = geo_data.grid_size
    miles_per_unit = geo_data.miles_per_grid_unit

    # Get district block boundaries
    district_block_coords = set()
    for block_id in district_blocks:
        idx = geo_data.short_geoid_list.index(block_id)
        grid_coord = geo_data.block_to_coord[idx]
        district_block_coords.add(grid_coord)

    for x_grid, y_grid in candidate_samples:
        # Check if point falls within district blocks
        block_row = int(np.clip(np.floor(x_grid), 0, grid_size - 1))
        block_col = int(np.clip(np.floor(y_grid), 0, grid_size - 1))

        if (block_row, block_col) in district_block_coords:
            # Convert to miles
            x_miles = x_grid * miles_per_unit
            y_miles = y_grid * miles_per_unit
            district_points.append((x_miles, y_miles))

            if len(district_points) >= district_demand:
                break

    # If we don't have enough points, pad with block centers
    while len(district_points) < district_demand:
        # Use district block centers as fallback
        for block_id in district_blocks:
            if len(district_points) >= district_demand:
                break
            x_miles, y_miles = geo_data.get_coord_in_miles(block_id)
            district_points.append((x_miles, y_miles))

    return district_points[:district_demand]
