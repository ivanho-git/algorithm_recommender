"""
Feature Extraction for Graph Search Algorithms
===============================================

This module provides automatic feature extraction from graph representations
to enable ML-based algorithm selection with correctness constraints.

Features Extracted:
1. Graph size (number of nodes)
2. Edge density
3. Whether the graph is weighted
4. Presence of negative weights
5. Heuristic availability

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import Dict, List, Tuple, Any, Optional, Callable, Union
import math


# Type aliases
Node = Any
Weight = float
Graph = Dict[Node, List[Tuple[Node, Weight]]]


class GraphSearchFeatureExtractor:
    """
    Extracts features from graph representations for algorithm recommendation.

    This class automatically analyzes graph properties that determine
    which algorithms are valid and which are optimal.

    Key Features:
    - is_weighted: Critical - determines BFS vs Dijkstra
    - has_negative_weights: Critical - requires Bellman-Ford
    - has_heuristic: Critical - enables A*
    - edge_density: Performance indicator
    """

    def __init__(self):
        """Initialize with feature metadata."""
        self.feature_names = [
            'num_nodes_log',
            'num_edges_log',
            'edge_density',
            'is_weighted',
            'has_negative_weights',
            'has_heuristic',
            'avg_out_degree',
            'max_weight',
            'min_weight',
            'weight_variance'
        ]

    def extract(
        self,
        graph: Graph,
        has_heuristic: bool = False
    ) -> Dict[str, float]:
        """
        Extract all features from a graph representation.

        Args:
            graph: Adjacency list {node: [(neighbor, weight), ...]}.
            has_heuristic: Whether a heuristic function is available.

        Returns:
            Feature dictionary.

        Raises:
            ValueError: If graph is empty or invalid.
        """
        if not graph:
            raise ValueError("Cannot extract features from empty graph")

        # Count nodes and edges
        nodes = set(graph.keys())
        for neighbors in graph.values():
            for neighbor, _ in neighbors:
                nodes.add(neighbor)

        num_nodes = len(nodes)
        num_edges = sum(len(neighbors) for neighbors in graph.values())

        # Collect all weights
        weights = []
        for neighbors in graph.values():
            for _, weight in neighbors:
                weights.append(weight)

        # === Size Features ===
        num_nodes_log = math.log10(num_nodes + 1) / math.log10(10001)  # Normalize to ~10000
        num_edges_log = math.log10(num_edges + 1) / math.log10(100001)

        # Edge density: E / (V * (V - 1)) for directed graph
        max_edges = num_nodes * (num_nodes - 1) if num_nodes > 1 else 1
        edge_density = num_edges / max_edges if max_edges > 0 else 0.0

        # === Weight Features ===
        if weights:
            min_weight = min(weights)
            max_weight = max(weights)

            # Check if weighted (not all weights are 1)
            unique_weights = set(weights)
            is_weighted = 1.0 if len(unique_weights) > 1 or (len(unique_weights) == 1 and 1.0 not in unique_weights) else 0.0

            # Check for negative weights
            has_negative_weights = 1.0 if min_weight < 0 else 0.0

            # Weight statistics
            mean_weight = sum(weights) / len(weights)
            weight_variance = sum((w - mean_weight) ** 2 for w in weights) / len(weights)
            weight_variance = min(1.0, weight_variance / 100)  # Normalize
        else:
            min_weight = 0.0
            max_weight = 0.0
            is_weighted = 0.0
            has_negative_weights = 0.0
            weight_variance = 0.0

        # === Degree Features ===
        out_degrees = [len(neighbors) for neighbors in graph.values()]
        avg_out_degree = sum(out_degrees) / len(out_degrees) if out_degrees else 0.0
        avg_out_degree = min(1.0, avg_out_degree / 10)  # Normalize

        return {
            'num_nodes_log': num_nodes_log,
            'num_edges_log': num_edges_log,
            'edge_density': edge_density,
            'is_weighted': is_weighted,
            'has_negative_weights': has_negative_weights,
            'has_heuristic': 1.0 if has_heuristic else 0.0,
            'avg_out_degree': avg_out_degree,
            'max_weight': min(1.0, max_weight / 100) if max_weight > 0 else 0.0,
            'min_weight': max(-1.0, min_weight / 100) if min_weight < 0 else 0.0,
            'weight_variance': weight_variance
        }

    def to_vector(self, features: Dict[str, float]) -> List[float]:
        """Convert feature dictionary to ordered vector."""
        return [features[name] for name in self.feature_names]

    def get_feature_names(self) -> List[str]:
        """Get ordered list of feature names."""
        return self.feature_names.copy()

    def check_algorithm_validity(
        self,
        features: Dict[str, float],
        algorithm: str
    ) -> bool:
        """
        Check if an algorithm is valid for the given features.

        Args:
            features: Extracted features.
            algorithm: Algorithm name.

        Returns:
            True if algorithm is valid.
        """
        from .algorithms import ALGORITHM_CONSTRAINTS

        if algorithm not in ALGORITHM_CONSTRAINTS:
            return False

        constraints = ALGORITHM_CONSTRAINTS[algorithm]
        is_weighted = features['is_weighted'] >= 0.5
        has_negative = features['has_negative_weights'] >= 0.5
        has_heuristic = features['has_heuristic'] >= 0.5

        # BFS requires unweighted
        if constraints['requires_unweighted'] and is_weighted:
            return False

        # Check negative weight handling
        if has_negative and not constraints['handles_negative']:
            return False

        # A* requires heuristic
        if constraints['requires_heuristic'] and not has_heuristic:
            return False

        return True

    def get_valid_algorithms(self, features: Dict[str, float]) -> List[str]:
        """Get list of valid algorithms for the given features."""
        from .algorithms import ALGORITHM_CONSTRAINTS

        valid = []
        for algo in ALGORITHM_CONSTRAINTS.keys():
            if self.check_algorithm_validity(features, algo):
                valid.append(algo)

        return valid

    def explain_features(self, features: Dict[str, float]) -> str:
        """Generate human-readable explanation."""
        explanations = []

        # Weight status
        if features['is_weighted'] >= 0.5:
            if features['has_negative_weights'] >= 0.5:
                explanations.append("Weighted graph with negative edges")
            else:
                explanations.append("Weighted graph (non-negative)")
        else:
            explanations.append("Unweighted graph")

        # Heuristic
        if features['has_heuristic'] >= 0.5:
            explanations.append("Heuristic available")
        else:
            explanations.append("No heuristic")

        # Density
        if features['edge_density'] > 0.5:
            explanations.append("Dense graph")
        elif features['edge_density'] < 0.1:
            explanations.append("Sparse graph")

        return "; ".join(explanations)
