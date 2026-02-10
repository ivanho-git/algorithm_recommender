"""
Graph Search Module for Algorithm Recommender System
=====================================================

This module provides graph searching algorithm recommendation with
strict correctness constraints based on graph properties.

Correctness Constraints (STRICT):
- BFS: Only for unweighted graphs
- Dijkstra: Only for weighted graphs with non-negative weights
- Bellman-Ford: For graphs with negative weights
- A*: Only when heuristic is available

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from .algorithms import (
    bfs_search,
    dijkstra_search,
    bellman_ford_search,
    astar_search,
    GRAPH_SEARCH_ALGORITHMS
)
from .features import GraphSearchFeatureExtractor
from .dataset import GraphSearchDatasetGenerator
from .recommender import GraphSearchRecommender

__all__ = [
    'bfs_search',
    'dijkstra_search',
    'bellman_ford_search',
    'astar_search',
    'GRAPH_SEARCH_ALGORITHMS',
    'GraphSearchFeatureExtractor',
    'GraphSearchDatasetGenerator',
    'GraphSearchRecommender'
]
