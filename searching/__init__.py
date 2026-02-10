"""
Searching Module for Algorithm Recommender System
==================================================

This module provides searching algorithm recommendation for both
array searching and graph searching problems.

Submodules:
- array_search: Linear, Binary, Jump, Exponential search
- graph_search: BFS, Dijkstra, Bellman-Ford, A*

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from .array_search import (
    ArraySearchRecommender,
    ArraySearchFeatureExtractor,
    ARRAY_SEARCH_ALGORITHMS
)
from .graph_search import (
    GraphSearchRecommender,
    GraphSearchFeatureExtractor,
    GRAPH_SEARCH_ALGORITHMS
)

__all__ = [
    'ArraySearchRecommender',
    'ArraySearchFeatureExtractor',
    'ARRAY_SEARCH_ALGORITHMS',
    'GraphSearchRecommender',
    'GraphSearchFeatureExtractor',
    'GRAPH_SEARCH_ALGORITHMS'
]
