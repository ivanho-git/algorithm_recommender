"""
Tree Search Algorithm Module
============================

This module provides tree-based searching algorithms and ML-based recommendation.
It includes BST search and balanced tree search with correctness constraints.

Algorithms:
- BST Search: O(h), works on any binary search tree
- Balanced Tree Search: O(log n), requires balanced tree (AVL/Red-Black)

The recommender enforces correctness constraints:
- Balanced tree search is only valid when tree is sufficiently balanced

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from .algorithms import bst_search, balanced_tree_search, TREE_SEARCH_ALGORITHMS
from .features import TreeSearchFeatureExtractor
from .constraints import get_valid_tree_algorithms, ALGORITHM_CONSTRAINTS
from .recommender import TreeSearchRecommender

__all__ = [
    'bst_search',
    'balanced_tree_search',
    'TREE_SEARCH_ALGORITHMS',
    'TreeSearchFeatureExtractor',
    'get_valid_tree_algorithms',
    'ALGORITHM_CONSTRAINTS',
    'TreeSearchRecommender',
]
