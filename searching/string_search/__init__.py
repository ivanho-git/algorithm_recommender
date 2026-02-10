"""
String Search Algorithm Module
==============================

This module provides string searching algorithms and ML-based recommendation.
It includes trie-based and naive string search with correctness constraints.

Algorithms:
- Naive String Search: O(nm), works on any input
- Trie Search: O(m), requires prefix queries or multiple queries

The recommender enforces correctness constraints:
- Trie search is only recommended when prefix queries or multiple queries exist

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from .algorithms import naive_string_search, trie_search, STRING_SEARCH_ALGORITHMS
from .features import StringSearchFeatureExtractor
from .constraints import get_valid_string_algorithms, ALGORITHM_CONSTRAINTS
from .recommender import StringSearchRecommender

__all__ = [
    'naive_string_search',
    'trie_search',
    'STRING_SEARCH_ALGORITHMS',
    'StringSearchFeatureExtractor',
    'get_valid_string_algorithms',
    'ALGORITHM_CONSTRAINTS',
    'StringSearchRecommender',
]
