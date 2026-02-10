"""
Array Search Module for Algorithm Recommender System
=====================================================

This module provides array searching algorithm recommendation functionality,
including algorithm implementations, feature extraction, dataset generation,
and ML-based algorithm selection with correctness constraints.

Correctness Constraints (STRICT):
- Linear Search: Always valid
- Binary Search: Only if array is sorted
- Jump Search: Only if array is sorted
- Exponential Search: Only if array is sorted and uniformly distributed

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from .algorithms import (
    linear_search,
    binary_search,
    jump_search,
    exponential_search,
    ARRAY_SEARCH_ALGORITHMS
)
from .features import ArraySearchFeatureExtractor
from .dataset import ArraySearchDatasetGenerator
from .recommender import ArraySearchRecommender

__all__ = [
    'linear_search',
    'binary_search',
    'jump_search',
    'exponential_search',
    'ARRAY_SEARCH_ALGORITHMS',
    'ArraySearchFeatureExtractor',
    'ArraySearchDatasetGenerator',
    'ArraySearchRecommender'
]
