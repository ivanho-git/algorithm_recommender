"""
Sorting Module for Algorithm Recommender System
================================================

This module provides the sorting algorithm recommendation functionality,
including algorithm implementations, feature extraction, dataset generation,
and ML-based algorithm selection.

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from .algorithms import (
    insertion_sort,
    selection_sort,
    merge_sort,
    quick_sort,
    heap_sort,
    SORTING_ALGORITHMS
)
from .features import SortingFeatureExtractor
from .dataset import SortingDatasetGenerator
from .recommender import SortingRecommender

__all__ = [
    'insertion_sort',
    'selection_sort',
    'merge_sort',
    'quick_sort',
    'heap_sort',
    'SORTING_ALGORITHMS',
    'SortingFeatureExtractor',
    'SortingDatasetGenerator',
    'SortingRecommender'
]
