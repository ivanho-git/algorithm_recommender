"""
Utility Module for Algorithm Recommender System
================================================

This module provides common utilities used across the algorithm recommendation system,
including timing functions, statistical helpers, and common data structures.

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from .timing import Timer, benchmark_function
from .statistics import compute_statistics, normalize_features
from .validation import validate_array, validate_graph
from .performance_analyzer import (
    PerformanceAnalyzer,
    ALGORITHM_METADATA,
    estimate_operations,
    CompetitiveAnalysis,
    BenchmarkResult
)

__all__ = [
    'Timer',
    'benchmark_function',
    'compute_statistics',
    'normalize_features',
    'validate_array',
    'validate_graph',
    'PerformanceAnalyzer',
    'ALGORITHM_METADATA',
    'estimate_operations',
    'CompetitiveAnalysis',
    'BenchmarkResult'
]
