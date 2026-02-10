"""
Statistical Utilities for Feature Computation
==============================================

This module provides statistical helper functions for computing features
from raw data arrays. These functions are used by the feature extraction
modules to characterize input instances.

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Dict, Any, Union
import math
from collections import Counter


def compute_statistics(data: List[Union[int, float]]) -> Dict[str, float]:
    """
    Compute comprehensive statistical measures for a numeric array.

    This function calculates various statistical properties that are useful
    for characterizing the distribution and structure of input data.

    Args:
        data: A list of numeric values.

    Returns:
        A dictionary containing:
        - 'mean': Arithmetic mean
        - 'median': Middle value
        - 'std_dev': Standard deviation
        - 'min': Minimum value
        - 'max': Maximum value
        - 'range': Difference between max and min
        - 'variance': Population variance
        - 'skewness': Measure of distribution asymmetry
        - 'kurtosis': Measure of distribution "tailedness"

    Raises:
        ValueError: If the input array is empty.

    Example:
        >>> stats = compute_statistics([1, 2, 3, 4, 5])
        >>> print(f"Mean: {stats['mean']}, Std: {stats['std_dev']:.2f}")
        Mean: 3.0, Std: 1.41
    """
    if not data:
        raise ValueError("Cannot compute statistics on empty array")

    n = len(data)

    # Basic statistics
    mean = sum(data) / n
    sorted_data = sorted(data)

    # Median calculation
    if n % 2 == 0:
        median = (sorted_data[n // 2 - 1] + sorted_data[n // 2]) / 2
    else:
        median = sorted_data[n // 2]

    # Variance and standard deviation
    variance = sum((x - mean) ** 2 for x in data) / n
    std_dev = math.sqrt(variance)

    # Range
    min_val = sorted_data[0]
    max_val = sorted_data[-1]
    data_range = max_val - min_val

    # Skewness (Fisher's measure)
    if std_dev > 0:
        skewness = sum((x - mean) ** 3 for x in data) / (n * std_dev ** 3)
    else:
        skewness = 0.0

    # Kurtosis (excess kurtosis)
    if std_dev > 0:
        kurtosis = sum((x - mean) ** 4 for x in data) / (n * std_dev ** 4) - 3
    else:
        kurtosis = 0.0

    return {
        'mean': mean,
        'median': median,
        'std_dev': std_dev,
        'min': min_val,
        'max': max_val,
        'range': data_range,
        'variance': variance,
        'skewness': skewness,
        'kurtosis': kurtosis
    }


def normalize_features(features: Dict[str, float],
                       ranges: Dict[str, tuple] = None) -> Dict[str, float]:
    """
    Normalize feature values to [0, 1] range using min-max scaling.

    This is useful for ML models that are sensitive to feature scales.
    If ranges are not provided, features are assumed to already be in
    a reasonable range and are clipped to [0, 1].

    Args:
        features: Dictionary of feature name to value.
        ranges: Optional dictionary of feature name to (min, max) tuples.

    Returns:
        Dictionary of normalized features.

    Example:
        >>> features = {'size': 1000, 'sortedness': 0.8}
        >>> ranges = {'size': (0, 10000), 'sortedness': (0, 1)}
        >>> normalized = normalize_features(features, ranges)
        >>> print(normalized['size'])
        0.1
    """
    normalized = {}

    for name, value in features.items():
        if ranges and name in ranges:
            min_val, max_val = ranges[name]
            if max_val - min_val > 0:
                normalized[name] = (value - min_val) / (max_val - min_val)
            else:
                normalized[name] = 0.0
        else:
            # Clip to [0, 1] if no range provided
            normalized[name] = max(0.0, min(1.0, value))

    return normalized


def compute_entropy(data: List[Any]) -> float:
    """
    Compute Shannon entropy of a dataset to measure information content.

    Higher entropy indicates more randomness/disorder in the data.
    Used as a feature for characterizing data distribution.

    Args:
        data: A list of values (can be any hashable type).

    Returns:
        Shannon entropy in bits.

    Example:
        >>> compute_entropy([1, 1, 1, 1])  # Low entropy
        0.0
        >>> compute_entropy([1, 2, 3, 4])  # Maximum entropy for 4 elements
        2.0
    """
    if not data:
        return 0.0

    n = len(data)
    counts = Counter(data)

    entropy = 0.0
    for count in counts.values():
        if count > 0:
            p = count / n
            entropy -= p * math.log2(p)

    return entropy


def compute_runs(data: List[Union[int, float]]) -> int:
    """
    Compute the number of runs in a sequence.

    A run is a maximal sequence of consecutive elements that are in
    ascending or descending order. This is useful for measuring sortedness.

    Args:
        data: A list of comparable numeric values.

    Returns:
        The number of runs in the sequence.

    Example:
        >>> compute_runs([1, 2, 3, 2, 1])  # Two runs: ascending then descending
        2
        >>> compute_runs([1, 2, 3, 4, 5])  # One run: all ascending
        1
    """
    if len(data) <= 1:
        return 1

    runs = 1
    ascending = None

    for i in range(1, len(data)):
        if data[i] > data[i - 1]:
            current_direction = True
        elif data[i] < data[i - 1]:
            current_direction = False
        else:
            continue  # Equal elements don't change direction

        if ascending is None:
            ascending = current_direction
        elif current_direction != ascending:
            runs += 1
            ascending = current_direction

    return runs
