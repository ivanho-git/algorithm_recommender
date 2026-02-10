"""
Feature Extraction for Array Search Algorithms
===============================================

This module provides automatic feature extraction from raw arrays to enable
ML-based search algorithm selection with correctness constraints.

Features Extracted:
1. Size Features: Input array length
2. Sortedness: Whether array is sorted
3. Distribution: Whether data is uniformly distributed

Correctness Constraints:
- Features include sortedness and uniformity detection
- These features are used to filter invalid algorithm recommendations

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Dict, Tuple, Union
import math
from collections import Counter


class ArraySearchFeatureExtractor:
    """
    Extracts features from raw arrays for search algorithm recommendation.

    This class implements automatic feature extraction that captures
    characteristics relevant to search algorithm performance and
    correctness constraints.

    Key Features:
    - is_sorted: Critical for binary/jump/exponential search validity
    - is_uniform: Important for exponential search optimality
    - size_log: Normalized input size

    Usage:
        extractor = ArraySearchFeatureExtractor()
        features = extractor.extract(my_array)
        is_valid = extractor.check_algorithm_validity(features, 'binary_search')
    """

    # Size thresholds
    SMALL_THRESHOLD = 100
    LARGE_THRESHOLD = 10000

    # Uniformity threshold (coefficient of variation)
    UNIFORMITY_THRESHOLD = 0.3

    def __init__(self):
        """Initialize the feature extractor with feature metadata."""
        self.feature_names = [
            'size_log',
            'size_small',
            'size_medium',
            'size_large',
            'is_sorted',
            'is_uniform',
            'value_range_normalized',
            'gap_consistency'
        ]

    def extract(self, arr: List[Union[int, float]]) -> Dict[str, float]:
        """
        Extract all features from a raw array.

        This method computes features automatically, including critical
        correctness-related features like sortedness and uniformity.

        Args:
            arr: Raw input array of numeric values.

        Returns:
            Dictionary mapping feature names to computed values.

        Raises:
            ValueError: If the array is empty.

        Example:
            >>> extractor = ArraySearchFeatureExtractor()
            >>> features = extractor.extract([1, 2, 3, 4, 5])
            >>> print(f"Is sorted: {features['is_sorted']}")
            Is sorted: 1.0
        """
        if not arr:
            raise ValueError("Cannot extract features from empty array")

        n = len(arr)

        # === Size Features ===
        size_log = math.log10(n + 1) / math.log10(self.LARGE_THRESHOLD + 1)
        size_small = 1.0 if n <= self.SMALL_THRESHOLD else 0.0
        size_medium = 1.0 if self.SMALL_THRESHOLD < n <= self.LARGE_THRESHOLD else 0.0
        size_large = 1.0 if n > self.LARGE_THRESHOLD else 0.0

        # === Sortedness Feature (CRITICAL for correctness) ===
        is_sorted = 1.0 if self._is_sorted(arr) else 0.0

        # === Uniformity Feature (for exponential search) ===
        is_uniform, gap_consistency = self._check_uniformity(arr)
        is_uniform = 1.0 if is_uniform else 0.0

        # === Value Range Features ===
        min_val = min(arr)
        max_val = max(arr)
        value_range = max_val - min_val

        # Normalized value range (using sigmoid-like transform)
        if n > 1:
            value_range_normalized = value_range / (n - 1) if value_range > 0 else 0.0
            value_range_normalized = min(1.0, value_range_normalized / 100)
        else:
            value_range_normalized = 0.0

        return {
            'size_log': size_log,
            'size_small': size_small,
            'size_medium': size_medium,
            'size_large': size_large,
            'is_sorted': is_sorted,
            'is_uniform': is_uniform,
            'value_range_normalized': value_range_normalized,
            'gap_consistency': gap_consistency
        }

    def to_vector(self, features: Dict[str, float]) -> List[float]:
        """
        Convert feature dictionary to ordered vector for ML model.

        Args:
            features: Feature dictionary from extract().

        Returns:
            List of feature values in consistent order.
        """
        return [features[name] for name in self.feature_names]

    def get_feature_names(self) -> List[str]:
        """
        Get ordered list of feature names.

        Returns:
            List of feature names matching to_vector() order.
        """
        return self.feature_names.copy()

    def _is_sorted(self, arr: List[Union[int, float]]) -> bool:
        """
        Check if array is sorted in ascending order.

        This is CRITICAL for algorithm correctness constraints.

        Args:
            arr: Input array.

        Returns:
            True if array is sorted in ascending order.
        """
        return all(arr[i] <= arr[i + 1] for i in range(len(arr) - 1))

    def _check_uniformity(self, arr: List[Union[int, float]]) -> Tuple[bool, float]:
        """
        Check if array values are uniformly distributed.

        Uniformity is assessed by checking the consistency of gaps
        between consecutive elements in a sorted view.

        Args:
            arr: Input array.

        Returns:
            Tuple of (is_uniform, gap_consistency_score).
        """
        if len(arr) < 3:
            return True, 1.0

        # Get sorted values (don't modify original)
        sorted_arr = sorted(arr)

        # Compute gaps between consecutive elements
        gaps = [sorted_arr[i + 1] - sorted_arr[i] for i in range(len(sorted_arr) - 1)]

        # Filter out zero gaps (duplicates)
        nonzero_gaps = [g for g in gaps if g > 0]

        if not nonzero_gaps:
            return True, 1.0  # All duplicates - consider uniform

        # Compute coefficient of variation of gaps
        mean_gap = sum(nonzero_gaps) / len(nonzero_gaps)
        if mean_gap == 0:
            return True, 1.0

        variance = sum((g - mean_gap) ** 2 for g in nonzero_gaps) / len(nonzero_gaps)
        std_gap = math.sqrt(variance)
        cv = std_gap / mean_gap

        # Compute gap consistency score (1 = perfectly uniform)
        gap_consistency = max(0.0, 1.0 - cv)

        # Consider uniform if CV is below threshold
        is_uniform = cv < self.UNIFORMITY_THRESHOLD

        return is_uniform, gap_consistency

    def check_algorithm_validity(
        self,
        features: Dict[str, float],
        algorithm: str
    ) -> bool:
        """
        Check if an algorithm is valid for the given features.

        This enforces correctness constraints to prevent invalid
        algorithm recommendations.

        Args:
            features: Extracted features.
            algorithm: Algorithm name to check.

        Returns:
            True if algorithm is valid for this input.
        """
        from .algorithms import ALGORITHM_CONSTRAINTS

        if algorithm not in ALGORITHM_CONSTRAINTS:
            return False

        constraints = ALGORITHM_CONSTRAINTS[algorithm]

        # Check sorted constraint
        if constraints['requires_sorted'] and features['is_sorted'] < 0.5:
            return False

        # Check uniform constraint
        if constraints['requires_uniform'] and features['is_uniform'] < 0.5:
            return False

        return True

    def get_valid_algorithms(self, features: Dict[str, float]) -> List[str]:
        """
        Get list of valid algorithms for the given features.

        Args:
            features: Extracted features.

        Returns:
            List of algorithm names that satisfy correctness constraints.
        """
        from .algorithms import ALGORITHM_CONSTRAINTS

        valid = []
        for algo in ALGORITHM_CONSTRAINTS.keys():
            if self.check_algorithm_validity(features, algo):
                valid.append(algo)

        return valid

    def explain_features(self, features: Dict[str, float]) -> str:
        """
        Generate human-readable explanation of extracted features.

        Args:
            features: Feature dictionary from extract().

        Returns:
            Multi-line string explaining the features.
        """
        explanations = []

        # Size
        if features['size_small'] == 1.0:
            explanations.append(f"Small array (n ≤ {self.SMALL_THRESHOLD})")
        elif features['size_medium'] == 1.0:
            explanations.append(f"Medium array")
        else:
            explanations.append("Large array")

        # Sortedness
        if features['is_sorted'] == 1.0:
            explanations.append("Array is sorted")
        else:
            explanations.append("Array is NOT sorted")

        # Uniformity
        if features['is_uniform'] == 1.0:
            explanations.append(f"Data is uniformly distributed (gap consistency: {features['gap_consistency']:.2f})")
        else:
            explanations.append(f"Data is NOT uniformly distributed (gap consistency: {features['gap_consistency']:.2f})")

        return "; ".join(explanations)
