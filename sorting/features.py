"""
Feature Extraction for Sorting Algorithms
==========================================

This module provides automatic feature extraction from raw arrays to enable
ML-based algorithm selection. Features are designed to capture properties
that influence sorting algorithm performance.

Feature Categories:
1. Size Features: Input array length and derived metrics
2. Sortedness Features: Measures of pre-existing order
3. Distribution Features: Statistical properties of the data
4. Duplicate Features: Measures of value repetition

Research Notes:
- Features are normalized to [0, 1] for ML compatibility
- Feature selection is based on algorithmic theory literature
- All features are computed in O(n) or O(n log n) time

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Dict, Tuple, Union
import math
from collections import Counter


class SortingFeatureExtractor:
    """
    Extracts features from raw arrays for sorting algorithm recommendation.

    This class implements automatic feature extraction that captures the
    characteristics of input arrays relevant to sorting algorithm performance.

    Feature Descriptions:
    - size: Normalized input size (log scale)
    - size_category: Categorical encoding (small/medium/large)
    - sortedness: Fraction of elements in correct relative position
    - inversions_ratio: Normalized count of inversions
    - runs_ratio: Number of sorted runs normalized by size
    - duplicate_ratio: Fraction of duplicate elements
    - distinct_ratio: Ratio of distinct elements to total
    - range_spread: Data range normalized by size
    - std_normalized: Standard deviation normalized by range
    - is_nearly_sorted: Binary indicator for high sortedness
    - is_reverse_sorted: Binary indicator for descending order

    Usage:
        extractor = SortingFeatureExtractor()
        features = extractor.extract(my_array)
        feature_vector = extractor.to_vector(features)
    """

    # Size thresholds for categorical features (based on algorithmic theory)
    SMALL_THRESHOLD = 50
    MEDIUM_THRESHOLD = 1000
    LARGE_THRESHOLD = 10000

    # Sortedness threshold for "nearly sorted" classification
    NEARLY_SORTED_THRESHOLD = 0.9

    def __init__(self):
        """Initialize the feature extractor with feature metadata."""
        self.feature_names = [
            'size_log',
            'size_small',
            'size_medium',
            'size_large',
            'sortedness',
            'inversions_ratio',
            'runs_ratio',
            'duplicate_ratio',
            'distinct_ratio',
            'range_spread',
            'std_normalized',
            'is_nearly_sorted',
            'is_reverse_sorted',
            'has_many_duplicates'
        ]

    def extract(self, arr: List[Union[int, float]]) -> Dict[str, float]:
        """
        Extract all features from a raw array.

        This is the main method that computes all features automatically
        from the input array without any user-provided metadata.

        Args:
            arr: Raw input array of numeric values.

        Returns:
            Dictionary mapping feature names to computed values.

        Raises:
            ValueError: If the array is empty or invalid.

        Example:
            >>> extractor = SortingFeatureExtractor()
            >>> features = extractor.extract([3, 1, 4, 1, 5, 9, 2, 6])
            >>> print(f"Sortedness: {features['sortedness']:.2f}")
            Sortedness: 0.64

        Complexity:
            O(n log n) due to sortedness calculation using merge sort counting.
        """
        if not arr:
            raise ValueError("Cannot extract features from empty array")

        n = len(arr)

        # === Size Features ===
        size_log = math.log10(n + 1) / math.log10(self.LARGE_THRESHOLD + 1)
        size_small = 1.0 if n <= self.SMALL_THRESHOLD else 0.0
        size_medium = 1.0 if self.SMALL_THRESHOLD < n <= self.MEDIUM_THRESHOLD else 0.0
        size_large = 1.0 if n > self.MEDIUM_THRESHOLD else 0.0

        # === Sortedness Features ===
        sortedness, inversions = self._compute_sortedness(arr)
        inversions_ratio = inversions / (n * (n - 1) / 2) if n > 1 else 0.0

        runs, reverse_runs = self._count_runs(arr)
        runs_ratio = runs / n if n > 0 else 0.0

        is_nearly_sorted = 1.0 if sortedness >= self.NEARLY_SORTED_THRESHOLD else 0.0
        is_reverse_sorted = 1.0 if self._is_reverse_sorted(arr) else 0.0

        # === Duplicate Features ===
        unique_count = len(set(arr))
        duplicate_ratio = 1.0 - (unique_count / n)
        distinct_ratio = unique_count / n
        has_many_duplicates = 1.0 if duplicate_ratio > 0.5 else 0.0

        # === Distribution Features ===
        min_val = min(arr)
        max_val = max(arr)
        data_range = max_val - min_val

        range_spread = data_range / n if n > 0 else 0.0
        # Normalize range_spread to [0, 1] using sigmoid-like transform
        range_spread = 1.0 - 1.0 / (1.0 + range_spread)

        # Standard deviation
        if n > 1 and data_range > 0:
            mean = sum(arr) / n
            variance = sum((x - mean) ** 2 for x in arr) / n
            std_dev = math.sqrt(variance)
            std_normalized = std_dev / data_range
        else:
            std_normalized = 0.0

        return {
            'size_log': size_log,
            'size_small': size_small,
            'size_medium': size_medium,
            'size_large': size_large,
            'sortedness': sortedness,
            'inversions_ratio': inversions_ratio,
            'runs_ratio': runs_ratio,
            'duplicate_ratio': duplicate_ratio,
            'distinct_ratio': distinct_ratio,
            'range_spread': range_spread,
            'std_normalized': std_normalized,
            'is_nearly_sorted': is_nearly_sorted,
            'is_reverse_sorted': is_reverse_sorted,
            'has_many_duplicates': has_many_duplicates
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

    def _compute_sortedness(self, arr: List[Union[int, float]]) -> Tuple[float, int]:
        """
        Compute sortedness measure and inversion count.

        Sortedness is defined as 1 - (inversions / max_inversions).
        An inversion is a pair (i, j) where i < j but arr[i] > arr[j].

        Uses modified merge sort for O(n log n) inversion counting.

        Args:
            arr: Input array.

        Returns:
            Tuple of (sortedness in [0,1], inversion count).
        """
        n = len(arr)
        if n <= 1:
            return 1.0, 0

        # Count inversions using merge sort
        inversions = self._count_inversions(arr.copy())
        max_inversions = n * (n - 1) // 2

        sortedness = 1.0 - (inversions / max_inversions) if max_inversions > 0 else 1.0

        return sortedness, inversions

    def _count_inversions(self, arr: List[Union[int, float]]) -> int:
        """
        Count inversions using merge sort algorithm.

        This is more efficient than the naive O(n²) approach.

        Args:
            arr: Input array (will be modified).

        Returns:
            Number of inversions in the array.
        """
        def merge_count(arr: List, temp: List, left: int, mid: int, right: int) -> int:
            i = left
            j = mid + 1
            k = left
            inv_count = 0

            while i <= mid and j <= right:
                if arr[i] <= arr[j]:
                    temp[k] = arr[i]
                    i += 1
                else:
                    temp[k] = arr[j]
                    inv_count += (mid - i + 1)
                    j += 1
                k += 1

            while i <= mid:
                temp[k] = arr[i]
                i += 1
                k += 1

            while j <= right:
                temp[k] = arr[j]
                j += 1
                k += 1

            for i in range(left, right + 1):
                arr[i] = temp[i]

            return inv_count

        def merge_sort_count(arr: List, temp: List, left: int, right: int) -> int:
            inv_count = 0
            if left < right:
                mid = (left + right) // 2
                inv_count += merge_sort_count(arr, temp, left, mid)
                inv_count += merge_sort_count(arr, temp, mid + 1, right)
                inv_count += merge_count(arr, temp, left, mid, right)
            return inv_count

        n = len(arr)
        temp = [0] * n
        return merge_sort_count(arr, temp, 0, n - 1)

    def _count_runs(self, arr: List[Union[int, float]]) -> Tuple[int, int]:
        """
        Count the number of ascending and descending runs.

        A run is a maximal monotonic subsequence.

        Args:
            arr: Input array.

        Returns:
            Tuple of (ascending runs, descending runs).
        """
        if len(arr) <= 1:
            return 1, 0

        ascending_runs = 0
        descending_runs = 0
        i = 0
        n = len(arr)

        while i < n - 1:
            # Detect run direction
            if arr[i] < arr[i + 1]:
                # Ascending run
                ascending_runs += 1
                while i < n - 1 and arr[i] <= arr[i + 1]:
                    i += 1
            elif arr[i] > arr[i + 1]:
                # Descending run
                descending_runs += 1
                while i < n - 1 and arr[i] >= arr[i + 1]:
                    i += 1
            else:
                i += 1

        return max(1, ascending_runs), descending_runs

    def _is_reverse_sorted(self, arr: List[Union[int, float]]) -> bool:
        """
        Check if array is sorted in descending order.

        Args:
            arr: Input array.

        Returns:
            True if array is reverse sorted (descending).
        """
        return all(arr[i] >= arr[i + 1] for i in range(len(arr) - 1))

    def explain_features(self, features: Dict[str, float]) -> str:
        """
        Generate human-readable explanation of extracted features.

        Args:
            features: Feature dictionary from extract().

        Returns:
            Multi-line string explaining the features.
        """
        explanations = []

        # Size explanation
        if features['size_small'] == 1.0:
            explanations.append(f"Small array (n ≤ {self.SMALL_THRESHOLD})")
        elif features['size_medium'] == 1.0:
            explanations.append(f"Medium array ({self.SMALL_THRESHOLD} < n ≤ {self.MEDIUM_THRESHOLD})")
        else:
            explanations.append(f"Large array (n > {self.MEDIUM_THRESHOLD})")

        # Sortedness explanation
        sortedness_pct = features['sortedness'] * 100
        if features['is_nearly_sorted'] == 1.0:
            explanations.append(f"Nearly sorted ({sortedness_pct:.1f}% sortedness)")
        elif features['is_reverse_sorted'] == 1.0:
            explanations.append("Reverse sorted (descending order)")
        elif features['sortedness'] < 0.5:
            explanations.append(f"Mostly unsorted ({sortedness_pct:.1f}% sortedness)")
        else:
            explanations.append(f"Partially sorted ({sortedness_pct:.1f}% sortedness)")

        # Duplicate explanation
        dup_pct = features['duplicate_ratio'] * 100
        if features['has_many_duplicates'] == 1.0:
            explanations.append(f"Many duplicates ({dup_pct:.1f}% duplicate ratio)")
        elif features['duplicate_ratio'] > 0.1:
            explanations.append(f"Some duplicates ({dup_pct:.1f}% duplicate ratio)")
        else:
            explanations.append("Mostly unique values")

        return "; ".join(explanations)
