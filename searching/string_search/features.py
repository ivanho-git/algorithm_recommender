"""
Feature Extraction for String Search Algorithms
================================================

This module provides automatic feature extraction from text/pattern inputs
to enable ML-based string search algorithm selection.

Features Extracted:
1. text_length_log: Normalized log of text length
2. pattern_length_log: Normalized log of pattern length
3. alphabet_size: Number of distinct characters (normalized)
4. repetition_ratio: Measure of character repetition
5. prefix_overlap_score: Pattern self-similarity for prefix matching
6. num_patterns: Number of patterns (for multi-pattern search)
7. is_prefix_query: Whether this looks like a prefix search
8. avg_pattern_length: Average length when multiple patterns

Research Notes:
- Features are designed to capture properties affecting algorithm choice
- All features are normalized to [0, 1] for ML compatibility
- Prefix overlap is critical for trie applicability

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Dict, Union, Optional
import math
from collections import Counter


class StringSearchFeatureExtractor:
    """
    Extracts features from text/pattern inputs for string search recommendation.

    This class implements automatic feature extraction that captures
    characteristics relevant to string search algorithm performance.

    Feature Descriptions:
    - text_length_log: Log-normalized text length
    - pattern_length_log: Log-normalized pattern length
    - length_ratio: Pattern length / Text length
    - alphabet_size: Unique characters normalized by 256
    - repetition_ratio: 1 - (unique_chars / total_chars)
    - prefix_overlap_score: Self-similarity score for prefix matching
    - is_multiple_patterns: Whether multiple patterns provided
    - num_patterns_log: Log-normalized number of patterns
    - avg_pattern_length: Average pattern length (normalized)
    - max_pattern_length: Maximum pattern length (normalized)

    Usage:
        extractor = StringSearchFeatureExtractor()
        features = extractor.extract("hello world", "world")
        feature_vector = extractor.to_vector(features)
    """

    # Constants for normalization
    MAX_TEXT_LENGTH = 1000000  # 1M characters
    MAX_PATTERN_LENGTH = 10000
    MAX_PATTERNS = 1000
    MAX_ALPHABET = 256

    def __init__(self):
        """Initialize the feature extractor with feature metadata."""
        self.feature_names = [
            'text_length_log',
            'pattern_length_log',
            'length_ratio',
            'alphabet_size',
            'text_repetition_ratio',
            'pattern_repetition_ratio',
            'prefix_overlap_score',
            'is_multiple_patterns',
            'num_patterns_log',
            'avg_pattern_length',
            'max_pattern_length',
            'common_prefix_ratio',
        ]

    def extract(
        self,
        text: str,
        pattern: Union[str, List[str]],
        is_prefix_query: bool = False
    ) -> Dict[str, float]:
        """
        Extract all features from text and pattern(s).

        This is the main method that computes all features automatically
        from the input without any user-provided metadata.

        Args:
            text: The text to search in.
            pattern: Single pattern string or list of patterns.
            is_prefix_query: Whether this is a prefix-based search.

        Returns:
            Dictionary mapping feature names to computed values.

        Raises:
            ValueError: If text or pattern is invalid.

        Example:
            >>> extractor = StringSearchFeatureExtractor()
            >>> features = extractor.extract("hello world", "world")
            >>> print(features['text_length_log'])
        """
        if not text:
            raise ValueError("Text cannot be empty")

        # Handle single pattern or list of patterns
        if isinstance(pattern, str):
            patterns = [pattern] if pattern else []
        else:
            patterns = [p for p in pattern if p]  # Filter empty

        if not patterns:
            raise ValueError("At least one non-empty pattern required")

        # === Text Features ===
        text_length = len(text)
        text_length_log = math.log10(text_length + 1) / math.log10(self.MAX_TEXT_LENGTH)
        text_length_log = min(1.0, text_length_log)

        # Text alphabet and repetition
        text_chars = Counter(text)
        text_alphabet_size = len(text_chars) / self.MAX_ALPHABET
        text_repetition_ratio = 1.0 - (len(text_chars) / len(text)) if text else 0.0

        # === Pattern Features ===
        num_patterns = len(patterns)
        is_multiple_patterns = 1.0 if num_patterns > 1 else 0.0
        num_patterns_log = math.log10(num_patterns + 1) / math.log10(self.MAX_PATTERNS)

        # Pattern length statistics
        pattern_lengths = [len(p) for p in patterns]
        avg_pattern_length = sum(pattern_lengths) / len(pattern_lengths)
        max_pattern_length = max(pattern_lengths)
        min_pattern_length = min(pattern_lengths)

        avg_pattern_length_norm = math.log10(avg_pattern_length + 1) / math.log10(self.MAX_PATTERN_LENGTH)
        max_pattern_length_norm = math.log10(max_pattern_length + 1) / math.log10(self.MAX_PATTERN_LENGTH)
        pattern_length_log = avg_pattern_length_norm

        # Length ratio
        length_ratio = avg_pattern_length / text_length if text_length > 0 else 0.0
        length_ratio = min(1.0, length_ratio)

        # Pattern repetition (for primary pattern)
        primary_pattern = patterns[0]
        pattern_chars = Counter(primary_pattern)
        pattern_repetition_ratio = 1.0 - (len(pattern_chars) / len(primary_pattern)) if primary_pattern else 0.0

        # === Prefix Overlap Score ===
        # Measures self-similarity which indicates prefix matching benefit
        prefix_overlap_score = self._compute_prefix_overlap(primary_pattern)

        # === Common Prefix Ratio (for multiple patterns) ===
        common_prefix_ratio = 0.0
        if num_patterns > 1:
            common_prefix_ratio = self._compute_common_prefix_ratio(patterns)

        return {
            'text_length_log': text_length_log,
            'pattern_length_log': pattern_length_log,
            'length_ratio': length_ratio,
            'alphabet_size': text_alphabet_size,
            'text_repetition_ratio': text_repetition_ratio,
            'pattern_repetition_ratio': pattern_repetition_ratio,
            'prefix_overlap_score': prefix_overlap_score,
            'is_multiple_patterns': is_multiple_patterns,
            'num_patterns_log': num_patterns_log,
            'avg_pattern_length': avg_pattern_length_norm,
            'max_pattern_length': max_pattern_length_norm,
            'common_prefix_ratio': common_prefix_ratio,
        }

    def _compute_prefix_overlap(self, pattern: str) -> float:
        """
        Compute prefix overlap score (self-similarity).

        This measures how much the pattern overlaps with itself,
        which is useful for predicting KMP/trie effectiveness.

        A pattern like "abcabc" has high overlap, while "abcdef" has low.

        Args:
            pattern: The pattern to analyze.

        Returns:
            Overlap score in [0, 1].
        """
        if len(pattern) <= 1:
            return 0.0

        n = len(pattern)
        overlap_count = 0

        # Check each prefix
        for i in range(1, n):
            prefix = pattern[:i]
            # Count occurrences of prefix in pattern
            count = 0
            for j in range(n - i + 1):
                if pattern[j:j+i] == prefix:
                    count += 1
            if count > 1:
                overlap_count += 1

        return overlap_count / (n - 1) if n > 1 else 0.0

    def _compute_common_prefix_ratio(self, patterns: List[str]) -> float:
        """
        Compute how much common prefix exists among patterns.

        High common prefix suggests trie is more efficient.

        Args:
            patterns: List of patterns.

        Returns:
            Common prefix ratio in [0, 1].
        """
        if len(patterns) < 2:
            return 0.0

        # Find longest common prefix
        shortest = min(patterns, key=len)
        lcp_length = 0

        for i, char in enumerate(shortest):
            if all(p[i] == char for p in patterns):
                lcp_length += 1
            else:
                break

        # Normalize by average pattern length
        avg_len = sum(len(p) for p in patterns) / len(patterns)
        return lcp_length / avg_len if avg_len > 0 else 0.0

    def to_vector(self, features: Dict[str, float]) -> List[float]:
        """
        Convert feature dictionary to ordered vector for ML.

        Args:
            features: Feature dictionary.

        Returns:
            Ordered list of feature values.
        """
        return [features[name] for name in self.feature_names]

    def get_feature_names(self) -> List[str]:
        """Get ordered list of feature names."""
        return self.feature_names.copy()

    def explain_features(self, features: Dict[str, float]) -> Dict[str, str]:
        """
        Generate human-readable explanations of features.

        Args:
            features: Feature dictionary.

        Returns:
            Dictionary mapping feature names to explanations.
        """
        explanations = {}

        # Text length
        text_len = int(10 ** (features['text_length_log'] * math.log10(self.MAX_TEXT_LENGTH)))
        if text_len < 100:
            explanations['text_size'] = f"Short text ({text_len} chars)"
        elif text_len < 10000:
            explanations['text_size'] = f"Medium text ({text_len} chars)"
        else:
            explanations['text_size'] = f"Long text ({text_len} chars)"

        # Pattern count
        if features['is_multiple_patterns'] > 0.5:
            num_patterns = int(10 ** (features['num_patterns_log'] * math.log10(self.MAX_PATTERNS)))
            explanations['pattern_count'] = f"Multiple patterns ({num_patterns})"
        else:
            explanations['pattern_count'] = "Single pattern"

        # Repetition
        if features['text_repetition_ratio'] > 0.7:
            explanations['repetition'] = "High text repetition"
        elif features['text_repetition_ratio'] > 0.4:
            explanations['repetition'] = "Moderate text repetition"
        else:
            explanations['repetition'] = "Low text repetition (diverse characters)"

        # Prefix overlap
        if features['prefix_overlap_score'] > 0.5:
            explanations['prefix'] = "High prefix overlap (good for trie)"
        elif features['prefix_overlap_score'] > 0.2:
            explanations['prefix'] = "Moderate prefix overlap"
        else:
            explanations['prefix'] = "Low prefix overlap"

        # Common prefix (for multiple patterns)
        if features['is_multiple_patterns'] > 0.5:
            if features['common_prefix_ratio'] > 0.5:
                explanations['common_prefix'] = "Patterns share common prefixes (trie efficient)"
            else:
                explanations['common_prefix'] = "Patterns have diverse prefixes"

        return explanations
