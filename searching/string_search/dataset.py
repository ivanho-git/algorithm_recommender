"""
Dataset Generation for String Search Algorithm Selection
=========================================================

This module generates training datasets for the ML-based string search
algorithm recommender. It creates diverse text/pattern combinations,
benchmarks algorithms, and labels instances using correctness-aware
hybrid scoring.

Labeling Strategy:
1. Correctness Filter: Only benchmark valid algorithms
2. Empirical: Measure actual runtime on valid algorithms
3. Theoretical: Apply domain knowledge priors
4. Hybrid: Combine for final label

Research Notes:
- Constraint violations are NEVER labeled (zero tolerance)
- Dataset diversity ensures generalization
- Seeds ensure reproducibility

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import random
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time
import string

from .algorithms import STRING_SEARCH_ALGORITHMS, naive_string_search, trie_search
from .features import StringSearchFeatureExtractor
from .constraints import get_valid_string_algorithms, is_algorithm_valid


@dataclass
class StringSearchInstance:
    """
    Represents a single training instance for string search recommender.

    Attributes:
        text: The text to search in.
        patterns: List of patterns to search for.
        is_prefix_query: Whether this is a prefix-based search.
        features: Extracted feature dictionary.
        feature_vector: Ordered feature values for ML.
        timings: Dictionary of algorithm -> execution time.
        valid_algorithms: List of valid algorithms.
        best_algorithm: The recommended algorithm label.
        generation_type: How the instance was generated.
    """
    text: str
    patterns: List[str]
    is_prefix_query: bool
    features: Dict[str, float]
    feature_vector: List[float]
    timings: Dict[str, float]
    valid_algorithms: List[str]
    best_algorithm: str
    generation_type: str


class StringSearchDatasetGenerator:
    """
    Generates training datasets for string search algorithm recommendation.

    This class creates diverse text/pattern combinations, respects
    correctness constraints, benchmarks algorithms, and produces
    labeled training data.

    Generation Strategies:
    - single_random: Single random pattern (naive only valid)
    - multiple_random: Multiple random patterns (trie valid)
    - prefix_query: Prefix-based search (trie valid)
    - common_prefix: Multiple patterns sharing prefix (trie optimal)
    - long_text: Long text with patterns (scale test)
    - repetitive_text: Highly repetitive text
    - dna_like: DNA-like sequences (4-letter alphabet)

    Usage:
        generator = StringSearchDatasetGenerator(seed=42)
        dataset = generator.generate_dataset(num_instances=500)
        X, y = generator.to_training_format(dataset)
    """

    # Theoretical prior weights
    THEORETICAL_WEIGHT = 0.25

    # Prior adjustments
    PRIORS = {
        'naive_string_search': {
            'single_pattern': 0.4,      # Strong boost for single pattern
            'short_text': 0.2,          # Boost for short text
            'multiple_patterns': -0.3,  # Penalize for multiple patterns
        },
        'trie_search': {
            'multiple_patterns': 0.4,   # Strong boost for multiple patterns
            'prefix_query': 0.3,        # Boost for prefix queries
            'common_prefix': 0.3,       # Boost when patterns share prefix
            'single_pattern': -0.5,     # Strong penalty (invalid anyway)
        },
    }

    # Generation type distributions
    GENERATION_CONFIGS = [
        ('single_random', 0.25),        # Single pattern - naive only
        ('multiple_random', 0.20),      # Multiple patterns - trie valid
        ('prefix_query', 0.15),         # Prefix search - trie valid
        ('common_prefix', 0.15),        # Shared prefix - trie optimal
        ('long_text', 0.10),            # Scale testing
        ('repetitive_text', 0.10),      # Repetitive patterns
        ('dna_like', 0.05),             # Small alphabet
    ]

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize the dataset generator.

        Args:
            seed: Random seed for reproducibility.
        """
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            random.seed(seed)

        self.feature_extractor = StringSearchFeatureExtractor()
        self.constraint_violations = 0  # Track violations (should be 0)

    def generate_dataset(
        self,
        num_instances: int = 500,
        verbose: bool = True
    ) -> List[StringSearchInstance]:
        """
        Generate a complete labeled dataset for training.

        Args:
            num_instances: Number of training instances.
            verbose: Whether to print progress.

        Returns:
            List of StringSearchInstance objects.
        """
        if verbose:
            print(f"Generating {num_instances} string search instances...")
            print(f"Random seed: {self.seed}")

        dataset = []

        # Calculate instances per generation type
        gen_counts = {}
        remaining = num_instances
        for gen_type, ratio in self.GENERATION_CONFIGS[:-1]:
            count = int(num_instances * ratio)
            gen_counts[gen_type] = count
            remaining -= count
        gen_counts[self.GENERATION_CONFIGS[-1][0]] = remaining

        for gen_type, count in gen_counts.items():
            if verbose:
                print(f"  Generating {count} {gen_type} instances...")

            for _ in range(count):
                instance = self._generate_instance(gen_type)
                if instance is not None:
                    dataset.append(instance)

        # Shuffle dataset
        self.rng.shuffle(dataset)

        if verbose:
            print(f"\nGenerated {len(dataset)} instances")
            print(f"Constraint violations: {self.constraint_violations} (should be 0)")

            # Label distribution
            labels = [d.best_algorithm for d in dataset]
            from collections import Counter
            print(f"Label distribution: {Counter(labels)}")

        return dataset

    def _generate_instance(self, gen_type: str) -> Optional[StringSearchInstance]:
        """Generate a single instance of the specified type."""
        text, patterns, is_prefix = self._generate_text_and_patterns(gen_type)

        if not text or not patterns:
            return None

        # Get valid algorithms (STRICT correctness)
        num_patterns = len(patterns)
        valid_algorithms = get_valid_string_algorithms(num_patterns, is_prefix)

        # Extract features
        features = self.feature_extractor.extract(text, patterns, is_prefix)
        feature_vector = self.feature_extractor.to_vector(features)

        # Benchmark only valid algorithms
        timings = {}
        for algo_name in valid_algorithms:
            timing = self._benchmark_algorithm(algo_name, text, patterns)
            timings[algo_name] = timing

        # Compute theoretical scores
        theoretical_scores = self._compute_theoretical_scores(
            features, valid_algorithms, gen_type
        )

        # Determine best algorithm using hybrid scoring
        best_algorithm = self._select_best_algorithm(
            timings, theoretical_scores, valid_algorithms
        )

        # Verify no constraint violation
        if not is_algorithm_valid(best_algorithm, num_patterns, is_prefix):
            self.constraint_violations += 1
            return None

        return StringSearchInstance(
            text=text,
            patterns=patterns,
            is_prefix_query=is_prefix,
            features=features,
            feature_vector=feature_vector,
            timings=timings,
            valid_algorithms=valid_algorithms,
            best_algorithm=best_algorithm,
            generation_type=gen_type,
        )

    def _generate_text_and_patterns(
        self,
        gen_type: str
    ) -> Tuple[str, List[str], bool]:
        """Generate text and patterns based on generation type."""

        if gen_type == 'single_random':
            # Single pattern - naive search only valid
            text_len = self.rng.integers(100, 5000)
            text = self._random_string(text_len)
            pattern_len = self.rng.integers(3, min(20, text_len // 10 + 1))
            # Pattern from text to ensure it exists
            start = self.rng.integers(0, max(1, text_len - pattern_len))
            pattern = text[start:start + pattern_len]
            return text, [pattern], False

        elif gen_type == 'multiple_random':
            # Multiple patterns - trie valid
            text_len = self.rng.integers(500, 10000)
            text = self._random_string(text_len)
            num_patterns = self.rng.integers(3, 20)
            patterns = []
            for _ in range(num_patterns):
                pattern_len = self.rng.integers(3, min(15, text_len // 20 + 1))
                start = self.rng.integers(0, max(1, text_len - pattern_len))
                patterns.append(text[start:start + pattern_len])
            return text, patterns, False

        elif gen_type == 'prefix_query':
            # Prefix-based search - trie valid
            text_len = self.rng.integers(200, 5000)
            text = self._random_string(text_len)
            pattern_len = self.rng.integers(2, 8)
            start = self.rng.integers(0, max(1, text_len - pattern_len))
            pattern = text[start:start + pattern_len]
            return text, [pattern], True

        elif gen_type == 'common_prefix':
            # Patterns sharing common prefix - trie optimal
            text_len = self.rng.integers(500, 8000)
            text = self._random_string(text_len)

            # Create patterns with common prefix
            prefix_len = self.rng.integers(3, 8)
            start = self.rng.integers(0, max(1, text_len - prefix_len - 5))
            prefix = text[start:start + prefix_len]

            num_patterns = self.rng.integers(5, 15)
            patterns = []
            for i in range(num_patterns):
                suffix_len = self.rng.integers(1, 5)
                suffix = self._random_string(suffix_len)
                patterns.append(prefix + suffix)

            return text, patterns, False

        elif gen_type == 'long_text':
            # Long text for scale testing
            text_len = self.rng.integers(10000, 100000)
            text = self._random_string(text_len)
            num_patterns = self.rng.integers(2, 10)
            patterns = []
            for _ in range(num_patterns):
                pattern_len = self.rng.integers(5, 20)
                start = self.rng.integers(0, max(1, text_len - pattern_len))
                patterns.append(text[start:start + pattern_len])
            return text, patterns, False

        elif gen_type == 'repetitive_text':
            # Highly repetitive text
            base = self._random_string(self.rng.integers(5, 20))
            repeats = self.rng.integers(50, 500)
            text = base * repeats
            patterns = [base, base[:len(base)//2]]
            return text, patterns, False

        elif gen_type == 'dna_like':
            # DNA-like 4-letter alphabet
            alphabet = 'ACGT'
            text_len = self.rng.integers(500, 5000)
            text = ''.join(self.rng.choice(list(alphabet), text_len))
            num_patterns = self.rng.integers(2, 8)
            patterns = []
            for _ in range(num_patterns):
                pattern_len = self.rng.integers(4, 15)
                start = self.rng.integers(0, max(1, text_len - pattern_len))
                patterns.append(text[start:start + pattern_len])
            return text, patterns, False

        return "", [], False

    def _random_string(self, length: int) -> str:
        """Generate random string of given length."""
        chars = string.ascii_lowercase + ' '
        return ''.join(self.rng.choice(list(chars), length))

    def _benchmark_algorithm(
        self,
        algo_name: str,
        text: str,
        patterns: List[str],
        runs: int = 3
    ) -> float:
        """Benchmark an algorithm and return average time."""
        times = []

        for _ in range(runs):
            start = time.perf_counter()

            if algo_name == 'naive_string_search':
                for pattern in patterns:
                    naive_string_search(text, pattern)
            elif algo_name == 'trie_search':
                trie_search(text, patterns)

            end = time.perf_counter()
            times.append(end - start)

        return np.median(times)

    def _compute_theoretical_scores(
        self,
        features: Dict[str, float],
        valid_algorithms: List[str],
        gen_type: str
    ) -> Dict[str, float]:
        """Compute theoretical scores for algorithms."""
        scores = {}

        for algo in valid_algorithms:
            score = 0.5  # Base score

            if algo in self.PRIORS:
                priors = self.PRIORS[algo]

                # Single vs multiple patterns
                if features['is_multiple_patterns'] < 0.5:
                    score += priors.get('single_pattern', 0)
                else:
                    score += priors.get('multiple_patterns', 0)

                # Short text
                if features['text_length_log'] < 0.3:
                    score += priors.get('short_text', 0)

                # Common prefix
                if features['common_prefix_ratio'] > 0.3:
                    score += priors.get('common_prefix', 0)

            scores[algo] = max(0.0, min(1.0, score))

        return scores

    def _select_best_algorithm(
        self,
        timings: Dict[str, float],
        theoretical_scores: Dict[str, float],
        valid_algorithms: List[str]
    ) -> str:
        """Select best algorithm using hybrid scoring."""
        if not valid_algorithms:
            return 'naive_string_search'  # Fallback

        if len(valid_algorithms) == 1:
            return valid_algorithms[0]

        # Normalize timings (lower is better)
        max_time = max(timings.values()) if timings else 1.0
        min_time = min(timings.values()) if timings else 0.0
        time_range = max_time - min_time if max_time > min_time else 1.0

        empirical_scores = {}
        for algo in valid_algorithms:
            if algo in timings:
                normalized_time = (timings[algo] - min_time) / time_range
                empirical_scores[algo] = 1.0 - normalized_time  # Higher is better
            else:
                empirical_scores[algo] = 0.5

        # Combine scores
        hybrid_scores = {}
        for algo in valid_algorithms:
            emp = empirical_scores.get(algo, 0.5)
            theo = theoretical_scores.get(algo, 0.5)
            hybrid_scores[algo] = (
                (1 - self.THEORETICAL_WEIGHT) * emp +
                self.THEORETICAL_WEIGHT * theo
            )

        return max(hybrid_scores, key=hybrid_scores.get)

    def to_training_format(
        self,
        dataset: List[StringSearchInstance]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert dataset to ML training format.

        Args:
            dataset: List of StringSearchInstance objects.

        Returns:
            Tuple of (X, y) numpy arrays.
        """
        X = np.array([d.feature_vector for d in dataset])
        y = np.array([d.best_algorithm for d in dataset])
        return X, y
