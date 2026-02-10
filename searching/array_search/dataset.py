"""
Dataset Generation for Array Search Algorithm Selection
========================================================

This module generates training datasets for the ML-based array search
algorithm recommender. It enforces correctness constraints during
labeling to ensure the ML model never recommends invalid algorithms.

Key Design Decisions:
1. Only benchmark VALID algorithms for each instance
2. Apply theoretical priors to guide selection
3. Generate diverse array types (sorted, unsorted, uniform, non-uniform)

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import random
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time
import copy

from .algorithms import ARRAY_SEARCH_ALGORITHMS, get_valid_algorithms
from .features import ArraySearchFeatureExtractor


@dataclass
class SearchDatasetInstance:
    """
    Represents a single training instance for the search recommender.

    Attributes:
        array: The raw input array.
        features: Extracted feature dictionary.
        feature_vector: Ordered feature values for ML.
        valid_algorithms: List of valid algorithm names.
        timings: Dictionary of valid algorithm -> execution time.
        best_algorithm: The recommended algorithm label.
        generation_type: How the array was generated.
    """
    array: List[float]
    features: Dict[str, float]
    feature_vector: List[float]
    valid_algorithms: List[str]
    timings: Dict[str, float]
    best_algorithm: str
    generation_type: str


class ArraySearchDatasetGenerator:
    """
    Generates training datasets for array search algorithm recommendation.

    This class creates arrays with various characteristics, enforces
    correctness constraints, benchmarks only valid algorithms, and
    produces properly labeled training data.

    Correctness Guarantee:
    - Labels are ONLY from the set of valid algorithms
    - Invalid algorithms are never benchmarked
    - The ML model can only learn valid patterns

    Generation Types:
    - sorted_uniform: Sorted with uniform distribution
    - sorted_nonuniform: Sorted with non-uniform distribution
    - unsorted_random: Random unsorted arrays
    - sorted_with_duplicates: Sorted with many duplicate values

    Usage:
        generator = ArraySearchDatasetGenerator(seed=42)
        dataset = generator.generate_dataset(num_instances=500)
    """

    # Theoretical prior weights
    THEORETICAL_WEIGHT = 0.25

    # Prior adjustments
    PRIORS = {
        'linear_search': {
            'size_small': 0.3,
            'size_large': -0.3,
        },
        'binary_search': {
            'size_large': 0.3,
            'size_small': -0.1,
        },
        'jump_search': {
            'size_medium': 0.2,
        },
        'exponential_search': {
            'is_uniform': 0.3,
            'size_large': 0.2,
        }
    }

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize the dataset generator.

        Args:
            seed: Random seed for reproducibility.
        """
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.feature_extractor = ArraySearchFeatureExtractor()
        self.algorithms = ARRAY_SEARCH_ALGORITHMS

    def generate_dataset(
        self,
        num_instances: int = 500,
        size_range: Tuple[int, int] = (10, 5000),
        benchmark_runs: int = 5,
        verbose: bool = True
    ) -> List[SearchDatasetInstance]:
        """
        Generate a complete labeled dataset for training.

        Args:
            num_instances: Number of training instances.
            size_range: (min_size, max_size) for arrays.
            benchmark_runs: Number of runs per algorithm.
            verbose: Whether to print progress.

        Returns:
            List of SearchDatasetInstance objects.
        """
        dataset = []
        generation_types = [
            'sorted_uniform',
            'sorted_nonuniform',
            'unsorted_random',
            'sorted_with_duplicates'
        ]

        instances_per_type = num_instances // len(generation_types)
        extra = num_instances % len(generation_types)

        for gen_type in generation_types:
            count = instances_per_type + (1 if extra > 0 else 0)
            extra -= 1

            if verbose:
                print(f"Generating {count} {gen_type} instances...")

            for i in range(count):
                size = random.randint(size_range[0], size_range[1])
                arr = self._generate_array(gen_type, size)
                instance = self._create_instance(arr, gen_type, benchmark_runs)
                dataset.append(instance)

                if verbose and (i + 1) % 50 == 0:
                    print(f"  Processed {i + 1}/{count}")

        if verbose:
            print(f"Dataset generation complete: {len(dataset)} instances")
            self._print_label_distribution(dataset)

        return dataset

    def _generate_array(self, gen_type: str, size: int) -> List[float]:
        """Generate an array with specified characteristics."""
        if gen_type == 'sorted_uniform':
            # Uniformly spaced sorted values
            return [float(i * 10) for i in range(size)]

        elif gen_type == 'sorted_nonuniform':
            # Sorted but with non-uniform gaps
            arr = []
            val = 0.0
            for _ in range(size):
                arr.append(val)
                val += random.expovariate(1.0) * 10  # Exponential gaps
            return arr

        elif gen_type == 'unsorted_random':
            return list(np.random.uniform(0, 10000, size))

        elif gen_type == 'sorted_with_duplicates':
            num_unique = max(2, size // 5)
            unique_vals = sorted([random.uniform(0, 10000) for _ in range(num_unique)])
            arr = sorted([random.choice(unique_vals) for _ in range(size)])
            return arr

        else:
            raise ValueError(f"Unknown generation type: {gen_type}")

    def _create_instance(
        self,
        arr: List[float],
        gen_type: str,
        benchmark_runs: int
    ) -> SearchDatasetInstance:
        """Create a training instance with correctness guarantees."""
        # Extract features
        features = self.feature_extractor.extract(arr)
        feature_vector = self.feature_extractor.to_vector(features)

        # Determine valid algorithms based on features
        is_sorted = features['is_sorted'] >= 0.5
        is_uniform = features['is_uniform'] >= 0.5
        valid_algorithms = get_valid_algorithms(is_sorted, is_uniform)

        # Benchmark ONLY valid algorithms
        timings = self._benchmark_algorithms(arr, valid_algorithms, benchmark_runs)

        # Select best from valid algorithms only
        theoretical_scores = self._compute_theoretical_scores(features, valid_algorithms)
        best_algorithm = self._select_best_algorithm(timings, theoretical_scores)

        return SearchDatasetInstance(
            array=arr,
            features=features,
            feature_vector=feature_vector,
            valid_algorithms=valid_algorithms,
            timings=timings,
            best_algorithm=best_algorithm,
            generation_type=gen_type
        )

    def _benchmark_algorithms(
        self,
        arr: List[float],
        valid_algorithms: List[str],
        num_runs: int
    ) -> Dict[str, float]:
        """Benchmark only the valid algorithms."""
        timings = {}

        # Pick random target values for searching
        if arr:
            targets = random.sample(arr, min(5, len(arr)))
        else:
            targets = [0]

        for name in valid_algorithms:
            algorithm = self.algorithms[name]
            times = []

            for target in targets:
                for _ in range(num_runs):
                    start = time.perf_counter()
                    algorithm(arr, target)
                    elapsed = time.perf_counter() - start
                    times.append(elapsed)

            timings[name] = sum(times) / len(times)

        return timings

    def _compute_theoretical_scores(
        self,
        features: Dict[str, float],
        valid_algorithms: List[str]
    ) -> Dict[str, float]:
        """Compute theoretical scores for valid algorithms only."""
        scores = {}

        for algo_name in valid_algorithms:
            score = 0.5

            if algo_name in self.PRIORS:
                for feature_name, adjustment in self.PRIORS[algo_name].items():
                    if feature_name in features:
                        score += adjustment * features[feature_name]

            scores[algo_name] = max(0.0, min(1.0, score))

        return scores

    def _select_best_algorithm(
        self,
        timings: Dict[str, float],
        theoretical_scores: Dict[str, float]
    ) -> str:
        """Select best algorithm using hybrid scoring."""
        if not timings:
            return 'linear_search'  # Fallback

        min_time = min(timings.values())
        max_time = max(timings.values())

        if max_time - min_time > 0:
            normalized_timings = {
                name: 1 - (t - min_time) / (max_time - min_time)
                for name, t in timings.items()
            }
        else:
            normalized_timings = {name: 1.0 for name in timings.keys()}

        hybrid_scores = {}
        for name in timings.keys():
            empirical = normalized_timings[name]
            theoretical = theoretical_scores.get(name, 0.5)
            hybrid_scores[name] = (
                (1 - self.THEORETICAL_WEIGHT) * empirical +
                self.THEORETICAL_WEIGHT * theoretical
            )

        return max(hybrid_scores, key=hybrid_scores.get)

    def to_training_format(
        self,
        dataset: List[SearchDatasetInstance]
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Convert dataset to numpy arrays for ML training."""
        X = np.array([inst.feature_vector for inst in dataset])

        algo_names = list(self.algorithms.keys())
        y = np.array([algo_names.index(inst.best_algorithm) for inst in dataset])

        return X, y, algo_names

    def _print_label_distribution(self, dataset: List[SearchDatasetInstance]):
        """Print the distribution of labels."""
        from collections import Counter
        label_counts = Counter(inst.best_algorithm for inst in dataset)
        print("\nLabel distribution:")
        for algo, count in sorted(label_counts.items()):
            pct = 100 * count / len(dataset)
            print(f"  {algo}: {count} ({pct:.1f}%)")
