"""
Dataset Generation for Sorting Algorithm Selection
===================================================

This module generates training datasets for the ML-based sorting algorithm
recommender. It creates diverse arrays, benchmarks all algorithms, and
labels instances using a hybrid empirical + theoretical approach.

Labeling Strategy:
1. Empirical: Benchmark all algorithms and measure actual runtime
2. Theoretical: Apply domain knowledge priors to adjust scores
3. Hybrid: Combine empirical evidence with theoretical guidance

Research Notes:
- Dataset diversity is crucial for generalization
- Theoretical priors prevent dominance bias (e.g., QuickSort always winning)
- We generate arrays with specific characteristics to cover the feature space

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import random
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time
import copy

from .algorithms import SORTING_ALGORITHMS, ALGORITHM_PROPERTIES
from .features import SortingFeatureExtractor


@dataclass
class DatasetInstance:
    """
    Represents a single training instance for the sorting recommender.

    Attributes:
        array: The raw input array.
        features: Extracted feature dictionary.
        feature_vector: Ordered feature values for ML.
        timings: Dictionary of algorithm -> execution time.
        theoretical_scores: Dictionary of algorithm -> theoretical score.
        best_algorithm: The recommended algorithm label.
        generation_type: How the array was generated.
    """
    array: List[float]
    features: Dict[str, float]
    feature_vector: List[float]
    timings: Dict[str, float]
    theoretical_scores: Dict[str, float]
    best_algorithm: str
    generation_type: str


class SortingDatasetGenerator:
    """
    Generates training datasets for sorting algorithm recommendation.

    This class creates diverse arrays with various characteristics,
    benchmarks sorting algorithms, applies theoretical priors, and
    produces labeled training data.

    Generation Strategies:
    - random_uniform: Uniformly distributed random values
    - random_normal: Normally distributed random values
    - nearly_sorted: Random with small perturbations
    - reverse_sorted: Descending order arrays
    - many_duplicates: Arrays with high duplicate ratio
    - few_unique: Very limited unique values
    - sorted: Already sorted arrays
    - sawtooth: Alternating ascending/descending patterns

    Usage:
        generator = SortingDatasetGenerator(seed=42)
        dataset = generator.generate_dataset(num_instances=1000)
        X, y = generator.to_training_format(dataset)
    """

    # Theoretical prior weights (how much to penalize/boost algorithms)
    THEORETICAL_WEIGHT = 0.3  # Weight of theoretical vs empirical score

    # Prior adjustments based on array characteristics
    PRIORS = {
        'insertion_sort': {
            'size_small': 0.3,      # Boost for small arrays
            'is_nearly_sorted': 0.4, # Strong boost for nearly sorted
            'size_large': -0.5,      # Penalize for large arrays
        },
        'selection_sort': {
            'size_small': 0.2,       # Slight boost for small arrays
            'size_large': -0.6,      # Strong penalty for large arrays
            'size_medium': -0.3,     # Penalty for medium arrays
        },
        'merge_sort': {
            'size_large': 0.3,       # Boost for large arrays
            'size_small': -0.2,      # Slight penalty for small
            'is_nearly_sorted': -0.1, # Slight penalty (doesn't exploit sortedness)
        },
        'quick_sort': {
            'has_many_duplicates': -0.3,  # Penalty for many duplicates
            'size_medium': 0.2,            # Boost for medium size
            'size_large': 0.2,             # Boost for large size
        },
        'heap_sort': {
            'is_nearly_sorted': -0.3,  # Doesn't benefit from sortedness
            'size_small': -0.2,         # Overhead for small arrays
            'size_large': 0.2,          # Guaranteed O(n log n)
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

        self.feature_extractor = SortingFeatureExtractor()
        self.algorithms = SORTING_ALGORITHMS

    def generate_dataset(
        self,
        num_instances: int = 1000,
        size_range: Tuple[int, int] = (10, 5000),
        benchmark_runs: int = 3,
        verbose: bool = True
    ) -> List[DatasetInstance]:
        """
        Generate a complete labeled dataset for training.

        Args:
            num_instances: Number of training instances to generate.
            size_range: (min_size, max_size) for arrays.
            benchmark_runs: Number of runs per algorithm for timing.
            verbose: Whether to print progress.

        Returns:
            List of DatasetInstance objects.

        Example:
            >>> generator = SortingDatasetGenerator(seed=42)
            >>> dataset = generator.generate_dataset(num_instances=500)
            >>> print(f"Generated {len(dataset)} instances")
            Generated 500 instances
        """
        dataset = []
        generation_types = [
            'random_uniform',
            'random_normal',
            'nearly_sorted',
            'reverse_sorted',
            'many_duplicates',
            'few_unique',
            'sorted',
            'sawtooth'
        ]

        instances_per_type = num_instances // len(generation_types)
        extra = num_instances % len(generation_types)

        for gen_type in generation_types:
            count = instances_per_type + (1 if extra > 0 else 0)
            extra -= 1

            if verbose:
                print(f"Generating {count} {gen_type} instances...")

            for i in range(count):
                # Vary sizes within range
                size = random.randint(size_range[0], size_range[1])

                # Generate array of specific type
                arr = self._generate_array(gen_type, size)

                # Create instance
                instance = self._create_instance(arr, gen_type, benchmark_runs)
                dataset.append(instance)

                if verbose and (i + 1) % 50 == 0:
                    print(f"  Processed {i + 1}/{count}")

        if verbose:
            print(f"Dataset generation complete: {len(dataset)} instances")
            self._print_label_distribution(dataset)

        return dataset

    def _generate_array(self, gen_type: str, size: int) -> List[float]:
        """
        Generate an array with specified characteristics.

        Args:
            gen_type: Type of array to generate.
            size: Number of elements.

        Returns:
            Generated array.
        """
        if gen_type == 'random_uniform':
            return [random.uniform(0, 10000) for _ in range(size)]

        elif gen_type == 'random_normal':
            return list(np.random.normal(5000, 1000, size))

        elif gen_type == 'nearly_sorted':
            arr = list(range(size))
            # Swap a small percentage of elements
            num_swaps = max(1, size // 20)
            for _ in range(num_swaps):
                i, j = random.sample(range(size), 2)
                arr[i], arr[j] = arr[j], arr[i]
            return [float(x) for x in arr]

        elif gen_type == 'reverse_sorted':
            return [float(x) for x in range(size, 0, -1)]

        elif gen_type == 'many_duplicates':
            # Only use a few unique values
            num_unique = max(2, size // 10)
            unique_values = [random.uniform(0, 10000) for _ in range(num_unique)]
            return [random.choice(unique_values) for _ in range(size)]

        elif gen_type == 'few_unique':
            # Even fewer unique values (3-5)
            num_unique = random.randint(3, 5)
            unique_values = [random.uniform(0, 10000) for _ in range(num_unique)]
            return [random.choice(unique_values) for _ in range(size)]

        elif gen_type == 'sorted':
            return [float(x) for x in range(size)]

        elif gen_type == 'sawtooth':
            # Alternating ascending and descending runs
            arr = []
            run_length = max(5, size // 10)
            ascending = True
            i = 0
            while len(arr) < size:
                run = list(range(i, i + run_length))
                if not ascending:
                    run = run[::-1]
                arr.extend(run[:size - len(arr)])
                ascending = not ascending
                i += run_length
            return [float(x) for x in arr]

        else:
            raise ValueError(f"Unknown generation type: {gen_type}")

    def _create_instance(
        self,
        arr: List[float],
        gen_type: str,
        benchmark_runs: int
    ) -> DatasetInstance:
        """
        Create a complete training instance from an array.

        Args:
            arr: The input array.
            gen_type: How the array was generated.
            benchmark_runs: Number of benchmark runs.

        Returns:
            Complete DatasetInstance with all fields populated.
        """
        # Extract features
        features = self.feature_extractor.extract(arr)
        feature_vector = self.feature_extractor.to_vector(features)

        # Benchmark all algorithms
        timings = self._benchmark_algorithms(arr, benchmark_runs)

        # Compute theoretical scores
        theoretical_scores = self._compute_theoretical_scores(features)

        # Determine best algorithm using hybrid scoring
        best_algorithm = self._select_best_algorithm(timings, theoretical_scores)

        return DatasetInstance(
            array=arr,
            features=features,
            feature_vector=feature_vector,
            timings=timings,
            theoretical_scores=theoretical_scores,
            best_algorithm=best_algorithm,
            generation_type=gen_type
        )

    def _benchmark_algorithms(
        self,
        arr: List[float],
        num_runs: int
    ) -> Dict[str, float]:
        """
        Benchmark all sorting algorithms on the given array.

        Args:
            arr: Input array to sort.
            num_runs: Number of runs to average.

        Returns:
            Dictionary of algorithm name -> average time in seconds.
        """
        timings = {}

        for name, algorithm in self.algorithms.items():
            times = []
            for _ in range(num_runs):
                arr_copy = copy.copy(arr)
                start = time.perf_counter()
                algorithm(arr_copy)
                elapsed = time.perf_counter() - start
                times.append(elapsed)
            timings[name] = sum(times) / len(times)

        return timings

    def _compute_theoretical_scores(
        self,
        features: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Compute theoretical suitability scores based on domain knowledge.

        Higher scores indicate better theoretical fit for the input.

        Args:
            features: Extracted features of the array.

        Returns:
            Dictionary of algorithm name -> theoretical score.
        """
        scores = {}

        for algo_name in self.algorithms.keys():
            score = 0.5  # Base score

            if algo_name in self.PRIORS:
                for feature_name, adjustment in self.PRIORS[algo_name].items():
                    if feature_name in features:
                        score += adjustment * features[feature_name]

            # Clamp to [0, 1]
            scores[algo_name] = max(0.0, min(1.0, score))

        return scores

    def _select_best_algorithm(
        self,
        timings: Dict[str, float],
        theoretical_scores: Dict[str, float]
    ) -> str:
        """
        Select the best algorithm using hybrid empirical + theoretical scoring.

        The hybrid approach combines actual measured performance with
        theoretical priors to avoid dominance bias and encourage
        algorithm diversity in the training data.

        Args:
            timings: Empirical timing results.
            theoretical_scores: Theoretical suitability scores.

        Returns:
            Name of the selected algorithm.
        """
        # Normalize timings to [0, 1] where lower is better
        min_time = min(timings.values())
        max_time = max(timings.values())

        if max_time - min_time > 0:
            normalized_timings = {
                name: 1 - (time - min_time) / (max_time - min_time)
                for name, time in timings.items()
            }
        else:
            # All times equal
            normalized_timings = {name: 1.0 for name in timings.keys()}

        # Compute hybrid scores
        hybrid_scores = {}
        for name in self.algorithms.keys():
            empirical = normalized_timings[name]
            theoretical = theoretical_scores[name]
            hybrid_scores[name] = (
                (1 - self.THEORETICAL_WEIGHT) * empirical +
                self.THEORETICAL_WEIGHT * theoretical
            )

        # Select algorithm with highest hybrid score
        return max(hybrid_scores, key=hybrid_scores.get)

    def to_training_format(
        self,
        dataset: List[DatasetInstance]
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Convert dataset to numpy arrays for ML training.

        Args:
            dataset: List of DatasetInstance objects.

        Returns:
            Tuple of (X features, y labels, algorithm names).
        """
        X = np.array([inst.feature_vector for inst in dataset])

        # Get unique algorithm names
        algo_names = list(self.algorithms.keys())
        y = np.array([algo_names.index(inst.best_algorithm) for inst in dataset])

        return X, y, algo_names

    def _print_label_distribution(self, dataset: List[DatasetInstance]):
        """Print the distribution of labels in the dataset."""
        from collections import Counter
        label_counts = Counter(inst.best_algorithm for inst in dataset)
        print("\nLabel distribution:")
        for algo, count in sorted(label_counts.items()):
            pct = 100 * count / len(dataset)
            print(f"  {algo}: {count} ({pct:.1f}%)")

    def save_dataset(self, dataset: List[DatasetInstance], filepath: str):
        """
        Save dataset to disk for later use.

        Args:
            dataset: The dataset to save.
            filepath: Path to save the dataset.
        """
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(dataset, f)
        print(f"Dataset saved to {filepath}")

    def load_dataset(self, filepath: str) -> List[DatasetInstance]:
        """
        Load a previously saved dataset.

        Args:
            filepath: Path to the saved dataset.

        Returns:
            The loaded dataset.
        """
        import pickle
        with open(filepath, 'rb') as f:
            dataset = pickle.load(f)
        print(f"Loaded {len(dataset)} instances from {filepath}")
        return dataset
