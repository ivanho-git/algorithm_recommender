"""
Dataset Generation for Tree Search Algorithm Selection
=======================================================

This module generates training datasets for the ML-based tree search
algorithm recommender. It creates trees with controlled balance,
benchmarks algorithms, and labels instances using correctness-aware
hybrid scoring.

Labeling Strategy:
1. Correctness Filter: Only benchmark valid algorithms
2. Empirical: Measure actual search performance
3. Theoretical: Apply domain knowledge priors
4. Hybrid: Combine for final label

Research Notes:
- Constraint violations are NEVER labeled
- Balance factor determines algorithm validity
- Seeds ensure reproducibility

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import random
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time

from .algorithms import BST, AVLTree, bst_search, balanced_tree_search
from .features import TreeSearchFeatureExtractor
from .constraints import get_valid_tree_algorithms, is_algorithm_valid


@dataclass
class TreeSearchInstance:
    """
    Represents a single training instance for tree search recommender.

    Attributes:
        keys: Keys inserted into the tree.
        tree_type: Type of tree structure.
        features: Extracted feature dictionary.
        feature_vector: Ordered feature values for ML.
        timings: Dictionary of algorithm -> average comparisons.
        valid_algorithms: List of valid algorithms.
        best_algorithm: The recommended algorithm label.
        generation_type: How the tree was generated.
    """
    keys: List[int]
    tree_type: str
    features: Dict[str, float]
    feature_vector: List[float]
    timings: Dict[str, float]
    valid_algorithms: List[str]
    best_algorithm: str
    generation_type: str


class TreeSearchDatasetGenerator:
    """
    Generates training datasets for tree search algorithm recommendation.

    This class creates trees with various balance characteristics,
    respects correctness constraints, benchmarks algorithms, and
    produces labeled training data.

    Generation Strategies:
    - random_balanced: Random order that tends toward balance
    - sorted_insert: Sorted insertion (creates skewed tree)
    - reverse_sorted: Reverse sorted insertion
    - alternating: Alternating high/low insertions
    - avl_tree: Guaranteed balanced via AVL
    - random_unbalanced: Random with deliberate imbalance

    Usage:
        generator = TreeSearchDatasetGenerator(seed=42)
        dataset = generator.generate_dataset(num_instances=400)
        X, y = generator.to_training_format(dataset)
    """

    # Theoretical prior weights
    THEORETICAL_WEIGHT = 0.25

    # Prior adjustments
    PRIORS = {
        'bst_search': {
            'unbalanced': 0.3,      # Default choice for unbalanced
            'balanced': -0.1,       # Slight penalty when balanced (prefer guaranteed)
        },
        'balanced_tree_search': {
            'balanced': 0.4,        # Strong boost for balanced trees
            'unbalanced': -1.0,     # Invalid anyway
        },
    }

    # Generation type distributions
    GENERATION_CONFIGS = [
        ('random_balanced', 0.25),
        ('sorted_insert', 0.15),
        ('reverse_sorted', 0.10),
        ('alternating', 0.15),
        ('avl_tree', 0.25),
        ('random_unbalanced', 0.10),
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

        self.feature_extractor = TreeSearchFeatureExtractor()
        self.constraint_violations = 0

    def generate_dataset(
        self,
        num_instances: int = 400,
        verbose: bool = True
    ) -> List[TreeSearchInstance]:
        """
        Generate a complete labeled dataset for training.

        Args:
            num_instances: Number of training instances.
            verbose: Whether to print progress.

        Returns:
            List of TreeSearchInstance objects.
        """
        if verbose:
            print(f"Generating {num_instances} tree search instances...")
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

    def _generate_instance(self, gen_type: str) -> Optional[TreeSearchInstance]:
        """Generate a single instance of the specified type."""
        # Generate tree
        size = int(self.rng.integers(20, 500))
        keys, tree, tree_type = self._generate_tree(gen_type, size)

        if tree is None or not keys:
            return None

        # Extract features
        features = self.feature_extractor.extract(tree, keys)
        feature_vector = self.feature_extractor.to_vector(features)

        # Get valid algorithms (STRICT correctness)
        balance_factor = features['balance_factor']
        valid_algorithms = get_valid_tree_algorithms(balance_factor)

        # Benchmark only valid algorithms
        timings = {}
        for algo_name in valid_algorithms:
            timing = self._benchmark_algorithm(algo_name, tree, keys)
            timings[algo_name] = timing

        # Compute theoretical scores
        theoretical_scores = self._compute_theoretical_scores(
            features, valid_algorithms
        )

        # Determine best algorithm
        best_algorithm = self._select_best_algorithm(
            timings, theoretical_scores, valid_algorithms
        )

        # Verify no constraint violation
        if not is_algorithm_valid(best_algorithm, balance_factor):
            self.constraint_violations += 1
            return None

        return TreeSearchInstance(
            keys=keys,
            tree_type=tree_type,
            features=features,
            feature_vector=feature_vector,
            timings=timings,
            valid_algorithms=valid_algorithms,
            best_algorithm=best_algorithm,
            generation_type=gen_type,
        )

    def _generate_tree(
        self,
        gen_type: str,
        size: int
    ) -> Tuple[List[int], Optional[BST], str]:
        """Generate a tree based on generation type."""
        keys = list(range(1, size + 1))

        if gen_type == 'random_balanced':
            # Shuffle for random insertion order (tends toward balance)
            self.rng.shuffle(keys)
            tree = BST()
            for k in keys:
                tree.insert(k)
            return list(keys), tree, 'bst'

        elif gen_type == 'sorted_insert':
            # Sorted insertion creates right-skewed tree
            tree = BST()
            for k in keys:
                tree.insert(k)
            return keys, tree, 'bst_skewed'

        elif gen_type == 'reverse_sorted':
            # Reverse creates left-skewed tree
            keys = list(reversed(keys))
            tree = BST()
            for k in keys:
                tree.insert(k)
            return keys, tree, 'bst_skewed'

        elif gen_type == 'alternating':
            # Alternating insertion for moderate balance
            shuffled = []
            left, right = 0, size - 1
            while left <= right:
                if left == right:
                    shuffled.append(keys[left])
                else:
                    shuffled.append(keys[left])
                    shuffled.append(keys[right])
                left += 1
                right -= 1

            tree = BST()
            for k in shuffled:
                tree.insert(k)
            return shuffled, tree, 'bst'

        elif gen_type == 'avl_tree':
            # Use AVL for guaranteed balance
            self.rng.shuffle(keys)
            tree = AVLTree()
            for k in keys:
                tree.insert(k)
            return list(keys), tree, 'avl'

        elif gen_type == 'random_unbalanced':
            # Start with sorted, then random insertions
            sorted_portion = keys[:size // 2]
            random_portion = keys[size // 2:]
            self.rng.shuffle(random_portion)

            tree = BST()
            for k in sorted_portion:
                tree.insert(k)
            for k in random_portion:
                tree.insert(k)

            return sorted_portion + list(random_portion), tree, 'bst_unbalanced'

        return [], None, ''

    def _benchmark_algorithm(
        self,
        algo_name: str,
        tree,
        keys: List[int],
        num_searches: int = 20
    ) -> float:
        """Benchmark an algorithm and return average comparisons."""
        search_keys = list(self.rng.choice(keys, min(num_searches, len(keys)), replace=False))
        # Also add some keys that don't exist
        search_keys.extend([max(keys) + i for i in range(1, min(5, num_searches // 4 + 1))])

        total_comparisons = 0

        for key in search_keys:
            if algo_name == 'bst_search':
                _, comps = bst_search(tree, key)
            elif algo_name == 'balanced_tree_search':
                _, comps = balanced_tree_search(tree, key)
            else:
                comps = 0
            total_comparisons += comps

        return total_comparisons / len(search_keys) if search_keys else 0

    def _compute_theoretical_scores(
        self,
        features: Dict[str, float],
        valid_algorithms: List[str]
    ) -> Dict[str, float]:
        """Compute theoretical scores for algorithms."""
        scores = {}
        is_balanced = features['is_balanced'] > 0.5

        for algo in valid_algorithms:
            score = 0.5  # Base score

            if algo in self.PRIORS:
                priors = self.PRIORS[algo]
                if is_balanced:
                    score += priors.get('balanced', 0)
                else:
                    score += priors.get('unbalanced', 0)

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
            return 'bst_search'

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
                empirical_scores[algo] = 1.0 - normalized_time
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
        dataset: List[TreeSearchInstance]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert dataset to ML training format."""
        X = np.array([d.feature_vector for d in dataset])
        y = np.array([d.best_algorithm for d in dataset])
        return X, y
