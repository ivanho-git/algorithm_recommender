"""
Training Script for Sorting Algorithm Recommender
==================================================

This script implements the complete offline training pipeline for the
sorting algorithm selector. It generates synthetic datasets, extracts
features, computes labels using hybrid scoring, trains a RandomForest
classifier, and saves the model to disk.

Research Design:
- Self-generated synthetic datasets with diverse array characteristics
- Automatic feature extraction (no user-provided features)
- Hybrid labeling: empirical runtime + theoretical priors
- Strict separation between training and inference

Usage:
    python -m sorting.train [--num_instances 1000] [--seed 42]

Output:
    models/sorting_model.pkl
    models/sorting_algo_encoder.pkl

Author: Algorithm Recommender Research Team
Version: 2.0.0
"""

import os
import sys
import argparse
import time
from typing import List, Dict, Tuple, Optional
from collections import Counter

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sorting.algorithms import SORTING_ALGORITHMS
from sorting.features import SortingFeatureExtractor


# ============================================================================
# CONFIGURATION
# ============================================================================

# Theoretical prior weights to avoid dominance bias
THEORETICAL_WEIGHT = 0.30  # 30% theoretical, 70% empirical

# Priors based on algorithmic theory
THEORETICAL_PRIORS = {
    'insertion_sort': {
        'size_small': 0.35,
        'is_nearly_sorted': 0.45,
        'size_large': -0.50,
        'size_medium': -0.20,
    },
    'selection_sort': {
        'size_small': 0.25,
        'size_large': -0.60,
        'size_medium': -0.35,
    },
    'merge_sort': {
        'size_large': 0.35,
        'size_medium': 0.15,
        'size_small': -0.25,
        'is_nearly_sorted': -0.10,
    },
    'quick_sort': {
        'has_many_duplicates': -0.30,
        'size_medium': 0.20,
        'size_large': 0.25,
        'is_reverse_sorted': -0.15,
    },
    'heap_sort': {
        'is_nearly_sorted': -0.30,
        'size_small': -0.25,
        'size_large': 0.25,
        'size_medium': 0.10,
    }
}

# Array generation configurations
ARRAY_CONFIGS = [
    ('random_uniform', 0.20),
    ('random_normal', 0.15),
    ('nearly_sorted', 0.20),
    ('reverse_sorted', 0.10),
    ('many_duplicates', 0.15),
    ('few_unique', 0.05),
    ('already_sorted', 0.10),
    ('sawtooth', 0.05),
]


# ============================================================================
# SYNTHETIC DATA GENERATION
# ============================================================================

def generate_array(gen_type: str, size: int, rng: np.random.Generator) -> List[float]:
    """
    Generate a synthetic array with specific characteristics.

    Args:
        gen_type: Type of array to generate.
        size: Number of elements.
        rng: NumPy random generator for reproducibility.

    Returns:
        Generated array as list of floats.
    """
    if gen_type == 'random_uniform':
        return list(rng.uniform(0, 10000, size))

    elif gen_type == 'random_normal':
        return list(rng.normal(5000, 1500, size))

    elif gen_type == 'nearly_sorted':
        arr = list(range(size))
        # Swap ~5% of elements
        num_swaps = max(1, size // 20)
        for _ in range(num_swaps):
            i, j = rng.choice(size, 2, replace=False)
            arr[i], arr[j] = arr[j], arr[i]
        return [float(x) for x in arr]

    elif gen_type == 'reverse_sorted':
        return [float(x) for x in range(size, 0, -1)]

    elif gen_type == 'many_duplicates':
        num_unique = max(2, size // 10)
        unique_vals = list(rng.uniform(0, 10000, num_unique))
        return [float(rng.choice(unique_vals)) for _ in range(size)]

    elif gen_type == 'few_unique':
        num_unique = rng.integers(3, 6)
        unique_vals = list(rng.uniform(0, 10000, num_unique))
        return [float(rng.choice(unique_vals)) for _ in range(size)]

    elif gen_type == 'already_sorted':
        return [float(x) for x in range(size)]

    elif gen_type == 'sawtooth':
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


def benchmark_algorithms(arr: List[float], num_runs: int = 3) -> Dict[str, float]:
    """
    Benchmark all sorting algorithms on the given array.

    Args:
        arr: Input array.
        num_runs: Number of runs per algorithm.

    Returns:
        Dictionary mapping algorithm name to average execution time.
    """
    timings = {}

    for name, algorithm in SORTING_ALGORITHMS.items():
        times = []
        for _ in range(num_runs):
            arr_copy = arr.copy()
            start = time.perf_counter()
            algorithm(arr_copy)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        timings[name] = sum(times) / len(times)

    return timings


def compute_theoretical_score(features: Dict[str, float], algorithm: str) -> float:
    """
    Compute theoretical suitability score for an algorithm.

    Args:
        features: Extracted features.
        algorithm: Algorithm name.

    Returns:
        Score in [0, 1] range.
    """
    score = 0.5  # Base score

    if algorithm in THEORETICAL_PRIORS:
        for feature_name, adjustment in THEORETICAL_PRIORS[algorithm].items():
            if feature_name in features:
                score += adjustment * features[feature_name]

    return max(0.0, min(1.0, score))


def select_best_algorithm(
    timings: Dict[str, float],
    features: Dict[str, float]
) -> str:
    """
    Select best algorithm using hybrid empirical + theoretical scoring.

    This prevents dominance bias where one algorithm (e.g., QuickSort)
    always wins empirically.

    Args:
        timings: Empirical timing results.
        features: Extracted features.

    Returns:
        Name of the best algorithm.
    """
    # Normalize timings (lower is better -> invert)
    min_time = min(timings.values())
    max_time = max(timings.values())

    if max_time - min_time > 0:
        normalized_timings = {
            name: 1.0 - (t - min_time) / (max_time - min_time)
            for name, t in timings.items()
        }
    else:
        normalized_timings = {name: 1.0 for name in timings}

    # Compute hybrid scores
    hybrid_scores = {}
    for name in SORTING_ALGORITHMS.keys():
        empirical = normalized_timings[name]
        theoretical = compute_theoretical_score(features, name)

        hybrid_scores[name] = (
            (1 - THEORETICAL_WEIGHT) * empirical +
            THEORETICAL_WEIGHT * theoretical
        )

    return max(hybrid_scores, key=hybrid_scores.get)


# ============================================================================
# DATASET GENERATION
# ============================================================================

def generate_training_dataset(
    num_instances: int,
    size_range: Tuple[int, int],
    seed: int,
    benchmark_runs: int = 3,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Generate complete training dataset with features and labels.

    Args:
        num_instances: Total number of training instances.
        size_range: (min_size, max_size) for arrays.
        seed: Random seed.
        benchmark_runs: Runs per algorithm for timing.
        verbose: Print progress.

    Returns:
        Tuple of (X_features, y_labels, feature_names).
    """
    rng = np.random.default_rng(seed)
    feature_extractor = SortingFeatureExtractor()

    X_list = []
    y_list = []

    # Distribute instances across array types
    type_counts = {}
    remaining = num_instances
    for i, (gen_type, proportion) in enumerate(ARRAY_CONFIGS):
        if i == len(ARRAY_CONFIGS) - 1:
            count = remaining
        else:
            count = int(num_instances * proportion)
        type_counts[gen_type] = count
        remaining -= count

    instance_idx = 0

    for gen_type, count in type_counts.items():
        if verbose:
            print(f"  Generating {count} {gen_type} instances...")

        for i in range(count):
            # Random size within range
            size = rng.integers(size_range[0], size_range[1] + 1)

            # Generate array
            arr = generate_array(gen_type, size, rng)

            # Extract features
            features = feature_extractor.extract(arr)
            feature_vector = feature_extractor.to_vector(features)

            # Benchmark and label
            timings = benchmark_algorithms(arr, benchmark_runs)
            best_algo = select_best_algorithm(timings, features)

            X_list.append(feature_vector)
            y_list.append(best_algo)

            instance_idx += 1
            if verbose and instance_idx % 100 == 0:
                print(f"    Processed {instance_idx}/{num_instances}")

    X = np.array(X_list)
    y = np.array(y_list)
    feature_names = feature_extractor.get_feature_names()

    return X, y, feature_names


# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_model(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    test_size: float = 0.2,
    seed: int = 42,
    verbose: bool = True
) -> Tuple[RandomForestClassifier, LabelEncoder, Dict]:
    """
    Train RandomForest classifier with cross-validation.

    Args:
        X: Feature matrix.
        y: Labels (algorithm names).
        feature_names: Names of features.
        test_size: Fraction for test set.
        seed: Random seed.
        verbose: Print progress.

    Returns:
        Tuple of (trained_model, label_encoder, metrics_dict).
    """
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    if verbose:
        print(f"\n  Label distribution:")
        for label, count in Counter(y).items():
            print(f"    {label}: {count} ({100*count/len(y):.1f}%)")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=seed, stratify=y_encoded
    )

    if verbose:
        print(f"\n  Training set: {len(X_train)} instances")
        print(f"  Test set: {len(X_test)} instances")

    # Train model
    if verbose:
        print("\n  Training RandomForest classifier...")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
        class_weight='balanced'
    )

    model.fit(X_train, y_train)

    # Cross-validation
    if verbose:
        print("  Performing 5-fold cross-validation...")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(model, X, y_encoded, cv=cv, scoring='accuracy')

    # Test evaluation
    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)

    # Metrics
    metrics = {
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'cv_scores': cv_scores.tolist(),
        'test_accuracy': test_accuracy,
        'num_train': len(X_train),
        'num_test': len(X_test),
    }

    if verbose:
        print(f"\n  Cross-validation accuracy: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
        print(f"  Test accuracy: {metrics['test_accuracy']:.4f}")

        # Get unique classes in test set for classification report
        unique_test_classes = np.unique(np.concatenate([y_test, y_pred]))
        test_class_names = [label_encoder.classes_[i] for i in unique_test_classes]

        print("\n  Classification Report:")
        print(classification_report(
            y_test, y_pred,
            labels=unique_test_classes,
            target_names=test_class_names,
            zero_division=0
        ))

        print("  Feature Importance (top 10):")
        importances = model.feature_importances_
        sorted_idx = np.argsort(importances)[::-1]
        for idx in sorted_idx[:10]:
            print(f"    {feature_names[idx]}: {importances[idx]:.4f}")

    return model, label_encoder, metrics


# ============================================================================
# MODEL PERSISTENCE
# ============================================================================

def save_models(
    model: RandomForestClassifier,
    label_encoder: LabelEncoder,
    feature_names: List[str],
    output_dir: str,
    verbose: bool = True
):
    """
    Save trained model and encoder to disk using joblib.

    Args:
        model: Trained classifier.
        label_encoder: Fitted label encoder.
        feature_names: Feature names for validation.
        output_dir: Directory to save models.
        verbose: Print progress.
    """
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, 'sorting_model.pkl')
    encoder_path = os.path.join(output_dir, 'sorting_algo_encoder.pkl')

    # Save model with metadata
    model_data = {
        'model': model,
        'feature_names': feature_names,
        'version': '2.0.0',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    joblib.dump(model_data, model_path)

    # Save encoder separately
    encoder_data = {
        'encoder': label_encoder,
        'classes': label_encoder.classes_.tolist(),
    }
    joblib.dump(encoder_data, encoder_path)

    if verbose:
        print(f"\n  Model saved to: {model_path}")
        print(f"  Encoder saved to: {encoder_path}")


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def train_sorting_model(
    num_instances: int = 1000,
    size_range: Tuple[int, int] = (10, 3000),
    seed: int = 42,
    output_dir: str = None,
    verbose: bool = True
) -> Dict:
    """
    Complete training pipeline for sorting algorithm recommender.

    Args:
        num_instances: Number of training instances.
        size_range: Array size range.
        seed: Random seed.
        output_dir: Directory for saved models.
        verbose: Print progress.

    Returns:
        Dictionary with training metrics.
    """
    if output_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(os.path.dirname(script_dir), 'models')

    if verbose:
        print("=" * 70)
        print("SORTING ALGORITHM RECOMMENDER - TRAINING PIPELINE")
        print("=" * 70)
        print(f"\nConfiguration:")
        print(f"  Instances: {num_instances}")
        print(f"  Size range: {size_range}")
        print(f"  Random seed: {seed}")
        print(f"  Output directory: {output_dir}")

    # Step 1: Generate dataset
    if verbose:
        print("\n" + "-" * 70)
        print("STEP 1: GENERATING SYNTHETIC DATASET")
        print("-" * 70)

    start_time = time.time()
    X, y, feature_names = generate_training_dataset(
        num_instances=num_instances,
        size_range=size_range,
        seed=seed,
        benchmark_runs=3,
        verbose=verbose
    )
    dataset_time = time.time() - start_time

    if verbose:
        print(f"\n  Dataset generated in {dataset_time:.1f} seconds")
        print(f"  Feature matrix shape: {X.shape}")

    # Step 2: Train model
    if verbose:
        print("\n" + "-" * 70)
        print("STEP 2: TRAINING MODEL")
        print("-" * 70)

    start_time = time.time()
    model, label_encoder, metrics = train_model(
        X, y, feature_names,
        test_size=0.2,
        seed=seed,
        verbose=verbose
    )
    train_time = time.time() - start_time

    if verbose:
        print(f"\n  Training completed in {train_time:.1f} seconds")

    # Step 3: Save models
    if verbose:
        print("\n" + "-" * 70)
        print("STEP 3: SAVING MODELS")
        print("-" * 70)

    save_models(model, label_encoder, feature_names, output_dir, verbose)

    # Summary
    if verbose:
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"\nFinal Metrics:")
        print(f"  CV Accuracy: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
        print(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")
        print(f"\nSaved Files:")
        print(f"  {os.path.join(output_dir, 'sorting_model.pkl')}")
        print(f"  {os.path.join(output_dir, 'sorting_algo_encoder.pkl')}")

    metrics['dataset_time'] = dataset_time
    metrics['train_time'] = train_time

    return metrics


# ============================================================================
# CLI ENTRY POINT
# ============================================================================

def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Train Sorting Algorithm Recommender"
    )
    parser.add_argument(
        '--num_instances', type=int, default=1000,
        help='Number of training instances (default: 1000)'
    )
    parser.add_argument(
        '--min_size', type=int, default=10,
        help='Minimum array size (default: 10)'
    )
    parser.add_argument(
        '--max_size', type=int, default=3000,
        help='Maximum array size (default: 3000)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Output directory for models'
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress verbose output'
    )

    args = parser.parse_args()

    train_sorting_model(
        num_instances=args.num_instances,
        size_range=(args.min_size, args.max_size),
        seed=args.seed,
        output_dir=args.output,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
