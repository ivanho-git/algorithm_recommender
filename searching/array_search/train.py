"""
Training Script for Array Search Algorithm Recommender
=======================================================

This script implements the complete offline training pipeline for the
array search algorithm selector with STRICT correctness constraints.

Correctness Constraints (ENFORCED):
- Linear Search: Always valid
- Binary Search: Only if array is sorted
- Jump Search: Only if array is sorted
- Exponential Search: Only if array is sorted AND uniformly distributed

Training only benchmarks VALID algorithms per instance.
The ML model can only learn valid patterns.

Usage:
    python -m searching.array_search.train [--num_instances 500] [--seed 42]

Output:
    models/array_search_model.pkl
    models/array_search_algo_encoder.pkl

Author: Algorithm Recommender Research Team
Version: 2.0.0
"""

import os
import sys
import argparse
import time
from typing import List, Dict, Tuple
from collections import Counter

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from searching.array_search.algorithms import ARRAY_SEARCH_ALGORITHMS, get_valid_algorithms
from searching.array_search.features import ArraySearchFeatureExtractor


# ============================================================================
# CONFIGURATION
# ============================================================================

THEORETICAL_WEIGHT = 0.25

THEORETICAL_PRIORS = {
    'linear_search': {
        'size_small': 0.30,
        'size_large': -0.25,
    },
    'binary_search': {
        'size_large': 0.35,
        'size_medium': 0.20,
        'size_small': -0.15,
    },
    'jump_search': {
        'size_medium': 0.20,
        'size_large': 0.15,
    },
    'exponential_search': {
        'is_uniform': 0.35,
        'size_large': 0.25,
    }
}

# Array generation configurations
ARRAY_CONFIGS = [
    ('sorted_uniform', 0.30),
    ('sorted_nonuniform', 0.25),
    ('unsorted_random', 0.30),
    ('sorted_with_duplicates', 0.15),
]


# ============================================================================
# SYNTHETIC DATA GENERATION
# ============================================================================

def generate_array(gen_type: str, size: int, rng: np.random.Generator) -> List[float]:
    """Generate array with specific characteristics."""
    if gen_type == 'sorted_uniform':
        return [float(i * 10) for i in range(size)]

    elif gen_type == 'sorted_nonuniform':
        arr = []
        val = 0.0
        for _ in range(size):
            arr.append(val)
            val += float(rng.exponential(10.0))
        return arr

    elif gen_type == 'unsorted_random':
        return list(rng.uniform(0, 10000, size))

    elif gen_type == 'sorted_with_duplicates':
        num_unique = max(2, size // 5)
        unique_vals = sorted(list(rng.uniform(0, 10000, num_unique)))
        return sorted([float(rng.choice(unique_vals)) for _ in range(size)])

    else:
        raise ValueError(f"Unknown generation type: {gen_type}")


def benchmark_valid_algorithms(
    arr: List[float],
    valid_algorithms: List[str],
    num_runs: int = 5
) -> Dict[str, float]:
    """Benchmark only the valid algorithms (respects correctness constraints)."""
    timings = {}

    # Select random targets for search
    rng = np.random.default_rng()
    if arr:
        num_targets = min(5, len(arr))
        target_indices = rng.choice(len(arr), num_targets, replace=False)
        targets = [arr[i] for i in target_indices]
    else:
        targets = [0]

    for name in valid_algorithms:
        algorithm = ARRAY_SEARCH_ALGORITHMS[name]
        times = []

        for target in targets:
            for _ in range(num_runs):
                start = time.perf_counter()
                algorithm(arr, target)
                elapsed = time.perf_counter() - start
                times.append(elapsed)

        timings[name] = sum(times) / len(times)

    return timings


def compute_theoretical_score(features: Dict[str, float], algorithm: str) -> float:
    """Compute theoretical suitability score."""
    score = 0.5

    if algorithm in THEORETICAL_PRIORS:
        for feature_name, adjustment in THEORETICAL_PRIORS[algorithm].items():
            if feature_name in features:
                score += adjustment * features[feature_name]

    return max(0.0, min(1.0, score))


def select_best_algorithm(
    timings: Dict[str, float],
    features: Dict[str, float]
) -> str:
    """Select best algorithm using hybrid scoring (only among valid algorithms)."""
    if not timings:
        return 'linear_search'

    min_time = min(timings.values())
    max_time = max(timings.values())

    if max_time - min_time > 0:
        normalized = {
            name: 1.0 - (t - min_time) / (max_time - min_time)
            for name, t in timings.items()
        }
    else:
        normalized = {name: 1.0 for name in timings}

    hybrid_scores = {}
    for name in timings.keys():
        empirical = normalized[name]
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
    benchmark_runs: int = 5,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate training dataset with correctness constraints."""
    rng = np.random.default_rng(seed)
    feature_extractor = ArraySearchFeatureExtractor()

    X_list = []
    y_list = []

    # Distribute instances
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
            size = rng.integers(size_range[0], size_range[1] + 1)
            arr = generate_array(gen_type, size, rng)

            # Extract features
            features = feature_extractor.extract(arr)
            feature_vector = feature_extractor.to_vector(features)

            # Determine valid algorithms (STRICT CORRECTNESS)
            is_sorted = features['is_sorted'] >= 0.5
            is_uniform = features['is_uniform'] >= 0.5
            valid_algorithms = get_valid_algorithms(is_sorted, is_uniform)

            # Benchmark ONLY valid algorithms
            timings = benchmark_valid_algorithms(arr, valid_algorithms, benchmark_runs)

            # Label with best among valid
            best_algo = select_best_algorithm(timings, features)

            X_list.append(feature_vector)
            y_list.append(best_algo)

            instance_idx += 1
            if verbose and instance_idx % 100 == 0:
                print(f"    Processed {instance_idx}/{num_instances}")

    return np.array(X_list), np.array(y_list), feature_extractor.get_feature_names()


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
    """Train RandomForest with cross-validation."""
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    if verbose:
        print(f"\n  Label distribution:")
        for label, count in Counter(y).items():
            print(f"    {label}: {count} ({100*count/len(y):.1f}%)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=seed, stratify=y_encoded
    )

    if verbose:
        print(f"\n  Training set: {len(X_train)}, Test set: {len(X_test)}")
        print("\n  Training RandomForest classifier...")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
        class_weight='balanced'
    )

    model.fit(X_train, y_train)

    if verbose:
        print("  Performing 5-fold cross-validation...")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(model, X, y_encoded, cv=cv, scoring='accuracy')

    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)

    metrics = {
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'test_accuracy': test_accuracy,
    }

    if verbose:
        print(f"\n  CV Accuracy: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
        print(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")

        # Get unique classes in test set
        unique_test_classes = np.unique(np.concatenate([y_test, y_pred]))
        test_class_names = [label_encoder.classes_[i] for i in unique_test_classes]

        print("\n  Classification Report:")
        print(classification_report(
            y_test, y_pred,
            labels=unique_test_classes,
            target_names=test_class_names,
            zero_division=0
        ))

        print("  Feature Importance:")
        importances = model.feature_importances_
        sorted_idx = np.argsort(importances)[::-1]
        for idx in sorted_idx:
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
    """Save model and encoder using joblib."""
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, 'array_search_model.pkl')
    encoder_path = os.path.join(output_dir, 'array_search_algo_encoder.pkl')

    model_data = {
        'model': model,
        'feature_names': feature_names,
        'version': '2.0.0',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    joblib.dump(model_data, model_path)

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

def train_array_search_model(
    num_instances: int = 500,
    size_range: Tuple[int, int] = (10, 3000),
    seed: int = 42,
    output_dir: str = None,
    verbose: bool = True
) -> Dict:
    """Complete training pipeline for array search recommender."""
    if output_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(os.path.dirname(os.path.dirname(script_dir)), 'models')

    if verbose:
        print("=" * 70)
        print("ARRAY SEARCH ALGORITHM RECOMMENDER - TRAINING PIPELINE")
        print("=" * 70)
        print(f"\nConfiguration:")
        print(f"  Instances: {num_instances}")
        print(f"  Size range: {size_range}")
        print(f"  Random seed: {seed}")
        print(f"  Output: {output_dir}")
        print("\n  CORRECTNESS CONSTRAINTS ENFORCED:")
        print("    - Binary/Jump: sorted arrays only")
        print("    - Exponential: sorted + uniform only")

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
        benchmark_runs=5,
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
    model, label_encoder, metrics = train_model(X, y, feature_names, seed=seed, verbose=verbose)
    train_time = time.time() - start_time

    if verbose:
        print(f"\n  Training completed in {train_time:.1f} seconds")

    # Step 3: Save models
    if verbose:
        print("\n" + "-" * 70)
        print("STEP 3: SAVING MODELS")
        print("-" * 70)

    save_models(model, label_encoder, feature_names, output_dir, verbose)

    if verbose:
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"\nFinal Metrics:")
        print(f"  CV Accuracy: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
        print(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")

    return metrics


# ============================================================================
# CLI ENTRY POINT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train Array Search Recommender")
    parser.add_argument('--num_instances', type=int, default=500)
    parser.add_argument('--min_size', type=int, default=10)
    parser.add_argument('--max_size', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--quiet', action='store_true')

    args = parser.parse_args()

    train_array_search_model(
        num_instances=args.num_instances,
        size_range=(args.min_size, args.max_size),
        seed=args.seed,
        output_dir=args.output,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
