"""
Training Script for String Search Algorithm Recommender
========================================================

This script implements the complete offline training pipeline for the
string search algorithm selector. It generates synthetic datasets, extracts
features, computes labels using correctness-aware hybrid scoring, trains
a RandomForest classifier, and saves the model to disk.

Research Design:
- Self-generated synthetic datasets with diverse text/pattern combinations
- STRICT correctness constraints (no invalid labels)
- Automatic feature extraction
- Hybrid labeling: empirical runtime + theoretical priors

Usage:
    python -m searching.string_search.train [--num_instances 500] [--seed 42]

Output:
    models/string_search_model.pkl
    models/string_search_algo_encoder.pkl

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import sys
import argparse
import time
from typing import Optional
from collections import Counter

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from searching.string_search.dataset import StringSearchDatasetGenerator
from searching.string_search.features import StringSearchFeatureExtractor
from searching.string_search.recommender import StringSearchRecommender
from searching.string_search.constraints import is_algorithm_valid


def train_string_search_model(
    num_instances: int = 500,
    output_path: Optional[str] = None,
    seed: int = 42,
    verbose: bool = True
) -> StringSearchRecommender:
    """
    Train the string search algorithm recommender model.

    Args:
        num_instances: Number of training instances to generate.
        output_path: Path to save the trained model.
        seed: Random seed for reproducibility.
        verbose: Whether to print progress.

    Returns:
        Trained StringSearchRecommender instance.
    """
    start_time = time.time()

    if verbose:
        print("=" * 60)
        print("STRING SEARCH MODEL TRAINING")
        print("=" * 60)
        print(f"Instances: {num_instances}")
        print(f"Random seed: {seed}")
        print()

    # Generate dataset
    if verbose:
        print("Step 1: Generating synthetic dataset...")

    generator = StringSearchDatasetGenerator(seed=seed)
    dataset = generator.generate_dataset(num_instances=num_instances, verbose=verbose)

    # Verify no constraint violations
    constraint_violations = generator.constraint_violations
    if verbose:
        print(f"\nConstraint violations in dataset: {constraint_violations}")
        if constraint_violations > 0:
            print("⚠️  WARNING: Constraint violations detected!")
        else:
            print("✅ No constraint violations (all labels are valid)")

    # Convert to training format
    X, y = generator.to_training_format(dataset)

    if verbose:
        print(f"\nDataset shape: X={X.shape}, y={y.shape}")
        print(f"Label distribution: {Counter(y)}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    if verbose:
        print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

    # Train model
    if verbose:
        print("\nStep 2: Training RandomForest classifier...")

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=seed,
        n_jobs=-1
    )

    model.fit(X_train, y_train_encoded)

    # Cross-validation
    if verbose:
        print("\nStep 3: Cross-validation...")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(model, X_train, y_train_encoded, cv=cv, scoring='accuracy')

    if verbose:
        print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Test set evaluation
    if verbose:
        print("\nStep 4: Test set evaluation...")

    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test_encoded, y_pred)

    if verbose:
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(
            y_test_encoded, y_pred,
            target_names=label_encoder.classes_
        ))

    # Feature importances
    if verbose:
        print("\nFeature Importances:")
        feature_extractor = StringSearchFeatureExtractor()
        feature_names = feature_extractor.get_feature_names()
        importances = model.feature_importances_
        for name, imp in sorted(zip(feature_names, importances), key=lambda x: -x[1]):
            print(f"  {name}: {imp:.4f}")

    # Create recommender
    recommender = StringSearchRecommender()
    recommender.model = model
    recommender.label_encoder = label_encoder

    # Save model
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        recommender.save_model(output_path)
        if verbose:
            print(f"\n✅ Model saved to: {output_path}")

    elapsed = time.time() - start_time
    if verbose:
        print(f"\nTraining completed in {elapsed:.2f} seconds")
        print("=" * 60)

    return recommender


def main():
    """Main entry point for training script."""
    parser = argparse.ArgumentParser(
        description="Train the string search algorithm recommender model"
    )
    parser.add_argument(
        '--num_instances', type=int, default=500,
        help='Number of training instances (default: 500)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--output_dir', type=str, default=None,
        help='Output directory for model (default: models/)'
    )

    args = parser.parse_args()

    # Set output path
    if args.output_dir:
        output_path = os.path.join(args.output_dir, 'string_search_model.pkl')
    else:
        output_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'models',
            'string_search_model.pkl'
        )

    # Train model
    train_string_search_model(
        num_instances=args.num_instances,
        output_path=output_path,
        seed=args.seed,
        verbose=True
    )


if __name__ == '__main__':
    main()
