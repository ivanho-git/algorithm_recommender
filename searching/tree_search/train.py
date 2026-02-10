"""
Training Script for Tree Search Algorithm Recommender
======================================================

This script implements the complete offline training pipeline for the
tree search algorithm selector.

Research Design:
- Self-generated trees with controlled balance
- STRICT correctness constraints
- Automatic feature extraction
- Hybrid labeling

Usage:
    python -m searching.tree_search.train [--num_instances 400] [--seed 42]

Output:
    models/tree_search_model.pkl
    models/tree_search_algo_encoder.pkl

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from searching.tree_search.dataset import TreeSearchDatasetGenerator
from searching.tree_search.features import TreeSearchFeatureExtractor
from searching.tree_search.recommender import TreeSearchRecommender
from searching.tree_search.constraints import is_algorithm_valid


def train_tree_search_model(
    num_instances: int = 400,
    output_path: Optional[str] = None,
    seed: int = 42,
    verbose: bool = True
) -> TreeSearchRecommender:
    """
    Train the tree search algorithm recommender model.

    Args:
        num_instances: Number of training instances to generate.
        output_path: Path to save the trained model.
        seed: Random seed for reproducibility.
        verbose: Whether to print progress.

    Returns:
        Trained TreeSearchRecommender instance.
    """
    start_time = time.time()

    if verbose:
        print("=" * 60)
        print("TREE SEARCH MODEL TRAINING")
        print("=" * 60)
        print(f"Instances: {num_instances}")
        print(f"Random seed: {seed}")
        print()

    # Generate dataset
    if verbose:
        print("Step 1: Generating synthetic dataset...")

    generator = TreeSearchDatasetGenerator(seed=seed)
    dataset = generator.generate_dataset(num_instances=num_instances, verbose=verbose)

    # Verify no constraint violations
    if verbose:
        print(f"\nConstraint violations: {generator.constraint_violations}")
        if generator.constraint_violations == 0:
            print("✅ No constraint violations")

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
        max_depth=10,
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
        feature_extractor = TreeSearchFeatureExtractor()
        feature_names = feature_extractor.get_feature_names()
        importances = model.feature_importances_
        for name, imp in sorted(zip(feature_names, importances), key=lambda x: -x[1]):
            print(f"  {name}: {imp:.4f}")

    # Create recommender
    recommender = TreeSearchRecommender()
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
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Train the tree search algorithm recommender model"
    )
    parser.add_argument(
        '--num_instances', type=int, default=400,
        help='Number of training instances (default: 400)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--output_dir', type=str, default=None,
        help='Output directory for model'
    )

    args = parser.parse_args()

    if args.output_dir:
        output_path = os.path.join(args.output_dir, 'tree_search_model.pkl')
    else:
        output_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'models',
            'tree_search_model.pkl'
        )

    train_tree_search_model(
        num_instances=args.num_instances,
        output_path=output_path,
        seed=args.seed,
        verbose=True
    )


if __name__ == '__main__':
    main()
