"""
Training Script for Graph Search Algorithm Recommender
=======================================================

This script implements the complete offline training pipeline for the
graph search algorithm selector with STRICT correctness constraints.

Correctness Constraints (ENFORCED):
- BFS: Only for unweighted graphs
- Dijkstra: Only for non-negative weighted graphs
- Bellman-Ford: Required for graphs with negative weights
- A*: Only when heuristic is available

Usage:
    python -m searching.graph_search.train [--num_instances 400] [--seed 42]

Output:
    models/graph_search_model.pkl
    models/graph_search_algo_encoder.pkl

Author: Algorithm Recommender Research Team
Version: 2.0.0
"""

import os
import sys
import argparse
import time
import math
from typing import List, Dict, Tuple, Any, Optional
from collections import Counter

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from searching.graph_search.algorithms import GRAPH_SEARCH_ALGORITHMS, get_valid_algorithms
from searching.graph_search.features import GraphSearchFeatureExtractor


# Type aliases
Node = Any
Graph = Dict[Node, List[Tuple[Node, float]]]


# ============================================================================
# CONFIGURATION
# ============================================================================

THEORETICAL_WEIGHT = 0.30

THEORETICAL_PRIORS = {
    'bfs': {
        'edge_density': -0.10,
    },
    'dijkstra': {
        'edge_density': 0.15,
        'num_edges_log': 0.10,
    },
    'bellman_ford': {
        'has_negative_weights': 0.45,
    },
    'astar': {
        'has_heuristic': 0.45,
        'num_nodes_log': 0.20,
    }
}

# Graph generation configurations
GRAPH_CONFIGS = [
    ('unweighted_sparse', 0.20),
    ('unweighted_dense', 0.10),
    ('weighted_positive', 0.25),
    ('weighted_negative', 0.20),
    ('weighted_with_heuristic', 0.25),
]


# ============================================================================
# SYNTHETIC GRAPH GENERATION
# ============================================================================

def generate_graph(
    gen_type: str,
    num_nodes: int,
    rng: np.random.Generator
) -> Tuple[Graph, Optional[Dict], bool]:
    """
    Generate synthetic graph with specific properties.

    Returns:
        Tuple of (graph, node_positions, has_heuristic)
    """
    nodes = list(range(num_nodes))
    graph: Graph = {node: [] for node in nodes}
    positions = None
    has_heuristic = False

    if gen_type == 'unweighted_sparse':
        for node in nodes:
            num_edges = rng.integers(1, min(4, num_nodes))
            others = [n for n in nodes if n != node]
            if others:
                targets = rng.choice(others, min(num_edges, len(others)), replace=False)
                graph[node] = [(int(t), 1.0) for t in targets]

    elif gen_type == 'unweighted_dense':
        for node in nodes:
            for other in nodes:
                if node != other and rng.random() < 0.5:
                    graph[node].append((other, 1.0))

    elif gen_type == 'weighted_positive':
        for node in nodes:
            num_edges = rng.integers(1, min(6, num_nodes))
            others = [n for n in nodes if n != node]
            if others:
                targets = rng.choice(others, min(num_edges, len(others)), replace=False)
                for t in targets:
                    weight = float(rng.uniform(1, 100))
                    graph[node].append((int(t), weight))

    elif gen_type == 'weighted_negative':
        for node in nodes:
            num_edges = rng.integers(1, min(5, num_nodes))
            others = [n for n in nodes if n != node]
            if others:
                targets = rng.choice(others, min(num_edges, len(others)), replace=False)
                for t in targets:
                    if rng.random() < 0.30:
                        weight = float(rng.uniform(-20, -1))
                    else:
                        weight = float(rng.uniform(1, 50))
                    graph[node].append((int(t), weight))

    elif gen_type == 'weighted_with_heuristic':
        side = int(math.sqrt(num_nodes))
        actual_nodes = side * side
        nodes = list(range(actual_nodes))
        graph = {node: [] for node in nodes}

        positions = {}
        for node in nodes:
            row, col = node // side, node % side
            positions[node] = (float(col * 10), float(row * 10))

        for node in nodes:
            row, col = node // side, node % side
            neighbors = []
            if col < side - 1:
                neighbors.append(node + 1)
            if row < side - 1:
                neighbors.append(node + side)
            if col > 0:
                neighbors.append(node - 1)
            if row > 0:
                neighbors.append(node - side)

            for neighbor in neighbors:
                if neighbor in positions:
                    x1, y1 = positions[node]
                    x2, y2 = positions[neighbor]
                    dist = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                    weight = max(0.1, dist + float(rng.uniform(-1, 1)))
                    graph[node].append((neighbor, weight))

        has_heuristic = True

    else:
        raise ValueError(f"Unknown generation type: {gen_type}")

    return graph, positions, has_heuristic


def benchmark_valid_algorithms(
    graph: Graph,
    valid_algorithms: List[str],
    positions: Optional[Dict],
    has_heuristic: bool,
    num_runs: int = 3,
    rng: np.random.Generator = None
) -> Dict[str, float]:
    """Benchmark only valid algorithms."""
    timings = {}
    nodes = list(graph.keys())

    if len(nodes) < 2:
        return {algo: 0.001 for algo in valid_algorithms}

    if rng is None:
        rng = np.random.default_rng()

    # Sample start-goal pairs
    pairs = []
    for _ in range(min(3, len(nodes) // 2)):
        pair = rng.choice(nodes, 2, replace=False)
        pairs.append((int(pair[0]), int(pair[1])))

    if not pairs:
        pairs = [(nodes[0], nodes[-1])]

    for name in valid_algorithms:
        algorithm = GRAPH_SEARCH_ALGORITHMS[name]
        times = []

        for start, goal in pairs:
            for _ in range(num_runs):
                start_time = time.perf_counter()
                if name == 'astar' and has_heuristic:
                    algorithm(graph, start, goal, node_positions=positions)
                else:
                    algorithm(graph, start, goal)
                elapsed = time.perf_counter() - start_time
                times.append(elapsed)

        timings[name] = sum(times) / len(times) if times else 0.001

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
    """Select best algorithm using hybrid scoring."""
    if not timings:
        return 'dijkstra'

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
    benchmark_runs: int = 3,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate training dataset with correctness constraints."""
    rng = np.random.default_rng(seed)
    feature_extractor = GraphSearchFeatureExtractor()

    X_list = []
    y_list = []

    # Distribute instances
    type_counts = {}
    remaining = num_instances
    for i, (gen_type, proportion) in enumerate(GRAPH_CONFIGS):
        if i == len(GRAPH_CONFIGS) - 1:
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
            num_nodes = rng.integers(size_range[0], size_range[1] + 1)

            graph, positions, has_heuristic = generate_graph(gen_type, num_nodes, rng)

            # Extract features
            features = feature_extractor.extract(graph, has_heuristic)
            feature_vector = feature_extractor.to_vector(features)

            # Determine valid algorithms (STRICT CORRECTNESS)
            is_weighted = features['is_weighted'] >= 0.5
            has_negative = features['has_negative_weights'] >= 0.5
            valid_algorithms = get_valid_algorithms(is_weighted, has_negative, has_heuristic)

            # Benchmark ONLY valid algorithms
            timings = benchmark_valid_algorithms(
                graph, valid_algorithms, positions, has_heuristic, benchmark_runs, rng
            )

            # Label with best among valid
            best_algo = select_best_algorithm(timings, features)

            X_list.append(feature_vector)
            y_list.append(best_algo)

            instance_idx += 1
            if verbose and instance_idx % 50 == 0:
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

    model_path = os.path.join(output_dir, 'graph_search_model.pkl')
    encoder_path = os.path.join(output_dir, 'graph_search_algo_encoder.pkl')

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

def train_graph_search_model(
    num_instances: int = 400,
    size_range: Tuple[int, int] = (10, 100),
    seed: int = 42,
    output_dir: str = None,
    verbose: bool = True
) -> Dict:
    """Complete training pipeline for graph search recommender."""
    if output_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(os.path.dirname(os.path.dirname(script_dir)), 'models')

    if verbose:
        print("=" * 70)
        print("GRAPH SEARCH ALGORITHM RECOMMENDER - TRAINING PIPELINE")
        print("=" * 70)
        print(f"\nConfiguration:")
        print(f"  Instances: {num_instances}")
        print(f"  Node range: {size_range}")
        print(f"  Random seed: {seed}")
        print(f"  Output: {output_dir}")
        print("\n  CORRECTNESS CONSTRAINTS ENFORCED:")
        print("    - BFS: unweighted graphs only")
        print("    - Dijkstra: non-negative weights only")
        print("    - Bellman-Ford: for negative weights")
        print("    - A*: requires heuristic")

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
    parser = argparse.ArgumentParser(description="Train Graph Search Recommender")
    parser.add_argument('--num_instances', type=int, default=400)
    parser.add_argument('--min_nodes', type=int, default=10)
    parser.add_argument('--max_nodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--quiet', action='store_true')

    args = parser.parse_args()

    train_graph_search_model(
        num_instances=args.num_instances,
        size_range=(args.min_nodes, args.max_nodes),
        seed=args.seed,
        output_dir=args.output,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
