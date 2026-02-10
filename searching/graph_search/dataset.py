"""
Dataset Generation for Graph Search Algorithm Selection
========================================================

This module generates training datasets for graph search algorithm
recommendation with strict correctness constraints.

Version: 1.0.0
Author: Algorithm Recommender Research Team

"""


import random
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import time
import math

from .algorithms import GRAPH_SEARCH_ALGORITHMS, get_valid_algorithms
from .features import GraphSearchFeatureExtractor


# Type aliases
Node = Any
Graph = Dict[Node, List[Tuple[Node, float]]]


@dataclass
class GraphDatasetInstance:
    """Represents a training instance for graph search recommendation."""
    graph: Graph
    features: Dict[str, float]
    feature_vector: List[float]
    valid_algorithms: List[str]
    timings: Dict[str, float]
    best_algorithm: str
    generation_type: str
    has_heuristic: bool
    node_positions: Optional[Dict[Node, Tuple[float, float]]]


class GraphSearchDatasetGenerator:
    """
    Generates training datasets for graph search algorithm recommendation.

    Generation Types:
    - unweighted_sparse: Unweighted sparse graphs
    - unweighted_dense: Unweighted dense graphs
    - weighted_positive: Weighted with positive weights only
    - weighted_negative: Weighted with some negative weights
    - weighted_with_heuristic: Weighted graphs with position data for A*
    """

    THEORETICAL_WEIGHT = 0.3

    PRIORS = {
        'bfs': {
            'edge_density': -0.1,  # BFS is simpler, good for sparse unweighted
        },
        'dijkstra': {
            'edge_density': 0.1,
            'num_edges_log': 0.1,
        },
        'bellman_ford': {
            'has_negative_weights': 0.4,  # Preferred when negative weights exist
        },
        'astar': {
            'has_heuristic': 0.4,  # Strong preference when heuristic available
            'num_nodes_log': 0.2,  # Better for larger graphs
        }
    }

    def __init__(self, seed: Optional[int] = None):
        """Initialize generator."""
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.feature_extractor = GraphSearchFeatureExtractor()
        self.algorithms = GRAPH_SEARCH_ALGORITHMS

    def generate_dataset(
        self,
        num_instances: int = 400,
        size_range: Tuple[int, int] = (10, 200),
        benchmark_runs: int = 3,
        verbose: bool = True
    ) -> List[GraphDatasetInstance]:
        """Generate labeled dataset."""
        dataset = []
        generation_types = [
            'unweighted_sparse',
            'unweighted_dense',
            'weighted_positive',
            'weighted_negative',
            'weighted_with_heuristic'
        ]

        instances_per_type = num_instances // len(generation_types)
        extra = num_instances % len(generation_types)

        for gen_type in generation_types:
            count = instances_per_type + (1 if extra > 0 else 0)
            extra -= 1

            if verbose:
                print(f"Generating {count} {gen_type} instances...")

            for i in range(count):
                num_nodes = random.randint(size_range[0], size_range[1])

                graph, positions, has_heuristic = self._generate_graph(gen_type, num_nodes)
                instance = self._create_instance(
                    graph, gen_type, positions, has_heuristic, benchmark_runs
                )
                dataset.append(instance)

                if verbose and (i + 1) % 25 == 0:
                    print(f"  Processed {i + 1}/{count}")

        if verbose:
            print(f"Dataset generation complete: {len(dataset)} instances")
            self._print_label_distribution(dataset)

        return dataset

    def _generate_graph(
        self,
        gen_type: str,
        num_nodes: int
    ) -> Tuple[Graph, Optional[Dict], bool]:
        """Generate a graph with specified properties."""
        nodes = list(range(num_nodes))
        graph: Graph = {node: [] for node in nodes}
        positions = None
        has_heuristic = False

        if gen_type == 'unweighted_sparse':
            # Sparse unweighted: ~2 edges per node
            for node in nodes:
                num_edges = random.randint(1, 3)
                targets = random.sample([n for n in nodes if n != node],
                                       min(num_edges, num_nodes - 1))
                graph[node] = [(t, 1.0) for t in targets]

        elif gen_type == 'unweighted_dense':
            # Dense unweighted: ~50% of possible edges
            for node in nodes:
                for other in nodes:
                    if node != other and random.random() < 0.5:
                        graph[node].append((other, 1.0))

        elif gen_type == 'weighted_positive':
            # Weighted with positive weights
            for node in nodes:
                num_edges = random.randint(1, min(5, num_nodes - 1))
                targets = random.sample([n for n in nodes if n != node],
                                       min(num_edges, num_nodes - 1))
                graph[node] = [(t, random.uniform(1, 100)) for t in targets]

        elif gen_type == 'weighted_negative':
            # Weighted with some negative weights
            for node in nodes:
                num_edges = random.randint(1, min(4, num_nodes - 1))
                targets = random.sample([n for n in nodes if n != node],
                                       min(num_edges, num_nodes - 1))
                for t in targets:
                    # 30% chance of negative weight
                    if random.random() < 0.3:
                        weight = random.uniform(-20, -1)
                    else:
                        weight = random.uniform(1, 50)
                    graph[node].append((t, weight))

        elif gen_type == 'weighted_with_heuristic':
            # Grid-like graph with positions for A*
            side = int(math.sqrt(num_nodes))
            actual_nodes = side * side
            nodes = list(range(actual_nodes))
            graph = {node: [] for node in nodes}

            # Generate positions
            positions = {}
            for node in nodes:
                row, col = node // side, node % side
                positions[node] = (col * 10.0, row * 10.0)

            # Connect to neighbors with distance-based weights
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
                    x1, y1 = positions[node]
                    x2, y2 = positions[neighbor]
                    dist = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                    weight = dist + random.uniform(-1, 1)  # Add some noise
                    weight = max(0.1, weight)  # Keep positive for A*
                    graph[node].append((neighbor, weight))

            has_heuristic = True

        else:
            raise ValueError(f"Unknown generation type: {gen_type}")

        return graph, positions, has_heuristic

    def _create_instance(
        self,
        graph: Graph,
        gen_type: str,
        positions: Optional[Dict],
        has_heuristic: bool,
        benchmark_runs: int
    ) -> GraphDatasetInstance:
        """Create a training instance."""
        features = self.feature_extractor.extract(graph, has_heuristic)
        feature_vector = self.feature_extractor.to_vector(features)

        # Get valid algorithms
        is_weighted = features['is_weighted'] >= 0.5
        has_negative = features['has_negative_weights'] >= 0.5
        valid_algorithms = get_valid_algorithms(is_weighted, has_negative, has_heuristic)

        # Benchmark valid algorithms
        timings = self._benchmark_algorithms(
            graph, valid_algorithms, positions, has_heuristic, benchmark_runs
        )

        # Select best
        theoretical_scores = self._compute_theoretical_scores(features, valid_algorithms)
        best_algorithm = self._select_best_algorithm(timings, theoretical_scores)

        return GraphDatasetInstance(
            graph=graph,
            features=features,
            feature_vector=feature_vector,
            valid_algorithms=valid_algorithms,
            timings=timings,
            best_algorithm=best_algorithm,
            generation_type=gen_type,
            has_heuristic=has_heuristic,
            node_positions=positions
        )

    def _benchmark_algorithms(
        self,
        graph: Graph,
        valid_algorithms: List[str],
        positions: Optional[Dict],
        has_heuristic: bool,
        num_runs: int
    ) -> Dict[str, float]:
        """Benchmark valid algorithms."""
        timings = {}
        nodes = list(graph.keys())

        if len(nodes) < 2:
            return {algo: 0.001 for algo in valid_algorithms}

        # Sample some start-goal pairs
        pairs = []
        for _ in range(min(3, len(nodes))):
            start, goal = random.sample(nodes, 2)
            pairs.append((start, goal))

        for name in valid_algorithms:
            algorithm = self.algorithms[name]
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

    def _compute_theoretical_scores(
        self,
        features: Dict[str, float],
        valid_algorithms: List[str]
    ) -> Dict[str, float]:
        """Compute theoretical scores."""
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
        """Select best using hybrid scoring."""
        if not timings:
            return 'dijkstra'

        min_time = min(timings.values())
        max_time = max(timings.values())

        if max_time - min_time > 0:
            normalized = {
                name: 1 - (t - min_time) / (max_time - min_time)
                for name, t in timings.items()
            }
        else:
            normalized = {name: 1.0 for name in timings.keys()}

        hybrid = {}
        for name in timings.keys():
            emp = normalized[name]
            theo = theoretical_scores.get(name, 0.5)
            hybrid[name] = (1 - self.THEORETICAL_WEIGHT) * emp + self.THEORETICAL_WEIGHT * theo

        return max(hybrid, key=hybrid.get)

    def to_training_format(
        self,
        dataset: List[GraphDatasetInstance]
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Convert to numpy arrays."""
        X = np.array([inst.feature_vector for inst in dataset])
        algo_names = list(self.algorithms.keys())
        y = np.array([algo_names.index(inst.best_algorithm) for inst in dataset])
        return X, y, algo_names

    def _print_label_distribution(self, dataset: List[GraphDatasetInstance]):
        """Print label distribution."""
        from collections import Counter
        counts = Counter(inst.best_algorithm for inst in dataset)
        print("\nLabel distribution:")
        for algo, count in sorted(counts.items()):
            pct = 100 * count / len(dataset)
            print(f"  {algo}: {count} ({pct:.1f}%)")
