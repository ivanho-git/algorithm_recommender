"""
Graph Search Algorithm Recommender
===================================

ML-based graph search algorithm recommendation with strict correctness.

Correctness Constraints:
- BFS: Only for unweighted graphs
- Dijkstra: Only for non-negative weighted graphs
- Bellman-Ford: Required for negative weights
- A*: Only when heuristic is available

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import joblib
from typing import Dict, List, Tuple, Optional, Any, Callable
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from .features import GraphSearchFeatureExtractor
from .algorithms import GRAPH_SEARCH_ALGORITHMS, get_valid_algorithms


Node = Any
Graph = Dict[Node, List[Tuple[Node, float]]]


class GraphSearchRecommender:
    """
    ML-based graph search algorithm recommender with correctness constraints.

    This recommender NEVER recommends invalid algorithms:
    - BFS is only recommended for unweighted graphs
    - Dijkstra is only recommended for non-negative weights
    - Bellman-Ford is recommended when negative weights exist
    - A* is only recommended when heuristic is available
    """

    def __init__(self):
        """Initialize the recommender."""
        self.model: Optional[RandomForestClassifier] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_extractor = GraphSearchFeatureExtractor()
        self.algorithm_names: List[str] = list(GRAPH_SEARCH_ALGORITHMS.keys())

    def recommend(
        self,
        graph: Graph,
        has_heuristic: bool = False,
        return_probabilities: bool = False
    ) -> Dict:
        """
        Recommend the best graph search algorithm.

        Args:
            graph: Adjacency list {node: [(neighbor, weight), ...]}.
            has_heuristic: Whether heuristic function is available.
            return_probabilities: Whether to return probability distribution.

        Returns:
            Dictionary with algorithm, explanation, valid options, etc.
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        if not graph:
            raise ValueError("Cannot recommend for empty graph")

        # Extract features
        features = self.feature_extractor.extract(graph, has_heuristic)
        feature_vector = self.feature_extractor.to_vector(features)

        # Determine valid algorithms (STRICT)
        is_weighted = features['is_weighted'] >= 0.5
        has_negative = features['has_negative_weights'] >= 0.5
        valid_algorithms = get_valid_algorithms(is_weighted, has_negative, has_heuristic)

        # Get ML prediction
        X = np.array([feature_vector])
        prediction = self.model.predict(X)[0]
        predicted_algo = self.label_encoder.inverse_transform([prediction])[0]

        # CRITICAL: Override if prediction is invalid
        if predicted_algo not in valid_algorithms:
            probabilities = self.model.predict_proba(X)[0]
            algo_probs = {
                self.label_encoder.inverse_transform([i])[0]: prob
                for i, prob in enumerate(probabilities)
            }

            valid_probs = {a: algo_probs[a] for a in valid_algorithms}
            predicted_algo = max(valid_probs, key=valid_probs.get)

        # Generate explanation
        explanation = self._generate_explanation(
            predicted_algo, features, valid_algorithms
        )

        result = {
            'algorithm': predicted_algo,
            'explanation': explanation,
            'valid_algorithms': valid_algorithms,
            'features': features,
            'feature_summary': self.feature_extractor.explain_features(features)
        }

        if return_probabilities:
            probabilities = self.model.predict_proba(X)[0]
            prob_dict = {
                self.label_encoder.inverse_transform([i])[0]: float(prob)
                for i, prob in enumerate(probabilities)
            }
            result['probabilities'] = {a: prob_dict[a] for a in valid_algorithms}

        return result

    def _generate_explanation(
        self,
        algorithm: str,
        features: Dict[str, float],
        valid_algorithms: List[str]
    ) -> str:
        """Generate human-readable explanation."""
        reasons = []

        # Weight characteristics
        if features['is_weighted'] < 0.5:
            reasons.append("unweighted graph")
        elif features['has_negative_weights'] >= 0.5:
            reasons.append("graph has negative weights")
        else:
            reasons.append("weighted graph (non-negative)")

        # Heuristic
        if features['has_heuristic'] >= 0.5:
            reasons.append("heuristic available")

        # Density
        if features['edge_density'] > 0.3:
            reasons.append("dense")
        else:
            reasons.append("sparse")

        algo_display = {
            'bfs': 'BFS',
            'dijkstra': 'Dijkstra',
            'bellman_ford': 'Bellman-Ford',
            'astar': 'A*'
        }.get(algorithm, algorithm)

        reason_str = ", ".join(reasons)
        validity_note = f"({len(valid_algorithms)} valid options)"

        return f"Graph is {reason_str} → {algo_display} selected {validity_note}."

    def execute_recommendation(
        self,
        graph: Graph,
        start: Node,
        goal: Node,
        heuristic: Optional[Callable] = None,
        node_positions: Optional[Dict] = None
    ) -> Tuple[Optional[List[Node]], float, str, str]:
        """
        Get recommendation and execute the search.

        Returns:
            Tuple of (path, cost, algorithm_name, explanation).
        """
        has_heuristic = heuristic is not None or node_positions is not None
        result = self.recommend(graph, has_heuristic)

        algorithm_func = GRAPH_SEARCH_ALGORITHMS[result['algorithm']]

        if result['algorithm'] == 'astar':
            path, cost = algorithm_func(
                graph, start, goal,
                heuristic=heuristic,
                node_positions=node_positions
            )
        else:
            path, cost = algorithm_func(graph, start, goal)

        return path, cost, result['algorithm'], result['explanation']

    def save_model(self, filepath: str):
        """Save model to disk using joblib."""
        if self.model is None:
            raise ValueError("No model to save.")

        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'algorithm_names': self.algorithm_names,
            'feature_names': self.feature_extractor.get_feature_names()
        }

        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        joblib.dump(model_data, filepath)

        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str = None, models_dir: str = None):
        """
        Load model from disk.

        Args:
            filepath: Path to model file.
            models_dir: Directory containing model and encoder files.
        """
        if filepath is None and models_dir is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            models_dir = os.path.join(os.path.dirname(os.path.dirname(script_dir)), 'models')

        if models_dir is not None:
            model_path = os.path.join(models_dir, 'graph_search_model.pkl')
            encoder_path = os.path.join(models_dir, 'graph_search_algo_encoder.pkl')
        else:
            model_path = filepath
            encoder_path = None

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        model_data = joblib.load(model_path)

        if isinstance(model_data, dict) and 'model' in model_data:
            self.model = model_data['model']

            if encoder_path and os.path.exists(encoder_path):
                encoder_data = joblib.load(encoder_path)
                self.label_encoder = encoder_data['encoder']
            elif 'label_encoder' in model_data:
                self.label_encoder = model_data['label_encoder']
            else:
                self.label_encoder = LabelEncoder()
                self.label_encoder.fit(list(GRAPH_SEARCH_ALGORITHMS.keys()))

            self.algorithm_names = model_data.get('algorithm_names', list(GRAPH_SEARCH_ALGORITHMS.keys()))
        else:
            self.model = model_data.get('model', model_data)
            self.label_encoder = model_data.get('label_encoder')
            self.algorithm_names = model_data.get('algorithm_names', list(GRAPH_SEARCH_ALGORITHMS.keys()))

        print(f"Model loaded from {model_path}")

    def set_model(self, model: RandomForestClassifier, label_encoder: LabelEncoder):
        """Set model directly."""
        self.model = model
        self.label_encoder = label_encoder
