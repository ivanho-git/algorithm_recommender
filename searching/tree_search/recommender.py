"""
Tree Search Algorithm Recommender
==================================

This module provides the ML-based tree search algorithm recommender
with STRICT correctness constraints. The recommender will NEVER
recommend an invalid algorithm.

Correctness Guarantees:
- BST Search: Always valid (fallback)
- Balanced Tree Search: Only recommended if tree is balanced

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import joblib
from typing import List, Dict, Optional, Union, Any
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from .features import TreeSearchFeatureExtractor
from .algorithms import TREE_SEARCH_ALGORITHMS, BST, AVLTree, bst_search, balanced_tree_search
from .constraints import (
    get_valid_tree_algorithms,
    is_algorithm_valid,
    get_invalid_algorithms,
    explain_constraint_violation,
    get_tree_balance_category
)


class TreeSearchRecommender:
    """
    ML-based tree search algorithm recommender with correctness constraints.

    This recommender ensures that only theoretically valid algorithms
    are recommended. It combines ML-based prediction with rule-based
    filtering to guarantee correctness.

    Key Design:
    1. Extract features from tree structure
    2. Determine valid algorithms based on balance
    3. Use ML to select best among valid options
    4. Never recommend invalid algorithm

    Usage:
        recommender = TreeSearchRecommender()
        recommender.load_model('models/tree_search_model.pkl')

        bst = BST()
        bst.from_list([5, 3, 7, 1, 9])
        result = recommender.recommend(bst)
        print(result['algorithm'])
    """

    def __init__(self):
        """Initialize the recommender."""
        self.model: Optional[RandomForestClassifier] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_extractor = TreeSearchFeatureExtractor()
        self.algorithm_names: List[str] = list(TREE_SEARCH_ALGORITHMS.keys())

    def recommend(
        self,
        tree: Union[BST, AVLTree, Dict],
        keys: Optional[List[Any]] = None,
        return_probabilities: bool = False
    ) -> Dict:
        """
        Recommend the best tree search algorithm for given tree.

        This method:
        1. Extracts features automatically
        2. Determines valid algorithms (correctness constraints)
        3. Uses ML to select best among valid options
        4. NEVER recommends invalid algorithm

        Args:
            tree: BST, AVLTree, or dict representation.
            keys: Optional list of keys if tree is dict.
            return_probabilities: Whether to include probabilities.

        Returns:
            Dictionary containing:
            - 'algorithm': Recommended algorithm name
            - 'explanation': Why this algorithm was chosen
            - 'valid_algorithms': List of valid options
            - 'features': Extracted features
            - 'invalid_algorithms': Dict of invalid algos with reasons

        Raises:
            ValueError: If model not loaded or tree invalid.
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        # Extract features
        features = self.feature_extractor.extract(tree, keys)
        feature_vector = self.feature_extractor.to_vector(features)

        # Determine valid algorithms (STRICT correctness)
        balance_factor = features['balance_factor']
        valid_algorithms = get_valid_tree_algorithms(balance_factor)
        invalid_algorithms = get_invalid_algorithms(balance_factor)

        # Get ML prediction
        X = np.array([feature_vector])
        prediction = self.model.predict(X)[0]
        predicted_algo = self.label_encoder.inverse_transform([prediction])[0]

        # CRITICAL: Override if prediction is invalid
        original_prediction = predicted_algo
        if predicted_algo not in valid_algorithms:
            # Use ML probabilities to select best valid algorithm
            probabilities = self.model.predict_proba(X)[0]
            algo_probs = {
                self.label_encoder.inverse_transform([i])[0]: prob
                for i, prob in enumerate(probabilities)
            }

            # Select highest probability valid algorithm
            valid_probs = {a: algo_probs.get(a, 0) for a in valid_algorithms}
            predicted_algo = max(valid_probs, key=valid_probs.get) if valid_probs else 'bst_search'

        # Generate explanation
        explanation = self._generate_explanation(
            predicted_algo, features, valid_algorithms
        )

        result = {
            'algorithm': predicted_algo,
            'explanation': explanation,
            'valid_algorithms': valid_algorithms,
            'invalid_algorithms': invalid_algorithms,
            'features': features,
            'feature_summary': self.feature_extractor.explain_features(features),
            'balance_category': get_tree_balance_category(balance_factor),
        }

        # Add failure mode info if ML was overridden
        if original_prediction != predicted_algo:
            result['failure_mode'] = {
                'ml_prediction': original_prediction,
                'violation_reason': explain_constraint_violation(
                    original_prediction, balance_factor
                ),
                'corrected_to': predicted_algo,
            }

        if return_probabilities:
            probabilities = self.model.predict_proba(X)[0]
            prob_dict = {
                self.label_encoder.inverse_transform([i])[0]: float(prob)
                for i, prob in enumerate(probabilities)
            }
            result['probabilities'] = prob_dict
            result['valid_probabilities'] = {
                a: prob_dict.get(a, 0) for a in valid_algorithms
            }

        return result

    def _generate_explanation(
        self,
        algorithm: str,
        features: Dict[str, float],
        valid_algorithms: List[str]
    ) -> str:
        """Generate human-readable explanation for recommendation."""
        parts = []

        # Balance status
        if features['is_balanced'] > 0.5:
            parts.append("balanced tree")
        elif features['is_skewed'] > 0.5:
            parts.append("skewed tree")
        else:
            parts.append("moderately unbalanced tree")

        # Size
        if features['size_log'] < 0.3:
            parts.append("small size")
        elif features['size_log'] > 0.6:
            parts.append("large size")

        # Height efficiency
        if features['height_to_optimal_ratio'] < 0.3:
            parts.append("near-optimal height")
        elif features['height_to_optimal_ratio'] > 0.6:
            parts.append("significant height overhead")

        # Algorithm choice reasoning
        if algorithm == 'bst_search':
            reason = "BST Search selected (works on any tree)"
        elif algorithm == 'balanced_tree_search':
            reason = "Balanced Tree Search selected (O(log n) guaranteed)"
        else:
            reason = f"{algorithm} selected"

        context = ", ".join(parts) if parts else "Tree analyzed"
        return f"{context} → {reason}."

    def load_model(
        self,
        model_path: Optional[str] = None,
        models_dir: Optional[str] = None
    ) -> None:
        """
        Load trained model from disk.

        Args:
            model_path: Direct path to model file.
            models_dir: Directory containing models.
        """
        if model_path is None:
            if models_dir is None:
                models_dir = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                    'models'
                )
            model_path = os.path.join(models_dir, 'tree_search_model.pkl')

        encoder_path = model_path.replace('_model.pkl', '_algo_encoder.pkl')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(f"Encoder not found: {encoder_path}")

        self.model = joblib.load(model_path)
        self.label_encoder = joblib.load(encoder_path)

    def save_model(self, model_path: str) -> None:
        """Save trained model to disk."""
        if self.model is None:
            raise ValueError("No model to save")

        encoder_path = model_path.replace('_model.pkl', '_algo_encoder.pkl')

        joblib.dump(self.model, model_path)
        joblib.dump(self.label_encoder, encoder_path)

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> None:
        """
        Train the recommender model.

        Args:
            X: Feature matrix.
            y: Labels (algorithm names).
            **kwargs: Additional RandomForestClassifier arguments.
        """
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)

        self.model = RandomForestClassifier(
            n_estimators=kwargs.get('n_estimators', 100),
            max_depth=kwargs.get('max_depth', 10),
            min_samples_split=kwargs.get('min_samples_split', 5),
            class_weight='balanced',
            random_state=kwargs.get('random_state', 42),
            n_jobs=-1
        )
        self.model.fit(X, y_encoded)

    def get_feature_importances(self) -> Dict[str, float]:
        """Get feature importance from trained model."""
        if self.model is None:
            raise ValueError("Model not trained")

        importances = self.model.feature_importances_
        feature_names = self.feature_extractor.get_feature_names()

        return {
            name: float(imp)
            for name, imp in zip(feature_names, importances)
        }

    def execute(
        self,
        tree: Union[BST, AVLTree],
        key: Any,
        algorithm: Optional[str] = None
    ) -> Dict:
        """
        Execute tree search using recommended or specified algorithm.

        Args:
            tree: Tree to search in.
            key: Key to search for.
            algorithm: Algorithm to use (None = auto-recommend).

        Returns:
            Dictionary with search results.
        """
        if algorithm is None:
            result = self.recommend(tree)
            algorithm = result['algorithm']

        if algorithm == 'bst_search':
            found, comparisons = bst_search(tree, key)
        elif algorithm == 'balanced_tree_search':
            found, comparisons = balanced_tree_search(tree, key)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        return {
            'algorithm': algorithm,
            'found': found,
            'comparisons': comparisons,
            'key': key,
        }
