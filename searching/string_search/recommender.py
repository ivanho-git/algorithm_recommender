"""
String Search Algorithm Recommender
====================================

This module provides the ML-based string search algorithm recommender
with STRICT correctness constraints. The recommender will NEVER
recommend an invalid algorithm.

Correctness Guarantees:
- Naive String Search: Always valid (fallback)
- Trie Search: Only recommended if multiple patterns OR prefix query

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import joblib
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from .features import StringSearchFeatureExtractor
from .algorithms import STRING_SEARCH_ALGORITHMS, ALGORITHM_PROPERTIES
from .constraints import (
    get_valid_string_algorithms,
    is_algorithm_valid,
    get_invalid_algorithms,
    explain_constraint_violation
)


class StringSearchRecommender:
    """
    ML-based string search algorithm recommender with correctness constraints.

    This recommender ensures that only theoretically valid algorithms
    are recommended. It combines ML-based prediction with rule-based
    filtering to guarantee correctness.

    Key Design:
    1. Extract features from text and patterns
    2. Determine valid algorithms based on constraints
    3. Use ML to select best among valid options
    4. Never recommend invalid algorithm

    Usage:
        recommender = StringSearchRecommender()
        recommender.load_model('models/string_search_model.pkl')

        result = recommender.recommend("hello world", ["world", "hello"])
        print(result['algorithm'])  # e.g., 'trie_search'
    """

    def __init__(self):
        """Initialize the recommender."""
        self.model: Optional[RandomForestClassifier] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_extractor = StringSearchFeatureExtractor()
        self.algorithm_names: List[str] = list(STRING_SEARCH_ALGORITHMS.keys())

    def recommend(
        self,
        text: str,
        patterns: Union[str, List[str]],
        is_prefix_query: bool = False,
        return_probabilities: bool = False
    ) -> Dict:
        """
        Recommend the best string search algorithm for given input.

        This method:
        1. Extracts features automatically
        2. Determines valid algorithms (correctness constraints)
        3. Uses ML to select best among valid options
        4. NEVER recommends invalid algorithm

        Args:
            text: The text to search in.
            patterns: Single pattern or list of patterns.
            is_prefix_query: Whether this is a prefix-based search.
            return_probabilities: Whether to include probabilities.

        Returns:
            Dictionary containing:
            - 'algorithm': Recommended algorithm name
            - 'explanation': Why this algorithm was chosen
            - 'valid_algorithms': List of valid options
            - 'features': Extracted features
            - 'invalid_algorithms': Dict of invalid algos with reasons

        Raises:
            ValueError: If model not loaded or input invalid.
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        if not text:
            raise ValueError("Text cannot be empty")

        # Normalize patterns to list
        if isinstance(patterns, str):
            pattern_list = [patterns] if patterns else []
        else:
            pattern_list = [p for p in patterns if p]

        if not pattern_list:
            raise ValueError("At least one non-empty pattern required")

        num_patterns = len(pattern_list)

        # Extract features
        features = self.feature_extractor.extract(text, pattern_list, is_prefix_query)
        feature_vector = self.feature_extractor.to_vector(features)

        # Determine valid algorithms (STRICT correctness)
        valid_algorithms = get_valid_string_algorithms(num_patterns, is_prefix_query)
        invalid_algorithms = get_invalid_algorithms(num_patterns, is_prefix_query)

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
            predicted_algo = max(valid_probs, key=valid_probs.get) if valid_probs else 'naive_string_search'

        # Generate explanation
        explanation = self._generate_explanation(
            predicted_algo, features, valid_algorithms, num_patterns, is_prefix_query
        )

        result = {
            'algorithm': predicted_algo,
            'explanation': explanation,
            'valid_algorithms': valid_algorithms,
            'invalid_algorithms': invalid_algorithms,
            'features': features,
            'feature_summary': self.feature_extractor.explain_features(features),
            'num_patterns': num_patterns,
            'is_prefix_query': is_prefix_query,
        }

        # Add failure mode info if ML was overridden
        if original_prediction != predicted_algo:
            result['failure_mode'] = {
                'ml_prediction': original_prediction,
                'violation_reason': explain_constraint_violation(
                    original_prediction, num_patterns, is_prefix_query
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
        valid_algorithms: List[str],
        num_patterns: int,
        is_prefix_query: bool
    ) -> str:
        """Generate human-readable explanation for recommendation."""
        parts = []

        # Pattern count
        if num_patterns > 1:
            parts.append(f"{num_patterns} patterns provided")
        else:
            parts.append("single pattern")

        # Prefix query
        if is_prefix_query:
            parts.append("prefix query mode")

        # Text characteristics
        if features['text_length_log'] > 0.6:
            parts.append("long text")
        elif features['text_length_log'] < 0.3:
            parts.append("short text")

        # Common prefix
        if features['common_prefix_ratio'] > 0.3:
            parts.append("patterns share common prefix")

        # Algorithm choice reasoning
        if algorithm == 'naive_string_search':
            reason = "Naive Search selected (simple, no preprocessing overhead)"
        elif algorithm == 'trie_search':
            reason = "Trie Search selected (efficient for multiple patterns/prefix queries)"
        else:
            reason = f"{algorithm} selected"

        context = ", ".join(parts) if parts else "Standard input"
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
            models_dir: Directory containing models (uses default naming).
        """
        if model_path is None:
            if models_dir is None:
                models_dir = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                    'models'
                )
            model_path = os.path.join(models_dir, 'string_search_model.pkl')

        encoder_path = model_path.replace('_model.pkl', '_algo_encoder.pkl')

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(f"Encoder not found: {encoder_path}")

        self.model = joblib.load(model_path)
        self.label_encoder = joblib.load(encoder_path)

    def save_model(self, model_path: str) -> None:
        """
        Save trained model to disk.

        Args:
            model_path: Path to save model.
        """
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
            **kwargs: Additional arguments for RandomForestClassifier.
        """
        # Encode labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)

        # Train model
        self.model = RandomForestClassifier(
            n_estimators=kwargs.get('n_estimators', 100),
            max_depth=kwargs.get('max_depth', 12),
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
        text: str,
        patterns: Union[str, List[str]],
        algorithm: Optional[str] = None
    ) -> Dict:
        """
        Execute string search using recommended or specified algorithm.

        Args:
            text: Text to search in.
            patterns: Pattern(s) to search for.
            algorithm: Algorithm to use (None = auto-recommend).

        Returns:
            Dictionary with search results.
        """
        # Normalize patterns
        if isinstance(patterns, str):
            pattern_list = [patterns] if patterns else []
        else:
            pattern_list = [p for p in patterns if p]

        # Get algorithm recommendation if not specified
        if algorithm is None:
            result = self.recommend(text, pattern_list)
            algorithm = result['algorithm']

        # Execute search
        if algorithm == 'naive_string_search':
            results = {}
            for pattern in pattern_list:
                from .algorithms import naive_string_search
                results[pattern] = naive_string_search(text, pattern)
            return {
                'algorithm': algorithm,
                'results': results,
                'total_matches': sum(len(v) for v in results.values()),
            }

        elif algorithm == 'trie_search':
            from .algorithms import trie_search
            results = trie_search(text, pattern_list)
            return {
                'algorithm': algorithm,
                'results': results,
                'total_matches': sum(len(v) for v in results.values()),
            }

        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
