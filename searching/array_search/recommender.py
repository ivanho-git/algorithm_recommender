"""
Array Search Algorithm Recommender
===================================

This module provides the ML-based array search algorithm recommender
with STRICT correctness constraints. The recommender will NEVER
recommend an invalid algorithm.

Correctness Guarantees:
- Linear Search: Always valid (fallback)
- Binary/Jump Search: Only recommended if array is sorted
- Exponential Search: Only recommended if sorted AND uniform

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import joblib
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from .features import ArraySearchFeatureExtractor
from .algorithms import ARRAY_SEARCH_ALGORITHMS, ALGORITHM_CONSTRAINTS, get_valid_algorithms


class ArraySearchRecommender:
    """
    ML-based array search algorithm recommender with correctness constraints.

    This recommender ensures that only theoretically valid algorithms
    are recommended. It combines ML-based prediction with rule-based
    filtering to guarantee correctness.

    Key Design:
    1. Extract features including sortedness and uniformity
    2. Determine valid algorithms based on constraints
    3. Use ML to select best among valid options
    4. Never recommend invalid algorithm

    Usage:
        recommender = ArraySearchRecommender()
        recommender.load_model('models/array_search_model.pkl')

        result = recommender.recommend([1, 2, 3, 4, 5], target=3)
        print(result['algorithm'])  # e.g., 'binary_search'
    """

    def __init__(self):
        """Initialize the recommender."""
        self.model: Optional[RandomForestClassifier] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_extractor = ArraySearchFeatureExtractor()
        self.algorithm_names: List[str] = list(ARRAY_SEARCH_ALGORITHMS.keys())

    def recommend(
        self,
        arr: List[Union[int, float]],
        target: Optional[Union[int, float]] = None,
        return_probabilities: bool = False
    ) -> Dict:
        """
        Recommend the best search algorithm for a raw input array.

        This method:
        1. Extracts features automatically
        2. Determines valid algorithms (correctness constraints)
        3. Uses ML to select best among valid options
        4. NEVER recommends invalid algorithm

        Args:
            arr: Raw input array.
            target: Target value to search for (optional, for execution).
            return_probabilities: Whether to include probabilities.

        Returns:
            Dictionary containing:
            - 'algorithm': Recommended algorithm name
            - 'explanation': Why this algorithm was chosen
            - 'valid_algorithms': List of valid options
            - 'features': Extracted features

        Raises:
            ValueError: If model not loaded or array invalid.
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        if not arr:
            raise ValueError("Cannot recommend for empty array")

        # Extract features
        features = self.feature_extractor.extract(arr)
        feature_vector = self.feature_extractor.to_vector(features)

        # Determine valid algorithms (STRICT correctness)
        is_sorted = features['is_sorted'] >= 0.5
        is_uniform = features['is_uniform'] >= 0.5
        valid_algorithms = get_valid_algorithms(is_sorted, is_uniform)
        
        # Filter to only include algorithms the model knows about
        model_algorithms = set(self.label_encoder.classes_)
        valid_algorithms = [a for a in valid_algorithms if a in model_algorithms]

        # Get ML prediction
        X = np.array([feature_vector])
        prediction = self.model.predict(X)[0]
        predicted_algo = self.label_encoder.inverse_transform([prediction])[0]

        # CRITICAL: Override if prediction is invalid
        if predicted_algo not in valid_algorithms:
            # Use ML probabilities to select best valid algorithm
            probabilities = self.model.predict_proba(X)[0]
            algo_probs = {
                self.label_encoder.inverse_transform([i])[0]: prob
                for i, prob in enumerate(probabilities)
            }

            # Select highest probability valid algorithm
            valid_probs = {a: algo_probs[a] for a in valid_algorithms if a in algo_probs}
            if valid_probs:
                predicted_algo = max(valid_probs, key=valid_probs.get)
            else:
                # Fallback to linear_search if no valid algorithm found
                predicted_algo = 'linear_search'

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
            # Filter to show only valid probabilities that exist in model
            result['probabilities'] = {
                a: prob_dict.get(a, 0.0) for a in valid_algorithms if a in prob_dict
            }

        return result

    def _generate_explanation(
        self,
        algorithm: str,
        features: Dict[str, float],
        valid_algorithms: List[str]
    ) -> str:
        """Generate human-readable explanation."""
        reasons = []

        # Size reasoning
        if features['size_small'] == 1.0:
            reasons.append("small array")
        elif features['size_large'] == 1.0:
            reasons.append("large array")
        else:
            reasons.append("medium-sized array")

        # Sortedness reasoning
        if features['is_sorted'] >= 0.5:
            reasons.append("sorted")
        else:
            reasons.append("unsorted")

        # Uniformity reasoning
        if features['is_uniform'] >= 0.5:
            reasons.append("uniformly distributed")

        # Validity context
        if len(valid_algorithms) == 1:
            validity_note = "(only valid option)"
        else:
            validity_note = f"(from {len(valid_algorithms)} valid options)"

        algo_display = algorithm.replace('_', ' ').title()
        reason_str = ", ".join(reasons)

        return f"Array is {reason_str} → {algo_display} selected {validity_note}."

    def execute_recommendation(
        self,
        arr: List[Union[int, float]],
        target: Union[int, float]
    ) -> Tuple[int, str, str]:
        """
        Get recommendation and execute the search.

        Args:
            arr: Input array.
            target: Value to search for.

        Returns:
            Tuple of (index, algorithm_name, explanation).
            Index is -1 if not found.
        """
        result = self.recommend(arr, target)
        algorithm_func = ARRAY_SEARCH_ALGORITHMS[result['algorithm']]
        index = algorithm_func(arr, target)

        return index, result['algorithm'], result['explanation']

    def save_model(self, filepath: str):
        """Save the trained model to disk using joblib."""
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
        Load a trained model from disk.

        Args:
            filepath: Path to model file.
            models_dir: Directory containing model and encoder files.
        """
        if filepath is None and models_dir is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            models_dir = os.path.join(os.path.dirname(os.path.dirname(script_dir)), 'models')

        if models_dir is not None:
            model_path = os.path.join(models_dir, 'array_search_model.pkl')
            encoder_path = os.path.join(models_dir, 'array_search_algo_encoder.pkl')
        else:
            model_path = filepath
            encoder_path = None

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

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
                self.label_encoder.fit(list(ARRAY_SEARCH_ALGORITHMS.keys()))

            self.algorithm_names = model_data.get('algorithm_names', list(ARRAY_SEARCH_ALGORITHMS.keys()))
        else:
            self.model = model_data.get('model', model_data)
            self.label_encoder = model_data.get('label_encoder')
            self.algorithm_names = model_data.get('algorithm_names', list(ARRAY_SEARCH_ALGORITHMS.keys()))

        print(f"Model loaded from {model_path}")

    def set_model(self, model: RandomForestClassifier, label_encoder: LabelEncoder):
        """Set the model directly (used after training)."""
        self.model = model
        self.label_encoder = label_encoder
