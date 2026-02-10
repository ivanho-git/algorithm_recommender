"""
Sorting Algorithm Recommender
=============================

This module provides the ML-based sorting algorithm recommender that selects
the optimal algorithm for a given raw input array.

The recommender:
1. Extracts features automatically from the raw array
2. Uses a trained RandomForest classifier to predict the best algorithm
3. Provides human-readable explanations for its recommendations

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import joblib
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from .features import SortingFeatureExtractor
from .algorithms import SORTING_ALGORITHMS, ALGORITHM_PROPERTIES


class SortingRecommender:
    """
    ML-based sorting algorithm recommender.

    This class provides intelligent algorithm selection based on automatic
    feature extraction and machine learning. It combines data-driven
    predictions with theoretical constraints.

    Usage:
        # Initialize and load model
        recommender = SortingRecommender()
        recommender.load_model('models/sorting_model.pkl')

        # Get recommendation for raw array
        result = recommender.recommend([5, 2, 8, 1, 9, 3, 7])
        print(result['algorithm'])
        print(result['explanation'])

    Attributes:
        model: Trained RandomForestClassifier.
        label_encoder: Encoder for algorithm names.
        feature_extractor: Automatic feature extractor.
    """

    def __init__(self):
        """Initialize the recommender with feature extractor."""
        self.model: Optional[RandomForestClassifier] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_extractor = SortingFeatureExtractor()
        self.algorithm_names: List[str] = list(SORTING_ALGORITHMS.keys())

    def recommend(
        self,
        arr: List[Union[int, float]],
        return_probabilities: bool = False
    ) -> Dict:
        """
        Recommend the best sorting algorithm for a raw input array.

        This is the main inference method that:
        1. Extracts features automatically from the array
        2. Uses the ML model to predict the best algorithm
        3. Generates a human-readable explanation

        Args:
            arr: Raw input array to be sorted.
            return_probabilities: Whether to include probability distribution.

        Returns:
            Dictionary containing:
            - 'algorithm': Name of the recommended algorithm
            - 'explanation': Human-readable explanation
            - 'features': Extracted features (for debugging)
            - 'probabilities': (optional) Probability per algorithm

        Raises:
            ValueError: If model is not loaded or array is invalid.

        Example:
            >>> recommender = SortingRecommender()
            >>> recommender.load_model('models/sorting_model.pkl')
            >>> result = recommender.recommend([3, 1, 2, 1, 3])
            >>> print(result['algorithm'])
            'insertion_sort'
            >>> print(result['explanation'])
            'Array is small and nearly sorted → Insertion Sort selected.'
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        if not arr:
            raise ValueError("Cannot recommend for empty array")

        # Extract features automatically
        features = self.feature_extractor.extract(arr)
        feature_vector = self.feature_extractor.to_vector(features)

        # Predict using model
        X = np.array([feature_vector])
        prediction = self.model.predict(X)[0]
        algorithm = self.label_encoder.inverse_transform([prediction])[0]

        # Generate explanation
        explanation = self._generate_explanation(algorithm, features)

        result = {
            'algorithm': algorithm,
            'explanation': explanation,
            'features': features,
            'feature_summary': self.feature_extractor.explain_features(features)
        }

        if return_probabilities:
            probabilities = self.model.predict_proba(X)[0]
            prob_dict = {
                self.label_encoder.inverse_transform([i])[0]: float(prob)
                for i, prob in enumerate(probabilities)
            }
            result['probabilities'] = prob_dict

        return result

    def _generate_explanation(
        self,
        algorithm: str,
        features: Dict[str, float]
    ) -> str:
        """
        Generate a human-readable explanation for the recommendation.

        The explanation connects the array characteristics to the
        algorithm selection decision.

        Args:
            algorithm: The recommended algorithm.
            features: Extracted features.

        Returns:
            Explanation string.
        """
        reasons = []

        # Size-based reasoning
        if features['size_small'] == 1.0:
            reasons.append("small array")
        elif features['size_large'] == 1.0:
            reasons.append("large array")
        else:
            reasons.append("medium-sized array")

        # Sortedness-based reasoning
        if features['is_nearly_sorted'] == 1.0:
            reasons.append("nearly sorted")
        elif features['is_reverse_sorted'] == 1.0:
            reasons.append("reverse sorted")
        elif features['sortedness'] < 0.3:
            reasons.append("highly unsorted")

        # Duplicate-based reasoning
        if features['has_many_duplicates'] == 1.0:
            reasons.append("many duplicates")

        # Algorithm-specific explanations
        algo_explanations = {
            'insertion_sort': "efficient for small/sorted inputs",
            'selection_sort': "simple with minimal swaps",
            'merge_sort': "guaranteed O(n log n) performance",
            'quick_sort': "excellent average-case performance",
            'heap_sort': "in-place with guaranteed O(n log n)"
        }

        algo_display = algorithm.replace('_', ' ').title()
        reason_str = ", ".join(reasons)
        algo_reason = algo_explanations.get(algorithm, "")

        return f"Array is {reason_str} → {algo_display} selected ({algo_reason})."

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from the trained model.

        Returns:
            Dictionary mapping feature names to importance scores.

        Raises:
            ValueError: If model is not loaded.
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        importances = self.model.feature_importances_
        feature_names = self.feature_extractor.get_feature_names()

        return dict(zip(feature_names, importances))

    def save_model(self, filepath: str):
        """
        Save the trained model and encoder to disk.

        Args:
            filepath: Path to save the model.
        """
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")

        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'algorithm_names': self.algorithm_names,
            'feature_names': self.feature_extractor.get_feature_names()
        }

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str = None, models_dir: str = None):
        """
        Load a trained model from disk.

        Can load either:
        - Single model file (old format with pickle)
        - Model + encoder files (new format with joblib)

        Args:
            filepath: Path to the saved model file.
            models_dir: Directory containing model and encoder files.

        Raises:
            FileNotFoundError: If model file doesn't exist.
        """
        # Determine the model path
        if filepath is None and models_dir is None:
            # Default to models directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            models_dir = os.path.join(os.path.dirname(script_dir), 'models')

        if models_dir is not None:
            model_path = os.path.join(models_dir, 'sorting_model.pkl')
            encoder_path = os.path.join(models_dir, 'sorting_algo_encoder.pkl')
        else:
            model_path = filepath
            encoder_path = None

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Try loading with joblib (new format)
        try:
            model_data = joblib.load(model_path)

            # New format: model is nested in dict with metadata
            if isinstance(model_data, dict) and 'model' in model_data:
                self.model = model_data['model']

                # Load encoder from separate file or from model_data
                if encoder_path and os.path.exists(encoder_path):
                    encoder_data = joblib.load(encoder_path)
                    self.label_encoder = encoder_data['encoder']
                elif 'label_encoder' in model_data:
                    self.label_encoder = model_data['label_encoder']
                else:
                    # Create encoder from algorithm names
                    self.label_encoder = LabelEncoder()
                    self.label_encoder.fit(list(SORTING_ALGORITHMS.keys()))

                self.algorithm_names = model_data.get(
                    'algorithm_names',
                    list(SORTING_ALGORITHMS.keys())
                )
            else:
                # Old format compatibility
                self.model = model_data.get('model', model_data)
                self.label_encoder = model_data.get('label_encoder')
                self.algorithm_names = model_data.get(
                    'algorithm_names',
                    list(SORTING_ALGORITHMS.keys())
                )

            print(f"Model loaded from {model_path}")

        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

    def set_model(self, model: RandomForestClassifier, label_encoder: LabelEncoder):
        """
        Set the model directly (used after training).

        Args:
            model: Trained RandomForestClassifier.
            label_encoder: Fitted LabelEncoder.
        """
        self.model = model
        self.label_encoder = label_encoder

    def execute_recommendation(
        self,
        arr: List[Union[int, float]]
    ) -> Tuple[List[float], str, str]:
        """
        Get recommendation and execute the sorting algorithm.

        This is a convenience method that recommends and sorts in one call.

        Args:
            arr: Raw input array.

        Returns:
            Tuple of (sorted_array, algorithm_name, explanation).
        """
        result = self.recommend(arr)
        algorithm_func = SORTING_ALGORITHMS[result['algorithm']]
        sorted_arr = algorithm_func(arr)

        return sorted_arr, result['algorithm'], result['explanation']
