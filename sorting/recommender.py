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
    ML-based sorting algorithm recommender with regime-aware correction.

    This class provides intelligent algorithm selection based on automatic
    feature extraction and machine learning. It combines data-driven
    predictions with theoretical constraints.

    The recommender includes a **regime-aware correction layer** that adapts
    the blending between empirical (ML) and theoretical scores based on
    input size. This addresses the finite-size asymptotic mismatch: for
    small arrays (n < 50), constant-factor dominance makes O(n²) algorithms
    like Insertion Sort empirically faster than O(n log n) algorithms, even
    though asymptotic theory favors the latter.

    Correction mechanism:
        α(n) = n / (n + k),  where k = 200 (crossover constant)
        final_score = (1 - α(n)) * empirical + α(n) * theoretical

        - Small n → α ≈ 0 → empirical (ML) dominates
        - Large n → α ≈ 1 → theoretical dominates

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
        CROSSOVER_K: Crossover constant for adaptive alpha (default 200).
        SMALL_N_THRESHOLD: Hard override threshold for small arrays (default 40).
    """

    # ── Regime-aware correction constants ───────────────────────────────
    # k controls the crossover point where empirical and theoretical
    # contributions are equal (α = 0.5 when n = k).
    CROSSOVER_K: int = 200

    # Maximum value α(n) can reach.  This prevents the theoretical prior
    # from completely overriding the ML model for large arrays.  The
    # correction layer's purpose is to fix the *small-n bias* — for large
    # n the trained model already captures the relevant structure (e.g.
    # merge sort is better for reverse-sorted or high-duplicate inputs).
    # Capping α preserves the ML model's learned nuance at scale.
    MAX_ALPHA: float = 0.35

    # Below this size, Insertion Sort receives a hard priority boost.
    # Rationale: constant-factor dominance of simple algorithms for tiny n.
    SMALL_N_THRESHOLD: int = 40

    # Theoretical prior scores per algorithm, derived from asymptotic
    # analysis and algorithmic properties.  These are *relative* scores
    # used only inside the correction layer – they do NOT modify the
    # trained model.
    #
    # DESIGN NOTE: The `general` scores for all O(n log n) algorithms are
    # intentionally kept *equal* (0.20).  The theoretical prior should NOT
    # pick a winner among O(n log n) algorithms for large arrays — that is
    # the ML model's job.  The prior only differentiates meaningfully in
    # the small-n and sorted-input regimes via bonuses.
    _THEORETICAL_PRIORS: Dict[str, Dict[str, float]] = {
        'insertion_sort': {
            'small_bonus': 0.45,    # O(n²) but tiny constant factor
            'sorted_bonus': 0.40,   # Adaptive: O(n) on sorted input
            'general': 0.05,        # Poor for large random arrays
        },
        'selection_sort': {
            'small_bonus': 0.20,    # Simple but always O(n²)
            'sorted_bonus': 0.05,
            'general': 0.02,
        },
        'merge_sort': {
            'small_bonus': 0.10,
            'sorted_bonus': 0.15,
            'general': 0.20,        # O(n log n) — equal prior among peers
        },
        'quick_sort': {
            'small_bonus': 0.10,
            'sorted_bonus': 0.10,
            'general': 0.20,        # O(n log n) — equal prior among peers
        },
        'heap_sort': {
            'small_bonus': 0.05,
            'sorted_bonus': 0.05,
            'general': 0.20,        # O(n log n) — equal prior among peers
        },
    }

    def __init__(self):
        """Initialize the recommender with feature extractor."""
        self.model: Optional[RandomForestClassifier] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_extractor = SortingFeatureExtractor()
        self.algorithm_names: List[str] = list(SORTING_ALGORITHMS.keys())

    # ── Adaptive alpha helpers ──────────────────────────────────────────

    def _adaptive_alpha(self, n: int) -> float:
        """
        Compute regime-aware blending coefficient α(n).

        α(n) = min( n / (n + k),  MAX_ALPHA )

        where k = CROSSOVER_K (default 200), MAX_ALPHA = 0.35.

        Interpretation:
          - n ≪ k  →  α ≈ 0     →  empirical (ML) dominates.
          - n = k  →  α = 0.35  →  capped; ML still has majority weight.
          - n ≫ k  →  α = 0.35  →  capped; ML retains ≥ 65% influence.

        The cap (MAX_ALPHA) is critical: without it, α → 1 for large n
        and the theoretical prior would fully override the trained model.
        Since the ML model already handles large-array differentiation
        well (e.g. merge sort for reverse-sorted, quick sort for random),
        we only want the theoretical prior to act as a *soft correction*,
        never a replacement.

        This addresses the *finite-size asymptotic mismatch*: asymptotic
        complexity (O-notation) only describes behaviour as n → ∞.  For
        small n, constant factors, cache effects, and branch-prediction
        patterns make simple O(n²) algorithms (Insertion Sort) empirically
        faster than O(n log n) algorithms (Quick/Merge Sort).  A fixed α
        ignores this and lets theoretical priors override the ML model even
        when the empirical signal is more trustworthy.

        Args:
            n: Array length.

        Returns:
            Blending coefficient in [0, MAX_ALPHA].
        """
        raw_alpha = n / (n + self.CROSSOVER_K)
        return min(raw_alpha, self.MAX_ALPHA)

    def _theoretical_score(
        self, algo: str, features: Dict[str, float], n: int
    ) -> float:
        """
        Compute a theoretical desirability score for *algo* given features.

        The score is a soft prior derived from algorithmic theory:
          - Small arrays favour low-overhead algorithms (Insertion Sort).
          - Sorted / nearly-sorted arrays favour adaptive algorithms.
          - Large, random arrays favour O(n log n) algorithms.

        These priors are **not** learned; they encode textbook knowledge.

        Args:
            algo: Algorithm name (e.g. 'insertion_sort').
            features: Feature dict from the extractor.
            n: Array length.

        Returns:
            Score in [0, 1] (higher is better).
        """
        priors = self._THEORETICAL_PRIORS.get(algo, {})
        score = priors.get('general', 0.10)

        # Small-n bonus: constant-factor dominance regime
        if n <= self.SMALL_N_THRESHOLD:
            score += priors.get('small_bonus', 0.0)

        # Sorted / nearly-sorted bonus: adaptive algorithms shine
        if features.get('is_nearly_sorted', 0.0) == 1.0:
            score += priors.get('sorted_bonus', 0.0)

        return min(score, 1.0)

    # ── Main recommendation entry point ──────────────────────────────

    def recommend(
        self,
        arr: List[Union[int, float]],
        return_probabilities: bool = False
    ) -> Dict:
        """
        Recommend the best sorting algorithm for a raw input array.

        Pipeline:
        1. Extract features automatically from the array.
        2. Obtain ML probability distribution (empirical scores).
        3. Compute theoretical prior scores.
        4. Blend via regime-aware adaptive alpha:
               α(n) = n / (n + k)
               final = (1 − α) · empirical  +  α · theoretical
        5. Apply small-n safety override (n ≤ 40 → hard-prioritize
           Insertion Sort unless the array is reverse-sorted or theory
           overwhelmingly disagrees).
        6. Select the algorithm with the highest final score.

        **Why regime-aware blending?**
        Standard hybrid scoring uses a fixed α for all inputs.  This
        causes O(n log n) algorithms (Quick/Merge) to dominate even for
        very small arrays where Insertion Sort is empirically faster due
        to *constant-factor dominance*: lower overhead, better cache
        behaviour, and fewer branch mispredictions.  The adaptive α lets
        the empirical ML signal dominate when it is most reliable (small
        n) and defers to asymptotic theory for large n.

        Args:
            arr: Raw input array to be sorted.
            return_probabilities: Whether to include probability distribution.

        Returns:
            Dictionary containing:
            - 'algorithm': Name of the recommended algorithm
            - 'explanation': Human-readable explanation
            - 'features': Extracted features (for debugging)
            - 'probabilities': (optional) Blended probability per algorithm

        Raises:
            ValueError: If model is not loaded or array is invalid.
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        if not arr:
            raise ValueError("Cannot recommend for empty array")

        # ── Step 1: Feature extraction ──────────────────────────────
        features = self.feature_extractor.extract(arr)
        feature_vector = self.feature_extractor.to_vector(features)
        n = len(arr)

        # ── Step 2: Empirical (ML) scores ───────────────────────────
        X = np.array([feature_vector])
        ml_probabilities = self.model.predict_proba(X)[0]

        # Map class indices → algorithm names
        empirical_scores: Dict[str, float] = {}
        for idx, prob in enumerate(ml_probabilities):
            algo_name = self.label_encoder.inverse_transform([idx])[0]
            empirical_scores[algo_name] = float(prob)

        # ── Step 3: Theoretical prior scores ────────────────────────
        theoretical_scores: Dict[str, float] = {
            algo: self._theoretical_score(algo, features, n)
            for algo in empirical_scores
        }

        # Normalise theoretical scores to sum to 1 for fair blending
        theo_total = sum(theoretical_scores.values())
        if theo_total > 0:
            theoretical_scores = {
                k: v / theo_total for k, v in theoretical_scores.items()
            }

        # ── Step 4: Regime-aware adaptive blending ──────────────────
        #
        #   α(n) = n / (n + k),  k = 200
        #
        # Small n  →  α ≈ 0  →  ML (empirical) dominates.
        # Large n  →  α ≈ 1  →  theory dominates.
        #
        # This corrects the bias toward O(n log n) algorithms for small
        # arrays without retraining the model.
        alpha = self._adaptive_alpha(n)

        final_scores: Dict[str, float] = {}
        for algo in empirical_scores:
            emp = empirical_scores[algo]
            theo = theoretical_scores.get(algo, 0.0)
            final_scores[algo] = (1.0 - alpha) * emp + alpha * theo

        # ── Step 5: Small-n safety override ─────────────────────────
        #
        # For very small arrays (n ≤ 40), Insertion Sort is almost
        # always the fastest algorithm in practice due to:
        #   - Minimal function-call / recursion overhead
        #   - Excellent cache locality (sequential access)
        #   - Adaptive: O(n) on already-sorted input
        #
        # We hard-prioritize it UNLESS:
        #   (a) the array is reverse-sorted (worst case for Insertion Sort)
        #   (b) theoretical score of another algorithm is overwhelmingly
        #       better (> 2× the theoretical score of Insertion Sort),
        #       indicating a strong theoretical reason to prefer it.
        if n <= self.SMALL_N_THRESHOLD:
            is_reverse = features.get('is_reverse_sorted', 0.0) == 1.0
            insertion_theo = theoretical_scores.get('insertion_sort', 0.0)

            # Check if any competitor has an overwhelming theoretical edge
            overwhelming_competitor = any(
                theoretical_scores.get(a, 0.0) > 2.0 * insertion_theo
                for a in empirical_scores if a != 'insertion_sort'
            )

            if not is_reverse and not overwhelming_competitor:
                # Boost insertion_sort to be the clear winner.
                # We set its final score to max(current scores) + margin.
                current_max = max(final_scores.values())
                final_scores['insertion_sort'] = current_max + 0.10

        # ── Step 6: Select best algorithm ───────────────────────────
        algorithm = max(final_scores, key=final_scores.get)

        # Generate explanation
        explanation = self._generate_explanation(algorithm, features)

        result = {
            'algorithm': algorithm,
            'explanation': explanation,
            'features': features,
            'feature_summary': self.feature_extractor.explain_features(features),
            'adaptive_alpha': round(alpha, 4),
            'array_size': n,
        }

        if return_probabilities:
            # Return the blended scores (normalised) as probabilities
            score_total = sum(final_scores.values())
            prob_dict = {
                k: round(v / score_total, 4) if score_total > 0 else 0.0
                for k, v in final_scores.items()
            }
            result['probabilities'] = prob_dict

        return result

    # ── Complexity class metadata (used only for explanation generation) ──
    _QUADRATIC_ALGOS = frozenset({'insertion_sort', 'selection_sort'})
    _NLOGN_ALGOS = frozenset({'merge_sort', 'quick_sort', 'heap_sort'})

    # Size ceiling below which the finite-size justification is appended.
    _EXPLANATION_SMALL_N = 50

    def _generate_explanation(
        self,
        algorithm: str,
        features: Dict[str, float]
    ) -> str:
        """
        Generate a human-readable explanation for the recommendation.

        The explanation connects the array characteristics to the algorithm
        selection decision.  When the system selects a quadratic algorithm
        (e.g. Insertion Sort) for a small array despite the existence of
        O(n log n) alternatives with lower theoretical operation counts,
        a **finite-size justification block** is appended.  This block
        explains why constant-factor dominance makes the quadratic choice
        faster in practice for small n.

        Args:
            algorithm: The recommended algorithm.
            features: Extracted features.

        Returns:
            Explanation string (may contain HTML line-break tags for
            structured rendering in the web UI).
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

        base = f"Array is {reason_str} → {algo_display} selected ({algo_reason})."

        # ── Finite-size justification block ─────────────────────────
        #
        # Detect the "asymptotic mismatch" regime:
        #   • The selected algorithm has O(n²) average complexity.
        #   • The array is small (n ≤ 50).
        #   • At least one O(n log n) alternative exists (always true
        #     for this system, but checked explicitly for robustness).
        #
        # In this regime the user sees theoretical operations like
        # n log n ≈ 147 vs n² ≈ 900 and may question the choice.
        # The justification explains why the quadratic algorithm is
        # still expected to run faster in wall-clock time.

        n = self._n_from_features(features)

        if (algorithm in self._QUADRATIC_ALGOS
                and n is not None
                and n <= self._EXPLANATION_SMALL_N
                and bool(self._NLOGN_ALGOS)):

            import math
            n_log_n = int(n * math.log2(n)) if n > 1 else n
            n_sq = n * n

            justification = (
                f"<br><br>"
                f"<strong>Why {algo_display} despite higher theoretical operations?</strong>"
                f"<br>"
                f"For n = {n}, theoretical estimates are "
                f"n log n ≈ {n_log_n:,} vs n² ≈ {n_sq:,}. "
                f"However, asymptotic complexity (Big-O) only describes "
                f"growth rate — it hides constant factors that dominate "
                f"actual runtime at small input sizes."
                f"<br><br>"
                f"<em>Constant-factor advantages of {algo_display}:</em>"
                f"<ul style='margin-top:4px;margin-bottom:4px'>"
                f"<li><strong>Tight inner loop</strong> — a single comparison "
                f"+ shift per iteration with no function-call overhead.</li>"
                f"<li><strong>Zero recursion cost</strong> — O(n log n) "
                f"algorithms (Quick Sort, Merge Sort) incur stack frames, "
                f"parameter passing, and return overhead at every recursive call.</li>"
                f"<li><strong>Cache locality</strong> — sequential memory access "
                f"keeps data in L1/L2 cache; recursive partitioning or merging "
                f"scatters access patterns.</li>"
                f"<li><strong>No auxiliary memory</strong> — Merge Sort "
                f"allocates O(n) temporary space; the allocation + copy cost "
                f"alone can exceed the entire runtime of {algo_display} "
                f"for small n.</li>"
                f"</ul>"
                f"This is consistent with industry practice: hybrid sorts such "
                f"as <em>Timsort</em> (Python, Java) and <em>Introsort</em> "
                f"(C++ STL) switch to Insertion Sort for sub-arrays below "
                f"n ≈ 16–64 precisely because of this constant-factor crossover."
                f"<br><br>"
                f"<strong>Conclusion:</strong> Despite a higher theoretical "
                f"operation count, {algo_display} is expected to execute "
                f"faster in wall-clock time for n = {n}."
            )
            base += justification

        return base

    @staticmethod
    def _n_from_features(features: Dict[str, float]) -> Optional[int]:
        """
        Recover the approximate array size *n* from extracted features.

        The feature 'size_log' is computed as:
            size_log = log10(n + 1) / log10(LARGE_THRESHOLD + 1)

        where LARGE_THRESHOLD = 10000.  Inverting:
            n ≈ 10^(size_log * log10(10001)) - 1

        Returns None if the feature is missing.
        """
        size_log = features.get('size_log')
        if size_log is None:
            return None
        import math
        log10_max = math.log10(10_001)  # LARGE_THRESHOLD + 1 = 10001
        n = int(round(10 ** (size_log * log10_max) - 1))
        return max(n, 1)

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
