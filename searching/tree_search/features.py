"""
Feature Extraction for Tree Search Algorithms
==============================================

This module provides automatic feature extraction from tree structures
to enable ML-based tree search algorithm selection.

Features Extracted:
1. tree_height: Height of the tree (normalized)
2. balance_factor: Measure of tree balance [0, 1]
3. branching_factor: Average children per node
4. key_distribution_entropy: Entropy of key distribution
5. size_log: Normalized log of tree size
6. is_balanced: Binary flag for balanced tree
7. is_skewed: Binary flag for skewed tree

Research Notes:
- Balance factor is critical for algorithm validity
- Key distribution affects search patterns
- All features normalized to [0, 1] for ML

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import Dict, List, Optional, Any, Union
import math
from collections import Counter

from .algorithms import BST, AVLTree, TreeNode


class TreeSearchFeatureExtractor:
    """
    Extracts features from tree structures for search algorithm recommendation.

    This class automatically analyzes tree properties that determine
    which algorithms are valid and which are optimal.

    Key Features:
    - balance_factor: Critical - determines balanced tree search validity
    - tree_height: Affects worst-case complexity
    - size: Tree size for normalization

    Feature Descriptions:
    - tree_height_log: Log-normalized tree height
    - size_log: Log-normalized number of nodes
    - balance_factor: |left_height - right_height| / height
    - max_imbalance: Maximum imbalance at any node
    - branching_factor: Average number of children (for binary = 2)
    - key_entropy: Entropy of key distribution in levels
    - height_to_optimal_ratio: Actual height / optimal log2(n) height
    - is_balanced: 1 if balance_factor < threshold, 0 otherwise
    - is_skewed: 1 if severely unbalanced, 0 otherwise
    - left_heavy: 1 if left subtree taller, 0 otherwise

    Usage:
        extractor = TreeSearchFeatureExtractor()
        features = extractor.extract(bst)
        feature_vector = extractor.to_vector(features)
    """

    # Thresholds for balance classification
    BALANCE_THRESHOLD = 0.3  # Below this = balanced
    SKEW_THRESHOLD = 0.7     # Above this = skewed
    MAX_HEIGHT = 50          # For normalization
    MAX_SIZE = 100000        # For normalization

    def __init__(self):
        """Initialize the feature extractor with feature metadata."""
        self.feature_names = [
            'tree_height_log',
            'size_log',
            'balance_factor',
            'max_imbalance',
            'avg_depth',
            'height_to_optimal_ratio',
            'is_balanced',
            'is_skewed',
            'left_heavy',
            'right_heavy',
            'key_range_log',
            'key_entropy',
        ]

    def extract(
        self,
        tree: Union[BST, AVLTree, TreeNode, Dict],
        keys: Optional[List[Any]] = None
    ) -> Dict[str, float]:
        """
        Extract all features from a tree structure.

        This is the main method that computes all features automatically
        from the tree without any user-provided metadata.

        Args:
            tree: BST, AVLTree, TreeNode (root), or dict representation.
            keys: Optional list of keys if tree is dict.

        Returns:
            Feature dictionary.

        Raises:
            ValueError: If tree is empty or invalid.
        """
        # Convert input to standard form
        root, size = self._normalize_input(tree, keys)

        if root is None:
            raise ValueError("Cannot extract features from empty tree")

        # === Size Features ===
        size_log = math.log10(size + 1) / math.log10(self.MAX_SIZE)
        size_log = min(1.0, size_log)

        # === Height Features ===
        height = self._compute_height(root)
        tree_height_log = math.log10(height + 1) / math.log10(self.MAX_HEIGHT)
        tree_height_log = min(1.0, tree_height_log)

        # Optimal height for perfectly balanced tree
        optimal_height = math.log2(size + 1) if size > 0 else 1
        height_to_optimal_ratio = height / optimal_height if optimal_height > 0 else 1.0
        height_to_optimal_ratio = min(2.0, height_to_optimal_ratio) / 2.0  # Normalize to [0, 1]

        # === Balance Features ===
        left_height = self._compute_height(root.left) if root.left else 0
        right_height = self._compute_height(root.right) if root.right else 0

        if height > 0:
            balance_factor = abs(left_height - right_height) / height
        else:
            balance_factor = 0.0

        # Maximum imbalance at any node
        max_imbalance = self._compute_max_imbalance(root, height)

        # === Depth Features ===
        avg_depth = self._compute_avg_depth(root, size)
        avg_depth = min(1.0, avg_depth / self.MAX_HEIGHT)

        # === Classification Features ===
        is_balanced = 1.0 if balance_factor < self.BALANCE_THRESHOLD else 0.0
        is_skewed = 1.0 if balance_factor > self.SKEW_THRESHOLD else 0.0
        left_heavy = 1.0 if left_height > right_height else 0.0
        right_heavy = 1.0 if right_height > left_height else 0.0

        # === Key Distribution Features ===
        all_keys = self._collect_keys(root)

        if all_keys and all(isinstance(k, (int, float)) for k in all_keys):
            key_range = max(all_keys) - min(all_keys)
            key_range_log = math.log10(key_range + 1) / math.log10(1000001)
            key_range_log = min(1.0, key_range_log)
        else:
            key_range_log = 0.5  # Unknown/non-numeric

        key_entropy = self._compute_key_entropy(root)

        return {
            'tree_height_log': tree_height_log,
            'size_log': size_log,
            'balance_factor': balance_factor,
            'max_imbalance': max_imbalance,
            'avg_depth': avg_depth,
            'height_to_optimal_ratio': height_to_optimal_ratio,
            'is_balanced': is_balanced,
            'is_skewed': is_skewed,
            'left_heavy': left_heavy,
            'right_heavy': right_heavy,
            'key_range_log': key_range_log,
            'key_entropy': key_entropy,
        }

    def _normalize_input(
        self,
        tree: Union[BST, AVLTree, TreeNode, Dict],
        keys: Optional[List[Any]] = None
    ) -> tuple:
        """Normalize input to (root_node, size) tuple."""
        if isinstance(tree, BST):
            return tree.root, tree.size
        elif isinstance(tree, AVLTree):
            return tree.root, tree.size
        elif isinstance(tree, TreeNode):
            size = self._count_nodes(tree)
            return tree, size
        elif isinstance(tree, dict):
            if keys is None and 'keys' in tree:
                keys = tree['keys']
            if keys:
                bst = BST()
                for k in keys:
                    bst.insert(k)
                return bst.root, bst.size

        raise ValueError(f"Unsupported tree type: {type(tree)}")

    def _compute_height(self, node: Optional[TreeNode]) -> int:
        """Compute height of subtree."""
        if node is None:
            return 0
        return 1 + max(
            self._compute_height(node.left),
            self._compute_height(node.right)
        )

    def _count_nodes(self, node: Optional[TreeNode]) -> int:
        """Count nodes in subtree."""
        if node is None:
            return 0
        return 1 + self._count_nodes(node.left) + self._count_nodes(node.right)

    def _compute_max_imbalance(self, node: Optional[TreeNode], total_height: int) -> float:
        """Compute maximum imbalance ratio at any node."""
        if node is None or total_height == 0:
            return 0.0

        left_h = self._compute_height(node.left)
        right_h = self._compute_height(node.right)
        local_imbalance = abs(left_h - right_h) / total_height

        left_max = self._compute_max_imbalance(node.left, total_height)
        right_max = self._compute_max_imbalance(node.right, total_height)

        return max(local_imbalance, left_max, right_max)

    def _compute_avg_depth(self, root: Optional[TreeNode], size: int) -> float:
        """Compute average depth of all nodes."""
        if root is None or size == 0:
            return 0.0

        total_depth = self._sum_depths(root, 0)
        return total_depth / size

    def _sum_depths(self, node: Optional[TreeNode], depth: int) -> int:
        """Sum of depths of all nodes."""
        if node is None:
            return 0
        return depth + self._sum_depths(node.left, depth + 1) + self._sum_depths(node.right, depth + 1)

    def _collect_keys(self, node: Optional[TreeNode]) -> List[Any]:
        """Collect all keys in tree."""
        if node is None:
            return []
        return (
            self._collect_keys(node.left) +
            [node.key] +
            self._collect_keys(node.right)
        )

    def _compute_key_entropy(self, root: Optional[TreeNode]) -> float:
        """
        Compute entropy of key distribution across tree levels.

        Higher entropy = more evenly distributed across levels.
        Lower entropy = concentrated at certain levels.
        """
        if root is None:
            return 0.0

        # Count keys per level
        level_counts = []
        queue = [(root, 0)]

        while queue:
            node, level = queue.pop(0)
            while len(level_counts) <= level:
                level_counts.append(0)
            level_counts[level] += 1

            if node.left:
                queue.append((node.left, level + 1))
            if node.right:
                queue.append((node.right, level + 1))

        # Compute entropy
        total = sum(level_counts)
        if total == 0:
            return 0.0

        entropy = 0.0
        for count in level_counts:
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)

        # Normalize by max entropy (uniform distribution)
        max_entropy = math.log2(len(level_counts)) if len(level_counts) > 1 else 1.0
        return entropy / max_entropy if max_entropy > 0 else 0.0

    def to_vector(self, features: Dict[str, float]) -> List[float]:
        """Convert feature dictionary to ordered vector for ML."""
        return [features[name] for name in self.feature_names]

    def get_feature_names(self) -> List[str]:
        """Get ordered list of feature names."""
        return self.feature_names.copy()

    def explain_features(self, features: Dict[str, float]) -> Dict[str, str]:
        """Generate human-readable explanations of features."""
        explanations = {}

        # Size
        if features['size_log'] < 0.3:
            explanations['size'] = "Small tree"
        elif features['size_log'] < 0.6:
            explanations['size'] = "Medium tree"
        else:
            explanations['size'] = "Large tree"

        # Balance
        if features['is_balanced'] > 0.5:
            explanations['balance'] = "Well-balanced tree"
        elif features['is_skewed'] > 0.5:
            explanations['balance'] = "Severely skewed tree"
        else:
            explanations['balance'] = "Moderately unbalanced tree"

        # Height efficiency
        ratio = features['height_to_optimal_ratio'] * 2  # De-normalize
        if ratio < 1.2:
            explanations['efficiency'] = "Near-optimal height"
        elif ratio < 1.5:
            explanations['efficiency'] = "Acceptable height overhead"
        else:
            explanations['efficiency'] = "Significant height overhead"

        # Direction
        if features['left_heavy'] > 0.5:
            explanations['structure'] = "Left-heavy tree"
        elif features['right_heavy'] > 0.5:
            explanations['structure'] = "Right-heavy tree"
        else:
            explanations['structure'] = "Symmetric tree"

        return explanations
