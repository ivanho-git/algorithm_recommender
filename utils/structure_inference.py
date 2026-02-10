"""
Structure Inference Layer
=========================

This module provides automatic detection and classification of input
data structures for routing to the correct algorithm recommender.

The inference is:
- Deterministic: Same input always gives same classification
- Explainable: Returns reasoning for classification
- Conservative: When uncertain, prefers more general structures

Supported Structure Types:
1. linear_array: Numeric arrays for sorting/searching
2. graph: Adjacency list/matrix representations
3. string: Text for pattern matching
4. tree: Tree structures (BST, AVL, etc.)

Research Notes:
- Structure inference must be fast (O(n) or better)
- Must not modify input data
- Returns confidence score for each possible type

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import Any, Dict, List, Tuple, Optional, Union
from enum import Enum
import re


class StructureType(Enum):
    """Enumeration of supported data structure types."""
    LINEAR_ARRAY = "linear_array"
    GRAPH = "graph"
    STRING = "string"
    TREE = "tree"
    UNKNOWN = "unknown"


class StructureInferenceResult:
    """
    Result of structure inference containing type and metadata.

    Attributes:
        structure_type: The inferred structure type.
        confidence: Confidence score [0, 1].
        reasoning: List of reasons supporting this classification.
        metadata: Additional information about the structure.
        alternative_types: Other possible types with lower confidence.
    """

    def __init__(
        self,
        structure_type: StructureType,
        confidence: float,
        reasoning: List[str],
        metadata: Optional[Dict] = None,
        alternative_types: Optional[List[Tuple[StructureType, float]]] = None
    ):
        self.structure_type = structure_type
        self.confidence = confidence
        self.reasoning = reasoning
        self.metadata = metadata or {}
        self.alternative_types = alternative_types or []

    def __repr__(self) -> str:
        return (
            f"StructureInferenceResult("
            f"type={self.structure_type.value}, "
            f"confidence={self.confidence:.2f})"
        )

    def to_dict(self) -> Dict:
        """Convert to dictionary representation."""
        return {
            'structure_type': self.structure_type.value,
            'confidence': self.confidence,
            'reasoning': self.reasoning,
            'metadata': self.metadata,
            'alternative_types': [
                {'type': t.value, 'confidence': c}
                for t, c in self.alternative_types
            ]
        }


class StructureInference:
    """
    Automatic structure type inference from raw input.

    This class provides deterministic, explainable classification
    of input data into supported structure types.

    Design Principles:
    - Fast: O(n) for arrays, O(V+E) for graphs
    - Deterministic: Same input → Same output
    - Explainable: Clear reasoning for each decision
    - Conservative: Prefers general types when uncertain

    Usage:
        inference = StructureInference()

        # Infer from data
        result = inference.infer([1, 2, 3, 4, 5])
        print(result.structure_type)  # LINEAR_ARRAY

        # Infer from problem statement
        result = inference.infer_from_problem("Find shortest path in graph")
        print(result.structure_type)  # GRAPH
    """

    def __init__(self):
        """Initialize structure inference engine."""
        # Keywords for problem statement inference
        self.problem_keywords = {
            StructureType.LINEAR_ARRAY: [
                'sort', 'arrange', 'order', 'array', 'list', 'elements',
                'ascending', 'descending', 'search in array', 'find element',
                'insertion sort', 'merge sort', 'quick sort', 'heap sort',
                'binary search', 'linear search'
            ],
            StructureType.GRAPH: [
                'graph', 'shortest path', 'nodes', 'edges', 'vertices',
                'bfs', 'dfs', 'dijkstra', 'bellman', 'network', 'connected',
                'traverse', 'path finding', 'weighted graph', 'adjacency'
            ],
            StructureType.STRING: [
                'string', 'pattern', 'substring', 'text', 'match',
                'trie', 'prefix', 'suffix', 'character', 'word',
                'find pattern', 'string search', 'autocomplete'
            ],
            StructureType.TREE: [
                'tree', 'bst', 'binary search tree', 'avl', 'red-black',
                'balanced tree', 'root', 'leaf', 'inorder', 'preorder',
                'postorder', 'tree search', 'height', 'depth'
            ],
        }

    def infer(self, data: Any) -> StructureInferenceResult:
        """
        Infer structure type from data.

        This is the main inference method that analyzes the input
        data structure and returns a classification.

        Args:
            data: The input data to classify.

        Returns:
            StructureInferenceResult with type, confidence, and reasoning.

        Example:
            >>> inference = StructureInference()
            >>> result = inference.infer([1, 2, 3, 4, 5])
            >>> result.structure_type
            StructureType.LINEAR_ARRAY
        """
        if data is None:
            return StructureInferenceResult(
                StructureType.UNKNOWN,
                0.0,
                ["Input is None"]
            )

        # Try each detector in order of specificity
        detectors = [
            self._detect_tree,
            self._detect_graph,
            self._detect_string,
            self._detect_linear_array,
        ]

        results = []
        for detector in detectors:
            result = detector(data)
            if result.confidence > 0:
                results.append(result)

        if not results:
            return StructureInferenceResult(
                StructureType.UNKNOWN,
                0.0,
                ["Could not classify input data"]
            )

        # Return highest confidence result
        results.sort(key=lambda r: r.confidence, reverse=True)
        best = results[0]

        # Add alternatives
        best.alternative_types = [
            (r.structure_type, r.confidence)
            for r in results[1:]
        ]

        return best

    def infer_from_problem(self, problem_statement: str) -> StructureInferenceResult:
        """
        Infer structure type from problem statement text.

        Uses keyword matching to classify the problem domain.

        Args:
            problem_statement: Natural language problem description.

        Returns:
            StructureInferenceResult with type and reasoning.
        """
        if not problem_statement:
            return StructureInferenceResult(
                StructureType.UNKNOWN,
                0.0,
                ["Empty problem statement"]
            )

        text = problem_statement.lower()
        scores = {}
        matched_keywords = {}

        for struct_type, keywords in self.problem_keywords.items():
            count = 0
            matches = []
            for keyword in keywords:
                if keyword in text:
                    count += 1
                    matches.append(keyword)
            scores[struct_type] = count
            matched_keywords[struct_type] = matches

        # Normalize scores
        total = sum(scores.values())
        if total == 0:
            return StructureInferenceResult(
                StructureType.UNKNOWN,
                0.0,
                ["No matching keywords found"]
            )

        # Find best match
        best_type = max(scores, key=scores.get)
        confidence = scores[best_type] / max(total, 1)

        reasoning = [
            f"Matched keywords: {', '.join(matched_keywords[best_type])}"
        ]

        result = StructureInferenceResult(
            best_type,
            min(1.0, confidence + 0.3),  # Boost confidence for keyword match
            reasoning,
            metadata={'matched_keywords': matched_keywords[best_type]}
        )

        # Add alternatives
        result.alternative_types = [
            (t, scores[t] / max(total, 1))
            for t in scores if t != best_type and scores[t] > 0
        ]

        return result

    def _detect_linear_array(self, data: Any) -> StructureInferenceResult:
        """Detect if data is a linear array."""
        # Check if it's a list or tuple
        if not isinstance(data, (list, tuple)):
            return StructureInferenceResult(StructureType.LINEAR_ARRAY, 0.0, [])

        if len(data) == 0:
            return StructureInferenceResult(
                StructureType.LINEAR_ARRAY,
                0.5,
                ["Empty list/tuple"]
            )

        # Check if elements are numeric
        numeric_count = sum(1 for x in data if isinstance(x, (int, float)))
        numeric_ratio = numeric_count / len(data)

        reasoning = []
        confidence = 0.0

        if numeric_ratio >= 0.8:
            confidence = 0.9
            reasoning.append(f"Contains {numeric_ratio*100:.0f}% numeric elements")
        elif numeric_ratio >= 0.5:
            confidence = 0.6
            reasoning.append(f"Contains {numeric_ratio*100:.0f}% numeric elements")
        else:
            # Check if it's a list of simple elements
            simple_count = sum(
                1 for x in data
                if isinstance(x, (int, float, str)) and not isinstance(x, dict)
            )
            if simple_count == len(data):
                confidence = 0.5
                reasoning.append("Contains simple elements")

        if confidence > 0:
            reasoning.append(f"Data is a {'list' if isinstance(data, list) else 'tuple'} with {len(data)} elements")

        return StructureInferenceResult(
            StructureType.LINEAR_ARRAY,
            confidence,
            reasoning,
            metadata={'size': len(data), 'numeric_ratio': numeric_ratio}
        )

    def _detect_graph(self, data: Any) -> StructureInferenceResult:
        """Detect if data is a graph structure."""
        if not isinstance(data, dict):
            return StructureInferenceResult(StructureType.GRAPH, 0.0, [])

        if len(data) == 0:
            return StructureInferenceResult(StructureType.GRAPH, 0.0, [])

        reasoning = []
        confidence = 0.0

        # Check for adjacency list format: {node: [(neighbor, weight), ...]}
        adj_list_count = 0
        for key, value in data.items():
            if isinstance(value, list):
                if len(value) == 0:
                    adj_list_count += 1
                elif all(
                    isinstance(item, tuple) and len(item) == 2
                    for item in value
                ):
                    adj_list_count += 1

        if adj_list_count == len(data):
            confidence = 0.95
            reasoning.append("Matches adjacency list format: {node: [(neighbor, weight), ...]}")

            # Count nodes and edges
            nodes = set(data.keys())
            edges = 0
            for neighbors in data.values():
                if isinstance(neighbors, list):
                    edges += len(neighbors)
                    for item in neighbors:
                        if isinstance(item, tuple) and len(item) >= 1:
                            nodes.add(item[0])

            return StructureInferenceResult(
                StructureType.GRAPH,
                confidence,
                reasoning,
                metadata={
                    'num_nodes': len(nodes),
                    'num_edges': edges,
                    'format': 'adjacency_list'
                }
            )

        # Check for simpler adjacency list: {node: [neighbors]}
        simple_adj_count = 0
        for key, value in data.items():
            if isinstance(value, list) and all(
                isinstance(item, (int, str)) for item in value
            ):
                simple_adj_count += 1

        if simple_adj_count == len(data):
            confidence = 0.8
            reasoning.append("Matches simple adjacency list format: {node: [neighbors]}")

            return StructureInferenceResult(
                StructureType.GRAPH,
                confidence,
                reasoning,
                metadata={'format': 'simple_adjacency_list'}
            )

        return StructureInferenceResult(StructureType.GRAPH, 0.0, [])

    def _detect_string(self, data: Any) -> StructureInferenceResult:
        """Detect if data is a string for pattern matching."""
        if isinstance(data, str):
            if len(data) > 0:
                return StructureInferenceResult(
                    StructureType.STRING,
                    0.9,
                    [f"Input is a string with {len(data)} characters"],
                    metadata={'length': len(data)}
                )
            else:
                return StructureInferenceResult(
                    StructureType.STRING,
                    0.5,
                    ["Input is an empty string"]
                )

        # Check for tuple of (text, pattern) or (text, [patterns])
        if isinstance(data, tuple) and len(data) >= 2:
            text, patterns = data[0], data[1]
            if isinstance(text, str):
                if isinstance(patterns, str):
                    return StructureInferenceResult(
                        StructureType.STRING,
                        0.95,
                        ["Input is (text, pattern) tuple"],
                        metadata={
                            'text_length': len(text),
                            'pattern_count': 1
                        }
                    )
                elif isinstance(patterns, list) and all(isinstance(p, str) for p in patterns):
                    return StructureInferenceResult(
                        StructureType.STRING,
                        0.95,
                        ["Input is (text, patterns) tuple"],
                        metadata={
                            'text_length': len(text),
                            'pattern_count': len(patterns)
                        }
                    )

        return StructureInferenceResult(StructureType.STRING, 0.0, [])

    def _detect_tree(self, data: Any) -> StructureInferenceResult:
        """Detect if data is a tree structure."""
        # Check for BST/AVLTree instances
        from searching.tree_search.algorithms import BST, AVLTree, TreeNode

        if isinstance(data, (BST, AVLTree)):
            tree_type = "BST" if isinstance(data, BST) else "AVL"
            return StructureInferenceResult(
                StructureType.TREE,
                1.0,
                [f"Input is a {tree_type} instance"],
                metadata={
                    'tree_type': tree_type,
                    'size': data.size,
                    'height': data.get_height()
                }
            )

        if isinstance(data, TreeNode):
            return StructureInferenceResult(
                StructureType.TREE,
                1.0,
                ["Input is a TreeNode instance"],
                metadata={'tree_type': 'TreeNode'}
            )

        # Check for dict representation of tree
        if isinstance(data, dict):
            if 'keys' in data and isinstance(data['keys'], list):
                if 'structure' in data and data['structure'] in ['bst', 'avl', 'tree']:
                    return StructureInferenceResult(
                        StructureType.TREE,
                        0.9,
                        ["Input is a tree dict with 'keys' and 'structure'"],
                        metadata={
                            'tree_type': data.get('structure', 'bst'),
                            'key_count': len(data['keys'])
                        }
                    )

        return StructureInferenceResult(StructureType.TREE, 0.0, [])

    def get_task_type(
        self,
        structure_type: StructureType,
        operation_hint: Optional[str] = None
    ) -> str:
        """
        Get the task type for routing to recommender.

        Args:
            structure_type: The inferred structure type.
            operation_hint: Optional hint about operation (sort, search, etc.)

        Returns:
            Task type string for routing.
        """
        if structure_type == StructureType.LINEAR_ARRAY:
            if operation_hint:
                hint = operation_hint.lower()
                if 'sort' in hint or 'arrange' in hint or 'order' in hint:
                    return 'sorting'
            return 'array_search'  # Default for arrays

        elif structure_type == StructureType.GRAPH:
            return 'graph_search'

        elif structure_type == StructureType.STRING:
            return 'string_search'

        elif structure_type == StructureType.TREE:
            return 'tree_search'

        return 'unknown'


# Module-level convenience function
_inference_engine = None

def get_inference_engine() -> StructureInference:
    """Get singleton inference engine instance."""
    global _inference_engine
    if _inference_engine is None:
        _inference_engine = StructureInference()
    return _inference_engine


def infer_structure(data: Any) -> StructureInferenceResult:
    """
    Convenience function to infer structure type.

    Args:
        data: Input data to classify.

    Returns:
        StructureInferenceResult.
    """
    return get_inference_engine().infer(data)


def infer_from_problem(problem_statement: str) -> StructureInferenceResult:
    """
    Convenience function to infer from problem statement.

    Args:
        problem_statement: Problem description text.

    Returns:
        StructureInferenceResult.
    """
    return get_inference_engine().infer_from_problem(problem_statement)
