"""
Input Validation Utilities
==========================

This module provides validation functions for arrays and graphs to ensure
they meet the requirements for algorithm recommendation and execution.

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Dict, Any, Tuple, Union, Optional
import math


def validate_array(arr: List[Union[int, float]],
                   min_size: int = 1,
                   allow_empty: bool = False) -> Tuple[bool, Optional[str]]:
    """
    Validate an array for use in sorting/searching algorithms.

    Args:
        arr: The array to validate.
        min_size: Minimum required array size.
        allow_empty: Whether to allow empty arrays.

    Returns:
        A tuple of (is_valid, error_message).
        If valid, error_message is None.

    Example:
        >>> valid, error = validate_array([1, 2, 3])
        >>> print(valid)
        True
        >>> valid, error = validate_array([])
        >>> print(error)
        'Array is empty'
    """
    if arr is None:
        return False, "Array is None"

    if not isinstance(arr, (list, tuple)):
        return False, f"Expected list or tuple, got {type(arr).__name__}"

    if len(arr) == 0:
        if allow_empty:
            return True, None
        return False, "Array is empty"

    if len(arr) < min_size:
        return False, f"Array size {len(arr)} is less than minimum {min_size}"

    # Check that all elements are comparable numbers
    for i, elem in enumerate(arr):
        if not isinstance(elem, (int, float)):
            return False, f"Element at index {i} is not a number: {type(elem).__name__}"
        if isinstance(elem, float) and (math.isnan(elem) or math.isinf(elem)):
            return False, f"Element at index {i} is NaN or Inf"

    return True, None


def validate_graph(graph: Dict[Any, List[Tuple[Any, float]]],
                   require_weighted: bool = False,
                   allow_negative: bool = True) -> Tuple[bool, Optional[str]]:
    """
    Validate a graph represented as an adjacency list.

    Graph format: {node: [(neighbor, weight), ...], ...}
    For unweighted graphs, weight can be 1.0 for all edges.

    Args:
        graph: Adjacency list representation of the graph.
        require_weighted: If True, all edges must have non-unit weights.
        allow_negative: Whether negative edge weights are allowed.

    Returns:
        A tuple of (is_valid, error_message).
        If valid, error_message is None.

    Example:
        >>> graph = {0: [(1, 1.0), (2, 2.0)], 1: [(2, 1.0)], 2: []}
        >>> valid, error = validate_graph(graph)
        >>> print(valid)
        True
    """
    if graph is None:
        return False, "Graph is None"

    if not isinstance(graph, dict):
        return False, f"Expected dict, got {type(graph).__name__}"

    if len(graph) == 0:
        return False, "Graph is empty"

    all_nodes = set(graph.keys())

    for node, edges in graph.items():
        if not isinstance(edges, (list, tuple)):
            return False, f"Edges for node {node} should be a list"

        for edge in edges:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                return False, f"Edge format should be (neighbor, weight), got {edge}"

            neighbor, weight = edge

            if neighbor not in all_nodes:
                return False, f"Edge target {neighbor} is not a valid node"

            if not isinstance(weight, (int, float)):
                return False, f"Edge weight must be numeric, got {type(weight).__name__}"

            if not allow_negative and weight < 0:
                return False, f"Negative weight {weight} not allowed"

            if isinstance(weight, float) and (math.isnan(weight) or math.isinf(weight)):
                return False, f"Edge weight is NaN or Inf"

    return True, None


def is_array_sorted(arr: List[Union[int, float]],
                    ascending: bool = True) -> bool:
    """
    Check if an array is sorted.

    Args:
        arr: The array to check.
        ascending: If True, check for ascending order; else descending.

    Returns:
        True if the array is sorted in the specified order.

    Example:
        >>> is_array_sorted([1, 2, 3, 4])
        True
        >>> is_array_sorted([4, 3, 2, 1])
        False
        >>> is_array_sorted([4, 3, 2, 1], ascending=False)
        True
    """
    if len(arr) <= 1:
        return True

    if ascending:
        return all(arr[i] <= arr[i + 1] for i in range(len(arr) - 1))
    else:
        return all(arr[i] >= arr[i + 1] for i in range(len(arr) - 1))


def has_duplicates(arr: List[Union[int, float]]) -> bool:
    """
    Check if an array contains duplicate elements.

    Args:
        arr: The array to check.

    Returns:
        True if duplicates exist.

    Example:
        >>> has_duplicates([1, 2, 3, 2])
        True
        >>> has_duplicates([1, 2, 3, 4])
        False
    """
    return len(arr) != len(set(arr))
