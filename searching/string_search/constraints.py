"""
Correctness Constraints for String Search Algorithms
=====================================================

This module defines the theoretical constraints that determine when
each string search algorithm is valid and when it should NOT be used.

Constraint Philosophy:
- Naive Search: ALWAYS valid (universal fallback)
- Trie Search: Valid ONLY when:
  - Multiple patterns are provided, OR
  - Prefix queries are being performed

The ML model MUST respect these constraints. Invalid algorithms
should NEVER be recommended.

Research Notes:
- Trie has O(Σ|patterns|) preprocessing cost
- For single pattern, naive search avoids preprocessing overhead
- Prefix queries benefit from trie's structure inherently

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Dict, Set


# Correctness constraint definitions
ALGORITHM_CONSTRAINTS = {
    'naive_string_search': {
        'requires_sorted': False,
        'requires_multiple_patterns': False,
        'requires_prefix_query': False,
        'always_valid': True,
        'description': 'Works on any text/pattern combination',
    },
    'trie_search': {
        'requires_sorted': False,
        'requires_multiple_patterns': True,  # OR prefix query
        'requires_prefix_query': True,       # OR multiple patterns
        'always_valid': False,
        'description': 'Requires multiple patterns OR prefix-based queries',
    },
}


def is_algorithm_valid(
    algorithm: str,
    num_patterns: int = 1,
    is_prefix_query: bool = False
) -> bool:
    """
    Check if an algorithm is valid for given input characteristics.

    This function enforces correctness constraints strictly.
    An algorithm is invalid if it would produce incorrect results
    or is theoretically inappropriate.

    Args:
        algorithm: Algorithm name to check.
        num_patterns: Number of patterns to search.
        is_prefix_query: Whether prefix matching is required.

    Returns:
        True if algorithm is valid, False otherwise.

    Example:
        >>> is_algorithm_valid('trie_search', num_patterns=5)
        True
        >>> is_algorithm_valid('trie_search', num_patterns=1, is_prefix_query=False)
        False
    """
    if algorithm not in ALGORITHM_CONSTRAINTS:
        return False

    constraints = ALGORITHM_CONSTRAINTS[algorithm]

    # Always valid algorithms
    if constraints['always_valid']:
        return True

    # Trie search: valid if multiple patterns OR prefix query
    if algorithm == 'trie_search':
        return num_patterns > 1 or is_prefix_query

    return True


def get_valid_string_algorithms(
    num_patterns: int = 1,
    is_prefix_query: bool = False
) -> List[str]:
    """
    Get list of valid algorithms for given input characteristics.

    This function returns only those algorithms that are theoretically
    valid for the given input constraints.

    Args:
        num_patterns: Number of patterns to search.
        is_prefix_query: Whether prefix matching is required.

    Returns:
        List of valid algorithm names.

    Example:
        >>> get_valid_string_algorithms(num_patterns=1)
        ['naive_string_search']
        >>> get_valid_string_algorithms(num_patterns=5)
        ['naive_string_search', 'trie_search']
    """
    valid = []
    for algo in ALGORITHM_CONSTRAINTS:
        if is_algorithm_valid(algo, num_patterns, is_prefix_query):
            valid.append(algo)
    return valid


def get_invalid_algorithms(
    num_patterns: int = 1,
    is_prefix_query: bool = False
) -> Dict[str, str]:
    """
    Get invalid algorithms with explanations of why they're invalid.

    Useful for the Failure Mode Explorer feature.

    Args:
        num_patterns: Number of patterns to search.
        is_prefix_query: Whether prefix matching is required.

    Returns:
        Dictionary mapping invalid algorithm names to explanations.
    """
    invalid = {}

    for algo, constraints in ALGORITHM_CONSTRAINTS.items():
        if not is_algorithm_valid(algo, num_patterns, is_prefix_query):
            if algo == 'trie_search':
                invalid[algo] = (
                    "Trie search requires either multiple patterns or prefix queries. "
                    f"Current: {num_patterns} pattern(s), prefix_query={is_prefix_query}. "
                    "Using trie for single exact pattern search adds unnecessary "
                    "O(m) preprocessing overhead without benefit."
                )

    return invalid


def explain_constraint_violation(
    algorithm: str,
    num_patterns: int = 1,
    is_prefix_query: bool = False
) -> str:
    """
    Explain why a specific algorithm violates constraints.

    Args:
        algorithm: The algorithm that violates constraints.
        num_patterns: Number of patterns.
        is_prefix_query: Whether prefix matching is required.

    Returns:
        Human-readable explanation of the violation.
    """
    if is_algorithm_valid(algorithm, num_patterns, is_prefix_query):
        return f"{algorithm} is valid for these inputs."

    if algorithm == 'trie_search':
        reasons = []
        if num_patterns <= 1:
            reasons.append("only one pattern provided (trie preprocessing overhead not justified)")
        if not is_prefix_query:
            reasons.append("not a prefix query (trie's prefix structure not utilized)")

        return (
            f"Trie Search is INVALID because: {', '.join(reasons)}. "
            f"For single exact pattern matching, naive search is more efficient "
            f"as it avoids O(m) preprocessing cost."
        )

    return f"{algorithm} is invalid for unknown reasons."


# Theoretical complexity analysis for algorithm selection
COMPLEXITY_ANALYSIS = {
    'naive_string_search': {
        'preprocessing': 'O(1)',
        'search': 'O(nm)',
        'space': 'O(1)',
        'when_optimal': 'Single short pattern, one-time search',
    },
    'trie_search': {
        'preprocessing': 'O(Σ|patterns|)',
        'search': 'O(m)',  # Per pattern after preprocessing
        'space': 'O(Σ|patterns| * alphabet)',
        'when_optimal': 'Multiple patterns, prefix queries, repeated searches',
    },
}
