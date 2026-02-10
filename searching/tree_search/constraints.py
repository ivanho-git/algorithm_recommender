"""
Correctness Constraints for Tree Search Algorithms
===================================================

This module defines the theoretical constraints that determine when
each tree search algorithm is valid and when it should NOT be used.

Constraint Philosophy:
- BST Search: ALWAYS valid on any BST (but may be O(n) on skewed trees)
- Balanced Tree Search: Valid ONLY when tree is sufficiently balanced

The ML model MUST respect these constraints. Using balanced tree search
on an unbalanced tree loses the O(log n) guarantee.

Research Notes:
- Balance factor threshold determines validity
- We use a conservative threshold to ensure correctness
- Skewed trees should always use basic BST search (honest about complexity)

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Dict


# Balance threshold: below this, balanced_tree_search is valid
BALANCE_THRESHOLD = 0.3

# Skew threshold: above this, tree is considered severely skewed
SKEW_THRESHOLD = 0.7


# Correctness constraint definitions
ALGORITHM_CONSTRAINTS = {
    'bst_search': {
        'requires_balance': False,
        'max_balance_factor': 1.0,  # Works on any tree
        'always_valid': True,
        'description': 'Works on any BST, complexity depends on height.',
    },
    'balanced_tree_search': {
        'requires_balance': True,
        'max_balance_factor': BALANCE_THRESHOLD,
        'always_valid': False,
        'description': 'Requires balanced tree for O(log n) guarantee.',
    },
}


def is_algorithm_valid(
    algorithm: str,
    balance_factor: float
) -> bool:
    """
    Check if an algorithm is valid for given tree balance.

    This function enforces correctness constraints strictly.
    Balanced tree search is only valid on balanced trees.

    Args:
        algorithm: Algorithm name to check.
        balance_factor: Balance factor of the tree [0, 1].

    Returns:
        True if algorithm is valid, False otherwise.

    Example:
        >>> is_algorithm_valid('balanced_tree_search', 0.1)
        True
        >>> is_algorithm_valid('balanced_tree_search', 0.5)
        False
    """
    if algorithm not in ALGORITHM_CONSTRAINTS:
        return False

    constraints = ALGORITHM_CONSTRAINTS[algorithm]

    # Always valid algorithms
    if constraints['always_valid']:
        return True

    # Check balance requirement
    if constraints['requires_balance']:
        return balance_factor <= constraints['max_balance_factor']

    return True


def get_valid_tree_algorithms(balance_factor: float) -> List[str]:
    """
    Get list of valid algorithms for given tree balance.

    Args:
        balance_factor: Balance factor of the tree [0, 1].

    Returns:
        List of valid algorithm names.

    Example:
        >>> get_valid_tree_algorithms(0.1)  # Balanced
        ['bst_search', 'balanced_tree_search']
        >>> get_valid_tree_algorithms(0.5)  # Unbalanced
        ['bst_search']
    """
    valid = []
    for algo in ALGORITHM_CONSTRAINTS:
        if is_algorithm_valid(algo, balance_factor):
            valid.append(algo)
    return valid


def get_invalid_algorithms(balance_factor: float) -> Dict[str, str]:
    """
    Get invalid algorithms with explanations.

    Useful for the Failure Mode Explorer feature.

    Args:
        balance_factor: Balance factor of the tree.

    Returns:
        Dictionary mapping invalid algorithm names to explanations.
    """
    invalid = {}

    for algo, constraints in ALGORITHM_CONSTRAINTS.items():
        if not is_algorithm_valid(algo, balance_factor):
            if algo == 'balanced_tree_search':
                invalid[algo] = (
                    f"Balanced tree search requires balance_factor ≤ {BALANCE_THRESHOLD}, "
                    f"but this tree has balance_factor = {balance_factor:.3f}. "
                    "Using balanced_tree_search on an unbalanced tree would claim "
                    "O(log n) complexity but actually perform O(h) where h could be O(n)."
                )

    return invalid


def explain_constraint_violation(
    algorithm: str,
    balance_factor: float
) -> str:
    """
    Explain why a specific algorithm violates constraints.

    Args:
        algorithm: The algorithm that violates constraints.
        balance_factor: Balance factor of the tree.

    Returns:
        Human-readable explanation of the violation.
    """
    if is_algorithm_valid(algorithm, balance_factor):
        return f"{algorithm} is valid for this tree (balance_factor={balance_factor:.3f})."

    if algorithm == 'balanced_tree_search':
        return (
            f"Balanced Tree Search is INVALID because: "
            f"tree balance_factor ({balance_factor:.3f}) exceeds threshold ({BALANCE_THRESHOLD}). "
            f"The tree is not sufficiently balanced to guarantee O(log n) performance. "
            f"Using BST Search instead, which honestly reports O(h) complexity."
        )

    return f"{algorithm} is invalid for unknown reasons."


def get_tree_balance_category(balance_factor: float) -> str:
    """
    Categorize tree balance for explanation purposes.

    Args:
        balance_factor: Balance factor of the tree.

    Returns:
        Category string: 'balanced', 'moderate', or 'skewed'.
    """
    if balance_factor <= BALANCE_THRESHOLD:
        return 'balanced'
    elif balance_factor <= SKEW_THRESHOLD:
        return 'moderate'
    else:
        return 'skewed'


# Theoretical complexity analysis
COMPLEXITY_ANALYSIS = {
    'bst_search': {
        'time_guaranteed': 'O(h)',
        'time_balanced': 'O(log n)',
        'time_skewed': 'O(n)',
        'space': 'O(1)',
        'when_optimal': 'When tree structure is unknown or insertion order matters',
    },
    'balanced_tree_search': {
        'time_guaranteed': 'O(log n)',
        'time_balanced': 'O(log n)',
        'time_skewed': 'N/A (invalid)',
        'space': 'O(1)',
        'when_optimal': 'When O(log n) is required and tree is kept balanced',
    },
}
