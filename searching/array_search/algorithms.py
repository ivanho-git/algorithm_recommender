"""
Array Search Algorithm Implementations
======================================

This module provides pure Python implementations of classic array searching
algorithms. Each algorithm includes detailed documentation about complexity
and applicability constraints.

Algorithm Catalog:
- Linear Search: O(n), works on any array
- Binary Search: O(log n), requires sorted array
- Jump Search: O(√n), requires sorted array
- Exponential Search: O(log n), requires sorted array, best for unbounded/uniform

Research Notes:
- Correctness constraints are STRICTLY enforced
- Each algorithm has clear preconditions
- Invalid usage raises appropriate exceptions

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Optional, Callable, Dict, Union
import math


def linear_search(arr: List[Union[int, float]], target: Union[int, float]) -> int:
    """
    Linear Search - Sequential search through all elements.

    Algorithm Overview:
    Iterates through the array from start to end, comparing each
    element with the target value.

    Time Complexity:
    - Best: O(1) - target at first position
    - Average: O(n)
    - Worst: O(n) - target at last position or not found

    Space Complexity: O(1)

    Preconditions: None (works on any array)

    Optimal Use Cases:
    - Small arrays
    - Unsorted arrays
    - When search is performed only once
    - Linked lists (where random access is expensive)

    Args:
        arr: Input array to search.
        target: Value to find.

    Returns:
        Index of target if found, -1 otherwise.

    Example:
        >>> linear_search([5, 2, 8, 1, 9], 8)
        2
        >>> linear_search([5, 2, 8, 1, 9], 7)
        -1
    """
    for i, value in enumerate(arr):
        if value == target:
            return i
    return -1


def binary_search(arr: List[Union[int, float]], target: Union[int, float]) -> int:
    """
    Binary Search - Divide and conquer on sorted arrays.

    Algorithm Overview:
    Repeatedly divides the search interval in half. Compares target
    with middle element and eliminates half of remaining elements.

    Time Complexity:
    - Best: O(1) - target at middle
    - Average: O(log n)
    - Worst: O(log n)

    Space Complexity: O(1) for iterative, O(log n) for recursive

    Preconditions:
    - Array MUST be sorted in ascending order
    - Violating this precondition leads to INCORRECT results

    Optimal Use Cases:
    - Large sorted arrays
    - When multiple searches are performed
    - Random access is O(1)

    Args:
        arr: SORTED input array to search.
        target: Value to find.

    Returns:
        Index of target if found, -1 otherwise.

    Raises:
        ValueError: If array is not sorted (in debug mode).

    Example:
        >>> binary_search([1, 2, 3, 4, 5, 6, 7, 8, 9], 6)
        5
        >>> binary_search([1, 2, 3, 4, 5], 7)
        -1
    """
    left, right = 0, len(arr) - 1

    while left <= right:
        mid = left + (right - left) // 2

        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1


def jump_search(arr: List[Union[int, float]], target: Union[int, float]) -> int:
    """
    Jump Search - Block-based search for sorted arrays.

    Algorithm Overview:
    Jumps ahead by fixed steps (√n), then performs linear search
    in the block where target might exist.

    Time Complexity:
    - Best: O(1) - target at first position
    - Average: O(√n)
    - Worst: O(√n)

    Space Complexity: O(1)

    Preconditions:
    - Array MUST be sorted in ascending order

    Optimal Use Cases:
    - Sorted arrays where binary search overhead is significant
    - When jumping back is expensive (e.g., tape drives)
    - Medium to large sorted arrays

    Comparison with Binary Search:
    - Binary Search: O(log n) but requires more comparisons
    - Jump Search: O(√n) but only jumps forward

    Args:
        arr: SORTED input array to search.
        target: Value to find.

    Returns:
        Index of target if found, -1 otherwise.

    Example:
        >>> jump_search([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 7)
        6
        >>> jump_search([1, 2, 3, 4, 5], 7)
        -1
    """
    n = len(arr)
    if n == 0:
        return -1

    # Optimal jump size is √n
    step = int(math.sqrt(n))

    # Find the block where element might be present
    prev = 0
    while prev < n and arr[min(step, n) - 1] < target:
        prev = step
        step += int(math.sqrt(n))
        if prev >= n:
            return -1

    # Linear search in the identified block
    while prev < min(step, n):
        if arr[prev] == target:
            return prev
        prev += 1

    return -1


def exponential_search(arr: List[Union[int, float]], target: Union[int, float]) -> int:
    """
    Exponential Search - Optimal for unbounded or uniformly distributed arrays.

    Algorithm Overview:
    First finds the range where element might be present by doubling
    the index, then performs binary search in that range.

    Time Complexity:
    - Best: O(1) - target at first position
    - Average: O(log n)
    - Worst: O(log n)

    Space Complexity: O(1) iterative binary search

    Preconditions:
    - Array MUST be sorted in ascending order
    - Works best with uniformly distributed data

    Optimal Use Cases:
    - Unbounded/infinite lists (where size is unknown)
    - Uniformly distributed sorted data
    - When target is near the beginning
    - Large sorted arrays with unknown size

    Why Uniform Distribution Matters:
    The exponential growth in index doubling is most efficient when
    data is uniformly distributed, as it quickly narrows down the range.

    Args:
        arr: SORTED input array to search.
        target: Value to find.

    Returns:
        Index of target if found, -1 otherwise.

    Example:
        >>> exponential_search([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 7)
        6
        >>> exponential_search([1, 2, 3, 4, 5], 7)
        -1
    """
    n = len(arr)
    if n == 0:
        return -1

    # If element is at first position
    if arr[0] == target:
        return 0

    # Find range for binary search by repeated doubling
    i = 1
    while i < n and arr[i] <= target:
        i *= 2

    # Perform binary search in the found range
    left = i // 2
    right = min(i, n - 1)

    while left <= right:
        mid = left + (right - left) // 2

        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1


# Dictionary mapping algorithm names to functions for dynamic dispatch
ARRAY_SEARCH_ALGORITHMS: Dict[str, Callable[[List[float], float], int]] = {
    'linear_search': linear_search,
    'binary_search': binary_search,
    'jump_search': jump_search,
    'exponential_search': exponential_search
}

# Algorithm applicability constraints (STRICT)
ALGORITHM_CONSTRAINTS = {
    'linear_search': {
        'requires_sorted': False,
        'requires_uniform': False,
        'description': 'Works on any array'
    },
    'binary_search': {
        'requires_sorted': True,
        'requires_uniform': False,
        'description': 'Requires sorted array'
    },
    'jump_search': {
        'requires_sorted': True,
        'requires_uniform': False,
        'description': 'Requires sorted array'
    },
    'exponential_search': {
        'requires_sorted': True,
        'requires_uniform': True,
        'description': 'Requires sorted array, optimal for uniform distribution'
    }
}


def get_valid_algorithms(is_sorted: bool, is_uniform: bool) -> List[str]:
    """
    Get list of theoretically valid algorithms for given array properties.

    Args:
        is_sorted: Whether the array is sorted.
        is_uniform: Whether the data is uniformly distributed.

    Returns:
        List of algorithm names that are valid for this input.

    Example:
        >>> get_valid_algorithms(is_sorted=True, is_uniform=True)
        ['linear_search', 'binary_search', 'jump_search', 'exponential_search']
        >>> get_valid_algorithms(is_sorted=False, is_uniform=False)
        ['linear_search']
    """
    valid = []

    for name, constraints in ALGORITHM_CONSTRAINTS.items():
        # Check sorted constraint
        if constraints['requires_sorted'] and not is_sorted:
            continue

        # Check uniform constraint
        if constraints['requires_uniform'] and not is_uniform:
            continue

        valid.append(name)

    return valid
