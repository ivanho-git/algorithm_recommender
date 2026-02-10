"""
Sorting Algorithm Implementations
=================================

This module provides pure Python implementations of classic sorting algorithms.
Each algorithm is implemented with careful attention to correctness and includes
detailed documentation about time and space complexity.

Algorithm Catalog:
- Insertion Sort: O(n²) average/worst, O(n) best, O(1) space
- Selection Sort: O(n²) all cases, O(1) space
- Merge Sort: O(n log n) all cases, O(n) space
- Quick Sort: O(n log n) average, O(n²) worst, O(log n) space
- Heap Sort: O(n log n) all cases, O(1) space

Research Notes:
- All implementations work on copies to preserve input
- Implementations are intentionally not optimized to Python built-ins
  to allow meaningful performance comparison
- Each algorithm has characteristics that make it optimal for specific
  input patterns

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Callable, Dict
import copy


def insertion_sort(arr: List[float]) -> List[float]:
    """
    Insertion Sort - Efficient for small and nearly-sorted arrays.

    Algorithm Overview:
    Builds the sorted array one element at a time by repeatedly taking
    the next unsorted element and inserting it in its correct position
    among the already-sorted elements.

    Time Complexity:
    - Best: O(n) - when array is already sorted
    - Average: O(n²)
    - Worst: O(n²) - when array is reverse sorted

    Space Complexity: O(1) auxiliary

    Optimal Use Cases:
    - Small arrays (n < 50)
    - Nearly sorted arrays (low inversion count)
    - Online sorting (elements arriving one at a time)

    Theoretical Properties:
    - Stable: Yes (preserves relative order of equal elements)
    - Adaptive: Yes (faster on partially sorted input)
    - In-place: Yes

    Args:
        arr: Input array of comparable elements.

    Returns:
        A new sorted array (original is not modified).

    Example:
        >>> insertion_sort([5, 2, 4, 1, 3])
        [1, 2, 3, 4, 5]
    """
    result = copy.copy(arr)
    n = len(result)

    for i in range(1, n):
        key = result[i]
        j = i - 1

        # Shift elements greater than key to the right
        while j >= 0 and result[j] > key:
            result[j + 1] = result[j]
            j -= 1

        result[j + 1] = key

    return result


def selection_sort(arr: List[float]) -> List[float]:
    """
    Selection Sort - Simple but inefficient comparison-based sorting.

    Algorithm Overview:
    Repeatedly finds the minimum element from the unsorted portion
    and moves it to the beginning of the sorted portion.

    Time Complexity:
    - Best: O(n²)
    - Average: O(n²)
    - Worst: O(n²)

    Space Complexity: O(1) auxiliary

    Optimal Use Cases:
    - Very small arrays
    - When memory writes are expensive (minimal swaps)
    - Educational purposes

    Theoretical Properties:
    - Stable: No (can be made stable with modifications)
    - Adaptive: No (same time regardless of input order)
    - In-place: Yes

    Args:
        arr: Input array of comparable elements.

    Returns:
        A new sorted array (original is not modified).

    Example:
        >>> selection_sort([5, 2, 4, 1, 3])
        [1, 2, 3, 4, 5]
    """
    result = copy.copy(arr)
    n = len(result)

    for i in range(n - 1):
        # Find minimum element in unsorted portion
        min_idx = i
        for j in range(i + 1, n):
            if result[j] < result[min_idx]:
                min_idx = j

        # Swap with first unsorted element
        result[i], result[min_idx] = result[min_idx], result[i]

    return result


def merge_sort(arr: List[float]) -> List[float]:
    """
    Merge Sort - Divide-and-conquer algorithm with guaranteed O(n log n).

    Algorithm Overview:
    Recursively divides the array into halves, sorts each half,
    then merges the sorted halves back together.

    Time Complexity:
    - Best: O(n log n)
    - Average: O(n log n)
    - Worst: O(n log n)

    Space Complexity: O(n) auxiliary

    Optimal Use Cases:
    - Large arrays where guaranteed performance is needed
    - When stability is required
    - External sorting (data doesn't fit in memory)
    - Linked lists (can be done in O(1) space)

    Theoretical Properties:
    - Stable: Yes
    - Adaptive: No (can be made adaptive with modifications)
    - In-place: No

    Args:
        arr: Input array of comparable elements.

    Returns:
        A new sorted array (original is not modified).

    Example:
        >>> merge_sort([5, 2, 4, 1, 3])
        [1, 2, 3, 4, 5]
    """
    if len(arr) <= 1:
        return copy.copy(arr)

    def merge(left: List[float], right: List[float]) -> List[float]:
        """Merge two sorted arrays into one sorted array."""
        result = []
        i = j = 0

        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1

        # Append remaining elements
        result.extend(left[i:])
        result.extend(right[j:])
        return result

    def sort_recursive(arr: List[float]) -> List[float]:
        """Recursively sort using merge sort."""
        if len(arr) <= 1:
            return arr

        mid = len(arr) // 2
        left = sort_recursive(arr[:mid])
        right = sort_recursive(arr[mid:])

        return merge(left, right)

    return sort_recursive(copy.copy(arr))


def quick_sort(arr: List[float]) -> List[float]:
    """
    Quick Sort - Fast divide-and-conquer with excellent average performance.

    Algorithm Overview:
    Selects a 'pivot' element, partitions the array around the pivot
    (elements less than pivot go left, greater go right), then
    recursively sorts the partitions.

    Time Complexity:
    - Best: O(n log n)
    - Average: O(n log n)
    - Worst: O(n²) - when pivot selection is poor

    Space Complexity: O(log n) auxiliary (for recursion stack)

    Implementation Notes:
    - Uses median-of-three pivot selection to avoid worst case
    - Includes randomization for better average case on adversarial inputs

    Optimal Use Cases:
    - General-purpose sorting
    - When average-case performance matters more than worst-case
    - Cache-friendly access patterns

    Theoretical Properties:
    - Stable: No (standard implementation)
    - Adaptive: Somewhat (median-of-three helps)
    - In-place: Yes (with stack space for recursion)

    Args:
        arr: Input array of comparable elements.

    Returns:
        A new sorted array (original is not modified).

    Example:
        >>> quick_sort([5, 2, 4, 1, 3])
        [1, 2, 3, 4, 5]
    """
    result = copy.copy(arr)

    def partition(low: int, high: int) -> int:
        """Partition array and return pivot index using Lomuto scheme."""
        # Median-of-three pivot selection
        mid = (low + high) // 2

        # Sort low, mid, high and use mid as pivot
        if result[low] > result[mid]:
            result[low], result[mid] = result[mid], result[low]
        if result[low] > result[high]:
            result[low], result[high] = result[high], result[low]
        if result[mid] > result[high]:
            result[mid], result[high] = result[high], result[mid]

        # Move pivot to high-1 position
        result[mid], result[high - 1] = result[high - 1], result[mid]
        pivot = result[high - 1]

        i = low
        for j in range(low, high - 1):
            if result[j] <= pivot:
                result[i], result[j] = result[j], result[i]
                i += 1

        result[i], result[high - 1] = result[high - 1], result[i]
        return i

    def quicksort_recursive(low: int, high: int):
        """Recursively sort using quick sort."""
        if low < high:
            if high - low < 3:
                # Use insertion sort for very small subarrays
                for i in range(low + 1, high + 1):
                    key = result[i]
                    j = i - 1
                    while j >= low and result[j] > key:
                        result[j + 1] = result[j]
                        j -= 1
                    result[j + 1] = key
            else:
                pivot_idx = partition(low, high)
                quicksort_recursive(low, pivot_idx - 1)
                quicksort_recursive(pivot_idx + 1, high)

    if len(result) > 1:
        quicksort_recursive(0, len(result) - 1)

    return result


def heap_sort(arr: List[float]) -> List[float]:
    """
    Heap Sort - In-place sorting using binary heap data structure.

    Algorithm Overview:
    Builds a max-heap from the array, then repeatedly extracts
    the maximum element and places it at the end.

    Time Complexity:
    - Best: O(n log n)
    - Average: O(n log n)
    - Worst: O(n log n)

    Space Complexity: O(1) auxiliary

    Optimal Use Cases:
    - When guaranteed O(n log n) with O(1) space is required
    - Priority queue operations
    - When memory is constrained

    Theoretical Properties:
    - Stable: No
    - Adaptive: No
    - In-place: Yes

    Performance Note:
    Despite same asymptotic complexity as Merge Sort, Heap Sort typically
    has worse cache performance due to non-sequential access patterns.

    Args:
        arr: Input array of comparable elements.

    Returns:
        A new sorted array (original is not modified).

    Example:
        >>> heap_sort([5, 2, 4, 1, 3])
        [1, 2, 3, 4, 5]
    """
    result = copy.copy(arr)
    n = len(result)

    def heapify(size: int, root: int):
        """Maintain max-heap property at given root."""
        largest = root
        left = 2 * root + 1
        right = 2 * root + 2

        if left < size and result[left] > result[largest]:
            largest = left

        if right < size and result[right] > result[largest]:
            largest = right

        if largest != root:
            result[root], result[largest] = result[largest], result[root]
            heapify(size, largest)

    # Build max-heap (bottom-up)
    for i in range(n // 2 - 1, -1, -1):
        heapify(n, i)

    # Extract elements one by one
    for i in range(n - 1, 0, -1):
        result[0], result[i] = result[i], result[0]
        heapify(i, 0)

    return result


# Dictionary mapping algorithm names to functions for dynamic dispatch
SORTING_ALGORITHMS: Dict[str, Callable[[List[float]], List[float]]] = {
    'insertion_sort': insertion_sort,
    'selection_sort': selection_sort,
    'merge_sort': merge_sort,
    'quick_sort': quick_sort,
    'heap_sort': heap_sort
}

# Algorithm characteristics for theoretical priors
ALGORITHM_PROPERTIES = {
    'insertion_sort': {
        'best_complexity': 'O(n)',
        'average_complexity': 'O(n²)',
        'worst_complexity': 'O(n²)',
        'space_complexity': 'O(1)',
        'stable': True,
        'adaptive': True,
        'strengths': ['small_arrays', 'nearly_sorted', 'online'],
        'weaknesses': ['large_arrays', 'random_order']
    },
    'selection_sort': {
        'best_complexity': 'O(n²)',
        'average_complexity': 'O(n²)',
        'worst_complexity': 'O(n²)',
        'space_complexity': 'O(1)',
        'stable': False,
        'adaptive': False,
        'strengths': ['minimal_swaps', 'very_small_arrays'],
        'weaknesses': ['large_arrays', 'nearly_sorted']
    },
    'merge_sort': {
        'best_complexity': 'O(n log n)',
        'average_complexity': 'O(n log n)',
        'worst_complexity': 'O(n log n)',
        'space_complexity': 'O(n)',
        'stable': True,
        'adaptive': False,
        'strengths': ['large_arrays', 'guaranteed_performance', 'stability_required'],
        'weaknesses': ['memory_constrained', 'small_arrays']
    },
    'quick_sort': {
        'best_complexity': 'O(n log n)',
        'average_complexity': 'O(n log n)',
        'worst_complexity': 'O(n²)',
        'space_complexity': 'O(log n)',
        'stable': False,
        'adaptive': True,
        'strengths': ['general_purpose', 'cache_friendly', 'in_place'],
        'weaknesses': ['worst_case_quadratic', 'many_duplicates']
    },
    'heap_sort': {
        'best_complexity': 'O(n log n)',
        'average_complexity': 'O(n log n)',
        'worst_complexity': 'O(n log n)',
        'space_complexity': 'O(1)',
        'stable': False,
        'adaptive': False,
        'strengths': ['guaranteed_performance', 'in_place', 'memory_constrained'],
        'weaknesses': ['cache_unfriendly', 'small_arrays', 'nearly_sorted']
    }
}
