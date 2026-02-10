"""
Test Script for Sorting Algorithm Recommender
==============================================

This script tests the trained sorting algorithm recommender with
designed test cases that demonstrate algorithm selection varies
meaningfully with input characteristics.

Test Categories:
1. Small arrays (n < 50)
2. Large arrays (n > 1000)
3. Nearly sorted arrays
4. Reverse sorted arrays
5. Arrays with many duplicates
6. Random arrays

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import sys
import numpy as np
from typing import List, Dict

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sorting.recommender import SortingRecommender
from sorting.algorithms import SORTING_ALGORITHMS


def create_test_cases() -> List[Dict]:
    """
    Create diverse test cases to demonstrate algorithm selection.

    Each test case has:
    - name: Descriptive name
    - array: The input array
    - expected_good: Algorithms that should work well
    - expected_bad: Algorithms that should NOT be selected

    Returns:
        List of test case dictionaries.
    """
    test_cases = []

    # Test Case 1: Small nearly-sorted array
    # Expected: Insertion Sort (O(n) for nearly sorted)
    arr1 = list(range(30))
    arr1[5], arr1[6] = arr1[6], arr1[5]  # Small perturbation
    test_cases.append({
        'name': 'Small nearly-sorted array (n=30)',
        'array': [float(x) for x in arr1],
        'expected_good': ['insertion_sort'],
        'expected_bad': ['selection_sort', 'heap_sort']
    })

    # Test Case 2: Small random array
    # Expected: Insertion Sort (efficient for small n)
    np.random.seed(42)
    test_cases.append({
        'name': 'Small random array (n=20)',
        'array': list(np.random.uniform(0, 100, 20)),
        'expected_good': ['insertion_sort', 'quick_sort'],
        'expected_bad': ['merge_sort', 'heap_sort']
    })

    # Test Case 3: Large random array
    # Expected: Quick Sort or Merge Sort
    test_cases.append({
        'name': 'Large random array (n=2000)',
        'array': list(np.random.uniform(0, 10000, 2000)),
        'expected_good': ['quick_sort', 'merge_sort', 'heap_sort'],
        'expected_bad': ['insertion_sort', 'selection_sort']
    })

    # Test Case 4: Large nearly-sorted array
    # Expected: Insertion Sort or Merge Sort
    arr4 = list(range(1500))
    for i in range(0, 1500, 100):  # Small perturbations every 100 elements
        if i + 1 < 1500:
            arr4[i], arr4[i + 1] = arr4[i + 1], arr4[i]
    test_cases.append({
        'name': 'Large nearly-sorted array (n=1500)',
        'array': [float(x) for x in arr4],
        'expected_good': ['insertion_sort', 'merge_sort'],
        'expected_bad': ['selection_sort']
    })

    # Test Case 5: Reverse sorted array
    # Expected: Quick Sort (with good pivot) or Merge Sort
    test_cases.append({
        'name': 'Reverse sorted array (n=500)',
        'array': [float(x) for x in range(500, 0, -1)],
        'expected_good': ['merge_sort', 'quick_sort', 'heap_sort'],
        'expected_bad': ['insertion_sort']  # O(n²) for reverse sorted
    })

    # Test Case 6: Array with many duplicates
    # Expected: Merge Sort (stable) or Heap Sort
    np.random.seed(123)
    unique_vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    test_cases.append({
        'name': 'Many duplicates array (n=800)',
        'array': [float(np.random.choice(unique_vals)) for _ in range(800)],
        'expected_good': ['merge_sort', 'heap_sort'],
        'expected_bad': []  # QuickSort can struggle with duplicates
    })

    # Test Case 7: Already sorted array
    # Expected: Insertion Sort (O(n) best case)
    test_cases.append({
        'name': 'Already sorted array (n=100)',
        'array': [float(x) for x in range(100)],
        'expected_good': ['insertion_sort'],
        'expected_bad': ['selection_sort', 'heap_sort']
    })

    # Test Case 8: Very small array
    # Expected: Any simple algorithm
    test_cases.append({
        'name': 'Very small array (n=5)',
        'array': [5.0, 2.0, 8.0, 1.0, 9.0],
        'expected_good': ['insertion_sort', 'selection_sort'],
        'expected_bad': []
    })

    # Test Case 9: Medium-sized uniform distribution
    # Expected: Quick Sort
    test_cases.append({
        'name': 'Medium uniform distribution (n=500)',
        'array': list(np.random.uniform(0, 1000, 500)),
        'expected_good': ['quick_sort', 'merge_sort'],
        'expected_bad': ['insertion_sort', 'selection_sort']
    })

    # Test Case 10: Sawtooth pattern
    # Expected: Merge Sort (consistent performance)
    arr10 = []
    for i in range(10):
        arr10.extend(range(0, 50) if i % 2 == 0 else range(50, 0, -1))
    test_cases.append({
        'name': 'Sawtooth pattern array (n=500)',
        'array': [float(x) for x in arr10],
        'expected_good': ['merge_sort', 'quick_sort'],
        'expected_bad': ['insertion_sort']
    })

    return test_cases


def run_tests(recommender: SortingRecommender, verbose: bool = True) -> Dict:
    """
    Run all test cases and evaluate the recommender.

    Args:
        recommender: Trained SortingRecommender.
        verbose: Whether to print detailed output.

    Returns:
        Dictionary with test results summary.
    """
    test_cases = create_test_cases()
    results = {
        'total': len(test_cases),
        'passed': 0,
        'failed': 0,
        'details': []
    }

    if verbose:
        print("=" * 70)
        print("SORTING ALGORITHM RECOMMENDER - TEST RESULTS")
        print("=" * 70)

    for i, test_case in enumerate(test_cases):
        if verbose:
            print(f"\nTest {i + 1}: {test_case['name']}")
            print("-" * 50)

        # Get recommendation
        result = recommender.recommend(
            test_case['array'],
            return_probabilities=True
        )

        algorithm = result['algorithm']
        explanation = result['explanation']
        probabilities = result['probabilities']

        # Check if recommendation is reasonable
        is_good = algorithm in test_case['expected_good'] if test_case['expected_good'] else True
        is_bad = algorithm in test_case['expected_bad'] if test_case['expected_bad'] else False
        passed = is_good and not is_bad

        if passed:
            results['passed'] += 1
            status = "✓ PASS"
        else:
            results['failed'] += 1
            status = "✗ FAIL"

        if verbose:
            print(f"  Recommended: {algorithm}")
            print(f"  Explanation: {explanation}")
            print(f"  Status: {status}")

            if test_case['expected_good']:
                print(f"  Expected (good): {test_case['expected_good']}")
            if test_case['expected_bad']:
                print(f"  Expected (avoid): {test_case['expected_bad']}")

            # Show probability distribution
            print(f"  Probabilities:")
            sorted_probs = sorted(probabilities.items(), key=lambda x: -x[1])
            for algo, prob in sorted_probs[:3]:  # Top 3
                print(f"    - {algo}: {prob:.3f}")

        # Verify sorting correctness
        sorted_arr, _, _ = recommender.execute_recommendation(test_case['array'])
        is_sorted = all(sorted_arr[i] <= sorted_arr[i + 1] for i in range(len(sorted_arr) - 1))

        if verbose and not is_sorted:
            print(f"  ⚠ WARNING: Sorting result is incorrect!")

        results['details'].append({
            'name': test_case['name'],
            'algorithm': algorithm,
            'passed': passed,
            'correct_sort': is_sorted
        })

    # Summary
    if verbose:
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print(f"Total tests: {results['total']}")
        print(f"Passed: {results['passed']} ({100 * results['passed'] / results['total']:.1f}%)")
        print(f"Failed: {results['failed']} ({100 * results['failed'] / results['total']:.1f}%)")

        # Show algorithm diversity
        algorithms_used = set(d['algorithm'] for d in results['details'])
        print(f"\nAlgorithms recommended: {len(algorithms_used)} different")
        for algo in algorithms_used:
            count = sum(1 for d in results['details'] if d['algorithm'] == algo)
            print(f"  - {algo}: {count} times")

    return results


def test_algorithm_diversity(recommender: SortingRecommender):
    """
    Test that different algorithms are recommended for different inputs.

    This is a key requirement: the recommender should not always
    return the same algorithm.
    """
    print("\n" + "=" * 70)
    print("ALGORITHM DIVERSITY TEST")
    print("=" * 70)

    # Generate diverse inputs
    test_inputs = {
        'tiny_sorted': [float(x) for x in range(10)],
        'tiny_random': list(np.random.uniform(0, 100, 10)),
        'small_sorted': [float(x) for x in range(50)],
        'small_random': list(np.random.uniform(0, 100, 50)),
        'medium_sorted': [float(x) for x in range(500)],
        'medium_random': list(np.random.uniform(0, 1000, 500)),
        'large_sorted': [float(x) for x in range(2000)],
        'large_random': list(np.random.uniform(0, 10000, 2000)),
        'reverse_small': [float(x) for x in range(100, 0, -1)],
        'reverse_large': [float(x) for x in range(2000, 0, -1)],
        'many_dups_small': [float(x % 5) for x in range(100)],
        'many_dups_large': [float(x % 10) for x in range(1500)],
    }

    recommendations = {}
    for name, arr in test_inputs.items():
        result = recommender.recommend(arr)
        recommendations[name] = result['algorithm']
        print(f"  {name:20s} → {result['algorithm']}")

    unique_algos = set(recommendations.values())
    print(f"\nUnique algorithms recommended: {len(unique_algos)}")
    print(f"Algorithms: {unique_algos}")

    if len(unique_algos) >= 3:
        print("✓ PASS: Good algorithm diversity")
    else:
        print("✗ FAIL: Insufficient algorithm diversity")

    return len(unique_algos)


def main():
    """Main entry point for test script."""
    # Determine model path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    package_root = os.path.dirname(script_dir)
    model_path = os.path.join(package_root, 'models', 'sorting_model.pkl')

    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Training a new model...")

        from sorting.train import train_sorting_model
        recommender = train_sorting_model(
            num_instances=800,
            output_path=model_path,
            verbose=True
        )
    else:
        # Load existing model
        recommender = SortingRecommender()
        recommender.load_model(model_path)

    # Run tests
    results = run_tests(recommender, verbose=True)

    # Test diversity
    diversity = test_algorithm_diversity(recommender)

    # Final status
    print("\n" + "=" * 70)
    if results['passed'] >= results['total'] * 0.7 and diversity >= 3:
        print("OVERALL: ✓ TESTS PASSED")
    else:
        print("OVERALL: ✗ TESTS NEED ATTENTION")
    print("=" * 70)


if __name__ == '__main__':
    main()
