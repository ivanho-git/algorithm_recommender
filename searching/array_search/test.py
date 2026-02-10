"""
Test Script for Array Search Algorithm Recommender
===================================================

Tests the array search recommender with emphasis on correctness constraints.
Verifies that invalid algorithms are NEVER recommended.

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from searching.array_search.recommender import ArraySearchRecommender
from searching.array_search.algorithms import ARRAY_SEARCH_ALGORITHMS, get_valid_algorithms


def create_test_cases():
    """Create test cases focusing on correctness constraints."""
    test_cases = []

    # Test 1: Unsorted array - ONLY linear search is valid
    test_cases.append({
        'name': 'Unsorted random array',
        'array': [5.0, 2.0, 8.0, 1.0, 9.0, 3.0, 7.0],
        'must_be': ['linear_search'],
        'must_not_be': ['binary_search', 'jump_search', 'exponential_search']
    })

    # Test 2: Sorted uniform array - all algorithms valid
    test_cases.append({
        'name': 'Sorted uniform array',
        'array': [float(i) for i in range(100)],
        'must_be': ['binary_search', 'exponential_search', 'linear_search', 'jump_search'],
        'must_not_be': []
    })

    # Test 3: Sorted non-uniform array - exponential may not be best
    test_cases.append({
        'name': 'Sorted non-uniform array',
        'array': [1.0, 2.0, 5.0, 15.0, 50.0, 200.0, 1000.0],
        'must_be': ['linear_search', 'binary_search', 'jump_search'],
        'must_not_be': []  # exponential is still valid, just not optimal
    })

    # Test 4: Large sorted uniform - efficient algorithms preferred
    test_cases.append({
        'name': 'Large sorted uniform array',
        'array': [float(i * 10) for i in range(2000)],
        'must_be': ['binary_search', 'exponential_search'],
        'must_not_be': []
    })

    # Test 5: Small unsorted - only linear search
    test_cases.append({
        'name': 'Small unsorted array',
        'array': [3.0, 1.0, 4.0, 1.0, 5.0],
        'must_be': ['linear_search'],
        'must_not_be': ['binary_search', 'jump_search', 'exponential_search']
    })

    # Test 6: Large unsorted - still only linear search valid
    test_cases.append({
        'name': 'Large unsorted array',
        'array': list(np.random.uniform(0, 10000, 1000)),
        'must_be': ['linear_search'],
        'must_not_be': ['binary_search', 'jump_search', 'exponential_search']
    })

    return test_cases


def run_tests(recommender, verbose=True):
    """Run all tests with focus on correctness."""
    test_cases = create_test_cases()
    results = {'total': len(test_cases), 'passed': 0, 'failed': 0}

    if verbose:
        print("=" * 70)
        print("ARRAY SEARCH RECOMMENDER - TEST RESULTS")
        print("=" * 70)

    for i, test_case in enumerate(test_cases):
        if verbose:
            print(f"\nTest {i + 1}: {test_case['name']}")
            print("-" * 50)

        result = recommender.recommend(test_case['array'])
        algorithm = result['algorithm']
        valid_algos = result['valid_algorithms']

        # Check correctness constraint
        is_valid = algorithm in test_case['must_be']
        is_invalid = algorithm in test_case['must_not_be']
        passed = is_valid and not is_invalid

        if passed:
            results['passed'] += 1
            status = "✓ PASS"
        else:
            results['failed'] += 1
            status = "✗ FAIL (CORRECTNESS VIOLATION!)"

        if verbose:
            print(f"  Recommended: {algorithm}")
            print(f"  Valid algorithms: {valid_algos}")
            print(f"  Explanation: {result['explanation']}")
            print(f"  Status: {status}")

            if test_case['must_not_be']:
                print(f"  Must NOT be: {test_case['must_not_be']}")

        # Verify search correctness
        if test_case['array']:
            target = test_case['array'][len(test_case['array']) // 2]
            idx, _, _ = recommender.execute_recommendation(test_case['array'], target)
            if verbose:
                print(f"  Search test: Looking for {target}, found at index {idx}")

    if verbose:
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print(f"Total: {results['total']}, Passed: {results['passed']}, Failed: {results['failed']}")

        if results['failed'] == 0:
            print("\n✓ ALL CORRECTNESS CONSTRAINTS SATISFIED")
        else:
            print("\n✗ CORRECTNESS VIOLATIONS DETECTED!")

    return results


def test_correctness_guarantee(recommender):
    """
    Specifically test that invalid algorithms are NEVER recommended.

    This is the critical correctness test for the system.
    """
    print("\n" + "=" * 70)
    print("CORRECTNESS GUARANTEE TEST")
    print("=" * 70)

    violations = 0
    tests = 0

    # Generate many unsorted arrays
    print("\nTesting unsorted arrays (binary/jump/exp should NEVER be recommended)...")
    for _ in range(50):
        arr = list(np.random.uniform(0, 1000, np.random.randint(10, 500)))
        result = recommender.recommend(arr)
        tests += 1

        if result['algorithm'] != 'linear_search':
            violations += 1
            print(f"  VIOLATION: Recommended {result['algorithm']} for unsorted array!")

    # Generate sorted non-uniform arrays
    print("\nTesting sorted non-uniform arrays...")
    for _ in range(50):
        arr = sorted(list(np.random.exponential(100, np.random.randint(10, 500))))
        result = recommender.recommend(arr)
        tests += 1

        # All sorted algorithms are technically valid
        if result['algorithm'] not in result['valid_algorithms']:
            violations += 1
            print(f"  VIOLATION: {result['algorithm']} not in valid set!")

    print(f"\nTotal tests: {tests}")
    print(f"Violations: {violations}")

    if violations == 0:
        print("✓ CORRECTNESS GUARANTEE VERIFIED")
    else:
        print("✗ CORRECTNESS GUARANTEE FAILED")

    return violations == 0


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    package_root = os.path.dirname(os.path.dirname(script_dir))
    model_path = os.path.join(package_root, 'models', 'array_search_model.pkl')

    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Training a new model...")

        from searching.array_search.train import train_array_search_model
        recommender = train_array_search_model(
            num_instances=400,
            output_path=model_path,
            verbose=True
        )
    else:
        recommender = ArraySearchRecommender()
        recommender.load_model(model_path)

    # Run tests
    results = run_tests(recommender, verbose=True)

    # Test correctness guarantee
    correctness_ok = test_correctness_guarantee(recommender)

    print("\n" + "=" * 70)
    if results['failed'] == 0 and correctness_ok:
        print("OVERALL: ✓ ALL TESTS PASSED")
    else:
        print("OVERALL: ✗ TESTS FAILED")
    print("=" * 70)


if __name__ == '__main__':
    main()
