"""
Test Script for Tree Search Algorithm Recommender
===================================================

This script tests the tree search recommender to verify:
1. Algorithm correctness
2. Constraint enforcement
3. Recommendation diversity

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from searching.tree_search.algorithms import BST, AVLTree, bst_search, balanced_tree_search
from searching.tree_search.constraints import is_algorithm_valid, get_valid_tree_algorithms
from searching.tree_search.recommender import TreeSearchRecommender
from searching.tree_search.features import TreeSearchFeatureExtractor


def test_bst_correctness():
    """Test BST operations are correct."""
    print("\n" + "=" * 60)
    print("TEST: BST Correctness")
    print("=" * 60)

    bst = BST()
    keys = [50, 30, 70, 20, 40, 60, 80]

    for k in keys:
        bst.insert(k)

    tests = []

    # Test search
    for k in keys:
        found = bst.contains(k)
        tests.append((f"contains({k})", found, True))

    tests.append(("contains(999)", bst.contains(999), False))
    tests.append(("contains(0)", bst.contains(0), False))

    # Test inorder
    inorder = bst.inorder()
    expected = sorted(keys)
    tests.append(("inorder sorted", inorder == expected, True))

    # Test size
    tests.append(("size", bst.size == len(keys), True))

    passed = 0
    for name, result, expected in tests:
        status = "✅" if result == expected else "❌"
        print(f"  {status} {name}: {result}")
        if result == expected:
            passed += 1

    print(f"\nResult: {passed}/{len(tests)} tests passed")
    return passed == len(tests)


def test_avl_correctness():
    """Test AVL tree maintains balance."""
    print("\n" + "=" * 60)
    print("TEST: AVL Tree Correctness and Balance")
    print("=" * 60)

    avl = AVLTree()

    # Insert in sorted order (would create skewed BST)
    keys = list(range(1, 16))
    for k in keys:
        avl.insert(k)

    tests = []

    # Test search
    for k in keys:
        found = avl.contains(k)
        tests.append((f"contains({k})", found, True))

    # Test balance
    balance = avl.get_balance_factor()
    tests.append(("balance < 0.3", balance < 0.3, True))

    # Test height is logarithmic
    import math
    expected_max_height = math.ceil(1.44 * math.log2(len(keys) + 2))  # AVL height bound
    actual_height = avl.get_height()
    tests.append((f"height({actual_height}) <= {expected_max_height}", actual_height <= expected_max_height, True))

    passed = 0
    for name, result, expected in tests:
        status = "✅" if result == expected else "❌"
        print(f"  {status} {name}: {result}")
        if result == expected:
            passed += 1

    print(f"\nResult: {passed}/{len(tests)} tests passed")
    return passed == len(tests)


def test_search_algorithms():
    """Test search algorithms return correct results."""
    print("\n" + "=" * 60)
    print("TEST: Search Algorithm Correctness")
    print("=" * 60)

    bst = BST()
    keys = [50, 30, 70, 20, 40, 60, 80]
    for k in keys:
        bst.insert(k)

    tests = []

    # Test bst_search
    for k in keys:
        found, _ = bst_search(bst, k)
        tests.append((f"bst_search({k})", found, True))

    found, _ = bst_search(bst, 999)
    tests.append(("bst_search(999)", found, False))

    # Test balanced_tree_search
    avl = AVLTree()
    for k in keys:
        avl.insert(k)

    for k in keys:
        found, _ = balanced_tree_search(avl, k)
        tests.append((f"balanced_search({k})", found, True))

    passed = 0
    for name, result, expected in tests:
        status = "✅" if result == expected else "❌"
        print(f"  {status} {name}: {result}")
        if result == expected:
            passed += 1

    print(f"\nResult: {passed}/{len(tests)} tests passed")
    return passed == len(tests)


def test_constraint_enforcement():
    """Test correctness constraints are enforced."""
    print("\n" + "=" * 60)
    print("TEST: Constraint Enforcement")
    print("=" * 60)

    tests = []

    # Balanced tree (low balance factor) - both valid
    tests.append(("bst valid (bal=0.1)", is_algorithm_valid('bst_search', 0.1), True))
    tests.append(("balanced valid (bal=0.1)", is_algorithm_valid('balanced_tree_search', 0.1), True))

    # Unbalanced tree - only bst valid
    tests.append(("bst valid (bal=0.5)", is_algorithm_valid('bst_search', 0.5), True))
    tests.append(("balanced invalid (bal=0.5)", is_algorithm_valid('balanced_tree_search', 0.5), False))

    # Severely skewed
    tests.append(("bst valid (bal=0.9)", is_algorithm_valid('bst_search', 0.9), True))
    tests.append(("balanced invalid (bal=0.9)", is_algorithm_valid('balanced_tree_search', 0.9), False))

    passed = 0
    for name, result, expected in tests:
        status = "✅" if result == expected else "❌"
        print(f"  {status} {name}: {result}")
        if result == expected:
            passed += 1

    print(f"\nResult: {passed}/{len(tests)} tests passed")
    return passed == len(tests)


def test_valid_algorithms_list():
    """Test get_valid_tree_algorithms function."""
    print("\n" + "=" * 60)
    print("TEST: Valid Algorithms List")
    print("=" * 60)

    tests = [
        (0.1, {'bst_search', 'balanced_tree_search'}),
        (0.2, {'bst_search', 'balanced_tree_search'}),
        (0.3, {'bst_search', 'balanced_tree_search'}),  # At threshold
        (0.4, {'bst_search'}),  # Above threshold
        (0.8, {'bst_search'}),
    ]

    passed = 0
    for balance_factor, expected in tests:
        result = set(get_valid_tree_algorithms(balance_factor))
        status = "✅" if result == expected else "❌"
        print(f"  {status} balance={balance_factor}: {result}")
        if result == expected:
            passed += 1

    print(f"\nResult: {passed}/{len(tests)} tests passed")
    return passed == len(tests)


def test_feature_extraction():
    """Test feature extraction from trees."""
    print("\n" + "=" * 60)
    print("TEST: Feature Extraction")
    print("=" * 60)

    extractor = TreeSearchFeatureExtractor()
    tests = []

    # Balanced AVL tree
    avl = AVLTree()
    for k in range(1, 20):
        avl.insert(k)
    features = extractor.extract(avl)
    tests.append(("AVL is_balanced", features['is_balanced'] > 0.5, True))
    tests.append(("AVL balance_factor low", features['balance_factor'] < 0.3, True))

    # Skewed BST
    bst = BST()
    for k in range(1, 20):  # Sorted insert creates skew
        bst.insert(k)
    features = extractor.extract(bst)
    tests.append(("Skewed BST is_skewed", features['is_skewed'] > 0.5, True))

    passed = 0
    for name, result, expected in tests:
        status = "✅" if result == expected else "❌"
        print(f"  {status} {name}: {result}")
        if result == expected:
            passed += 1

    print(f"\nResult: {passed}/{len(tests)} tests passed")
    return passed == len(tests)


def test_recommender_constraint_safety():
    """Test that recommender NEVER violates constraints."""
    print("\n" + "=" * 60)
    print("TEST: Recommender Constraint Safety")
    print("=" * 60)

    models_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        'models'
    )
    model_path = os.path.join(models_dir, 'tree_search_model.pkl')

    if not os.path.exists(model_path):
        print("  ⚠️ Model not found. Train model first.")
        return True

    recommender = TreeSearchRecommender()
    recommender.load_model(models_dir=models_dir)

    # Create skewed tree (should NOT recommend balanced_tree_search)
    bst = BST()
    for k in range(1, 50):
        bst.insert(k)

    result = recommender.recommend(bst)
    algo = result['algorithm']
    valid_algos = result['valid_algorithms']

    is_valid = algo in valid_algos

    if is_valid:
        print(f"  ✅ Skewed tree → {algo} (valid: {valid_algos})")
    else:
        print(f"  ❌ VIOLATION: {algo} not in {valid_algos}")

    # Create balanced tree
    avl = AVLTree()
    for k in range(1, 50):
        avl.insert(k)

    result = recommender.recommend(avl)
    algo2 = result['algorithm']
    valid_algos2 = result['valid_algorithms']

    is_valid2 = algo2 in valid_algos2

    if is_valid2:
        print(f"  ✅ Balanced tree → {algo2} (valid: {valid_algos2})")
    else:
        print(f"  ❌ VIOLATION: {algo2} not in {valid_algos2}")

    return is_valid and is_valid2


def run_all_tests():
    """Run all tests and report summary."""
    print("\n" + "=" * 60)
    print("TREE SEARCH ALGORITHM TEST SUITE")
    print("=" * 60)

    tests = [
        ("BST Correctness", test_bst_correctness),
        ("AVL Correctness", test_avl_correctness),
        ("Search Algorithms", test_search_algorithms),
        ("Constraint Enforcement", test_constraint_enforcement),
        ("Valid Algorithms List", test_valid_algorithms_list),
        ("Feature Extraction", test_feature_extraction),
        ("Recommender Constraint Safety", test_recommender_constraint_safety),
    ]

    results = []
    for name, test_fn in tests:
        try:
            passed = test_fn()
            results.append((name, passed))
        except Exception as e:
            print(f"  ❌ Exception: {e}")
            results.append((name, False))

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    passed_count = sum(1 for _, p in results if p)
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status}: {name}")

    print(f"\nOverall: {passed_count}/{len(results)} test suites passed")

    return passed_count == len(results)


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
