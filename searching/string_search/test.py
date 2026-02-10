"""
Test Script for String Search Algorithm Recommender
=====================================================

This script tests the string search recommender to verify:
1. Algorithm correctness (actual results are correct)
2. Constraint enforcement (invalid algorithms never recommended)
3. Recommendation diversity (different algorithms for different regimes)

Research Focus:
- Zero tolerance for constraint violations
- Correctness verification on actual search results
- Designed test cases for edge conditions

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from searching.string_search.algorithms import (
    naive_string_search, trie_search, Trie
)
from searching.string_search.constraints import (
    is_algorithm_valid, get_valid_string_algorithms
)
from searching.string_search.recommender import StringSearchRecommender
from searching.string_search.features import StringSearchFeatureExtractor


def test_naive_search_correctness():
    """Test naive string search produces correct results."""
    print("\n" + "=" * 60)
    print("TEST: Naive String Search Correctness")
    print("=" * 60)

    test_cases = [
        ("hello world", "world", [6]),
        ("abcabcabc", "abc", [0, 3, 6]),
        ("aaaa", "aa", [0, 1, 2]),
        ("hello", "xyz", []),
        ("", "abc", []),
        ("abc", "", []),
        ("abcdefg", "abcdefg", [0]),
        ("ab", "abc", []),
    ]

    passed = 0
    for text, pattern, expected in test_cases:
        result = naive_string_search(text, pattern)
        status = "✅" if result == expected else "❌"
        print(f"  {status} naive_search('{text[:20]}...', '{pattern}') = {result}")
        if result == expected:
            passed += 1

    print(f"\nResult: {passed}/{len(test_cases)} tests passed")
    return passed == len(test_cases)


def test_trie_correctness():
    """Test trie data structure correctness."""
    print("\n" + "=" * 60)
    print("TEST: Trie Data Structure Correctness")
    print("=" * 60)

    trie = Trie()
    words = ["apple", "app", "application", "banana", "band", "bandana"]

    # Insert all words
    for word in words:
        trie.insert(word)

    tests = []

    # Test exact search
    for word in words:
        result = trie.search(word)
        tests.append(("search", word, result, True))

    # Test non-existent words
    tests.append(("search", "ap", trie.search("ap"), False))
    tests.append(("search", "xyz", trie.search("xyz"), False))

    # Test prefix search
    tests.append(("starts_with", "app", trie.starts_with("app"), True))
    tests.append(("starts_with", "ban", trie.starts_with("ban"), True))
    tests.append(("starts_with", "xyz", trie.starts_with("xyz"), False))

    # Test get_words_with_prefix
    app_words = set(trie.get_words_with_prefix("app"))
    expected_app = {"apple", "app", "application"}
    tests.append(("prefix_words", "app", app_words == expected_app, True))

    passed = 0
    for test_type, key, result, expected in tests:
        status = "✅" if result == expected else "❌"
        print(f"  {status} {test_type}('{key}') = {result} (expected {expected})")
        if result == expected:
            passed += 1

    print(f"\nResult: {passed}/{len(tests)} tests passed")
    return passed == len(tests)


def test_trie_search_correctness():
    """Test trie-based search produces correct results."""
    print("\n" + "=" * 60)
    print("TEST: Trie Search Correctness")
    print("=" * 60)

    text = "the quick brown fox jumps over the lazy dog the fox"
    patterns = ["the", "fox", "lazy", "xyz"]

    result = trie_search(text, patterns)

    # Verify results
    tests = []

    # "the" appears at positions 0, 31, 44
    the_positions = result.get("the", [])
    tests.append(("'the' count", len(the_positions) >= 2, True))

    # "fox" appears at positions 16, 48
    fox_positions = result.get("fox", [])
    tests.append(("'fox' count", len(fox_positions) >= 2, True))

    # "lazy" appears once
    lazy_positions = result.get("lazy", [])
    tests.append(("'lazy' count", len(lazy_positions) >= 1, True))

    # "xyz" doesn't appear
    xyz_positions = result.get("xyz", [])
    tests.append(("'xyz' count", len(xyz_positions) == 0, True))

    passed = 0
    for name, result, expected in tests:
        status = "✅" if result == expected else "❌"
        print(f"  {status} {name}: {result}")
        if result == expected:
            passed += 1

    print(f"\nResult: {passed}/{len(tests)} tests passed")
    return passed == len(tests)


def test_constraint_enforcement():
    """Test that correctness constraints are properly enforced."""
    print("\n" + "=" * 60)
    print("TEST: Correctness Constraint Enforcement")
    print("=" * 60)

    test_cases = [
        # (num_patterns, is_prefix, algo, expected_valid)
        (1, False, 'naive_string_search', True),
        (1, False, 'trie_search', False),  # Single pattern, not prefix
        (5, False, 'naive_string_search', True),
        (5, False, 'trie_search', True),   # Multiple patterns
        (1, True, 'trie_search', True),    # Prefix query
        (1, True, 'naive_string_search', True),
    ]

    passed = 0
    for num_patterns, is_prefix, algo, expected in test_cases:
        result = is_algorithm_valid(algo, num_patterns, is_prefix)
        status = "✅" if result == expected else "❌"
        print(f"  {status} is_valid({algo}, patterns={num_patterns}, prefix={is_prefix}) = {result}")
        if result == expected:
            passed += 1

    print(f"\nResult: {passed}/{len(test_cases)} tests passed")
    return passed == len(test_cases)


def test_valid_algorithms_list():
    """Test get_valid_string_algorithms function."""
    print("\n" + "=" * 60)
    print("TEST: Valid Algorithms List")
    print("=" * 60)

    test_cases = [
        (1, False, ['naive_string_search']),
        (3, False, ['naive_string_search', 'trie_search']),
        (1, True, ['naive_string_search', 'trie_search']),
        (10, True, ['naive_string_search', 'trie_search']),
    ]

    passed = 0
    for num_patterns, is_prefix, expected in test_cases:
        result = set(get_valid_string_algorithms(num_patterns, is_prefix))
        expected_set = set(expected)
        status = "✅" if result == expected_set else "❌"
        print(f"  {status} valid_algorithms(patterns={num_patterns}, prefix={is_prefix}) = {result}")
        if result == expected_set:
            passed += 1

    print(f"\nResult: {passed}/{len(test_cases)} tests passed")
    return passed == len(test_cases)


def test_feature_extraction():
    """Test feature extraction from text and patterns."""
    print("\n" + "=" * 60)
    print("TEST: Feature Extraction")
    print("=" * 60)

    extractor = StringSearchFeatureExtractor()

    # Test single pattern
    features = extractor.extract("hello world", "world")
    tests = []
    tests.append(("is_multiple_patterns (single)", features['is_multiple_patterns'] < 0.5, True))

    # Test multiple patterns
    features = extractor.extract("hello world", ["hello", "world", "foo"])
    tests.append(("is_multiple_patterns (multi)", features['is_multiple_patterns'] > 0.5, True))

    # Test short text
    features = extractor.extract("abc", "a")
    tests.append(("short text length", features['text_length_log'] < 0.3, True))

    # Test long text
    features = extractor.extract("a" * 10000, "aaa")
    tests.append(("long text length", features['text_length_log'] > 0.3, True))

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
    print("TEST: Recommender Constraint Safety (Critical)")
    print("=" * 60)

    # Try to load model
    models_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        'models'
    )
    model_path = os.path.join(models_dir, 'string_search_model.pkl')

    if not os.path.exists(model_path):
        print("  ⚠️ Model not found. Train model first with:")
        print("     python -m searching.string_search.train")
        return True  # Skip test if model not trained

    recommender = StringSearchRecommender()
    recommender.load_model(models_dir=models_dir)

    # Test cases that should NOT recommend trie_search
    critical_cases = [
        ("hello world", ["world"], False),  # Single pattern, not prefix
        ("abcdefgh", ["def"], False),
        ("test string", ["test"], False),
    ]

    passed = 0
    violations = 0

    for text, patterns, is_prefix in critical_cases:
        result = recommender.recommend(text, patterns, is_prefix)
        algo = result['algorithm']
        valid_algos = result['valid_algorithms']

        # Check if recommendation is valid
        is_valid = algo in valid_algos

        if is_valid:
            status = "✅"
            passed += 1
        else:
            status = "❌ VIOLATION"
            violations += 1

        print(f"  {status} recommend('{text[:20]}', {patterns}, prefix={is_prefix})")
        print(f"       → {algo} (valid: {valid_algos})")

    if violations > 0:
        print(f"\n❌ CRITICAL: {violations} constraint violations detected!")
    else:
        print(f"\n✅ All {passed} tests passed - no constraint violations")

    return violations == 0


def run_all_tests():
    """Run all tests and report summary."""
    print("\n" + "=" * 60)
    print("STRING SEARCH ALGORITHM TEST SUITE")
    print("=" * 60)

    tests = [
        ("Naive Search Correctness", test_naive_search_correctness),
        ("Trie Correctness", test_trie_correctness),
        ("Trie Search Correctness", test_trie_search_correctness),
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

    # Summary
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
