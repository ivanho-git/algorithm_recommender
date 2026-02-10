"""
Test Script for Graph Search Algorithm Recommender
===================================================

Tests graph search recommender with focus on correctness constraints.

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import sys
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from searching.graph_search.recommender import GraphSearchRecommender
from searching.graph_search.algorithms import GRAPH_SEARCH_ALGORITHMS, get_valid_algorithms


def create_test_cases():
    """Create test cases focusing on correctness constraints."""
    test_cases = []

    # Test 1: Unweighted graph - BFS should be valid and recommended
    test_cases.append({
        'name': 'Unweighted sparse graph',
        'graph': {
            0: [(1, 1.0), (2, 1.0)],
            1: [(3, 1.0)],
            2: [(3, 1.0)],
            3: []
        },
        'has_heuristic': False,
        'must_be': ['bfs', 'dijkstra', 'bellman_ford'],
        'must_not_be': ['astar']  # No heuristic
    })

    # Test 2: Weighted graph with non-negative weights
    test_cases.append({
        'name': 'Weighted non-negative graph',
        'graph': {
            0: [(1, 4.0), (2, 1.0)],
            1: [(3, 1.0)],
            2: [(1, 2.0), (3, 5.0)],
            3: []
        },
        'has_heuristic': False,
        'must_be': ['dijkstra', 'bellman_ford'],
        'must_not_be': ['bfs', 'astar']
    })

    # Test 3: Graph with negative weights - ONLY Bellman-Ford valid
    test_cases.append({
        'name': 'Graph with negative weights',
        'graph': {
            0: [(1, 4.0), (2, 5.0)],
            1: [(2, -3.0)],  # Negative edge
            2: [(3, 2.0)],
            3: []
        },
        'has_heuristic': False,
        'must_be': ['bellman_ford'],
        'must_not_be': ['bfs', 'dijkstra', 'astar']
    })

    # Test 4: Weighted graph with heuristic - A* valid
    test_cases.append({
        'name': 'Weighted graph with heuristic',
        'graph': {
            0: [(1, 10.0), (2, 15.0)],
            1: [(2, 5.0), (3, 20.0)],
            2: [(3, 10.0)],
            3: []
        },
        'has_heuristic': True,
        'must_be': ['dijkstra', 'bellman_ford', 'astar'],
        'must_not_be': ['bfs']
    })

    # Test 5: Large unweighted graph
    test_cases.append({
        'name': 'Large unweighted graph',
        'graph': {i: [(j, 1.0) for j in range(i+1, min(i+4, 100))] for i in range(100)},
        'has_heuristic': False,
        'must_be': ['bfs', 'dijkstra', 'bellman_ford'],
        'must_not_be': ['astar']
    })

    return test_cases


def run_tests(recommender, verbose=True):
    """Run all tests."""
    test_cases = create_test_cases()
    results = {'total': len(test_cases), 'passed': 0, 'failed': 0}

    if verbose:
        print("=" * 70)
        print("GRAPH SEARCH RECOMMENDER - TEST RESULTS")
        print("=" * 70)

    for i, test_case in enumerate(test_cases):
        if verbose:
            print(f"\nTest {i + 1}: {test_case['name']}")
            print("-" * 50)

        result = recommender.recommend(
            test_case['graph'],
            has_heuristic=test_case['has_heuristic']
        )

        algorithm = result['algorithm']
        valid_algos = result['valid_algorithms']

        # Check correctness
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

    if verbose:
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print(f"Total: {results['total']}, Passed: {results['passed']}, Failed: {results['failed']}")

    return results


def test_correctness_constraints(recommender):
    """Test that correctness constraints are always satisfied."""
    print("\n" + "=" * 70)
    print("CORRECTNESS CONSTRAINT TESTS")
    print("=" * 70)

    violations = 0

    # Test: Negative weights should always get bellman_ford
    print("\nTest: Graphs with negative weights...")
    for _ in range(20):
        graph = {
            0: [(1, 5.0), (2, -3.0)],  # Negative weight
            1: [(2, 2.0)],
            2: []
        }
        result = recommender.recommend(graph, has_heuristic=False)
        if result['algorithm'] != 'bellman_ford':
            violations += 1
            print(f"  VIOLATION: Got {result['algorithm']} instead of bellman_ford")

    # Test: No heuristic should never get astar
    print("\nTest: Graphs without heuristic...")
    for _ in range(20):
        graph = {
            0: [(1, 5.0), (2, 3.0)],
            1: [(2, 2.0)],
            2: []
        }
        result = recommender.recommend(graph, has_heuristic=False)
        if result['algorithm'] == 'astar':
            violations += 1
            print(f"  VIOLATION: Got astar without heuristic")

    # Test: Weighted graph should never get bfs
    print("\nTest: Weighted graphs should not get BFS...")
    for _ in range(20):
        graph = {
            0: [(1, 5.0), (2, 3.0)],  # Different weights = weighted
            1: [(2, 2.0)],
            2: []
        }
        result = recommender.recommend(graph, has_heuristic=False)
        if result['algorithm'] == 'bfs':
            violations += 1
            print(f"  VIOLATION: Got bfs for weighted graph")

    print(f"\nTotal violations: {violations}")

    if violations == 0:
        print("✓ ALL CORRECTNESS CONSTRAINTS SATISFIED")
    else:
        print("✗ CORRECTNESS VIOLATIONS DETECTED")

    return violations == 0


def test_path_correctness(recommender):
    """Test that returned paths are actually correct."""
    print("\n" + "=" * 70)
    print("PATH CORRECTNESS TESTS")
    print("=" * 70)

    # Simple graph with known shortest path
    graph = {
        0: [(1, 1.0), (2, 4.0)],
        1: [(2, 2.0), (3, 5.0)],
        2: [(3, 1.0)],
        3: []
    }

    # Shortest path from 0 to 3 is: 0 -> 1 -> 2 -> 3 with cost 4
    path, cost, algo, explanation = recommender.execute_recommendation(
        graph, start=0, goal=3
    )

    print(f"Graph: Simple weighted graph")
    print(f"Algorithm used: {algo}")
    print(f"Path found: {path}")
    print(f"Cost: {cost}")

    # Verify path
    expected_cost = 4.0
    if path and abs(cost - expected_cost) < 0.01:
        print("✓ Path is correct!")
        return True
    else:
        print(f"✗ Expected cost {expected_cost}, got {cost}")
        return False


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    package_root = os.path.dirname(os.path.dirname(script_dir))
    model_path = os.path.join(package_root, 'models', 'graph_search_model.pkl')

    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Training a new model...")

        from searching.graph_search.train import train_graph_search_model
        recommender = train_graph_search_model(
            num_instances=300,
            output_path=model_path,
            verbose=True
        )
    else:
        recommender = GraphSearchRecommender()
        recommender.load_model(model_path)

    # Run tests
    results = run_tests(recommender, verbose=True)

    # Test correctness constraints
    constraints_ok = test_correctness_constraints(recommender)

    # Test path correctness
    paths_ok = test_path_correctness(recommender)

    print("\n" + "=" * 70)
    if results['failed'] == 0 and constraints_ok and paths_ok:
        print("OVERALL: ✓ ALL TESTS PASSED")
    else:
        print("OVERALL: ✗ SOME TESTS FAILED")
    print("=" * 70)


if __name__ == '__main__':
    main()
