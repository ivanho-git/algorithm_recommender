"""
Performance Analyzer Module
===========================

This module provides competitive analysis features for the algorithm
recommendation system, including:

1. Theoretical operation estimation based on Big O complexity
2. Live competitive benchmarking with shadow execution
3. Comprehensive algorithm complexity metadata

Author: Ibhan Mukherjee
Version: 1.0.0
"""

import time
import math
from typing import Dict, List, Tuple, Optional, Any, Callable, Union
from dataclasses import dataclass


# =============================================================================
# ALGORITHM COMPLEXITY METADATA
# =============================================================================

ALGORITHM_METADATA: Dict[str, Dict[str, str]] = {
    # Sorting Algorithms
    'insertion_sort': {
        'big_o_notation': r'$O(n^2)$',
        'complexity_class': 'Quadratic',
        'best_case': r'$O(n)$',
        'worst_case': r'$O(n^2)$',
        'average_case': r'$O(n^2)$',
        'space_complexity': r'$O(1)$',
        'operation_type': 'comparisons'
    },
    'selection_sort': {
        'big_o_notation': r'$O(n^2)$',
        'complexity_class': 'Quadratic',
        'best_case': r'$O(n^2)$',
        'worst_case': r'$O(n^2)$',
        'average_case': r'$O(n^2)$',
        'space_complexity': r'$O(1)$',
        'operation_type': 'comparisons'
    },
    'merge_sort': {
        'big_o_notation': r'$O(n \log n)$',
        'complexity_class': 'Linearithmic',
        'best_case': r'$O(n \log n)$',
        'worst_case': r'$O(n \log n)$',
        'average_case': r'$O(n \log n)$',
        'space_complexity': r'$O(n)$',
        'operation_type': 'comparisons'
    },
    'quick_sort': {
        'big_o_notation': r'$O(n \log n)$',
        'complexity_class': 'Linearithmic',
        'best_case': r'$O(n \log n)$',
        'worst_case': r'$O(n^2)$',
        'average_case': r'$O(n \log n)$',
        'space_complexity': r'$O(\log n)$',
        'operation_type': 'comparisons'
    },
    'heap_sort': {
        'big_o_notation': r'$O(n \log n)$',
        'complexity_class': 'Linearithmic',
        'best_case': r'$O(n \log n)$',
        'worst_case': r'$O(n \log n)$',
        'average_case': r'$O(n \log n)$',
        'space_complexity': r'$O(1)$',
        'operation_type': 'comparisons'
    },

    # Array Search Algorithms
    'linear_search': {
        'big_o_notation': r'$O(n)$',
        'complexity_class': 'Linear',
        'best_case': r'$O(1)$',
        'worst_case': r'$O(n)$',
        'average_case': r'$O(n)$',
        'space_complexity': r'$O(1)$',
        'operation_type': 'comparisons'
    },
    'binary_search': {
        'big_o_notation': r'$O(\log n)$',
        'complexity_class': 'Logarithmic',
        'best_case': r'$O(1)$',
        'worst_case': r'$O(\log n)$',
        'average_case': r'$O(\log n)$',
        'space_complexity': r'$O(1)$',
        'operation_type': 'comparisons'
    },
    'jump_search': {
        'big_o_notation': r'$O(\sqrt{n})$',
        'complexity_class': 'Sublinear',
        'best_case': r'$O(1)$',
        'worst_case': r'$O(\sqrt{n})$',
        'average_case': r'$O(\sqrt{n})$',
        'space_complexity': r'$O(1)$',
        'operation_type': 'comparisons'
    },
    'exponential_search': {
        'big_o_notation': r'$O(\log n)$',
        'complexity_class': 'Logarithmic',
        'best_case': r'$O(1)$',
        'worst_case': r'$O(\log n)$',
        'average_case': r'$O(\log n)$',
        'space_complexity': r'$O(1)$',
        'operation_type': 'comparisons'
    },

    # Graph Search Algorithms
    'bfs': {
        'big_o_notation': r'$O(V + E)$',
        'complexity_class': 'Linear',
        'best_case': r'$O(1)$',
        'worst_case': r'$O(V + E)$',
        'average_case': r'$O(V + E)$',
        'space_complexity': r'$O(V)$',
        'operation_type': 'traversals'
    },
    'dijkstra': {
        'big_o_notation': r'$O((V + E) \log V)$',
        'complexity_class': 'Linearithmic',
        'best_case': r'$O(1)$',
        'worst_case': r'$O((V + E) \log V)$',
        'average_case': r'$O((V + E) \log V)$',
        'space_complexity': r'$O(V)$',
        'operation_type': 'traversals'
    },
    'bellman_ford': {
        'big_o_notation': r'$O(VE)$',
        'complexity_class': 'Polynomial',
        'best_case': r'$O(E)$',
        'worst_case': r'$O(VE)$',
        'average_case': r'$O(VE)$',
        'space_complexity': r'$O(V)$',
        'operation_type': 'relaxations'
    },
    'astar': {
        'big_o_notation': r'$O(E)$',
        'complexity_class': 'Linear',
        'best_case': r'$O(1)$',
        'worst_case': r'$O((V + E) \log V)$',
        'average_case': r'$O(E)$',
        'space_complexity': r'$O(V)$',
        'operation_type': 'traversals'
    },

    # String Search Algorithms
    'naive_string_search': {
        'big_o_notation': r'$O(nm)$',
        'complexity_class': 'Polynomial',
        'best_case': r'$O(n)$',
        'worst_case': r'$O(nm)$',
        'average_case': r'$O(nm)$',
        'space_complexity': r'$O(1)$',
        'operation_type': 'comparisons'
    },
    'trie_search': {
        'big_o_notation': r'$O(m)$',
        'complexity_class': 'Linear',
        'best_case': r'$O(m)$',
        'worst_case': r'$O(m)$',
        'average_case': r'$O(m)$',
        'space_complexity': r'$O(\Sigma |patterns|)$',
        'operation_type': 'traversals'
    },

    # Tree Search Algorithms
    'bst_search': {
        'big_o_notation': r'$O(h)$',
        'complexity_class': 'Logarithmic',
        'best_case': r'$O(1)$',
        'worst_case': r'$O(n)$',
        'average_case': r'$O(\log n)$',
        'space_complexity': r'$O(1)$',
        'operation_type': 'comparisons'
    },
    'balanced_tree_search': {
        'big_o_notation': r'$O(\log n)$',
        'complexity_class': 'Logarithmic',
        'best_case': r'$O(1)$',
        'worst_case': r'$O(\log n)$',
        'average_case': r'$O(\log n)$',
        'space_complexity': r'$O(1)$',
        'operation_type': 'comparisons'
    }
}


@dataclass
class BenchmarkResult:
    """Result of a single algorithm benchmark."""
    algorithm: str
    execution_time_ns: int
    est_operations: int
    complexity: str
    is_selected: bool


@dataclass
class CompetitiveAnalysis:
    """Complete competitive analysis results."""
    selected_algorithm: str
    comparison_table: List[Dict[str, Any]]
    benchmark_results: Optional[List[Dict[str, Any]]]
    relative_speedup: Optional[str]
    fastest_algorithm: Optional[str]


class PerformanceAnalyzer:
    """
    Provides competitive analysis and performance benchmarking for algorithms.

    This class enables:
    - Theoretical operation estimation based on complexity
    - Live benchmarking with shadow execution
    - Comparative analysis against valid alternatives

    Usage:
        analyzer = PerformanceAnalyzer()

        # Get estimated operations
        ops = analyzer.estimate_operations('quick_sort', n=1000)

        # Run competitive benchmark
        results = analyzer.run_competitive_benchmark(
            task_type='sorting',
            selected_algo='quick_sort',
            valid_algos=['quick_sort', 'merge_sort', 'heap_sort'],
            input_data=my_array
        )
    """

    # Safe input size threshold for shadow execution
    SAFE_INPUT_SIZE = 10000

    # Maximum number of shadow candidates
    MAX_SHADOW_CANDIDATES = 2

    def __init__(self):
        """Initialize the performance analyzer."""
        self._algorithm_funcs: Dict[str, Callable] = {}

    def register_algorithms(self, task_type: str, algorithms: Dict[str, Callable]):
        """
        Register algorithm functions for benchmarking.

        Args:
            task_type: Type of task (sorting, array_search, graph_search)
            algorithms: Dictionary mapping algorithm names to functions
        """
        for name, func in algorithms.items():
            self._algorithm_funcs[name] = func

    def estimate_operations(
        self,
        algorithm_name: str,
        input_data: Any = None,
        n: Optional[int] = None,
        v: Optional[int] = None,
        e: Optional[int] = None
    ) -> int:
        """
        Estimate the number of basic operations for an algorithm.

        Uses mathematical complexity functions to calculate rough operation counts:
        - O(n): n operations
        - O(n log n): n * log2(n) operations
        - O(n²): n² operations
        - O(log n): log2(n) operations
        - O(√n): √n operations
        - O(V + E): V + E operations
        - O(VE): V * E operations
        - O((V + E) log V): (V + E) * log2(V) operations

        Args:
            algorithm_name: Name of the algorithm
            input_data: The input data (array, graph, etc.)
            n: Input size (array length). Auto-detected if input_data provided.
            v: Number of vertices (for graph algorithms)
            e: Number of edges (for graph algorithms)

        Returns:
            Estimated number of operations

        Example:
            >>> analyzer = PerformanceAnalyzer()
            >>> analyzer.estimate_operations('quick_sort', n=1000)
            9966  # approximately 1000 * log2(1000)
        """
        # Determine input size
        if n is None and input_data is not None:
            if isinstance(input_data, (list, tuple)):
                n = len(input_data)
            elif isinstance(input_data, dict):
                # Graph: count vertices and edges
                v = len(input_data)
                e = sum(len(edges) for edges in input_data.values())

        if n is None and v is None:
            return 0

        metadata = ALGORITHM_METADATA.get(algorithm_name, {})
        big_o = metadata.get('big_o_notation', r'$O(n)$')

        # Parse complexity and calculate operations
        return self._calculate_operations_from_complexity(big_o, n, v, e)

    def _calculate_operations_from_complexity(
        self,
        big_o: str,
        n: Optional[int] = None,
        v: Optional[int] = None,
        e: Optional[int] = None
    ) -> int:
        """
        Calculate estimated operations based on Big O notation.

        Args:
            big_o: Big O notation string (LaTeX formatted)
            n: Array size
            v: Vertex count
            e: Edge count

        Returns:
            Estimated operation count
        """
        if n is not None and n <= 0:
            n = 1
        if v is not None and v <= 0:
            v = 1
        if e is not None and e <= 0:
            e = 1

        # Handle array-based algorithms
        if n is not None:
            # O(1)
            if 'O(1)' in big_o:
                return 1

            # O(h) - tree height, approximate as log(n) for balanced, n for worst
            if 'O(h)' in big_o:
                return max(1, int(math.sqrt(n) * math.log2(max(2, n))))

            # O(nm) - string search: n*m where m is pattern length (approximate m as sqrt(n))
            if 'nm' in big_o:
                m = max(1, int(math.sqrt(n)))
                return max(1, n * m)

            # O(m) - trie search per pattern (m = pattern length, approximate)
            if 'O(m)' in big_o and 'n' not in big_o:
                return max(1, int(math.sqrt(n)))

            # O(√n) or O(\sqrt{n}) - check before log n patterns
            if r'\sqrt' in big_o:
                return max(1, int(math.sqrt(n)))

            # O(log n) - pure logarithmic (not n log n)
            if r'\log n' in big_o and 'n' not in big_o.replace(r'\log n', '').replace(r'\log', ''):
                return max(1, int(math.log2(n)))

            # O(n log n) or O(n \log n)
            if r'\log' in big_o and 'n' in big_o:
                return max(1, int(n * math.log2(n))) if n > 1 else 1

            # O(n²) or O(n^2)
            if 'n^2' in big_o or 'n²' in big_o:
                return n * n

            # O(n)
            if 'n' in big_o:
                return n

        # Handle graph algorithms
        if v is not None and e is not None:
            # O(VE)
            if 'VE' in big_o and r'\log' not in big_o:
                return v * e

            # O((V + E) log V)
            if r'\log V' in big_o:
                return max(1, int((v + e) * math.log2(v))) if v > 1 else (v + e)

            # O(V + E)
            if 'V + E' in big_o or 'V+E' in big_o:
                return v + e

            # O(E) - for A*
            if 'O(E)' in big_o:
                return e

        # Default fallback
        return n if n is not None else (v + e if v and e else 1)

    def get_algorithm_metadata(self, algorithm_name: str) -> Dict[str, str]:
        """
        Get complexity metadata for an algorithm.

        Args:
            algorithm_name: Name of the algorithm

        Returns:
            Dictionary with complexity metadata including:
            - big_o_notation
            - complexity_class
            - best_case
            - worst_case
        """
        return ALGORITHM_METADATA.get(algorithm_name, {
            'big_o_notation': r'$O(?)$',
            'complexity_class': 'Unknown',
            'best_case': r'$O(?)$',
            'worst_case': r'$O(?)$'
        })

    def run_competitive_benchmark(
        self,
        task_type: str,
        selected_algo: str,
        valid_algos: List[str],
        input_data: Any,
        algorithm_funcs: Dict[str, Callable],
        target: Any = None,
        start_node: Any = None,
        goal_node: Any = None,
        **kwargs
    ) -> CompetitiveAnalysis:
        """
        Run competitive benchmarking against valid alternatives.

        Executes the selected algorithm and up to 2 shadow candidates
        (if input size is safe) to measure relative performance.

        Args:
            task_type: Type of task (sorting, array_search, graph_search)
            selected_algo: The recommended algorithm
            valid_algos: List of valid algorithm names
            input_data: The input data
            algorithm_funcs: Dictionary mapping algo names to functions
            target: Search target (for array search)
            start_node: Start node (for graph search)
            goal_node: Goal node (for graph search)
            **kwargs: Additional arguments for algorithm execution

        Returns:
            CompetitiveAnalysis with comparison table and benchmark results
        """
        # Calculate input size
        if isinstance(input_data, (list, tuple)):
            input_size = len(input_data)
            v, e = None, None
        elif isinstance(input_data, dict):
            # Graph
            v = len(input_data)
            e = sum(len(edges) for edges in input_data.values())
            input_size = v + e
        elif isinstance(input_data, str):
            # String text
            input_size = len(input_data)
            v, e = None, None
        else:
            # Tree or other object - use kwargs for size
            input_size = kwargs.get('tree_size', 100)
            v, e = None, None

        # Build comparison table for all valid algorithms
        comparison_table = []
        for algo in valid_algos:
            est_ops = self.estimate_operations(
                algo, input_data=input_data, n=input_size if not v else None, v=v, e=e
            )
            metadata = self.get_algorithm_metadata(algo)

            comparison_table.append({
                'algorithm': algo,
                'est_ops': est_ops,
                'complexity': metadata.get('big_o_notation', r'$O(?)$'),
                'complexity_class': metadata.get('complexity_class', 'Unknown'),
                'best_case': metadata.get('best_case', r'$O(?)$'),
                'worst_case': metadata.get('worst_case', r'$O(?)$'),
                'is_selected': algo == selected_algo
            })

        # Sort by estimated operations
        comparison_table.sort(key=lambda x: x['est_ops'])

        # Run shadow benchmarks if input size is safe
        benchmark_results = None
        relative_speedup = None
        fastest_algorithm = None

        if input_size <= self.SAFE_INPUT_SIZE:
            benchmark_results = []

            # Select shadow candidates (excluding selected algorithm)
            shadow_candidates = [a for a in valid_algos if a != selected_algo]
            shadow_candidates = shadow_candidates[:self.MAX_SHADOW_CANDIDATES]

            # Benchmark algorithms
            all_to_benchmark = [selected_algo] + shadow_candidates

            for algo in all_to_benchmark:
                if algo not in algorithm_funcs:
                    continue

                exec_time_ns = self._benchmark_algorithm(
                    task_type=task_type,
                    algorithm_func=algorithm_funcs[algo],
                    input_data=input_data,
                    target=target,
                    start_node=start_node,
                    goal_node=goal_node,
                    algo_name=algo,
                    **kwargs
                )

                benchmark_results.append({
                    'algorithm': algo,
                    'execution_time_ns': exec_time_ns,
                    'is_selected': algo == selected_algo
                })

            # Sort by execution time
            benchmark_results.sort(key=lambda x: x['execution_time_ns'])

            if benchmark_results:
                fastest_algorithm = benchmark_results[0]['algorithm']

                # Calculate relative speedup
                selected_time = next(
                    (b['execution_time_ns'] for b in benchmark_results if b['is_selected']),
                    None
                )
                runner_up_time = next(
                    (b['execution_time_ns'] for b in benchmark_results if not b['is_selected']),
                    None
                )

                if selected_time and runner_up_time and runner_up_time > 0:
                    speedup = runner_up_time / selected_time
                    if speedup >= 1.0:
                        relative_speedup = f"Recommended algorithm was {speedup:.1f}x faster than the runner-up"
                    else:
                        slowdown = 1.0 / speedup
                        relative_speedup = f"Runner-up was {slowdown:.1f}x faster than recommended algorithm"

        return CompetitiveAnalysis(
            selected_algorithm=selected_algo,
            comparison_table=comparison_table,
            benchmark_results=benchmark_results,
            relative_speedup=relative_speedup,
            fastest_algorithm=fastest_algorithm
        )

    def _benchmark_algorithm(
        self,
        task_type: str,
        algorithm_func: Callable,
        input_data: Any,
        target: Any = None,
        start_node: Any = None,
        goal_node: Any = None,
        **kwargs
    ) -> int:
        """
        Benchmark a single algorithm execution.

        Uses time.perf_counter_ns() for nanosecond precision.

        Args:
            task_type: Type of task
            algorithm_func: The algorithm function to benchmark
            input_data: Input data
            target: Search target (for array search)
            start_node: Start node (for graph search)
            goal_node: Goal node (for graph search)

        Returns:
            Execution time in nanoseconds
        """
        try:
            if task_type == 'sorting':
                start_time = time.perf_counter_ns()
                algorithm_func(input_data)
                end_time = time.perf_counter_ns()

            elif task_type == 'array_search':
                start_time = time.perf_counter_ns()
                algorithm_func(input_data, target)
                end_time = time.perf_counter_ns()

            elif task_type == 'graph_search':
                start_time = time.perf_counter_ns()
                algorithm_func(input_data, start_node, goal_node)
                end_time = time.perf_counter_ns()

            elif task_type == 'string_search':
                text = kwargs.get('text', '')
                patterns = kwargs.get('patterns', [])
                algo_name = kwargs.get('algo_name', '')
                start_time = time.perf_counter_ns()
                if 'naive' in algo_name and patterns:
                    for p in patterns:
                        algorithm_func(text, p)
                elif patterns:
                    algorithm_func(text, patterns)
                end_time = time.perf_counter_ns()

            elif task_type == 'tree_search':
                tree = kwargs.get('tree', input_data)
                search_key = kwargs.get('search_key', target)
                start_time = time.perf_counter_ns()
                algorithm_func(tree, search_key)
                end_time = time.perf_counter_ns()

            else:
                return 0

            return end_time - start_time

        except Exception:
            # Return a large value if algorithm fails
            return 10**12

    def generate_comparison_summary(
        self,
        analysis: CompetitiveAnalysis
    ) -> Dict[str, Any]:
        """
        Generate a summary suitable for API response.

        Args:
            analysis: The competitive analysis result

        Returns:
            Dictionary with formatted comparison data
        """
        summary = {
            'selected_algorithm': analysis.selected_algorithm,
            'comparison_table': analysis.comparison_table,
        }

        if analysis.benchmark_results:
            summary['benchmark_results'] = analysis.benchmark_results
            summary['relative_speedup'] = analysis.relative_speedup
            summary['fastest_algorithm'] = analysis.fastest_algorithm

        return summary


# Convenience function for quick operation estimation
def estimate_operations(algorithm_name: str, input_data: Any) -> int:
    """
    Convenience function to estimate operations for an algorithm.

    Args:
        algorithm_name: Name of the algorithm
        input_data: Input data (array, graph, etc.)

    Returns:
        Estimated number of operations
    """
    analyzer = PerformanceAnalyzer()
    return analyzer.estimate_operations(algorithm_name, input_data=input_data)
