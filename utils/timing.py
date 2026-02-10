"""
Timing Utilities for Algorithm Benchmarking
============================================

This module provides high-precision timing utilities for benchmarking algorithm
performance. Uses perf_counter for the highest available resolution.

Research Note:
- We use time.perf_counter() for sub-microsecond precision
- Multiple runs are averaged to reduce noise
- Warm-up runs are performed to mitigate JIT and cache effects

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import time
from typing import Callable, Any, Tuple, List
from functools import wraps
import statistics


class Timer:
    """
    A context manager for precise timing of code blocks.

    Example:
        with Timer() as t:
            result = some_algorithm(data)
        print(f"Execution time: {t.elapsed:.6f} seconds")

    Attributes:
        elapsed (float): The elapsed time in seconds after exiting the context.
    """

    def __init__(self):
        """Initialize the Timer with no elapsed time."""
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> 'Timer':
        """Start the timer when entering the context."""
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        """Stop the timer and compute elapsed time when exiting the context."""
        self.elapsed = time.perf_counter() - self._start


def benchmark_function(
    func: Callable,
    args: Tuple = (),
    kwargs: dict = None,
    num_runs: int = 5,
    warmup_runs: int = 1
) -> Tuple[float, float, Any]:
    """
    Benchmark a function with multiple runs and return timing statistics.

    This function performs warm-up runs to mitigate cache and JIT effects,
    then measures execution time over multiple runs to compute reliable statistics.

    Args:
        func: The function to benchmark.
        args: Positional arguments to pass to the function.
        kwargs: Keyword arguments to pass to the function.
        num_runs: Number of timed runs to perform.
        warmup_runs: Number of warm-up runs before timing.

    Returns:
        A tuple of (mean_time, std_dev, last_result) where:
        - mean_time: Average execution time in seconds
        - std_dev: Standard deviation of execution times
        - last_result: The result from the last function call

    Example:
        >>> def sort_algo(arr):
        ...     return sorted(arr)
        >>> mean, std, result = benchmark_function(sort_algo, ([3, 1, 2],))
        >>> print(f"Mean time: {mean:.6f}s ± {std:.6f}s")

    Research Note:
        The warm-up phase is critical for accurate measurements, especially
        for algorithms that benefit from CPU cache locality or Python's
        internal optimizations.
    """
    if kwargs is None:
        kwargs = {}

    # Warm-up runs - results discarded
    for _ in range(warmup_runs):
        func(*args, **kwargs)

    # Timed runs
    times: List[float] = []
    result: Any = None

    for _ in range(num_runs):
        with Timer() as t:
            result = func(*args, **kwargs)
        times.append(t.elapsed)

    mean_time = statistics.mean(times)
    std_dev = statistics.stdev(times) if len(times) > 1 else 0.0

    return mean_time, std_dev, result


def timed(func: Callable) -> Callable:
    """
    Decorator to automatically time function execution.

    The execution time is printed to stdout after each call.

    Args:
        func: The function to wrap with timing.

    Returns:
        The wrapped function that prints timing information.

    Example:
        >>> @timed
        ... def slow_function():
        ...     time.sleep(0.1)
        >>> slow_function()
        slow_function executed in 0.100123 seconds
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        with Timer() as t:
            result = func(*args, **kwargs)
        print(f"{func.__name__} executed in {t.elapsed:.6f} seconds")
        return result
    return wrapper
