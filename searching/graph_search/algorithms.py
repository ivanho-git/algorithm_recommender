"""
Graph Search Algorithm Implementations
======================================

This module provides implementations of classic graph searching algorithms
for shortest path finding. Each algorithm has specific applicability
constraints that MUST be respected.

Algorithm Catalog:
- BFS: O(V + E), unweighted graphs only
- Dijkstra: O((V + E) log V), non-negative weights only
- Bellman-Ford: O(VE), handles negative weights
- A*: O(E), requires admissible heuristic

Graph Representation:
All algorithms use adjacency list format:
{node: [(neighbor, weight), ...], ...}

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import Dict, List, Tuple, Optional, Callable, Any, Set
import heapq
from collections import deque
import math


# Type aliases for clarity
Node = Any
Weight = float
Graph = Dict[Node, List[Tuple[Node, Weight]]]
HeuristicFunc = Callable[[Node, Node], float]


def bfs_search(
    graph: Graph,
    start: Node,
    goal: Node,
    **kwargs
) -> Tuple[Optional[List[Node]], float]:
    """
    Breadth-First Search - For unweighted graphs.

    Algorithm Overview:
    Explores all neighbors at current depth before moving to next level.
    Guarantees shortest path in terms of number of edges.

    Time Complexity: O(V + E)
    Space Complexity: O(V)

    Preconditions:
    - Graph MUST be unweighted (all edge weights should be 1 or equal)
    - For weighted graphs, BFS does NOT guarantee shortest path

    Args:
        graph: Adjacency list representation.
        start: Starting node.
        goal: Target node.
        **kwargs: Ignored (for interface consistency).

    Returns:
        Tuple of (path, cost) where path is list of nodes or None if not found.
        Cost is the number of edges (path length - 1).

    Example:
        >>> graph = {0: [(1, 1), (2, 1)], 1: [(3, 1)], 2: [(3, 1)], 3: []}
        >>> path, cost = bfs_search(graph, 0, 3)
        >>> print(path)
        [0, 1, 3]
    """
    if start == goal:
        return [start], 0

    if start not in graph:
        return None, float('inf')

    visited: Set[Node] = {start}
    queue: deque = deque([(start, [start])])

    while queue:
        current, path = queue.popleft()

        for neighbor, weight in graph.get(current, []):
            if neighbor not in visited:
                new_path = path + [neighbor]

                if neighbor == goal:
                    return new_path, len(new_path) - 1

                visited.add(neighbor)
                queue.append((neighbor, new_path))

    return None, float('inf')


def dijkstra_search(
    graph: Graph,
    start: Node,
    goal: Node,
    **kwargs
) -> Tuple[Optional[List[Node]], float]:
    """
    Dijkstra's Algorithm - For weighted graphs with non-negative weights.

    Algorithm Overview:
    Greedy algorithm that always expands the node with minimum distance.
    Uses priority queue for efficient minimum extraction.

    Time Complexity: O((V + E) log V) with binary heap
    Space Complexity: O(V)

    Preconditions:
    - All edge weights MUST be non-negative
    - Negative weights cause INCORRECT results

    Optimal Use Cases:
    - Road networks
    - Weighted graphs with non-negative edges
    - When you need exact shortest paths

    Args:
        graph: Adjacency list with weights.
        start: Starting node.
        goal: Target node.
        **kwargs: Ignored.

    Returns:
        Tuple of (path, cost). Path is None if unreachable.

    Example:
        >>> graph = {0: [(1, 4), (2, 1)], 1: [(3, 1)], 2: [(1, 2), (3, 5)], 3: []}
        >>> path, cost = dijkstra_search(graph, 0, 3)
        >>> print(path, cost)
        [0, 2, 1, 3] 4
    """
    if start == goal:
        return [start], 0

    if start not in graph:
        return None, float('inf')

    # Distance and predecessor tracking
    distances: Dict[Node, float] = {start: 0}
    predecessors: Dict[Node, Optional[Node]] = {start: None}

    # Priority queue: (distance, node)
    pq: List[Tuple[float, Node]] = [(0, start)]
    visited: Set[Node] = set()

    while pq:
        current_dist, current = heapq.heappop(pq)

        if current in visited:
            continue

        visited.add(current)

        if current == goal:
            # Reconstruct path
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = predecessors[node]
            return path[::-1], current_dist

        for neighbor, weight in graph.get(current, []):
            if neighbor not in visited:
                new_dist = current_dist + weight

                if neighbor not in distances or new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    predecessors[neighbor] = current
                    heapq.heappush(pq, (new_dist, neighbor))

    return None, float('inf')


def bellman_ford_search(
    graph: Graph,
    start: Node,
    goal: Node,
    **kwargs
) -> Tuple[Optional[List[Node]], float]:
    """
    Bellman-Ford Algorithm - Handles negative edge weights.

    Algorithm Overview:
    Relaxes all edges V-1 times. Can detect negative cycles.
    Slower than Dijkstra but handles negative weights.

    Time Complexity: O(VE)
    Space Complexity: O(V)

    Preconditions:
    - Can handle negative weights
    - Detects negative cycles (returns None if present)

    Optimal Use Cases:
    - Graphs with negative edge weights
    - When negative cycle detection is needed
    - Currency arbitrage detection

    Args:
        graph: Adjacency list with weights (can be negative).
        start: Starting node.
        goal: Target node.
        **kwargs: Ignored.

    Returns:
        Tuple of (path, cost). None if unreachable or negative cycle.

    Example:
        >>> graph = {0: [(1, 4), (2, 5)], 1: [(2, -3)], 2: []}
        >>> path, cost = bellman_ford_search(graph, 0, 2)
        >>> print(cost)
        1
    """
    if start == goal:
        return [start], 0

    if start not in graph:
        return None, float('inf')

    # Get all nodes
    nodes = set(graph.keys())
    for neighbors in graph.values():
        for neighbor, _ in neighbors:
            nodes.add(neighbor)

    n = len(nodes)

    # Initialize distances
    distances: Dict[Node, float] = {node: float('inf') for node in nodes}
    distances[start] = 0
    predecessors: Dict[Node, Optional[Node]] = {node: None for node in nodes}

    # Get all edges
    edges: List[Tuple[Node, Node, float]] = []
    for u in graph:
        for v, w in graph[u]:
            edges.append((u, v, w))

    # Relax edges V-1 times
    for _ in range(n - 1):
        updated = False
        for u, v, w in edges:
            if distances[u] != float('inf') and distances[u] + w < distances[v]:
                distances[v] = distances[u] + w
                predecessors[v] = u
                updated = True

        if not updated:
            break

    # Check for negative cycles
    for u, v, w in edges:
        if distances[u] != float('inf') and distances[u] + w < distances[v]:
            return None, float('inf')  # Negative cycle detected

    if distances[goal] == float('inf'):
        return None, float('inf')

    # Reconstruct path
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = predecessors[node]

    return path[::-1], distances[goal]


def astar_search(
    graph: Graph,
    start: Node,
    goal: Node,
    heuristic: Optional[HeuristicFunc] = None,
    node_positions: Optional[Dict[Node, Tuple[float, float]]] = None,
    **kwargs
) -> Tuple[Optional[List[Node]], float]:
    """
    A* Search - Informed search with heuristic.

    Algorithm Overview:
    Combines Dijkstra with heuristic guidance. Uses f(n) = g(n) + h(n)
    where g(n) is cost so far and h(n) is estimated cost to goal.

    Time Complexity: O(E) with perfect heuristic, O((V + E) log V) worst case
    Space Complexity: O(V)

    Preconditions:
    - Heuristic MUST be admissible (never overestimate)
    - Heuristic MUST be available
    - Works best with non-negative edge weights

    Optimal Use Cases:
    - Pathfinding with spatial information
    - Game AI navigation
    - When good heuristics are available

    Args:
        graph: Adjacency list with weights.
        start: Starting node.
        goal: Target node.
        heuristic: Function h(node, goal) -> estimated cost.
        node_positions: Optional positions for default Euclidean heuristic.
        **kwargs: Ignored.

    Returns:
        Tuple of (path, cost). None if unreachable.

    Example:
        >>> graph = {0: [(1, 1), (2, 4)], 1: [(2, 2), (3, 5)], 2: [(3, 1)], 3: []}
        >>> positions = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (2, 1)}
        >>> path, cost = astar_search(graph, 0, 3, node_positions=positions)
    """
    if start == goal:
        return [start], 0

    if start not in graph:
        return None, float('inf')

    # Default heuristic using Euclidean distance if positions provided
    if heuristic is None:
        if node_positions is not None:
            def euclidean_heuristic(node: Node, goal: Node) -> float:
                if node in node_positions and goal in node_positions:
                    x1, y1 = node_positions[node]
                    x2, y2 = node_positions[goal]
                    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                return 0
            heuristic = euclidean_heuristic
        else:
            # No heuristic - behaves like Dijkstra
            heuristic = lambda n, g: 0

    # g_score: cost from start to node
    g_score: Dict[Node, float] = {start: 0}

    # f_score: g_score + heuristic
    f_score: Dict[Node, float] = {start: heuristic(start, goal)}

    # Priority queue: (f_score, g_score, node)
    # Include g_score to break ties in favor of nodes closer to goal
    open_set: List[Tuple[float, float, Node]] = [(f_score[start], 0, start)]

    predecessors: Dict[Node, Optional[Node]] = {start: None}
    closed_set: Set[Node] = set()

    while open_set:
        _, current_g, current = heapq.heappop(open_set)

        if current in closed_set:
            continue

        if current == goal:
            # Reconstruct path
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = predecessors[node]
            return path[::-1], current_g

        closed_set.add(current)

        for neighbor, weight in graph.get(current, []):
            if neighbor in closed_set:
                continue

            tentative_g = current_g + weight

            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                f = tentative_g + heuristic(neighbor, goal)
                f_score[neighbor] = f
                predecessors[neighbor] = current
                heapq.heappush(open_set, (f, tentative_g, neighbor))

    return None, float('inf')


# Dictionary mapping algorithm names to functions
GRAPH_SEARCH_ALGORITHMS: Dict[str, Callable] = {
    'bfs': bfs_search,
    'dijkstra': dijkstra_search,
    'bellman_ford': bellman_ford_search,
    'astar': astar_search
}

# Algorithm applicability constraints (STRICT)
ALGORITHM_CONSTRAINTS = {
    'bfs': {
        'requires_unweighted': True,
        'requires_non_negative': True,
        'requires_heuristic': False,
        'handles_negative': False,
        'description': 'For unweighted graphs only'
    },
    'dijkstra': {
        'requires_unweighted': False,
        'requires_non_negative': True,
        'requires_heuristic': False,
        'handles_negative': False,
        'description': 'For weighted graphs with non-negative weights'
    },
    'bellman_ford': {
        'requires_unweighted': False,
        'requires_non_negative': False,
        'requires_heuristic': False,
        'handles_negative': True,
        'description': 'Handles negative weights, detects negative cycles'
    },
    'astar': {
        'requires_unweighted': False,
        'requires_non_negative': True,
        'requires_heuristic': True,
        'handles_negative': False,
        'description': 'Requires heuristic, optimal with admissible heuristic'
    }
}


def get_valid_algorithms(
    is_weighted: bool,
    has_negative_weights: bool,
    has_heuristic: bool
) -> List[str]:
    """
    Get list of valid algorithms for given graph properties.

    Args:
        is_weighted: Whether the graph has varying edge weights.
        has_negative_weights: Whether any edge has negative weight.
        has_heuristic: Whether a heuristic function is available.

    Returns:
        List of valid algorithm names.

    Example:
        >>> get_valid_algorithms(is_weighted=False, has_negative_weights=False, has_heuristic=False)
        ['bfs', 'dijkstra', 'bellman_ford']
        >>> get_valid_algorithms(is_weighted=True, has_negative_weights=True, has_heuristic=False)
        ['bellman_ford']
    """
    valid = []

    for name, constraints in ALGORITHM_CONSTRAINTS.items():
        # BFS requires unweighted
        if constraints['requires_unweighted'] and is_weighted:
            continue

        # Check negative weight handling
        if has_negative_weights and not constraints['handles_negative']:
            continue

        # A* requires heuristic
        if constraints['requires_heuristic'] and not has_heuristic:
            continue

        valid.append(name)

    return valid
