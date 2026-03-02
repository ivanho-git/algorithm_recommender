"""
Algorithm Recommendation System - Flask Web Application
========================================================

A professional web interface for the ML-based algorithm recommendation system.
This application provides a modern, responsive web interface for algorithm
recommendations across sorting, array searching, and graph searching domains.

Features:
- RESTful API endpoints for algorithm recommendations
- Modern responsive UI with Bootstrap 5
- Real-time feature extraction visualization
- Interactive graph configuration
- Detailed explanations and confidence scores

Usage:
    python web/app.py

    Then open http://localhost:5000 in your browser.

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import os
import sys
import json
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from flask import Flask, render_template, request, jsonify

# Add package root to path
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PACKAGE_ROOT)

# Import recommenders
from sorting.recommender import SortingRecommender
from sorting.features import SortingFeatureExtractor
from sorting.algorithms import SORTING_ALGORITHMS
from searching.array_search.recommender import ArraySearchRecommender
from searching.array_search.features import ArraySearchFeatureExtractor
from searching.array_search.algorithms import ARRAY_SEARCH_ALGORITHMS
from searching.graph_search.recommender import GraphSearchRecommender
from searching.graph_search.features import GraphSearchFeatureExtractor
from searching.graph_search.algorithms import GRAPH_SEARCH_ALGORITHMS

# Import new modules
try:
    from searching.string_search.recommender import StringSearchRecommender
    from searching.string_search.algorithms import STRING_SEARCH_ALGORITHMS
    STRING_SEARCH_AVAILABLE = True
except ImportError:
    STRING_SEARCH_AVAILABLE = False

try:
    from searching.tree_search.recommender import TreeSearchRecommender
    from searching.tree_search.algorithms import TREE_SEARCH_ALGORITHMS, BST, AVLTree
    TREE_SEARCH_AVAILABLE = True
except ImportError:
    TREE_SEARCH_AVAILABLE = False

# Import structure inference
try:
    from utils.structure_inference import StructureInference, StructureType
    STRUCTURE_INFERENCE_AVAILABLE = True
except ImportError:
    STRUCTURE_INFERENCE_AVAILABLE = False

# Import performance analyzer
try:
    from utils.performance_analyzer import PerformanceAnalyzer, ALGORITHM_METADATA, estimate_operations
    PERFORMANCE_ANALYZER_AVAILABLE = True
except ImportError:
    PERFORMANCE_ANALYZER_AVAILABLE = False

# Initialize Flask app
app = Flask(__name__,
            template_folder='templates',
            static_folder='static')

# Global model instances (loaded once)
sorting_recommender = None
array_search_recommender = None
graph_search_recommender = None
string_search_recommender = None
tree_search_recommender = None
structure_inference = None
performance_analyzer = None
models_loaded = False


def load_models():
    """Load all ML models on startup."""
    global sorting_recommender, array_search_recommender, graph_search_recommender
    global string_search_recommender, tree_search_recommender, structure_inference
    global performance_analyzer, models_loaded

    if models_loaded:
        return True

    models_dir = os.path.join(PACKAGE_ROOT, 'models')

    try:
        # Load sorting model
        sorting_recommender = SortingRecommender()
        sorting_recommender.load_model(models_dir=models_dir)

        # Load array search model
        array_search_recommender = ArraySearchRecommender()
        array_search_recommender.load_model(models_dir=models_dir)

        # Load graph search model
        graph_search_recommender = GraphSearchRecommender()
        graph_search_recommender.load_model(models_dir=models_dir)

        # Load optional string search model
        if STRING_SEARCH_AVAILABLE:
            try:
                string_search_recommender = StringSearchRecommender()
                string_search_path = os.path.join(models_dir, 'string_search_model.pkl')
                if os.path.exists(string_search_path):
                    string_search_recommender.load_model(models_dir=models_dir)
                    print("  [OK] String search model loaded")
            except Exception as e:
                print(f"  [WARN] String search model not loaded: {e}")

        # Load optional tree search model
        if TREE_SEARCH_AVAILABLE:
            try:
                tree_search_recommender = TreeSearchRecommender()
                tree_search_path = os.path.join(models_dir, 'tree_search_model.pkl')
                if os.path.exists(tree_search_path):
                    tree_search_recommender.load_model(models_dir=models_dir)
                    print("  [OK] Tree search model loaded")
            except Exception as e:
                print(f"  [WARN] Tree search model not loaded: {e}")

        # Initialize structure inference
        if STRUCTURE_INFERENCE_AVAILABLE:
            structure_inference = StructureInference()

        # Initialize performance analyzer
        if PERFORMANCE_ANALYZER_AVAILABLE:
            performance_analyzer = PerformanceAnalyzer()
            print("  [OK] Performance analyzer initialized")

        models_loaded = True
        print("[SUCCESS] All models loaded successfully!")
        return True

    except Exception as e:
        print(f"[ERROR] Error loading models: {e}")
        return False

# =============================================================================
# LOAD MODELS ON IMPORT (CRITICAL FOR GUNICORN / RENDER)
# =============================================================================

print("=" * 60)
print("[INIT] Algorithm Recommendation System - Web Application")
print("[INIT] Loading ML models...")

try:
    if load_models():
        print("[SUCCESS] Models loaded successfully at startup!")
    else:
        print("[ERROR] Model loading returned False.")
except Exception as e:
    print(f"[FATAL] Exception during model loading: {e}")

print("=" * 60)
# =============================================================================
# TASK DETECTION
# =============================================================================

# Import semantic classifier
try:
    from utils.task_classifier import SemanticTaskClassifier, classify_problem
    SEMANTIC_CLASSIFIER_AVAILABLE = True
    _semantic_classifier = SemanticTaskClassifier()
except ImportError:
    SEMANTIC_CLASSIFIER_AVAILABLE = False
    _semantic_classifier = None


def detect_task(problem_statement: str) -> str:
    """
    Detect the task type from problem statement using semantic analysis.

    This function classifies problem statements into:
    - sorting: Reordering elements
    - array_search: Finding element in array
    - graph_search: Path finding, traversal
    - string_search: Pattern matching in text
    - tree_search: Hierarchical search
    - unknown: Intent unclear
    """
    if SEMANTIC_CLASSIFIER_AVAILABLE and _semantic_classifier:
        result = _semantic_classifier.classify(problem_statement)
        return result.task_type

    # Fallback to simple keyword matching if semantic classifier unavailable
    return _detect_task_simple(problem_statement)


def detect_task_with_reasoning(problem_statement: str) -> dict:
    """
    Detect task type with full reasoning and confidence.

    Returns:
        Dictionary with task_type, confidence, and reasoning.
    """
    if SEMANTIC_CLASSIFIER_AVAILABLE and _semantic_classifier:
        result = _semantic_classifier.classify(problem_statement)
        return result.to_dict()

    # Fallback
    task = _detect_task_simple(problem_statement)
    return {
        "task_type": task,
        "confidence": 0.8 if task != "unknown" else 0.0,
        "reasoning": ["Simple keyword matching (semantic classifier unavailable)"]
    }


def _detect_task_simple(problem_statement: str) -> str:
    """
    Simple keyword-based task detection (fallback).
    """
    text = problem_statement.lower()

    # Graph search keywords
    graph_keywords = ['graph', 'shortest path', 'nodes', 'edges', 'path finding',
                      'network', 'bfs', 'dfs', 'dijkstra', 'bellman', 'vertex',
                      'vertices', 'connected', 'traverse', 'navigation']

    # Tree search keywords
    tree_keywords = ['tree', 'bst', 'binary search tree', 'avl', 'red-black',
                     'balanced tree', 'tree search', 'root', 'leaf',
                     'inorder', 'preorder', 'postorder']

    # String search keywords
    string_keywords = ['string', 'pattern', 'substring', 'text search',
                       'pattern matching', 'trie', 'prefix', 'suffix',
                       'find pattern', 'string matching', 'autocomplete']

    # Array search keywords
    search_keywords = ['search', 'find', 'lookup', 'locate', 'binary search',
                       'linear search', 'search in array', 'find element',
                       'search element', 'find in']

    # Sorting keywords
    sort_keywords = ['sort', 'arrange', 'order', 'ascending', 'descending',
                     'organize', 'rank', 'quicksort', 'mergesort', 'heapsort',
                     'bubble sort', 'insertion sort']

    if any(keyword in text for keyword in graph_keywords):
        return 'graph_search'

    if any(keyword in text for keyword in tree_keywords):
        return 'tree_search'

    if any(keyword in text for keyword in string_keywords):
        return 'string_search'

    if any(keyword in text for keyword in search_keywords):
        if 'graph' not in text and 'tree' not in text:
            return 'array_search'

    if any(keyword in text for keyword in sort_keywords):
        return 'sorting'

    return 'unknown'


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def parse_array(array_str: str) -> Tuple[Optional[List[float]], Optional[str]]:
    """Parse array string to list of numbers."""
    try:
        cleaned = array_str.strip().strip('[](){}<>')

        if not cleaned:
            return None, "Please enter an array"

        if ',' in cleaned:
            parts = cleaned.split(',')
        else:
            parts = cleaned.split()

        numbers = []
        for part in parts:
            part = part.strip()
            if part:
                numbers.append(float(part))

        if len(numbers) < 2:
            return None, "Array must have at least 2 elements"

        return numbers, None

    except ValueError as e:
        return None, f"Invalid number format: {str(e)}"
    except Exception as e:
        return None, f"Error parsing input: {str(e)}"


def generate_graph(num_nodes: int, is_weighted: bool, has_negative: bool,
                   density: float) -> Dict[int, List[Tuple[int, float]]]:
    """Generate a graph based on parameters."""
    np.random.seed(42)

    graph = {i: [] for i in range(num_nodes)}
    max_edges = num_nodes * (num_nodes - 1)
    num_edges = int(max_edges * density)

    edges_added = 0
    attempts = 0
    max_attempts = num_edges * 10

    while edges_added < num_edges and attempts < max_attempts:
        u = np.random.randint(0, num_nodes)
        v = np.random.randint(0, num_nodes)

        if u != v:
            existing = [e[0] for e in graph[u]]
            if v not in existing:
                if is_weighted:
                    if has_negative and np.random.random() < 0.3:
                        weight = float(np.random.uniform(-20, -1))
                    else:
                        weight = float(np.random.uniform(1, 100))
                else:
                    weight = 1.0

                graph[u].append((v, weight))
                edges_added += 1

        attempts += 1

    return graph


def format_features(features: Dict[str, float], task: str) -> Dict[str, Any]:
    """Format features for display."""
    if task == 'sorting':
        size = int(np.exp(features.get('size_log', 0) * np.log(10001)))
        size_cat = "Small" if features.get('size_small', 0) else \
                   ("Medium" if features.get('size_medium', 0) else "Large")

        return {
            'Array Size': size,
            'Sortedness': f"{features.get('sortedness', 0)*100:.1f}%",
            'Duplicate Ratio': f"{features.get('duplicate_ratio', 0)*100:.1f}%",
            'Inversions': f"{features.get('inversions_ratio', 0)*100:.1f}%",
            'Size Category': size_cat,
            'Nearly Sorted': 'Yes' if features.get('is_nearly_sorted', 0) else 'No'
        }

    elif task == 'array_search':
        size_cat = "Small" if features.get('size_small', 0) else \
                   ("Medium" if features.get('size_medium', 0) else "Large")

        return {
            'Is Sorted': 'Yes' if features.get('is_sorted', 0) >= 0.5 else 'No',
            'Is Uniform': 'Yes' if features.get('is_uniform', 0) >= 0.5 else 'No',
            'Size Category': size_cat,
            'Gap Consistency': f"{features.get('gap_consistency', 0)*100:.1f}%"
        }

    elif task == 'graph_search':
        return {
            'Is Weighted': 'Yes' if features.get('is_weighted', 0) >= 0.5 else 'No',
            'Has Negative Weights': 'Yes' if features.get('has_negative_weights', 0) >= 0.5 else 'No',
            'Has Heuristic': 'Yes' if features.get('has_heuristic', 0) >= 0.5 else 'No',
            'Edge Density': f"{features.get('edge_density', 0)*100:.1f}%",
            'Avg Out Degree': f"{features.get('avg_out_degree', 0)*10:.1f}"
        }

    elif task == 'string_search':
        return {
            'Text Length': f"{int(np.exp(features.get('text_length_log', 0) * np.log(1000001)))} chars",
            'Pattern Length': f"{int(np.exp(features.get('pattern_length_log', 0) * np.log(10001)))} chars",
            'Alphabet Size': f"{int(features.get('alphabet_size', 0) * 256)}",
            'Text Repetition': f"{features.get('text_repetition_ratio', 0)*100:.1f}%",
            'Multiple Patterns': 'Yes' if features.get('is_multiple_patterns', 0) >= 0.5 else 'No',
            'Prefix Overlap': f"{features.get('prefix_overlap_score', 0)*100:.1f}%"
        }

    elif task == 'tree_search':
        return {
            'Tree Height': f"{int(np.exp(features.get('tree_height_log', 0) * np.log(51)))}",
            'Balance Factor': f"{features.get('balance_factor', 0):.3f}",
            'Is Balanced': 'Yes' if features.get('is_balanced', 0) >= 0.5 else 'No',
            'Is Skewed': 'Yes' if features.get('is_skewed', 0) >= 0.5 else 'No',
            'Height Efficiency': f"{(1 - features.get('height_to_optimal_ratio', 0))*100:.1f}%",
            'Key Entropy': f"{features.get('key_entropy', 0)*100:.1f}%"
        }

    return features


def compute_array_stats(arr: List[float]) -> Dict[str, Any]:
    """Compute detailed statistics for an array."""
    arr_np = np.array(arr)

    # Basic stats
    stats = {
        'count': len(arr),
        'min': float(np.min(arr_np)),
        'max': float(np.max(arr_np)),
        'mean': float(np.mean(arr_np)),
        'median': float(np.median(arr_np)),
        'std': float(np.std(arr_np)),
        'range': float(np.max(arr_np) - np.min(arr_np)),
    }

    # Sortedness
    inversions = sum(1 for i in range(len(arr)-1) for j in range(i+1, len(arr)) if arr[i] > arr[j])
    max_inversions = len(arr) * (len(arr) - 1) // 2
    stats['inversions'] = inversions
    stats['max_inversions'] = max_inversions
    stats['sortedness_percent'] = round((1 - inversions / max_inversions) * 100, 1) if max_inversions > 0 else 100

    # Duplicates
    unique = len(set(arr))
    stats['unique_values'] = unique
    stats['duplicate_count'] = len(arr) - unique
    stats['duplicate_percent'] = round((1 - unique / len(arr)) * 100, 1) if len(arr) > 0 else 0

    # Check if sorted
    stats['is_ascending'] = all(arr[i] <= arr[i+1] for i in range(len(arr)-1))
    stats['is_descending'] = all(arr[i] >= arr[i+1] for i in range(len(arr)-1))

    return stats


def compute_graph_stats(graph: Dict, is_weighted: bool, has_negative: bool) -> Dict[str, Any]:
    """Compute detailed statistics for a graph."""
    num_nodes = len(graph)
    num_edges = sum(len(edges) for edges in graph.values())
    max_edges = num_nodes * (num_nodes - 1)

    # Compute degree distribution
    out_degrees = [len(edges) for edges in graph.values()]

    # Weight statistics
    all_weights = []
    for edges in graph.values():
        for _, weight in edges:
            all_weights.append(weight)

    stats = {
        'num_nodes': num_nodes,
        'num_edges': num_edges,
        'max_possible_edges': max_edges,
        'density_percent': round(num_edges / max_edges * 100, 1) if max_edges > 0 else 0,
        'avg_out_degree': round(np.mean(out_degrees), 2) if out_degrees else 0,
        'max_out_degree': max(out_degrees) if out_degrees else 0,
        'min_out_degree': min(out_degrees) if out_degrees else 0,
        'is_weighted': is_weighted,
        'has_negative': has_negative,
    }

    if all_weights and is_weighted:
        stats['min_weight'] = round(min(all_weights), 2)
        stats['max_weight'] = round(max(all_weights), 2)
        stats['avg_weight'] = round(np.mean(all_weights), 2)
        stats['negative_edges'] = sum(1 for w in all_weights if w < 0)

    return stats


def generate_sorting_reasoning(features: Dict, algorithm: str, probabilities: Dict) -> List[Dict]:
    """Generate detailed reasoning for sorting algorithm selection."""
    reasoning = []

    # Size analysis
    if features.get('size_small', 0):
        reasoning.append({
            'factor': 'Array Size',
            'observation': 'Small array (≤50 elements)',
            'impact': 'Favors simple algorithms like Insertion Sort with O(n²) but low overhead',
            'weight': 'HIGH'
        })
    elif features.get('size_large', 0):
        reasoning.append({
            'factor': 'Array Size',
            'observation': 'Large array (>500 elements)',
            'impact': 'Requires O(n log n) algorithms like Merge Sort, Quick Sort, or Heap Sort',
            'weight': 'HIGH'
        })
    else:
        reasoning.append({
            'factor': 'Array Size',
            'observation': 'Medium-sized array (50-500 elements)',
            'impact': 'Multiple algorithms viable; other factors become decisive',
            'weight': 'MEDIUM'
        })

    # Sortedness analysis
    sortedness = features.get('sortedness', 0)
    if features.get('is_nearly_sorted', 0):
        reasoning.append({
            'factor': 'Sortedness',
            'observation': f'Nearly sorted ({sortedness*100:.1f}% sorted)',
            'impact': 'Strongly favors Insertion Sort which achieves O(n) on sorted input',
            'weight': 'HIGH'
        })
    elif sortedness < 0.3:
        reasoning.append({
            'factor': 'Sortedness',
            'observation': f'Highly unsorted ({sortedness*100:.1f}% sorted)',
            'impact': 'Favors divide-and-conquer algorithms (Merge/Quick Sort)',
            'weight': 'MEDIUM'
        })

    # Duplicate analysis
    dup_ratio = features.get('duplicate_ratio', 0)
    if features.get('has_many_duplicates', 0):
        reasoning.append({
            'factor': 'Duplicates',
            'observation': f'High duplicate ratio ({dup_ratio*100:.1f}%)',
            'impact': 'May affect Quick Sort pivot selection; Merge Sort handles well',
            'weight': 'MEDIUM'
        })

    # Add confidence factor
    if probabilities:
        top_algo = max(probabilities, key=probabilities.get)
        confidence = probabilities[top_algo]
        reasoning.append({
            'factor': 'Model Confidence',
            'observation': f'{confidence*100:.1f}% confidence in {top_algo.replace("_", " ").title()}',
            'impact': 'Based on training data patterns from similar array configurations',
            'weight': 'HIGH' if confidence > 0.7 else 'MEDIUM'
        })

    return reasoning


def generate_search_reasoning(features: Dict, algorithm: str, valid_algos: List) -> List[Dict]:
    """Generate detailed reasoning for search algorithm selection."""
    reasoning = []

    is_sorted = features.get('is_sorted', 0) >= 0.5
    is_uniform = features.get('is_uniform', 0) >= 0.5

    # Sortedness constraint
    if is_sorted:
        reasoning.append({
            'factor': 'Array Order',
            'observation': 'Array is SORTED',
            'impact': 'Enables efficient O(log n) algorithms: Binary, Jump, Exponential Search',
            'weight': 'CRITICAL'
        })
    else:
        reasoning.append({
            'factor': 'Array Order',
            'observation': 'Array is NOT sorted',
            'impact': 'Only Linear Search (O(n)) is valid - other algorithms require sorted input',
            'weight': 'CRITICAL'
        })

    # Uniformity
    if is_sorted and is_uniform:
        reasoning.append({
            'factor': 'Distribution',
            'observation': 'Uniform value distribution',
            'impact': 'Exponential Search can achieve optimal performance with interpolation',
            'weight': 'HIGH'
        })
    elif is_sorted:
        reasoning.append({
            'factor': 'Distribution',
            'observation': 'Non-uniform distribution',
            'impact': 'Binary/Jump Search preferred over Exponential Search',
            'weight': 'MEDIUM'
        })

    # Valid algorithms
    reasoning.append({
        'factor': 'Valid Options',
        'observation': f'{len(valid_algos)} algorithms pass correctness constraints',
        'impact': f'ML model selects from: {", ".join([a.replace("_", " ").title() for a in valid_algos])}',
        'weight': 'INFO'
    })

    return reasoning


def generate_graph_reasoning(features: Dict, algorithm: str, valid_algos: List) -> List[Dict]:
    """Generate detailed reasoning for graph algorithm selection."""
    reasoning = []

    is_weighted = features.get('is_weighted', 0) >= 0.5
    has_negative = features.get('has_negative_weights', 0) >= 0.5
    has_heuristic = features.get('has_heuristic', 0) >= 0.5

    # Weight analysis
    if not is_weighted:
        reasoning.append({
            'factor': 'Edge Weights',
            'observation': 'Graph is UNWEIGHTED',
            'impact': 'BFS is optimal - finds shortest path by edge count in O(V+E)',
            'weight': 'CRITICAL'
        })
    elif has_negative:
        reasoning.append({
            'factor': 'Edge Weights',
            'observation': 'Graph has NEGATIVE weights',
            'impact': 'Bellman-Ford required - only algorithm handling negative weights correctly',
            'weight': 'CRITICAL'
        })
    else:
        reasoning.append({
            'factor': 'Edge Weights',
            'observation': 'Graph has positive weights only',
            'impact': 'Dijkstra is efficient - O((V+E)log V) with priority queue',
            'weight': 'HIGH'
        })

    # Heuristic
    if has_heuristic:
        reasoning.append({
            'factor': 'Heuristic',
            'observation': 'Admissible heuristic AVAILABLE',
            'impact': 'A* can use heuristic to guide search - often faster than Dijkstra',
            'weight': 'HIGH'
        })
    else:
        reasoning.append({
            'factor': 'Heuristic',
            'observation': 'No heuristic available',
            'impact': 'A* cannot be used; falling back to Dijkstra/Bellman-Ford',
            'weight': 'MEDIUM'
        })

    # Density
    density = features.get('edge_density', 0)
    if density > 0.5:
        reasoning.append({
            'factor': 'Graph Density',
            'observation': f'Dense graph ({density*100:.1f}% density)',
            'impact': 'Higher edge count increases algorithm runtime',
            'weight': 'MEDIUM'
        })
    else:
        reasoning.append({
            'factor': 'Graph Density',
            'observation': f'Sparse graph ({density*100:.1f}% density)',
            'impact': 'Lower edge count favors adjacency list representation',
            'weight': 'LOW'
        })

    return reasoning


def generate_string_reasoning(features: Dict, algorithm: str, valid_algos: List, num_patterns: int, is_prefix: bool) -> List[Dict]:
    """Generate detailed reasoning for string search algorithm selection."""
    reasoning = []

    # Pattern count analysis
    if num_patterns > 1:
        reasoning.append({
            'factor': 'Pattern Count',
            'observation': f'{num_patterns} patterns provided',
            'impact': 'Multiple patterns justify Trie preprocessing cost O(Sum|patterns|)',
            'weight': 'HIGH'
        })
    else:
        reasoning.append({
            'factor': 'Pattern Count',
            'observation': 'Single pattern',
            'impact': 'Trie preprocessing overhead not justified for single pattern',
            'weight': 'HIGH'
        })

    # Prefix query
    if is_prefix:
        reasoning.append({
            'factor': 'Query Type',
            'observation': 'Prefix query mode enabled',
            'impact': 'Trie naturally supports prefix matching in O(p) time',
            'weight': 'CRITICAL'
        })
    else:
        reasoning.append({
            'factor': 'Query Type',
            'observation': 'Exact match query',
            'impact': 'No special prefix structure needed',
            'weight': 'MEDIUM'
        })

    # Text characteristics
    text_len = features.get('text_length_log', 0)
    if text_len > 0.6:
        reasoning.append({
            'factor': 'Text Size',
            'observation': 'Large text input',
            'impact': 'Longer text increases naive search cost O(n*m)',
            'weight': 'MEDIUM'
        })
    elif text_len < 0.3:
        reasoning.append({
            'factor': 'Text Size',
            'observation': 'Short text input',
            'impact': 'Small input minimizes performance differences between algorithms',
            'weight': 'LOW'
        })

    # Valid algorithms
    reasoning.append({
        'factor': 'Valid Options',
        'observation': f'{len(valid_algos)} algorithms pass correctness constraints',
        'impact': f'ML model selects from: {", ".join([a.replace("_", " ").title() for a in valid_algos])}',
        'weight': 'INFO'
    })

    return reasoning


def generate_tree_reasoning(features: Dict, algorithm: str, valid_algos: List, balance_category: str) -> List[Dict]:
    """Generate detailed reasoning for tree search algorithm selection."""
    reasoning = []

    is_balanced = features.get('is_balanced', 0) >= 0.5
    is_skewed = features.get('is_skewed', 0) >= 0.5
    balance_factor = features.get('balance_factor', 0)

    # Balance analysis
    if is_balanced:
        reasoning.append({
            'factor': 'Tree Balance',
            'observation': f'Tree is well-balanced (factor={balance_factor:.3f})',
            'impact': 'Balanced Tree Search valid - guarantees O(log n) performance',
            'weight': 'CRITICAL'
        })
    elif is_skewed:
        reasoning.append({
            'factor': 'Tree Balance',
            'observation': f'Tree is severely skewed (factor={balance_factor:.3f})',
            'impact': 'Only BST Search valid - balanced search would give false O(log n) claim',
            'weight': 'CRITICAL'
        })
    else:
        reasoning.append({
            'factor': 'Tree Balance',
            'observation': f'Tree is moderately unbalanced (factor={balance_factor:.3f})',
            'impact': 'BST Search recommended - balance not sufficient for guaranteed O(log n)',
            'weight': 'HIGH'
        })

    # Height analysis
    height_ratio = features.get('height_to_optimal_ratio', 0)
    if height_ratio < 0.3:
        reasoning.append({
            'factor': 'Height Efficiency',
            'observation': 'Near-optimal tree height',
            'impact': 'Search operations will be efficient regardless of algorithm',
            'weight': 'MEDIUM'
        })
    elif height_ratio > 0.6:
        reasoning.append({
            'factor': 'Height Efficiency',
            'observation': 'Significant height overhead',
            'impact': 'Tree height much larger than optimal log2(n), affecting search time',
            'weight': 'HIGH'
        })

    # Size analysis
    size_log = features.get('size_log', 0)
    if size_log > 0.6:
        reasoning.append({
            'factor': 'Tree Size',
            'observation': 'Large tree',
            'impact': 'Algorithm choice significantly impacts performance',
            'weight': 'MEDIUM'
        })
    elif size_log < 0.3:
        reasoning.append({
            'factor': 'Tree Size',
            'observation': 'Small tree',
            'impact': 'Performance differences are minimal',
            'weight': 'LOW'
        })

    # Valid algorithms
    reasoning.append({
        'factor': 'Valid Options',
        'observation': f'{len(valid_algos)} algorithms pass correctness constraints',
        'impact': f'ML model selects from: {", ".join([a.replace("_", " ").title() for a in valid_algos])}',
        'weight': 'INFO'
    })

    return reasoning


def analyze_search_constraints(features: Dict) -> Dict[str, Any]:
    """Analyze which algorithms are valid based on constraints."""
    is_sorted = features.get('is_sorted', 0) >= 0.5
    is_uniform = features.get('is_uniform', 0) >= 0.5

    return {
        'linear_search': {'valid': True, 'reason': 'Always valid for any array'},
        'binary_search': {'valid': is_sorted, 'reason': 'Requires sorted array' if not is_sorted else 'Array is sorted'},
        'jump_search': {'valid': is_sorted, 'reason': 'Requires sorted array' if not is_sorted else 'Array is sorted'},
        'exponential_search': {'valid': is_sorted and is_uniform,
                               'reason': 'Requires sorted + uniform' if not (is_sorted and is_uniform) else 'Array is sorted and uniform'}
    }


def analyze_graph_constraints(features: Dict) -> Dict[str, Any]:
    """Analyze which algorithms are valid based on constraints."""
    is_weighted = features.get('is_weighted', 0) >= 0.5
    has_negative = features.get('has_negative_weights', 0) >= 0.5
    has_heuristic = features.get('has_heuristic', 0) >= 0.5

    return {
        'bfs': {'valid': not is_weighted, 'reason': 'Only for unweighted graphs' if is_weighted else 'Graph is unweighted'},
        'dijkstra': {'valid': is_weighted and not has_negative,
                     'reason': 'Cannot handle negative weights' if has_negative else ('Requires weighted graph' if not is_weighted else 'Valid for this graph')},
        'bellman_ford': {'valid': is_weighted, 'reason': 'Requires weighted graph' if not is_weighted else 'Can handle any weighted graph'},
        'a_star': {'valid': has_heuristic and is_weighted and not has_negative,
                   'reason': 'Requires heuristic' if not has_heuristic else ('Cannot handle negative weights' if has_negative else 'Valid with heuristic')}
    }


def analyze_string_constraints(num_patterns: int, is_prefix: bool) -> Dict[str, Any]:
    """Analyze which string search algorithms are valid based on constraints."""
    trie_valid = num_patterns > 1 or is_prefix
    return {
        'naive_string_search': {
            'valid': True,
            'reason': 'Always valid for any text/pattern combination'
        },
        'trie_search': {
            'valid': trie_valid,
            'reason': ('Valid: ' + ('multiple patterns justify Trie preprocessing' if num_patterns > 1 else 'prefix queries benefit from Trie structure'))
                      if trie_valid else
                      f'Invalid: single pattern without prefix query - Trie overhead not justified'
        }
    }


def analyze_tree_constraints(balance_factor: float) -> Dict[str, Any]:
    """Analyze which tree search algorithms are valid based on constraints."""
    balanced_valid = balance_factor <= 0.3
    return {
        'bst_search': {
            'valid': True,
            'reason': 'Always valid - O(h) complexity honest about tree height'
        },
        'balanced_tree_search': {
            'valid': balanced_valid,
            'reason': f'Valid: tree is balanced (factor={balance_factor:.3f} <= 0.3)'
                      if balanced_valid else
                      f'Invalid: tree is unbalanced (factor={balance_factor:.3f} > 0.3) - O(log n) not guaranteed'
        }
    }


def compute_string_stats(text: str, patterns: List[str], is_prefix: bool) -> Dict[str, Any]:
    """Compute detailed statistics for string search input."""
    return {
        'text_length': len(text),
        'num_patterns': len(patterns),
        'avg_pattern_length': round(sum(len(p) for p in patterns) / len(patterns), 1) if patterns else 0,
        'max_pattern_length': max(len(p) for p in patterns) if patterns else 0,
        'min_pattern_length': min(len(p) for p in patterns) if patterns else 0,
        'unique_chars_text': len(set(text)),
        'unique_chars_patterns': len(set(''.join(patterns))),
        'is_prefix_query': is_prefix,
    }


def compute_tree_stats(tree, tree_type: str, keys: List) -> Dict[str, Any]:
    """Compute detailed statistics for tree search input."""
    height = tree.get_height()
    size = tree.size
    optimal_height = int(np.ceil(np.log2(size + 1))) if size > 0 else 0
    balance_factor = tree.get_balance_factor() if hasattr(tree, 'get_balance_factor') else 0

    return {
        'num_keys': size,
        'tree_height': height,
        'optimal_height': optimal_height,
        'height_overhead': height - optimal_height,
        'balance_factor': round(balance_factor, 4),
        'tree_type': tree_type.upper(),
        'min_key': min(keys) if keys else 0,
        'max_key': max(keys) if keys else 0,
        'key_range': (max(keys) - min(keys)) if keys else 0,
    }


# =============================================================================
# ROUTES
# =============================================================================

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/api/detect-task', methods=['POST'])
def api_detect_task():
    """
    Detect task type from problem statement using semantic analysis.

    Returns task type, confidence, reasoning, and display info.
    """
    data = request.get_json()
    problem = data.get('problem', '')

    # Get full classification with reasoning
    classification = detect_task_with_reasoning(problem)
    task = classification['task_type']
    confidence = classification.get('confidence', 0.0)
    reasoning = classification.get('reasoning', [])

    task_info = {
        'sorting': {'label': 'Sorting', 'icon': '🔢', 'description': 'Arrange elements in order'},
        'array_search': {'label': 'Array Search', 'icon': '🔍', 'description': 'Find element in array'},
        'graph_search': {'label': 'Graph Search', 'icon': '🌐', 'description': 'Find path in graph'},
        'string_search': {'label': 'String Search', 'icon': '📝', 'description': 'Find pattern in text'},
        'tree_search': {'label': 'Tree Search', 'icon': '🌳', 'description': 'Search in tree structure'},
        'unknown': {'label': 'Unknown', 'icon': '❓', 'description': 'Please provide more details'}
    }

    return jsonify({
        'task': task,
        'confidence': confidence,
        'reasoning': reasoning,
        'info': task_info.get(task, task_info['unknown']),
        'semantic_classifier': SEMANTIC_CLASSIFIER_AVAILABLE
    })


@app.route('/api/recommend/sorting', methods=['POST'])
def api_recommend_sorting():
    """Get sorting algorithm recommendation."""
    if not models_loaded:
        return jsonify({'error': 'Models not loaded'}), 500

    data = request.get_json()
    array_str = data.get('array', '')

    arr, error = parse_array(array_str)
    if error:
        return jsonify({'error': error}), 400

    try:
        # Extract features
        extractor = SortingFeatureExtractor()
        features = extractor.extract(arr)

        # Get recommendation
        result = sorting_recommender.recommend(arr, return_probabilities=True)

        # Get feature importance
        feature_importance = {}
        try:
            feature_importance = sorting_recommender.get_feature_importance()
        except:
            pass

        # Generate detailed reasoning
        reasoning = generate_sorting_reasoning(features, result['algorithm'], result.get('probabilities', {}))

        # Generate competitive analysis
        comparison_table = []
        benchmark_results = None
        relative_speedup = None

        if PERFORMANCE_ANALYZER_AVAILABLE and performance_analyzer:
            valid_algos = list(SORTING_ALGORITHMS.keys())
            analysis = performance_analyzer.run_competitive_benchmark(
                task_type='sorting',
                selected_algo=result['algorithm'],
                valid_algos=valid_algos,
                input_data=arr,
                algorithm_funcs=SORTING_ALGORITHMS
            )
            comparison_table = analysis.comparison_table
            benchmark_results = analysis.benchmark_results
            relative_speedup = analysis.relative_speedup

        return jsonify({
            'success': True,
            'algorithm': result['algorithm'],
            'algorithm_display': result['algorithm'].replace('_', ' ').title(),
            'explanation': result['explanation'],
            'features': format_features(features, 'sorting'),
            'features_raw': features,
            'probabilities': result.get('probabilities', {}),
            'valid_algorithms': list(SORTING_ALGORITHMS.keys()),
            'feature_importance': feature_importance,
            'detailed_reasoning': reasoning,
            'array_stats': compute_array_stats(arr),
            'comparison_table': comparison_table,
            'benchmark_results': benchmark_results,
            'relative_speedup': relative_speedup
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recommend/array-search', methods=['POST'])
def api_recommend_array_search():
    """Get array search algorithm recommendation."""
    if not models_loaded:
        return jsonify({'error': 'Models not loaded'}), 500

    data = request.get_json()
    array_str = data.get('array', '')
    target = data.get('target', 0)

    arr, error = parse_array(array_str)
    if error:
        return jsonify({'error': error}), 400

    try:
        # Extract features
        extractor = ArraySearchFeatureExtractor()
        features = extractor.extract(arr)

        # Get recommendation
        result = array_search_recommender.recommend(arr, return_probabilities=True)

        # Get feature importance
        feature_importance = {}
        try:
            feature_importance = array_search_recommender.get_feature_importance()
        except:
            pass

        # Generate detailed reasoning
        reasoning = generate_search_reasoning(features, result['algorithm'], result.get('valid_algorithms', []))

        # Generate competitive analysis
        comparison_table = []
        benchmark_results = None
        relative_speedup = None

        if PERFORMANCE_ANALYZER_AVAILABLE and performance_analyzer:
            valid_algos = result.get('valid_algorithms', ['linear_search'])
            analysis = performance_analyzer.run_competitive_benchmark(
                task_type='array_search',
                selected_algo=result['algorithm'],
                valid_algos=valid_algos,
                input_data=arr,
                algorithm_funcs=ARRAY_SEARCH_ALGORITHMS,
                target=target
            )
            comparison_table = analysis.comparison_table
            benchmark_results = analysis.benchmark_results
            relative_speedup = analysis.relative_speedup

        return jsonify({
            'success': True,
            'algorithm': result['algorithm'],
            'algorithm_display': result['algorithm'].replace('_', ' ').title(),
            'explanation': result['explanation'],
            'features': format_features(features, 'array_search'),
            'features_raw': features,
            'probabilities': result.get('probabilities', {}),
            'valid_algorithms': result.get('valid_algorithms', ['linear_search']),
            'is_sorted': features.get('is_sorted', 0) >= 0.5,
            'feature_importance': feature_importance,
            'detailed_reasoning': reasoning,
            'array_stats': compute_array_stats(arr),
            'constraint_analysis': analyze_search_constraints(features),
            'comparison_table': comparison_table,
            'benchmark_results': benchmark_results,
            'relative_speedup': relative_speedup
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recommend/graph-search', methods=['POST'])
def api_recommend_graph_search():
    """Get graph search algorithm recommendation."""
    if not models_loaded:
        return jsonify({'error': 'Models not loaded'}), 500

    data = request.get_json()
    num_nodes = data.get('num_nodes', 10)
    is_weighted = data.get('is_weighted', True)
    has_negative = data.get('has_negative', False)
    has_heuristic = data.get('has_heuristic', False)
    density = data.get('density', 0.3)

    try:
        # Generate graph
        graph = generate_graph(num_nodes, is_weighted, has_negative, density)

        # Extract features
        extractor = GraphSearchFeatureExtractor()
        features = extractor.extract(graph, has_heuristic)

        # Get recommendation
        result = graph_search_recommender.recommend(
            graph, has_heuristic=has_heuristic, return_probabilities=True
        )

        # Get feature importance
        feature_importance = {}
        try:
            feature_importance = graph_search_recommender.get_feature_importance()
        except:
            pass

        # Generate detailed reasoning
        reasoning = generate_graph_reasoning(features, result['algorithm'], result.get('valid_algorithms', []))

        # Format graph for preview
        graph_preview = []
        for node, edges in list(graph.items())[:10]:
            if edges:
                edge_strs = [f"{e[0]}(w={e[1]:.1f})" for e in edges[:5]]
                graph_preview.append({
                    'node': node,
                    'edges': edge_strs,
                    'more': len(edges) - 5 if len(edges) > 5 else 0
                })

        # Compute graph stats
        graph_stats = compute_graph_stats(graph, is_weighted, has_negative)

        # Generate competitive analysis
        comparison_table = []
        benchmark_results = None
        relative_speedup = None

        if PERFORMANCE_ANALYZER_AVAILABLE and performance_analyzer:
            valid_algos = result.get('valid_algorithms', [])
            if valid_algos:
                analysis = performance_analyzer.run_competitive_benchmark(
                    task_type='graph_search',
                    selected_algo=result['algorithm'],
                    valid_algos=valid_algos,
                    input_data=graph,
                    algorithm_funcs=GRAPH_SEARCH_ALGORITHMS,
                    start_node=0,
                    goal_node=num_nodes - 1
                )
                comparison_table = analysis.comparison_table
                benchmark_results = analysis.benchmark_results
                relative_speedup = analysis.relative_speedup

        return jsonify({
            'success': True,
            'algorithm': result['algorithm'],
            'algorithm_display': result['algorithm'].replace('_', ' ').title(),
            'explanation': result['explanation'],
            'features': format_features(features, 'graph_search'),
            'features_raw': features,
            'probabilities': result.get('probabilities', {}),
            'valid_algorithms': result.get('valid_algorithms', []),
            'graph_preview': graph_preview,
            'total_nodes': num_nodes,
            'feature_importance': feature_importance,
            'detailed_reasoning': reasoning,
            'graph_stats': graph_stats,
            'constraint_analysis': analyze_graph_constraints(features),
            'comparison_table': comparison_table,
            'benchmark_results': benchmark_results,
            'relative_speedup': relative_speedup
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/execute/sorting', methods=['POST'])
def api_execute_sorting():
    """Execute sorting algorithm."""
    if not models_loaded:
        return jsonify({'error': 'Models not loaded'}), 500

    data = request.get_json()
    array_str = data.get('array', '')

    arr, error = parse_array(array_str)
    if error:
        return jsonify({'error': error}), 400

    try:
        sorted_arr, algo, explanation = sorting_recommender.execute_recommendation(arr)

        return jsonify({
            'success': True,
            'result': sorted_arr[:50],  # Limit output
            'algorithm': algo,
            'explanation': explanation,
            'truncated': len(sorted_arr) > 50
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/execute/array-search', methods=['POST'])
def api_execute_array_search():
    """Execute array search algorithm."""
    if not models_loaded:
        return jsonify({'error': 'Models not loaded'}), 500

    data = request.get_json()
    array_str = data.get('array', '')
    target = float(data.get('target', 0))

    arr, error = parse_array(array_str)
    if error:
        return jsonify({'error': error}), 400

    try:
        idx, algo, explanation = array_search_recommender.execute_recommendation(arr, target)

        return jsonify({
            'success': True,
            'index': idx,
            'found': idx >= 0,
            'algorithm': algo,
            'explanation': explanation
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/execute/graph-search', methods=['POST'])
def api_execute_graph_search():
    """Execute graph search algorithm."""
    if not models_loaded:
        return jsonify({'error': 'Models not loaded'}), 500

    data = request.get_json()
    num_nodes = data.get('num_nodes', 10)
    is_weighted = data.get('is_weighted', True)
    has_negative = data.get('has_negative', False)
    has_heuristic = data.get('has_heuristic', False)
    density = data.get('density', 0.3)
    start = data.get('start', 0)
    goal = data.get('goal', num_nodes - 1)

    try:
        graph = generate_graph(num_nodes, is_weighted, has_negative, density)

        path, cost, algo, explanation = graph_search_recommender.execute_recommendation(
            graph, start, goal, node_positions=None
        )

        return jsonify({
            'success': True,
            'path': path,
            'cost': cost,
            'found': path is not None and len(path) > 0,
            'algorithm': algo,
            'explanation': explanation
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/execute/string-search', methods=['POST'])
def api_execute_string_search():
    """Execute string search algorithm."""
    if not models_loaded or string_search_recommender is None:
        return jsonify({'error': 'String search model not loaded'}), 500

    data = request.get_json()
    text = data.get('text', '')
    patterns = data.get('patterns', [])
    is_prefix = data.get('is_prefix_query', False)

    if not text:
        return jsonify({'error': 'Text is required'}), 400
    if not patterns:
        return jsonify({'error': 'At least one pattern is required'}), 400

    try:
        exec_result = string_search_recommender.execute(text, patterns)

        return jsonify({
            'success': True,
            'algorithm': exec_result['algorithm'],
            'results': {k: v for k, v in exec_result.get('results', {}).items()},
            'total_matches': exec_result.get('total_matches', 0),
            'explanation': f"Searched for {len(patterns)} pattern(s) using {exec_result['algorithm'].replace('_', ' ').title()}"
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/execute/tree-search', methods=['POST'])
def api_execute_tree_search():
    """Execute tree search algorithm."""
    if not models_loaded or tree_search_recommender is None:
        return jsonify({'error': 'Tree search model not loaded'}), 500

    data = request.get_json()
    keys = data.get('keys', [])
    tree_type = data.get('tree_type', 'bst')
    search_key = data.get('search_key', None)

    if not keys:
        return jsonify({'error': 'Keys are required'}), 400

    try:
        # Build tree
        if tree_type == 'avl':
            tree = AVLTree()
            for k in keys:
                tree.insert(k)
        else:
            tree = BST()
            for k in keys:
                tree.insert(k)

        # If no search key provided, search for mid key
        if search_key is None:
            sorted_keys = sorted(keys)
            search_key = sorted_keys[len(sorted_keys) // 2]

        exec_result = tree_search_recommender.execute(tree, search_key)

        return jsonify({
            'success': True,
            'algorithm': exec_result['algorithm'],
            'found': exec_result['found'],
            'comparisons': exec_result.get('comparisons', 0),
            'key': search_key,
            'explanation': f"Searched for key {search_key} using {exec_result['algorithm'].replace('_', ' ').title()}: {'Found' if exec_result['found'] else 'Not found'} in {exec_result.get('comparisons', 0)} comparisons"
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recommend/string-search', methods=['POST'])
def api_recommend_string_search():
    """Get string search algorithm recommendation."""
    if not models_loaded or string_search_recommender is None:
        return jsonify({'error': 'String search model not loaded'}), 500

    data = request.get_json()
    text = data.get('text', '')
    patterns = data.get('patterns', [])
    is_prefix = data.get('is_prefix_query', False)

    if not text:
        return jsonify({'error': 'Text is required'}), 400
    if not patterns:
        return jsonify({'error': 'At least one pattern is required'}), 400

    try:
        # Get recommendation
        result = string_search_recommender.recommend(
            text, patterns, is_prefix_query=is_prefix, return_probabilities=True
        )

        # Get feature importance
        feature_importance = {}
        try:
            feature_importance = string_search_recommender.get_feature_importances()
        except:
            pass

        raw_features = result.get('features', {})
        num_patterns = result.get('num_patterns', len(patterns))

        # Generate detailed reasoning
        reasoning = generate_string_reasoning(
            raw_features, result['algorithm'],
            result.get('valid_algorithms', []),
            num_patterns, is_prefix
        )

        # Compute stats
        string_stats = compute_string_stats(text, patterns, is_prefix)

        # Generate competitive analysis
        comparison_table = []
        benchmark_results = None
        relative_speedup = None

        if PERFORMANCE_ANALYZER_AVAILABLE and performance_analyzer and STRING_SEARCH_AVAILABLE:
            valid_algos = result.get('valid_algorithms', ['naive_string_search'])
            analysis = performance_analyzer.run_competitive_benchmark(
                task_type='string_search',
                selected_algo=result['algorithm'],
                valid_algos=valid_algos,
                input_data=text,
                algorithm_funcs=STRING_SEARCH_ALGORITHMS,
                text=text,
                patterns=patterns,
                tree_size=len(text)
            )
            comparison_table = analysis.comparison_table
            benchmark_results = analysis.benchmark_results
            relative_speedup = analysis.relative_speedup

        return jsonify({
            'success': True,
            'algorithm': result['algorithm'],
            'algorithm_display': result['algorithm'].replace('_', ' ').title(),
            'explanation': result['explanation'],
            'features': format_features(raw_features, 'string_search'),
            'features_raw': raw_features,
            'probabilities': result.get('probabilities', {}),
            'valid_algorithms': result.get('valid_algorithms', []),
            'invalid_algorithms': result.get('invalid_algorithms', {}),
            'num_patterns': num_patterns,
            'is_prefix_query': is_prefix,
            'failure_mode': result.get('failure_mode', None),
            'text_preview': text[:100] + '...' if len(text) > 100 else text,
            'patterns_preview': patterns[:5],
            'feature_importance': feature_importance,
            'detailed_reasoning': reasoning,
            'string_stats': string_stats,
            'constraint_analysis': analyze_string_constraints(num_patterns, is_prefix),
            'comparison_table': comparison_table,
            'benchmark_results': benchmark_results,
            'relative_speedup': relative_speedup,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recommend/tree-search', methods=['POST'])
def api_recommend_tree_search():
    """Get tree search algorithm recommendation."""
    if not models_loaded or tree_search_recommender is None:
        return jsonify({'error': 'Tree search model not loaded'}), 500

    data = request.get_json()
    keys = data.get('keys', [])
    tree_type = data.get('tree_type', 'bst')

    if not keys:
        return jsonify({'error': 'Keys are required'}), 400

    try:
        # Build tree based on type
        if tree_type == 'avl':
            tree = AVLTree()
            for k in keys:
                tree.insert(k)
        else:
            tree = BST()
            for k in keys:
                tree.insert(k)

        # Get recommendation
        result = tree_search_recommender.recommend(tree, return_probabilities=True)

        # Get feature importance
        feature_importance = {}
        try:
            feature_importance = tree_search_recommender.get_feature_importances()
        except:
            pass

        raw_features = result.get('features', {})
        balance_factor = raw_features.get('balance_factor', 0)
        balance_category = result.get('balance_category', 'unknown')

        # Generate detailed reasoning
        reasoning = generate_tree_reasoning(
            raw_features, result['algorithm'],
            result.get('valid_algorithms', []),
            balance_category
        )

        # Compute stats
        tree_stats = compute_tree_stats(tree, tree_type, keys)

        # Generate competitive analysis
        comparison_table = []
        benchmark_results = None
        relative_speedup = None

        if PERFORMANCE_ANALYZER_AVAILABLE and performance_analyzer and TREE_SEARCH_AVAILABLE:
            valid_algos = result.get('valid_algorithms', ['bst_search'])
            sorted_keys = sorted(keys)
            bench_key = sorted_keys[len(sorted_keys) // 2]
            analysis = performance_analyzer.run_competitive_benchmark(
                task_type='tree_search',
                selected_algo=result['algorithm'],
                valid_algos=valid_algos,
                input_data=tree,
                algorithm_funcs=TREE_SEARCH_ALGORITHMS,
                target=bench_key,
                tree=tree,
                search_key=bench_key,
                tree_size=tree.size
            )
            comparison_table = analysis.comparison_table
            benchmark_results = analysis.benchmark_results
            relative_speedup = analysis.relative_speedup

        return jsonify({
            'success': True,
            'algorithm': result['algorithm'],
            'algorithm_display': result['algorithm'].replace('_', ' ').title(),
            'explanation': result['explanation'],
            'features': format_features(raw_features, 'tree_search'),
            'features_raw': raw_features,
            'probabilities': result.get('probabilities', {}),
            'valid_algorithms': result.get('valid_algorithms', []),
            'invalid_algorithms': result.get('invalid_algorithms', {}),
            'balance_category': balance_category,
            'failure_mode': result.get('failure_mode', None),
            'tree_info': {
                'type': tree_type,
                'size': tree.size,
                'height': tree.get_height(),
                'balance_factor': balance_factor
            },
            'feature_importance': feature_importance,
            'detailed_reasoning': reasoning,
            'tree_stats': tree_stats,
            'constraint_analysis': analyze_tree_constraints(balance_factor),
            'comparison_table': comparison_table,
            'benchmark_results': benchmark_results,
            'relative_speedup': relative_speedup,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/failure-mode', methods=['POST'])
def api_failure_mode():
    """
    Failure Mode Explorer: Show what would happen without constraints.

    This endpoint shows:
    - Algorithm chosen WITHOUT constraints (raw ML prediction)
    - Why that choice would be invalid
    - The corrected choice AFTER constraints

    This is for educational/debugging purposes to understand
    why correctness constraints are essential.
    """
    if not models_loaded:
        return jsonify({'error': 'Models not loaded'}), 500

    data = request.get_json()
    task = data.get('task', 'sorting')
    input_data = data.get('data', {})

    try:
        result = {
            'task': task,
            'unconstrained_algorithm': None,
            'invalid_reason': None,
            'corrected_algorithm': None,
            'valid_algorithms': [],
            'constraint_violated': False,
            'explanation': None,
            'input_description': None
        }

        if task == 'sorting':
            # Sorting has no constraints - all algorithms are always valid
            array_str = input_data.get('array', '5, 2, 8, 1, 9')
            arr, error = parse_array(array_str)
            if error:
                arr = [5, 2, 8, 1, 9]

            recommendation = sorting_recommender.recommend(arr, return_probabilities=True)
            result['input_description'] = f"Array with {len(arr)} elements"
            result['unconstrained_algorithm'] = recommendation['algorithm']
            result['corrected_algorithm'] = recommendation['algorithm']
            result['valid_algorithms'] = list(SORTING_ALGORITHMS.keys())
            result['constraint_violated'] = False
            result['explanation'] = "Sorting algorithms have no correctness constraints. All algorithms are valid for any array."

        elif task == 'array_search':
            # Array search has sortedness constraints
            array_str = input_data.get('array', '5, 2, 8, 1, 9')
            arr, error = parse_array(array_str)
            if error:
                arr = [5, 2, 8, 1, 9]  # Unsorted example

            recommendation = array_search_recommender.recommend(arr, return_probabilities=True)

            # Check if there was a constraint violation
            is_sorted = recommendation.get('features', {}).get('is_sorted', 0) >= 0.5
            valid_algos = recommendation.get('valid_algorithms', [])

            # Simulate what ML would choose without constraints
            probs = recommendation.get('probabilities', {})
            if probs:
                unconstrained = max(probs, key=probs.get)
            else:
                unconstrained = 'binary_search'  # ML often prefers this

            result['input_description'] = f"Array: [{', '.join(str(x) for x in arr[:5])}{'...' if len(arr) > 5 else ''}] ({'sorted' if is_sorted else 'UNSORTED'})"
            result['unconstrained_algorithm'] = unconstrained
            result['corrected_algorithm'] = recommendation['algorithm']
            result['valid_algorithms'] = valid_algos

            if unconstrained not in valid_algos:
                result['constraint_violated'] = True
                result['invalid_reason'] = f"ML predicted '{unconstrained.replace('_', ' ').title()}' but this is INVALID because: "
                if not is_sorted:
                    result['invalid_reason'] += f"The array is NOT sorted. {unconstrained.replace('_', ' ').title()} requires a sorted array to work correctly."
                else:
                    result['invalid_reason'] += f"This algorithm requires additional conditions not met by the input."
                result['explanation'] = f"Constraint system overrode ML choice. Corrected to '{recommendation['algorithm'].replace('_', ' ').title()}' which is valid for this input."
            else:
                result['constraint_violated'] = False
                result['explanation'] = "ML prediction was already valid. No constraint correction needed."

        elif task == 'graph_search':
            # Graph search has weight/heuristic constraints
            num_nodes = input_data.get('num_nodes', 10)
            is_weighted = input_data.get('is_weighted', True)
            has_negative = input_data.get('has_negative', False)
            has_heuristic = input_data.get('has_heuristic', False)

            graph = generate_graph(num_nodes, is_weighted, has_negative, input_data.get('density', 0.3))
            recommendation = graph_search_recommender.recommend(graph, has_heuristic, return_probabilities=True)

            valid_algos = recommendation.get('valid_algorithms', [])
            probs = recommendation.get('probabilities', {})

            # Simulate unconstrained choice
            if probs:
                unconstrained = max(probs, key=probs.get)
            else:
                unconstrained = 'dijkstra'  # Common ML preference

            weight_desc = "unweighted" if not is_weighted else ("negative weights" if has_negative else "positive weights")
            result['input_description'] = f"Graph: {num_nodes} nodes, {weight_desc}, heuristic={'YES' if has_heuristic else 'NO'}"
            result['unconstrained_algorithm'] = unconstrained
            result['corrected_algorithm'] = recommendation['algorithm']
            result['valid_algorithms'] = valid_algos

            if unconstrained not in valid_algos:
                result['constraint_violated'] = True
                result['invalid_reason'] = f"ML predicted '{unconstrained.replace('_', ' ').title()}' but this is INVALID because: "

                if unconstrained == 'bfs' and is_weighted:
                    result['invalid_reason'] += "BFS only works on unweighted graphs. It treats all edges as equal cost."
                elif unconstrained == 'dijkstra' and has_negative:
                    result['invalid_reason'] += "Dijkstra cannot handle negative weights. It would produce incorrect shortest paths."
                elif unconstrained == 'a_star' and not has_heuristic:
                    result['invalid_reason'] += "A* requires a heuristic function to guide the search. None is available."
                else:
                    result['invalid_reason'] += "Algorithm requirements not met by graph properties."

                result['explanation'] = f"Constraint system overrode ML choice. Corrected to '{recommendation['algorithm'].replace('_', ' ').title()}' which handles {weight_desc} correctly."
            else:
                result['constraint_violated'] = False
                result['explanation'] = "ML prediction was already valid. No constraint correction needed."

        elif task == 'string_search' and string_search_recommender and string_search_recommender.model:
            text = input_data.get('text', 'hello world')
            patterns = input_data.get('patterns', ['world'])
            is_prefix = input_data.get('is_prefix_query', False)

            if isinstance(patterns, str):
                patterns = [p.strip() for p in patterns.split(',')]

            recommendation = string_search_recommender.recommend(text, patterns, is_prefix, return_probabilities=True)

            valid_algos = recommendation.get('valid_algorithms', [])
            num_patterns = len(patterns)

            # Simulate unconstrained - ML might prefer trie for efficiency
            unconstrained = 'trie_search'

            result['input_description'] = f"Text: {len(text)} chars, {num_patterns} pattern(s), prefix={is_prefix}"
            result['unconstrained_algorithm'] = unconstrained
            result['corrected_algorithm'] = recommendation['algorithm']
            result['valid_algorithms'] = valid_algos

            if unconstrained not in valid_algos:
                result['constraint_violated'] = True
                result['invalid_reason'] = f"ML might prefer 'Trie Search' but this is INVALID because: "
                result['invalid_reason'] += f"With only {num_patterns} pattern(s) and no prefix queries, Trie preprocessing overhead is not justified. The O(n*m) naive search is more efficient for single patterns."
                result['explanation'] = f"Constraint system overrode. Using 'Naive String Search' which is optimal for {num_patterns} pattern(s)."
            else:
                result['constraint_violated'] = False
                result['explanation'] = "Trie Search is valid because multiple patterns or prefix queries justify the preprocessing cost."

        elif task == 'tree_search' and tree_search_recommender and tree_search_recommender.model:
            keys = input_data.get('keys', [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            tree_type = input_data.get('tree_type', 'bst')

            # Build tree
            if tree_type == 'avl':
                tree = AVLTree()
                for k in keys:
                    tree.insert(k)
            else:
                tree = BST()
                for k in keys:
                    tree.insert(k)

            recommendation = tree_search_recommender.recommend(tree, return_probabilities=True)

            valid_algos = recommendation.get('valid_algorithms', [])
            balance_factor = recommendation.get('features', {}).get('balance_factor', 0)

            # Simulate unconstrained - ML might prefer balanced search
            unconstrained = 'balanced_tree_search'

            result['input_description'] = f"Tree: {len(keys)} keys, type={tree_type.upper()}, balance_factor={balance_factor:.2f}"
            result['unconstrained_algorithm'] = unconstrained
            result['corrected_algorithm'] = recommendation['algorithm']
            result['valid_algorithms'] = valid_algos

            if unconstrained not in valid_algos:
                result['constraint_violated'] = True
                result['invalid_reason'] = f"ML might prefer 'Balanced Tree Search' for O(log n) but this is INVALID because: "
                result['invalid_reason'] += f"The tree has balance_factor={balance_factor:.2f} which exceeds threshold 0.3. Using balanced_tree_search would falsely claim O(log n) when actual performance is O(h) where h could be O(n)."
                result['explanation'] = f"Constraint system overrode. Using 'BST Search' which honestly reports O(h) complexity for unbalanced trees."
            else:
                result['constraint_violated'] = False
                result['explanation'] = "Balanced Tree Search is valid because the tree is sufficiently balanced (balance_factor ≤ 0.3)."

        else:
            result['explanation'] = f"Failure mode analysis not available for task: {task}"

        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/algorithms')
def api_algorithms():
    """Get list of all supported algorithms."""
    result = {
        'sorting': {
            'algorithms': list(SORTING_ALGORITHMS.keys()),
            'display_names': {k: k.replace('_', ' ').title() for k in SORTING_ALGORITHMS.keys()}
        },
        'array_search': {
            'algorithms': list(ARRAY_SEARCH_ALGORITHMS.keys()),
            'display_names': {k: k.replace('_', ' ').title() for k in ARRAY_SEARCH_ALGORITHMS.keys()},
            'constraints': {
                'linear_search': 'Always valid',
                'binary_search': 'Sorted arrays only',
                'jump_search': 'Sorted arrays only',
                'exponential_search': 'Sorted + uniform distribution'
            }
        },
        'graph_search': {
            'algorithms': list(GRAPH_SEARCH_ALGORITHMS.keys()),
            'display_names': {k: k.replace('_', ' ').title() for k in GRAPH_SEARCH_ALGORITHMS.keys()},
            'constraints': {
                'bfs': 'Unweighted graphs only',
                'dijkstra': 'Non-negative weights only',
                'bellman_ford': 'Handles negative weights',
                'a_star': 'Requires heuristic'
            }
        }
    }

    if STRING_SEARCH_AVAILABLE:
        result['string_search'] = {
            'algorithms': list(STRING_SEARCH_ALGORITHMS.keys()),
            'display_names': {k: k.replace('_', ' ').title() for k in STRING_SEARCH_ALGORITHMS.keys()},
            'constraints': {
                'naive_string_search': 'Always valid',
                'trie_search': 'Multiple patterns OR prefix queries'
            }
        }

    if TREE_SEARCH_AVAILABLE:
        result['tree_search'] = {
            'algorithms': list(TREE_SEARCH_ALGORITHMS.keys()),
            'display_names': {k: k.replace('_', ' ').title() for k in TREE_SEARCH_ALGORITHMS.keys()},
            'constraints': {
                'bst_search': 'Always valid (O(h) complexity)',
                'balanced_tree_search': 'Balanced trees only (O(log n) guaranteed)'
            }
        }

    return jsonify(result)


@app.route('/api/algorithm-metadata', methods=['GET'])
def api_algorithm_metadata():
    """
    Get complexity metadata for all algorithms.

    Returns LaTeX-formatted Big O notations and complexity classes.
    """
    if not PERFORMANCE_ANALYZER_AVAILABLE:
        return jsonify({'error': 'Performance analyzer not available'}), 500

    return jsonify({
        'success': True,
        'algorithms': ALGORITHM_METADATA
    })


@app.route('/api/algorithm-metadata/<algorithm_name>', methods=['GET'])
def api_algorithm_metadata_single(algorithm_name: str):
    """
    Get complexity metadata for a specific algorithm.

    Args:
        algorithm_name: Name of the algorithm (e.g., 'quick_sort', 'binary_search')

    Returns LaTeX-formatted Big O notations and complexity classes.
    """
    if not PERFORMANCE_ANALYZER_AVAILABLE:
        return jsonify({'error': 'Performance analyzer not available'}), 500

    metadata = ALGORITHM_METADATA.get(algorithm_name)
    if not metadata:
        return jsonify({'error': f'Algorithm not found: {algorithm_name}'}), 404

    return jsonify({
        'success': True,
        'algorithm': algorithm_name,
        'metadata': metadata
    })


@app.route('/api/estimate-operations', methods=['POST'])
def api_estimate_operations():
    """
    Estimate the number of operations for an algorithm given input size.

    Request body:
    {
        "algorithm": "quick_sort",
        "input_size": 1000
    }

    Returns estimated operation count based on Big O complexity.
    """
    if not PERFORMANCE_ANALYZER_AVAILABLE:
        return jsonify({'error': 'Performance analyzer not available'}), 500

    data = request.get_json()
    algorithm = data.get('algorithm', '')
    input_size = data.get('input_size', 100)

    if not algorithm:
        return jsonify({'error': 'Algorithm name is required'}), 400

    try:
        ops = estimate_operations(algorithm, input_data=list(range(input_size)))
        metadata = ALGORITHM_METADATA.get(algorithm, {})

        return jsonify({
            'success': True,
            'algorithm': algorithm,
            'input_size': input_size,
            'estimated_operations': ops,
            'complexity': metadata.get('big_o_notation', r'$O(?)$'),
            'complexity_class': metadata.get('complexity_class', 'Unknown')
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/competitive-analysis', methods=['POST'])
def api_competitive_analysis():
    """
    Run competitive analysis comparing selected algorithm against alternatives.

    This is the main endpoint for the "Competitive Analysis" feature.

    Request body:
    {
        "task": "sorting" | "array_search" | "graph_search",
        "data": {
            "array": "5, 2, 8, 1, 9"  // for sorting/array_search
            // OR
            "num_nodes": 10,           // for graph_search
            "is_weighted": true,
            "has_negative": false,
            "density": 0.3
        },
        "target": 5  // optional, for array_search
    }

    Returns:
    {
        "comparison_table": [
            {"algorithm": "quick_sort", "est_ops": 1200, "complexity": "$O(n \\log n)$", "is_selected": true},
            {"algorithm": "insertion_sort", "est_ops": 10000, "complexity": "$O(n^2)$", "is_selected": false}
        ],
        "benchmark_results": [...],
        "relative_speedup": "Recommended algorithm was 4.2x faster than the runner-up"
    }
    """
    if not models_loaded:
        return jsonify({'error': 'Models not loaded'}), 500

    if not PERFORMANCE_ANALYZER_AVAILABLE:
        return jsonify({'error': 'Performance analyzer not available'}), 500

    data = request.get_json()
    task = data.get('task', 'sorting')
    input_data = data.get('data', {})
    target = data.get('target', 0)

    try:
        if task == 'sorting':
            array_str = input_data.get('array', '5, 2, 8, 1, 9')
            arr, error = parse_array(array_str)
            if error:
                return jsonify({'error': error}), 400

            # Get recommendation first
            result = sorting_recommender.recommend(arr, return_probabilities=True)
            valid_algos = list(SORTING_ALGORITHMS.keys())

            # Run competitive analysis
            analysis = performance_analyzer.run_competitive_benchmark(
                task_type='sorting',
                selected_algo=result['algorithm'],
                valid_algos=valid_algos,
                input_data=arr,
                algorithm_funcs=SORTING_ALGORITHMS
            )

            return jsonify({
                'success': True,
                'task': task,
                'selected_algorithm': result['algorithm'],
                'comparison_table': analysis.comparison_table,
                'benchmark_results': analysis.benchmark_results,
                'relative_speedup': analysis.relative_speedup,
                'fastest_algorithm': analysis.fastest_algorithm,
                'input_size': len(arr)
            })

        elif task == 'array_search':
            array_str = input_data.get('array', '1, 2, 3, 4, 5')
            arr, error = parse_array(array_str)
            if error:
                return jsonify({'error': error}), 400

            # Get recommendation first
            result = array_search_recommender.recommend(arr, return_probabilities=True)
            valid_algos = result.get('valid_algorithms', ['linear_search'])

            # Run competitive analysis
            analysis = performance_analyzer.run_competitive_benchmark(
                task_type='array_search',
                selected_algo=result['algorithm'],
                valid_algos=valid_algos,
                input_data=arr,
                algorithm_funcs=ARRAY_SEARCH_ALGORITHMS,
                target=target
            )

            return jsonify({
                'success': True,
                'task': task,
                'selected_algorithm': result['algorithm'],
                'comparison_table': analysis.comparison_table,
                'benchmark_results': analysis.benchmark_results,
                'relative_speedup': analysis.relative_speedup,
                'fastest_algorithm': analysis.fastest_algorithm,
                'input_size': len(arr),
                'valid_algorithms_only': True
            })

        elif task == 'graph_search':
            num_nodes = input_data.get('num_nodes', 10)
            is_weighted = input_data.get('is_weighted', True)
            has_negative = input_data.get('has_negative', False)
            has_heuristic = input_data.get('has_heuristic', False)
            density = input_data.get('density', 0.3)

            # Generate graph
            graph = generate_graph(num_nodes, is_weighted, has_negative, density)

            # Get recommendation
            result = graph_search_recommender.recommend(
                graph, has_heuristic=has_heuristic, return_probabilities=True
            )
            valid_algos = result.get('valid_algorithms', [])

            if valid_algos:
                # Run competitive analysis
                analysis = performance_analyzer.run_competitive_benchmark(
                    task_type='graph_search',
                    selected_algo=result['algorithm'],
                    valid_algos=valid_algos,
                    input_data=graph,
                    algorithm_funcs=GRAPH_SEARCH_ALGORITHMS,
                    start_node=0,
                    goal_node=num_nodes - 1
                )

                return jsonify({
                    'success': True,
                    'task': task,
                    'selected_algorithm': result['algorithm'],
                    'comparison_table': analysis.comparison_table,
                    'benchmark_results': analysis.benchmark_results,
                    'relative_speedup': analysis.relative_speedup,
                    'fastest_algorithm': analysis.fastest_algorithm,
                    'num_nodes': num_nodes,
                    'num_edges': sum(len(edges) for edges in graph.values()),
                    'valid_algorithms_only': True
                })
            else:
                return jsonify({
                    'success': True,
                    'task': task,
                    'selected_algorithm': result['algorithm'],
                    'comparison_table': [],
                    'benchmark_results': None,
                    'relative_speedup': None,
                    'message': 'No valid algorithms for comparison'
                })

        else:
            return jsonify({'error': f'Unsupported task: {task}'}), 400

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Algorithm Recommendation System - Web Application")
    print("=" * 60)

    # Load models
    if load_models():
        print("\n[START] Starting server at http://localhost:5175")
        print("   Press Ctrl+C to stop\n")
        app.run(debug=True, host='0.0.0.0', port=5175)
    else:
        print("\n[ERROR] Failed to load models. Please run train_all.py first.")
