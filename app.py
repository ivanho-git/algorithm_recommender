"""
Algorithm Recommendation System - Streamlit Web Application
============================================================

A professional web interface for the ML-based algorithm recommendation system.
This application allows users to interactively get algorithm recommendations
for sorting, array searching, and graph searching problems.

Features:
- Natural language task detection
- Automatic feature extraction from raw input
- ML-based algorithm prediction (no training at runtime)
- Clear explanations and visualizations
- Correctness constraint enforcement

Usage:
    streamlit run app.py

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

import streamlit as st
import numpy as np
import re
import os
import sys
from typing import Dict, List, Tuple, Optional, Any

# Add package root to path
PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PACKAGE_ROOT)

# Import recommenders (inference only - no training)
from sorting.recommender import SortingRecommender
from sorting.features import SortingFeatureExtractor
from sorting.algorithms import SORTING_ALGORITHMS
from searching.array_search.recommender import ArraySearchRecommender
from searching.array_search.features import ArraySearchFeatureExtractor
from searching.array_search.algorithms import ARRAY_SEARCH_ALGORITHMS, get_valid_algorithms as get_valid_array_algos
from searching.graph_search.recommender import GraphSearchRecommender
from searching.graph_search.features import GraphSearchFeatureExtractor
from searching.graph_search.algorithms import GRAPH_SEARCH_ALGORITHMS, get_valid_algorithms as get_valid_graph_algos


# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="Algorithm Recommender",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .task-badge {
        display: inline-block;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1rem;
    }
    .task-sorting { background-color: #E3F2FD; color: #1565C0; }
    .task-array-search { background-color: #E8F5E9; color: #2E7D32; }
    .task-graph-search { background-color: #FFF3E0; color: #E65100; }
    .algorithm-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .algorithm-name {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .feature-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
    }
    .valid-algo-chip {
        display: inline-block;
        background-color: #e0e0e0;
        padding: 0.3rem 0.8rem;
        border-radius: 15px;
        margin: 0.2rem;
        font-size: 0.9rem;
    }
    .explanation-box {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        padding: 1rem;
        border-radius: 8px;
        color: #721c24;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 1rem;
        border-radius: 8px;
        color: #155724;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# MODEL LOADING (Cached for performance)
# =============================================================================

@st.cache_resource
def load_sorting_model():
    """Load sorting model once and cache."""
    recommender = SortingRecommender()
    models_dir = os.path.join(PACKAGE_ROOT, 'models')
    recommender.load_model(models_dir=models_dir)
    return recommender

@st.cache_resource
def load_array_search_model():
    """Load array search model once and cache."""
    recommender = ArraySearchRecommender()
    models_dir = os.path.join(PACKAGE_ROOT, 'models')
    recommender.load_model(models_dir=models_dir)
    return recommender

@st.cache_resource
def load_graph_search_model():
    """Load graph search model once and cache."""
    recommender = GraphSearchRecommender()
    models_dir = os.path.join(PACKAGE_ROOT, 'models')
    recommender.load_model(models_dir=models_dir)
    return recommender


# =============================================================================
# TASK DETECTION (Rule-based, NOT ML)
# =============================================================================

def detect_task(problem_statement: str) -> str:
    """
    Detect the task type from problem statement using rule-based matching.

    Args:
        problem_statement: User's problem description.

    Returns:
        One of: 'sorting', 'array_search', 'graph_search', 'unknown'
    """
    text = problem_statement.lower()

    # Graph search keywords (check first as it's more specific)
    graph_keywords = ['graph', 'shortest path', 'nodes', 'edges', 'path finding',
                      'network', 'bfs', 'dfs', 'dijkstra', 'bellman', 'vertex',
                      'vertices', 'connected', 'traverse', 'navigation']

    # Array search keywords
    search_keywords = ['search', 'find', 'lookup', 'locate', 'binary search',
                       'linear search', 'search in array', 'find element',
                       'search element', 'find in']

    # Sorting keywords
    sort_keywords = ['sort', 'arrange', 'order', 'ascending', 'descending',
                     'organize', 'rank', 'quicksort', 'mergesort', 'heapsort',
                     'bubble sort', 'insertion sort']

    # Check for graph search
    if any(keyword in text for keyword in graph_keywords):
        return 'graph_search'

    # Check for array search (with array context)
    if any(keyword in text for keyword in search_keywords):
        if 'graph' not in text:  # Make sure it's not graph search
            return 'array_search'

    # Check for sorting
    if any(keyword in text for keyword in sort_keywords):
        return 'sorting'

    return 'unknown'


def get_task_display_info(task: str) -> Tuple[str, str, str]:
    """Get display information for a task type."""
    info = {
        'sorting': ('🔢 Sorting', 'task-sorting', 'Arrange elements in order'),
        'array_search': ('🔍 Array Search', 'task-array-search', 'Find element in array'),
        'graph_search': ('🌐 Graph Search', 'task-graph-search', 'Find path in graph'),
        'unknown': ('❓ Unknown', '', 'Please select a task type')
    }
    return info.get(task, info['unknown'])


# =============================================================================
# INPUT PARSING AND VALIDATION
# =============================================================================

def parse_array_input(input_str: str) -> Tuple[Optional[List[float]], Optional[str]]:
    """
    Parse array input from string.

    Args:
        input_str: String like "[5, 2, 8, 1, 9]" or "5, 2, 8, 1, 9"

    Returns:
        Tuple of (parsed_array, error_message)
    """
    try:
        # Clean the input
        cleaned = input_str.strip()

        # Remove brackets if present
        cleaned = cleaned.strip('[](){}<>')

        # Handle empty input
        if not cleaned:
            return None, "Please enter an array"

        # Split by comma or space
        if ',' in cleaned:
            parts = cleaned.split(',')
        else:
            parts = cleaned.split()

        # Parse numbers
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


def generate_graph_from_params(
    num_nodes: int,
    is_weighted: bool,
    has_negative: bool,
    density: float
) -> Dict[int, List[Tuple[int, float]]]:
    """Generate a graph based on parameters."""
    np.random.seed(42)  # For reproducibility in demo

    graph = {i: [] for i in range(num_nodes)}

    # Calculate number of edges based on density
    max_edges = num_nodes * (num_nodes - 1)
    num_edges = int(max_edges * density)

    # Generate random edges
    edges_added = 0
    attempts = 0
    max_attempts = num_edges * 10

    while edges_added < num_edges and attempts < max_attempts:
        u = np.random.randint(0, num_nodes)
        v = np.random.randint(0, num_nodes)

        if u != v:
            # Check if edge already exists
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


# =============================================================================
# DISPLAY FUNCTIONS
# =============================================================================

def display_features(features: Dict[str, float], task: str):
    """Display extracted features in a nice format."""
    st.markdown("### 📊 Extracted Features")

    if task == 'sorting':
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Array Size", f"{int(np.exp(features['size_log'] * np.log(10001)))}")
            st.metric("Sortedness", f"{features['sortedness']*100:.1f}%")
        with col2:
            st.metric("Duplicate Ratio", f"{features['duplicate_ratio']*100:.1f}%")
            st.metric("Inversions", f"{features['inversions_ratio']*100:.1f}%")
        with col3:
            size_cat = "Small" if features['size_small'] else ("Medium" if features['size_medium'] else "Large")
            st.metric("Size Category", size_cat)
            st.metric("Nearly Sorted", "Yes" if features['is_nearly_sorted'] else "No")

    elif task == 'array_search':
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Is Sorted", "✅ Yes" if features['is_sorted'] >= 0.5 else "❌ No")
            size_cat = "Small" if features['size_small'] else ("Medium" if features['size_medium'] else "Large")
            st.metric("Size Category", size_cat)
        with col2:
            st.metric("Is Uniform", "✅ Yes" if features['is_uniform'] >= 0.5 else "❌ No")
            st.metric("Gap Consistency", f"{features['gap_consistency']*100:.1f}%")

    elif task == 'graph_search':
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Is Weighted", "Yes" if features['is_weighted'] >= 0.5 else "No")
            st.metric("Edge Density", f"{features['edge_density']*100:.1f}%")
        with col2:
            st.metric("Has Negative Weights", "⚠️ Yes" if features['has_negative_weights'] >= 0.5 else "No")
            st.metric("Has Heuristic", "Yes" if features['has_heuristic'] >= 0.5 else "No")
        with col3:
            st.metric("Avg Out Degree", f"{features['avg_out_degree']*10:.1f}")


def display_algorithm_result(result: Dict, task: str):
    """Display the algorithm recommendation."""

    # Algorithm card
    algo_name = result['algorithm'].replace('_', ' ').title()

    st.markdown(f"""
    <div class="algorithm-card">
        <div style="font-size: 1rem; opacity: 0.9;">Recommended Algorithm</div>
        <div class="algorithm-name">🏆 {algo_name}</div>
    </div>
    """, unsafe_allow_html=True)

    # Explanation
    st.markdown("### 💡 Explanation")
    st.info(result['explanation'])

    # Valid algorithms
    if 'valid_algorithms' in result:
        st.markdown("### ✅ Valid Algorithms for This Input")
        valid_html = ""
        for algo in result['valid_algorithms']:
            algo_display = algo.replace('_', ' ').title()
            if algo == result['algorithm']:
                valid_html += f'<span class="valid-algo-chip" style="background-color: #667eea; color: white;">✓ {algo_display}</span>'
            else:
                valid_html += f'<span class="valid-algo-chip">{algo_display}</span>'
        st.markdown(valid_html, unsafe_allow_html=True)

    # Probabilities (if available)
    if 'probabilities' in result and result['probabilities']:
        st.markdown("### 📈 Confidence Scores")
        probs = result['probabilities']

        # Create bar chart data
        import pandas as pd
        prob_df = pd.DataFrame({
            'Algorithm': [k.replace('_', ' ').title() for k in probs.keys()],
            'Confidence': list(probs.values())
        })
        prob_df = prob_df.sort_values('Confidence', ascending=True)

        st.bar_chart(prob_df.set_index('Algorithm'))


def display_execution_result(task: str, result: Any, algorithm: str):
    """Display the execution result."""
    st.markdown("### ⚡ Execution Result")

    if task == 'sorting':
        sorted_arr, algo, explanation = result
        st.success(f"Sorted array: `{sorted_arr[:20]}{'...' if len(sorted_arr) > 20 else ''}`")

    elif task == 'array_search':
        idx, algo, explanation = result
        if idx >= 0:
            st.success(f"Element found at index: **{idx}**")
        else:
            st.warning("Element not found in array")

    elif task == 'graph_search':
        path, cost, algo, explanation = result
        if path:
            st.success(f"Path found: `{path}` with cost **{cost:.2f}**")
        else:
            st.warning("No path found between the given nodes")


# =============================================================================
# SIDEBAR
# =============================================================================

def render_sidebar():
    """Render the sidebar with information and controls."""

    st.sidebar.markdown("## 🧠 Algorithm Recommender")
    st.sidebar.markdown("---")

    # Task override
    st.sidebar.markdown("### 🎯 Task Override")
    task_override = st.sidebar.selectbox(
        "Force task type:",
        ["Auto-detect", "Sorting", "Array Search", "Graph Search"],
        index=0
    )

    st.sidebar.markdown("---")

    # Supported algorithms
    st.sidebar.markdown("### 📚 Supported Algorithms")

    with st.sidebar.expander("🔢 Sorting"):
        st.markdown("""
        - Insertion Sort
        - Selection Sort
        - Merge Sort
        - Quick Sort
        - Heap Sort
        """)

    with st.sidebar.expander("🔍 Array Search"):
        st.markdown("""
        - Linear Search
        - Binary Search *(sorted only)*
        - Jump Search *(sorted only)*
        - Exponential Search *(sorted + uniform)*
        """)

    with st.sidebar.expander("🌐 Graph Search"):
        st.markdown("""
        - BFS *(unweighted only)*
        - Dijkstra *(non-negative weights)*
        - Bellman-Ford *(handles negative)*
        - A* *(requires heuristic)*
        """)

    st.sidebar.markdown("---")

    # Info
    st.sidebar.markdown("### ℹ️ About")
    st.sidebar.info(
        "This system uses ML models trained on synthetic data "
        "with hybrid empirical + theoretical labeling. "
        "Correctness constraints are strictly enforced."
    )

    return task_override


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application entry point."""

    # Header
    st.markdown('<h1 class="main-header">🧠 Algorithm Recommendation System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">ML-based selection of optimal algorithms for sorting, searching, and graph problems</p>', unsafe_allow_html=True)

    # Sidebar
    task_override = render_sidebar()

    # Main content
    st.markdown("---")

    # Problem statement input
    st.markdown("### 📝 Describe Your Problem")
    problem_statement = st.text_area(
        "Problem Statement",
        placeholder="Example: I need to sort an array of integers in ascending order...\nOr: Find the shortest path between two nodes in a weighted graph...",
        height=100,
        label_visibility="collapsed"
    )

    # Detect task
    if task_override != "Auto-detect":
        task_map = {
            "Sorting": "sorting",
            "Array Search": "array_search",
            "Graph Search": "graph_search"
        }
        detected_task = task_map[task_override]
    else:
        detected_task = detect_task(problem_statement) if problem_statement else 'unknown'

    # Display detected task
    if problem_statement or task_override != "Auto-detect":
        task_label, task_class, task_desc = get_task_display_info(detected_task)

        col1, col2 = st.columns([1, 3])
        with col1:
            st.markdown(f'<span class="task-badge {task_class}">{task_label}</span>', unsafe_allow_html=True)
        with col2:
            st.markdown(f"*{task_desc}*")

    st.markdown("---")

    # Dynamic input based on task
    if detected_task == 'unknown':
        st.warning("⚠️ Please enter a problem statement or select a task type from the sidebar.")
        return

    # ==========================================================================
    # SORTING INPUT
    # ==========================================================================
    if detected_task == 'sorting':
        st.markdown("### 📥 Enter Your Array")

        array_input = st.text_input(
            "Array (comma or space separated)",
            placeholder="Example: 5, 2, 8, 1, 9, 3, 7",
            help="Enter numbers separated by commas or spaces"
        )

        # Quick examples
        st.markdown("**Quick Examples:**")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if st.button("Random Small"):
                st.session_state['array_input'] = "5, 2, 8, 1, 9, 3, 7"
        with col2:
            if st.button("Nearly Sorted"):
                st.session_state['array_input'] = "1, 2, 4, 3, 5, 6, 8, 7, 9, 10"
        with col3:
            if st.button("Reverse"):
                st.session_state['array_input'] = "10, 9, 8, 7, 6, 5, 4, 3, 2, 1"
        with col4:
            if st.button("With Duplicates"):
                st.session_state['array_input'] = "5, 2, 5, 1, 2, 5, 1, 2, 5"

        # Use session state if available
        if 'array_input' in st.session_state:
            array_input = st.session_state['array_input']

        if array_input:
            arr, error = parse_array_input(array_input)

            if error:
                st.error(f"❌ {error}")
            else:
                # Load model and get recommendation
                try:
                    recommender = load_sorting_model()

                    # Extract features
                    extractor = SortingFeatureExtractor()
                    features = extractor.extract(arr)

                    # Display features
                    display_features(features, 'sorting')

                    st.markdown("---")

                    # Get recommendation
                    result = recommender.recommend(arr, return_probabilities=True)
                    display_algorithm_result(result, 'sorting')

                    # Execute option
                    st.markdown("---")
                    if st.button("🚀 Execute Sorting", type="primary"):
                        exec_result = recommender.execute_recommendation(arr)
                        display_execution_result('sorting', exec_result, result['algorithm'])

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

    # ==========================================================================
    # ARRAY SEARCH INPUT
    # ==========================================================================
    elif detected_task == 'array_search':
        st.markdown("### 📥 Enter Your Array")

        col1, col2 = st.columns([3, 1])

        with col1:
            array_input = st.text_input(
                "Array",
                placeholder="Example: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
                help="Enter numbers separated by commas or spaces"
            )

        with col2:
            search_target = st.number_input("Search Target", value=5, step=1)

        # Quick examples
        st.markdown("**Quick Examples:**")
        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("Sorted Uniform"):
                st.session_state['search_array'] = "0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100"
        with col2:
            if st.button("Sorted Non-uniform"):
                st.session_state['search_array'] = "1, 2, 5, 10, 25, 50, 100, 250, 500"
        with col3:
            if st.button("Unsorted"):
                st.session_state['search_array'] = "5, 2, 8, 1, 9, 3, 7"

        if 'search_array' in st.session_state:
            array_input = st.session_state['search_array']

        if array_input:
            arr, error = parse_array_input(array_input)

            if error:
                st.error(f"❌ {error}")
            else:
                try:
                    recommender = load_array_search_model()

                    # Extract features
                    extractor = ArraySearchFeatureExtractor()
                    features = extractor.extract(arr)

                    # Display features
                    display_features(features, 'array_search')

                    st.markdown("---")

                    # Get recommendation
                    result = recommender.recommend(arr, return_probabilities=True)
                    display_algorithm_result(result, 'array_search')

                    # Correctness warning
                    if features['is_sorted'] < 0.5:
                        st.warning("⚠️ Array is NOT sorted. Only Linear Search is valid and will be used.")

                    # Execute option
                    st.markdown("---")
                    if st.button("🚀 Execute Search", type="primary"):
                        exec_result = recommender.execute_recommendation(arr, search_target)
                        display_execution_result('array_search', exec_result, result['algorithm'])

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

    # ==========================================================================
    # GRAPH SEARCH INPUT
    # ==========================================================================
    elif detected_task == 'graph_search':
        st.markdown("### 📥 Configure Your Graph")

        col1, col2 = st.columns(2)

        with col1:
            num_nodes = st.slider("Number of Nodes", min_value=5, max_value=50, value=10)
            density = st.slider("Edge Density", min_value=0.1, max_value=0.8, value=0.3,
                               help="Fraction of possible edges to include")

        with col2:
            is_weighted = st.checkbox("Weighted Graph", value=True)
            has_negative = st.checkbox("Has Negative Weights", value=False,
                                       disabled=not is_weighted)
            has_heuristic = st.checkbox("Heuristic Available (for A*)", value=False)

        # Path finding inputs
        st.markdown("#### 🎯 Path Finding")
        col1, col2 = st.columns(2)
        with col1:
            start_node = st.number_input("Start Node", min_value=0, max_value=num_nodes-1, value=0)
        with col2:
            end_node = st.number_input("Goal Node", min_value=0, max_value=num_nodes-1, value=num_nodes-1)

        # Generate graph
        graph = generate_graph_from_params(num_nodes, is_weighted, has_negative, density)

        # Show graph preview
        with st.expander("📊 View Generated Graph"):
            for node, edges in list(graph.items())[:10]:
                if edges:
                    edge_str = ", ".join([f"{e[0]}(w={e[1]:.1f})" for e in edges[:5]])
                    if len(edges) > 5:
                        edge_str += f"... (+{len(edges)-5} more)"
                    st.text(f"Node {node} → {edge_str}")
            if num_nodes > 10:
                st.text(f"... and {num_nodes - 10} more nodes")

        try:
            recommender = load_graph_search_model()

            # Extract features
            extractor = GraphSearchFeatureExtractor()
            features = extractor.extract(graph, has_heuristic)

            # Display features
            display_features(features, 'graph_search')

            st.markdown("---")

            # Get recommendation
            result = recommender.recommend(graph, has_heuristic=has_heuristic, return_probabilities=True)
            display_algorithm_result(result, 'graph_search')

            # Correctness warnings
            if has_negative:
                st.warning("⚠️ Graph has negative weights. Only Bellman-Ford can be used.")
            if not is_weighted:
                st.info("ℹ️ Graph is unweighted. BFS is typically optimal.")

            # Execute option
            st.markdown("---")
            if st.button("🚀 Find Path", type="primary"):
                exec_result = recommender.execute_recommendation(
                    graph, start_node, end_node,
                    node_positions=None  # Could add position-based heuristic here
                )
                display_execution_result('graph_search', exec_result, result['algorithm'])

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666; font-size: 0.9rem;'>"
        "Algorithm Recommender System | Research-Grade ML Infrastructure | "
        "Built with Streamlit 🎈"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
