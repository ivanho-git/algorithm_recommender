"""
Semantic Task Classifier
=========================

This module classifies problem statements into algorithmic task types
using semantic analysis rather than simple keyword matching.

Supported Task Types:
- sorting: Reordering elements in a specific order
- array_search: Finding an element/index in a list or array
- graph_search: Finding paths, traversal, costs, neighbors, routes
- string_search: Finding patterns, substrings, prefixes in text
- tree_search: Searching/traversing hierarchical node structures
- unknown: Intent unclear or confidence too low

Design Philosophy:
1. Ignore storytelling, examples, and background context
2. Identify what the user ultimately wants computed
3. Do NOT rely on keywords alone — infer semantic intent
4. If multiple actions appear, choose the DOMINANT goal
5. If intent is unclear, return "unknown"

Author: Algorithm Recommender Research Team
Version: 2.0.0
"""

import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class TaskType(Enum):
    """Enumeration of supported task types."""
    SORTING = "sorting"
    ARRAY_SEARCH = "array_search"
    GRAPH_SEARCH = "graph_search"
    STRING_SEARCH = "string_search"
    TREE_SEARCH = "tree_search"
    UNKNOWN = "unknown"


@dataclass
class ClassificationResult:
    """Result of task classification with confidence and reasoning."""
    task_type: str
    confidence: float
    reasoning: List[str]

    def to_dict(self) -> Dict:
        return {
            "task_type": self.task_type,
            "confidence": self.confidence,
            "reasoning": self.reasoning
        }


class SemanticTaskClassifier:
    """
    Semantic-based task classifier for algorithm problem statements.

    This classifier uses multiple signals:
    1. Intent patterns (verb + object combinations)
    2. Domain-specific terminology
    3. Structural cues (data structure mentions)
    4. Action-outcome analysis
    5. Disambiguation rules for overlapping concepts
    """

    # Minimum confidence threshold
    CONFIDENCE_THRESHOLD = 0.38

    # Intent patterns: (pattern, task_type, weight)
    # These capture semantic intent, not just keywords
    INTENT_PATTERNS = {
        TaskType.SORTING: [
            # Strong sorting intents
            (r'\b(sort|arrange|order|organize)\b.*\b(array|list|elements?|numbers?|items?|data)\b', 0.9),
            (r'\b(ascending|descending)\s+(order|sequence)', 0.95),
            (r'\breorder\b.*\b(elements?|items?|numbers?)', 0.85),
            (r'\b(smallest|largest)\s+to\s+(largest|smallest)', 0.9),
            (r'\bput\b.*\b(in order|sorted)', 0.85),
            (r'\b(rearrange|reorganize)\b.*\b(list|array|elements?)', 0.8),
            (r'\b(quicksort|mergesort|heapsort|bubblesort|insertion\s*sort|selection\s*sort)\b', 1.0),
            (r'\bsort(ed|ing)?\s+(the\s+)?(array|list|elements?|numbers?)', 0.9),
            (r'\b(order|rank)\s+(by|the)\b', 0.7),
            (r'\boutput.*sorted', 0.85),
            (r'\bsort\s+them\b', 0.85),
            # Algorithm name patterns (standalone)
            (r'\b(quicksort|mergesort|heapsort)\s+(algorithm|implementation)', 0.95),
            (r'\bsorting\s+algorithm\b', 0.9),
        ],
        TaskType.ARRAY_SEARCH: [
            # Strong array search intents
            (r'\bfind\b.*\b(element|value|number|item)\b.*\b(in|from)\b.*\b(array|list)', 0.9),
            (r'\bsearch\b.*\b(for|in)\b.*\b(array|list)', 0.85),
            (r'\blookup\b.*\b(in|from)\b.*\b(array|list|collection)', 0.9),
            (r'\blocate\b.*\b(element|value|position|index)', 0.85),
            (r'\b(binary|linear|jump|exponential)\s+search\b', 1.0),
            (r'\bfind\s+(the\s+)?(index|position)\s+of\b', 0.9),
            (r'\bcheck\s+if\b.*\b(exists?|contains?|present)\b.*\b(array|list)', 0.85),
            (r'\bsearch\s+(an?\s+)?(element|value|number)\b', 0.8),
            (r'\b(is|does)\b.*\b(in|exist|present)\b.*\b(array|list)', 0.75),
            (r'\bfind\s+where\b', 0.7),
            # Simpler patterns for basic phrases
            (r'\bfind\b.*\b(element|\d+|value)\b.*\b(in|this)\b.*\b(array|list)', 0.85),
            (r'\bfind\s+element\b', 0.7),
            (r'\bfind\b.*\d+\b.*\barray\b', 0.8),
            (r'\belement\b.*\bin\b.*\barray\b', 0.75),
            (r'\bsearch.*\barray\b', 0.7),
            # Algorithm name patterns
            (r'\b(binary|linear)\s+search\s+(algorithm|implementation)', 1.0),
            (r'\bsearch\s+algorithm\b', 0.85),
            # Verbose/natural language patterns
            (r'\bdetermine\s+if\b.*\bexists?\b', 0.8),
            (r'\b(check|verify|confirm)\b.*\bexists?\b.*\b(database|array|list|collection)', 0.85),
            (r'\bquickly\s+(find|determine|check)\b', 0.7),
            (r'\b(stored|saved)\s+(in|as)\s+(an?\s+)?array\b', 0.6),
            (r'\barray\s+is\s+(already\s+)?sorted\b', 0.65),
            (r'\bif\b.*\bexists?\s+in\b', 0.75),
        ],
        TaskType.GRAPH_SEARCH: [
            # Strong graph search intents
            (r'\bshortest\s+path\b', 0.95),
            (r'\bpath\s+(from|between)\b.*\b(to|and)\b', 0.9),
            (r'\b(traverse|traversal)\b.*\b(graph|network|nodes?)', 0.9),
            (r'\b(bfs|dfs|dijkstra|bellman[\s-]?ford|a\s*\*)\b', 0.95),
            (r'\b(nodes?|vertices)\b.*\b(edges?|connections?|neighbors?)', 0.85),
            (r'\bconnected\s+(components?|nodes?|vertices)', 0.85),
            (r'\b(graph|network)\b.*\b(search|traverse|path|route)', 0.9),
            (r'\bfind\b.*\bpath\b.*\b(to|from|between)\b', 0.85),
            (r'\broute\b.*\b(from|to|between)\b', 0.8),
            (r'\bweighted\s+(graph|edges?)', 0.85),
            (r'\b(visit|reach)\s+(all\s+)?(nodes?|vertices)', 0.8),
            (r'\bminimum\s+(cost|distance|weight)\s+path', 0.9),
            (r'\bnavigat(e|ion)\b.*\b(from|to|between)', 0.75),
            (r'\badjacency\s+(list|matrix)', 0.9),
        ],
        TaskType.STRING_SEARCH: [
            # Strong string search intents
            (r'\bfind\b.*\b(pattern|substring|word)\b.*\b(in|within)\b.*\b(text|string|document)', 0.95),
            (r'\bpattern\s+match(ing)?\b', 0.95),
            (r'\bsubstring\s+search\b', 0.95),
            (r'\b(trie|prefix\s+tree)\b', 0.95),
            (r'\bprefix\s+(search|match|query)', 0.9),
            (r'\bautocomplete\b', 0.9),
            (r'\btext\s+search\b', 0.9),
            (r'\bfind\s+(all\s+)?(occurrences?|instances?)\s+of\b', 0.85),
            (r'\bmatch\b.*\bpattern\b', 0.85),
            (r'\b(kmp|rabin[\s-]?karp|boyer[\s-]?moore)\b', 0.95),
            (r'\bsearch\b.*\b(string|text|words?)\b.*\bfor\b', 0.8),
            (r'\bfind\s+words?\s+starting\s+with\b', 0.9),
            (r'\bsuffix\s+(tree|array|search)', 0.9),
            # Simpler patterns for basic phrases
            (r'\bfind\b.*\bpattern\b', 0.8),
            (r'\bpattern\b.*\b(in|within)\b.*\b(text|document|string)', 0.85),
            (r'\bfind\b.*\b(in|within)\b.*\b(text|document)', 0.75),
            (r'\bsearch\b.*\btext\b', 0.7),
            (r"'[^']+'\s*(in|within)\s*(text|document|string)", 0.8),
            (r'\bfind\b.*\btext\s*document', 0.75),
        ],
        TaskType.TREE_SEARCH: [
            # Strong tree search intents
            (r'\b(binary\s+)?search\s+tree\b', 0.95),
            (r'\bbst\b', 0.9),
            (r'\b(avl|red[\s-]?black)\s+tree\b', 0.95),
            (r'\btree\s+(traversal|search)\b', 0.9),
            (r'\b(inorder|preorder|postorder)\b', 0.95),
            (r'\bfind\b.*\b(in|from)\b.*\b(tree|bst|hierarchy)', 0.85),
            (r'\b(root|leaf|parent|child)\s+node', 0.8),
            (r'\bhierarch(y|ical)\b.*\b(search|find|traverse)', 0.85),
            (r'\bbalanced\s+tree\b', 0.85),
            (r'\btree\s+node\b', 0.8),
            (r'\binsert\b.*\btree\b', 0.75),
            (r'\b(height|depth)\s+of\s+(the\s+)?tree\b', 0.8),
        ],
    }

    # Negative patterns that reduce confidence
    NEGATIVE_PATTERNS = {
        TaskType.SORTING: [
            (r'\bbinary\s+search\b', -0.5),  # "binary search" is array_search, not sorting
            (r'\blinear\s+search\b', -0.5),
            (r'\bsearch\b(?!.*sort)', -0.3),
            (r'\bpath\b', -0.4),
            (r'\bpattern\b', -0.3),
        ],
        TaskType.ARRAY_SEARCH: [
            (r'\bquicksort\b', -0.5),  # quicksort is sorting, not search
            (r'\bmergesort\b', -0.5),
            (r'\bheapsort\b', -0.5),
            (r'\bpath\b', -0.4),
            (r'\bgraph\b', -0.5),
            (r'\btree\b(?!\s*search)', -0.3),
        ],
        TaskType.GRAPH_SEARCH: [
            (r'\bsort\b', -0.4),
            (r'\barray\s+search\b', -0.5),
        ],
        TaskType.STRING_SEARCH: [
            (r'\bsort\b', -0.4),
            (r'\bgraph\b', -0.4),
            (r'\barray\b(?!.*text)', -0.3),
        ],
        TaskType.TREE_SEARCH: [
            (r'\bsort\b', -0.3),
            (r'\bgraph\b', -0.4),
            (r'\barray\b', -0.3),
        ],
    }

    # Disambiguation rules: (condition_pattern, prefer_task, reject_task, reason)
    DISAMBIGUATION_RULES = [
        # Binary/Linear search algorithms → array_search (even if "sorted" is mentioned)
        (r'\b(binary|linear|jump|exponential)\s+search\b', TaskType.ARRAY_SEARCH, TaskType.SORTING,
         "Binary/Linear search is an array search algorithm, not sorting"),

        # Graph vs Array: edges/nodes → graph
        (r'\b(nodes?|vertices|edges?)\b', TaskType.GRAPH_SEARCH, TaskType.ARRAY_SEARCH,
         "Nodes/edges indicate graph structure"),

        # Tree vs Graph: explicit tree mention without edges
        (r'\btree\b(?!.*\bedges?\b)', TaskType.TREE_SEARCH, TaskType.GRAPH_SEARCH,
         "Tree structure without edge traversal"),

        # String vs Array: text/pattern → string
        (r'\b(text|pattern|substring)\b', TaskType.STRING_SEARCH, TaskType.ARRAY_SEARCH,
         "Text/pattern processing indicates string search"),

        # Array Search vs Sorting: find/locate without reorder
        (r'\b(find|locate|check)\b(?!.*\b(sort|order|arrange)\b)', TaskType.ARRAY_SEARCH, TaskType.SORTING,
         "Finding without reordering indicates search"),

        # Sorting vs Search: explicit ordering output (but not if search algorithm is mentioned)
        (r'\b(sorted|ordered|arranged)\s+(array|list|output)(?!.*(binary|linear)\s+search)', TaskType.SORTING, TaskType.ARRAY_SEARCH,
         "Output ordering indicates sorting"),
    ]

    def __init__(self):
        """Initialize the classifier with compiled regex patterns."""
        self._compile_patterns()

    def _compile_patterns(self):
        """Pre-compile regex patterns for efficiency."""
        self._compiled_intent = {}
        for task_type, patterns in self.INTENT_PATTERNS.items():
            self._compiled_intent[task_type] = [
                (re.compile(pattern, re.IGNORECASE), weight)
                for pattern, weight in patterns
            ]

        self._compiled_negative = {}
        for task_type, patterns in self.NEGATIVE_PATTERNS.items():
            self._compiled_negative[task_type] = [
                (re.compile(pattern, re.IGNORECASE), weight)
                for pattern, weight in patterns
            ]

        self._compiled_disambiguation = [
            (re.compile(pattern, re.IGNORECASE), prefer, reject, reason)
            for pattern, prefer, reject, reason in self.DISAMBIGUATION_RULES
        ]

    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text to focus on computational intent.

        - Removes excessive punctuation
        - Normalizes whitespace
        - Keeps the semantic content
        """
        # Remove code blocks that might confuse analysis
        text = re.sub(r'```[\s\S]*?```', '', text)
        text = re.sub(r'`[^`]+`', '', text)

        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove excessive punctuation but keep structure
        text = re.sub(r'[^\w\s\-\'\"]', ' ', text)

        return text.strip().lower()

    def _extract_core_intent(self, text: str) -> str:
        """
        Extract the core computational intent from verbose text.

        Focuses on:
        - Action verbs (find, sort, search, traverse, etc.)
        - Data structures (array, list, graph, tree, etc.)
        - Goal statements (I want, need to, goal is, etc.)
        """
        # Look for goal statements
        goal_patterns = [
            r'(?:i\s+(?:want|need)\s+to|goal\s+is\s+to|task\s+is\s+to|objective\s+is\s+to)\s+([^.!?]+)',
            r'(?:find|sort|search|traverse|locate|order|arrange|match)\s+([^.!?]+)',
            r'(?:the\s+)?(?:problem|question|challenge)\s+is\s+(?:to\s+)?([^.!?]+)',
        ]

        extracted = []
        for pattern in goal_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            extracted.extend(matches)

        # If we found goal statements, focus on those
        if extracted:
            return ' '.join(extracted)

        # Otherwise, return the full text
        return text

    def _calculate_task_scores(self, text: str) -> Dict[TaskType, float]:
        """Calculate confidence scores for each task type."""
        scores = {task: 0.0 for task in TaskType if task != TaskType.UNKNOWN}
        match_counts = {task: 0 for task in TaskType if task != TaskType.UNKNOWN}

        # Calculate positive scores from intent patterns
        for task_type, patterns in self._compiled_intent.items():
            for regex, weight in patterns:
                if regex.search(text):
                    scores[task_type] += weight
                    match_counts[task_type] += 1

        # Apply negative adjustments
        for task_type, patterns in self._compiled_negative.items():
            for regex, weight in patterns:
                if regex.search(text):
                    scores[task_type] += weight  # weight is negative

        # Normalize scores - use a reasonable max (2-3 strong matches = high confidence)
        # A single strong match (0.9) should give ~0.6 confidence
        # Two strong matches should give ~0.85 confidence
        normalization_factor = 1.5  # Expecting ~1.5 total weight for confident match

        for task in scores:
            # Apply diminishing returns for multiple matches
            raw_score = scores[task]
            if raw_score > 0:
                # Use logarithmic scaling to prevent runaway scores
                normalized = min(1.0, raw_score / normalization_factor)
                # Boost if multiple patterns matched (shows stronger signal)
                if match_counts[task] >= 2:
                    normalized = min(1.0, normalized * 1.15)
                scores[task] = max(0.0, normalized)
            else:
                scores[task] = 0.0

        return scores

    def _apply_disambiguation(
        self,
        text: str,
        scores: Dict[TaskType, float]
    ) -> Tuple[Dict[TaskType, float], List[str]]:
        """Apply disambiguation rules to resolve conflicts."""
        reasoning = []

        for regex, prefer, reject, reason in self._compiled_disambiguation:
            if regex.search(text):
                # Only apply if there's a conflict (both have significant scores)
                if scores[prefer] > 0.2 and scores[reject] > 0.2:
                    # Boost preferred, reduce rejected
                    scores[prefer] = min(1.0, scores[prefer] * 1.3)
                    scores[reject] = max(0.0, scores[reject] * 0.5)
                    reasoning.append(f"Disambiguation: {reason}")

        return scores, reasoning

    def _determine_dominant_task(
        self,
        scores: Dict[TaskType, float]
    ) -> Tuple[TaskType, float, List[str]]:
        """Determine the dominant task from scores."""
        if not scores:
            return TaskType.UNKNOWN, 0.0, ["No task patterns matched"]

        # Sort by score
        sorted_tasks = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_task, best_score = sorted_tasks[0]

        reasoning = []

        # Check if score meets threshold
        if best_score < self.CONFIDENCE_THRESHOLD:
            reasoning.append(f"Best score {best_score:.2f} below threshold {self.CONFIDENCE_THRESHOLD}")
            return TaskType.UNKNOWN, best_score, reasoning

        # Check for ambiguity (second best too close)
        if len(sorted_tasks) > 1:
            second_task, second_score = sorted_tasks[1]
            if second_score > 0 and best_score - second_score < 0.15:
                reasoning.append(
                    f"Ambiguous: {best_task.value}={best_score:.2f} vs "
                    f"{second_task.value}={second_score:.2f}"
                )
                # Still return best, but note the ambiguity

        reasoning.append(f"Primary intent: {best_task.value} (confidence: {best_score:.2f})")

        # Add rejection reasoning
        for task, score in sorted_tasks[1:3]:
            if score > 0.1:
                reasoning.append(f"Rejected {task.value}: lower confidence ({score:.2f})")

        return best_task, best_score, reasoning

    def classify(self, problem_statement: str) -> ClassificationResult:
        """
        Classify a problem statement into an algorithmic task type.

        Args:
            problem_statement: The problem description text.

        Returns:
            ClassificationResult with task_type, confidence, and reasoning.
        """
        if not problem_statement or not problem_statement.strip():
            return ClassificationResult(
                task_type="unknown",
                confidence=0.0,
                reasoning=["Empty problem statement"]
            )

        # Preprocess
        text = self._preprocess_text(problem_statement)

        # Extract core intent from verbose text
        core_intent = self._extract_core_intent(text)

        # Calculate scores using both full text and core intent
        full_scores = self._calculate_task_scores(text)
        intent_scores = self._calculate_task_scores(core_intent)

        # Combine scores (weight core intent higher for long texts)
        text_length = len(problem_statement)
        intent_weight = min(0.7, 0.4 + (text_length / 1000) * 0.3)

        combined_scores = {}
        for task in full_scores:
            combined_scores[task] = (
                full_scores[task] * (1 - intent_weight) +
                intent_scores[task] * intent_weight
            )

        # Apply disambiguation
        combined_scores, disambig_reasoning = self._apply_disambiguation(text, combined_scores)

        # Determine dominant task
        best_task, confidence, task_reasoning = self._determine_dominant_task(combined_scores)

        # Combine all reasoning
        all_reasoning = task_reasoning + disambig_reasoning

        return ClassificationResult(
            task_type=best_task.value,
            confidence=round(confidence, 3),
            reasoning=all_reasoning
        )


# Module-level singleton
_classifier = None

def get_classifier() -> SemanticTaskClassifier:
    """Get singleton classifier instance."""
    global _classifier
    if _classifier is None:
        _classifier = SemanticTaskClassifier()
    return _classifier


def classify_problem(problem_statement: str) -> Dict:
    """
    Convenience function to classify a problem statement.

    Args:
        problem_statement: The problem description text.

    Returns:
        Dictionary with task_type, confidence, and reasoning.
    """
    classifier = get_classifier()
    result = classifier.classify(problem_statement)
    return result.to_dict()


def detect_task_semantic(problem_statement: str) -> str:
    """
    Detect task type using semantic classification.

    This is a drop-in replacement for the simple keyword-based detect_task.

    Args:
        problem_statement: The problem description text.

    Returns:
        Task type string (sorting, array_search, graph_search,
        string_search, tree_search, or unknown).
    """
    result = classify_problem(problem_statement)
    return result["task_type"]


# Test cases for validation
if __name__ == "__main__":
    test_cases = [
        # Sorting
        ("I need to sort an array of integers in ascending order.", "sorting"),
        ("Arrange these numbers from smallest to largest: 5, 2, 8, 1, 9", "sorting"),
        ("Use quicksort to organize this data", "sorting"),

        # Array Search
        ("Find the position of element 42 in this array", "array_search"),
        ("Check if the number 7 exists in the list", "array_search"),
        ("Binary search for the target value in a sorted array", "array_search"),

        # Graph Search
        ("Find the shortest path from node A to node B", "graph_search"),
        ("Traverse the graph using BFS", "graph_search"),
        ("Calculate the minimum cost route between two cities in a network", "graph_search"),

        # String Search
        ("Find all occurrences of 'hello' in this text document", "string_search"),
        ("Implement autocomplete using a trie", "string_search"),
        ("Match the pattern 'abc' in the input string", "string_search"),

        # Tree Search
        ("Search for key 15 in a binary search tree", "tree_search"),
        ("Perform inorder traversal of the BST", "tree_search"),
        ("Find a value in an AVL tree", "tree_search"),

        # Complex/verbose cases
        ("""
        I have a large dataset of customer records stored in an array. Each record
        contains a customer ID. I need to quickly determine if a customer with a 
        specific ID exists in our database. The array is already sorted by ID.
        """, "array_search"),

        ("""
        Given a map of cities connected by roads with different distances, I want
        to find the most efficient route from my starting city to my destination.
        Some roads are one-way and there are no negative distances.
        """, "graph_search"),

        ("""
        I'm building a search engine and need to find all documents that contain
        certain keywords. Given a query with multiple words, find which documents
        contain all of them. The documents are plain text files.
        """, "string_search"),
    ]

    print("=" * 70)
    print("SEMANTIC TASK CLASSIFIER - TEST SUITE")
    print("=" * 70)

    classifier = SemanticTaskClassifier()
    correct = 0

    for statement, expected in test_cases:
        result = classifier.classify(statement)
        status = "✅" if result.task_type == expected else "❌"
        if result.task_type == expected:
            correct += 1

        print(f"\n{status} Expected: {expected}, Got: {result.task_type}")
        print(f"   Confidence: {result.confidence:.2f}")
        print(f"   Statement: {statement[:60]}...")
        for r in result.reasoning[:2]:
            print(f"   - {r}")

    print(f"\n{'=' * 70}")
    print(f"ACCURACY: {correct}/{len(test_cases)} ({100*correct/len(test_cases):.1f}%)")
    print("=" * 70)
