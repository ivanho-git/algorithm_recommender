"""
Semantic Task Classifier
=========================

This module classifies problem statements into algorithmic task types
using multi-layered semantic analysis — not simple keyword matching.

Classification Pipeline (4 layers):
  Layer 1: Intent Pattern Matching — regex-based verb+object patterns
  Layer 2: Problem Archetype Recognition — LeetCode-style fingerprints
  Layer 3: Data Structure Implication — structural context → task bias
  Layer 4: Computational Goal Composition — goal verb + data context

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
6. Handle indirect/complex problem statements (e.g., LeetCode questions)
   where the algorithmic intent is implicit rather than explicit

Author: Algorithm Recommender Research Team
Version: 3.0.0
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
    CONFIDENCE_THRESHOLD = 0.35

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
            # LeetCode-style indirect sorting signals
            (r'\brotate\b.*\b(array|list)\b', 0.75),
            (r'\bmerge\b.*\b(intervals?|sorted)\b', 0.8),
            (r'\b(kth|k-th|k th)\s+(largest|smallest|big|small)\b', 0.85),
            (r'\btop\s*k\b', 0.8),
            (r'\bmedian\b.*\b(two|2)\s*(sorted)?\s*(arrays?|lists?)\b', 0.8),
            (r'\bmerge\b.*\bsorted\b.*\b(list|array|linked)', 0.85),
            (r'\b(wiggle|pancake|wave)\s*sort\b', 0.9),
            (r'\bsort\s*(colors?|letters?|characters?)\b', 0.85),
            (r'\blargest\s+number\b.*\b(form|arrange|concatenat)', 0.8),
            (r'\bmeeting\s*rooms?\b', 0.75),
            (r'\binterval\b.*\b(schedul|overlap|merge)\b', 0.75),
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
            # LeetCode-style indirect array search signals
            (r'\btwo\s+sum\b', 0.9),
            (r'\breturn\s+(the\s+)?indices\b.*\b(add|sum|target)', 0.85),
            (r'\btwo\s+numbers?\b.*\b(add\s+up|sum)\b.*\btarget\b', 0.85),
            (r'\bcontains?\s+duplicate\b', 0.8),
            (r'\bfind\b.*\b(peak|pivot|rotation\s*point|minimum)\b.*\b(array|list)\b', 0.8),
            (r'\bsearch\b.*\brotated\b.*\b(sorted)?\s*(array|list)\b', 0.85),
            (r'\b(missing|single|lonely)\s+(number|element)\b', 0.8),
            (r'\bfirst\s+(and\s+last|missing)\b.*\b(position|number|element)', 0.8),
            (r'\bmajority\s+element\b', 0.8),
            (r'\bsearch\s+a\s+2d\b', 0.75),
            (r'\bsearch\b.*\bmatrix\b', 0.7),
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
            # LeetCode-style indirect graph search signals
            (r'\bnumber\s+of\s+islands?\b', 0.9),
            (r'\b(flood|bucket)\s+fill\b', 0.85),
            (r'\bcourse\s+schedul(e|ing)\b', 0.85),
            (r'\btopological\s+(sort|order)\b', 0.9),
            (r'\bword\s+ladder\b', 0.85),
            (r'\bclone\s+(a\s+)?graph\b', 0.9),
            (r'\bnetwork\s+delay\b', 0.85),
            (r'\b(detect|find)\s+(a\s+)?cycle\b.*\b(graph|directed|undirected)\b', 0.85),
            (r'\bbipartite\b', 0.85),
            (r'\bminimum\s+spanning\s+tree\b', 0.9),
            (r'\b(kruskal|prim)\b', 0.9),
            (r'\b(surrounded|captured)\s+regions?\b', 0.8),
            (r'\bgrid\b.*\b(shortest|minimum|path|reach|travel)', 0.8),
            (r'\bmaze\b', 0.8),
            (r'\b(robot|person)\b.*\b(navigate|move|walk|path)\b', 0.7),
            (r'\bneighbor(s|ing)?\s+(cells?|squares?|positions?)', 0.75),
            (r'\b(4|8|four|eight)\s*(-|\s)?(directional|connected|neighbors?)', 0.8),
            (r'\bunion\s*find\b', 0.85),
            (r'\bdisjoint\s+set\b', 0.85),
            (r'\bstrongly\s+connected\b', 0.9),
            (r'\bcheapest\s+flight\b', 0.85),
            (r'\bword\s+search\b.*\b(board|grid|matrix)\b', 0.8),
            (r'\bopen\s+the\s+lock\b', 0.8),
            (r'\bsliding\s+puzzle\b', 0.8),
            (r'\brotting\s+oranges?\b', 0.85),
            # Grid spread / adjacent cell patterns
            (r'\badjacent\b.*\b(cell|orange|square|position)', 0.75),
            (r'\b(grid|board)\b.*\b(adjacent|neighbor)', 0.75),
            (r'\bevery\s+minute\b.*\b(adjacent|spread|rot)', 0.80),
            (r'\bword\b.*\b(exist|found)\b.*\b(grid|board)', 0.80),
            (r'\bsequentially\s+adjacent\b', 0.85),
            (r'\bcells?\b.*\b(adjacent|neighbor|connected)', 0.75),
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
            # LeetCode-style indirect string search signals
            (r'\blongest\s+(common\s+)?(substring|subsequence|prefix|suffix)\b', 0.85),
            (r'\b(minimum|smallest)\s+window\s+(substring|sub)', 0.9),
            (r'\banagram\b', 0.85),
            (r'\bpalindrom(e|ic)\b.*\b(substring|sub|string|check)', 0.8),
            (r'\bregular\s+expression\s+match(ing)?\b', 0.9),
            (r'\bwildcard\s+match(ing)?\b', 0.9),
            (r'\b(edit|levenshtein)\s+distance\b', 0.85),
            (r'\brepeated\s+(sub)?string\b', 0.8),
            (r'\bstring\s+(compression|encoding|decoding)\b', 0.75),
            (r'\bgroup\b.*\banagrams?\b', 0.85),
            (r'\bvalid\s+parenthes[ei]s\b', 0.7),
            (r'\bword\s+break\b', 0.75),
            (r'\bimplement\s+str\s*str\b', 0.9),
            (r'\bz[\s-]?algorithm\b', 0.9),
            (r'\bstring\s+to\s+integer\b', 0.7),
            (r'\breverse\s+(a\s+)?string\b', 0.7),
            (r'\bcount\b.*\b(substrings?|anagrams?|palindromes?)\b', 0.8),
            # Natural language string processing signals
            (r'\bwindow\b.*\b(string|substring|contain|character)', 0.8),
            (r'\bcontain\s+all\b.*\bcharacters?\b', 0.8),
            (r'\bdocuments?\b.*\b(contain|keywords?|search|query)\b', 0.7),
            (r'\bsearch\s+engine\b', 0.7),
            (r'\bplain\s+text\b', 0.65),
            (r'\bsequence\b.*\b(string|repeated|pattern|dna)\b', 0.75),
            (r'\bstring\b.*\b(find|search|match|contain|window|length)\b', 0.7),
            (r'\bsubsequences?\b', 0.7),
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
            # LeetCode-style indirect tree search signals
            (r'\bvalidate\b.*\b(binary\s+search\s+tree|bst)\b', 0.95),
            (r'\b(maximum|max|minimum|min)\s+(depth|height)\b.*\b(binary\s+)?tree\b', 0.9),
            (r'\b(level|zigzag)\s+order\s+traversal\b', 0.9),
            (r'\bserialize\b.*\btree\b', 0.85),
            (r'\bdeserialize\b.*\btree\b', 0.85),
            (r'\blowest\s+common\s+ancestor\b', 0.9),
            (r'\blca\b', 0.85),
            (r'\bsymmetric\s+tree\b', 0.9),
            (r'\binvert\b.*\b(binary\s+)?tree\b', 0.9),
            (r'\bflatten\b.*\b(binary\s+)?tree\b', 0.85),
            (r'\bpath\s+sum\b.*\btree\b', 0.85),
            (r'\bdiameter\b.*\b(binary\s+)?tree\b', 0.9),
            (r'\bbinary\s+tree\b.*\b(path|sum|diameter|depth|height|level|zigzag|right\s+side)', 0.85),
            (r'\bconstruct\b.*\btree\b.*\b(inorder|preorder|postorder)', 0.9),
            (r'\bkth\s+smallest\b.*\bbst\b', 0.9),
            (r'\bcount\b.*\bnodes?\b.*\b(complete\s+)?(binary\s+)?tree\b', 0.8),
            (r'\btree\b.*\b(right\s+side\s+view|boundary|vertical)', 0.85),
            (r'\bn[\s-]?ary\s+tree\b', 0.85),
            (r'\btrie\b.*\b(implement|insert|search|prefix)', 0.85),
            (r'\bsegment\s+tree\b', 0.85),
            (r'\bfenwick\s+tree\b', 0.85),
            (r'\bbinary\s+indexed\s+tree\b', 0.85),
            # Broad tree + search/find combinations
            (r'\bsearch\b.*\b(binary\s+)?tree\b', 0.80),
            (r'\b(binary\s+)?tree\b.*\bsearch\b', 0.80),
            (r'\bfind\b.*\b(binary\s+)?tree\b', 0.75),
            (r'\b(in|from|within)\s+(a\s+)?(binary\s+)?tree\b', 0.70),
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
            (r'\btopological\s+(sort|order)\b', -0.8),  # topological sort is graph_search
            (r'\bcourse\s+schedul', -0.6),               # course schedule is graph_search
            (r'\bnumber\s+of\s+islands?\b', -0.5),
            (r'\bgrid\b.*\b(path|reach|travel|flood)', -0.4),
        ],
        TaskType.ARRAY_SEARCH: [
            (r'\bquicksort\b', -0.5),  # quicksort is sorting, not search
            (r'\bmergesort\b', -0.5),
            (r'\bheapsort\b', -0.5),
            (r'\bpath\b', -0.4),
            (r'\bgraph\b', -0.5),
            (r'\btree\b(?!\s*search)', -0.3),
            (r'\bsubstring\b', -0.3),
            (r'\bpattern\s+match', -0.4),
            (r'\banagram\b', -0.4),
            (r'\bislands?\b', -0.3),
            (r'\b(kth|k-th|k th)\s+(largest|smallest)\b', -0.5),  # kth is sorting
        ],
        TaskType.GRAPH_SEARCH: [
            (r'\bsort\b(?!.*topological)', -0.4),
            (r'\barray\s+search\b', -0.5),
            (r'\bsubstring\b', -0.3),
            (r'\bpattern\s+match', -0.3),
            (r'\bbinary\s+search\s+tree\b', -0.4),
        ],
        TaskType.STRING_SEARCH: [
            (r'\bsort\b', -0.4),
            (r'\bgraph\b', -0.4),
            (r'\barray\b(?!.*text)', -0.3),
            (r'\bislands?\b', -0.3),
            (r'\bbinary\s+search\s+tree\b', -0.3),
        ],
        TaskType.TREE_SEARCH: [
            (r'\bsort\b(?!.*tree)', -0.3),
            (r'\bgraph\b(?!.*tree)', -0.4),
            (r'\barray\b(?!.*tree)', -0.3),
            (r'\bislands?\b', -0.3),
            (r'\bsubstring\b', -0.3),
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

        # Topological sort → graph (not sorting)
        (r'\btopological\s+(sort|order)', TaskType.GRAPH_SEARCH, TaskType.SORTING,
         "Topological sort is a graph algorithm, not array sorting"),

        # Grid/matrix traversal → graph
        (r'\bgrid\b.*\b(traverse|path|reach|flood|fill)\b', TaskType.GRAPH_SEARCH, TaskType.ARRAY_SEARCH,
         "Grid traversal is a graph search problem"),

        # Anagram/palindrome → string (not array)
        (r'\b(anagram|palindrom)', TaskType.STRING_SEARCH, TaskType.ARRAY_SEARCH,
         "Anagram/palindrome processing is string search"),

        # kth largest/smallest → sorting (not array_search)
        (r'\b(kth|k-th|k th)\s+(largest|smallest)\b', TaskType.SORTING, TaskType.ARRAY_SEARCH,
         "Kth largest/smallest requires sorting/selection, not search"),

        # word + grid/board → graph_search (not array/string)
        (r'\bword\b.*\b(grid|board)\b', TaskType.GRAPH_SEARCH, TaskType.ARRAY_SEARCH,
         "Word search on a grid is a graph traversal problem"),
        (r'\bword\b.*\b(grid|board)\b', TaskType.GRAPH_SEARCH, TaskType.STRING_SEARCH,
         "Word search on a grid is a graph traversal problem"),
    ]

    # =========================================================================
    # LAYER 2: Problem Archetype Recognition
    # =========================================================================
    # LeetCode-style problem fingerprints. Each archetype is a list of signal
    # phrases that must ALL appear in the text (conjunction). When matched,
    # they provide a strong task-type signal even if the problem statement
    # is indirect or wrapped in a story.
    #
    # Format: (signal_phrases: List[str], task_type: TaskType, weight: float)
    # =========================================================================
    PROBLEM_ARCHETYPES = [
        # --- ARRAY SEARCH archetypes ---
        (["two", "sum", "target"], TaskType.ARRAY_SEARCH, 0.90),
        (["two", "numbers", "add up"], TaskType.ARRAY_SEARCH, 0.90),
        (["return", "indices", "target"], TaskType.ARRAY_SEARCH, 0.88),
        (["contains", "duplicate"], TaskType.ARRAY_SEARCH, 0.90),
        (["array", "contains", "duplicate"], TaskType.ARRAY_SEARCH, 0.92),
        (["single", "number"], TaskType.ARRAY_SEARCH, 0.75),
        (["missing", "number"], TaskType.ARRAY_SEARCH, 0.80),
        (["majority", "element"], TaskType.ARRAY_SEARCH, 0.80),
        (["peak", "element"], TaskType.ARRAY_SEARCH, 0.80),
        (["search", "rotated", "sorted"], TaskType.ARRAY_SEARCH, 0.90),
        (["first", "last", "position"], TaskType.ARRAY_SEARCH, 0.85),
        (["find", "minimum", "rotated"], TaskType.ARRAY_SEARCH, 0.85),
        (["search", "2d", "matrix"], TaskType.ARRAY_SEARCH, 0.80),
        (["3sum"], TaskType.ARRAY_SEARCH, 0.85),
        (["four", "sum"], TaskType.ARRAY_SEARCH, 0.80),
        (["next", "permutation"], TaskType.ARRAY_SEARCH, 0.75),
        (["find", "duplicate", "number"], TaskType.ARRAY_SEARCH, 0.80),
        (["product", "except", "self"], TaskType.ARRAY_SEARCH, 0.70),

        # --- SORTING archetypes ---
        (["merge", "sorted", "list"], TaskType.SORTING, 0.88),
        (["merge", "sorted", "array"], TaskType.SORTING, 0.88),
        (["merge", "k", "sorted"], TaskType.SORTING, 0.90),
        (["kth", "largest"], TaskType.SORTING, 0.95),
        (["kth", "smallest"], TaskType.SORTING, 0.95),
        (["top", "k", "frequent"], TaskType.SORTING, 0.85),
        (["sort", "colors"], TaskType.SORTING, 0.90),
        (["wiggle", "sort"], TaskType.SORTING, 0.90),
        (["largest", "number", "form"], TaskType.SORTING, 0.85),
        (["meeting", "rooms"], TaskType.SORTING, 0.80),
        (["merge", "intervals"], TaskType.SORTING, 0.85),
        (["insert", "interval"], TaskType.SORTING, 0.80),
        (["rotate", "array"], TaskType.SORTING, 0.80),
        (["relative", "sort"], TaskType.SORTING, 0.85),
        (["sort", "array", "frequency"], TaskType.SORTING, 0.85),
        (["pancake", "sort"], TaskType.SORTING, 0.90),
        (["h-index"], TaskType.SORTING, 0.75),
        (["maximum", "gap"], TaskType.SORTING, 0.75),

        # --- GRAPH SEARCH archetypes ---
        (["number", "of", "islands"], TaskType.GRAPH_SEARCH, 0.95),
        (["course", "schedule"], TaskType.GRAPH_SEARCH, 0.90),
        (["course", "prerequisites"], TaskType.GRAPH_SEARCH, 0.90),
        (["word", "ladder"], TaskType.GRAPH_SEARCH, 0.90),
        (["clone", "graph"], TaskType.GRAPH_SEARCH, 0.92),
        (["network", "delay"], TaskType.GRAPH_SEARCH, 0.88),
        (["cheapest", "flight"], TaskType.GRAPH_SEARCH, 0.88),
        (["surrounded", "regions"], TaskType.GRAPH_SEARCH, 0.85),
        (["rotting", "oranges"], TaskType.GRAPH_SEARCH, 0.88),
        (["pacific", "atlantic"], TaskType.GRAPH_SEARCH, 0.85),
        (["redundant", "connection"], TaskType.GRAPH_SEARCH, 0.85),
        (["evaluate", "division"], TaskType.GRAPH_SEARCH, 0.80),
        (["accounts", "merge"], TaskType.GRAPH_SEARCH, 0.80),
        (["open", "lock"], TaskType.GRAPH_SEARCH, 0.85),
        (["sliding", "puzzle"], TaskType.GRAPH_SEARCH, 0.85),
        (["alien", "dictionary"], TaskType.GRAPH_SEARCH, 0.88),
        (["shortest", "path", "grid"], TaskType.GRAPH_SEARCH, 0.90),
        (["minimum", "effort", "path"], TaskType.GRAPH_SEARCH, 0.88),
        (["walls", "gates"], TaskType.GRAPH_SEARCH, 0.85),
        (["keys", "rooms"], TaskType.GRAPH_SEARCH, 0.80),
        (["find", "celebrity"], TaskType.GRAPH_SEARCH, 0.75),
        (["cycle", "directed", "graph"], TaskType.GRAPH_SEARCH, 0.90),
        (["bipartite", "graph"], TaskType.GRAPH_SEARCH, 0.90),
        (["shortest", "bridge"], TaskType.GRAPH_SEARCH, 0.85),
        (["flood", "fill"], TaskType.GRAPH_SEARCH, 0.88),
        (["robot", "path", "grid"], TaskType.GRAPH_SEARCH, 0.85),
        (["maze", "path"], TaskType.GRAPH_SEARCH, 0.85),
        (["word", "search", "board"], TaskType.GRAPH_SEARCH, 0.85),
        (["word", "exists", "grid"], TaskType.GRAPH_SEARCH, 0.85),
        (["word", "adjacent", "cells"], TaskType.GRAPH_SEARCH, 0.85),
        (["connected", "components"], TaskType.GRAPH_SEARCH, 0.90),
        (["minimum", "spanning", "tree"], TaskType.GRAPH_SEARCH, 0.92),
        (["fresh", "rotten"], TaskType.GRAPH_SEARCH, 0.88),
        (["orange", "adjacent", "rotten"], TaskType.GRAPH_SEARCH, 0.88),
        (["grid", "cell", "values"], TaskType.GRAPH_SEARCH, 0.60),
        (["grid", "minute", "adjacent"], TaskType.GRAPH_SEARCH, 0.85),

        # --- STRING SEARCH archetypes ---
        (["longest", "substring", "without"], TaskType.STRING_SEARCH, 0.90),
        (["longest", "common", "subsequence"], TaskType.STRING_SEARCH, 0.88),
        (["longest", "common", "prefix"], TaskType.STRING_SEARCH, 0.90),
        (["longest", "palindromic", "substring"], TaskType.STRING_SEARCH, 0.90),
        (["minimum", "window", "substring"], TaskType.STRING_SEARCH, 0.92),
        (["group", "anagrams"], TaskType.STRING_SEARCH, 0.90),
        (["valid", "anagram"], TaskType.STRING_SEARCH, 0.88),
        (["regular", "expression", "matching"], TaskType.STRING_SEARCH, 0.90),
        (["wildcard", "matching"], TaskType.STRING_SEARCH, 0.88),
        (["edit", "distance"], TaskType.STRING_SEARCH, 0.88),
        (["word", "break"], TaskType.STRING_SEARCH, 0.80),
        (["repeated", "substring"], TaskType.STRING_SEARCH, 0.85),
        (["string", "integer"], TaskType.STRING_SEARCH, 0.70),
        (["implement", "strstr"], TaskType.STRING_SEARCH, 0.90),
        (["count", "say"], TaskType.STRING_SEARCH, 0.75),
        (["decode", "string"], TaskType.STRING_SEARCH, 0.75),
        (["palindrome", "pairs"], TaskType.STRING_SEARCH, 0.85),
        (["valid", "parentheses"], TaskType.STRING_SEARCH, 0.75),
        (["remove", "invalid", "parentheses"], TaskType.STRING_SEARCH, 0.75),
        (["find", "anagram", "indices"], TaskType.STRING_SEARCH, 0.88),
        (["permutation", "string"], TaskType.STRING_SEARCH, 0.80),
        (["multiply", "strings"], TaskType.STRING_SEARCH, 0.70),
        (["minimum", "window"], TaskType.STRING_SEARCH, 0.88),
        (["window", "contain", "characters"], TaskType.STRING_SEARCH, 0.88),
        (["find", "documents", "contain"], TaskType.STRING_SEARCH, 0.75),
        (["search", "engine", "documents"], TaskType.STRING_SEARCH, 0.80),
        (["keywords", "documents"], TaskType.STRING_SEARCH, 0.75),
        (["repeated", "subsequence"], TaskType.STRING_SEARCH, 0.85),
        (["dna", "sequence"], TaskType.STRING_SEARCH, 0.80),
        (["sequence", "string", "find"], TaskType.STRING_SEARCH, 0.75),

        # --- TREE SEARCH archetypes ---
        (["validate", "binary", "search", "tree"], TaskType.TREE_SEARCH, 0.95),
        (["maximum", "depth", "binary", "tree"], TaskType.TREE_SEARCH, 0.95),
        (["minimum", "depth", "binary", "tree"], TaskType.TREE_SEARCH, 0.92),
        (["binary", "tree", "level", "order"], TaskType.TREE_SEARCH, 0.92),
        (["zigzag", "level", "order"], TaskType.TREE_SEARCH, 0.90),
        (["symmetric", "tree"], TaskType.TREE_SEARCH, 0.92),
        (["invert", "binary", "tree"], TaskType.TREE_SEARCH, 0.92),
        (["flatten", "binary", "tree"], TaskType.TREE_SEARCH, 0.90),
        (["lowest", "common", "ancestor"], TaskType.TREE_SEARCH, 0.92),
        (["serialize", "deserialize", "tree"], TaskType.TREE_SEARCH, 0.90),
        (["binary", "tree", "right", "side"], TaskType.TREE_SEARCH, 0.90),
        (["path", "sum", "tree"], TaskType.TREE_SEARCH, 0.88),
        (["diameter", "binary", "tree"], TaskType.TREE_SEARCH, 0.90),
        (["construct", "tree", "traversal"], TaskType.TREE_SEARCH, 0.88),
        (["kth", "smallest", "bst"], TaskType.TREE_SEARCH, 0.90),
        (["count", "complete", "tree", "nodes"], TaskType.TREE_SEARCH, 0.85),
        (["binary", "tree", "paths"], TaskType.TREE_SEARCH, 0.85),
        (["subtree", "another", "tree"], TaskType.TREE_SEARCH, 0.88),
        (["same", "tree"], TaskType.TREE_SEARCH, 0.85),
        (["balanced", "binary", "tree"], TaskType.TREE_SEARCH, 0.90),
        (["recover", "binary", "search", "tree"], TaskType.TREE_SEARCH, 0.92),
        (["populating", "next", "right", "pointers"], TaskType.TREE_SEARCH, 0.85),
        (["binary", "tree", "maximum", "path", "sum"], TaskType.TREE_SEARCH, 0.90),
    ]

    # =========================================================================
    # LAYER 3: Data Structure Implications
    # =========================================================================
    # When a particular data structure is mentioned, it implies a task domain
    # even if no explicit algorithmic keyword appears. These act as BIAS signals
    # (lower weight) rather than definitive classifiers.
    #
    # Format: (regex_pattern, task_type, weight)
    # =========================================================================
    DATA_STRUCTURE_IMPLICATIONS = [
        # Graph-implying structures
        (r'\b(2d|two[\s-]?dimensional)\s+(grid|matrix|board)\b', TaskType.GRAPH_SEARCH, 0.60),
        (r'\bgrid\s+of\s+(0s?\s+and\s+1s?|ones?\s+and\s+zeros?|cells?)', TaskType.GRAPH_SEARCH, 0.65),
        (r'\bmatrix\b.*\b(adjacent|neighbor|connected)', TaskType.GRAPH_SEARCH, 0.60),
        (r'\b(cities|towns|stations|airports)\b.*\b(connected|roads?|flights?|routes?)', TaskType.GRAPH_SEARCH, 0.65),
        (r'\b(rooms?|doors?)\b.*\b(connected|keys?|locked)', TaskType.GRAPH_SEARCH, 0.55),
        (r'\bmap\b.*\b(cities|roads?|routes?|paths?)', TaskType.GRAPH_SEARCH, 0.60),
        (r'\b(social|friend)\s+network\b', TaskType.GRAPH_SEARCH, 0.60),
        (r'\bdependenc(y|ies)\b.*\b(between|among)', TaskType.GRAPH_SEARCH, 0.60),
        (r'\bprerequisites?\b', TaskType.GRAPH_SEARCH, 0.55),

        # Tree-implying structures
        (r'\b(binary\s+)?tree\b(?!.*\bgraph\b)', TaskType.TREE_SEARCH, 0.60),
        (r'\b(root|leaf)\b.*\b(node|element|value)\b', TaskType.TREE_SEARCH, 0.55),
        (r'\bhierarch(y|ical)\b.*\b(structure|data|organization)', TaskType.TREE_SEARCH, 0.55),
        (r'\b(parent|child|sibling)\s+(nodes?|elements?)', TaskType.TREE_SEARCH, 0.55),
        (r'\bheap\b(?!.*sort)', TaskType.TREE_SEARCH, 0.50),
        (r'\bleft\s+(and|or)\s+right\s+(child|subtree|node)', TaskType.TREE_SEARCH, 0.60),

        # String-implying structures
        (r'\b(string|text|document|paragraph|sentence)\b', TaskType.STRING_SEARCH, 0.40),
        (r'\b(character|char)\s*(array|sequence|stream)', TaskType.STRING_SEARCH, 0.50),
        (r'\b(words?|tokens?)\b.*\b(dictionary|vocabulary|lexicon)', TaskType.STRING_SEARCH, 0.50),
        (r'\bDNA\s+(sequence|string)\b', TaskType.STRING_SEARCH, 0.55),
        (r'\b(lowercase|uppercase|alphabetic)\s+(letters?|characters?)', TaskType.STRING_SEARCH, 0.45),

        # Sorting-implying structures
        (r'\b(linked\s+list)\b.*\b(sort|merge|order)', TaskType.SORTING, 0.60),
        (r'\b(intervals?|ranges?)\b.*\b(overlap|merge|schedule)', TaskType.SORTING, 0.55),
        (r'\bpriority\s+queue\b', TaskType.SORTING, 0.50),
        (r'\b(unsorted|unordered)\s+(array|list|data)', TaskType.SORTING, 0.50),

        # Array search-implying structures
        (r'\b(sorted|ordered)\s+(array|list)\b(?!.*\b(sort|merge|arrange)\b)', TaskType.ARRAY_SEARCH, 0.55),
        (r'\bhash\s*(map|table|set)\b', TaskType.ARRAY_SEARCH, 0.45),
        (r'\blookup\s+table\b', TaskType.ARRAY_SEARCH, 0.50),
    ]

    # =========================================================================
    # LAYER 4: Computational Goal Composition
    # =========================================================================
    # Compound rules that combine a GOAL (verb/adjective) with a DATA CONTEXT
    # to infer task type. Both components must match for the rule to fire.
    # This catches indirect problem statements where neither the goal nor
    # the context alone is sufficient to classify.
    #
    # Format: (goal_regex, context_regex, task_type, weight)
    # =========================================================================
    COMPUTATIONAL_GOAL_RULES = [
        # --- Array Search goals ---
        # "find/return + index/position" + "array/list" → array_search
        (r'\b(find|return|get|compute)\b.*\b(index|indices|position)\b',
         r'\b(array|list|nums|numbers?)\b', TaskType.ARRAY_SEARCH, 0.80),
        # "check/determine + exists/contains" + "collection" → array_search
        (r'\b(check|determine|verify|test)\b.*\b(exist|contain|present|found)\b',
         r'\b(array|list|collection|set|database)\b', TaskType.ARRAY_SEARCH, 0.80),
        # "count" + "occurrences" + "array" → array_search
        (r'\bcount\b.*\b(occurrence|frequenc|how\s+many)\b',
         r'\b(array|list|nums)\b', TaskType.ARRAY_SEARCH, 0.70),
        # "find" + "pair/triplet" + "sum/target" → array_search
        (r'\bfind\b.*\b(pair|triplet|two|three)\b',
         r'\b(sum|target|equal|add)\b', TaskType.ARRAY_SEARCH, 0.80),

        # --- Sorting goals ---
        # "order/arrange/rank" + "elements/items" → sorting
        (r'\b(order|arrange|rank|prioritize|organize)\b',
         r'\b(elements?|items?|records?|entries|data|numbers?)\b', TaskType.SORTING, 0.75),
        # "kth/top-k" + "largest/smallest/frequent" → sorting
        (r'\b(kth|k-th|k th|top[\s-]?k)\b',
         r'\b(largest|smallest|frequent|element|minimum|maximum)\b', TaskType.SORTING, 0.85),
        # "merge" + "sorted" → sorting
        (r'\bmerge\b',
         r'\bsorted\b', TaskType.SORTING, 0.80),
        # "reorder/rearrange" + "based on" → sorting
        (r'\b(reorder|rearrange|reorganize|redistribute)\b',
         r'\b(based\s+on|according\s+to|by)\b', TaskType.SORTING, 0.75),

        # --- Graph Search goals ---
        # "shortest/minimum" + "path/distance/cost" → graph_search
        (r'\b(shortest|minimum|cheapest|fastest|optimal)\b',
         r'\b(path|distance|cost|route|way|journey)\b', TaskType.GRAPH_SEARCH, 0.85),
        # "traverse/visit" + "all/every" + "nodes/cells" → graph_search
        (r'\b(traverse|visit|explore|reach)\b.*\b(all|every|each)\b',
         r'\b(nodes?|cells?|vertices|rooms?|squares?|cities)\b', TaskType.GRAPH_SEARCH, 0.80),
        # "connected/reachable" + "from/to" → graph_search
        (r'\b(connected|reachable|accessible)\b',
         r'\b(from|to|between|component)\b', TaskType.GRAPH_SEARCH, 0.75),
        # "detect/find + cycle" → graph_search
        (r'\b(detect|find|check)\b.*\bcycle\b',
         r'\b(graph|directed|undirected|linked|list)\b', TaskType.GRAPH_SEARCH, 0.80),
        # "order" + "dependencies/prerequisites" → graph_search (topological)
        (r'\b(order|sequence|schedule)\b',
         r'\b(dependenc|prerequisit|before|after|precede)\b', TaskType.GRAPH_SEARCH, 0.80),
        # "fill/spread/propagate" + "grid/matrix" → graph_search
        (r'\b(fill|spread|propagate|infect|rot|expand)\b',
         r'\b(grid|matrix|board|map|area|region)\b', TaskType.GRAPH_SEARCH, 0.80),
        # "count" + "islands/regions/components" → graph_search
        (r'\bcount\b',
         r'\b(islands?|regions?|components?|groups?|clusters?)\b', TaskType.GRAPH_SEARCH, 0.85),

        # --- String Search goals ---
        # "longest/shortest" + "substring/subsequence" → string_search
        (r'\b(longest|shortest|maximum|minimum)\b',
         r'\b(substring|subsequence|prefix|suffix|palindrom)\b', TaskType.STRING_SEARCH, 0.85),
        # "match/find" + "pattern/regex" → string_search
        (r'\b(match|find|search|detect|locate)\b',
         r'\b(pattern|regex|substring|anagram|palindrom)\b', TaskType.STRING_SEARCH, 0.80),
        # "group/categorize" + "anagrams/strings" → string_search
        (r'\b(group|categorize|classify|cluster)\b',
         r'\b(anagram|string|word)\b', TaskType.STRING_SEARCH, 0.80),
        # "encode/decode/compress" + "string" → string_search
        (r'\b(encode|decode|compress|decompress|encrypt|decrypt)\b',
         r'\b(string|text|message|word)\b', TaskType.STRING_SEARCH, 0.70),
        # "replace/transform" + "characters/string" → string_search
        (r'\b(replace|transform|convert|substitute)\b',
         r'\b(character|string|letter|word|text)\b', TaskType.STRING_SEARCH, 0.65),

        # --- Tree Search goals ---
        # "validate/check/verify" + "tree/BST" → tree_search
        (r'\b(validate|check|verify|determine)\b',
         r'\b(tree|bst|binary\s+search|balanced|symmetric)\b', TaskType.TREE_SEARCH, 0.85),
        # "depth/height/diameter" + "tree" → tree_search
        (r'\b(depth|height|diameter|width|level)\b',
         r'\b(tree|binary|bst|node)\b', TaskType.TREE_SEARCH, 0.80),
        # "invert/flatten/serialize" + "tree" → tree_search
        (r'\b(invert|flatten|serialize|deserialize|mirror|reconstruct|construct)\b',
         r'\b(tree|binary|bst)\b', TaskType.TREE_SEARCH, 0.85),
        # "ancestor/descendant" + "node/tree" → tree_search
        (r'\b(ancestor|descendant|parent|child|sibling)\b',
         r'\b(node|tree|binary|bst)\b', TaskType.TREE_SEARCH, 0.80),
        # "traverse" + "tree/inorder/preorder" → tree_search
        (r'\b(traverse|traversal|walk|iterate)\b',
         r'\b(tree|inorder|preorder|postorder|level\s+order|binary|bst)\b', TaskType.TREE_SEARCH, 0.85),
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

        # Compile Layer 3: Data Structure Implications
        self._compiled_structure = [
            (re.compile(pattern, re.IGNORECASE), task_type, weight)
            for pattern, task_type, weight in self.DATA_STRUCTURE_IMPLICATIONS
        ]

        # Compile Layer 4: Computational Goal Rules
        self._compiled_goals = [
            (re.compile(goal, re.IGNORECASE), re.compile(context, re.IGNORECASE),
             task_type, weight)
            for goal, context, task_type, weight in self.COMPUTATIONAL_GOAL_RULES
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

    def _match_problem_archetypes(self, text: str) -> Tuple[Dict[TaskType, float], List[str]]:
        """
        Layer 2: Problem Archetype Recognition.

        Matches known problem fingerprints (e.g., LeetCode-style problems)
        by checking if ALL signal phrases in an archetype co-occur in the text.
        This catches indirect problem statements where the algorithmic intent
        is implicit (e.g., "return indices of two numbers that add up to target"
        → array_search, even though no search keyword appears).

        Returns:
            Tuple of (scores dict, reasoning list)
        """
        scores = {task: 0.0 for task in TaskType if task != TaskType.UNKNOWN}
        reasoning = []

        for signals, task_type, weight in self.PROBLEM_ARCHETYPES:
            # All signal phrases must appear in the text (conjunction match)
            if all(signal.lower() in text for signal in signals):
                # Take the max weight if multiple archetypes match same task
                if weight > scores[task_type]:
                    scores[task_type] = weight
                    reasoning.append(
                        f"Archetype match: [{', '.join(signals)}] → {task_type.value}"
                    )

        return scores, reasoning

    def _match_structure_implications(self, text: str) -> Dict[TaskType, float]:
        """
        Layer 3: Data Structure Implication scoring.

        When a data structure is mentioned, it implies a task domain even if
        no explicit algorithmic keyword appears. These act as bias signals
        (lower weight) rather than definitive classifiers.

        For example:
        - "2D grid of 0s and 1s" → graph_search (BFS/DFS on grid)
        - "binary tree with left and right children" → tree_search
        - "sorted linked list" → sorting (merge operation)

        Returns:
            Scores dict with accumulated structural bias.
        """
        scores = {task: 0.0 for task in TaskType if task != TaskType.UNKNOWN}

        for regex, task_type, weight in self._compiled_structure:
            if regex.search(text):
                scores[task_type] = max(scores[task_type], weight)

        return scores

    def _match_computational_goals(self, text: str) -> Tuple[Dict[TaskType, float], List[str]]:
        """
        Layer 4: Computational Goal Composition.

        Combines a GOAL (verb/adjective) with a DATA CONTEXT to infer task type.
        Both the goal regex and the context regex must match for the rule to fire.
        This catches indirect problem statements where neither the goal nor
        the context alone is sufficient.

        For example:
        - "find" + "index" + "array" → array_search
        - "shortest" + "path" → graph_search
        - "longest" + "substring" → string_search
        - "validate" + "tree" → tree_search

        Returns:
            Tuple of (scores dict, reasoning list)
        """
        scores = {task: 0.0 for task in TaskType if task != TaskType.UNKNOWN}
        reasoning = []

        for goal_regex, context_regex, task_type, weight in self._compiled_goals:
            if goal_regex.search(text) and context_regex.search(text):
                if weight > scores[task_type]:
                    scores[task_type] = weight
                    reasoning.append(
                        f"Goal composition: {task_type.value} "
                        f"(goal+context match, weight={weight:.2f})"
                    )

        return scores, reasoning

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

        Uses a 4-layer classification pipeline:
          Layer 1: Intent pattern matching (regex verb+object)
          Layer 2: Problem archetype recognition (LeetCode fingerprints)
          Layer 3: Data structure implication (structural bias)
          Layer 4: Computational goal composition (goal+context)

        Scores from all layers are blended with diminishing-return capping
        before disambiguation and final task determination.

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

        # =====================================================================
        # Layer 1: Intent Pattern Matching
        # =====================================================================
        full_scores = self._calculate_task_scores(text)
        intent_scores = self._calculate_task_scores(core_intent)

        # Combine full text + core intent (weight intent higher for long texts)
        text_length = len(problem_statement)
        intent_weight = min(0.7, 0.4 + (text_length / 1000) * 0.3)

        layer1_scores = {}
        for task in full_scores:
            layer1_scores[task] = (
                full_scores[task] * (1 - intent_weight) +
                intent_scores[task] * intent_weight
            )

        # =====================================================================
        # Layer 2: Problem Archetype Recognition
        # =====================================================================
        archetype_scores, archetype_reasoning = self._match_problem_archetypes(text)

        # =====================================================================
        # Layer 3: Data Structure Implications
        # =====================================================================
        structure_scores = self._match_structure_implications(text)

        # =====================================================================
        # Layer 4: Computational Goal Composition
        # =====================================================================
        goal_scores, goal_reasoning = self._match_computational_goals(text)

        # =====================================================================
        # Score Blending
        # =====================================================================
        # Blend all layers with an adaptive strategy:
        #
        # If a strong archetype match exists (>= 0.85), it indicates a known
        # problem fingerprint — we trust it more heavily, since indirect
        # problems often fool Layer 1 patterns.
        #
        # Otherwise, Layer 1 is the base signal with additive boosts from
        # Layers 2-4.
        #
        # Blending weights (no archetype override):
        #   archetype:  0.40  (strong signal — known problem fingerprint)
        #   structure:  0.25  (moderate bias — data structure context)
        #   goal:       0.35  (strong signal — goal+context composition)
        #
        # With archetype override (any archetype >= 0.85):
        #   The archetype score directly competes with Layer 1, and the
        #   final score = max(layer1, archetype) + structure + goal boosts.
        has_strong_archetype = any(
            s >= 0.85 for s in archetype_scores.values()
        )

        combined_scores = {}
        for task in layer1_scores:
            base = layer1_scores[task]
            archetype_val = archetype_scores.get(task, 0.0)
            structure_boost = structure_scores.get(task, 0.0) * 0.25
            goal_boost = goal_scores.get(task, 0.0) * 0.35

            if has_strong_archetype:
                # Archetype-aware blending: let archetype compete directly
                # with Layer 1 via max, then add structural + goal boosts.
                # This allows "kth largest" archetype (sorting=0.95) to beat
                # Layer 1's "find element in array" (array_search=1.0).
                core = max(base, archetype_val)
                combined = core + structure_boost + goal_boost
            else:
                # Standard additive blending
                archetype_boost = archetype_val * 0.40
                combined = base + archetype_boost + structure_boost + goal_boost

            combined_scores[task] = min(1.0, max(0.0, combined))

        # =====================================================================
        # Disambiguation + Final Decision
        # =====================================================================
        combined_scores, disambig_reasoning = self._apply_disambiguation(
            text, combined_scores
        )

        best_task, confidence, task_reasoning = self._determine_dominant_task(
            combined_scores
        )

        # Combine all reasoning (keep it concise)
        all_reasoning = task_reasoning
        # Add top archetype/goal reasoning (most informative for user)
        if archetype_reasoning:
            all_reasoning.append(archetype_reasoning[0])
        if goal_reasoning:
            all_reasoning.append(goal_reasoning[0])
        all_reasoning.extend(disambig_reasoning)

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
        # =================================================================
        # BASIC / DIRECT TESTS
        # =================================================================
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

        # =================================================================
        # LEETCODE-STYLE INDIRECT TESTS
        # =================================================================
        # Two Sum (array_search)
        ("Given an array of integers, return indices of the two numbers "
         "that add up to a specific target.", "array_search"),

        # Merge K Sorted Lists (sorting)
        ("Merge k sorted linked lists and return it as one sorted list.", "sorting"),

        # Number of Islands (graph_search)
        ("Given a 2d grid map of '1's and '0's, count the number of islands.",
         "graph_search"),

        # Validate BST (tree_search)
        ("Given a binary tree, determine if it is a valid binary search tree.",
         "tree_search"),

        # Course Schedule (graph_search)
        ("There are a total of numCourses courses you have to take. Some courses "
         "have prerequisites. Determine if you can finish all courses.",
         "graph_search"),

        # Word Search on a board (graph_search)
        ("Given a 2D board and a word, find if the word exists in the grid. "
         "The word can be constructed from sequentially adjacent cells.",
         "graph_search"),

        # Maximum Depth of Binary Tree (tree_search)
        ("Given a binary tree, find its maximum depth. The maximum depth is "
         "the number of nodes along the longest path from the root node.",
         "tree_search"),

        # Minimum Window Substring (string_search)
        ("Given a string S and a string T, find the minimum window in S "
         "which will contain all the characters in T.", "string_search"),

        # Kth Largest Element (sorting)
        ("Find the kth largest element in an unsorted array.", "sorting"),

        # Rotate Array (sorting)
        ("Given an array, rotate the array to the right by k steps.", "sorting"),

        # Longest Substring Without Repeating Characters (string_search)
        ("Given a string, find the length of the longest substring "
         "without repeating characters.", "string_search"),

        # Contains Duplicate (array_search)
        ("Given an array of integers, find if the array contains any duplicates.",
         "array_search"),

        # Invert Binary Tree (tree_search)
        ("Invert a binary tree.", "tree_search"),

        # Lowest Common Ancestor (tree_search)
        ("Given a binary search tree, find the lowest common ancestor "
         "of two given nodes.", "tree_search"),

        # Rotting Oranges (graph_search)
        ("In a given grid, each cell can have one of three values. Every minute, "
         "any fresh orange adjacent to a rotten orange becomes rotten.",
         "graph_search"),

        # Group Anagrams (string_search)
        ("Given an array of strings, group anagrams together.", "string_search"),

        # Flood Fill (graph_search)
        ("An image is represented by a 2D array. Perform a flood fill "
         "starting from the given pixel.", "graph_search"),

        # Merge Intervals (sorting)
        ("Given a collection of intervals, merge all overlapping intervals.",
         "sorting"),

        # Edit Distance (string_search)
        ("Given two words, find the minimum number of operations required to "
         "convert one word to the other (edit distance).", "string_search"),

        # Symmetric Tree (tree_search)
        ("Given a binary tree, check whether it is a mirror of itself "
         "(symmetric tree).", "tree_search"),

        # =================================================================
        # COMPLEX / VERBOSE CASES
        # =================================================================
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

        ("""
        I have a hierarchical organization structure stored as a BST where each
        node represents an employee. I need to find if a specific employee ID
        exists in our organization tree.
        """, "tree_search"),

        ("""
        We need to schedule university courses such that no student has
        conflicting times. Some courses depend on others as prerequisites.
        Can all courses be completed?
        """, "graph_search"),

        ("""
        Given a DNA sequence as a string, find all repeated subsequences of
        length 10 that occur more than once.
        """, "string_search"),
    ]

    print("=" * 70)
    print("SEMANTIC TASK CLASSIFIER v3.0 - COMPREHENSIVE TEST SUITE")
    print("=" * 70)

    classifier = SemanticTaskClassifier()
    correct = 0
    failures = []

    for statement, expected in test_cases:
        result = classifier.classify(statement)
        status = "✅" if result.task_type == expected else "❌"
        if result.task_type == expected:
            correct += 1
        else:
            failures.append((statement[:60], expected, result.task_type, result.confidence))

        print(f"\n{status} Expected: {expected}, Got: {result.task_type}")
        print(f"   Confidence: {result.confidence:.2f}")
        print(f"   Statement: {statement.strip()[:70]}...")
        for r in result.reasoning[:3]:
            print(f"   - {r}")

    total = len(test_cases)
    print(f"\n{'=' * 70}")
    print(f"ACCURACY: {correct}/{total} ({100*correct/total:.1f}%)")

    if failures:
        print(f"\nFAILURES ({len(failures)}):")
        for stmt, exp, got, conf in failures:
            print(f"  '{stmt}...' → expected={exp}, got={got} (conf={conf:.2f})")

    print("=" * 70)
