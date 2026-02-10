"""
String Search Algorithm Implementations
=======================================

This module provides pure Python implementations of string searching algorithms.
Each algorithm is implemented with careful attention to correctness and includes
detailed documentation about time and space complexity.

Algorithm Catalog:
- Naive String Search: O(nm), works on any text/pattern
- Trie Search: O(m) per query after O(Σ|patterns|) preprocessing

Research Notes:
- Naive search is always valid but may be slow for large texts
- Trie search excels when multiple patterns need to be searched
  or when prefix queries are common
- Correctness constraints are strictly enforced

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Dict, Optional, Tuple, Set, Union
from collections import defaultdict


class TrieNode:
    """
    A node in the Trie data structure.

    Each node stores:
    - children: mapping from character to child node
    - is_end_of_word: whether this node marks the end of a word
    - word: the complete word if this is an end node

    Theoretical Properties:
    - Space per node: O(|alphabet|) or O(1) with hash map
    - Lookup per character: O(1) with hash map
    """

    def __init__(self):
        """Initialize an empty trie node."""
        self.children: Dict[str, 'TrieNode'] = {}
        self.is_end_of_word: bool = False
        self.word: Optional[str] = None
        self.count: int = 0  # Number of words passing through this node


class Trie:
    """
    Trie (Prefix Tree) data structure for efficient string operations.

    A trie is a tree-like data structure that stores strings efficiently
    for operations involving prefixes. Each path from root to a node
    represents a prefix of some stored string.

    Time Complexity:
    - Insert: O(m) where m is string length
    - Search: O(m) where m is string length
    - Prefix Search: O(p + k) where p is prefix length, k is number of matches

    Space Complexity: O(ALPHABET_SIZE * m * n) worst case
                      where n is number of strings, m is average length

    Use Cases:
    - Autocomplete systems
    - Spell checkers
    - IP routing tables
    - Multiple pattern matching
    """

    def __init__(self):
        """Initialize an empty trie."""
        self.root = TrieNode()
        self.size = 0  # Number of words stored

    def insert(self, word: str) -> None:
        """
        Insert a word into the trie.

        Args:
            word: String to insert.

        Time: O(m) where m is length of word.
        """
        node = self.root
        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
            node.count += 1
        node.is_end_of_word = True
        node.word = word
        self.size += 1

    def search(self, word: str) -> bool:
        """
        Check if exact word exists in trie.

        Args:
            word: String to search for.

        Returns:
            True if word exists, False otherwise.

        Time: O(m) where m is length of word.
        """
        node = self._find_node(word)
        return node is not None and node.is_end_of_word

    def starts_with(self, prefix: str) -> bool:
        """
        Check if any word starts with the given prefix.

        Args:
            prefix: Prefix to search for.

        Returns:
            True if any word starts with prefix, False otherwise.

        Time: O(p) where p is length of prefix.
        """
        return self._find_node(prefix) is not None

    def get_words_with_prefix(self, prefix: str) -> List[str]:
        """
        Get all words starting with the given prefix.

        Args:
            prefix: Prefix to search for.

        Returns:
            List of words starting with prefix.

        Time: O(p + k) where p is prefix length, k is number of matches.
        """
        node = self._find_node(prefix)
        if node is None:
            return []

        results = []
        self._collect_words(node, results)
        return results

    def _find_node(self, prefix: str) -> Optional[TrieNode]:
        """
        Find the node corresponding to the given prefix.

        Args:
            prefix: Prefix to find.

        Returns:
            TrieNode if prefix exists, None otherwise.
        """
        node = self.root
        for char in prefix:
            if char not in node.children:
                return None
            node = node.children[char]
        return node

    def _collect_words(self, node: TrieNode, results: List[str]) -> None:
        """
        Recursively collect all words from a node.

        Args:
            node: Starting node.
            results: List to append words to.
        """
        if node.is_end_of_word:
            results.append(node.word)
        for child in node.children.values():
            self._collect_words(child, results)


def naive_string_search(text: str, pattern: str) -> List[int]:
    """
    Naive String Search - Brute force pattern matching.

    Algorithm Overview:
    Slides the pattern over the text one character at a time,
    checking for a match at each position.

    Time Complexity:
    - Best: O(n) - pattern not found, first mismatch quick
    - Average: O(n * m) for random text
    - Worst: O(n * m) - e.g., text="aaaa", pattern="aab"

    Space Complexity: O(1) auxiliary

    Preconditions: None (works on any text and pattern)

    Optimal Use Cases:
    - Short patterns
    - Single searches
    - When preprocessing overhead isn't justified

    Theoretical Properties:
    - Simple to implement
    - No preprocessing required
    - Good for small inputs

    Args:
        text: The text to search in.
        pattern: The pattern to search for.

    Returns:
        List of starting indices where pattern occurs.

    Example:
        >>> naive_string_search("abcabcabc", "abc")
        [0, 3, 6]
        >>> naive_string_search("hello world", "xyz")
        []
    """
    if not pattern or not text:
        return []

    n, m = len(text), len(pattern)
    if m > n:
        return []

    occurrences = []

    for i in range(n - m + 1):
        match = True
        for j in range(m):
            if text[i + j] != pattern[j]:
                match = False
                break
        if match:
            occurrences.append(i)

    return occurrences


def trie_search(
    text: str,
    patterns: List[str],
    prefix_mode: bool = False
) -> Dict[str, List[int]]:
    """
    Trie-based Search - Efficient for multiple pattern matching.

    Algorithm Overview:
    Builds a trie from the patterns, then scans the text to find
    matches. Especially efficient for multiple patterns or prefix queries.

    Time Complexity:
    - Build Trie: O(Σ|patterns|)
    - Search: O(n * max_pattern_length) worst case
    - With prefix mode: O(n * max_pattern_length)

    Space Complexity: O(Σ|patterns| * alphabet_size)

    Preconditions (STRICT):
    - Must have multiple patterns OR prefix queries
    - For single exact pattern, naive search is more efficient

    Optimal Use Cases:
    - Multiple pattern matching
    - Prefix-based searches (autocomplete)
    - Dictionary lookups
    - When patterns are reused across searches

    Args:
        text: The text to search in.
        patterns: List of patterns to search for.
        prefix_mode: If True, match pattern prefixes.

    Returns:
        Dictionary mapping each pattern to list of occurrence indices.

    Example:
        >>> trie_search("abcabcabc", ["abc", "cab"])
        {'abc': [0, 3, 6], 'cab': [2, 5]}
    """
    if not patterns or not text:
        return {p: [] for p in patterns}

    # Build trie from patterns
    trie = Trie()
    for pattern in patterns:
        if pattern:  # Skip empty patterns
            trie.insert(pattern)

    results = {p: [] for p in patterns}
    n = len(text)

    # Scan text for matches
    for i in range(n):
        node = trie.root
        j = i

        while j < n and text[j] in node.children:
            node = node.children[text[j]]
            j += 1

            if node.is_end_of_word:
                # Found a complete pattern match
                results[node.word].append(i)

            if prefix_mode and node.count > 0:
                # In prefix mode, check for prefix matches
                for pattern in patterns:
                    if (pattern.startswith(text[i:j]) or
                        text[i:j].startswith(pattern)):
                        if i not in results[pattern]:
                            results[pattern].append(i)

    return results


def kmp_search(text: str, pattern: str) -> List[int]:
    """
    Knuth-Morris-Pratt String Search (KMP).

    Algorithm Overview:
    Uses a failure function to skip unnecessary comparisons by
    leveraging information about previously matched characters.

    Time Complexity:
    - Preprocessing: O(m)
    - Search: O(n)
    - Total: O(n + m)

    Space Complexity: O(m) for failure function

    Optimal Use Cases:
    - Long patterns with repetitive structure
    - When multiple searches with same pattern
    - Real-time string matching

    Note: Included as extension point but not in primary recommendations.

    Args:
        text: The text to search in.
        pattern: The pattern to search for.

    Returns:
        List of starting indices where pattern occurs.
    """
    if not pattern or not text:
        return []

    n, m = len(text), len(pattern)
    if m > n:
        return []

    # Build failure function
    failure = [0] * m
    j = 0
    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            j = failure[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        failure[i] = j

    # Search
    occurrences = []
    j = 0
    for i in range(n):
        while j > 0 and text[i] != pattern[j]:
            j = failure[j - 1]
        if text[i] == pattern[j]:
            j += 1
        if j == m:
            occurrences.append(i - m + 1)
            j = failure[j - 1]

    return occurrences


# Algorithm registry
STRING_SEARCH_ALGORITHMS = {
    'naive_string_search': naive_string_search,
    'trie_search': trie_search,
}

# Extended algorithms (not in primary recommendations)
EXTENDED_ALGORITHMS = {
    'kmp_search': kmp_search,
}

# Algorithm properties for theoretical analysis
ALGORITHM_PROPERTIES = {
    'naive_string_search': {
        'name': 'Naive String Search',
        'time_best': 'O(n)',
        'time_average': 'O(nm)',
        'time_worst': 'O(nm)',
        'space': 'O(1)',
        'stable': True,
        'online': True,
        'preprocessing': False,
        'description': 'Brute force pattern matching by sliding window.',
    },
    'trie_search': {
        'name': 'Trie Search',
        'time_best': 'O(m)',
        'time_average': 'O(m)',
        'time_worst': 'O(m)',
        'space': 'O(Σ|patterns|)',
        'stable': True,
        'online': False,
        'preprocessing': True,
        'description': 'Prefix tree for efficient multiple pattern matching.',
    },
}
