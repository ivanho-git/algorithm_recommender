"""
Tree Search Algorithm Implementations
=====================================

This module provides pure Python implementations of tree-based searching
algorithms. Each algorithm is implemented with careful attention to
correctness and includes detailed documentation about complexity.

Algorithm Catalog:
- BST Search: O(h) where h is tree height, works on any BST
- Balanced Tree Search: O(log n) guaranteed, requires balanced tree

Data Structures:
- TreeNode: Basic binary tree node
- BST: Binary Search Tree implementation
- AVLTree: Self-balancing AVL tree implementation

Research Notes:
- BST search degrades to O(n) on skewed trees
- Balanced trees guarantee O(log n) but have insertion overhead
- Correctness constraints enforce balance requirements

Author: Algorithm Recommender Research Team
Version: 1.0.0
"""

from typing import List, Dict, Optional, Any, Tuple, Union
from collections import deque


class TreeNode:
    """
    A node in a binary tree.

    Attributes:
        key: The key/value stored in this node.
        left: Left child node (keys < this.key).
        right: Right child node (keys > this.key).
        height: Height of subtree rooted at this node (for AVL).
        parent: Parent node reference (optional).

    Theoretical Properties:
    - Each node stores one key
    - Left subtree contains smaller keys
    - Right subtree contains larger keys (BST property)
    """

    def __init__(self, key: Any):
        """Initialize a tree node with given key."""
        self.key = key
        self.left: Optional['TreeNode'] = None
        self.right: Optional['TreeNode'] = None
        self.height: int = 1  # For AVL balance
        self.parent: Optional['TreeNode'] = None

    def __repr__(self) -> str:
        return f"TreeNode({self.key})"


class BST:
    """
    Binary Search Tree implementation.

    A binary search tree maintains the BST property:
    - All keys in left subtree < node.key
    - All keys in right subtree > node.key

    Time Complexity:
    - Search: O(h) where h is height
    - Insert: O(h)
    - Delete: O(h)
    - Height h can be O(n) for skewed trees

    Space Complexity: O(n) for n nodes

    Use Cases:
    - Dynamic sorted data
    - Range queries
    - In-order traversal gives sorted sequence

    Warning:
    - Without balancing, performance degrades on sorted input
    - Use AVL/Red-Black trees for guaranteed performance
    """

    def __init__(self):
        """Initialize an empty BST."""
        self.root: Optional[TreeNode] = None
        self.size: int = 0

    def insert(self, key: Any) -> TreeNode:
        """
        Insert a key into the BST.

        Args:
            key: Key to insert.

        Returns:
            The inserted TreeNode.

        Time: O(h) where h is tree height.
        """
        new_node = TreeNode(key)

        if self.root is None:
            self.root = new_node
            self.size = 1
            return new_node

        current = self.root
        while True:
            if key < current.key:
                if current.left is None:
                    current.left = new_node
                    new_node.parent = current
                    break
                current = current.left
            else:
                if current.right is None:
                    current.right = new_node
                    new_node.parent = current
                    break
                current = current.right

        self.size += 1
        return new_node

    def search(self, key: Any) -> Optional[TreeNode]:
        """
        Search for a key in the BST.

        Args:
            key: Key to search for.

        Returns:
            TreeNode if found, None otherwise.

        Time: O(h) where h is tree height.
        """
        current = self.root
        while current is not None:
            if key == current.key:
                return current
            elif key < current.key:
                current = current.left
            else:
                current = current.right
        return None

    def contains(self, key: Any) -> bool:
        """Check if key exists in tree."""
        return self.search(key) is not None

    def get_height(self) -> int:
        """
        Compute the height of the tree.

        Returns:
            Height (0 for empty tree, 1 for single node).
        """
        return self._node_height(self.root)

    def _node_height(self, node: Optional[TreeNode]) -> int:
        """Compute height of subtree rooted at node."""
        if node is None:
            return 0
        return 1 + max(
            self._node_height(node.left),
            self._node_height(node.right)
        )

    def get_balance_factor(self) -> float:
        """
        Compute the balance factor of the tree.

        Balance factor = |left_height - right_height| / height

        Returns:
            Balance factor in [0, 1], where 0 is perfectly balanced.
        """
        if self.root is None:
            return 0.0

        left_h = self._node_height(self.root.left)
        right_h = self._node_height(self.root.right)
        height = self.get_height()

        if height == 0:
            return 0.0

        return abs(left_h - right_h) / height

    def inorder(self) -> List[Any]:
        """Return keys in sorted order."""
        result = []
        self._inorder_helper(self.root, result)
        return result

    def _inorder_helper(self, node: Optional[TreeNode], result: List[Any]):
        if node:
            self._inorder_helper(node.left, result)
            result.append(node.key)
            self._inorder_helper(node.right, result)

    def from_list(self, keys: List[Any]) -> 'BST':
        """Build BST from list of keys."""
        for key in keys:
            self.insert(key)
        return self


class AVLTree:
    """
    Self-balancing AVL Tree implementation.

    AVL trees maintain the AVL property:
    - For every node, |height(left) - height(right)| <= 1
    - Guaranteed O(log n) height

    Time Complexity:
    - Search: O(log n) guaranteed
    - Insert: O(log n) with rotations
    - Delete: O(log n) with rotations

    Space Complexity: O(n) for n nodes

    Use Cases:
    - When guaranteed O(log n) operations are required
    - Frequent lookups with occasional insertions
    - Database indexing

    Trade-offs:
    - More complex than BST
    - Extra storage for height
    - Rotations on insert/delete
    """

    def __init__(self):
        """Initialize an empty AVL tree."""
        self.root: Optional[TreeNode] = None
        self.size: int = 0

    def _height(self, node: Optional[TreeNode]) -> int:
        """Get height of node (0 for None)."""
        return node.height if node else 0

    def _update_height(self, node: TreeNode) -> None:
        """Update height based on children."""
        node.height = 1 + max(
            self._height(node.left),
            self._height(node.right)
        )

    def _balance_factor(self, node: Optional[TreeNode]) -> int:
        """Get balance factor of node."""
        if node is None:
            return 0
        return self._height(node.left) - self._height(node.right)

    def _rotate_right(self, y: TreeNode) -> TreeNode:
        """Perform right rotation."""
        x = y.left
        T2 = x.right

        x.right = y
        y.left = T2

        self._update_height(y)
        self._update_height(x)

        return x

    def _rotate_left(self, x: TreeNode) -> TreeNode:
        """Perform left rotation."""
        y = x.right
        T2 = y.left

        y.left = x
        x.right = T2

        self._update_height(x)
        self._update_height(y)

        return y

    def insert(self, key: Any) -> None:
        """
        Insert a key maintaining AVL balance.

        Args:
            key: Key to insert.

        Time: O(log n).
        """
        self.root = self._insert_helper(self.root, key)
        self.size += 1

    def _insert_helper(self, node: Optional[TreeNode], key: Any) -> TreeNode:
        """Recursive insert with rebalancing."""
        if node is None:
            return TreeNode(key)

        if key < node.key:
            node.left = self._insert_helper(node.left, key)
        else:
            node.right = self._insert_helper(node.right, key)

        self._update_height(node)

        balance = self._balance_factor(node)

        # Left Left Case
        if balance > 1 and key < node.left.key:
            return self._rotate_right(node)

        # Right Right Case
        if balance < -1 and key > node.right.key:
            return self._rotate_left(node)

        # Left Right Case
        if balance > 1 and key > node.left.key:
            node.left = self._rotate_left(node.left)
            return self._rotate_right(node)

        # Right Left Case
        if balance < -1 and key < node.right.key:
            node.right = self._rotate_right(node.right)
            return self._rotate_left(node)

        return node

    def search(self, key: Any) -> Optional[TreeNode]:
        """
        Search for a key in the AVL tree.

        Args:
            key: Key to search for.

        Returns:
            TreeNode if found, None otherwise.

        Time: O(log n) guaranteed.
        """
        current = self.root
        while current is not None:
            if key == current.key:
                return current
            elif key < current.key:
                current = current.left
            else:
                current = current.right
        return None

    def contains(self, key: Any) -> bool:
        """Check if key exists in tree."""
        return self.search(key) is not None

    def get_height(self) -> int:
        """Get tree height."""
        return self._height(self.root)

    def get_balance_factor(self) -> float:
        """
        Get overall balance factor.

        For AVL trees, this should always be close to 0.
        """
        if self.root is None:
            return 0.0

        # Check max imbalance across all nodes
        max_imbalance = self._max_imbalance(self.root)
        height = self.get_height()
        return max_imbalance / height if height > 0 else 0.0

    def _max_imbalance(self, node: Optional[TreeNode]) -> float:
        """Find maximum imbalance in subtree."""
        if node is None:
            return 0

        imbalance = abs(self._balance_factor(node))
        left_max = self._max_imbalance(node.left)
        right_max = self._max_imbalance(node.right)

        return max(imbalance, left_max, right_max)

    def from_list(self, keys: List[Any]) -> 'AVLTree':
        """Build AVL tree from list of keys."""
        for key in keys:
            self.insert(key)
        return self


def bst_search(tree: Union[BST, 'TreeNode', Dict], key: Any) -> Tuple[bool, int]:
    """
    Binary Search Tree search.

    Algorithm Overview:
    Starting from root, compare key with current node.
    Go left if key < node, right if key > node.
    Stop when key found or leaf reached.

    Time Complexity:
    - Best: O(1) - key at root
    - Average: O(log n) for balanced tree
    - Worst: O(n) - skewed tree

    Space Complexity: O(1) iterative

    Preconditions: Input must be a valid BST

    Args:
        tree: BST instance, root TreeNode, or dict representation.
        key: Key to search for.

    Returns:
        Tuple of (found: bool, comparisons: int).

    Example:
        >>> bst = BST()
        >>> bst.from_list([5, 3, 7, 1, 9])
        >>> bst_search(bst, 7)
        (True, 2)
    """
    comparisons = 0

    # Handle different input types
    if isinstance(tree, BST):
        current = tree.root
    elif isinstance(tree, AVLTree):
        current = tree.root
    elif isinstance(tree, TreeNode):
        current = tree
    elif isinstance(tree, dict):
        # Reconstruct from dict representation
        bst = _dict_to_bst(tree)
        current = bst.root
    else:
        raise ValueError(f"Unsupported tree type: {type(tree)}")

    while current is not None:
        comparisons += 1
        if key == current.key:
            return True, comparisons
        elif key < current.key:
            current = current.left
        else:
            current = current.right

    return False, comparisons


def balanced_tree_search(tree: Union[AVLTree, BST, Dict], key: Any) -> Tuple[bool, int]:
    """
    Balanced Tree search (AVL/Red-Black).

    Algorithm Overview:
    Same as BST search, but guaranteed O(log n) due to tree balance.

    Time Complexity:
    - Best: O(1) - key at root
    - Average: O(log n)
    - Worst: O(log n) - guaranteed by balance

    Space Complexity: O(1) iterative

    Preconditions (STRICT):
    - Tree must be balanced (balance_factor < threshold)
    - Violating this loses O(log n) guarantee

    Args:
        tree: AVLTree, balanced BST, or dict representation.
        key: Key to search for.

    Returns:
        Tuple of (found: bool, comparisons: int).

    Example:
        >>> avl = AVLTree()
        >>> avl.from_list([5, 3, 7, 1, 9])
        >>> balanced_tree_search(avl, 7)
        (True, 2)
    """
    # Same implementation as BST search
    # The difference is in the precondition (balance requirement)
    return bst_search(tree, key)


def _dict_to_bst(d: Dict) -> BST:
    """
    Convert dictionary representation to BST.

    Expected format:
    {
        'keys': [list of keys],
        'structure': 'bst' or 'avl',
    }
    """
    bst = BST()
    if 'keys' in d:
        for key in d['keys']:
            bst.insert(key)
    return bst


def _dict_to_avl(d: Dict) -> AVLTree:
    """Convert dictionary representation to AVL tree."""
    avl = AVLTree()
    if 'keys' in d:
        for key in d['keys']:
            avl.insert(key)
    return avl


# Algorithm registry
TREE_SEARCH_ALGORITHMS = {
    'bst_search': bst_search,
    'balanced_tree_search': balanced_tree_search,
}

# Algorithm properties for theoretical analysis
ALGORITHM_PROPERTIES = {
    'bst_search': {
        'name': 'BST Search',
        'time_best': 'O(1)',
        'time_average': 'O(log n)',
        'time_worst': 'O(n)',
        'space': 'O(1)',
        'balanced_required': False,
        'description': 'Standard binary search tree lookup.',
    },
    'balanced_tree_search': {
        'name': 'Balanced Tree Search',
        'time_best': 'O(1)',
        'time_average': 'O(log n)',
        'time_worst': 'O(log n)',
        'space': 'O(1)',
        'balanced_required': True,
        'description': 'AVL/Red-Black tree search with guaranteed logarithmic time.',
    },
}
