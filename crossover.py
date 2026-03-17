"""
crossover.py — Crossover (Recombination) Operators

Crossover combines genetic material from two parent programs to produce
offspring that inherit traits from both. This is the primary mechanism for
combining good partial solutions discovered separately in the population.

This module implements:
  1. Subtree Crossover  — Standard GP crossover: swap random subtrees between parents
  2. One-Point Crossover — Structural crossover that respects tree shape
  3. Uniform Crossover  — Node-level mixing of two trees

The most important operator is Subtree Crossover, which is the standard
in genetic programming literature (Koza, 1992).
"""

import ast
import random
import copy
from typing import Tuple, Optional

from genome import (
    Genome, clone_tree, get_all_nodes,
    tree_depth, tree_size, MAX_DEPTH
)


# ─── Helper Functions ─────────────────────────────────────────────────────────

def _replace_node(tree: ast.expr, parent, field: str, index, new_subtree: ast.expr) -> ast.expr:
    """
    Replace a node in the tree with a new subtree.
    Returns the (possibly new) root of the tree.
    """
    if parent is None:
        # The selected node IS the root; replace entire tree
        ast.fix_missing_locations(new_subtree)
        return new_subtree
    else:
        if index is None:
            setattr(parent, field, new_subtree)
        else:
            getattr(parent, field)[index] = new_subtree
        ast.fix_missing_locations(parent)
        return tree


def _get_subtree(node, field, index):
    """Retrieve a subtree by parent reference."""
    val = getattr(node, field)
    if index is None:
        return val
    return val[index]


# ─── Subtree Crossover ────────────────────────────────────────────────────────

def subtree_crossover(
    parent1: Genome,
    parent2: Genome,
    max_depth: int = MAX_DEPTH,
) -> Tuple[Genome, Genome]:
    """
    Standard Subtree Crossover (Koza-style GP crossover).

    Algorithm:
      1. Select a random crossover point in parent1 (a subtree S1)
      2. Select a random crossover point in parent2 (a subtree S2)
      3. Child1 = parent1 with S1 replaced by S2
      4. Child2 = parent2 with S2 replaced by S1

    This operation combines partial solutions from two parents.
    Good subexpressions discovered in separate lineages can merge here.

    Args:
        parent1, parent2: Two parent genomes.
        max_depth: Maximum allowed depth (bloat control).

    Returns:
        Two child genomes (offspring).
    """
    # Deep copy to avoid mutating parents
    tree1 = clone_tree(parent1.tree)
    tree2 = clone_tree(parent2.tree)

    # Get all selectable nodes (must have parents for replacement)
    nodes1 = [(n, p, f, i) for n, p, f, i in get_all_nodes(tree1) if p is not None]
    nodes2 = [(n, p, f, i) for n, p, f, i in get_all_nodes(tree2) if p is not None]

    # If either tree has no selectable internal nodes, return clones
    if not nodes1 or not nodes2:
        return (
            Genome(clone_tree(parent1.tree), max_depth),
            Genome(clone_tree(parent2.tree), max_depth)
        )

    # Select crossover points
    node1, parent_1, field1, index1 = random.choice(nodes1)
    node2, parent_2, field2, index2 = random.choice(nodes2)

    # Extract the subtrees to swap
    subtree1 = clone_tree(node1)
    subtree2 = clone_tree(node2)

    # Perform the swap
    child_tree1 = _replace_node(tree1, parent_1, field1, index1, subtree2)
    child_tree2 = _replace_node(tree2, parent_2, field2, index2, subtree1)

    ast.fix_missing_locations(child_tree1)
    ast.fix_missing_locations(child_tree2)

    child1 = Genome(child_tree1, max_depth)
    child2 = Genome(child_tree2, max_depth)

    # Bloat control: if depth exceeded, fall back to smaller parent subtree
    child1 = _enforce_depth(child1, parent1, max_depth)
    child2 = _enforce_depth(child2, parent2, max_depth)

    return child1, child2


def _enforce_depth(child: Genome, fallback_parent: Genome, max_depth: int) -> Genome:
    """
    If the child exceeds max depth, return a copy of the fallback parent.
    This is a simple but effective bloat control mechanism.
    """
    if child.depth() > max_depth:
        return Genome(clone_tree(fallback_parent.tree), max_depth)
    return child


# ─── One-Point Crossover ──────────────────────────────────────────────────────

def one_point_crossover(
    parent1: Genome,
    parent2: Genome,
    max_depth: int = MAX_DEPTH,
) -> Tuple[Genome, Genome]:
    """
    One-Point Crossover (structure-respecting variant).

    Finds all pairs of structurally compatible nodes between the two trees
    and performs a swap at one such pair.

    Two nodes are 'compatible' if they have the same type:
      - Both constants
      - Both variables
      - Both BinOps (with same operator type)
      - Both unary calls

    This preserves more structural integrity than random subtree crossover.

    Args:
        parent1, parent2: Two parent genomes.
        max_depth: Maximum allowed depth.

    Returns:
        Two child genomes.
    """
    tree1 = clone_tree(parent1.tree)
    tree2 = clone_tree(parent2.tree)

    nodes1 = [(n, p, f, i) for n, p, f, i in get_all_nodes(tree1) if p is not None]
    nodes2 = [(n, p, f, i) for n, p, f, i in get_all_nodes(tree2) if p is not None]

    # Find compatible node pairs
    compatible_pairs = []
    for n1, p1, f1, i1 in nodes1:
        for n2, p2, f2, i2 in nodes2:
            if type(n1) == type(n2):
                compatible_pairs.append((n1, p1, f1, i1, n2, p2, f2, i2))

    if not compatible_pairs:
        # Fall back to subtree crossover if no compatible pairs
        return subtree_crossover(parent1, parent2, max_depth)

    n1, p1, f1, i1, n2, p2, f2, i2 = random.choice(compatible_pairs)

    # Swap the subtrees
    s1 = clone_tree(n1)
    s2 = clone_tree(n2)

    child_tree1 = _replace_node(tree1, p1, f1, i1, s2)
    child_tree2 = _replace_node(tree2, p2, f2, i2, s1)

    ast.fix_missing_locations(child_tree1)
    ast.fix_missing_locations(child_tree2)

    child1 = _enforce_depth(Genome(child_tree1, max_depth), parent1, max_depth)
    child2 = _enforce_depth(Genome(child_tree2, max_depth), parent2, max_depth)

    return child1, child2


# ─── Uniform Crossover ────────────────────────────────────────────────────────

def _zip_trees(tree1: ast.expr, tree2: ast.expr, swap_prob: float = 0.5) -> ast.expr:
    """
    Recursively mix two trees at each node with probability swap_prob.
    Returns a new tree that is a blend of both parents.
    """
    # At leaf nodes, randomly choose one parent's value
    if isinstance(tree1, (ast.Constant, ast.Name)):
        return clone_tree(tree1 if random.random() > swap_prob else tree2)

    if type(tree1) != type(tree2):
        # Incompatible node types — pick one parent's node
        return clone_tree(tree1 if random.random() > swap_prob else tree2)

    if isinstance(tree1, ast.BinOp) and isinstance(tree2, ast.BinOp):
        # Mix children recursively
        new_left = _zip_trees(tree1.left, tree2.left, swap_prob)
        new_right = _zip_trees(tree1.right, tree2.right, swap_prob)
        # Choose operator from one parent
        op = clone_tree(tree1.op) if random.random() > swap_prob else clone_tree(tree2.op)
        result = ast.BinOp(left=new_left, op=op, right=new_right)
        ast.fix_missing_locations(result)
        return result

    if isinstance(tree1, ast.Call) and isinstance(tree2, ast.Call):
        # Mix the arguments
        if tree1.args and tree2.args:
            new_arg = _zip_trees(tree1.args[0], tree2.args[0], swap_prob)
            # Choose function from one parent
            func = clone_tree(tree1.func if random.random() > swap_prob else tree2.func)
            result = ast.Call(func=func, args=[new_arg], keywords=[])
            ast.fix_missing_locations(result)
            return result

    # Fallback: return one parent's node
    return clone_tree(tree1 if random.random() > swap_prob else tree2)


def uniform_crossover(
    parent1: Genome,
    parent2: Genome,
    max_depth: int = MAX_DEPTH,
    swap_prob: float = 0.5,
) -> Tuple[Genome, Genome]:
    """
    Uniform Crossover.

    At each node in the tree, independently decide (with probability swap_prob)
    whether to take the node from parent1 or parent2.

    This creates highly mixed offspring and is useful for maintaining diversity.

    Args:
        parent1, parent2: Two parent genomes.
        max_depth: Maximum allowed depth.
        swap_prob: Probability of taking from parent2 at each node.

    Returns:
        Two child genomes.
    """
    tree1 = clone_tree(parent1.tree)
    tree2 = clone_tree(parent2.tree)

    # Create two children with complementary swap probabilities
    child_tree1 = _zip_trees(tree1, tree2, swap_prob)
    child_tree2 = _zip_trees(tree1, tree2, 1.0 - swap_prob)

    ast.fix_missing_locations(child_tree1)
    ast.fix_missing_locations(child_tree2)

    child1 = _enforce_depth(Genome(child_tree1, max_depth), parent1, max_depth)
    child2 = _enforce_depth(Genome(child_tree2, max_depth), parent2, max_depth)

    return child1, child2


# ─── Main Crossover Dispatcher ────────────────────────────────────────────────

def crossover(
    parent1: Genome,
    parent2: Genome,
    max_depth: int = MAX_DEPTH,
    crossover_rate: float = 0.8,
) -> Tuple[Genome, Genome]:
    """
    Apply crossover to two parents, returning two offspring.

    With probability (1 - crossover_rate), return clones of the parents.
    Otherwise, apply one of the crossover operators (mostly subtree crossover).

    Args:
        parent1, parent2: Two parent genomes.
        max_depth: Depth limit for offspring.
        crossover_rate: Probability of actually doing crossover.

    Returns:
        Two child genomes.
    """
    if random.random() > crossover_rate:
        # No crossover: return clones
        return (
            Genome(clone_tree(parent1.tree), max_depth),
            Genome(clone_tree(parent2.tree), max_depth)
        )

    # Weighted selection of crossover operator
    operator_weights = [0.70, 0.20, 0.10]
    operators = [subtree_crossover, one_point_crossover, uniform_crossover]
    chosen_op = random.choices(operators, weights=operator_weights, k=1)[0]

    child1, child2 = chosen_op(parent1, parent2, max_depth)

    # Invalidate cached fitness for offspring
    child1.fitness = None
    child2.fitness = None

    return child1, child2
