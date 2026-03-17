"""
mutation.py — Mutation Operators

Mutation introduces random variation into genomes.
Without mutation, the population would stagnate once diversity is lost.

This module implements several biologically-inspired mutation operators:

  1. Point Mutation     — Replace a random node with a new random subtree
  2. Constant Mutation  — Slightly perturb a constant value (Gaussian noise)
  3. Operator Mutation  — Replace a binary operator with a different one
  4. Subtree Mutation   — Replace a random subtree with a freshly generated one
  5. Hoist Mutation     — Replace a node with one of its own children (simplifies)

Mutation rate is adaptive: increases when diversity drops, decreases when
fitness is improving rapidly.
"""

import ast
import random
import copy
import math
from genome import (
    Genome, random_tree, random_terminal, clone_tree,
    get_all_nodes, tree_depth, tree_size,
    BINARY_OPS, UNARY_FUNCS, MAX_DEPTH, CONST_RANGE
)


# ─── Mutation Configuration ──────────────────────────────────────────────────

# Default probability for each mutation type (sum need not equal 1;
# each is applied independently based on mutation_rate)
MUTATION_WEIGHTS = {
    'subtree':   0.35,   # Most impactful
    'point':     0.25,
    'constant':  0.20,
    'operator':  0.12,
    'hoist':     0.08,
}


# ─── Node Replacement Helpers ─────────────────────────────────────────────────

def _set_child(parent: ast.AST, field: str, index, new_node: ast.expr):
    """
    Replace a child node in the parent's AST.

    Handles both single-node fields and list fields (e.g., args).
    """
    if index is None:
        setattr(parent, field, new_node)
    else:
        getattr(parent, field)[index] = new_node
    ast.fix_missing_locations(parent)


def _get_child(node: ast.AST, field: str, index):
    """Retrieve a child node from the parent's AST."""
    val = getattr(node, field)
    if index is None:
        return val
    return val[index]


# ─── Individual Mutation Operators ────────────────────────────────────────────

def subtree_mutation(genome: Genome) -> Genome:
    """
    Subtree Mutation (most common GP mutation).

    Picks a random node and replaces the entire subtree rooted there
    with a freshly generated random subtree.

    This is equivalent to inserting new genetic material.
    """
    new_tree = clone_tree(genome.tree)
    nodes = get_all_nodes(new_tree)

    if not nodes:
        return genome

    # Filter nodes that have a replaceable parent
    replaceable = [(n, p, f, i) for n, p, f, i in nodes if p is not None]
    if not replaceable:
        # Root node: replace entire tree
        max_depth = max(1, genome.max_depth - 1)
        return Genome(random_tree(max_depth=max_depth), genome.max_depth)

    node, parent, field, index = random.choice(replaceable)

    # Compute remaining depth budget
    current_depth = tree_depth(new_tree)
    remaining = max(1, genome.max_depth - tree_depth(node))

    new_subtree = random_tree(max_depth=remaining)
    _set_child(parent, field, index, new_subtree)

    ast.fix_missing_locations(new_tree)
    return Genome(new_tree, genome.max_depth)


def point_mutation(genome: Genome) -> Genome:
    """
    Point Mutation.

    Replace a single node with a compatible random node.
      - Constant → new constant
      - Variable → constant (or vice versa)
      - BinOp → different BinOp with same children
      - Unary call → different unary function

    This is a 'local' mutation that preserves program structure.
    """
    new_tree = clone_tree(genome.tree)
    nodes = get_all_nodes(new_tree)

    if not nodes:
        return genome

    node, parent, field, index = random.choice(nodes)

    # Mutate based on node type
    if isinstance(node, ast.Constant):
        # Perturb constant with a new random value
        new_val = random.uniform(*CONST_RANGE)
        new_node = ast.Constant(value=round(new_val, 4))
        ast.copy_location(new_node, node)

    elif isinstance(node, ast.Name) and node.id == 'x':
        # Replace variable with a constant
        new_node = ast.Constant(value=round(random.uniform(*CONST_RANGE), 4))
        ast.copy_location(new_node, node)

    elif isinstance(node, ast.BinOp):
        # Swap the operator type
        new_op_type = random.choice([op for op in BINARY_OPS if not isinstance(node.op, op)])
        if not new_op_type:
            return genome
        new_node = ast.BinOp(left=node.left, op=new_op_type(), right=node.right)
        ast.copy_location(new_node, node)

    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        # Swap the function (sin ↔ cos)
        current_func = node.func.attr
        alt_funcs = [f for f in UNARY_FUNCS if f != current_func]
        if not alt_funcs:
            return genome
        new_func_name = random.choice(alt_funcs)
        new_node = ast.Call(
            func=ast.Attribute(
                value=ast.Name(id='math', ctx=ast.Load()),
                attr=new_func_name,
                ctx=ast.Load()
            ),
            args=node.args,
            keywords=[]
        )
        ast.copy_location(new_node, node)

    else:
        return genome  # Node type not handled; skip

    if parent is None:
        # The root node itself
        new_tree = new_node
    else:
        _set_child(parent, field, index, new_node)

    ast.fix_missing_locations(new_tree)
    return Genome(new_tree, genome.max_depth)


def constant_mutation(genome: Genome) -> Genome:
    """
    Constant Perturbation Mutation (Gaussian noise).

    Finds all constants in the tree and adds small Gaussian noise to one.
    This is a fine-grained local search operator that helps tune coefficients
    once the program structure is approximately correct.

    Std deviation scales with the magnitude of the constant.
    """
    new_tree = clone_tree(genome.tree)
    nodes = get_all_nodes(new_tree)

    # Collect only constant nodes
    constants = [(n, p, f, i) for n, p, f, i in nodes if isinstance(n, ast.Constant)]
    if not constants:
        return genome

    node, parent, field, index = random.choice(constants)

    # Gaussian perturbation with magnitude-scaled noise
    original = node.value
    std = max(0.1, abs(original) * 0.3)
    new_val = original + random.gauss(0, std)
    new_val = max(CONST_RANGE[0] * 3, min(CONST_RANGE[1] * 3, new_val))

    new_node = ast.Constant(value=round(new_val, 4))
    ast.copy_location(new_node, node)

    if parent is None:
        new_tree = new_node
    else:
        _set_child(parent, field, index, new_node)

    ast.fix_missing_locations(new_tree)
    return Genome(new_tree, genome.max_depth)


def operator_mutation(genome: Genome) -> Genome:
    """
    Operator Mutation.

    Finds a random binary operator in the tree and replaces it with
    a different binary operator, keeping the same children.

    e.g., (x + 2) → (x * 2)
    """
    new_tree = clone_tree(genome.tree)
    nodes = get_all_nodes(new_tree)

    # Only look at BinOp nodes
    binops = [(n, p, f, i) for n, p, f, i in nodes if isinstance(n, ast.BinOp)]
    if not binops:
        return genome

    node, parent, field, index = random.choice(binops)

    # Choose a different operator
    current_type = type(node.op)
    alternatives = [op for op in BINARY_OPS if op != current_type]
    if not alternatives:
        return genome

    new_op = random.choice(alternatives)()
    new_node = ast.BinOp(left=node.left, op=new_op, right=node.right)
    ast.copy_location(new_node, node)

    if parent is None:
        new_tree = new_node
    else:
        _set_child(parent, field, index, new_node)

    ast.fix_missing_locations(new_tree)
    return Genome(new_tree, genome.max_depth)


def hoist_mutation(genome: Genome) -> Genome:
    """
    Hoist Mutation (simplification operator).

    Selects a random subtree, then 'hoists' one of its children up to
    replace the subtree itself. This shrinks the tree and counteracts bloat.

    Example: ((x + 2) * sin(x)) → (x + 2)    [left child hoisted]
    """
    new_tree = clone_tree(genome.tree)
    nodes = get_all_nodes(new_tree)

    # We need nodes that have at least one child that is also an expression
    candidates = []
    for node, parent, field, index in nodes:
        if parent is None:
            continue
        if isinstance(node, ast.BinOp):
            candidates.append((node, parent, field, index, 'binop'))
        elif isinstance(node, ast.Call) and node.args:
            candidates.append((node, parent, field, index, 'call'))

    if not candidates:
        return genome

    node, parent, field, index, kind = random.choice(candidates)

    # Extract a child to hoist
    if kind == 'binop':
        child = random.choice([node.left, node.right])
    else:
        child = node.args[0]

    # Replace the original node with its child
    _set_child(parent, field, index, child)
    ast.fix_missing_locations(new_tree)
    return Genome(new_tree, genome.max_depth)


# ─── Adaptive Mutation Controller ─────────────────────────────────────────────

class MutationController:
    """
    Adaptive Mutation Rate Controller.

    Monitors population diversity and fitness improvement.
    Increases mutation rate when the population stagnates,
    decreases it when fitness is improving rapidly.

    This prevents premature convergence while still allowing
    exploitation of good solutions.
    """

    def __init__(
        self,
        base_rate: float = 0.3,
        min_rate: float = 0.05,
        max_rate: float = 0.9,
        adapt_window: int = 5,
    ):
        """
        Args:
            base_rate: Starting mutation probability.
            min_rate:  Minimum allowed mutation rate.
            max_rate:  Maximum allowed mutation rate.
            adapt_window: Number of generations to look back for adaptation.
        """
        self.rate = base_rate
        self.base_rate = base_rate
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.adapt_window = adapt_window

        self._fitness_history: list[float] = []

    @property
    def current_rate(self) -> float:
        return self.rate

    def update(self, best_fitness: float, diversity: float):
        """
        Update the mutation rate based on recent evolution progress.

        Args:
            best_fitness: Best fitness seen this generation (lower = better for MSE).
            diversity: A diversity metric (0=fully converged, 1=fully diverse).
        """
        self._fitness_history.append(best_fitness)

        if len(self._fitness_history) < self.adapt_window:
            return  # Not enough history yet

        # Check if fitness has improved over the window
        window = self._fitness_history[-self.adapt_window:]
        improvement = window[0] - window[-1]  # Positive if improving

        # Diversity penalty: if diversity is low, increase mutation
        diversity_factor = 1.0 - diversity  # High when diversity is low

        if improvement > 1e-6:
            # Fitness improving → reduce mutation (exploit)
            self.rate *= 0.95
        else:
            # Stagnation → increase mutation (explore)
            self.rate *= 1.05 + (0.1 * diversity_factor)

        # Clamp to bounds
        self.rate = max(self.min_rate, min(self.max_rate, self.rate))

    def reset(self):
        """Reset to base mutation rate."""
        self.rate = self.base_rate
        self._fitness_history = []

    def __repr__(self) -> str:
        return f"MutationController(rate={self.rate:.3f})"


# ─── Main Mutation Function ───────────────────────────────────────────────────

def mutate(genome: Genome, mutation_rate: float = 0.3) -> Genome:
    """
    Apply one or more random mutation operators to a genome.

    Each operator has a weighted probability of being chosen.
    Multiple mutations can apply in sequence (chained mutations).

    Args:
        genome: The genome to mutate.
        mutation_rate: Probability of applying any mutation at all.

    Returns:
        A new (possibly mutated) Genome. Original is unchanged.
    """
    if random.random() > mutation_rate:
        return Genome(clone_tree(genome.tree), genome.max_depth)

    # Choose mutation type based on weights
    operators = list(MUTATION_WEIGHTS.keys())
    weights = [MUTATION_WEIGHTS[op] for op in operators]

    mutation_type = random.choices(operators, weights=weights, k=1)[0]

    mutation_funcs = {
        'subtree':  subtree_mutation,
        'point':    point_mutation,
        'constant': constant_mutation,
        'operator': operator_mutation,
        'hoist':    hoist_mutation,
    }

    mutated = mutation_funcs[mutation_type](genome)
    mutated.fitness = None  # Invalidate cached fitness

    # Depth enforcement: if bloated, apply hoist mutation to shrink
    if mutated.depth() > mutated.max_depth:
        mutated = hoist_mutation(mutated)
        mutated.fitness = None

    return mutated
