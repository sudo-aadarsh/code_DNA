"""
genome.py — Program DNA Representation

In genetic programming, each individual is a program.
Here, programs are represented as Python AST (Abstract Syntax Trees),
which allows structured mutation and crossover at the node level.

Each genome encodes a function:
    def program(x):
        return <expression>

where <expression> is built from: +, -, *, /, sin, cos, constants, and variable x.
"""

import ast
import random
import copy
import math
from typing import Optional


# ─── Primitive sets ──────────────────────────────────────────────────────────

# Binary operators supported in evolution
BINARY_OPS = [ast.Add, ast.Sub, ast.Mult, ast.Div]

# Unary math functions (called as func(x))
UNARY_FUNCS = ["sin", "cos"]

# Constant range for random terminal generation
CONST_RANGE = (-5.0, 5.0)

# Maximum tree depth allowed (bloat control)
MAX_DEPTH = 6


# ─── AST Node Builders ────────────────────────────────────────────────────────

def make_constant(value: float) -> ast.Constant:
    """Create an AST constant node."""
    return ast.Constant(value=round(value, 4))


def make_variable() -> ast.Name:
    """Create an AST variable node representing 'x'."""
    return ast.Name(id='x', ctx=ast.Load())


def make_binop(left: ast.expr, op_type, right: ast.expr) -> ast.BinOp:
    """Create an AST binary operation node."""
    return ast.BinOp(left=left, op=op_type(), right=right)


def make_unary_func(func_name: str, arg: ast.expr) -> ast.Call:
    """Create an AST function call node (e.g., sin(x))."""
    return ast.Call(
        func=ast.Attribute(
            value=ast.Name(id='math', ctx=ast.Load()),
            attr=func_name,
            ctx=ast.Load()
        ),
        args=[arg],
        keywords=[]
    )


# ─── Random Tree Generation ───────────────────────────────────────────────────

def random_terminal() -> ast.expr:
    """Generate a random terminal node: either a constant or variable x."""
    if random.random() < 0.5:
        value = random.uniform(*CONST_RANGE)
        return make_constant(value)
    else:
        return make_variable()


def random_tree(depth: int = 0, max_depth: int = MAX_DEPTH) -> ast.expr:
    """
    Recursively build a random expression tree using the 'grow' method.

    At each node, we decide:
      - If at max depth: use a terminal (leaf)
      - Otherwise: randomly choose an operator or terminal

    Args:
        depth: Current depth in the tree
        max_depth: Maximum allowed depth

    Returns:
        An AST expression node
    """
    # Force terminal at max depth to prevent unbounded growth
    if depth >= max_depth:
        return random_terminal()

    # Probability of choosing an operator decreases with depth
    prob_operator = max(0.1, 1.0 - (depth / max_depth))

    if random.random() < prob_operator:
        # Choose between binary op or unary function
        if random.random() < 0.7:  # 70% binary, 30% unary
            op_type = random.choice(BINARY_OPS)
            left = random_tree(depth + 1, max_depth)
            right = random_tree(depth + 1, max_depth)
            return make_binop(left, op_type, right)
        else:
            func_name = random.choice(UNARY_FUNCS)
            arg = random_tree(depth + 1, max_depth)
            return make_unary_func(func_name, arg)
    else:
        return random_terminal()


# ─── Tree Utilities ───────────────────────────────────────────────────────────

def get_all_nodes(tree: ast.expr) -> list:
    """
    Collect all expression sub-nodes from the AST tree.
    Used for selecting crossover or mutation points.

    Returns a list of (node, parent, field, index) tuples.
    """
    nodes = []

    def _visit(node, parent=None, field=None, index=None):
        if isinstance(node, (ast.BinOp, ast.Call, ast.Constant, ast.Name)):
            nodes.append((node, parent, field, index))

        for child_field, child_value in ast.iter_fields(node):
            if isinstance(child_value, ast.AST):
                _visit(child_value, node, child_field, None)
            elif isinstance(child_value, list):
                for i, item in enumerate(child_value):
                    if isinstance(item, ast.AST):
                        _visit(item, node, child_field, i)

    _visit(tree)
    return nodes


def tree_depth(node: ast.expr) -> int:
    """Compute the maximum depth of an AST expression tree."""
    if isinstance(node, (ast.Constant, ast.Name)):
        return 0

    max_child_depth = 0
    for _, child in ast.iter_fields(node):
        if isinstance(child, ast.AST):
            max_child_depth = max(max_child_depth, tree_depth(child))
        elif isinstance(child, list):
            for item in child:
                if isinstance(item, ast.AST):
                    max_child_depth = max(max_child_depth, tree_depth(item))

    return 1 + max_child_depth


def tree_size(node: ast.expr) -> int:
    """Count the total number of nodes in the AST tree (for bloat control)."""
    count = 1
    for _, child in ast.iter_fields(node):
        if isinstance(child, ast.AST):
            count += tree_size(child)
        elif isinstance(child, list):
            for item in child:
                if isinstance(item, ast.AST):
                    count += tree_size(item)
    return count


def clone_tree(node: ast.expr) -> ast.expr:
    """Deep-copy an AST tree so mutations don't affect the original."""
    return copy.deepcopy(node)


# ─── Genome Class ─────────────────────────────────────────────────────────────

class Genome:
    """
    Represents a single evolved program (one individual in the population).

    The genome stores:
      - An AST expression tree (the 'DNA')
      - A cached fitness score
      - Generation info for tracking lineage

    The full program structure is:
        def program(x):
            return <self.tree>
    """

    def __init__(self, tree: Optional[ast.expr] = None, max_depth: int = MAX_DEPTH):
        """
        Initialize a genome with a random or given expression tree.

        Args:
            tree: An existing AST expression. If None, generates a random one.
            max_depth: Maximum allowed tree depth.
        """
        self.tree = tree if tree is not None else random_tree(max_depth=max_depth)
        self.fitness: Optional[float] = None       # Cached fitness (MSE)
        self.generation_born: int = 0              # Generation this genome was created
        self.max_depth = max_depth

        # Fix missing AST locations (required for compile/exec)
        ast.fix_missing_locations(self._wrap_in_module())

    def _wrap_in_module(self) -> ast.Module:
        """
        Wrap the expression tree in a full function + module AST.

        Produces:
            def program(x):
                return <tree>

        Note: 'math' is NOT imported here — it's injected directly into
        the execution namespace by the Interpreter. This avoids __import__
        issues when builtins are restricted.
        """
        func_def = ast.FunctionDef(
            name='program',
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg='x')],
                vararg=None,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=[]
            ),
            body=[ast.Return(value=clone_tree(self.tree))],
            decorator_list=[],
            returns=None
        )

        module = ast.Module(body=[func_def], type_ignores=[])
        ast.fix_missing_locations(module)
        return module

    def to_module(self) -> ast.Module:
        """Return the complete module AST for this genome."""
        return self._wrap_in_module()

    def to_source(self) -> str:
        """
        Convert the expression tree to a human-readable Python expression string.
        Falls back gracefully if ast.unparse is unavailable.
        """
        try:
            return ast.unparse(self.tree)
        except Exception:
            return "<unparseable tree>"

    def depth(self) -> int:
        """Return the depth of this genome's expression tree."""
        return tree_depth(self.tree)

    def size(self) -> int:
        """Return the number of nodes in this genome's tree."""
        return tree_size(self.tree)

    def __repr__(self) -> str:
        fitness_str = f"{self.fitness:.6f}" if self.fitness is not None else "unevaluated"
        return f"Genome(fitness={fitness_str}, expr={self.to_source()[:60]})"
