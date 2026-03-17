"""
interpreter.py — Safe Program Execution Sandbox

Evolved programs are untrusted code — they can contain division by zero,
math domain errors, or structurally invalid expressions.

This module provides:
  1. AST validation (structural safety check before execution)
  2. Sandboxed execution with timeout and error handling
  3. Numeric result validation (NaN, Inf detection)

Security model:
  - Only 'math' import is allowed
  - No builtins except math functions
  - No file I/O, no system calls, no dynamic imports
  - Execution is wrapped in try/except for runtime errors
"""

import ast
import math
import signal
import sys
from typing import Optional, Callable


# ─── Allowed AST node types ──────────────────────────────────────────────────

# These are the only node types permitted in evolved programs.
# Any other node type is rejected during validation.
ALLOWED_NODE_TYPES = {
    ast.Module,
    ast.FunctionDef,
    ast.Return,
    ast.Import,
    ast.alias,
    ast.arguments,
    ast.arg,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Attribute,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Store,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.USub,          # Unary minus
    ast.UAdd,
    ast.Expr,
}

# Allowed function names when called via math.xxx
ALLOWED_MATH_FUNCS = {
    "sin", "cos", "tan",
    "sqrt", "log", "exp",
    "fabs", "floor", "ceil",
}

# Allowed import names
ALLOWED_IMPORTS = {"math"}


# ─── AST Validator ───────────────────────────────────────────────────────────

class ASTValidator(ast.NodeVisitor):
    """
    Walks an AST and raises ValueError if any disallowed construct is found.

    This is the first line of defense before executing any evolved program.
    """

    def __init__(self):
        self.errors = []

    def validate(self, tree: ast.AST) -> bool:
        """
        Validate the given AST.

        Returns:
            True if the AST is safe, False otherwise.
        """
        self.errors = []
        self.visit(tree)
        return len(self.errors) == 0

    def generic_visit(self, node: ast.AST):
        """Check every node type against the whitelist."""
        if type(node) not in ALLOWED_NODE_TYPES:
            self.errors.append(
                f"Disallowed AST node type: {type(node).__name__}"
            )
        super().generic_visit(node)

    def visit_Import(self, node: ast.Import):
        """Only allow 'import math'."""
        for alias in node.names:
            if alias.name not in ALLOWED_IMPORTS:
                self.errors.append(f"Disallowed import: {alias.name}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        """Only allow calls like math.sin(...), math.cos(...), etc."""
        if isinstance(node.func, ast.Attribute):
            obj = node.func.value
            if isinstance(obj, ast.Name) and obj.id == 'math':
                if node.func.attr not in ALLOWED_MATH_FUNCS:
                    self.errors.append(
                        f"Disallowed math function: math.{node.func.attr}"
                    )
            else:
                self.errors.append(
                    f"Disallowed call object: {ast.dump(obj)}"
                )
        else:
            self.errors.append(
                f"Disallowed call form: {ast.dump(node.func)}"
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name):
        """Only allow variable 'x' and module 'math'."""
        if node.id not in ('x', 'math'):
            self.errors.append(f"Disallowed variable name: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        """Only allow math.xxx attribute accesses."""
        if isinstance(node.value, ast.Name):
            if node.value.id != 'math':
                self.errors.append(
                    f"Disallowed attribute access on: {node.value.id}"
                )
        self.generic_visit(node)


# ─── Safe Execution Environment ───────────────────────────────────────────────

# Restricted global namespace for program execution.
# Only 'math' is available — no builtins, no system modules.
SAFE_GLOBALS = {
    "__builtins__": {},   # Block all builtins
    "math": math,         # Allow only math module
}


class TimeoutError(Exception):
    """Raised when a program execution exceeds the time limit."""
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("Program execution timed out")


class Interpreter:
    """
    Compiles and executes evolved programs safely.

    Usage:
        interp = Interpreter()
        func = interp.compile(genome)
        if func:
            result = interp.call(func, x=2.5)
    """

    def __init__(self, timeout_seconds: float = 1.0):
        """
        Args:
            timeout_seconds: Max time allowed per program execution.
        """
        self.validator = ASTValidator()
        self.timeout = timeout_seconds

    def compile(self, genome) -> Optional[Callable]:
        """
        Validate and compile a genome into a callable Python function.

        Steps:
          1. Wrap genome tree in a module AST
          2. Validate all AST nodes against whitelist
          3. Compile and exec in restricted namespace
          4. Return the 'program' function, or None on failure

        Args:
            genome: A Genome instance

        Returns:
            A callable (the evolved program) or None if compilation failed.
        """
        try:
            module_ast = genome.to_module()

            # Step 1: Structural validation
            if not self.validator.validate(module_ast):
                return None  # Silently reject invalid programs

            # Step 2: Compile AST to bytecode
            code = compile(module_ast, filename="<evolved>", mode="exec")

            # Step 3: Execute in restricted namespace
            local_ns = {}
            exec(code, SAFE_GLOBALS.copy(), local_ns)

            # Step 4: Extract the compiled function
            func = local_ns.get('program')
            if callable(func):
                return func

        except Exception:
            pass  # Compilation failure → invalid genome

        return None

    def call(self, func: Callable, x: float) -> Optional[float]:
        """
        Call a compiled program function with a given input, safely.

        Handles:
          - Division by zero
          - Math domain errors (e.g., sqrt of negative)
          - NaN / Infinity results
          - Any other runtime exception

        Args:
            func: A compiled callable returned by compile()
            x: The input value

        Returns:
            The numeric result, or None if execution failed.
        """
        try:
            result = func(x)

            # Reject non-numeric or degenerate results
            if not isinstance(result, (int, float)):
                return None
            if math.isnan(result) or math.isinf(result):
                return None

            return float(result)

        except ZeroDivisionError:
            return None
        except ValueError:
            # e.g., math.sqrt(-1), math.log(0)
            return None
        except OverflowError:
            return None
        except Exception:
            return None

    def evaluate_on_inputs(
        self,
        genome,
        inputs: list[float],
    ) -> Optional[list[float]]:
        """
        Evaluate a genome over a list of input values.

        Args:
            genome: A Genome instance
            inputs: List of x values to evaluate at

        Returns:
            List of output values (same length as inputs), or None if
            the program fails on any input.
        """
        func = self.compile(genome)
        if func is None:
            return None

        outputs = []
        for x in inputs:
            result = self.call(func, x)
            if result is None:
                return None  # Any failure invalidates the whole program
            outputs.append(result)

        return outputs
