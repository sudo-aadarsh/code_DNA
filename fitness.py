"""
fitness.py — Fitness Evaluation via Symbolic Regression

Fitness measures how well an evolved program approximates the target function.
Lower fitness = better (we use Mean Squared Error as the loss).

Target function: f(x) = 3x² + 2x + 1

The fitness landscape drives natural selection:
  - Programs with low MSE are more likely to reproduce
  - Programs that crash, produce NaN/Inf, or are too complex are penalized

This module also computes population-level statistics used by
the adaptive controller and visualization system.
"""

import math
import numpy as np
from typing import Optional, Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
import concurrent.futures

from genome import Genome
from interpreter import Interpreter


# ─── Target Function ─────────────────────────────────────────────────────────

def target_function(x: float) -> float:
    """
    The target symbolic regression problem.

    f(x) = 3x² + 2x + 1

    The evolved programs should approximate this function over the
    test input range. This is a polynomial that tests the GP's ability
    to discover the quadratic structure.
    """
    return 3 * x**2 + 2 * x + 1


def make_custom_target(expression_str: str) -> Callable:
    """
    Create a custom target function from a string expression.
    Useful for experimenting with different regression targets.

    Args:
        expression_str: A Python expression string using 'x' and 'math'.
                       e.g., "math.sin(x) + x**2"

    Returns:
        A callable f(x) → float
    """
    safe_globals = {"math": math, "__builtins__": {}}
    code = compile(f"lambda x: {expression_str}", "<target>", "eval")
    return eval(code, safe_globals)


# ─── Test Input Configuration ─────────────────────────────────────────────────

def make_test_inputs(
    n_points: int = 20,
    x_min: float = -5.0,
    x_max: float = 5.0,
    include_boundary: bool = True,
) -> list[float]:
    """
    Generate test input points for fitness evaluation.

    Uses a combination of:
      - Uniformly spaced points (coverage)
      - Boundary points (robustness at extremes)

    More test points → more accurate fitness, but slower evaluation.

    Args:
        n_points: Number of test points.
        x_min, x_max: Range of input values.
        include_boundary: Whether to include exact min and max.

    Returns:
        Sorted list of x values.
    """
    # Linspace for uniform coverage
    inputs = list(np.linspace(x_min, x_max, n_points))

    if include_boundary:
        for boundary in [x_min, x_max]:
            if boundary not in inputs:
                inputs.append(boundary)

    return sorted(set(inputs))


# Precompute the test inputs and expected outputs once
TEST_INPUTS = make_test_inputs(n_points=20)
TEST_TARGETS = [target_function(x) for x in TEST_INPUTS]


# ─── Fitness Computation ──────────────────────────────────────────────────────

# Penalty fitness for invalid programs (should never win selection)
INVALID_FITNESS = 1e9

# Complexity penalty coefficient (bloat control)
COMPLEXITY_PENALTY = 0.001


def compute_fitness(
    genome: Genome,
    interpreter: Interpreter,
    test_inputs: list[float] = None,
    test_targets: list[float] = None,
    penalize_complexity: bool = True,
) -> float:
    """
    Evaluate a genome's fitness using Mean Squared Error (MSE).

    MSE = (1/n) * Σ (predicted_i - target_i)²

    A lower MSE means the program better approximates the target.

    Also optionally penalizes overly complex programs (bloat control):
        fitness = MSE + λ * tree_size

    Args:
        genome: The genome to evaluate.
        interpreter: A safe interpreter instance.
        test_inputs: x values to test on (defaults to module-level TEST_INPUTS).
        test_targets: Corresponding target y values.
        penalize_complexity: Whether to add a complexity penalty.

    Returns:
        Fitness score (lower is better). Returns INVALID_FITNESS on failure.
    """
    if test_inputs is None:
        test_inputs = TEST_INPUTS
        test_targets = TEST_TARGETS

    # Execute the program over all test inputs
    outputs = interpreter.evaluate_on_inputs(genome, test_inputs)

    if outputs is None:
        return INVALID_FITNESS  # Program failed to execute

    # Compute MSE
    squared_errors = [(pred - true)**2 for pred, true in zip(outputs, test_targets)]
    mse = sum(squared_errors) / len(squared_errors)

    # Guard against NaN/Inf in MSE calculation
    if math.isnan(mse) or math.isinf(mse):
        return INVALID_FITNESS

    # Optional: penalize large trees (bloat control)
    if penalize_complexity:
        complexity_cost = COMPLEXITY_PENALTY * genome.size()
        mse += complexity_cost

    return mse


def evaluate_population(
    population: list[Genome],
    interpreter: Interpreter,
    test_inputs: list[float] = None,
    test_targets: list[float] = None,
    use_cache: bool = True,
) -> list[float]:
    """
    Evaluate fitness for all genomes in the population.

    Uses cached fitness values if available (unevaluated genomes have fitness=None).

    Args:
        population: List of Genome instances.
        interpreter: Safe interpreter.
        test_inputs, test_targets: Optional custom test points.
        use_cache: Whether to reuse cached fitness values.

    Returns:
        List of fitness scores corresponding to each genome.
    """
    fitness_scores = []
    for genome in population:
        if use_cache and genome.fitness is not None:
            fitness_scores.append(genome.fitness)
        else:
            score = compute_fitness(genome, interpreter, test_inputs, test_targets)
            genome.fitness = score  # Cache the result
            fitness_scores.append(score)

    return fitness_scores


# ─── Population Statistics ────────────────────────────────────────────────────

class GenerationStats:
    """
    Aggregated statistics for one generation of evolution.

    Tracks fitness landscape, diversity, and program complexity.
    Used by visualization and adaptive controllers.
    """

    def __init__(
        self,
        generation: int,
        population: list[Genome],
        fitness_scores: list[float],
    ):
        self.generation = generation

        # Filter out invalid fitness values for statistics
        valid_scores = [f for f in fitness_scores if f < INVALID_FITNESS]
        invalid_count = len(fitness_scores) - len(valid_scores)

        if not valid_scores:
            # Degenerate case: all programs invalid
            self.best_fitness = INVALID_FITNESS
            self.mean_fitness = INVALID_FITNESS
            self.worst_fitness = INVALID_FITNESS
            self.median_fitness = INVALID_FITNESS
            self.std_fitness = 0.0
        else:
            self.best_fitness = min(valid_scores)
            self.worst_fitness = max(valid_scores)
            self.mean_fitness = sum(valid_scores) / len(valid_scores)
            self.median_fitness = float(np.median(valid_scores))
            self.std_fitness = float(np.std(valid_scores))

        self.invalid_count = invalid_count
        self.population_size = len(population)

        # Program complexity stats
        sizes = [g.size() for g in population]
        depths = [g.depth() for g in population]
        self.mean_size = sum(sizes) / len(sizes) if sizes else 0
        self.mean_depth = sum(depths) / len(depths) if depths else 0
        self.max_depth = max(depths) if depths else 0

        # Best genome this generation
        best_idx = fitness_scores.index(min(fitness_scores))
        self.best_genome = population[best_idx]

        # Diversity: ratio of unique program expressions
        unique_exprs = set(g.to_source() for g in population)
        self.diversity = len(unique_exprs) / len(population)

    def __repr__(self) -> str:
        return (
            f"Gen {self.generation:3d} | "
            f"Best: {self.best_fitness:.6f} | "
            f"Mean: {self.mean_fitness:.4f} | "
            f"Diversity: {self.diversity:.2%} | "
            f"Avg Depth: {self.mean_depth:.1f} | "
            f"Invalid: {self.invalid_count}"
        )

    def summary_line(self) -> str:
        """One-line summary for console output."""
        return repr(self)
