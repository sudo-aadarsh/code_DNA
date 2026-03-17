"""
evolution.py — The Evolutionary Engine

This is the heart of the genetic programming system.
It orchestrates the full evolutionary loop:

    FOR each generation:
        1. Evaluate fitness of all individuals
        2. Collect generation statistics
        3. Apply elitism (preserve best)
        4. Select parents via tournament
        5. Apply crossover to produce offspring
        6. Apply mutation to offspring
        7. Replace old population with new offspring + elite
        8. Check diversity; inject fresh individuals if needed
        9. Adapt mutation rate based on progress
        10. Check termination condition

This module also defines the EvolutionConfig dataclass for clean parameter
management.
"""

import time
import random
from dataclasses import dataclass, field
from typing import Optional, Callable

from genome import Genome, MAX_DEPTH
from interpreter import Interpreter
from fitness import (
    evaluate_population, GenerationStats,
    TEST_INPUTS, TEST_TARGETS, INVALID_FITNESS
)
from population import Population, tournament_selection
from mutation import mutate, MutationController
from crossover import crossover


# ─── Evolution Configuration ──────────────────────────────────────────────────

@dataclass
class EvolutionConfig:
    """
    All hyperparameters for the evolutionary algorithm in one place.

    Using a dataclass makes it easy to experiment with different settings
    without hunting through code.
    """

    # Population parameters
    population_size: int = 100          # Number of individuals per generation
    max_generations: int = 50           # Maximum number of generations to run
    max_depth: int = MAX_DEPTH          # Maximum expression tree depth

    # Genetic operators
    crossover_rate: float = 0.80        # Probability of crossover per pair
    base_mutation_rate: float = 0.30    # Starting mutation rate
    min_mutation_rate: float = 0.05     # Minimum adaptive mutation rate
    max_mutation_rate: float = 0.90     # Maximum adaptive mutation rate

    # Selection
    tournament_size: int = 5            # Tournament size for parent selection
    n_elite: int = 5                    # Number of elite individuals per generation

    # Diversity
    diversity_threshold: float = 0.15   # Minimum diversity before injection
    diversity_injection_rate: float = 0.05  # Fraction to inject when low diversity

    # Termination
    fitness_threshold: float = 1e-4     # Stop if best fitness drops below this

    # Misc
    random_seed: Optional[int] = None   # For reproducibility (None = random)
    verbose: bool = True                # Print progress each generation
    print_interval: int = 1             # Print every N generations

    def __post_init__(self):
        if self.random_seed is not None:
            random.seed(self.random_seed)


# ─── Evolution Result ─────────────────────────────────────────────────────────

@dataclass
class EvolutionResult:
    """
    Complete results from a run of the evolutionary algorithm.
    """
    best_genome: Optional[Genome]          # Best program found
    best_fitness: float                    # Its fitness (MSE)
    generation_stats: list[GenerationStats]  # Stats per generation
    total_generations: int                 # How many generations ran
    elapsed_time: float                    # Wall-clock time in seconds
    converged: bool                        # Whether fitness threshold was met
    config: EvolutionConfig               # Configuration used

    @property
    def best_expression(self) -> str:
        """String representation of the best evolved program."""
        if self.best_genome is None:
            return "None"
        return self.best_genome.to_source()

    def summary(self) -> str:
        """Print a formatted summary of the evolution run."""
        lines = [
            "",
            "=" * 70,
            "  EVOLUTION COMPLETE",
            "=" * 70,
            f"  Generations run:    {self.total_generations}",
            f"  Time elapsed:       {self.elapsed_time:.2f}s",
            f"  Converged:          {self.converged}",
            f"  Best fitness (MSE): {self.best_fitness:.8f}",
            f"  Best expression:    {self.best_expression}",
            "",
            "  Full function discovered:",
            f"    f(x) = {self.best_expression}",
            "=" * 70,
        ]
        return "\n".join(lines)


# ─── Evolutionary Engine ──────────────────────────────────────────────────────

class EvolutionEngine:
    """
    The main genetic programming engine.

    Drives the evolutionary loop from initialization to termination,
    applying all operators and tracking statistics each generation.

    Usage:
        config = EvolutionConfig(population_size=100, max_generations=50)
        engine = EvolutionEngine(config)
        result = engine.run()
    """

    def __init__(
        self,
        config: EvolutionConfig,
        callbacks: Optional[list[Callable]] = None,
    ):
        """
        Args:
            config: EvolutionConfig with all hyperparameters.
            callbacks: Optional list of functions called after each generation.
                       Signature: callback(generation, stats, engine)
        """
        self.config = config
        self.callbacks = callbacks or []

        # Core components
        self.interpreter = Interpreter(timeout_seconds=1.0)
        self.population = Population(
            pop_size=config.population_size,
            max_depth=config.max_depth,
            n_elite=config.n_elite,
            tournament_size=config.tournament_size,
            diversity_threshold=config.diversity_threshold,
            diversity_injection_rate=config.diversity_injection_rate,
        )
        self.mutation_controller = MutationController(
            base_rate=config.base_mutation_rate,
            min_rate=config.min_mutation_rate,
            max_rate=config.max_mutation_rate,
        )

        # History tracking
        self.generation_stats: list[GenerationStats] = []
        self.current_generation: int = 0

    def run(
        self,
        test_inputs: list[float] = None,
        test_targets: list[float] = None,
    ) -> EvolutionResult:
        """
        Execute the full evolutionary algorithm.

        Args:
            test_inputs: Custom x test points (uses defaults if None).
            test_targets: Corresponding y values.

        Returns:
            EvolutionResult with all statistics and the best genome.
        """
        if test_inputs is None:
            test_inputs = TEST_INPUTS
            test_targets = TEST_TARGETS

        start_time = time.time()
        converged = False

        # ── Step 0: Initialize Population ─────────────────────────────────────
        if self.config.verbose:
            print(f"\n{'─'*70}")
            print(f"  Genetic Programming — Symbolic Regression")
            print(f"  Target: f(x) = 3x² + 2x + 1")
            print(f"  Population: {self.config.population_size} | "
                  f"Max Generations: {self.config.max_generations}")
            print(f"{'─'*70}\n")

        self.population.initialize()

        # ── Main Evolutionary Loop ─────────────────────────────────────────────
        for gen in range(self.config.max_generations):
            self.current_generation = gen

            # Step 1: Evaluate fitness
            fitness_scores = evaluate_population(
                self.population.individuals,
                self.interpreter,
                test_inputs,
                test_targets,
                use_cache=True,
            )

            # Step 2: Compute generation statistics
            stats = GenerationStats(gen, self.population.individuals, fitness_scores)
            self.generation_stats.append(stats)
            self.population.update_best()

            # Step 3: Callbacks (e.g., visualization updates)
            for callback in self.callbacks:
                callback(gen, stats, self)

            # Step 4: Print progress
            if self.config.verbose and gen % self.config.print_interval == 0:
                self._print_generation(gen, stats)

            # Step 5: Termination check
            if stats.best_fitness < self.config.fitness_threshold:
                converged = True
                if self.config.verbose:
                    print(f"\n  ✓ Converged at generation {gen}! "
                          f"Fitness = {stats.best_fitness:.8f}")
                break

            # Step 6: Adaptive mutation rate update
            self.mutation_controller.update(stats.best_fitness, stats.diversity)

            # Step 7: Build new population
            new_population = self._breed_new_generation(stats)

            # Step 8: Diversity injection
            self.population.replace(new_population)
            injected = self.population.maybe_inject_diversity()
            if injected > 0 and self.config.verbose:
                print(f"  → Injected {injected} fresh individuals (low diversity)")

            # Tag new individuals with generation
            for genome in self.population.individuals:
                if genome.generation_born == 0 and gen > 0:
                    genome.generation_born = gen

        # ── Final Evaluation ───────────────────────────────────────────────────
        elapsed = time.time() - start_time

        result = EvolutionResult(
            best_genome=self.population.best_genome,
            best_fitness=self.population.best_fitness,
            generation_stats=self.generation_stats,
            total_generations=self.current_generation + 1,
            elapsed_time=elapsed,
            converged=converged,
            config=self.config,
        )

        if self.config.verbose:
            print(result.summary())

        return result

    def _breed_new_generation(self, stats: GenerationStats) -> list[Genome]:
        """
        Produce the next generation's population.

        Algorithm:
          1. Preserve elite individuals unchanged
          2. Fill rest of population via crossover + mutation
          3. Individuals are selected via tournament selection

        Returns:
            New list of Genome objects.
        """
        config = self.config
        new_pop: list[Genome] = []

        # Elitism: always preserve top performers
        elite = self.population.apply_elitism()
        new_pop.extend(elite)

        # Fill remaining slots
        current_mut_rate = self.mutation_controller.current_rate

        while len(new_pop) < config.population_size:
            # Select two parents
            parent1, parent2 = self.population.select_parents()

            # Apply crossover
            child1, child2 = crossover(
                parent1, parent2,
                max_depth=config.max_depth,
                crossover_rate=config.crossover_rate,
            )

            # Apply mutation to each child
            child1 = mutate(child1, current_mut_rate)
            child2 = mutate(child2, current_mut_rate)

            new_pop.append(child1)
            if len(new_pop) < config.population_size:
                new_pop.append(child2)

        return new_pop[:config.population_size]

    def _print_generation(self, gen: int, stats: GenerationStats) -> None:
        """Print a formatted summary of the current generation."""
        best_expr = stats.best_genome.to_source() if stats.best_genome else "?"
        # Truncate long expressions for display
        if len(best_expr) > 55:
            best_expr = best_expr[:52] + "..."

        mut_rate = self.mutation_controller.current_rate

        print(
            f"  Gen {gen:3d} | "
            f"Best: {stats.best_fitness:10.6f} | "
            f"Mean: {stats.mean_fitness:9.4f} | "
            f"Div: {stats.diversity:.2%} | "
            f"Mut: {mut_rate:.2f} | "
            f"Depth: {stats.mean_depth:.1f}"
        )
        if gen % 10 == 0 and gen > 0:
            print(f"         Best expr: f(x) = {best_expr}")

    def get_best_program_source(self) -> str:
        """Return the source code of the best evolved program."""
        if self.population.best_genome is None:
            return "No program evolved yet."
        return f"def program(x):\n    return {self.population.best_genome.to_source()}"
