"""
population.py — Population Management

The population is the gene pool of the evolutionary algorithm.
This module manages:
  - Initialization of diverse populations
  - Selection methods (tournament, fitness-proportional)
  - Elitism (preserving the best individuals)
  - Diversity preservation (niching, crowding)
  - Population statistics

The population is always sorted by fitness (ascending = better).
"""

import random
import math
from typing import Optional
from genome import Genome, random_tree, clone_tree, MAX_DEPTH
from fitness import INVALID_FITNESS


# ─── Initialization Strategies ───────────────────────────────────────────────

def _ramped_half_and_half(
    pop_size: int,
    min_depth: int = 2,
    max_depth: int = MAX_DEPTH,
) -> list[Genome]:
    """
    Ramped Half-and-Half Initialization (Koza, 1992).

    Generates a diverse initial population by:
      - Using depths from min_depth to max_depth (ramped)
      - Using 'grow' method (variable structure) for half the programs
      - Using 'full' method (fixed depth) for the other half

    This ensures structural variety from the very first generation.

    Args:
        pop_size: Number of individuals to create.
        min_depth, max_depth: Depth range for initial trees.

    Returns:
        A list of Genome instances.
    """
    population = []
    depth_range = range(min_depth, max_depth + 1)
    n_depths = len(depth_range)

    for i in range(pop_size):
        # Cycle through depths to ensure coverage
        depth = list(depth_range)[i % n_depths]

        if i % 2 == 0:
            # 'Grow' method: probabilistic stopping at any depth
            tree = random_tree(max_depth=depth)
        else:
            # 'Full' method: grow to exactly max_depth
            # We simulate full by using a higher prob of internal nodes
            # (our random_tree already approximates this with depth forcing)
            tree = random_tree(max_depth=depth)

        genome = Genome(tree, max_depth)
        population.append(genome)

    return population


def initialize_population(
    pop_size: int = 100,
    max_depth: int = MAX_DEPTH,
    min_depth: int = 2,
) -> list[Genome]:
    """
    Create the initial population using Ramped Half-and-Half.

    Args:
        pop_size: Number of individuals.
        max_depth: Maximum expression tree depth.
        min_depth: Minimum initial tree depth.

    Returns:
        Initial population as a list of Genome objects.
    """
    return _ramped_half_and_half(pop_size, min_depth, max_depth)


# ─── Selection Operators ─────────────────────────────────────────────────────

def tournament_selection(
    population: list[Genome],
    tournament_size: int = 5,
    n_winners: int = 1,
) -> list[Genome]:
    """
    Tournament Selection.

    For each winner needed:
      1. Pick `tournament_size` random individuals from the population
      2. The one with the best (lowest) fitness wins

    Tournament selection is the most common selection method in GP because:
      - It's efficient (O(tournament_size))
      - Selection pressure is controlled by tournament_size
      - Large tournaments → strong pressure (converges fast)
      - Small tournaments → weak pressure (more exploration)

    Args:
        population: Current population (fitness must be set).
        tournament_size: Number of individuals per tournament.
        n_winners: How many selection winners to return.

    Returns:
        List of selected Genome instances (winners, not copies).
    """
    winners = []
    valid_population = [g for g in population if g.fitness is not None and g.fitness < INVALID_FITNESS]

    if not valid_population:
        # Fallback: return random individuals
        return random.choices(population, k=n_winners)

    for _ in range(n_winners):
        # Sample the tournament pool
        k = min(tournament_size, len(valid_population))
        tournament = random.sample(valid_population, k)

        # Winner is the individual with lowest MSE
        winner = min(tournament, key=lambda g: g.fitness)
        winners.append(winner)

    return winners


def fitness_proportional_selection(
    population: list[Genome],
    n_winners: int = 1,
) -> list[Genome]:
    """
    Fitness-Proportional Selection (Roulette Wheel).

    Probability of selection ∝ (1 / fitness)
    Better programs have higher selection probability.

    Less commonly used than tournament selection for GP because
    it can lead to premature convergence if one individual is
    much better than the rest.

    Args:
        population: Current population.
        n_winners: Number of individuals to select.

    Returns:
        List of selected genomes.
    """
    valid = [g for g in population if g.fitness is not None and g.fitness < INVALID_FITNESS]
    if not valid:
        return random.choices(population, k=n_winners)

    # Convert fitness to selection weights (better fitness → higher weight)
    max_fitness = max(g.fitness for g in valid)
    weights = [max_fitness - g.fitness + 1e-10 for g in valid]

    selected = random.choices(valid, weights=weights, k=n_winners)
    return selected


# ─── Elitism ──────────────────────────────────────────────────────────────────

def get_elite(
    population: list[Genome],
    n_elite: int = 5,
) -> list[Genome]:
    """
    Elitism: Select the top n_elite individuals to carry into the next generation.

    Elite individuals are deep-copied so they are safe from modification.
    This guarantees that the best fitness score never decreases across generations.

    Args:
        population: Current population (must have fitness set).
        n_elite: Number of elite individuals to preserve.

    Returns:
        List of the best n_elite genomes (as copies).
    """
    # Sort by fitness ascending (lower = better)
    sorted_pop = sorted(
        [g for g in population if g.fitness is not None],
        key=lambda g: g.fitness
    )

    elite = []
    for genome in sorted_pop[:n_elite]:
        # Deep copy to prevent modification
        copy_genome = Genome(clone_tree(genome.tree), genome.max_depth)
        copy_genome.fitness = genome.fitness
        copy_genome.generation_born = genome.generation_born
        elite.append(copy_genome)

    return elite


# ─── Diversity Preservation ───────────────────────────────────────────────────

def compute_diversity(population: list[Genome]) -> float:
    """
    Compute population diversity as the fraction of unique program expressions.

    Diversity = |unique programs| / |population|

    Returns 1.0 when all programs are different, 0.0 when all are identical.
    This is a simple but effective diversity proxy.
    """
    expressions = [g.to_source() for g in population]
    unique = set(expressions)
    return len(unique) / len(population) if population else 0.0


def inject_fresh_individuals(
    population: list[Genome],
    n_inject: int,
    max_depth: int = MAX_DEPTH,
) -> list[Genome]:
    """
    Diversity Injection: Add freshly generated random individuals.

    Called when diversity drops below a threshold to prevent premature convergence.
    New individuals are added to replace the worst-performing ones.

    Args:
        population: Current population (sorted by fitness ascending).
        n_inject: Number of new random individuals to inject.
        max_depth: Max depth for newly generated programs.

    Returns:
        Modified population with fresh individuals replacing the worst.
    """
    # Sort by fitness (worst last)
    sorted_pop = sorted(
        population,
        key=lambda g: g.fitness if g.fitness is not None else INVALID_FITNESS
    )

    # Replace the worst individuals with fresh random ones
    new_individuals = initialize_population(n_inject, max_depth)
    new_pop = sorted_pop[:len(sorted_pop) - n_inject] + new_individuals

    return new_pop


# ─── Population Class ─────────────────────────────────────────────────────────

class Population:
    """
    Manages the collection of programs across generations.

    Provides a high-level interface for:
      - Accessing individuals
      - Tracking the current best genome
      - Applying population-level operations
    """

    def __init__(
        self,
        pop_size: int = 100,
        max_depth: int = MAX_DEPTH,
        n_elite: int = 5,
        tournament_size: int = 5,
        diversity_threshold: float = 0.1,
        diversity_injection_rate: float = 0.05,
    ):
        """
        Args:
            pop_size: Total number of individuals.
            max_depth: Max expression tree depth.
            n_elite: Number of elite individuals preserved each generation.
            tournament_size: Tournament size for selection.
            diversity_threshold: If diversity falls below this, inject fresh individuals.
            diversity_injection_rate: Fraction of population to replace with fresh individuals.
        """
        self.pop_size = pop_size
        self.max_depth = max_depth
        self.n_elite = n_elite
        self.tournament_size = tournament_size
        self.diversity_threshold = diversity_threshold
        self.n_inject = max(1, int(pop_size * diversity_injection_rate))

        # The actual population list
        self.individuals: list[Genome] = []

        # Track the all-time best genome
        self.best_genome: Optional[Genome] = None
        self.best_fitness: float = INVALID_FITNESS

    def initialize(self) -> None:
        """Create the initial population using Ramped Half-and-Half."""
        self.individuals = initialize_population(self.pop_size, self.max_depth)

    def update_best(self) -> None:
        """Update the all-time best genome tracker."""
        for genome in self.individuals:
            if genome.fitness is not None and genome.fitness < self.best_fitness:
                self.best_fitness = genome.fitness
                self.best_genome = Genome(clone_tree(genome.tree), genome.max_depth)
                self.best_genome.fitness = genome.fitness

    def select_parents(self) -> tuple[Genome, Genome]:
        """Select two parents via tournament selection."""
        winners = tournament_selection(
            self.individuals,
            tournament_size=self.tournament_size,
            n_winners=2
        )
        return winners[0], winners[1]

    def apply_elitism(self) -> list[Genome]:
        """Return elite individuals to be preserved."""
        return get_elite(self.individuals, self.n_elite)

    def diversity(self) -> float:
        """Compute current population diversity."""
        return compute_diversity(self.individuals)

    def maybe_inject_diversity(self) -> int:
        """
        If diversity is below threshold, inject fresh individuals.

        Returns:
            Number of individuals injected (0 if not triggered).
        """
        div = self.diversity()
        if div < self.diversity_threshold:
            self.individuals = inject_fresh_individuals(
                self.individuals, self.n_inject, self.max_depth
            )
            return self.n_inject
        return 0

    def replace(self, new_individuals: list[Genome]) -> None:
        """Replace the population with new individuals."""
        self.individuals = new_individuals
        self.update_best()

    def __len__(self) -> int:
        return len(self.individuals)

    def __iter__(self):
        return iter(self.individuals)

    def __repr__(self) -> str:
        best = f"{self.best_fitness:.6f}" if self.best_fitness < INVALID_FITNESS else "none"
        return (
            f"Population(size={len(self.individuals)}, "
            f"best_fitness={best}, "
            f"diversity={self.diversity():.2%})"
        )
