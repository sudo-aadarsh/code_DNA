"""
main.py — Genetic Programming Entry Point

This is the main script that runs the full evolutionary algorithm.
It ties together all modules and produces:
  - Console output showing evolution progress
  - A visualization dashboard (PNG)
  - A final report of the discovered equation

Usage:
    python main.py                          # Run with defaults
    python main.py --generations 100        # More generations
    python main.py --population 200         # Larger population
    python main.py --seed 42               # Reproducible run
    python main.py --target "x**3 - 2*x"  # Custom target (experimental)

The target function is: f(x) = 3x² + 2x + 1
"""

import sys
import os
import argparse

# ─── Ensure modules are importable ────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evolution import EvolutionEngine, EvolutionConfig
from fitness import target_function
from interpreter import Interpreter


# ─── Argument Parser ──────────────────────────────────────────────────────────

def parse_args():
    """Parse command-line arguments for easy experimentation."""
    parser = argparse.ArgumentParser(
        description="Genetic Programming — Symbolic Regression",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --generations 100 --population 150
  python main.py --seed 42 --verbose
  python main.py --no-plot
        """
    )
    parser.add_argument('--population', type=int, default=100,
                        help='Population size (default: 100)')
    parser.add_argument('--generations', type=int, default=50,
                        help='Maximum generations (default: 50)')
    parser.add_argument('--max-depth', type=int, default=6,
                        help='Maximum tree depth (default: 6)')
    parser.add_argument('--crossover-rate', type=float, default=0.80,
                        help='Crossover probability (default: 0.80)')
    parser.add_argument('--mutation-rate', type=float, default=0.30,
                        help='Base mutation rate (default: 0.30)')
    parser.add_argument('--tournament-size', type=int, default=5,
                        help='Tournament selection size (default: 5)')
    parser.add_argument('--elite', type=int, default=5,
                        help='Number of elite individuals (default: 5)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip visualization (useful for batch runs)')
    parser.add_argument('--output-dir', type=str, default='.',
                        help='Directory to save plots (default: current dir)')
    parser.add_argument('--verbose', action='store_true', default=True,
                        help='Print detailed progress (default: True)')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress progress output')

    return parser.parse_args()


# ─── Callbacks ────────────────────────────────────────────────────────────────

def make_tracking_callback(mutation_rates: list):
    """Create a callback that records mutation rates during evolution."""
    def callback(generation, stats, engine):
        mutation_rates.append(engine.mutation_controller.current_rate)
    return callback


# ─── Final Report ─────────────────────────────────────────────────────────────

def print_final_report(result, interpreter: Interpreter) -> None:
    """
    Print a detailed final report including:
      - The best evolved equation
      - Sample predictions vs actual targets
      - Accuracy metrics
    """
    print("\n" + "═" * 70)
    print("  FINAL DISCOVERED EQUATION")
    print("═" * 70)

    if result.best_genome is None:
        print("  No valid program was discovered.")
        return

    best = result.best_genome
    expr = best.to_source()

    print(f"\n  f(x) = {expr}\n")
    print(f"  Fitness (MSE): {result.best_fitness:.8f}")
    print(f"  Tree depth:    {best.depth()}")
    print(f"  Tree size:     {best.size()} nodes")

    # Sample predictions vs targets
    print("\n  Sample Predictions (vs Target: 3x² + 2x + 1):")
    print(f"  {'x':>8} | {'Target':>12} | {'Predicted':>12} | {'Error':>10}")
    print(f"  {'-'*8}-+-{'-'*12}-+-{'-'*12}-+-{'-'*10}")

    func = interpreter.compile(best)
    sample_xs = [-3.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0]

    for x in sample_xs:
        target = target_function(x)
        if func:
            predicted = interpreter.call(func, x)
            if predicted is not None:
                error = abs(predicted - target)
                print(f"  {x:>8.1f} | {target:>12.4f} | {predicted:>12.4f} | {error:>10.6f}")
            else:
                print(f"  {x:>8.1f} | {target:>12.4f} | {'ERROR':>12} | {'N/A':>10}")
        else:
            print(f"  {x:>8.1f} | {target:>12.4f} | {'COMPILE FAIL':>12} | {'N/A':>10}")

    # Accuracy classification
    print()
    if result.best_fitness < 0.001:
        grade = "⭐⭐⭐ EXCELLENT — Near-perfect symbolic regression!"
    elif result.best_fitness < 0.1:
        grade = "⭐⭐  GOOD — Close approximation found."
    elif result.best_fitness < 1.0:
        grade = "⭐   FAIR — Reasonable approximation."
    else:
        grade = "✗   POOR — Still far from target."

    print(f"  Result Quality: {grade}")
    print()


# ─── Main Function ────────────────────────────────────────────────────────────

def main():
    """Main execution flow."""
    args = parse_args()

    # Suppress output if --quiet
    verbose = not args.quiet

    # Build configuration
    config = EvolutionConfig(
        population_size=args.population,
        max_generations=args.generations,
        max_depth=args.max_depth,
        crossover_rate=args.crossover_rate,
        base_mutation_rate=args.mutation_rate,
        tournament_size=args.tournament_size,
        n_elite=args.elite,
        random_seed=args.seed,
        verbose=verbose,
        print_interval=1,
    )

    # Set up mutation rate tracking for visualization
    mutation_rates = []
    create_evolution_dashboard = None

    # Create callbacks
    tracking_callback = make_tracking_callback(mutation_rates)
    callbacks = [tracking_callback]

    if not args.no_plot:
        try:
            from visualization import create_evolution_dashboard, LivePlotter
            live_plotter = LivePlotter(update_interval=5)
            callbacks.append(live_plotter.update)
        except ModuleNotFoundError as e:
            print(f"  Warning: plotting disabled ({e}). Install matplotlib to enable plots.")
            args.no_plot = True

    # ── Run Evolution ──────────────────────────────────────────────────────────
    engine = EvolutionEngine(config, callbacks=callbacks)
    result = engine.run()

    # ── Print Final Report ────────────────────────────────────────────────────
    interpreter = Interpreter()
    print_final_report(result, interpreter)

    # ── Visualize Results ──────────────────────────────────────────────────────
    if not args.no_plot and result.generation_stats:
        try:
            os.makedirs(args.output_dir, exist_ok=True)
            plot_path = os.path.join(args.output_dir, 'evolution_dashboard.png')

            print("  Generating visualization dashboard...")
            create_evolution_dashboard(
                stats_history=result.generation_stats,
                best_genome=result.best_genome,
                interpreter=interpreter,
                mutation_rates=mutation_rates,
                save_path=plot_path,
                show=False,
            )
            print(f"  Dashboard saved: {plot_path}")
        except Exception as e:
            print(f"  Warning: Could not generate plot: {e}")

    # ── Return for programmatic use ────────────────────────────────────────────
    return result


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    result = main()
