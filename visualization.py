"""
visualization.py — Evolution Statistics and Visualization

Generates publication-quality charts tracking the evolutionary process:

  1. Fitness vs Generation plot (best, mean, worst)
  2. Population diversity over time
  3. Best program approximation vs target function
  4. Program complexity (depth/size) over generations
  5. Mutation rate adaptation trace
  6. Combined summary dashboard

Uses matplotlib with a clean, scientific style.
"""

import math
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (works in all environments)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from typing import Optional

from fitness import GenerationStats, target_function, INVALID_FITNESS
from genome import Genome
from interpreter import Interpreter


# ─── Style Configuration ──────────────────────────────────────────────────────

# Color palette (colorblind-friendly)
COLORS = {
    'best':    '#2ecc71',     # Green
    'mean':    '#3498db',     # Blue
    'worst':   '#e74c3c',     # Red
    'diversity': '#9b59b6',   # Purple
    'target':  '#e67e22',     # Orange
    'evolved': '#1abc9c',     # Teal
    'depth':   '#34495e',     # Dark gray
    'mut_rate': '#e91e63',    # Pink
}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.facecolor': '#fafafa',
    'axes.facecolor': '#ffffff',
    'axes.spines.top': False,
    'axes.spines.right': False,
})


# ─── Individual Chart Functions ───────────────────────────────────────────────

def plot_fitness_evolution(
    stats_history: list[GenerationStats],
    ax: plt.Axes,
    log_scale: bool = True,
) -> None:
    """
    Plot best, mean, and worst fitness across all generations.

    Args:
        stats_history: List of GenerationStats, one per generation.
        ax: Matplotlib axes to draw on.
        log_scale: Whether to use log scale for y-axis (recommended for MSE).
    """
    generations = [s.generation for s in stats_history]
    best_fitness = [s.best_fitness for s in stats_history]
    mean_fitness = [
        s.mean_fitness if s.mean_fitness < INVALID_FITNESS else None
        for s in stats_history
    ]

    # Filter valid best_fitness values
    valid_best = [f if f < INVALID_FITNESS else None for f in best_fitness]

    ax.plot(generations, valid_best, color=COLORS['best'],
            linewidth=2.5, label='Best fitness', zorder=3)
    ax.plot(generations, mean_fitness, color=COLORS['mean'],
            linewidth=1.5, alpha=0.8, linestyle='--', label='Mean fitness')

    # Highlight the minimum point
    min_fitness = min(f for f in valid_best if f is not None)
    min_gen = next(i for i, f in enumerate(valid_best) if f == min_fitness)
    ax.scatter([generations[min_gen]], [min_fitness],
               color='gold', s=100, zorder=5, edgecolors='black',
               linewidths=1.5, label=f'Best: {min_fitness:.6f}')

    if log_scale:
        ax.set_yscale('log')
        ax.set_ylabel('Fitness (MSE) — log scale')
    else:
        ax.set_ylabel('Fitness (MSE)')

    ax.set_xlabel('Generation')
    ax.set_title('Fitness Evolution Over Generations')
    ax.legend(loc='upper right', framealpha=0.9)

    # Annotate final best
    ax.annotate(
        f'Final best:\n{min_fitness:.4e}',
        xy=(generations[min_gen], min_fitness),
        xytext=(15, 15),
        textcoords='offset points',
        fontsize=8,
        arrowprops=dict(arrowstyle='->', color='gray'),
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8),
    )


def plot_diversity(
    stats_history: list[GenerationStats],
    ax: plt.Axes,
) -> None:
    """
    Plot population diversity (fraction of unique expressions) over time.
    """
    generations = [s.generation for s in stats_history]
    diversity = [s.diversity for s in stats_history]

    ax.fill_between(generations, diversity, alpha=0.2, color=COLORS['diversity'])
    ax.plot(generations, diversity, color=COLORS['diversity'],
            linewidth=2, label='Diversity')

    # Mark critical diversity threshold
    threshold = 0.15
    ax.axhline(y=threshold, color='red', linestyle=':', alpha=0.7,
               label=f'Injection threshold ({threshold:.0%})')

    ax.set_ylim(0, 1.05)
    ax.set_xlabel('Generation')
    ax.set_ylabel('Diversity (unique / total)')
    ax.set_title('Population Diversity')
    ax.legend(loc='upper right', framealpha=0.9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))


def plot_program_fit(
    best_genome: Genome,
    interpreter: Interpreter,
    ax: plt.Axes,
    x_range: tuple = (-5.5, 5.5),
    n_points: int = 200,
) -> None:
    """
    Plot the best evolved program vs the target function.

    Shows how closely the discovered equation matches f(x) = 3x² + 2x + 1.
    """
    x_vals = np.linspace(*x_range, n_points)

    # Target function values
    y_target = [target_function(x) for x in x_vals]

    # Evolved program values
    func = interpreter.compile(best_genome)
    y_evolved = []
    if func:
        for x in x_vals:
            result = interpreter.call(func, float(x))
            y_evolved.append(result if result is not None else float('nan'))
    else:
        y_evolved = [float('nan')] * len(x_vals)

    # Plot
    ax.plot(x_vals, y_target, color=COLORS['target'],
            linewidth=3, label='Target: 3x² + 2x + 1', zorder=3)
    ax.plot(x_vals, y_evolved, color=COLORS['evolved'],
            linewidth=2, linestyle='--', label='Evolved program', zorder=4)

    # Fill the gap between them
    y_target_arr = np.array(y_target)
    y_evolved_arr = np.array([y if not math.isnan(y) else y_target_arr[i]
                              for i, y in enumerate(y_evolved)])
    ax.fill_between(x_vals, y_target_arr, y_evolved_arr,
                    alpha=0.15, color='red', label='Approximation error')

    ax.set_xlabel('x')
    ax.set_ylabel('f(x)')
    ax.set_title('Best Evolved Program vs Target')
    ax.set_ylim(-30, 100)  # Clip extreme values for readability

    # Add expression text
    expr = best_genome.to_source()
    if len(expr) > 50:
        expr = expr[:47] + "..."
    ax.text(
        0.02, 0.97, f"f(x) = {expr}",
        transform=ax.transAxes,
        fontsize=8, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        wrap=True
    )
    ax.legend(loc='lower right', framealpha=0.9)


def plot_complexity(
    stats_history: list[GenerationStats],
    ax: plt.Axes,
) -> None:
    """
    Plot program complexity (average tree depth and size) over generations.

    Increasing complexity can indicate bloat.
    Hoist mutation and depth limits should keep this controlled.
    """
    generations = [s.generation for s in stats_history]
    mean_depth = [s.mean_depth for s in stats_history]
    mean_size = [s.mean_size for s in stats_history]

    ax2 = ax.twinx()

    line1, = ax.plot(generations, mean_depth, color=COLORS['depth'],
                     linewidth=2, label='Avg tree depth')
    line2, = ax2.plot(generations, mean_size, color='#e74c3c',
                      linewidth=2, linestyle='--', label='Avg tree size', alpha=0.8)

    # Mark max depth limit
    from genome import MAX_DEPTH
    ax.axhline(y=MAX_DEPTH, color=COLORS['depth'], linestyle=':',
               alpha=0.5, label=f'Max depth ({MAX_DEPTH})')

    ax.set_xlabel('Generation')
    ax.set_ylabel('Average Tree Depth', color=COLORS['depth'])
    ax2.set_ylabel('Average Tree Size (nodes)', color='#e74c3c')
    ax.set_title('Program Complexity Over Generations')

    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc='upper right', framealpha=0.9)


def plot_mutation_rate(
    mutation_rates: list[float],
    ax: plt.Axes,
) -> None:
    """
    Plot the adaptive mutation rate trace over generations.
    """
    generations = list(range(len(mutation_rates)))

    ax.fill_between(generations, mutation_rates, alpha=0.15, color=COLORS['mut_rate'])
    ax.plot(generations, mutation_rates, color=COLORS['mut_rate'],
            linewidth=2, label='Mutation rate')

    ax.set_xlabel('Generation')
    ax.set_ylabel('Mutation Rate')
    ax.set_title('Adaptive Mutation Rate')
    ax.set_ylim(0, 1.0)
    ax.legend(loc='upper right', framealpha=0.9)


# ─── Combined Dashboard ────────────────────────────────────────────────────────

def create_evolution_dashboard(
    stats_history: list[GenerationStats],
    best_genome: Optional[Genome],
    interpreter: Interpreter,
    mutation_rates: Optional[list[float]] = None,
    save_path: Optional[str] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Create a comprehensive 6-panel evolution dashboard.

    Panels:
      [1] Fitness over generations
      [2] Population diversity
      [3] Best program vs target
      [4] Program complexity
      [5] Mutation rate (if available)
      [6] Summary statistics table

    Args:
        stats_history: Per-generation stats list.
        best_genome: The all-time best genome.
        interpreter: For evaluating the best genome.
        mutation_rates: List of mutation rates per generation (optional).
        save_path: File path to save the figure.
        show: Whether to call plt.show().

    Returns:
        The matplotlib Figure object.
    """
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        'Genetic Programming — Symbolic Regression Dashboard\n'
        'Target: f(x) = 3x² + 2x + 1',
        fontsize=14, fontweight='bold', y=0.98
    )

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])   # Fitness evolution
    ax2 = fig.add_subplot(gs[0, 1])   # Diversity
    ax3 = fig.add_subplot(gs[0, 2])   # Program fit vs target
    ax4 = fig.add_subplot(gs[1, 0])   # Complexity
    ax5 = fig.add_subplot(gs[1, 1])   # Mutation rate
    ax6 = fig.add_subplot(gs[1, 2])   # Summary table

    # ── Panel 1: Fitness ──────────────────────────────────────────────────────
    plot_fitness_evolution(stats_history, ax1, log_scale=True)

    # ── Panel 2: Diversity ────────────────────────────────────────────────────
    plot_diversity(stats_history, ax2)

    # ── Panel 3: Program Fit ──────────────────────────────────────────────────
    if best_genome is not None:
        plot_program_fit(best_genome, interpreter, ax3)
    else:
        ax3.text(0.5, 0.5, 'No valid program evolved',
                 ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Best Evolved Program vs Target')

    # ── Panel 4: Complexity ───────────────────────────────────────────────────
    plot_complexity(stats_history, ax4)

    # ── Panel 5: Mutation Rate ────────────────────────────────────────────────
    if mutation_rates:
        plot_mutation_rate(mutation_rates[:len(stats_history)], ax5)
    else:
        ax5.text(0.5, 0.5, 'No mutation rate data', ha='center', va='center',
                 transform=ax5.transAxes, color='gray')
        ax5.set_title('Adaptive Mutation Rate')

    # ── Panel 6: Summary Table ────────────────────────────────────────────────
    _draw_summary_table(stats_history, best_genome, ax6)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        print(f"\n  → Dashboard saved to: {save_path}")

    if show:
        plt.show()

    return fig


def _draw_summary_table(
    stats_history: list[GenerationStats],
    best_genome: Optional[Genome],
    ax: plt.Axes,
) -> None:
    """Draw a summary statistics table in the given axes."""
    ax.axis('off')

    if not stats_history:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                transform=ax.transAxes)
        return

    last_stats = stats_history[-1]
    first_stats = stats_history[0]
    best_stats = min(stats_history, key=lambda s: s.best_fitness)

    # Build table data
    rows = [
        ['Metric', 'Value'],
        ['Total Generations', str(len(stats_history))],
        ['Initial Best Fitness', f'{first_stats.best_fitness:.4f}'],
        ['Final Best Fitness', f'{last_stats.best_fitness:.8f}'],
        ['Overall Best Fitness', f'{best_stats.best_fitness:.8f}'],
        ['Best Gen Found', str(best_stats.generation)],
        ['Final Diversity', f'{last_stats.diversity:.1%}'],
        ['Final Avg Depth', f'{last_stats.mean_depth:.1f}'],
        ['Final Avg Size', f'{last_stats.mean_size:.1f}'],
        ['Program Depth', str(best_genome.depth() if best_genome else '?')],
        ['Program Size', str(best_genome.size() if best_genome else '?')],
    ]

    if best_genome:
        expr = best_genome.to_source()
        # Wrap long expressions
        if len(expr) > 35:
            expr = expr[:32] + '...'
        rows.append(['Best Expression', expr])

    col_labels = rows[0]
    data = rows[1:]

    table = ax.table(
        cellText=data,
        colLabels=col_labels,
        loc='center',
        cellLoc='left',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)

    # Style the header row
    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Alternate row colors
    for i in range(len(data)):
        for j in range(len(col_labels)):
            if i % 2 == 0:
                table[i + 1, j].set_facecolor('#ecf0f1')

    ax.set_title('Evolution Summary', fontweight='bold', pad=10)


# ─── Live Progress Plot ───────────────────────────────────────────────────────

class LivePlotter:
    """
    Optional real-time fitness plotting during evolution.

    Displays a live updating plot as generations progress.
    Note: Requires an interactive matplotlib backend.
    """

    def __init__(self, update_interval: int = 5):
        """
        Args:
            update_interval: Redraw the plot every N generations.
        """
        self.update_interval = update_interval
        self._fitness_history = []
        self._gen_history = []

    def update(self, generation: int, stats: GenerationStats, engine) -> None:
        """Called as a callback during evolution."""
        self._fitness_history.append(stats.best_fitness)
        self._gen_history.append(generation)
        # In interactive mode, we could draw here; skipped for batch mode
