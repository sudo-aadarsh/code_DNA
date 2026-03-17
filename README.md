# Genetic Programming — Symbolic Regression Engine

> Programs that write themselves through evolution.

A research-quality implementation of **Genetic Programming (GP)** in Python,
using Abstract Syntax Trees to evolve programs that automatically discover
mathematical equations from data.

---

## What Is Genetic Programming?

Genetic Programming is an evolutionary computation technique where **programs
are treated as organisms** that evolve over generations.

Inspired by Darwinian natural selection:

| Biology | Genetic Programming |
|---------|---------------------|
| Organism | Program / function |
| DNA | AST expression tree |
| Mutation | Random tree modification |
| Crossover | Subtree swapping between programs |
| Fitness | How well the program solves the problem |
| Selection | Better programs reproduce more |
| Generations | Iterations of the algorithm |

Over many generations, programs that better solve the target problem are
selected and combined, while poor programs die off. The result is an
automatically discovered algorithm.

---

## Project Structure

```
genetic_programming/
├── genome.py          AST-based program representation (DNA)
├── interpreter.py     Safe sandboxed execution engine
├── mutation.py        Mutation operators (subtree, point, hoist, ...)
├── crossover.py       Crossover operators (subtree, one-point, uniform)
├── population.py      Population management + selection + elitism
├── fitness.py         Symbolic regression fitness function (MSE)
├── evolution.py       Main evolutionary loop + EvolutionEngine
├── visualization.py   Matplotlib charts and evolution dashboard
├── main.py            Entry point and CLI
└── README.md          This file
```

---

## The Problem: Symbolic Regression

The system is tasked with **discovering** this equation from data alone:

```
f(x) = 3x² + 2x + 1
```

The GP system is given:
- Input values: x ∈ [-5, 5]
- Output values: f(x) for each x
- Allowed operations: `+`, `-`, `*`, `/`, `sin`, `cos`, constants, variable `x`

It must evolve a program that maps x → f(x) with minimal error.

---

## Architecture Overview

```
main.py
  └── EvolutionEngine (evolution.py)
        ├── Population (population.py)
        │     └── Genome[] (genome.py)
        │           └── AST Expression Tree
        ├── Interpreter (interpreter.py)
        │     ├── ASTValidator (safety check)
        │     └── Sandboxed exec()
        ├── Fitness Evaluation (fitness.py)
        │     └── MSE over test inputs
        ├── Selection
        │     └── Tournament Selection
        ├── Crossover (crossover.py)
        │     ├── Subtree Crossover (70%)
        │     ├── One-Point Crossover (20%)
        │     └── Uniform Crossover (10%)
        ├── Mutation (mutation.py)
        │     ├── Subtree Mutation (35%)
        │     ├── Point Mutation (25%)
        │     ├── Constant Mutation (20%)
        │     ├── Operator Mutation (12%)
        │     └── Hoist Mutation (8%)
        └── MutationController (adaptive rate)
```

---

## Evolutionary Algorithm Steps

Each generation follows this pipeline:

```
1. EVALUATE      → Compute MSE fitness for each program
2. STATISTICS    → Track best, mean, diversity, complexity
3. ELITE         → Preserve the top N programs unchanged
4. SELECT        → Tournament selection to pick parents
5. CROSSOVER     → Swap subtrees between parent programs
6. MUTATE        → Randomly alter offspring programs
7. REPLACE       → New generation replaces old
8. DIVERSITY     → Inject fresh individuals if diversity drops
9. ADAPT         → Adjust mutation rate based on progress
10. REPEAT       → Until convergence or max generations
```

---

## Program Representation

Programs are stored as **Python AST nodes**, not strings.

Example: the expression `3*x**2 + 2*x + 1` is represented as:

```
BinOp(
  left=BinOp(
    left=BinOp(
      left=Constant(3),
      op=Mult,
      right=BinOp(left=Name('x'), op=Mult, right=Name('x'))
    ),
    op=Add,
    right=BinOp(left=Constant(2), op=Mult, right=Name('x'))
  ),
  op=Add,
  right=Constant(1)
)
```

Using ASTs (instead of raw strings) ensures:
- Mutations produce syntactically valid programs
- Crossover occurs at structurally meaningful points
- Security: programs can be validated before execution

---

## Safety Model

Evolved programs are **untrusted code**. The sandbox ensures:

- ✅ Only `math.sin`, `math.cos`, etc. are allowed
- ✅ Only variable `x` and constants are allowed
- ✅ Only `+`, `-`, `*`, `/` operations
- ❌ No imports (except `math`)
- ❌ No file access
- ❌ No system calls
- ❌ No loops or conditionals
- ❌ No builtins

Validation happens at the AST level before any execution.

---

## Advanced Features

| Feature | Implementation |
|---------|---------------|
| **Adaptive Mutation Rate** | `MutationController` — increases when stagnant, decreases when improving |
| **Diversity Preservation** | Injects fresh random individuals when diversity < 15% |
| **Bloat Control** | Depth limit + complexity penalty in fitness + hoist mutation |
| **Elitism** | Top 5 individuals carried unchanged to next generation |
| **Multiple Crossover Types** | Subtree, one-point, uniform — selected probabilistically |
| **Multiple Mutation Types** | 5 operators with weighted random selection |
| **Program Sandboxing** | AST validation + restricted exec namespace |
| **Ramped Half-and-Half Init** | Diverse initial population (Koza method) |

---

## Installation

```bash
# Clone or download the project
cd genetic_programming

# Install dependencies
pip install numpy matplotlib

# Run with defaults
python main.py
```

**Requirements:**
- Python 3.10+
- numpy
- matplotlib

---

## Usage

### Basic run (default settings):
```bash
python main.py
```

### Longer evolution:
```bash
python main.py --generations 100 --population 200
```

### Reproducible run with fixed seed:
```bash
python main.py --seed 42
```

### High-pressure selection (bigger tournament):
```bash
python main.py --tournament-size 10
```

### Batch run without plot:
```bash
python main.py --no-plot --quiet
```

### All options:
```bash
python main.py --help
```

---

## Example Output

```
──────────────────────────────────────────────────────────────────────
  Genetic Programming — Symbolic Regression
  Target: f(x) = 3x² + 2x + 1
  Population: 100 | Max Generations: 50
──────────────────────────────────────────────────────────────────────

  Gen   0 | Best:   5432.87 | Mean:  18234.12 | Div: 98.00% | Mut: 0.30 | Depth: 3.4
  Gen   1 | Best:   2341.22 | Mean:  12421.87 | Div: 95.00% | Mut: 0.32 | Depth: 3.6
  ...
  Gen  35 | Best:      0.42 | Mean:    128.44 | Div: 42.00% | Mut: 0.18 | Depth: 4.1
  Gen  40 | Best:      0.00 | Mean:     52.11 | Div: 38.00% | Mut: 0.14 | Depth: 4.3

  ✓ Converged at generation 42! Fitness = 0.00003241

══════════════════════════════════════════════════════════════════════
  FINAL DISCOVERED EQUATION
══════════════════════════════════════════════════════════════════════

  f(x) = 3.0 * x * x + 2.0 * x + 1.0

  Fitness (MSE): 0.00003241
  Tree depth:    4
  Tree size:     9 nodes

  Sample Predictions (vs Target: 3x² + 2x + 1):
         x |       Target |    Predicted |      Error
  --------+--------------+--------------+----------
      -3.0 |      22.0000 |      22.0001 |   0.000100
      -2.0 |       9.0000 |       9.0001 |   0.000100
      -1.0 |       2.0000 |       2.0001 |   0.000100
       0.0 |       1.0000 |       1.0001 |   0.000100
       1.0 |       6.0000 |       6.0001 |   0.000100
       2.0 |      17.0000 |      17.0001 |   0.000100
       3.0 |      34.0000 |      34.0001 |   0.000100

  Result Quality: ⭐⭐⭐ EXCELLENT — Near-perfect symbolic regression!
```

---

## Visualization Dashboard

The system generates a 6-panel dashboard (`evolution_dashboard.png`):

1. **Fitness Evolution** — Best and mean fitness over generations (log scale)
2. **Population Diversity** — Fraction of unique programs each generation
3. **Program Fit vs Target** — Visual comparison of discovered vs target function
4. **Program Complexity** — Average depth and size over generations
5. **Mutation Rate** — Adaptive mutation rate trace
6. **Summary Table** — Key statistics from the run

---

## How to Extend

**Change the target function** (in `fitness.py`):
```python
def target_function(x: float) -> float:
    return math.sin(x) + x**2  # Any function of x
```

**Add a new mutation operator** (in `mutation.py`):
```python
def my_mutation(genome: Genome) -> Genome:
    # ... implement mutation logic ...
    return new_genome

# Add to MUTATION_WEIGHTS dict
MUTATION_WEIGHTS['my_mutation'] = 0.10
```

**Change selection method** (in `evolution.py`):
```python
from population import fitness_proportional_selection
# Replace tournament_selection call
```

**Add new operations** (in `genome.py`):
```python
BINARY_OPS = [ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow]  # Add power
UNARY_FUNCS = ["sin", "cos", "tan", "sqrt"]                  # Add more math
```

---

## References

- Koza, J.R. (1992). *Genetic Programming: On the Programming of Computers by Means of Natural Selection*. MIT Press.
- Poli, R., Langdon, W.B., McPhee, N.F. (2008). *A Field Guide to Genetic Programming*. Lulu.com.
- Luke, S. (2013). *Essentials of Metaheuristics*. Lulu.com.

---

## License

MIT — Free to use, modify, and share for educational and research purposes.
# code_DNA
# code_DNA
# code_DNA
# code_DNA
