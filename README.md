# Edge participation in chordless 4-cycles

This repository contains the three core algorithms from *Chordless 4-cycle edges follow power laws and form distinct backbones*. A chordless 4-cycle is a square with neither diagonal present. An edge's participation count is the number of such squares that contain it.

All three algorithms are in [algorithms.py](algorithms.py). The examples use synthetic graphs and run independently without external data.

## Installation

From the repository root, run the following command in a virtual environment. The versions in [requirements.txt](requirements.txt) were tested with Python 3.14.6.

```bash
python -m pip install -r requirements.txt
```

Run each Python example from the same directory. Use simple undirected NetworkX graphs without self-loops. Edge weights are ignored. The first call may take a few seconds while Numba compiles the parallel routines.

## Algorithm 1 · Count chordless 4-cycles

For each edge, `count_c4` finds neighbors exclusive to each endpoint and counts edges between the two sets. It scans short adjacency lists in compressed sparse row (CSR) format and intersects 64-bit bitsets for higher-degree vertices.

```python
import networkx as nx
from algorithms import count_c4

square = nx.cycle_graph(4)
counts, total = count_c4(square)
print(total, sorted(counts.values()))  # 1 [1, 1, 1, 1]
assert sum(counts.values()) == 4 * total

square.add_edge(0, 2)  # A diagonal disqualifies the square.
assert count_c4(square)[1] == 0
```

The dictionary stores each undirected edge once, including edges with zero participation. The implementation builds a dense Boolean adjacency matrix and packed bitsets, so memory use grows as $O(N^2)$.

## Algorithm 2 · Generate graphs with an exact edge budget

`generate_model` returns a graph with exactly `n` nodes and `m` edges. The three models allocate edges differently.

| Model | Mechanism |
| --- | --- |
| BA | Preferential attachment with a fixed edge budget for each growth step |
| CBA | Preferential attachment with up to `ms` triadic closures per anchor (default 3) |
| TSF | Tribal scale-free communities with rank-weighted internal edges and a tree of community links |

```python
from algorithms import generate_model

for model in ("BA", "CBA", "TSF"):
    graph = generate_model(n=100, m=250, model=model, seed=42)
    assert (graph.number_of_nodes(), graph.number_of_edges()) == (100, 250)
```

TSF defaults to `communities=5`, `interedges=5` edges per community link, and `exponent=2.5`. It preserves isolated vertices. Infeasible growth budgets or failure to find a suitable TSF partition raise `ValueError`.

## Algorithm 3 · Normalize edge metrics and compare networks

`relative_excess` compares each observed edge mean with its Erdős–Rényi $G(N,M)$ baseline and returns $S = \mathrm{observed}/\mathrm{baseline} - 1$. For example, a value of 0.5 means the observed mean is 50% above baseline.

- **Analytical baselines** cover chordless 4-cycle participation (`mean_d_C4`), endpoint degree product (`mean_P`), and triangle participation (`mean_T`).
- **One matched random graph** supplies the baselines for endpoint degree ratio (`mean_eta`) and edge betweenness (`mean_B`). Parallel breadth-first searches sum distances over reachable ordered pairs to compute mean edge betweenness exactly for each graph.

```python
from algorithms import correlations, generate_model, relative_excess

rows = []
for i in range(12):
    graph = generate_model(n=100, m=250, model="CBA", seed=i)
    rows.append(relative_excess(graph, network_id=i, seed=42))

results = correlations(rows)
print(results["spearman"]["mean_T"])  # coefficient, p, p_holm
```

Use a stable, distinct nonnegative `network_id` for each graph to reproduce its random baseline. If Algorithm 1 has already run on the same graph, pass `total_c4=total` to reuse its count. A zero analytical baseline makes relative excess undefined and raises `ValueError`.

`correlations` compares cycle participation excess with each of the other four excesses across networks. It reports Pearson, Spearman, and Kendall tau-b coefficients with two-sided p-values and applies Holm correction separately within each method. Tests with constant input or fewer than three networks return `None`.
