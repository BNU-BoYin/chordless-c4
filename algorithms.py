"""Core algorithms for chordless 4-cycles on simple undirected NetworkX graphs."""

import math
import random

import networkx as nx
import numpy as np
import scipy.sparse as sp
from llvmlite import ir
from numba import njit, prange, types
from numba.extending import intrinsic
from scipy import stats


def require(condition, message):
    if not condition:
        raise ValueError(message)


# Algorithm 1. Hybrid CSR / bitset counting.
@intrinsic
def popcount64(typingctx, value):
    """Count set bits using LLVM's 64-bit intrinsic."""
    signature = types.uint64(types.uint64)

    def codegen(context, builder, sig, args):
        function = builder.module.declare_intrinsic("llvm.ctpop", [ir.IntType(64)])
        return builder.call(function, args)

    return signature, codegen


@njit(parallel=True, cache=False)
def count_chunk(adjacency, bits, indptr, indices, u, v, start, stop, result):
    r"""Count edges between the exclusive neighborhoods of a and b."""
    words = bits.shape[1]
    for i in prange(start, stop):
        a, b = u[i], v[i]
        if indptr[a + 1] - indptr[a] > indptr[b + 1] - indptr[b]:
            a, b = b, a
        right = bits[b].copy()
        for w in range(words):
            right[w] &= ~bits[a, w]
        right[a // 64] &= ~(np.uint64(1) << np.uint64(a % 64))
        total = np.int64(0)
        for ix in range(indptr[a], indptr[a + 1]):
            x = indices[ix]
            if x == b or adjacency[b, x]:
                continue
            # Scan short lists directly and intersect packed words otherwise.
            if indptr[x + 1] - indptr[x] < words:
                for iy in range(indptr[x], indptr[x + 1]):
                    y = indices[iy]
                    if y != a and adjacency[b, y] and not adjacency[a, y]:
                        total += 1
            else:
                for w in range(words):
                    total += np.int64(popcount64(bits[x, w] & right[w]))
        result[i] = total


def prepare_graph(adjacency):
    adjacency = np.asarray(adjacency, dtype=np.bool_, order="C")
    if not np.array_equal(adjacency, adjacency.T) or np.any(adjacency.diagonal()):
        raise ValueError("Expected symmetric adjacency with a zero diagonal.")
    n = len(adjacency)
    csr = sp.csr_matrix(adjacency)
    u, v = sp.triu(csr, k=1, format="csr").nonzero()
    packed = np.packbits(adjacency, axis=1, bitorder="little")
    padded = np.zeros((n, ((n + 63) // 64) * 8), dtype=np.uint8)
    padded[:, : packed.shape[1]] = packed
    bits = padded.view("<u8").astype(np.uint64, copy=False)
    return adjacency, bits, csr.indptr, csr.indices, u, v


def graph_csr(graph):
    require(
        not graph.is_directed()
        and not graph.is_multigraph()
        and not nx.number_of_selfloops(graph),
        "Expected a simple undirected graph.",
    )
    if not len(graph):
        return sp.csr_matrix((0, 0), dtype=bool)
    csr = nx.to_scipy_sparse_array(graph, format="csr", dtype=bool, weight=None)
    csr.sort_indices()
    return csr


def count_c4(graph):
    """Return ({(u, v): count}, total). Each edge appears once in node iteration order.
    The boolean adjacency matrix uses O(N^2) memory.
    """
    nodes = list(graph)
    adjacency, bits, ptr, idx, u, v = prepare_graph(graph_csr(graph).toarray())
    counts = np.empty(len(u), dtype=np.int64)
    count_chunk(adjacency, bits, ptr, idx, u, v, 0, len(u), counts)
    total, remainder = divmod(sum(map(int, counts)), 4)
    if remainder:
        raise ArithmeticError("Edge counts must sum to a multiple of four.")
    return {(nodes[i], nodes[j]): int(k) for i, j, k in zip(u, v, counts)}, total


# Algorithm 2. Exact edge budgets for BA, CBA and TSF.
def growth_budgets(n, m, rng):
    """Distribute the remaining edges across growth steps after seeding a clique."""
    s = 2
    while s < n:
        remaining = m - s * (s - 1) // 2
        if remaining >= n - s and math.ceil(remaining / (n - s)) <= s:
            break
        s += 1
    require(s < n, "No feasible seed clique for this edge budget.")
    base, extras = divmod(m - s * (s - 1) // 2, n - s)
    budgets = [base] * (n - s)
    for index in rng.sample(range(n - s), extras):
        budgets[index] += 1
    require(
        all(1 <= b <= s + i for i, b in enumerate(budgets)),
        "Step budget exceeds available vertices.",
    )
    return s, budgets


def matched_growth(n, m, seed, ms=0):

    rng = random.Random(seed)
    s, budgets = growth_budgets(n, m, rng)
    neighbors = [set() for _ in range(n)]
    repeated = []
    graph = nx.complete_graph(s)
    graph.add_nodes_from(range(s, n))
    for a, b in graph.edges():
        neighbors[a].add(b)
        neighbors[b].add(a)
        repeated.extend((a, b))
    for node, budget in enumerate(budgets, s):
        anchors = set()
        anchor_count = max(1, math.ceil(budget / (ms + 1))) if ms else budget
        while len(anchors) < anchor_count:
            anchors.add(rng.choice(repeated))
        targets = anchors.copy()
        if ms:
            for anchor in sorted(anchors):
                available = sorted(neighbors[anchor] - targets)
                take = min(ms, len(available), budget - len(targets))
                chosen = rng.sample(available, take)
                targets.update(chosen)
        while len(targets) < budget:
            targets.add(rng.choice(repeated))
        for target in sorted(targets):
            graph.add_edge(node, target)
            neighbors[node].add(target)
            neighbors[target].add(node)
            repeated.extend((node, target))
    require(graph.number_of_edges() == m, "Growth edge budget mismatch.")

    return graph


def allocate_intra_edges(sizes, budget):
    """Cap proportional shares and round by largest remainder."""
    capacity = sizes * (sizes - 1) // 2
    if not 0 <= budget <= int(capacity.sum()):
        raise ValueError(
            f"Requested {budget:,} internal edges, capacity {capacity.sum():,}."
        )
    allocation = np.zeros_like(sizes)
    active = np.flatnonzero(capacity)
    while budget:
        share, remainder = np.divmod(budget * sizes[active], sizes[active].sum())
        saturated = share >= capacity[active]
        if saturated.any():
            full = active[saturated]
            allocation[full] = capacity[full]
            budget -= int(capacity[full].sum())
            active = active[~saturated]
            continue
        allocation[active] = share
        leftover = budget - int(share.sum())
        order = np.argsort(-remainder, kind="stable")
        allocation[active[order[:leftover]]] += 1
        break
    return allocation


def sample_gkk(size, budget, alpha, rng):
    """Sample distinct edges with probabilities proportional to endpoint weight products."""
    if budget == 0:
        return np.empty((0, 2), dtype=np.int64)
    capacity = size * (size - 1) // 2
    weight = np.arange(1, size + 1, dtype=np.float64) ** -alpha
    if budget * 4 > capacity:
        u, v = np.triu_indices(size, k=1)
        if budget == capacity:
            return np.column_stack((u, v))
        # Exponential arrival times implement weighted sampling without replacement.
        arrival = rng.exponential(size=capacity) / weight[u] / weight[v]
        chosen = np.argpartition(arrival, budget - 1)[:budget]
        return np.column_stack((u[chosen], v[chosen]))

    cdf = np.cumsum(weight)
    edges = set()
    while len(edges) < budget:
        batch = min(65536, 2 * (budget - len(edges)))
        endpoints = np.searchsorted(cdf, rng.random((batch, 2)) * cdf[-1], side="right")
        endpoints.sort(axis=1)
        for u, v in endpoints:
            if u != v:
                edges.add((int(u), int(v)))
                if len(edges) == budget:
                    break
    return np.asarray(sorted(edges), dtype=np.int64)


def generate_tsf(n, m, communities, interedges, exponent, seed):
    """Tribal scale-free model (Deng et al., DOI 10.1038/s41467-026-70369-4)."""
    require(1 <= communities <= n, "Expected 1 <= communities <= n.")
    require(
        n >= 4 and 0 < m <= n * (n - 1) // 2,
        "Expected n >= 4 and a valid positive edge count.",
    )
    require(
        np.isfinite(exponent) and exponent > 2,
        "The exponent must exceed 2 so that alpha < 1.",
    )
    require(
        interedges >= 1 or communities == 1,
        "Each community link requires at least one edge.",
    )
    cross_budget = interedges * (communities - 1)
    require(
        0 <= cross_budget <= m,
        f"Cross-community budget {cross_budget:,} exceeds total {m:,}.",
    )
    intra_budget = m - cross_budget
    rng = np.random.default_rng(seed)
    for _ in range(128):
        sizes = 1 + rng.multinomial(
            n - communities, np.full(communities, 1 / communities)
        )
        order = rng.permutation(communities)
        links = [
            (int(order[rng.integers(i)]), int(order[i])) for i in range(1, communities)
        ]
        if intra_budget <= int((sizes * (sizes - 1) // 2).sum()) and all(
            interedges <= int(sizes[a]) * int(sizes[b]) for a, b in links
        ):
            break
    else:
        raise ValueError("No feasible community partition found in 128 attempts.")

    alpha = 1 / (exponent - 1)
    budgets = allocate_intra_edges(sizes, intra_budget)
    offsets = np.r_[0, sizes.cumsum()]
    edges = [
        sample_gkk(int(size), int(budget), alpha, rng) + offsets[i]
        for i, (size, budget) in enumerate(zip(sizes, budgets))
    ]
    for a, b in links:
        width = int(sizes[b])
        pairs = rng.choice(int(sizes[a]) * width, size=interedges, replace=False)
        u, v = np.divmod(pairs, width)
        edges.append(np.column_stack((u + offsets[a], v + offsets[b])))
    u, v = np.concatenate(edges).T

    graph = nx.empty_graph(n)
    graph.add_edges_from(zip(map(int, u), map(int, v)))
    require(graph.number_of_edges() == m, "TSF edge budget mismatch.")
    return graph


def generate_model(
    n, m, model, seed, *, ms=3, communities=5, interedges=5, exponent=2.5
):
    """Generate an unweighted graph with nodes 0..n-1 and exactly m edges."""
    require(2 <= n and 0 <= m <= n * (n - 1) // 2, "Invalid node or edge count.")
    if model in ("BA", "CBA"):
        require(ms >= 0, "ms must be nonnegative.")
        if n == 2 and m == 1:
            return nx.complete_graph(2)
        return matched_growth(n, m, seed, ms if model == "CBA" else 0)
    if model == "TSF":
        return generate_tsf(n, m, communities, interedges, exponent, seed)
    raise ValueError("Expected BA, CBA or TSF.")


# Algorithm 3. Exact G(n,m) expectations, BFS sums and Holm correction.
@njit(parallel=True, cache=False)
def triangle_counts(indptr, indices, u, v):
    result = np.zeros(len(u), dtype=np.int64)
    for edge in prange(len(u)):
        a, b = u[edge], v[edge]
        i, j = indptr[a], indptr[b]
        count = 0
        while i < indptr[a + 1] and j < indptr[b + 1]:
            left, right = indices[i], indices[j]
            if left == right:
                count += 1
                i += 1
                j += 1
            elif left < right:
                i += 1
            else:
                j += 1
        result[edge] = count
    return result


@njit(parallel=True, cache=False)
def distance_sums(indptr, indices, sources):
    """Sum finite distances from each source without storing all pairwise distances."""
    n = len(indptr) - 1
    sums = np.zeros(len(sources), dtype=np.int64)
    for i in prange(len(sources)):
        distance = np.full(n, -1, dtype=np.int32)
        queue = np.empty(n, dtype=np.int32)
        source = sources[i]
        distance[source] = 0
        queue[0] = source
        head, tail, total = 0, 1, np.int64(0)
        while head < tail:
            u = queue[head]
            head += 1
            next_distance = distance[u] + 1
            for pos in range(indptr[u], indptr[u + 1]):
                v = indices[pos]
                if distance[v] == -1:
                    distance[v] = next_distance
                    queue[tail] = v
                    tail += 1
                    total += next_distance
        sums[i] = total
    return sums


def er_expectations(n, m):

    L = n * (n - 1) // 2
    require(n >= 4 and 0 < m <= L, "Expected n >= 4 and 0 < m <= n(n-1)/2.")

    def fall(a, k):
        return math.prod(range(a - k + 1, a + 1)) if a >= k else 0

    # Conditional probabilities of one and two other edges given the focal edge.
    p = (m - 1) / (L - 1)
    q = fall(m - 1, 2) / fall(L - 1, 2)
    return dict(
        mean_P=1 + 2 * (n - 2) * p + (n - 2) ** 2 * q,
        mean_T=(n - 2) * q,
        mean_d_C4=(n - 2) * (n - 3) * fall(m - 1, 3) * fall(L - m, 2) / fall(L - 1, 5),
    )


def edge_means(csr, observed=False):
    n = csr.shape[0]
    u, v = sp.triu(csr, k=1, format="csr").nonzero()
    degree = np.diff(csr.indptr).astype(np.float64)
    left, right = degree[u], degree[v]
    distances = distance_sums(csr.indptr, csr.indices, np.arange(n))
    means = dict(
        mean_eta=float(np.mean(np.maximum(left, right) / np.minimum(left, right))),
        mean_B=sum(map(int, distances)) / (n * (n - 1) * len(u)),
    )
    if observed:
        means.update(
            mean_P=float(np.mean(left * right)),
            mean_T=float(triangle_counts(csr.indptr, csr.indices, u, v).mean()),
        )
    return means


def relative_excess(graph, network_id, seed=20261107, *, total_c4=None):
    """Pass the verified total from count_c4 to avoid repeating Algorithm 1."""
    csr = graph_csr(graph)
    n, m = len(graph), graph.number_of_edges()
    baseline = er_expectations(n, m)
    require(
        min(baseline.values()) > 0, "Relative excess is undefined for a zero baseline."
    )
    if total_c4 is None:
        _, total_c4 = count_c4(graph)
    observed = edge_means(csr, observed=True)
    observed["mean_d_C4"] = 4 * total_c4 / m
    er_seed = int(np.random.SeedSequence([seed, network_id, 0]).generate_state(1)[0])
    baseline.update(edge_means(graph_csr(nx.gnm_random_graph(n, m, seed=er_seed))))
    return {key: observed[key] / value - 1 for key, value in baseline.items()}


def correlations(rows):
    """Compare relative_excess rows across networks. Undefined tests return None."""
    rows = list(rows)
    x = np.array([r["mean_d_C4"] for r in rows])
    results = {}
    for name, test in (
        ("pearson", stats.pearsonr),
        ("spearman", stats.spearmanr),
        ("kendall_tau_b", stats.kendalltau),
    ):
        family = {}
        for key in ("mean_P", "mean_T", "mean_eta", "mean_B"):
            y = np.array([r[key] for r in rows])
            require(np.isfinite(x).all() and np.isfinite(y).all(), "Nonfinite input.")
            if len(rows) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
                family[key] = None
                continue
            options = (
                {"variant": "b", "method": "asymptotic"}
                if name == "kendall_tau_b"
                else {}
            )
            coef, p = test(x, y, alternative="two-sided", **options)
            family[key] = dict(coefficient=float(coef), p=float(p))
        valid = sorted(
            (r for r in family.values() if r is not None), key=lambda r: r["p"]
        )
        previous = 0.0
        for rank, row in enumerate(valid):
            previous = max(previous, min(1.0, (len(valid) - rank) * row["p"]))
            row["p_holm"] = previous
        results[name] = family
    return results
