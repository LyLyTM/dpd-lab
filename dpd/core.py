"""Exact distance-profile distances (DPD) vs Gromov--Wasserstein on tiny spaces.

Motivated by Hur--Khoo--Wang, "Distance Profile Distance Hierarchy for
Gromov--Wasserstein" (arXiv:2612.37398).  Only the abstract was read, so the
definitions below are this lab's own explicit reconstruction, not the
authors' formal definitions, and none of their proofs or experiments are
reproduced.

Lab model (uniform measure, equal cardinality n, exact Fraction arithmetic):

* A space is an n x n distance matrix satisfying the metric axioms.
* GW(X, Y) = min over permutations p of (1/n^2) sum_{i,j} |X[i][j] - Y[p i][p j]|
  (the L1 Gromov--Wasserstein objective restricted to permutation couplings,
  which is exact for uniform measures of equal size up to the usual
  Birkhoff--von Neumann argument for this linear-in-each-argument cost --
  here it is simply the definition used throughout the lab).
* For a reference tuple t = (t_1, ..., t_k), the order-k profile of t in X
  is the empirical law, over a uniform random point x, of the vector
  (X[x][t_1], ..., X[x][t_k]) in R^k with the L1 ground metric.
* DPD_k(X, Y) = min over permutations p of the average, over all n^k
  reference tuples t, of W1(profile_X(t), profile_Y(p o t)), where W1 is
  the exact 1-Wasserstein distance between the two empirical laws.

Immediate consequences used as checks (proved in the README):
DPD_k is nondecreasing in k, and DPD_k <= k * GW, so DPD_k / k <= GW.
Whether the normalised hierarchy DPD_k / k is itself nondecreasing is
*not* implied and is measured empirically.
"""

from fractions import Fraction
from itertools import permutations, product
import random

F = Fraction


# --------------------------------------------------------------------------
# Basic validation and constructors
# --------------------------------------------------------------------------

def validate_metric(X, strict=True):
    """Check the metric axioms exactly.  strict=False allows pseudometrics
    (zero distance between distinct points, e.g. duplicated points)."""
    n = len(X)
    if n == 0 or any(len(row) != n for row in X):
        raise ValueError("distance matrix must be non-empty and square")
    for i in range(n):
        if X[i][i] != 0:
            raise ValueError("diagonal must be zero")
        for j in range(n):
            if X[i][j] != X[j][i]:
                raise ValueError("distance matrix must be symmetric")
            if X[i][j] < 0:
                raise ValueError("distances must be nonnegative")
            if strict and i != j and X[i][j] == 0:
                raise ValueError("distinct points must be at positive distance")
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if X[i][j] > X[i][k] + X[k][j]:
                    raise ValueError("triangle inequality violated")
    return True


def graph_metric(n, edges):
    """All-pairs shortest paths of an undirected weighted graph.

    edges: iterable of (i, j, weight) with Fraction-compatible weights."""
    INF = None
    d = [[F(0) if i == j else INF for j in range(n)] for i in range(n)]
    for i, j, w in edges:
        w = F(w)
        if d[i][j] is None or w < d[i][j]:
            d[i][j] = d[j][i] = w
    for k in range(n):
        for i in range(n):
            if d[i][k] is None:
                continue
            for j in range(n):
                if d[k][j] is None:
                    continue
                cand = d[i][k] + d[k][j]
                if d[i][j] is None or cand < d[i][j]:
                    d[i][j] = cand
    if any(d[i][j] is None for i in range(n) for j in range(n)):
        raise ValueError("graph is disconnected")
    return d


def cycle_metric(n):
    return graph_metric(n, [(i, (i + 1) % n, 1) for i in range(n)])


def path_metric(n):
    return graph_metric(n, [(i, i + 1, 1) for i in range(n - 1)])


def star_metric(n):
    return graph_metric(n, [(0, i, 1) for i in range(1, n)])


def complete_metric(n, w=F(1)):
    return [[F(0) if i == j else F(w) for j in range(n)] for i in range(n)]


def complete_bipartite_metric(a, b):
    edges = [(i, a + j, 1) for i in range(a) for j in range(b)]
    return graph_metric(a + b, edges)


def prism_metric():
    """Triangular prism: two triangles joined by a matching (3-regular)."""
    edges = [(0, 1, 1), (1, 2, 1), (2, 0, 1),
             (3, 4, 1), (4, 5, 1), (5, 3, 1),
             (0, 3, 1), (1, 4, 1), (2, 5, 1)]
    return graph_metric(6, edges)


def line_metric(positions):
    pos = [F(p) for p in positions]
    return [[abs(a - b) for b in pos] for a in pos]


def grid_metric(points):
    """Manhattan metric on integer/rational points."""
    pts = [(F(x), F(y)) for x, y in points]
    return [[abs(x1 - x2) + abs(y1 - y2) for x2, y2 in pts] for x1, y1 in pts]


def scaled(X, factor):
    f = F(factor)
    return [[f * v for v in row] for row in X]


def permuted(X, p):
    n = len(X)
    return [[X[p[i]][p[j]] for j in range(n)] for i in range(n)]


def random_graph_metric(n, rng, p_edge=F(1, 2)):
    """Random connected unweighted graph metric (spanning tree + extra edges)."""
    edges = set()
    for i in range(1, n):
        j = rng.randrange(i)
        edges.add((min(i, j), max(i, j)))
    for i in range(n):
        for j in range(i + 1, n):
            if F(rng.randrange(1000), 1000) < p_edge:
                edges.add((i, j))
    return graph_metric(n, [(i, j, 1) for i, j in sorted(edges)])


def random_tree_metric(n, rng, max_w=3):
    edges = []
    for i in range(1, n):
        j = rng.randrange(i)
        edges.append((i, j, rng.randint(1, max_w)))
    return graph_metric(n, edges)


def random_line_metric(n, rng, hi=10):
    pos = sorted(rng.sample(range(hi + 1), n))
    return line_metric(pos)


# --------------------------------------------------------------------------
# Exact assignment (Hungarian, O(n^3), Fraction-safe) and W1
# --------------------------------------------------------------------------

def hungarian(cost):
    """Min-cost perfect assignment for a square Fraction matrix.

    Returns (total_cost, assignment) with assignment[i] = column for row i.
    Classic potentials implementation; exact for rational costs."""
    n = len(cost)
    if n == 0:
        return F(0), []
    # Scale to integers when possible: exact and much faster than Fraction
    # potentials in the inner loop.
    from math import gcd
    den = 1
    for row in cost:
        for c in row:
            d = F(c).denominator
            den = den * d // gcd(den, d)
    if den > 1:
        scaled = [[int(F(c) * den) for c in row] for row in cost]
        total, assignment = hungarian(scaled)
        return F(total, den), assignment
    cost = [[int(c) for c in row] for row in cost]
    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)      # p[j] = row matched to column j (1-indexed)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [None] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = None
            j1 = 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if minv[j] is None or cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if delta is None or minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                elif minv[j] is not None:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [0] * n
    for j in range(1, n + 1):
        if p[j]:
            assignment[p[j] - 1] = j - 1
    total = sum(cost[i][assignment[i]] for i in range(n))
    return total, assignment


def hungarian_bruteforce(cost):
    """Independent oracle for hungarian() on tiny matrices."""
    n = len(cost)
    best = None
    best_p = None
    for p in permutations(range(n)):
        total = sum(cost[i][p[i]] for i in range(n))
        if best is None or total < best:
            best, best_p = total, list(p)
    return best, best_p


_W1_CACHE = {}


def w1_uniform(atoms_a, atoms_b):
    """Exact W1 between two empirical laws with equal atom counts.

    Atoms are tuples of Fractions; ground metric is L1."""
    m = len(atoms_a)
    if m != len(atoms_b) or m == 0:
        raise ValueError("atom counts must match and be positive")
    key = (tuple(sorted(atoms_a)), tuple(sorted(atoms_b)))
    hit = _W1_CACHE.get(key)
    if hit is not None:
        return hit
    cost = [[sum(abs(a[t] - b[t]) for t in range(len(a))) for b in atoms_b]
            for a in atoms_a]
    total, _ = hungarian(cost)
    value = F(total) / m
    _W1_CACHE[key] = value
    return value


def w1_1d_sorted(values_a, values_b):
    """Independent oracle: W1 on the line via sorted matching."""
    a = sorted(values_a)
    b = sorted(values_b)
    if len(a) != len(b):
        raise ValueError("sizes must match")
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


# --------------------------------------------------------------------------
# GW and DPD
# --------------------------------------------------------------------------

def gw_cost(X, Y, p):
    n = len(X)
    return sum(abs(X[i][j] - Y[p[i]][p[j]])
               for i in range(n) for j in range(n)) / (n * n)


def _int_scale(matrices):
    """Scale Fraction matrices to integers by a common denominator."""
    from math import gcd
    den = 1
    for M in matrices:
        for row in M:
            for c in row:
                d = F(c).denominator
                den = den * d // gcd(den, d)
    return den, [[[int(F(c) * den) for c in row] for row in M]
                 for M in matrices]


def gw(X, Y):
    """Exact GW (permutation couplings).  Returns (value, best_perm, n_best)."""
    n = len(X)
    if len(Y) != n:
        raise ValueError("spaces must have equal cardinality")
    den, (Xi, Yi) = _int_scale([X, Y])
    best = None
    best_p = None
    n_best = 0
    for p in permutations(range(n)):
        c = 0
        for i in range(n):
            Xi_row = Xi[i]
            Yi_row = Yi[p[i]]
            for j in range(n):
                c += abs(Xi_row[j] - Yi_row[p[j]])
        if best is None or c < best:
            best, best_p, n_best = c, p, 1
        elif c == best:
            n_best += 1
    return F(best, den * n * n), best_p, n_best


def profile_atoms(X, refs):
    """Empirical law of (d(x, refs_1), ..., d(x, refs_k)) over uniform x."""
    return [tuple(X[x][r] for r in refs) for x in range(len(X))]


def dpd_w1_matrix(X, Y, k):
    """W1 between every order-k profile of X and every one of Y.

    Returns (tuples, W) with W[a][b] for tuples[a] in X, tuples[b] in Y."""
    n = len(X)
    tuples = list(product(range(n), repeat=k))
    # Many reference tuples share the same profile law (e.g. in symmetric
    # graph metrics); compute W1 once per pair of distinct profile types.
    def types(Z):
        canon = []
        ids = {}
        assignment = []
        for t in tuples:
            key = tuple(sorted(profile_atoms(Z, t)))
            if key not in ids:
                ids[key] = len(canon)
                canon.append(key)
            assignment.append(ids[key])
        return canon, assignment

    canon_x, assign_x = types(X)
    canon_y, assign_y = types(Y)
    type_w = [[w1_uniform(list(ax), list(ay)) for ay in canon_y]
              for ax in canon_x]
    W = [[type_w[assign_x[a]][assign_y[b]] for b in range(len(tuples))]
         for a in range(len(tuples))]
    return tuples, W


def dpd(X, Y, k):
    """Exact DPD_k.  Returns (value, best_perm, n_best)."""
    n = len(X)
    if len(Y) != n:
        raise ValueError("spaces must have equal cardinality")
    if k < 1:
        raise ValueError("order k must be >= 1")
    tuples, W = dpd_w1_matrix(X, Y, k)
    index = {t: a for a, t in enumerate(tuples)}
    den, (Wi,) = _int_scale([W])
    best = None
    best_p = None
    n_best = 0
    for p in permutations(range(n)):
        total = 0
        for a, t in enumerate(tuples):
            total += Wi[a][index[tuple(p[r] for r in t)]]
        if best is None or total < best:
            best, best_p, n_best = total, p, 1
        elif total == best:
            n_best += 1
    return F(best, den * len(tuples)), best_p, n_best


def dpd_fixed_perm(X, Y, k, p):
    """DPD_k objective at a fixed permutation (no minimisation)."""
    n = len(X)
    tuples, W = dpd_w1_matrix(X, Y, k)
    index = {t: a for a, t in enumerate(tuples)}
    total = sum(W[a][index[tuple(p[r] for r in t)]]
                for a, t in enumerate(tuples))
    return total / len(tuples)


def is_isomorphic(X, Y):
    n = len(X)
    if len(Y) != n:
        return False
    for p in permutations(range(n)):
        if all(X[i][j] == Y[p[i]][p[j]] for i in range(n) for j in range(n)):
            return True
    return False


def profile_matching_perm(X, Y):
    """Point matching by order-1 profiles only (Hungarian on W1 matrix)."""
    n = len(X)
    tuples, W = dpd_w1_matrix(X, Y, 1)
    _, assignment = hungarian(W)
    return tuple(assignment)


def perm_accuracy(p, truth):
    """Fraction of points matched to their true counterpart.

    p maps X-index i to Y-index p[i]; truth[i] is the true Y-index of i."""
    return F(sum(1 for i in range(len(p)) if p[i] == truth[i]), len(p))
