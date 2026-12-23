"""Benchmark tables for dpd-lab.  Run: python3 -m benchmarks.bench

Every number is exact (Fraction) unless printed as a rounded decimal.
Fixed seeds throughout; standard library only.
"""

import random
import time
from fractions import Fraction as F

from dpd.core import (
    complete_bipartite_metric, complete_metric, cycle_metric, dpd,
    grid_metric, gw, is_isomorphic, line_metric, path_metric,
    perm_accuracy, permuted, prism_metric, profile_matching_perm,
    random_graph_metric, random_line_metric, random_tree_metric,
    scaled, star_metric,
)


def dec(x, digits=4):
    return f"{float(x):.{digits}f}"


def table1_headline():
    print("== 1. K_{3,3} vs triangular prism (both 3-regular, diameter 2) ==")
    K, P = complete_bipartite_metric(3, 3), prism_metric()
    print(f"isomorphic: {is_isomorphic(K, P)}   GW = {gw(K, P)[0]}")
    for k in range(1, 5):
        v, _, nb = dpd(K, P, k)
        print(f"DPD_{k} = {v}   DPD_{k}/{k} = {v / k} ({dec(v / k)})"
              f"   optimal perms: {nb}")


def table2_census():
    print("\n== 2. Census: ratios DPD_k/k / GW, normalised monotonicity ==")
    gens = [("graph n=5", lambda rng: random_graph_metric(5, rng), 20, 7),
            ("tree  n=6", lambda rng: random_tree_metric(6, rng), 12, 11),
            ("line  n=6", lambda rng: random_line_metric(6, rng), 12, 11)]
    for name, gen, m, seed in gens:
        rng = random.Random(seed)
        sp = [gen(rng) for _ in range(m)]
        pairs = norm_viol = zero1 = zero2_noniso = iso = 0
        r1, r2 = [], []
        for i in range(m):
            for j in range(i + 1, m):
                X, Y = sp[i], sp[j]
                pairs += 1
                g = gw(X, Y)[0]
                d1 = dpd(X, Y, 1)[0]
                d2 = dpd(X, Y, 2)[0]
                norm_viol += d2 < 2 * d1
                zero1 += d1 == 0 and g > 0
                if is_isomorphic(X, Y):
                    iso += 1
                elif d2 == 0:
                    zero2_noniso += 1
                if g > 0:
                    r1.append(d1 / g)
                    r2.append(d2 / (2 * g))
        print(f"{name}: {pairs} pairs ({iso} isomorphic), "
              f"DPD1/GW avg {dec(sum(r1) / len(r1))} "
              f"min {dec(min(r1))} max {dec(max(r1))}; "
              f"(DPD2/2)/GW avg {dec(sum(r2) / len(r2))} "
              f"min {dec(min(r2))}; norm-monotone violations {norm_viol}; "
              f"DPD1=0<GW: {zero1}; DPD2=0 non-isomorphic: {zero2_noniso}")


def table3_families():
    print("\n== 3. Structured families n=6: GW, DPD_1, DPD_2/2 ==")
    fams = {"cycle": cycle_metric(6), "path": path_metric(6),
            "star": star_metric(6), "complete": complete_metric(6),
            "K33": complete_bipartite_metric(3, 3), "prism": prism_metric(),
            "grid2x3": grid_metric([(x, y) for x in range(3)
                                    for y in range(2)]),
            "line": line_metric([0, 1, 3, 6, 10, 15])}
    names = list(fams)
    exact1 = total = 0
    for a in names:
        for b in names:
            if a >= b:
                continue
            X, Y = fams[a], fams[b]
            g, d1, d2 = gw(X, Y)[0], dpd(X, Y, 1)[0], dpd(X, Y, 2)[0] / 2
            total += 1
            exact1 += d1 == g
            print(f"{a:>8} vs {b:<8} GW {str(g):>6}  DPD1 {str(d1):>6}  "
                  f"DPD2/2 {str(d2):>6}  ratios "
                  f"{dec(d1 / g, 3) if g else '-'} / "
                  f"{dec(d2 / g, 3) if g else '-'}")
    print(f"DPD_1 = GW exactly in {exact1}/{total} family pairs")


def table4_triangle():
    print("\n== 4. Triangle inequality census (graph metrics n=5) ==")
    rng = random.Random(3)
    sp = [random_graph_metric(5, rng) for _ in range(12)]
    cache = {}

    def val(i, j, kind):
        if (i, j, kind) not in cache:
            cache[(i, j, kind)] = gw(sp[i], sp[j])[0] if kind == "gw" \
                else dpd(sp[i], sp[j], kind)[0]
        return cache[(i, j, kind)]

    for kind in ("gw", 1, 2):
        viol = tot = 0
        for i in range(12):
            for j in range(12):
                for k in range(12):
                    if len({i, j, k}) < 3:
                        continue
                    tot += 1
                    viol += val(i, k, kind) > val(i, j, kind) + val(j, k, kind)
        print(f"{kind}: {viol} violations / {tot} triples")


def table5_matching():
    print("\n== 5. Point matching under jitter (grid n=6, 24 trials/level) ==")
    base = [(0, 0), (2, 0), (5, 1), (1, 4), (4, 5), (7, 4)]
    X = grid_metric(base)
    rng = random.Random(5)
    for eps in (F(0), F(1, 2), F(1), F(2)):
        acc = {"profile": F(0), "dpd2": F(0), "gw": F(0)}
        trials = 24
        for _ in range(trials):
            p = list(range(6))
            rng.shuffle(p)
            pts = [None] * 6
            for i, (x, y) in enumerate(base):
                pts[p[i]] = (F(x) + F(rng.randint(-2, 2)) * eps / 2,
                             F(y) + F(rng.randint(-2, 2)) * eps / 2)
            Y = grid_metric(pts)
            acc["profile"] += perm_accuracy(profile_matching_perm(X, Y), p)
            acc["dpd2"] += perm_accuracy(dpd(X, Y, 2)[1], p)
            acc["gw"] += perm_accuracy(gw(X, Y)[1], p)
        print(f"jitter eps={eps}: " + "  ".join(
            f"{k} {dec(v / trials, 3)}" for k, v in acc.items()))
    C = cycle_metric(6)
    Y = permuted(C, (2, 0, 4, 1, 5, 3))
    print(f"cycle6 vs permuted self: optimal-perm ties "
          f"DPD1 {dpd(C, Y, 1)[2]}, DPD2 {dpd(C, Y, 2)[2]}, "
          f"GW {gw(C, Y)[2]} (12 automorphisms)")


def table6_perturbations():
    print("\n== 6. Scaling, outlier, duplicated point ==")
    X, Y = path_metric(5), cycle_metric(5)
    print(f"path5 vs cycle5: GW {gw(X, Y)[0]}, DPD1 {dpd(X, Y, 1)[0]}, "
          f"DPD2/2 {dpd(X, Y, 2)[0] / 2}")
    for s in (F(1, 2), F(2), F(10)):
        print(f"  both scaled by {s}: GW {gw(scaled(X, s), scaled(Y, s))[0]}"
              f" (exactly {s}x)")
    A = line_metric([0, 1, 2, 3, 4, 100])
    B = line_metric([0, 1, 2, 3, 4, 5])
    Cc = line_metric([0, 2, 3, 4, 5, 100])
    print(f"far outlier moved 100->5: GW {gw(A, B)[0]}, "
          f"DPD1 {dpd(A, B, 1)[0]}, DPD2/2 {dpd(A, B, 2)[0] / 2}")
    print(f"same outlier, bulk shifted: GW {gw(A, Cc)[0]}, "
          f"DPD1 {dpd(A, Cc, 1)[0]}, DPD2/2 {dpd(A, Cc, 2)[0] / 2}")

    def dup(Z, i=0):
        idx = list(range(len(Z))) + [i]
        return [[Z[a][b] for b in idx] for a in idx]

    X6, Y6 = dup(X), dup(Y)
    print(f"point 0 duplicated in both (pseudometric): GW {gw(X6, Y6)[0]}, "
          f"DPD1 {dpd(X6, Y6, 1)[0]}, DPD2/2 {dpd(X6, Y6, 2)[0] / 2}")


def table7_convergence():
    print("\n== 7. Normalised hierarchy DPD_k/k approaching GW ==")
    examples = [("K33-prism", complete_bipartite_metric(3, 3), prism_metric()),
                ("cycle-star", cycle_metric(6), star_metric(6)),
                ("path-star", path_metric(6), star_metric(6))]
    for name, X, Y in examples:
        vals = [dpd(X, Y, k)[0] / k for k in range(1, 5)]
        print(f"{name}: GW {gw(X, Y)[0]} ({dec(gw(X, Y)[0])}); "
              f"DPD_k/k k=1..4: " +
              ", ".join(f"{v} ({dec(v)})" for v in vals))


def table8_cost():
    print("\n== 8. Exact-computation cost (wall time, this machine) ==")
    rng = random.Random(9)
    for n in (4, 5, 6, 7):
        X = random_tree_metric(n, rng)
        Y = random_tree_metric(n, rng)
        row = []
        for label, fn in (("GW", lambda: gw(X, Y)),
                          ("DPD1", lambda: dpd(X, Y, 1)),
                          ("DPD2", lambda: dpd(X, Y, 2))):
            t0 = time.perf_counter()
            fn()
            row.append(f"{label} {time.perf_counter() - t0:.3f}s")
        print(f"n={n}: " + "  ".join(row))


if __name__ == "__main__":
    t0 = time.perf_counter()
    table1_headline()
    table2_census()
    table3_families()
    table4_triangle()
    table5_matching()
    table6_perturbations()
    table7_convergence()
    table8_cost()
    print(f"\ntotal {time.perf_counter() - t0:.1f}s")
