import random
import unittest
from fractions import Fraction as F

from dpd.core import (
    complete_bipartite_metric, complete_metric, cycle_metric, dpd,
    dpd_fixed_perm, graph_metric, grid_metric, gw, hungarian,
    hungarian_bruteforce, is_isomorphic, line_metric, path_metric,
    perm_accuracy, permuted, prism_metric, profile_atoms,
    profile_matching_perm, random_graph_metric, random_tree_metric,
    scaled, star_metric, validate_metric, w1_1d_sorted, w1_uniform,
)


class TestHungarianAndW1(unittest.TestCase):
    def test_hungarian_matches_bruteforce_oracle(self):
        rng = random.Random(1)
        for n in range(1, 7):
            for _ in range(40):
                cost = [[F(rng.randint(0, 9), rng.choice([1, 2, 3]))
                         for _ in range(n)] for _ in range(n)]
                total, assignment = hungarian(cost)
                self.assertEqual(total, hungarian_bruteforce(cost)[0])
                self.assertEqual(sorted(assignment), list(range(n)))
                self.assertEqual(
                    sum(cost[i][assignment[i]] for i in range(n)), total)

    def test_w1_1d_matches_sorted_oracle(self):
        rng = random.Random(2)
        for _ in range(60):
            a = [(F(rng.randint(0, 20), 4),) for _ in range(7)]
            b = [(F(rng.randint(0, 20), 4),) for _ in range(7)]
            self.assertEqual(w1_uniform(a, b),
                             w1_1d_sorted([x[0] for x in a], [x[0] for x in b]))

    def test_w1_identical_laws_zero(self):
        atoms = [(F(0), F(1)), (F(2), F(0)), (F(1), F(1))]
        self.assertEqual(w1_uniform(atoms, list(reversed(atoms))), 0)

    def test_w1_rejects_mismatched_counts(self):
        with self.assertRaises(ValueError):
            w1_uniform([(F(0),)], [(F(0),), (F(1),)])


class TestSpaces(unittest.TestCase):
    def test_constructors_are_metrics(self):
        for X in [cycle_metric(6), path_metric(6), star_metric(6),
                  complete_metric(5), complete_bipartite_metric(3, 3),
                  prism_metric(), line_metric([0, 1, 3, 6]),
                  grid_metric([(0, 0), (2, 1), (5, 5)])]:
            self.assertTrue(validate_metric(X))

    def test_validate_rejects_triangle_violation(self):
        bad = [[F(0), F(1), F(10)], [F(1), F(0), F(1)], [F(10), F(1), F(0)]]
        with self.assertRaises(ValueError):
            validate_metric(bad)

    def test_graph_metric_disconnected_raises(self):
        with self.assertRaises(ValueError):
            graph_metric(3, [(0, 1, 1)])

    def test_profile_atoms_shape(self):
        X = cycle_metric(6)
        atoms = profile_atoms(X, (0, 3))
        self.assertEqual(len(atoms), 6)
        self.assertTrue(all(len(a) == 2 for a in atoms))
        self.assertIn((F(0), F(3)), atoms)


class TestHeadlineExample(unittest.TestCase):
    """K_{3,3} vs triangular prism: both 3-regular, diameter 2."""

    def setUp(self):
        self.K = complete_bipartite_metric(3, 3)
        self.P = prism_metric()

    def test_not_isomorphic(self):
        self.assertFalse(is_isomorphic(self.K, self.P))

    def test_dpd1_vanishes_but_gw_positive(self):
        self.assertEqual(dpd(self.K, self.P, 1)[0], 0)
        self.assertEqual(gw(self.K, self.P)[0], F(2, 9))

    def test_dpd2_detects_difference(self):
        self.assertEqual(dpd(self.K, self.P, 2)[0], F(8, 27))
        self.assertEqual(dpd(self.K, self.P, 3)[0], F(4, 9))
        self.assertEqual(dpd(self.K, self.P, 4)[0], F(176, 243))

    def test_normalised_hierarchy_values(self):
        vals = [dpd(self.K, self.P, k)[0] / k for k in range(1, 5)]
        self.assertEqual(vals, [F(0), F(4, 27), F(4, 27), F(44, 243)])
        self.assertTrue(all(v <= F(2, 9) for v in vals))


class TestHierarchyProperties(unittest.TestCase):
    def test_isomorphic_spaces_have_zero_everything(self):
        X = random_tree_metric(6, random.Random(4))
        Y = permuted(X, (3, 0, 5, 1, 4, 2))
        self.assertTrue(is_isomorphic(X, Y))
        self.assertEqual(gw(X, Y)[0], 0)
        for k in (1, 2, 3):
            self.assertEqual(dpd(X, Y, k)[0], 0)

    def test_normalised_monotone_and_bounded_by_gw_census(self):
        rng = random.Random(7)
        spaces = [random_graph_metric(5, rng) for _ in range(8)]
        for i in range(8):
            for j in range(i + 1, 8):
                X, Y = spaces[i], spaces[j]
                g = gw(X, Y)[0]
                d1 = dpd(X, Y, 1)[0]
                d2 = dpd(X, Y, 2)[0]
                # Marginal argument: DPD_2 >= 2 * DPD_1.
                self.assertGreaterEqual(d2, 2 * d1)
                self.assertLessEqual(d1, g)
                self.assertLessEqual(d2, 2 * g)

    def test_scaling_is_exactly_linear(self):
        X, Y = path_metric(5), cycle_metric(5)
        for s in (F(1, 2), F(2), F(10)):
            self.assertEqual(gw(scaled(X, s), scaled(Y, s))[0],
                             s * gw(X, Y)[0])
            self.assertEqual(dpd(scaled(X, s), scaled(Y, s), 2)[0],
                             s * dpd(X, Y, 2)[0])

    def test_symmetry(self):
        X, Y = cycle_metric(6), star_metric(6)
        self.assertEqual(gw(X, Y)[0], gw(Y, X)[0])
        self.assertEqual(dpd(X, Y, 2)[0], dpd(Y, X, 2)[0])

    def test_fixed_perm_objective_bounds_dpd_and_gw(self):
        X, Y = path_metric(6), star_metric(6)
        p = (5, 4, 3, 2, 1, 0)
        self.assertGreaterEqual(dpd_fixed_perm(X, Y, 1, p), dpd(X, Y, 1)[0])
        # At the GW-optimal permutation, DPD_1 objective <= GW value.
        _, p_gw, _ = gw(X, Y)
        self.assertLessEqual(dpd_fixed_perm(X, Y, 1, p_gw), gw(X, Y)[0])
        self.assertLessEqual(dpd_fixed_perm(X, Y, 2, p_gw), 2 * gw(X, Y)[0])

    def test_triangle_inequality_small_census(self):
        rng = random.Random(3)
        sp = [random_graph_metric(5, rng) for _ in range(6)]
        for kind in ("gw", 1, 2):
            def val(i, j):
                return gw(sp[i], sp[j])[0] if kind == "gw" \
                    else dpd(sp[i], sp[j], kind)[0]
            for i in range(6):
                for j in range(6):
                    for k in range(6):
                        self.assertLessEqual(val(i, k), val(i, j) + val(j, k))

    def test_complete_space_ratio_is_one(self):
        # Against a complete space every profile is constant, forcing
        # DPD_1 = GW exactly.
        X = complete_metric(6)
        for Y in (cycle_metric(6), star_metric(6), prism_metric()):
            self.assertEqual(dpd(X, Y, 1)[0], gw(X, Y)[0])
            self.assertEqual(dpd(X, Y, 2)[0], 2 * gw(X, Y)[0])


class TestMatching(unittest.TestCase):
    def test_profile_matching_blind_on_cycle(self):
        C = cycle_metric(6)
        p = (2, 0, 4, 1, 5, 3)
        Y = permuted(C, p)
        # Every order-1 profile is identical: all 720 perms tie for DPD_1,
        # while DPD_2/GW tie only over the 12 automorphisms.
        self.assertEqual(dpd(C, Y, 1)[2], 720)
        self.assertEqual(dpd(C, Y, 2)[2], 12)
        self.assertEqual(gw(C, Y)[2], 12)

    def test_dpd2_recovers_noiseless_grid_matching(self):
        base = [(0, 0), (2, 0), (5, 1), (1, 4), (4, 5), (7, 4)]
        X = grid_metric(base)
        rng = random.Random(5)
        for _ in range(10):
            p = list(range(6))
            rng.shuffle(p)
            pts = [None] * 6
            for i, pt in enumerate(base):
                pts[p[i]] = pt
            Y = grid_metric(pts)
            self.assertEqual(perm_accuracy(dpd(X, Y, 2)[1], p), 1)
            self.assertEqual(perm_accuracy(gw(X, Y)[1], p), 1)

    def test_perm_accuracy(self):
        self.assertEqual(perm_accuracy((0, 2, 1), [0, 1, 2]), F(1, 3))


if __name__ == "__main__":
    unittest.main()
