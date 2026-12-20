import math
import statistics
import unittest
from collections import defaultdict

from analysis import (
    ARMS,
    CONFIG,
    GROUPS,
    PAIR,
    SEEDS,
    Q,
    R,
    A,
    ALL,
    SVL,
    RATES,
    choose,
    first_intervals,
    forecast,
    interval,
    paired,
    time_and_predictions,
    verify_comparisons,
    verdict,
)
from decisions import first_moves, optimal
from design import universe
from multiplicity import holm, p_value


class Analysis(unittest.TestCase):
    def test_selection_validation_only_and_ties(self):
        class Guard(dict):
            def __getitem__(self, key):
                if key[-1] != "validation" or key[-2] not in PAIR:
                    raise AssertionError("selection leaked")
                return super().__getitem__(key)

        scores = Guard()
        for t, c in CONFIG.items():
            for a in (Q, ALL):
                for k in RATES:
                    for s in SEEDS:
                        win = (0.2 if a == Q else 0.9) if c["group"] == GROUPS[0] else 0.5
                        scores[t, a, k, s, "validation"] = 0.2 + (0.1 if k == win else 0.0) + s / 1000
                        scores[t, a, k, s, "test"] = int(k == 0.05)
        for group in GROUPS:
            for a in (Q, ALL):
                want = (0.2 if a == Q else 0.9) if group == GROUPS[0] else 0.5
                self.assertEqual(choose(scores, a, group)[0], want)
        for t in CONFIG:
            for s in PAIR:
                scores[t, Q, 0.05, s, "validation"] = scores[t, Q, 0.2, s, "validation"] - 0.8e-12
        self.assertEqual(choose(scores, Q, GROUPS[0])[0], 0.05)

    def test_first_actions_disjoint_sets_and_multiple_optima(self):
        best = {(1, 2): {0, 1}, (1, 3): {2}, (1, 4): {0, 2}, (2, 1): {3}, (2, 3): {4}}
        result = first_moves({(1, 2): 1, (1, 3): 2, (1, 4): 0, (2, 1): 0, (2, 3): 4}, best)
        self.assertEqual((result["F"], result["conflict"], result["compatible"]), (0.8, 0.5, 1.0))
        self.assertEqual((result["conflicts"], result["compatibles"]), (2, 2))
        self.assertIsNone(first_moves({(1, 2): 1}, best)["conflict"])
        for t in CONFIG:
            self.assertEqual(
                set(optimal(t)), set.union(*(universe(t, b) for b in ("training", "validation", "test")))
            )
            self.assertTrue(all(optimal(t).values()))

    def test_intervals_zero_variance_and_holm_family(self):
        vals = [1, 4, 5, 8, 12]
        ci = interval(vals)
        self.assertAlmostEqual(ci["low"], 6 - 2.7764451051977987 * statistics.stdev(vals) / math.sqrt(5))
        self.assertAlmostEqual(p_value(dict(mean=2.093024054408263, se=1)), 0.05, 10)
        self.assertEqual(p_value(interval([0] * 20)), 1)
        self.assertEqual(p_value(interval([-3] * 20)), 0)
        rows = [
            dict(task=t, comparison=i, measure=m, p=1.0, mean=1.0)
            for t in CONFIG
            for i in range(1, 7)
            for m in ["primary", "final"]
        ]
        rows[0].update(p=0.0, mean=-0.03)
        rows[1]["p"] = 0.05 / 335
        rows[2]["p"] = 0.051 / 334
        self.assertEqual(holm(rows), dict(above=1, below=1))
        with self.assertRaises(ValueError):
            holm(rows[:224])
        self.assertEqual(verdict(2, 0, 5), "no clear effect")
        self.assertEqual(verdict(3, 1, 5), "mixed")
        self.assertEqual(verdict(1, 0, 2), "improves")

    def test_all_comparison_orientations_and_time_driver(self):
        out = defaultdict(list)
        stars = {(a, g): (0.2 if a == ALL else 0.5) for g in GROUPS for a in [Q, ALL]}
        scores, curves, costs, moves = {}, {}, {}, {}
        for j, (a, k) in enumerate(ARMS):
            for t, c in CONFIG.items():
                for s in SEEDS:
                    values = []
                    for point in c["targets"]:
                        v = (j + 1) * s / 1200 + point / 1e7
                        curves[t, a, k, s, point] = v
                        values.append(v)
                        moves[t, a, k, s, point] = dict(
                            F=v, conflict=v / 2, compatible=v / 4, two_cells=v / 3
                        )
                    scores[t, a, k, s] = dict(primary=statistics.mean(values), final=values[-1])
                    costs[t, a, k, s] = dict(updates_per_step=j, allocation_seconds=100 + s)
        paired(out, stars, scores, costs)
        verify_comparisons(out["comparisons"], scores, stars)
        row = out["comparisons"][0]
        self.assertEqual((row["left"], row["right"], row["sign"]), (Q, A, 1))
        self.assertAlmostEqual(row["mean"], 3 * 51.5 / 1200)
        self.assertGreater(row["se"], 0)
        for k, v in [
            ("left", R),
            ("right", Q),
            ("group", "aliasing"),
            ("left_alpha", 0.9),
            ("sign", -1),
            ("mean", -row["mean"]),
        ]:
            with self.assertRaises(ValueError):
                verify_comparisons([dict(row, **{k: v})] + out["comparisons"][1:], scores, stars)
        time_and_predictions(out, stars, curves)
        self.assertEqual(len(out["time"]), 68)
        self.assertTrue(all(x["mazes"] == 1 for x in out["time"] if x["step"] == 4000000))
        self.assertEqual(len(out["predictions"]), 38)
        first_intervals(out, stars, moves)
        self.assertEqual(out["decision-differences"][0]["n"], 5)
        self.assertAlmostEqual(out["decision-differences"][0]["mean"], 3 * 44 / 1200)
        for t in CONFIG:
            costs[t, SVL, None, 42] = dict(job=t)
        plan = forecast(costs, dict.fromkeys(CONFIG, 150))
        self.assertEqual(len(plan), 532)
        self.assertTrue(all(x["limit_seconds"] == 480 and x["seed"] > 42 for x in plan))

    def test_pending_plan_uses_only_remaining_list_seeds(self):
        import json
        from plan import PLAN, build, encode

        p = json.loads(PLAN.read_bytes())
        self.assertEqual(
            encode(build(p["forecast_sha256"], p["limit_seconds_per_run"], p["forecast_seconds"])),
            PLAN.read_bytes(),
        )
        self.assertIsNone(p["approved_cpu_hours"])
        self.assertEqual(p["agent"], SVL)
        self.assertEqual(p["pack_count"], 182)
        self.assertEqual(p["reservation_seconds"], 299820)
        self.assertCountEqual(
            [(x["task"], s) for x in p["packs"] for s in x["seeds"]],
            [(t, s) for t in CONFIG for s in range(43, 62)],
        )
        for x in p["packs"]:
            self.assertEqual(x["limit_seconds"], len(x["seeds"]) * p["limit_seconds_per_run"][x["task"]])
