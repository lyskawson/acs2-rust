from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from protocols import (
    NAMES,
    ARMS,
    CONFIG,
    GOAL,
    SHARED,
    VALUES,
    goals,
    reachability,
    runs,
    identity,
    SEEDS,
)
from control import geometry_tables, eligibility, scores, summarize
from contrasts import check_sum, differences, group_verdict, holm, p5, summarize as summary, zero_variance
from forecast import from_forecast, seconds
from analysis import write


class Design(unittest.TestCase):
    def test_scope_and_order(self):
        pilot, controls = runs()
        self.assertEqual((len(pilot), len(controls)), (56, 1920))
        self.assertEqual({r["seed"] for r in pilot}, {42})
        for t, c in CONFIG.items():
            ordered = sorted(row["goal"] for row in c["registration"]["blocks"]["training"]["goal_starts"])
            expected = ordered if t == "mazema" else [ordered[i * len(ordered) // 4] for i in [1, 2, 3]]
            self.assertEqual([list(g) for g in goals(t)], expected)
            self.assertEqual(
                {(tuple(r["goal"]), r["seed"]) for r in controls if r["task"] == t},
                {(tuple(g), s) for g in expected for s in range(42, 62)},
            )
        self.assertTrue(all(r["targets"][-1] == 300000 and r["arm"] == SHARED for r in controls))

    def test_blocked_branch_and_observation_equivalence(self):
        cells = [(1, i) for i in range(6)]
        graph = dict(
            walkable_cells=cells,
            successors=[[1], [0, 2], [1, 3], [2, 4], [3, 5], [4]],
            perceptions=["a", "b", "c", "d", "a", "c"],
        )
        by_cell, by_key = reachability(graph, [cells[0]], cells[2])
        self.assertEqual(by_cell, set(cells[:2]))
        self.assertEqual(by_key, set(cells[:2] + [cells[4]]))
        self.assertEqual(reachability(graph, [cells[0], cells[5]], cells[2])[0], set(cells) - {cells[2]})
        with self.assertRaises(ValueError):
            reachability(graph, [cells[2]], cells[2])

    def test_altered_archive_bit_and_nested_field(self):
        a = dict(commit="one", nominal_step=1, host="a", starts=[{"x": 0.0}])
        b = dict(a, commit="two", host="b", starts=[{"x": -0.0}])
        with self.assertRaisesRegex(ValueError, "binary64"):
            identity([a], [b], "one", "two", 1)
        b["starts"] = [{"x": 0.0, "extra": True}]
        self.assertTrue(identity([a], [b], "one", "two", 1)["unshared"])
        b["starts"] = a["starts"]
        self.assertFalse(identity([a], [b], "one", "two", 1)["unshared"])

    def test_control_selection_and_empty_subsets(self):
        t, g = "mazef2_alcs", (1, 2)
        self.assertFalse(eligibility(t, g, 4, "test"))
        starts = eligibility(t, g, 4, "all")
        self.assertNotIn((1, 3), starts)
        records = [dict(start=list(s), success=i == 0) for i, s in enumerate(sorted(starts))]
        records.append(dict(start=[1, 3], success=True))
        values = {v: dict(L=dict(starts=records)) for v in VALUES}
        self.assertEqual(scores(t, g, 4, "all", values)["shared"], 1 / len(starts))
        self.assertIsNone(scores(t, g, 4, "test", values)["shared"])
        tables = defaultdict(list)
        geometry_tables(tables)
        long = next(r for r in tables["exclusions"] if r["reason"] == "over_cap")
        self.assertIn(long["start"], eligibility(long["task"], long["goal"], 100, "all"))
        self.assertNotIn(long["start"], eligibility(long["task"], long["goal"], long["cap"], "all"))

    def test_equal_goal_weight_then_paired_seeds(self):
        inputs = {}
        for task, c in CONFIG.items():
            for i, g in enumerate(goals(task)):
                for seed in SEEDS:
                    for cap in (c["cap"], 100):
                        for view in ("all", "test"):
                            for step in c["targets"][:6]:
                                x = (
                                    i / 30
                                    + seed / 500
                                    + step / 1000000
                                    + cap / 1000
                                    + (view == "test") / 100
                                )
                                inputs[task, g, seed, cap, view, step] = dict(
                                    eligible=i + 1, **{v: x for v in VALUES}
                                )
        out = defaultdict(list)
        summarize(out, inputs)
        self.assertEqual(len(out["p5"]), 28)
        a = next(x for x in out["p5"] if x["task"] == "maze4")
        self.assertAlmostEqual(a["shared"], 1 / 30 + 51.5 / 500 + 0.3 + 0.005)
        self.assertEqual(a["judgment"], "contradicted")

    def test_forecast_coverage_rounding_and_envelope(self):
        self.assertEqual((seconds(100), seconds(100.01)), (300, 360))
        rows = [
            dict(
                task=t,
                maze=NAMES[t],
                group=c["group"],
                cap=c["cap"],
                arm=a,
                seed=s,
                pilot=100,
                reference_pilot=100,
                reference=101 if s == 61 else 50,
                forecast=101 if s == 61 else 50,
                limit_seconds=360,
            )
            for t, c in CONFIG.items()
            for a in ARMS
            for s in SEEDS[1:]
        ]
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "out"
            write(d, dict(forecast=rows))
            plan = from_forecast(d / "forecast.csv", {})
            self.assertEqual(plan["tasks"], 314)
            self.assertEqual(plan["reservation_seconds"], 1064 * 360)
            rows[0]["limit_seconds"] = 300
            write(d / "bad", dict(forecast=rows))
            with self.assertRaises(ValueError):
                from_forecast(d / "bad/forecast.csv", {})


class Comparisons(unittest.TestCase):
    def test_all_orientations_scopes_and_telescoping(self):
        for t, group, cap in [("maze4", "no_aliasing", 5), ("cassandra4x4_alcs", "aliasing", 3)]:
            for s in SEEDS:
                z = (s - 41) / 200
                xs = {
                    (cap, "archive", "q_learning_0.05"): 0.9,
                    (100, "archive", "q_learning_0.05"): 0.25,
                    (100, "archive", "acs_svl"): 0.4,
                    (100, "moves_by_shared", "shared"): 0.6,
                    (100, "moves_by_goal", "goal"): 0.55 + z,
                }
                for arm, k in [("moves_by_shared", 1), ("moves_by_goal", 2)]:
                    for v, x in zip(
                        ("shared", "goal", "observation_goal", "state_list", "action_table"),
                        (0.03, 0.07, 0.19, 0.11, 0.33),
                    ):
                        xs[cap, arm, v] = x * k + z
                expected = {
                    ("agents", 6): z - 0.05,
                    ("agents", 7): 0.30 + z,
                    ("agents", 8): 0.15 + z,
                    ("agents", 9): -0.2,
                }
                for a, k in [("moves_by_shared", 1), ("moves_by_goal", 2)]:
                    for i, x in enumerate((0.04 * k, 0.12 * k, 0.14 * k, -0.22 * k, 0.9 - 0.33 * k - z), 1):
                        expected[a, i] = x
                result = differences(t, group, xs)
                self.assertEqual(set(expected), set(result))
                for k, v in expected.items():
                    self.assertAlmostEqual(result[k], v)
                for i in (2, 3, 5):
                    bad = dict(result)
                    bad[GOAL, i] *= -1
                    with self.assertRaisesRegex(ValueError, "decomposition"):
                        check_sum(t, xs, bad)
                with self.assertRaisesRegex(ValueError, "group"):
                    differences(t, "aliasing" if group == "no_aliasing" else "no_aliasing", xs)

    def test_holm_stops_at_first_miss_and_exact_zero_keeps_raw_mean(self):
        rows = [
            dict(task=t, arm=a, comparison=i, measure=m, p=1.0, se=1.0, mean=1.0)
            for t in CONFIG
            for a, indices in [(SHARED, range(1, 6)), (GOAL, range(1, 6)), ("agents", range(6, 10))]
            for i in indices
            for m in ("primary", "final")
        ]
        rows[0].update(summary([-0.1] * 20))
        rows[1].update(summary([8e-13] * 20))
        rows[2]["p"] = 0.05 / 782.5
        rows[3]["p"] = 0.05 / 782
        self.assertEqual(holm(rows), dict(above=0, below=1))
        z = zero_variance(rows)
        self.assertEqual((len(z), z[1]["raw_mean"], z[1]["mean"], z[1]["p"]), (2, 8e-13, 0, 1.0))
        with self.assertRaises(ValueError):
            holm(rows[:-1])

    def test_p5_cutoff_interval_and_ceiling(self):
        for x, expected in [(0.95 - 1e-12, "supported"), (0.95 - 2e-12, "contradicted")]:
            self.assertEqual(p5("maze4", [x] * 20, [1.0] * 20)["judgment"], expected)
        for offset, expected in [(0.2, "supported"), (-0.2, "contradicted"), (0.0, "inconclusive")]:
            res = p5("mazema", [0.5] * 20, [0.5 + offset + (-1) ** i / 10 for i in range(20)])
            self.assertEqual(res["judgment"], expected)
            self.assertLess(res["low"], res["high"])
        row = dict(measure="final", left_mean=0.99 - 1e-12, right_mean=1.0, sign=-1)
        self.assertEqual(group_verdict([row]), "not assessed")
        self.assertEqual(group_verdict([dict(row, measure="primary")]), "worsens")
        self.assertEqual(
            group_verdict([dict(row, left_mean=0.99 - 2e-12), dict(row, left_mean=0.4, sign=1)]), "mixed"
        )


class DistanceBoundary(unittest.TestCase):
    def test_inclusive_cap_in_control_mean(self):
        from unittest.mock import patch

        g = (0, 0)
        ds = {(0, i): i for i in [3, 4, 5]}
        rows = [dict(start=s, success=(d == 4)) for s, d in ds.items()]
        data = {v: {"L": {"starts": rows}} for v in VALUES}
        with (
            patch("protocols.distances", return_value=ds),
            patch("control.distances", return_value=ds),
            patch("protocols.accessible", return_value=(set(ds), set(ds))),
        ):
            self.assertEqual(eligibility("test", g, 4, "all"), {(0, 3), (0, 4)})
            self.assertEqual(scores("test", g, 4, "all", data)["shared"], 0.5)
