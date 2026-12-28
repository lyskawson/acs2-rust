import copy
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from protocols import ARMS, CONFIG, GOAL, SHARED, SEEDS, VALUES
from analysis import write
from contrasts import TABLE, LIST
from grid_statistics import parts, decomposition, direction, statistics
from grid_analysis import check_outputs
from grid_views import probability, weighted, two_cells
from grid_figures import figures
from decisions import optimal


def synthetic():
    scores = {}
    for t, c in CONFIG.items():
        for j, s in enumerate(SEEDS):
            for i, step in enumerate(c["targets"]):
                point = {}
                y = 0.01 * i + 0.001 * j
                for a in ARMS:
                    z = 0.015 if a == GOAL else 0
                    for v, x in zip(VALUES, (0.2, 0.42 + y, 0.64 + y, 0.37 - y, 0.73 + y)):
                        point[c["cap"], a, v] = x + z
                        point[100, a, v] = x + z + 0.04
                point[(c["cap"],) + TABLE] = 0.86
                point[(100,) + TABLE] = 0.98 - 0.8 * y
                point[(100,) + LIST] = 0.44 + 0.2 * y
                scores[t, s, step] = point
    return scores


class Rulings(unittest.TestCase):
    def test_strict_readings(self):
        self.assertEqual(parts(["supported", "inconclusive", "contradicted", "supported"]), "contradicted")
        self.assertEqual(parts(["supported", "inconclusive"]), "inconclusive")
        self.assertEqual(direction("mixed", "worsens"), "inconclusive")
        self.assertEqual(direction("improves", "worsens"), "contradicted")

        def compare(a, b, c):
            return decomposition({2: [a] * 20, 3: [b] * 20, 5: [c] * 20})[-1]

        self.assertEqual(compare(0.25, 0.125, 0.125)["reading"], "withheld")
        self.assertEqual(compare(0.125, 0.25, 0.25)["reading"], "withheld")
        self.assertEqual(compare(0.125, 0.5, 0.25)["reading"], "quality weights and rule turnover")
        self.assertEqual(compare(0.5, 0.125, 0.25)["reading"], "cell sharing")
        self.assertEqual(compare(0.0, 0.0, 0.0)["share_2"], None)
        x = [0.1, 0.5] * 10
        a, d, shares = decomposition({2: x, 3: [v - 0.02 for v in x], 5: [0.0] * 20})
        self.assertGreater(d["low"], 0)
        self.assertGreater(a["se"], 0)
        self.assertAlmostEqual(shares["share_2"], 0.3 / 0.58)
        a, d, shares = decomposition({2: x, 3: [v + 0.02 for v in reversed(x)], 5: [0.0] * 20})
        self.assertLess(d["raw_mean"], 0)
        self.assertEqual(d["sign"], 0)
        self.assertEqual(shares["reading"], "withheld")

    def test_ties_missing_predictions_and_true_values(self):
        rows = [dict(scores=[None] * 5, ties=[0] * 3, v_true=999.0) for _ in range(8)]
        self.assertEqual(probability(rows, 0, {1, 2}), 0.25)
        self.assertEqual(probability(rows, 5, {1}), 0.125)
        for i in [1, 2, 3]:
            rows[i]["scores"] = [2, 2, 2, 1 if i == 1 else 0, 1 if i != 1 else 0]
            rows[i]["ties"] = [1 if i == 1 else 2, 1, i]
            rows[i]["v_true"] = int(i == 3)
        self.assertEqual([probability(rows, i, {1}) for i in range(6)], [0.2, 1 / 3, 1 / 6, 1.0, 0.0, 0.0])
        self.assertEqual(probability(rows, 5, {3}), 1.0)
        with self.assertRaises(ValueError):
            probability(rows, 4, set())

    def test_trainability_weights_and_two_cells(self):
        g = (8, 8)
        labels = [((i, 1), g) for i in range(3)]
        rows = [
            dict(start=s, goal=g, weight=w, success=i != 1)
            for i, ((s, g), w) in enumerate(zip(labels, (0.1, 0.3, 0.6)))
        ]
        with (
            patch("grid_views.universe", return_value=set(labels)),
            patch("grid_views.accessible", return_value=(set(), {(0, 1), (1, 1)})),
        ):
            self.assertAlmostEqual(weighted("a", rows), 0.25)
            for x in rows:
                x.update(start=str(x["start"]), goal="Goal { symbols: [Token(8), Token(8)] }")
            self.assertAlmostEqual(weighted("a", rows, True), 0.25)
        best = optimal("mazema")
        rows = [dict(start=s, goal=g, first_action=min(actions)) for (s, g), actions in best.items()]
        data = dict(L=dict(starts=rows[:3]), other_blocks={"x": dict(starts=rows[3:])})
        self.assertEqual(two_cells(data), 11)
        for x in rows:
            if x["start"] == (3, 6):
                x["first_action"] = min(set(range(8)) - best[x["start"], x["goal"]])
        self.assertEqual(two_cells(data), 0)

    def test_full_synthetic_family_figures_and_output_rejection(self):
        scores = synthetic()
        train = copy.deepcopy(scores)
        for (t, s, step), point in train.items():
            point[CONFIG[t]["cap"], GOAL, "goal"] -= 0.02
        out = defaultdict(list)
        statistics(scores, train, out)
        self.assertEqual(
            [x["judgment"] for x in out["predictions"]],
            ["contradicted", "supported", "supported", "supported"],
        )
        self.assertEqual(out["predictions"][0]["reading"], "withdrawn")
        self.assertEqual(out["holm"][0]["family"], 784)
        self.assertEqual(len(out["intervals"]), 1344)
        self.assertEqual(len(out["groups"]), 96)
        self.assertEqual(len(out["parts"]), 16)
        self.assertTrue(all(x["allowed"] for x in out["separating-goals"]))
        self.assertTrue(out["zero-variance"])
        for x in out["intervals"]:
            t = x["task"]
            n = len(CONFIG[t]["targets"])
            y = (n - 1) * (0.01 if x["measure"] == "final" else 0.005) + 0.0095
            z = 0.015 if x["arm"] == GOAL else 0
            delta = 0.02 if x["view"] == "trainable" and z else 0.0
            expected = [
                0.22 + y - delta,
                0.22 + delta,
                0.09,
                -0.36 - 2 * y,
                0.13 - y - z,
                0.235 + y,
                -0.505 + 1.8 * y,
                0.035 + 0.8 * y,
                0.2 + 0.2 * y,
            ]
            self.assertAlmostEqual(x["raw_mean"], expected[x["comparison"] - 1])
        for k, n in {
            "references": 1120,
            "costs": 1120,
            "resources": 45000,
            "moves": 1008,
            "moves-seed": 5040,
            "two-cells": 80,
            "two-cells-seed": 1600,
            "post-hoc-control-100": 336,
            "resource-totals": 10,
        }.items():
            out[k] = [{"index": i} for i in range(n)]
        out["identity"] = [dict(decisions=(181248 if i < 30 else 0)) for i in range(1120)]
        with TemporaryDirectory() as d:
            dst = Path(d) / "tables"
            write(dst, out)
            figures(dst / "figures", out["curves"])
            self.assertEqual(check_outputs(dst), check_outputs(dst))
            path = dst / "intervals.csv"
            original = path.read_text()
            for before, after in [
                (GOAL, SHARED),
                ("observation_goal", "action_table"),
                ("no_aliasing", "aliasing"),
                (",5,1,", ",100,1,"),
            ]:
                altered = original.replace(before, after, 1)
                self.assertNotEqual(altered, original)
                path.write_text(altered)
                with self.assertRaises((ValueError, KeyError)):
                    check_outputs(dst)
            import csv

            rows = list(csv.DictReader(original.splitlines()))
            rows[0]["sign"] = str(-int(rows[0]["sign"]))
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "sign"):
                check_outputs(dst)
            path.write_text(original)
            svg = dst / "figures/maze4.svg"
            svg.write_text(svg.read_text().replace("<polyline", "<path", 1))
            with self.assertRaisesRegex(ValueError, "figure curves"):
                check_outputs(dst)
