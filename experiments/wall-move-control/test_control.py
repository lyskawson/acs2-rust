import copy
import io
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import Mock, patch

import launch
import summaries as summary
import walks
from walks import ARMS, FC, FO, OG, SEEDS, VALUES, choose, parent, shares, walk


def row(x=None, n=1):
    return {
        "scores": [x] * 8,
        "ties": [2, 1, n],
        "added_ties": [1, 2 * n, n],
        "goal_winner_share": [0.0, 0.0, 0.5, 0.0],
    }


class Decisions(unittest.TestCase):
    def setUp(self):
        self.dest = [0, 1, 2, 3] + [0] * 4

    def choose(self, *rows, v=OG):
        return choose([*rows, *[row()] * (8 - len(rows))], self.dest, 0, v)

    def test_only_random(self):
        p, a, b = self.choose()
        self.assertEqual(p["original"], dict.fromkeys(range(8), 0.125))
        self.assertEqual(p["rules_open"], p["original"])
        self.assertEqual(p["random_open"], {1: 1 / 3, 2: 1 / 3, 3: 1 / 3})
        self.assertEqual(p["both_open"], p["random_open"])
        self.assertEqual((a["random"], a["random_wall"], a["zero"], b["blocked"]), (1, 5 / 8, 0, 0))

    def test_rerank(self):
        p, a, b = self.choose(row(10), row(2), row(1), row(2, 3))
        self.assertEqual(p["original"], {0: 1})
        self.assertEqual(p["random_open"], p["original"])
        self.assertEqual(p["rules_open"], {1: 0.25, 3: 0.75})
        self.assertEqual(p["both_open"], p["rules_open"])
        self.assertEqual((a["false"], b["blocked"]), (1, 0))

    def test_zero_and_missing(self):
        p, a, b = self.choose(row(0, 3), row(0), v=FC)
        self.assertEqual((a["false"], a["random"], a["zero"], b["blocked"]), (0.75, 0, 1, 0))
        self.assertEqual(p["random_open"], {0: 0.75, 1: 0.25})
        self.assertEqual(p["rules_open"], {1: 1})
        self.assertEqual(p["known_moves"], {1: 0.5, 2: 0.25, 3: 0.25})

    def test_blocked(self):
        p, a, b = self.choose(row(0))
        self.assertEqual(p["rules_open"], dict.fromkeys((1, 2, 3), 1 / 3))
        self.assertEqual((a["false"], b["open_rules"], b["blocked"]), (1, 1, 1))
        self.assertEqual(p["random_open"], {0: 1})

    def test_mass_and_goal(self):
        edges = [[(0, 0.5), (1, 0.5)], [(2, 1)], None, [(3, 1)]]
        a, b, visits = walk(edges, 2, [0, 1, 3], 3, 5)
        self.assertEqual((a, b), (1.75, 1.9375))
        self.assertEqual(visits, [1.75, 1.75, 0, 3])
        self.assertEqual(walk(edges, 2, [1], 3), (1, 1, [0, 1, 0, 0]))

    def test_policy_specific_counts(self):
        cells = [[i] for i in range(4)]
        geo = {
            "walkable_cells": cells,
            "perceptions": ["same"] * 4,
            "successors": [[1] + [0] * 7, [2] + [1] * 7, [0] + [2] * 7, [1] + [3] * 7],
            "distances": [[0, 1, 2, None], [2, 0, 1, None], [1, 2, 0, None], [2, 1, 2, 0]],
        }
        raw = b"".join(
            json.dumps(
                dict(row(1 if (i, a) in ((0, 1), (1, 0)) else None), step=1, start=s, goal=g, action=a)
            ).encode()
            + b"\n"
            for g in cells
            for i, s in enumerate(cells)
            if s != g
            for a in range(8)
        )
        with (
            patch.object(walks, "geometries", return_value={"t": geo}),
            patch.object(walks, "CONFIG", {"t": {"cap": 3}}),
            patch.object(walks, "universe", return_value={((0,), (2,)), ((1,), (2,))}),
        ):
            r = walks.checkpoint("t", 1, io.BytesIO(raw), [io.BytesIO(raw)], legacy=True)
            with self.assertRaises(ValueError):
                walks.checkpoint("t", 1, io.BytesIO(raw), [io.BytesIO(raw), io.BytesIO(b"x")])
        counts = r["counts"][OG]
        self.assertEqual((counts["episodes"]["all"], counts["episodes"]["open_all"]), (4, 3))
        self.assertEqual(counts["pairs"]["all"], 9)
        self.assertEqual(shares(counts["episodes"])["false_all"], 3 / 4)
        self.assertEqual(shares(counts["episodes"])["blocked_rules"], 1 / 3)
        self.assertEqual(shares(counts["pairs"])["blocked_all"], 2 / 9)
        self.assertEqual(r["levels"][OG + "/rules_open"]["L"], 1.0)
        self.assertEqual(r["levels"][OG + "/original"]["100"], 0.5)
        self.assertEqual(r["moves"][OG]["no_positive"], 0.5)
        self.assertEqual(r["moves"][OG]["goal_rule"], 0.25)
        self.assertEqual(set(r["moves"]), set(VALUES))


class Statistics(unittest.TestCase):
    def test_primary_empty_and_final(self):
        with patch.object(summary, "metrics", side_effect=lambda r: {"q": r["v"]}):
            p = summary.series([{"step": 1, "v": None}, {"step": 2, "v": 1.0}, {"step": 3, "v": 0.25}])
        self.assertEqual(p["primary"]["q"], (0.625, 1))
        self.assertEqual(p["final"]["q"], (0.25, 0))
        self.assertIn(4000000, summary.steps(["woods14"]))
        self.assertNotIn(4000000, summary.steps(["woods14", "maze4"]))

    def test_seed_pairing(self):
        panel = {(t, s): {1: {"q": ((s - 42) / 20 if t == 1 else 0.5, 0)}} for t in (1, 2) for s in SEEDS}
        x = summary.collect(panel, [1, 2], 1)[0]["q"]
        ci = summary.interval(x)
        self.assertAlmostEqual(ci["mean"], 0.4875)
        self.assertAlmostEqual(ci["high"] - 0.4875, 2.093024054408263 * 1.75**0.5 / 40)
        values = {}
        for m in walks.MODES:
            values["success", FO, m, "L"] = x
            values["success", OG, m, "L"] = [2 * y if m == "original" else y + 0.2 for y in x]
        _, _, change, share = list(summary.contrasts(values, "L", "G2"))[1]
        self.assertAlmostEqual(share, 1 - 0.2 / mean(x))
        self.assertAlmostEqual(stdev(change), stdev(x))
        self.assertAlmostEqual(change[0], -0.05)
        self.assertAlmostEqual(change[-1], -0.525)
        with self.assertRaises(ValueError):
            summary.interval(x[:5])

    def test_verdict(self):
        parts = [
            {
                "task": "group",
                "arm": a,
                "prediction": p,
                "view": v,
                "step": "primary",
                "low": 1.0,
                "high": 2.0,
            }
            for a in ARMS
            for p in summary.PARTS
            for v in ("episodes", "L")
        ]

        def verdict():
            return next(x["verdict"] for x in summary.predictions(parts))

        self.assertEqual(verdict(), "supported")
        parts[5]["low"] = -2.0
        self.assertEqual(verdict(), "inconclusive")
        parts[5]["high"] = -1.0
        self.assertEqual(verdict(), "contradicted")

    def test_twenty_seeds(self):
        data = {}
        for t, n in (("x", 1), ("y", 4)):
            for seed in SEEDS:
                z = float(seed > 46)
                data[t, "a", seed, "final"] = {
                    v: {
                        "optimal_best": z,
                        "most_common_best": z,
                        "goal_rule": None,
                        "no_positive": 1 - z,
                        "by_class": {"True": [n, n * z if v == OG else int(v == walks.AT)], "False": [1, 0]},
                    }
                    for v in VALUES
                }
        with patch.dict(summary.CONFIG, {"x": {"group": "aliasing"}}):
            rows = list(summary.moves(data, ["x"], "a", "final", SEEDS))
        self.assertEqual([r["optimal_best"] for r in rows], [0.75] * 8)
        with patch.dict(summary.GROUPS, {"aliasing": ["x", "y"]}):
            views = list(summary.twin_rows(data, "a", "final", SEEDS))
        self.assertEqual(views[0][OG], 0.75)
        self.assertAlmostEqual(views[0]["pair_share"], 5 / 7)
        self.assertAlmostEqual(views[2]["pair_share"], 0.65)
        self.assertEqual(views[0]["pairs"], 5)


class Driver(unittest.TestCase):
    def test_identity(self):
        spec = walks.full_run("maze4", "moves_by_shared", 42)
        rows = [
            {
                "assignment": spec,
                "archive": None,
                "nominal_step": s,
                "commit": "abc",
                "source_state": "clean",
                "models": {"a": 1},
                "values": {v: {"score": 0.0, "update_cpu": 1.0} for v in VALUES},
            }
            for s in spec["targets"]
        ]
        other = copy.deepcopy(rows)
        other[0]["assignment"].pop("decision_targets")
        other[1]["values"][FC]["update_cpu"] = 2.0
        walks.verify_rows(rows, other, spec, "abc")
        other[1]["values"][FC]["score"] = -0.0
        with self.assertRaises(ValueError):
            walks.verify_rows(rows, other, spec, "abc")

    def test_grid(self):
        plan = launch.schedule()
        runs = [r for k, item in plan.items() if k.startswith("grid") for pack in item["runs"] for r in pack]
        self.assertEqual(len(runs), 1120)
        self.assertEqual(set(map(parent.key, runs)), set(map(parent.key, parent.assignments())))
        self.assertEqual([parent.key(r) for r in runs if r.get("check_table")], ["mazema-moves_by_shared-43"])
        self.assertTrue(all(r["decision_targets"] == r["targets"] for r in runs))
        self.assertEqual(sum(map(launch.reservation, plan.values())), 1023000)
        self.assertEqual(plan["replay"]["runs"], [[s] for s in SEEDS])

    def test_submission(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(launch, "ROOT", Path(d)),
            patch.object(launch, "guard"),
            patch.object(
                launch, "ledger", return_value={"failed": [], "spent_seconds": 0, "reserved_seconds": 0}
            ),
            patch.object(launch.prior, "grant", return_value={"account_tasks": 0}) as grant,
            patch.object(launch.prior, "admission", return_value={}) as admission,
        ):
            for name in ("submissions", "assignments"):
                (Path(d) / name).mkdir()
            scheduler = Mock()
            scheduler.submit.side_effect = [(i, {}) for i in range(1, 11)]
            jobs = {}
            for part in launch.schedule():
                jobs[part] = launch.submit(part, "abc", jobs, scheduler)
            commands = [c.args[0] for c in scheduler.submit.call_args_list]
            self.assertEqual((grant.call_count, admission.call_count), (20, 10))
            self.assertIn("--hold", commands[0])
            self.assertIn("--dependency=afterok:1", commands[1])
            self.assertIn("--dependency=afterok:2", commands[2])
            for cmd in commands[3:-1]:
                self.assertIn("--dependency=afterok:3", cmd)
            self.assertIn("--dependency=afterok:1:2:3:4:5:6:7:8:9", commands[-1])
            self.assertTrue(all("--kill-on-invalid-dep=yes" in c for c in commands[1:]))

    def test_summary_pipeline(self):
        tables = defaultdict(list)
        counts = {
            v: {
                k: Counter(all=10, rules=8, random=2, false=int(v == OG), open_all=9, open_rules=7)
                for k in summary.VIEWS
            }
            for v in walks.RULES
        }
        for view in counts[FC].values():
            view["random"] = 4
        for arm in ARMS:
            for group, tasks in walks.GROUPS.items():
                panel = {}
                for t in tasks[:2]:
                    for seed in SEEDS:
                        records = []
                        for step in walks.CONFIG[t]["targets"]:
                            levels = {}
                            for v, m in walks.VARIANTS:
                                x = 0.5 + seed / 500 + step / 1e8
                                if v == OG and m in ("original", "random_open"):
                                    x -= 0.1
                                if v == FC and m in ("original", "rules_open"):
                                    x -= 0.2
                                levels[v + "/" + m] = {"L": x, "100": x + 0.1}
                            records.append(
                                {
                                    "step": step,
                                    "counts": counts,
                                    "levels": levels,
                                    "sampled": {v: levels[v + "/original"] for v in walks.POLICIES},
                                }
                            )
                        panel[t, seed] = summary.series(records)
                for step in summary.steps(tasks[:2]):
                    meta = {"group": group, "arm": arm, "task": "group", "step": step}
                    summary.summarize(tables, meta, *summary.collect(panel, tasks[:2], step))
        results = list(summary.predictions(tables["parts"]))
        self.assertEqual(len(results), 8)
        self.assertEqual({r["verdict"] for r in results}, {"supported"})
        self.assertEqual([round(x["mean"], 3) for x in results], [0.2] * 4 + [0.1] * 4)
        values, omissions = summary.collect(panel, tasks[:2], "final")
        values["sampled", FC, "original", "100"] = [0.9] * 20
        with self.assertRaises(ValueError):
            summary.summarize(tables, meta, values, omissions)
        from charts import draw

        with tempfile.TemporaryDirectory() as d:
            draw(Path(d), tables)
            for name in ("shares", "contrasts"):
                self.assertIn("polyline", (Path(d) / f"{name}.svg").read_text())
