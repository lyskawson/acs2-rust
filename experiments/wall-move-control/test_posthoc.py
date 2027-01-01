import functools
import operator
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import posthoc as ph
import posthoc_jobs as jobs


def row(fc=None, og=None, ties=1, fo=None):
    return {
        "scores": [None, None, og, None, None, None, fc, fo],
        "ties": [0, 0, ties if og is not None else 0],
        "added_ties": [0, int(fc is not None), int(fo is not None)],
    }


class PostHoc(unittest.TestCase):
    def test_move_weights_and_filters(self):
        scores = [8, 0, 0, None, None, None, None, None]
        dest = [0, 1, 2, 3] + [0] * 4
        self.assertEqual(ph.by_move(scores, dest, 0, "original"), {0: 1})
        self.assertEqual(ph.by_move(scores, dest, 0, "rules_open"), {1: 0.5, 2: 0.5})
        self.assertEqual(ph.by_move([8] + [None] * 7, dest, 0, "rules_open"), {1: 1 / 3, 2: 1 / 3, 3: 1 / 3})
        self.assertEqual(ph.by_move([None] * 8, dest, 0, "rules_open"), dict.fromkeys(range(8), 0.125))

    def test_two_optimal_moves(self):
        geo = {
            "successors": [[0, 1, 2, 3] + [0] * 4],
            "distances": [[0, 1, 1, 3, 2], [1, 0, 2, 3, 1], [1, 2, 0, 3, 1], [1, 2, 2, 0, 3]],
        }
        rows = [row(), row(fc=0, og=1, ties=3), row(og=1), row(fc=5)] + [row()] * 4
        policies, costs = ph.decision(rows, geo, 0, 4)
        self.assertEqual(costs[:2], (True, False))
        self.assertEqual(policies["OG"], {1: 0.75, 2: 0.25})
        self.assertEqual(policies["original"], {1: 0.5, 2: 0.5})
        self.assertEqual(policies["rules_open"], {1: 0.5, 2: 0.5})
        rows[1] = row()
        self.assertEqual(ph.decision(rows, geo, 0, 4)[1][:2], (True, True))
        rows[3] = row()
        self.assertEqual(ph.decision(rows, geo, 0, 4)[1][:2], (False, False))

    def test_episode_split(self):
        cells = [[0], [1], [2]]
        geo = {
            "walkable_cells": cells,
            "successors": [[0, 1, 2] + [i] * 5 for i in range(3)],
            "distances": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
        }
        data = [
            [row(og=0, ties=3), row(fc=1, og=0), row(fo=1)],
            [row(), row(og=2), row(fc=0, og=2, fo=1)],
            [row(), row(), row()],
        ]
        raw = b"".join(
            json.dumps(dict((data[i] + [row()] * 5)[a], step=1, start=s, goal=g, action=a)).encode() + b"\n"
            for g in cells
            for i, s in enumerate(cells)
            if s != g
            for a in range(8)
        )
        with (
            patch.object(ph, "geometries", return_value={"t": geo}),
            patch.object(ph, "CONFIG", {"t": {"cap": 2}}),
            patch.object(ph, "universe", return_value={((0,), (2,)), ((1,), (2,))}),
        ):
            x = ph.point("t", io.BytesIO(raw), 1)
        self.assertEqual(x["no optimal/rules"], 1 / 3)
        self.assertEqual(x["known"], 1 / 2)
        self.assertEqual(x["at zero/all"], 0.375)
        self.assertEqual(x["above zero/all"], 0.25)
        self.assertEqual(x["at zero/false"], 0.6)
        self.assertEqual(x["original, OG ties by moves"], -0.5)
        self.assertEqual(x["rules_open, OG ties by moves"], 0)

    def test_rules_open_keeps_fo_random_fallback(self):
        cells = [[0], [1]]
        geo = {
            "walkable_cells": cells,
            "successors": [[1] + [0] * 7, [0] + [1] * 7],
            "distances": [[0, 1], [1, 0]],
        }
        raw = b"".join(
            json.dumps(
                dict(row(og=1 if a == 0 else None), step=1, start=cells[1 - j], goal=g, action=a)
            ).encode()
            + b"\n"
            for j, g in enumerate(cells)
            for a in range(8)
        )
        with (
            patch.object(ph, "geometries", return_value={"t": geo}),
            patch.object(ph, "CONFIG", {"t": {"cap": 1}}),
            patch.object(ph, "universe", return_value={((0,), (1,))}),
        ):
            x = ph.point("t", io.BytesIO(raw), 1)
        self.assertEqual(x["known"], 0)
        self.assertEqual(x["rules_open, OG ties by moves"], 7 / 8)
        self.assertEqual(x["original, OG ties by moves"], 7 / 8)
        self.assertIsNone(x["no optimal/rules"])
        self.assertIsNone(x["at zero/false"])

    def test_seed_intervals_and_empty_ratios(self):
        def fake(seed, task):
            return [
                dict.fromkeys(ph.METRICS, None if task == "woods14" and i == 0 else i + (seed - 42) / 20)
                for i in range(len(ph.CONFIG[task]["targets"]))
            ]

        data = {s: {a: {t: fake(s, t) for t in ph.CONFIG} for a in ph.ARMS} for s in ph.SEEDS}
        rows = list(ph.table(data))
        self.assertEqual(len(rows), 2 * 2 * 10 * 7)
        self.assertTrue(all(r["analysis"] == "post hoc" and r["step"] != 4000000 for r in rows))
        first = next(r for r in rows if r["group"] == "no_aliasing" and r["step"] == "primary")
        self.assertEqual(first["empty"], 20)
        self.assertAlmostEqual(first["mean"], (8 * 3.5 + 4.5) / 9 + 0.475)
        self.assertAlmostEqual(first["high"] - first["mean"], 2.093024054408263 * 1.75**0.5 / 20)
        last = next(r for r in rows if r["group"] == "no_aliasing" and r["step"] == "final")
        self.assertAlmostEqual(last["mean"], 7 + 1 / 9 + 0.475)

    def test_posthoc_chain(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(jobs, "WORK", Path(d)),
            patch.object(jobs, "guard"),
            patch.object(
                jobs, "account", return_value={"failed": [], "spent_seconds": 0, "reserved_seconds": 0}
            ),
            patch.object(jobs.prior, "grant", return_value={"account_tasks": 0}) as grant,
            patch.object(jobs.prior, "admission", return_value={}) as admission,
        ):
            (Path(d) / "submissions").mkdir()
            slurm = Mock()
            slurm.submit.side_effect = [(101, {}), (102, {})]
            jobs.submit(slurm, "seeds", "rev")
            jobs.submit(slurm, "table", "rev", 101)
            self.assertEqual((grant.call_count, admission.call_count), (4, 2))
            first, last = [c.args[0] for c in slurm.submit.call_args_list]
            self.assertIn("--array=0-9%10", first)
            self.assertIn("--hold", first)
            self.assertIn("--dependency=afterok:101", last)
            self.assertIn("--kill-on-invalid-dep=yes", last)
            info = jobs.manifest("seeds", "rev")
            self.assertEqual(functools.reduce(operator.iadd, info["runs"], []), list(range(42, 62)))
            self.assertEqual(len(info["assignments"]), 1120)
            self.assertEqual(jobs.reservation(info) + jobs.reservation(jobs.manifest("table", "rev")), 12600)
