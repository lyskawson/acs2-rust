import math
import sys
import tempfile
import time
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import dispatch
from analysis import ARMS, CONFIG, GROUPS, PAIR, Q, RATES, SEEDS, ALL, choose, interval, paired, sign
from design import run, key, SVL
from multiplicity import TOLERANCE, holm, p_value


class Limits(unittest.TestCase):
    def test_inclusive_thresholds_in_registered_outputs(self):
        stars = {(a, g): 0.05 for g in GROUPS for a in (Q, ALL)}
        for gap, included in [(0, True), (1e-12, True), (1.01e-12, False), (-1.01e-12, True)]:
            scores, costs = {}, {}
            for task in CONFIG:
                for a, rate in ARMS:
                    for seed in SEEDS:
                        v = (0.95 if task == "mazema" else 0.99) - gap if a == Q else 1.0
                        scores[task, a, rate, seed] = dict(primary=0.1, final=v)
                        costs[task, a, rate, seed] = dict(updates_per_step=1)
            out = defaultdict(list)
            paired(out, stars, scores, costs)
            p = next(x for x in out["predictions"] if x["prediction"].startswith("P1 Q"))
            self.assertEqual(p["judgment"], "supported" if included else "contradicted")
            rows = [x for x in out["comparisons"] if x["task"] == "maze4" and x["comparison"] in (1, 2)]
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(x["ceiling"] == (included and x["measure"] == "final") for x in rows))

    def test_selection_and_zero_difference_both_sides(self):
        self.assertEqual(TOLERANCE, 1e-12)
        for v in (0.99e-12, 1e-12, math.nextafter(1e-12, math.inf)):
            inside = v <= 1e-12
            scores = {(t, Q, k, s, "validation"): v if k == 0.9 else 0.0
                      for t in CONFIG for k in RATES for s in PAIR}
            self.assertEqual(choose(scores, Q, GROUPS[0])[0], 0.05 if inside else 0.9)
            family = [dict(task=t, comparison=i, measure=m, mean=0.0, se=0.0, p=1.0)
                      for t in CONFIG for i in range(1, 7) for m in ("primary", "final")]
            for index, direction in enumerate((-1, 1)):
                x = v * direction
                ci = interval([x] * 20)
                self.assertEqual(ci["mean"], 0. if inside else x)
                self.assertEqual(sign(ci), 0 if inside else direction)
                self.assertEqual(p_value(dict(mean=x, se=0)), float(inside))
                family[index].update(mean=x, se=0.0, p=0.0)
                self.assertEqual(sign(interval([x, x, x, x, x * 0.9])), direction)
            self.assertEqual(holm(family), dict(above=int(not inside), below=int(not inside)))


class Stops(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name, value in (("WORK", self.root), ("STOP", self.root / "STOP.json"),
                            ("SUBMIT_STOP", self.root / "SUBMIT-STOP.json"), ("ROOT", Path("/lustre/pd03/test"))):
            self.enterContext(patch.object(dispatch, name, value))

    def test_worker_submission_stop_does_not_create_measurement_stop(self):
        dispatch.SUBMIT_STOP.write_text("{}")
        with self.assertRaises(dispatch.SubmissionStopped):
            dispatch.main(["worker", "path", "sha"])
        self.assertFalse(dispatch.STOP.exists())
        self.assertEqual(dispatch.SUBMIT_STOP.read_text(), "{}")

    def test_failure_origin(self):
        for worker in (False, True):
            with patch.object(dispatch, "worker" if worker else "dispatch", side_effect=OSError("failure")):
                with self.assertRaises(OSError):
                    dispatch.main(["worker", "path", "sha"] if worker else ["grid", "commit"])
            self.assertEqual(dispatch.STOP.exists(), worker)
            self.assertEqual(dispatch.SUBMIT_STOP.exists(), not worker)
            with self.assertRaisesRegex(ValueError, "STOP"):
                dispatch.submit("grid", "commit", [], None)
            (dispatch.STOP if worker else dispatch.SUBMIT_STOP).unlink()

    def exercise(self, measurement):
        target = dispatch.STOP if measurement else dispatch.SUBMIT_STOP
        batch = [run("maze4", SVL, None, s) for s in (43, 44)]
        (self.root / "list").mkdir()
        code = ("import pathlib,sys,time; pathlib.Path(sys.argv[1]).touch(); "
                "time.sleep(1); pathlib.Path(sys.argv[2]).write_text('{}' + chr(10))")
        with (
            patch.object(dispatch, "command", side_effect=lambda b, r, p: [sys.executable, "-c", code, str(target), str(p)]),
            patch.object(dispatch, "validate"),
            patch.object(dispatch, "read_rows", return_value=[dict(cpu_model=dispatch.EXPECTED_CPU)]),
            patch.dict(dispatch.os.environ, SLURM_JOB_ID="123"),
            self.assertRaisesRegex(ValueError, "while process was running" if measurement else "submission STOP"),
        ):
            dispatch.measure_pack(batch, "list", self.root, "node", time.monotonic() + 10, dict(commit="x"), "x")
        first, second = [self.root / "list" / key(r) for r in batch]
        self.assertEqual((first / "receipt.json").exists(), not measurement)
        self.assertEqual((first / "rows.jsonl").exists(), not measurement)
        self.assertFalse(second.exists())
        self.assertEqual(dispatch.STOP.exists(), measurement)

    def test_submission_stop_allows_current_run_only(self):
        self.exercise(False)

    def test_measurement_stop_terminates_current_run(self):
        self.exercise(True)
