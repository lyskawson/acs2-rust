import os
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import execute as e
from protocols import assignment, SHARED, key
from grid_protocol import atomic_json


class Driver(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for folder in ("build", "assignments", "submissions", "runs"):
            (self.root / folder).mkdir()
        for attr, path in [
            ("ROOT", self.root),
            ("STOP", self.root / "STOP.json"),
            ("SUBMIT_STOP", self.root / "SUBMIT-STOP.json"),
            ("BINARY", self.root / "build/test"),
        ]:
            self.enterContext(patch.object(e, attr, path))
        self.enterContext(patch.dict(os.environ, SLURM_JOB_ID="12", SLURM_JOB_PARTITION=e.PARTITION))
        self.enterContext(patch.object(Path, "is_relative_to", return_value=True))

    def test_budget_fresh_dependencies_commands_and_grant_per_array(self):
        scheduler = Mock()
        scheduler.submit.side_effect = [(i, {}) for i in range(10, 17)]
        scheduler.action.return_value = dict(exit_code=0)
        state = dict(spent_seconds=0, reserved_seconds=0, failed=[])
        chain = {}
        with (
            patch.object(e, "ledger", return_value=state),
            patch.object(e, "grant", return_value=dict(account_tasks=5)) as grant,
        ):
            for part in e.LIMITS:
                chain[part] = e.submit(part, "abc", chain, scheduler)
                record = e.read(self.root / "submissions" / (part + ".json"))
                cmd = record["command"]
                self.assertEqual(e.load_plan(Path(cmd[-2]), cmd[-1]), e.manifest(part, "abc"))
                self.assertEqual(scheduler.action.call_args.args[0], ["sbatch", "--test-only", *cmd[1:]])
                self.assertEqual(scheduler.submit.call_args.args[0], cmd)
                if part == "build":
                    self.assertIn("--hold", cmd)
                else:
                    self.assertIn("--kill-on-invalid-dep=yes", cmd)
                    deps = "11:12:13:14:15" if part == "results" else "10"
                    self.assertIn("--dependency=afterok:" + deps, cmd)
                state["reserved_seconds"] = record["bound"]
        self.assertEqual(grant.call_count, 7)
        self.assertEqual(state["reserved_seconds"], 4510 * 60)
        batches = e.batches()
        pilot, controls = e.runs()
        self.assertEqual(sorted(key(r) for b in batches["control"] for r in b), sorted(map(key, controls)))
        self.assertEqual(
            sorted(key(r) for k, v in batches.items() if k != "control" for b in v for r in b),
            sorted(map(key, pilot)),
        )
        self.assertEqual(sum(len(x) for x in batches.values()), 116)
        with self.assertRaisesRegex(ValueError, "fresh chain"):
            e.submit("build", "abc", {"previous": 99}, scheduler)

    def test_denial_and_budget(self):
        scheduler = Mock()
        scheduler.action.return_value = dict(exit_code=1)
        with patch.object(e.time, "sleep") as pause, self.assertRaises(RuntimeError):
            e.admission(scheduler, ["sbatch", "--parsable"])
        self.assertEqual(scheduler.action.call_count, 3)
        self.assertEqual([x.args for x in pause.call_args_list], [(60,), (60,)])
        with patch.object(e, "account", return_value=dict(spent_seconds=1, reserved_seconds=80 * 3600)):
            with self.assertRaisesRegex(ValueError, "budget"):
                e.ledger(scheduler)

    def test_status_records_submission_stop_only(self):
        with patch.object(e, "ledger", return_value=dict(pending=["11"], failed=["12"])):
            e.status(None)
        self.assertEqual(e.read(e.SUBMIT_STOP)["failed"], ["12"])
        with self.assertRaises(e.SubmissionStopped):
            e.main(["worker", "path", "sha"])
        self.assertFalse(e.STOP.exists())

    def test_worker_checks_binary_before_measurement(self):
        item = e.manifest("short", "abc")
        path = self.root / "assignments/short.json"
        atomic_json(path, item)
        e.BINARY.write_bytes(b"first")
        atomic_json(e.BINARY.parent / "binary.json", dict(commit="abc", sha256=e.digest(e.BINARY)))
        with (
            patch.object(e, "pin"),
            patch.object(e, "verify_allocation", return_value=(0, "node", 800)),
            patch.object(e, "measure") as measure,
            patch.object(Path, "read_text", return_value=e.EXPECTED_CPU),
        ):
            e.worker(path, e.digest(path))
            self.assertEqual(measure.call_count, 1)
            e.BINARY.write_bytes(b"second")
            with self.assertRaisesRegex(ValueError, "binary checksum"):
                e.main(["worker", str(path), e.digest(path)])
            self.assertEqual(measure.call_count, 1)
        self.assertIn("binary checksum", e.read(e.STOP)["error"])
        self.assertFalse(e.SUBMIT_STOP.exists())

    def interruption(self, measurement):
        target = e.STOP if measurement else e.SUBMIT_STOP
        batch = [assignment("maze4", SHARED, s) for s in (42, 43)]
        script = (
            "import sys,time,pathlib;pathlib.Path(sys.argv[1]).touch();time.sleep(0.55);"
            "p=pathlib.Path(sys.argv[2]);(p/'measurements.jsonl').write_text('{}');(p/'decisions.jsonl').touch()"
        )

        def child(cmd, folder, limit, stop):
            return process([sys.executable, "-c", script, str(target), str(folder)], folder, limit, stop)

        process = e.process
        with (
            patch.object(e, "process", side_effect=child),
            patch.object(e, "check_rows", return_value=None),
            patch.object(e, "check_decisions", return_value=0),
            self.assertRaisesRegex(ValueError, "while process" if measurement else "submission STOP"),
        ):
            e.measure(batch, dict(commit="x"), "sample", time.monotonic() + 5)
        first, second = [self.root / "runs" / key(r) for r in batch]
        self.assertEqual((first / "receipt.json").exists(), not measurement)
        self.assertFalse(second.exists())

    def test_submission_stop_blocks_only_next_start(self):
        self.interruption(False)

    def test_measurement_stop_interrupts_active_child(self):
        self.interruption(True)

    def test_submission_exception_never_writes_measurement_stop(self):
        with (
            patch.object(e, "dispatch", side_effect=RuntimeError("test-only refused")),
            self.assertRaises(RuntimeError),
        ):
            e.main(["start", "abc"])
        self.assertTrue(e.SUBMIT_STOP.exists())
        self.assertFalse(e.STOP.exists())
