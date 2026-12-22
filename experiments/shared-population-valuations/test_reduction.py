import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import control
import reduction
from protocols import CONFIG, SEEDS, VALUES, assignment, digest, goals, distances, key, SHARED
from grid_protocol import atomic_json


class Reduction(unittest.TestCase):
    def test_table_export_keeps_fixed_coordinates_and_goal_valuation(self):
        t = "mazef2_alcs"
        controls = [assignment(t, SHARED, s, g) for g in goals(t) for s in SEEDS]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "build").mkdir()
            atomic_json(root / "build/binary.json", {})
            for r in controls:
                g = tuple(r["goal"])
                path = root / "runs" / key(r)
                path.mkdir(parents=True)

                def block(i):
                    return {"starts": [dict(start=s, success=s[1] % 2 == i % 2) for s in distances(t, g)]}

                with (path / "measurements.jsonl").open("w") as stream:
                    for i, step in enumerate(r["targets"]):
                        data = {
                            v: dict(
                                L=block(i),
                                extended=block(i + 1),
                                entries=2,
                                logical_bytes=16,
                                update_cpu=1,
                                evaluation_cpu=2,
                            )
                            for v in VALUES
                        }
                        print(
                            json.dumps(
                                dict(nominal_step=step, assignment=r, rules=3, cache_cpu=0, values=data)
                            ),
                            file=stream,
                        )
                (path / "decisions.jsonl").touch()
                atomic_json(
                    path / "receipt.json",
                    dict(
                        run=r,
                        binary={},
                        job=9,
                        sha256=digest(path / "measurements.jsonl"),
                        decisions_sha256=digest(path / "decisions.jsonl"),
                        usage=dict(
                            elapsed_seconds=3, user_cpu_seconds=2, system_cpu_seconds=1, peak_rss=20
                        ),
                    ),
                )
            ledger = dict(records=[dict(JobIDRaw="9", CPUTimeRAW="180", State="COMPLETED", ExitCode="0:0")])
            with (
                patch.object(control, "runs", return_value=([], controls)),
                patch.object(control, "CONFIG", {t: CONFIG[t]}),
                patch.object(control, "forecasts", return_value=[dict(seed=43)]),
                patch.object(control, "from_forecast", return_value={}),
            ):
                control.generate(root, ledger, root / "tables")
            with (root / "tables/control-goals.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 60 * 6 * 4)
            self.assertEqual({tuple(json.loads(x["fixed_goal"])) for x in rows}, set(goals(t)))
            self.assertTrue(all(x["goal"] == x["shared"] for x in rows))
            self.assertGreater(len({x["goal"] for x in rows if x["goal"]}), 1)
            self.assertTrue(any(x["goal"] == "" and x["eligible"] == "0" for x in rows))

    def test_only_exact_failed_export_allocation_can_be_reduced(self):
        failed = dict(JobIDRaw="6665799", JobID="6665799", State="FAILED", ExitCode="1:0", CPUTimeRAW="11")
        rows = [
            dict(JobIDRaw=str(i), JobID=str(i), State="COMPLETED", ExitCode="0:0", CPUTimeRAW="140")
            for i in range(117)
        ]
        rows[0]["CPUTimeRAW"] = str(17003 - 11 - 116 * 140)
        old = dict(
            records=rows + [failed], reserved_seconds=0, spent_seconds=17003, pending=[], failed=[failed]
        )
        reduction.verify_prior(old, old)
        for k, v in [("failed", []), ("pending", ["1"]), ("spent_seconds", 0), ("reserved_seconds", 1)]:
            with self.assertRaises(ValueError):
                reduction.verify_prior(old, dict(old, **{k: v}))
        new = copy.deepcopy(old)
        new["records"][1]["State"] = "FAILED"
        with self.assertRaises(ValueError):
            reduction.verify_prior(old, new)

    def test_service_has_no_training_runs_or_previous_dependency(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            scheduler = Mock()
            scheduler.action.return_value = dict(exit_code=0)
            scheduler.submit.return_value = (73, {})
            with (
                patch.object(reduction, "WORK", root / "reduction"),
                patch.object(reduction, "ROOT", root),
                patch.object(reduction, "guard"),
                patch.object(
                    reduction, "ledger", return_value=dict(spent_seconds=17003, reserved_seconds=0)
                ),
                patch.object(reduction.cluster, "grant", return_value=dict(account_tasks=3)),
            ):
                reduction.submit("test", scheduler)
                record = json.loads((root / "reduction/submissions/reduction.json").read_bytes())
                self.assertEqual(record["bound"], 23003)
                self.assertEqual(record["manifest"]["runs"], [])
                self.assertEqual(len(record["manifest"]["inputs"]), 1976)
                self.assertFalse(any("afterok" in arg for arg in record["command"]))
                scheduler.release.assert_called_once_with(73, reduction.cluster.USER)
