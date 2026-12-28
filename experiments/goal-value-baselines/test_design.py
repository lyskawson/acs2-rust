import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch, Mock

from design import A, ALL, CONFIG, H, Q, R, REPO, SVL, command, identity, key, run, runs, validate
import dispatch


class Design(unittest.TestCase):
    def test_run_matrix_and_limits(self):
        self.assertEqual([len(runs(p)) for p in ("identity", "scout", "grid", "list")], [9, 224, 4256, 28])
        costs = {(r["task"], r["agent"], r["alpha"]): 1 + r["alpha"] for r in runs("scout")}
        bins, limit = dispatch.pack(costs)
        self.assertEqual(len(bins), 152)
        self.assertCountEqual([key(r) for b in bins for r in b], [key(r) for r in runs("grid")])
        self.assertGreaterEqual(limit, max(sum(1 + r["alpha"] for r in b) for b in bins) * 1.8 + 120)
        self.assertEqual(sum(r["pairs"] for p in ("scout", "grid") for r in runs(p)), 1960)
        self.assertTrue(all("--second-test-cap" not in command("bin", r, "x") for r in runs("identity")))
        with self.assertRaises(ValueError):
            runs("remaining")
        for bad in [("acs2her", None), (Q, None), (R, 0.05), (SVL, 0.5), (ALL, 0.3)]:
            with self.assertRaises(ValueError):
                run("maze4", *bad, 42)

    def test_retry_test_only(self):
        scheduler = Mock()
        scheduler.action.side_effect = [dict(exit_code=1), dict(exit_code=1), dict(exit_code=0)]
        with patch.object(dispatch.time, "sleep") as sleep:
            dispatch.admission(scheduler, ["sbatch", "job"])
            self.assertEqual(sleep.call_count, 2)
            scheduler.action.assert_called_with(["sbatch", "--test-only", "job"])

    def test_identity_nested_binary64_and_provenance(self):
        base = [
            dict(nominal_step=i, commit="old", cpu_model="a", starts=[dict(q=0.0, a=True)], extra=7)
            for i in range(4)
        ]
        new = [
            dict(nominal_step=i, commit="new", cpu_model="b", starts=[dict(q=0.0, a=True)]) for i in range(4)
        ]
        self.assertEqual(len(identity(new, base, "new", "old")["unshared"]), 4)
        for k, v in [("q", -0.0), ("a", 1)]:
            x = copy.deepcopy(new)
            x[1]["starts"][0][k] = v
            with self.assertRaises(ValueError):
                identity(x, base, "new", "old")
        with self.assertRaises(ValueError):
            identity(new, base, "new", "incorrect")

    def test_both_protocols_through_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            for task in ["maze4", "cassandra4x4_alcs"]:
                with patch.dict(CONFIG[task], targets=[8, 27]):
                    for a, k, s in [
                        (A, None, 42),
                        (R, None, 42),
                        (H, None, 42),
                        (SVL, None, 42),
                        (Q, 0.2, 47),
                        (ALL, 0.9, 42),
                        (Q, 0.05, 61),
                    ]:
                        r = run(task, a, k, s)
                        out = Path(tmp) / "rows"
                        subprocess.run(
                            command(REPO / "target/release/acs2-measure", r, out),
                            capture_output=True,
                            check=True,
                        )
                        rows = [json.loads(line) for line in out.read_text().splitlines()]
                        for row in rows:
                            row["source_state"] = "clean"
                        commit = rows[0]["commit"]
                        validate(rows, r, commit)
                        for field, value in [("agent", "other"), ("group", "bad"), ("alpha", 0.5)]:
                            with self.assertRaises(ValueError):
                                validate(rows, dict(r, **{field: value}), commit)
                        if k:
                            rows[0]["agent_parameters"]["alpha"] = 0.5
                            with self.assertRaises(ValueError):
                                validate(rows, r, commit)
                            rows[0]["agent_parameters"]["alpha"] = k
                        b = rows[0]["evaluation_blocks"]
                        b["test"], b["training"] = b["training"], b["test"]
                        with self.assertRaises(ValueError):
                            validate(rows, r, commit)

    def test_delivery_member_checks_and_selected_tables(self):
        from delivery import seal, verify, digest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "source"
            (root / "tables").mkdir(parents=True)
            (root / "tables/data.csv").write_text("measure\n1\n")
            (root / "rows.jsonl").write_bytes(b"x" * 1100000)
            out = Path(tmp) / "verified"
            seal(root)
            directory = root / "delivery"
            path = directory / "sha256.json"
            self.assertEqual(verify(directory, digest(path), out)["members"], 2)
            self.assertFalse((out / "rows.jsonl").exists())
            self.assertEqual((out / "tables/data.csv").read_bytes(), (root / "tables/data.csv").read_bytes())
            receipt = json.loads(path.read_text())
            receipt["members"]["rows.jsonl"] = "0" * 64
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "member digest"):
                verify(directory, digest(path))

    def test_only_three_incomplete_pilots_and_no_expired_dependencies(self):
        import continuation as c

        bins, limit = dispatch.layout("retry")
        self.assertEqual([x[0]["task"] for x in bins], ["mazee1_alcs", "mazee2_alcs", "mazee3_alcs"])
        self.assertEqual(sum(c.PREFIXES[x[0]["task"]][0] for x in bins), 17)
        self.assertTrue(all(len(x) == 1 and x[0]["agent"] == SVL and x[0]["seed"] == 42 for x in bins))
        self.assertLess(2602 + limit * 3 + 152 * 240, 250 * 3600)
        with (
            patch.object(dispatch, "RESUMED", True),
            patch.object(dispatch, "pin"),
            patch.object(dispatch, "guard"),
            patch.object(dispatch, "status", return_value=dict(pending=[], failed=[])),
            patch.object(dispatch, "read", return_value=dict(job=1234)),
            patch.object(dispatch, "submit") as submit,
        ):
            dispatch.dispatch("analysis", "ops")
            self.assertEqual(submit.call_args.args[:3], ("analysis", "ops", []))

    def test_prior_cost_immutable_and_deduplicated(self):
        import continuation as c

        rows = [
            dict(JobID=str(i), JobIDRaw=str(i), State="COMPLETED", ExitCode="0:0", CPUTimeRAW="10")
            for i in range(66)
        ]
        old = dict(
            records=rows,
            failed=[dict(JobIDRaw=str(i)) for i in range(6654303, 6654306)],
            pending=[],
            raw="",
            reserved_seconds=0,
            spent_seconds=2602,
        )
        self.assertEqual(c.prior_charge(old, old), 2602)
        with self.assertRaises(ValueError):
            c.prior_charge(old, dict(records=rows[1:]))
        with self.assertRaises(ValueError):
            c.merge_ledger(old, dict(records=rows[:1], spent_seconds=1))
        self.assertEqual(c.merge_ledger(old, dict(records=[], spent_seconds=4))["spent_seconds"], 2606)

    def test_stopped_prefix_keeps_all_pair_fields(self):
        import continuation as c

        r = c.retries()[0]
        rows = [
            dict(
                nominal_step=i,
                commit=c.BUILD_ID["commit"],
                test_caps=dict(extended=dict(cumulative_cpu_seconds=2.0, starts=[dict(steps=i)])),
            )
            for i in range(7)
        ]
        current = copy.deepcopy(rows)
        current[1]["test_caps"]["extended"]["cumulative_cpu_seconds"] = 10.0
        with patch.object(c, "read_rows", return_value=rows):
            self.assertEqual(c.compare_prefix(Path("fixture"), r, current)["rows"], 7)
            current[6]["test_caps"]["extended"]["starts"][0]["steps"] = 0
            with self.assertRaises(ValueError):
                c.compare_prefix(Path("fixture"), r, current)
