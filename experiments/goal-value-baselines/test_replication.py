import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import dispatch as d
import replication as rep
from design import CONFIG, SVL
from grid_protocol import require_budget


class Replication(unittest.TestCase):
    def test_exact_packing_and_reservations(self):
        plan = json.loads(rep.PLAN.read_bytes())
        groups = rep.groups()
        self.assertEqual(len(groups), 12)
        items = []
        actual = []
        for part, (batches, n) in groups.items():
            for batch in batches:
                self.assertTrue(all(r["pairs"] and r["agent"] == SVL and r["alpha"] is None for r in batch))
                t = batch[0]["task"]
                self.assertTrue(all(r["task"] == t for r in batch))
                items.extend((t, r["seed"]) for r in batch)
                actual.append(dict(task=t, seeds=[r["seed"] for r in batch], limit_seconds=n))
        self.assertCountEqual(items, [(t, s) for t in CONFIG for s in range(43, 62)])
        self.assertCountEqual(actual, plan["packs"])
        self.assertEqual(len(actual), 182)
        self.assertEqual(d.BUDGET, 120)
        current = dict(records=[dict(JobIDRaw="2", CPUTimeRAW="20")], spent_seconds=20, reserved_seconds=13)
        old = dict(records=[dict(JobIDRaw="1", CPUTimeRAW="10961")], pending=[], reserved_seconds=0,
                   spent_seconds=10961, stopped_attempts=[1, 2, 3])
        with patch.object(rep, "load_plan", return_value=old):
            state = rep.cumulative(Path(), current)
            self.assertEqual(require_budget(0, state, 299820, d.BUDGET), 310814)
            with self.assertRaises(ValueError):
                require_budget(0, state, 421007, d.BUDGET)
            current["records"][0]["JobIDRaw"] = "1"
            with self.assertRaisesRegex(ValueError, "duplicate"):
                rep.cumulative(Path(), current)

    def test_grid_submission_checks_each_array_and_never_uses_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("submissions", "list", "assignments", "slurm-commands"):
                (root / name).mkdir()
            (root / "submissions/verify.json").touch()
            scheduler = Mock()
            scheduler.submit.return_value = (123, {})
            state = dict(pending=[], failed=[], spent_seconds=10961, reserved_seconds=0)
            with (
                patch.multiple(d, WORK=root, SUB=root / "submissions", STAGE2=True),
                patch.object(d, "Slurm", return_value=scheduler),
                patch.object(d, "read", return_value=d.BUILD_ID),
                patch.object(d, "digest", return_value=d.BUILD_ID["sha256"]),
                patch.object(d, "pin"), patch.object(d, "guard"),
                patch.object(d, "ledger", return_value=state),
                patch.object(rep, "registered_tables"),
                patch.object(d, "grant", return_value=dict(account_tasks=0)) as grant,
                patch.object(d, "admission", return_value={}) as admission,
                patch("builtins.print"),
            ):
                d.replicate("grid", "commit")
                self.assertEqual((grant.call_count, admission.call_count, scheduler.submit.call_count), (12, 12, 12))
                self.assertEqual(sum(call.args[0] for call in grant.call_args_list), 299820)
                for call in scheduler.submit.call_args_list:
                    cmd = call.args[0]
                    self.assertFalse(any("dependency" in option for option in cmd))
                    self.assertIn("--no-requeue", cmd)
                    self.assertNotIn("--hold", cmd)
                with self.assertRaisesRegex(ValueError, "prior submissions"):
                    d.replicate("grid", "commit")
