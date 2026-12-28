import os
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import grid_run as g
from grid_protocol import atomic_json


class Grid(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        work = root / "stage2"
        for name, value in dict(
            ROOT=root, WORK=work, STOP=work / "STOP.json", SUBMIT_STOP=work / "SUBMIT-STOP.json"
        ).items():
            self.enterContext(patch.object(g, name, value))
        self.enterContext(patch.object(Path, "is_relative_to", return_value=True))
        self.enterContext(patch.object(g.cluster, "BINARY", root / "binary"))
        self.enterContext(
            patch.dict(os.environ, SLURM_JOB_ID="50", SLURM_JOB_PARTITION=g.cluster.PARTITION)
        )
        g.cluster.BINARY.write_bytes(b"first")
        self.enterContext(patch.dict(g.BUILD, sha256=g.digest(g.cluster.BINARY)))
        atomic_json(root / "binary.json", g.BUILD)
        (root / "reduction").mkdir()
        for attr, name in [("FAILURE", "STOP.json"), ("SUBMISSION", "SUBMIT-STOP.json")]:
            (root / name).write_text(name)
            self.enterContext(patch.object(g, attr, g.digest(root / name)))
        rows = [
            dict(JobIDRaw=str(i), State="COMPLETED", ExitCode="0:0", CPUTimeRAW="144") for i in range(118)
        ]
        rows.append(dict(JobIDRaw="6665799", State="FAILED", ExitCode="1:0", CPUTimeRAW="145"))
        self.old = dict(
            records=rows,
            spent_seconds=17137,
            reserved_seconds=0,
            failed=[],
            pending=[],
            prior_failures=rows[-1:],
        )
        self.path = root / "reduction/final-accounting.json"
        atomic_json(self.path, self.old)
        self.enterContext(patch.object(g, "PRIOR", g.digest(self.path)))
        self.enterContext(redirect_stdout(StringIO()))

    def test_whole_chain_and_budget(self):
        with (
            patch.object(g, "guard"),
            patch.dict(g.BUILD, sha256=g.read(g.HERE / "plan.json")["measurement"]["sha256"]),
        ):
            s = Mock()
            s.action.return_value = dict(exit_code=0)
            parts = g.schedule()
            state = dict(self.old)
            with (
                patch.object(g.cluster, "grant", return_value=dict(account_tasks=1)) as grant,
                patch.object(g, "ledger", side_effect=lambda _: state),
            ):

                def advance(cmd, *args):
                    i = s.submit.call_count - 1
                    state["reserved_seconds"] += g.reservation(list(parts.values())[i])
                    return 100 + i, {}

                s.submit.side_effect = advance
                g.start("abc", s)
                self.assertEqual(grant.call_count, len(parts))
                with self.assertRaisesRegex(ValueError, "fresh chain"):
                    g.submit("scout", "abc", {"old": 42}, s)
            self.assertEqual(s.method_calls[-1][0], "release")
            s.release.assert_called_once_with(100, g.cluster.USER)
            for i, (name, part) in enumerate(parts.items()):
                cmd = s.submit.call_args_list[i].args[0]
                self.assertEqual(s.action.call_args_list[i].args[0], ["sbatch", "--test-only", *cmd[1:]])
                data = g.load_plan(Path(cmd[-2]), cmd[-1])
                self.assertEqual(data, g.manifest(name, "abc"))
                self.assertEqual(data["approval"]["cumulative_cpu_hours"], 220)
                if i == 0:
                    self.assertIn("--hold", cmd)
                    self.assertIn("--array=0-1%2", cmd)
                    self.assertEqual(
                        part["runs"], [[g.assignment("maze4", a, s) for s in range(43, 48)] for a in g.ARMS]
                    )
                else:
                    deps = "100" if part["runs"] else ":".join(str(x) for x in range(100, 100 + i))
                    self.assertIn("--dependency=afterok:" + deps, cmd)
                    self.assertIn("--kill-on-invalid-dep=yes", cmd)
            self.assertEqual(g.read(g.WORK / "submissions/analysis.json")["bound"], 687397)
            actual = sorted(
                (r[0]["task"], r[0]["arm"], [x["seed"] for x in r], item["limit"])
                for item in parts.values()
                for r in item["runs"]
            )
            self.assertEqual(
                actual,
                sorted(
                    (p["task"], p["arm"], p["seeds"], p["limit_seconds"])
                    for p in g.read(g.HERE / "plan.json")["packs"]
                ),
            )

    def test_authorized_prior_only(self):
        g.guard()
        for path in (g.ROOT / "STOP.json", g.ROOT / "SUBMIT-STOP.json", self.path):
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            with self.assertRaises(ValueError):
                g.guard()
            path.write_bytes(data)
        self.old["records"][0]["State"] = "FAILED"
        atomic_json(self.path, self.old)
        with (
            patch.object(g, "PRIOR", g.digest(self.path)),
            self.assertRaisesRegex(ValueError, "old ledger"),
        ):
            g.guard()

    def test_cumulative_limit_duplicates_and_stop_files(self):
        g.WORK.mkdir()
        state = dict(
            records=[],
            failed=["77"],
            spent_seconds=19200,
            pending=["1"],
            reserved_seconds=220 * 3600 - 17137 - 19200,
        )
        with patch.object(g.cluster, "account", return_value=state):
            g.status(None)
            self.assertTrue(g.SUBMIT_STOP.exists())
            with self.assertRaises(g.cluster.SubmissionStopped):
                g.main(["worker", "file", "sha"])
            self.assertFalse(g.STOP.exists())
            state["reserved_seconds"] += 1
            with self.assertRaisesRegex(ValueError, "budget"):
                g.ledger(None)
            state["records"] = self.old["records"][:1]
            with self.assertRaisesRegex(ValueError, "duplicate"):
                g.ledger(None)

    def test_pinned_program_and_stop_for_running_process(self):
        g.WORK.mkdir()
        (g.WORK / "runs").mkdir()
        r = g.assignment("maze4", "moves_by_shared", 47)

        def interrupt(cmd, folder, remaining, stop):
            self.assertEqual(stop, g.STOP)
            self.assertEqual(cmd[0], str(g.cluster.BINARY))
            raise TimeoutError()

        with patch.object(g.cluster, "process", side_effect=interrupt), self.assertRaises(TimeoutError):
            g.measure([r], "node", time.monotonic() + 5)
        g.cluster.BINARY.write_bytes(b"replacement")
        atomic_json(g.ROOT / "binary.json", dict(g.BUILD, sha256=g.digest(g.cluster.BINARY)))
        with self.assertRaisesRegex(ValueError, "pinned binary"):
            g.main(["worker", "path", "sha"])
        self.assertTrue(g.STOP.exists())
        self.assertFalse(g.SUBMIT_STOP.exists())
