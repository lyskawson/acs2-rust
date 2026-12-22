import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from protocols import (
    ARMS,
    CONFIG,
    HERE,
    REPO,
    SHARED,
    assignment,
    check_decisions,
    check_rows,
    goals,
    geometries,
    validate,
    run,
)


class Measurement(unittest.TestCase):
    def test_worker_files_and_mutations(self):
        for task in ("maze4", "cassandra4x4_alcs"):
            for arm, goal in [(a, None) for a in ARMS] + [(SHARED, goals(task)[1])]:
                with tempfile.TemporaryDirectory() as d, patch.dict(CONFIG[task], targets=[20, 71]):
                    spec = assignment(task, arm, 42, goal)
                    folder = Path(d)
                    subprocess.run(
                        [REPO / "target/release" / HERE.name, json.dumps(spec), folder], check=True
                    )
                    rows = [
                        json.loads(line)
                        for line in (folder / "measurements.jsonl").read_bytes().splitlines()
                    ]
                    for x in rows:
                        x["source_state"] = "clean"
                    commit = rows[0]["commit"]
                    with patch("protocols.compare_archive") as compare:
                        check_rows(rows, spec, commit)
                        if not goal:
                            validate(
                                compare.call_args.args[0],
                                run(task, ARMS[arm], None, 42),
                                commit,
                                diagnostics=True,
                            )
                    table = folder / "decisions.jsonl"
                    n = len(geometries()[task]["walkable_cells"])
                    self.assertEqual(check_decisions(table, spec), 0 if goal else n * (n - 1) * 8)
                    for mutate in [
                        lambda r: r["values"]["shared"]["L"].update(cap=100),
                        lambda r: r["values"]["goal"]["extended"]["starts"].pop(),
                        lambda r: r["values"].pop("state_list"),
                        lambda r: r["assignment"].update(group="other"),
                        lambda r: r["values"]["action_table"]["L"].update(
                            stream=r["values"]["shared"]["L"]["stream"]
                        ),
                    ]:
                        changed = copy.deepcopy(rows)
                        mutate(changed[0])
                        with self.assertRaises(ValueError):
                            check_rows(changed, spec, commit)
                    if goal:
                        rows[-1]["control_starts"][0][0] = list(goal)
                        with self.assertRaisesRegex(ValueError, "training starts"):
                            check_rows(rows, spec, commit)


class ArchiveCoverage(unittest.TestCase):
    def test_real_archives_on_both_sides_of_pair_boundary(self):
        import gzip
        from contextlib import ExitStack
        from protocols import check_identity

        with gzip.open(HERE / "archive_excerpt.json.gz") as f:
            examples = json.load(f)
        refs, supplements, lookup = {}, {}, {}
        for item in examples:
            x = item["row"]
            lookup[item["source"], item["sha256"]] = x
            if "supplement" in item:
                v = item["supplement"]
                supplements[v["configuration_id"], int(v["seed"])] = v
            else:
                refs[x["task"], x["agent"], x["seed"]] = item

        def read_row(path, sha):
            return [copy.deepcopy(lookup[str(path), sha])]

        with ExitStack() as stack:
            for module in ("analysis", "protocols"):
                stack.enter_context(patch(module + ".references", return_value=refs))
                stack.enter_context(patch(module + ".diagnostic_sources", return_value=supplements))
            stack.enter_context(patch("analysis.ARCHIVE", Path("per-goal-reward-ablation")))
            stack.enter_context(patch("analysis.read_rows", side_effect=read_row))
            for t in ("mazema", "cassandra4x4_alcs"):
                stack.enter_context(patch.dict(CONFIG[t], targets=[1000]))
                for arm in ARMS:
                    for s in (43, 47):
                        with self.subTest(task=t, arm=arm, seed=s), tempfile.TemporaryDirectory() as d:
                            r = assignment(t, arm, s)
                            subprocess.run(
                                [REPO / "target/release" / HERE.name, json.dumps(r), d], check=True
                            )
                            x = json.loads((Path(d) / "measurements.jsonl").read_bytes())
                            x["source_state"] = "clean"
                            evidence = check_rows([x], r, x["commit"])
                            check_identity(evidence, r)
                            self.assertEqual(evidence["pairs"] > 0, s == 43)
                            self.assertEqual(
                                evidence["supplement"] is not None, (t, arm, s) == ("mazema", SHARED, 43)
                            )
                            with self.assertRaises(ValueError):
                                check_identity(dict(evidence, pairs=0 if s == 43 else 1), r)
                            test = x["archive"]["evaluation_blocks"]["test"]
                            if s == 43:
                                test["starts"][0]["first_action"] ^= 1
                                with self.assertRaises(ValueError):
                                    check_rows([x], r, x["commit"])
                            test["starts"] = None if s == 43 else []
                            with self.assertRaises(ValueError):
                                check_rows([x], r, x["commit"])
