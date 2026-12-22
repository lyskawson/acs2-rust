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
