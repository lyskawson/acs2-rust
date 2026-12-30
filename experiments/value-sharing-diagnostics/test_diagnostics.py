import copy
import io
import json
import unittest
from unittest.mock import patch

import dispatch
import frozen
from inputs import AT, FC, FO, OG, SEEDS, SL, VALUES, comparable, parent
from pairs import checkpoint, goal_mean, nearest, split_stats, twin_rows, twins, random_walk
from tables import Panel, compare_gap, group_series, interval, split_gap, steps


def decision(score, ties):
    return dict(scores=[score] * 8, ties=[9, 8, ties], added_ties=[7, ties + 1, 2 * ties])


class Choice(unittest.TestCase):
    def test_move_vs_rule_and_cell(self):
        rows = [decision(4, 1), decision(4, 3), decision(4, 6)] + [decision(None, 0)] * 5
        dest = [1, 2, 0, 0, 0, 0, 0, 0]

        def p(v, i, mode="no_wall"):
            return frozen.probabilities(rows, dest, i, v, mode)

        self.assertEqual(p(OG, 0, "original"), {0: 0.1, 1: 0.3, 2: 0.6})
        self.assertEqual(p(OG, 0), {0: 0.25, 1: 0.75})
        self.assertEqual(p(OG, 1), {1: 1 / 3, 2: 2 / 3})
        self.assertEqual(p(FC, 0), {0: 1 / 3, 1: 2 / 3})
        self.assertEqual(p(FO, 0), {0: 0.25, 1: 0.75})
        for v in (AT, SL):
            self.assertEqual(p(v, 0), {0: 0.5, 1: 0.5})

    def test_missing_and_wall(self):
        rows = [decision(0, 2)] + [decision(None, 0)] * 7
        dest = [1, 2] + [0] * 6

        def p(mode):
            return frozen.probabilities(rows, dest, 0, FC, mode)

        self.assertEqual(p("known_moves"), {0: 0.75, 1: 0.25})
        self.assertEqual(p("no_wall"), {0: 1})
        rows[0] = decision(None, 0)
        self.assertEqual(p("original"), dict.fromkeys(range(8), 0.125))
        rows[2] = decision(9, 1)
        self.assertEqual(p("no_wall"), {0: 0.5, 1: 0.5})
        self.assertEqual(p("known_moves"), {0: 0.5, 1: 0.5})

    def test_finite_hitting(self):
        kernel = [[(0, 0.5), (1, 0.5)], [(2, 1)], [(0, 1)]]
        self.assertEqual(frozen.hit(kernel, 2, 1), [0, 1, 1])
        self.assertEqual(frozen.hit(kernel, 2, 3), [0.75, 1, 1])

    def test_exact_from_two_cells(self):
        cells = [[0, 0], [1, 0]]
        geo = dict(walkable_cells=cells, successors=[[1] + [0] * 7, [0] + [1] * 7])
        records = [
            dict(decision(1 if a == 2 else None, 1), step=1, start=cells[1 - j], goal=cells[j], action=a)
            for j in range(2)
            for a in range(8)
        ]
        raw = b"".join(json.dumps(r).encode() + b"\n" for r in records)
        with (
            patch.object(frozen, "geometries", return_value={"tiny": geo}),
            patch.object(frozen, "CONFIG", {"tiny": {"cap": 2}}),
            patch.object(frozen, "universe", return_value={((0, 0), (1, 0))}),
        ):
            values, wall = frozen.exact("tiny", io.BytesIO(raw), 1, io.BytesIO(raw))
            self.assertEqual(wall, 1 / 7)
            for k, x in values.items():
                self.assertEqual(x, 0 if k.endswith("/original") else 1)
            with self.assertRaises(ValueError):
                frozen.exact("tiny", io.BytesIO(raw), 1, io.BytesIO(b"bad\n"))

    def test_stop(self):
        frozen.check_sample(-0.015)
        for x in (-0.01501, 0.016):
            with self.assertRaises(ValueError):
                frozen.check_sample(x)


class Aggregation(unittest.TestCase):
    def test_group_by_seed(self):
        xs = group_series([1, 2], lambda t, s: (s - 42) / 20 if t == 1 else 0.5)
        ci = interval(xs)
        self.assertAlmostEqual(ci["mean"], 0.4875)
        self.assertAlmostEqual(ci["high"] - 0.4875, 2.093024054408263 * (1.75**0.5) / 40)
        self.assertNotIn(4000000, steps(["maze4", "woods14"]))
        panel = Panel(["maze4", "woods14"], "arm")
        for t in panel.tasks:
            for s in SEEDS:
                for k in steps(panel.tasks):
                    for v in VALUES:
                        for cap in ("L", "extended"):
                            panel.series[t, s, k, v, cap] = float(k == "final" and t == "woods14")
        curves = list(panel.curves())
        self.assertEqual(len(curves), 144)
        self.assertEqual([x["mean"] for x in curves], [0] * 128 + [0.5] * 16)

    def test_control(self):
        self.assertEqual(nearest([30000, 100000], 2000000, 35), 30000)
        self.assertEqual(checkpoint("woods14", "equal_steps"), 300000)
        self.assertEqual(checkpoint("mazee3_alcs", "equal_steps"), 30000)
        self.assertEqual(checkpoint("mazee3_alcs", "last"), 300000)
        self.assertEqual(goal_mean({(1, 1): 1, (1, 2): 0, (2, 2): 0}, {1: [1], 2: [1, 2], 3: []}), 0.5)

    def test_twin_mass(self):
        geo = dict(walkable_cells=[[0], [1], [2]], perceptions=["abcdefgh", "abcdefgh", "12345678"])
        twin = twins(geo)
        self.assertEqual(twin, {(0,), (1,)})
        data = {}
        for i in [1, 3]:
            ends = [(j, (0,)) for j in range(i)] + [(4, (2,))]
            data[i] = split_stats(
                {SL: dict.fromkeys(ends, 0), AT: {p: int(p[0] in (0, 4)) for p in ends}}, twin
            )
            data[i].update({k: 19 * v for k, v in data[i].items()})
        pooled, _, equal, _ = twin_rows(data, "success_L", "arm")
        self.assertAlmostEqual(pooled["pair_share"], 4 / 6)
        self.assertAlmostEqual(equal["pair_share"], 0.625)
        self.assertAlmostEqual(equal[AT], 0.6)
        self.assertAlmostEqual(equal["gap_share"], 0.5)

    def test_contributions(self):
        a, b = {1: 1, 2: 0, 3: 0, 4: 1}, {1: 0, 2: 1, 3: 1, 4: 1}
        self.assertEqual(split_gap(a, b, {1}, -0.25), [0.25, -0.5])
        with self.assertRaises(ValueError):
            split_gap(a, b, {1}, 0)
        with self.assertRaises(ValueError):
            compare_gap([0.1, -0.2], 0.1)
        compare_gap([0.1, -0.2], -0.1)

    def test_floor(self):
        random, hidden = random_walk("mazef2_alcs")
        self.assertEqual(random["L"], 1341 / 7168)
        self.assertGreater(random["steps100"], random["L"])
        self.assertTrue(hidden)

    def test_storage_order(self):
        panel = Panel(["a", "b", "c"], "arm")
        for n, t in enumerate(panel.tasks, 1):
            for seed in SEEDS:
                panel.entries[t, seed] = dict(dict.fromkeys(VALUES, n), action_table=1 if seed % 2 else 4)
        self.assertEqual(
            list(panel.stored())[-1],
            dict(task="group", median_ratio=1.25, min_ratio=0.625, max_ratio=1.875),
        )


class Driver(unittest.TestCase):
    def test_grid(self):
        plan = dispatch.schedule()
        runs = sum(plan["short"]["runs"], [])
        self.assertEqual(len(runs), 360)
        self.assertEqual({r["seed"] for r in runs}, set(range(42, 62)))
        self.assertEqual(
            [parent.key(r) for r in runs if r.get("check_table")], ["mazema-moves_by_shared-43"]
        )
        for r in runs:
            self.assertEqual(r["group"], "no_aliasing")
            self.assertEqual(r["decision_targets"], [1000, 3000, 10000, 30000])
            self.assertEqual(r["targets"], r["decision_targets"])
        self.assertEqual(sum(map(dispatch.reservation, plan.values())), 18900)

    def test_all_valuations_and_models(self):
        sample = dict(
            archive=dict(host="x", knowledge=0.5),
            models=dict(main=1),
            values={v: dict(update_cpu=1.0, success=0.0) for v in VALUES},
        )
        other = copy.deepcopy(sample)
        other["archive"]["host"] = "y"
        other["values"][FC]["update_cpu"] = 2.0
        parent.equal(comparable(sample), comparable(other))
        for d, k, x in [(other["models"], "main", 2), (other["values"][FC], "success", -0.0)]:
            old = d[k]
            d[k] = x
            with self.assertRaises(ValueError):
                parent.equal(comparable(sample), comparable(other))
            d[k] = old

    def test_submit_guard_and_dependencies(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(dispatch, "ROOT", Path(d)),
            patch.object(dispatch, "guard"),
            patch.object(
                dispatch, "ledger", return_value=dict(failed=[], spent_seconds=0, reserved_seconds=0)
            ),
            patch.object(dispatch.prior, "grant", return_value=dict(account_tasks=0)),
            patch.object(dispatch.prior, "admission", return_value={}),
        ):
            for name in ("submissions", "assignments"):
                (Path(d) / name).mkdir()
            scheduler = Mock()
            scheduler.submit.side_effect = [(1, {}), (2, {}), (3, {})]
            jobs = {}
            for part in dispatch.schedule():
                jobs[part] = dispatch.submit(part, "commit", jobs, scheduler)
            commands = [c.args[0] for c in scheduler.submit.call_args_list]
            self.assertIn("--hold", commands[0])
            self.assertIn("--array=0-19%20", commands[1])
            self.assertIn("--dependency=afterok:1", commands[1])
            self.assertIn("--dependency=afterok:1:2", commands[2])
            self.assertIn("--kill-on-invalid-dep=yes", commands[2])
            with self.assertRaises(ValueError):
                dispatch.submit("build", "commit", {}, scheduler)

    def test_group_gap_ratio(self):
        def row(x):
            levels = {f"{v}/{m}": x for v, m in frozen.VARIANTS}
            levels["full_observation/original"] = 0.75
            levels["full_observation/no_wall"] = 0.8
            levels["observation_goal/no_wall"] = 0.7
            return dict(
                levels=levels, wall=0.3, sampled={v: levels[f"{v}/original"] for v in frozen.POLICIES}
            )

        records = {("arm", 1000): [row(0.25), row(0.5)] * 90}
        rows = list(frozen.wall_table(records))
        item = next(r for r in rows if "share_removed" in r)
        self.assertAlmostEqual(item["share_removed"], 1 - 0.1 / 0.375)
        self.assertAlmostEqual(item["full_observation_minus"], 0.05)

    def test_control_archive_all_seeds(self):
        import pairs
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            spec = parent.assignment("mazema", "moves_by_shared", 61, (1, 2))
            name = "runs/mazema-moves_by_shared-61-1-2/measurements.jsonl"
            path = root / name
            path.parent.mkdir(parents=True)
            path.write_bytes(b"fixed")
            with patch.object(
                parent, "source_index", return_value=(root, {name: parent.digest(path)})
            ) as index:
                self.assertEqual(pairs.control_source(spec), path)
                index.assert_called_once_with(0)
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    pairs.control_source(spec)

    def test_reduction_only(self):
        import finish

        plan = finish.manifest("revision")
        self.assertEqual(plan["runs"], [])
        self.assertEqual(len(plan["inputs"]), 20)
        state = dict(pending=[], reserved_seconds=0, spent_seconds=838, records=[], failed=[])
        for i in range(22):
            state["records"].append(
                dict(
                    JobIDRaw=str(i),
                    JobID=str(i),
                    State="COMPLETED",
                    ExitCode="0:0",
                    CPUTimeRAW=str(39 if i < 21 else 19),
                )
            )
        state["records"][0].update(JobIDRaw="6755683", State="FAILED", ExitCode="1:0")
        state["failed"].append(state["records"][0])
        finish.verify_prior(state, copy.deepcopy(state))
        changed = copy.deepcopy(state)
        changed["records"][-1]["JobIDRaw"] = "0"
        with self.assertRaises(ValueError):
            finish.verify_prior(state, changed)
