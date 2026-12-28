import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import grid_run as grid
import restart_grid as restart
from waves import admit_parallel_wave


class RestartTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def json(self, file, value):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(value))

    def test_prefix_binary64_pairs_and_missing_row(self):
        old, new = self.root / 'old', self.root / 'new'
        old.mkdir()
        new.mkdir()
        run = dict(task='maze', arm='adaptive', seed=42, targets=[1000, 3000])

        def row(point, value):
            return dict(nominal_step=point, success=value, host='old', wall_seconds_train=1.5,
                        test_caps={'extended': {'pairs': [{'start': [0, 0], 'value': value}],
                                                'cumulative_cpu_seconds': 2.0}},
                        trajectory_utility={'cost': {'learning_cpu_seconds': 2.0, 'draws': 21}})

        def write(path, rows):
            (path / 'rows.jsonl').write_text(''.join(json.dumps(item) + '\n' for item in rows))

        original = [row(1000, .4), row(3000, .7)]
        write(old, original)
        matching = copy.deepcopy(original)
        matching[1].update(host='new', wall_seconds_train=7.6)
        write(new, matching)
        self.assertEqual(restart.prefix_evidence(run, old, new)['rows'], 2)

        bit = copy.deepcopy(matching)
        bit[1]['success'] = math.nextafter(original[1]['success'], math.inf)
        pairs = copy.deepcopy(matching)
        pairs[1]['test_caps']['extended']['pairs'].clear()
        for changed, expected in ((bit, "3000.*success"), (pairs, "3000.*test_caps"),
                                  (matching[:1], 'missing pre-STOP row.*3000')):
            with self.subTest(expected=expected):
                write(new, changed)
                with self.assertRaisesRegex(ValueError, expected):
                    restart.prefix_evidence(run, old, new)
        wrong_point = copy.deepcopy(original)
        wrong_point[1]['nominal_step'] = 9999
        write(old, wrong_point)
        with self.assertRaisesRegex(ValueError, 'checkpoint differs'):
            restart.prefix_evidence(run, old, new)

    def test_offline_verification_rejects_missing_duplicate_and_forged_receipts(self):
        run = dict(task='maze', arm='adaptive', seed=42, targets=[1])
        approval = {'prior': {'old_0': dict(run, State='FAILED')}}
        ledger = self.root / 'stage2-restart/submissions'
        attempt = self.root / 'stage2-restart/attempts/maze_adaptive_s42'
        self.json(ledger / 'one.json', {'manifest': {'runs': [run]}})
        attempt.mkdir(parents=True)
        (attempt / 'rows.jsonl').write_text('[]\n')
        check = dict(rows=0, fragment_bytes=0, old_sha256=None)
        self.json(attempt / 'prefix-verification.json', check)
        self.assertEqual(list(restart.verify_restarts(self.root, approval).values()), [check])
        self.json(ledger / 'two.json', {'manifest': {'runs': [run]}})
        with self.assertRaisesRegex(ValueError, 'duplicate restarted prefix'):
            restart.verify_restarts(self.root, approval)
        (ledger / 'two.json').unlink()
        self.json(attempt / 'prefix-verification.json', dict(check, rows=1))
        with self.assertRaisesRegex(ValueError, 'prefix receipt'):
            restart.verify_restarts(self.root, approval)
        (ledger / 'one.json').unlink()
        with self.assertRaisesRegex(ValueError, 'coverage'):
            restart.verify_restarts(self.root, approval)

    def test_prefix_rejects_one_bit_changed_in_an_evaluation_pair(self):
        run = dict(task='maze', arm='adaptive', seed=42, targets=[1000, 3000])
        old, new = self.root / 'old', self.root / 'new'
        old.mkdir()
        new.mkdir()
        rows = [dict(nominal_step=point,
                     evaluation_blocks={'test': {'starts': [{'estimated_first_action_value': value}]}},
                     test_caps={'extended': {}}, trajectory_utility={'cost': {}})
                for point, value in [(1000, .25), (3000, .75)]]
        original = ''.join(json.dumps(row) + '\n' for row in rows)
        (old / 'rows.jsonl').write_text(original)
        (new / 'rows.jsonl').write_text(original)
        self.assertEqual(restart.prefix_evidence(run, old, new)['rows'], 2)

        pair = rows[1]['evaluation_blocks']['test']['starts'][0]
        pair['estimated_first_action_value'] = math.nextafter(.75, math.inf)
        (new / 'rows.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        with self.assertRaisesRegex(ValueError, '3000.*evaluation_blocks'):
            restart.prefix_evidence(run, old, new)

    def test_matching_prefix_receipt_does_not_allow_a_fragment(self):
        run = dict(task='maze', arm='adaptive', seed=42, targets=[1000, 3000])
        approval = {'prior': {'old_0': dict(run, State='FAILED')}}
        original = self.root / 'stage2-grid/attempts/maze_adaptive_s42'
        rerun = self.root / 'stage2-restart/attempts/maze_adaptive_s42'
        self.json(self.root / 'stage2-restart/submissions/one.json', {'manifest': {'runs': [run]}})
        original.mkdir(parents=True)
        rerun.mkdir(parents=True)
        first = dict(nominal_step=1000, success=.25, test_caps={'extended': {}},
                     trajectory_utility={'cost': {}})
        second = dict(first, nominal_step=3000, success=.75)
        first_line = json.dumps(first) + '\n'
        fragment = '{"nominal_step": 3000, "success":'
        source = original / 'rows.jsonl'
        source.write_text(first_line + fragment)
        (rerun / 'rows.jsonl').write_text(first_line + json.dumps(second) + '\n')
        receipt = dict(rows=1, fragment_bytes=len(fragment.encode()), old_sha256=restart.digest(source))
        self.json(rerun / 'prefix-verification.json', receipt)
        self.assertEqual(restart.prefix_evidence(run, original, rerun), receipt)
        with self.assertRaisesRegex(ValueError, 'prefix receipt or completeness differs'):
            restart.verify_restarts(self.root, approval)

    def test_accounting_deduplicates_across_all_sources_and_ignores_zero_slots(self):
        def alloc(job, seconds):
            return dict(JobIDRaw=str(job), CPUTimeRAW=str(seconds))

        self.json(self.root / 'prior-attempts/pilot/accounting.json', {'records': [alloc(11, 12)]})
        self.json(self.root / 'accounting.json', {'records': [alloc(11, 12), alloc(12, 21)]})
        approval = dict(pilot_cpu_seconds=33, first_grid_cpu_seconds=58,
                        prior={'a': alloc(12, 21), 'b': alloc(13, 37), 'cancelled': alloc(14, 0)})
        charged = restart.check_charges(self.root, approval, [alloc(13, 37), alloc(14, 57), alloc(15, 3)])
        self.assertEqual(charged, {'11': 12, '12': 21, '13': 37, '14': 57, '15': 3})
        self.assertEqual(sum(charged.values()), 130)
        with self.assertRaisesRegex(ValueError, 'conflicting CPU charges.*13'):
            restart.check_charges(self.root, approval, [alloc(13, 38)])
        with self.assertRaisesRegex(ValueError, 'negative CPU charge'):
            restart.allocation_charges([alloc(99, -1)])
        with self.assertRaisesRegex(ValueError, 'historical charges'):
            restart.check_charges(self.root, dict(approval, first_grid_cpu_seconds=59))

    def test_authorized_waves_preserve_limits_and_refuse_changed_coverage(self):
        def cell(seed):
            return dict(task='maze', arm='adaptive', seed=seed, limit=120 + seed * 60)

        groups = [[dict(runs=[cell(seed) for seed in range(w*2, w*2+2)]), dict(runs=[])]
                  for w in range(4)]
        retained = cell(0)
        rows = [dict(cell(seed), State=state) for seed, state in enumerate(
            ('COMPLETED', 'FAILED', 'CANCELLED', 'CANCELLED'))]
        approval = dict(retained=[retained], prior=dict(enumerate(rows)))
        with patch.object(restart, 'WAVE_COUNTS', (1, 2, 2, 2)):
            waves = restart.restart_waves(groups, approval, 3)
            self.assertEqual([len(g) for g in waves], [2, 3, 3, 2])
            self.assertEqual({(r['seed'], spec['limit']) for g in waves for spec in g for r in spec['runs']},
                             {(seed, cell(seed)['limit']) for seed in range(1, 8)})
            with self.assertRaisesRegex(ValueError, 'retained wave'):
                restart.restart_waves(groups, dict(approval, retained=[cell(1)]), 3)
            with self.assertRaisesRegex(ValueError, 'terminal state counts'):
                restart.restart_waves(groups, dict(approval, prior={k: v for k, v in enumerate(rows[:3])}), 3)
            groups[-1][0]['runs'].pop()
            with self.assertRaisesRegex(ValueError, 'authorized remainder'):
                restart.restart_waves(groups, approval, 3)

    def test_stopped_history_checks_terminal_state_charges_and_retained_hash(self):
        row = dict(selector='20_0', JobIDRaw='21', State='FAILED', ExitCode='1:0', CPUTimeRAW='191')
        state = dict(records=[row], pending=[], reserved_seconds=0)
        approval = dict(prior={'20_0': row}, first_grid_cpu_seconds=191)
        restart.verify_stopped_accounting(state, approval)
        for actual, expected in ((dict(state, pending=['20_0']), 'settled STOP'),
                                 (dict(state, records=[dict(row, ExitCode='2:0')]), 'terminal accounting'),
                                 (dict(state, records=[dict(row, JobIDRaw='22')]), 'allocation ID')):
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(ValueError, expected):
                    restart.verify_stopped_accounting(actual, approval)
        with self.assertRaisesRegex(ValueError, 'STOP marker'):
            restart.verify_retained(self.root, [])
        (self.root / 'STOP.json').touch()
        rows = self.root / 'attempts/maze/rows.jsonl'
        rows.parent.mkdir(parents=True)
        rows.write_text('row\n')
        sha = restart.digest(rows)
        retained = [dict(attempt='attempts/maze', rows_sha256=sha)]
        self.json(rows.with_name('completion.json'), {'rows_sha256': sha})
        restart.verify_retained(self.root, retained)
        rows.write_text('changed\n')
        with self.assertRaisesRegex(ValueError, 'retained measurements changed'):
            restart.verify_retained(self.root, retained)

    def test_run_and_work_paths_must_resolve_inside_authorized_storage(self):
        args = SimpleNamespace(runs=self.root / 'data', output=self.root / 'data/new',
                               work_dir=self.root / 'work', storage_root=self.root / 'other',
                               authorization=self.root / 'approval.json', project_id='1', clone=self.root / 'clone',
                               quota_mount=self.root, user='tester', qos='grant')
        self.json(args.authorization, {})
        args.runs.mkdir()
        with self.assertRaisesRegex(ValueError, 'authorized storage'):
            with restart.Restart(args).configured():
                self.fail('unexpected configuration')
        args.storage_root = self.root
        with self.assertRaisesRegex(ValueError, 'must be inside'):
            with restart.Restart(args).configured():
                self.fail('unexpected configuration')

    def test_driver_refuses_a_changed_limit_and_preserves_a_worker_stop(self):
        args = SimpleNamespace(runs=self.root, output=self.root / 'grid', work_dir=self.root / 'work',
                               storage_root=self.root.parent, authorization=self.root / 'approval.json',
                               clone=self.root / 'clone', project_id='1', quota_mount=self.root,
                               user='tester', qos='grant')
        approval = dict(study=restart.STUDY, final_plan_sha256=restart.digest(grid.FINAL),
                        schedule_sha256=restart.digest(grid.SCHEDULE), maximum_cpu_hours=1501,
                        pilot_cpu_seconds=2)
        self.json(args.authorization, approval)
        driver = restart.Restart(args)
        base = dict(pilot=dict(max_running_jobs=1)), {}, {'earlier_cpu_seconds': 2}, {}, {}, []
        with patch.object(restart, 'BASE_SETTINGS', return_value=base):
            with self.assertRaisesRegex(ValueError, 'frozen registration'):
                driver.settings()
        args.output.mkdir()
        stop = args.output / 'STOP.json'
        stop.write_text('prior failure')
        with patch.object(grid, 'worker') as worker:
            with self.assertRaisesRegex(SystemExit, 'stopped before launch'):
                driver.worker(args.output / 'assignment.json', 'hash')
            worker.assert_not_called()
        self.assertEqual(stop.read_text(), 'prior failure')


class QueueTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ('assignments', 'submissions', 'logs', 'waves'):
            (self.root / name).mkdir()
        self.driver = SimpleNamespace(output=self.root, project_id='4', quota_mount=self.root)
        self.a = dict(name='a', wave=2, slots=1, runs=[42], limit=120)
        self.b = dict(name='b', wave=2, slots=1, runs=[43], limit=180)
        self.events = []
        self.pending = 498
        self.mpx = 1
        self.held = True
        self.snapshot = dict(spent_seconds=0, reserved_seconds=0, failed=[])
        self.fail_test = False
        for field, value in dict(GRID=self.root, REPO=self.root, identity=lambda _: {'code': 'fixture'},
                                 accounting=lambda entries: self.snapshot, call=self.command,
                                 grant=lambda seconds, count: {}).items():
            patcher = patch.object(grid, field, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def command(self, args):
        self.events.append(args)
        match args[0]:
            case 'squeue':
                return '\n'.join(str(i) for i in range(self.pending + self.mpx))
            case 'scontrol':
                if args[1] == 'show':
                    return 'Priority=0 JobState=PENDING' if self.held else 'Priority=100 JobState=PENDING'
                return ''
            case 'sbatch':
                if '--test-only' in args:
                    if self.fail_test:
                        raise ValueError('scheduler rejected dry run')
                    return 'dry run'
                return str(19 + sum(a[0]=='sbatch' and '--test-only' not in a for a in self.events))
            case _:
                return 'disk'

    def queue(self, earlier=0, gate=None):
        specs = [self.a, self.b] if gate is None else [self.a, self.b, gate]
        plan = dict(pilot=dict(memory_mib=256)), None, dict(
            earlier_cpu_seconds=earlier, approved_total_cpu_hours=1500), None, None, [[], specs]
        queue = restart.RestartQueue(self.driver, plan, 'pin')
        queue.wave = 2
        return queue

    def test_account_includes_mpx_and_500_is_admitted_with_links_before_release(self):
        queue = self.queue()
        self.assertIsNone(admit_parallel_wave(queue, [self.a, self.b], 9, True))
        self.assertEqual([call[0] for call in self.events], ['squeue'])
        self.pending -= 1
        result = admit_parallel_wave(queue, [self.a, self.b], 9, True)
        self.assertEqual(result, dict(arrays=[20, 21], predecessor=9, gate=None))
        calls = [args for args in self.events if args[0] == 'sbatch']
        self.assertEqual(len(calls), 4)
        for dry, accepted in zip(calls[::2], calls[1::2]):
            self.assertEqual(dry, ['sbatch', '--test-only', *accepted[1:]])
            self.assertIn('--dependency=afterok:9', accepted)
            self.assertIn('--kill-on-invalid-dep=yes', accepted)
        self.assertEqual(self.events[-1], ['scontrol', 'release', '9'])
        self.assertEqual(sum(a[0]=='quota' for a in self.events), 1)

    def test_successor_gate_is_held_with_dependencies_on_both_accepted_arrays(self):
        self.pending = 0
        gate = dict(name='w2-gate', wave=2, slots=1, runs=[], limit=60)
        queue = self.queue(gate=gate)
        accepted = admit_parallel_wave(queue, [self.a, self.b], 9, False)
        self.assertEqual(accepted, dict(arrays=[20, 21], predecessor=9, gate=22))
        submit, release = self.events[-2:]
        self.assertIn('--hold', submit)
        self.assertIn('--dependency=afterok:20:21', submit)
        self.assertEqual(release, ['scontrol', 'release', '9'])

    def test_released_gate_throttle_and_incomplete_links_are_refused(self):
        self.pending = 0
        self.held = False
        queue = self.queue()
        with self.assertRaisesRegex(ValueError, 'no longer held'):
            admit_parallel_wave(queue, [self.a, self.b], 9, True)
        with self.assertRaisesRegex(ValueError, 'invalid array throttle'):
            admit_parallel_wave(queue, [dict(self.a, slots=2)], 9, True)
        with self.assertRaisesRegex(ValueError, 'concurrent-job limit'):
            admit_parallel_wave(queue, [dict(self.a, runs=list(range(41)), slots=41)], 9, True)
        queue.entries['a'] = {'job': 20, 'afterok': [9]}
        for entry in ({}, {'job': None, 'afterok': [9]}, {'job': 21, 'afterok': [10]}):
            queue.entries['b'] = entry
            with self.assertRaisesRegex(ValueError, 'before all successor'):
                queue.release(9)
        self.assertFalse(any(c[:2] == ['scontrol', 'release'] for c in self.events))

    def test_budget_counts_spent_current_reservations_and_new_attempts(self):
        queue = self.queue(1500*3600 - 400)
        self.snapshot.update(spent_seconds=80, reserved_seconds=21)
        with self.assertRaisesRegex(ValueError, 'phase budget'):
            queue.launch(self.a, [9], False)
        self.assertFalse(any(args[0]=='sbatch' for args in self.events))
        self.snapshot['reserved_seconds'] = 20
        self.assertEqual(queue.launch(self.a, [9], False), 20)
        evidence = json.loads((self.root / 'submissions/a.json').read_text())
        self.assertEqual(evidence['committed_cpu_seconds'], 1500*3600)

    def test_stop_previous_failure_and_unregistered_manifest_prevent_launch(self):
        queue = self.queue()
        stop = self.root / 'STOP.json'
        stop.touch()
        with self.assertRaisesRegex(ValueError, 'grid has stopped'):
            queue.launch(self.a, [], False)
        stop.unlink()
        with self.assertRaisesRegex(ValueError, 'unregistered submission'):
            queue.launch(dict(self.a, limit=300), [], False)
        self.snapshot['failed'] = [20]
        with self.assertRaisesRegex(ValueError, 'previous grid allocation failed'):
            queue.launch(self.a, [], False)
        self.assertFalse(any(args[0]=='sbatch' for args in self.events))

    def test_refused_dry_run_never_allocates_or_releases(self):
        self.pending = 0
        self.fail_test = True
        queue = self.queue()
        with self.assertRaisesRegex(ValueError, 'rejected dry run'):
            admit_parallel_wave(queue, [self.a, self.b], 9, True)
        self.assertEqual(len([c for c in self.events if c[0] == 'sbatch']), 1)
        self.assertEqual(list((self.root / 'submissions').iterdir()), [])
        self.assertFalse(any(c[:2] == ['scontrol', 'release'] for c in self.events))


if __name__ == '__main__':
    unittest.main()
