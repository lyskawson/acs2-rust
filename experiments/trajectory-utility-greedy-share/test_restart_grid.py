from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import grid_driver as grid
import restart_grid as restart
from study import atomic_json, digest, read, run_key
from test_waves import FakeQueue


class TerminalRestartTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        for folder in ('assignments', 'submissions', 'attempts', 'logs'):
            (self.root / folder).mkdir()
        pin = self.root / 'registration.json'
        atomic_json(pin, {})
        patcher = patch.multiple(grid, GRID=self.root, FINAL=pin, AUTHORIZATION=pin)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.waves = [dict(wave=wave, tasks=1, reserved_cpu_seconds=60,
                           runs=[dict(task='maze4', arm='arm', seed=41 + wave, limit_seconds=60)])
                      for wave in range(1, 4)]
        self.configs = {'maze4': {'targets': [1000]}}
        self.state = dict(pending=[], failed=[], records=[], spent_seconds=38, reserved_seconds=0)
        self.accept(1, 'entry', 100, 'COMPLETED', 1)
        self.finished = self.accept(1, 0, 101, 'COMPLETED', 32)
        self.accept(1, 'gate', 102, 'COMPLETED', 1)
        self.prefix = self.accept(2, 0, 201, 'FAILED', 4)
        self.accept(2, 'gate', 202, 'CANCELLED', 0)
        self.accept(3, 0, 301, 'CANCELLED', 0)
        self.prefix.joinpath('rows.jsonl').write_bytes(b'{"partial":')
        self.root.joinpath('logs/201_0.err').write_text('stopped')
        self.root.joinpath('logs/101_0.out').write_text('completed')
        atomic_json(self.root / 'wave-01.json', dict(arrays=[101], gate=102, predecessor=100))
        atomic_json(self.root / 'wave-02.json', dict(arrays=[201], gate=202, predecessor=102))
        atomic_json(self.root / 'assignments/w03-1.json', {})
        atomic_json(self.root / 'disk-wave-02.json', {})
        atomic_json(self.root / 'wait-wave-03.json', {})

    def accept(self, wave, index, job, status, charge):
        array = (grid.assignments(self.waves[wave - 1], self.configs)[index] if type(index) is int
                 else dict(limit=60, slots=1, runs=[]))
        manifest = dict(array, stage='grid', wave=wave, index=index, operations='old', measurement='pilot',
                        final_plan_sha256=digest(grid.FINAL), approval_sha256=digest(grid.AUTHORIZATION))
        name = f'w{wave:02}-{index}.json'
        assignment = self.root / 'assignments' / name
        atomic_json(assignment, manifest)
        atomic_json(self.root / 'submissions' / name,
                    dict(job=job, manifest=manifest, command=['sbatch', str(assignment), digest(assignment)],
                         test=dict(exit_code=0)))
        record = dict(JobID=str(job) if not array['runs'] else f'{job}_0', State=status, ExitCode='0:0',
                      CPUTimeRAW=str(charge))
        self.state['records'].append(record)
        if status != 'COMPLETED':
            self.state['failed'].append(record)
        if array['runs'] and status != 'CANCELLED':
            run = array['runs'][0]
            attempt = self.root / 'attempts' / run_key(run)
            attempt.mkdir()
            atomic_json(attempt / 'run.json', dict(run=run, manifest=manifest))
            if status == 'COMPLETED':
                attempt.joinpath('rows.jsonl').write_bytes(b'{}\n')
                atomic_json(attempt / 'completion.json', dict(rows_sha256=digest(attempt / 'rows.jsonl'),
                                                              checkpoints=run['targets']))
            return attempt

    def test_preserves_completed_wave_and_moves_only_unfinished_accounting_and_prefixes(self):
        first, jobs, attempts, count = restart.completed_prefix(self.waves, self.configs, 'pilot', self.state)
        self.assertEqual((first, count), (2, 1))
        stop = self.root / 'STOP.json'
        atomic_json(stop, {'error': 'timeout'})
        checksum = digest(stop)
        archive = self.root / 'restarts' / checksum
        self.assertEqual(restart.archive_suffix(archive, first, jobs, attempts, self.state,
                                                dict(first_wave=first), checksum), 4)
        self.assertEqual(grid.archived_grid_seconds(), 4)
        self.assertTrue(self.finished.joinpath('completion.json').is_file())
        self.assertTrue(self.root.joinpath('logs/101_0.out').is_file())
        self.assertTrue(self.root.joinpath('wave-01.json').is_file())
        self.assertFalse(self.root.joinpath('wave-02.json').exists())
        self.assertFalse(self.prefix.exists())
        self.assertTrue(archive.joinpath('attempts', self.prefix.name, 'rows.jsonl').is_file())
        self.assertTrue(archive.joinpath('assignments/w03-1.json').is_file())
        self.assertTrue(archive.joinpath('logs/201_0.err').is_file())
        self.assertEqual({row['JobID'] for row in read(archive / 'accounting.json')['records']}, {'201_0', '202', '301_0'})
        stop.rename(archive / 'STOP.json')
        self.assertTrue(grid.is_restart_entry(2))
        self.assertFalse(grid.is_restart_entry(3))

    def test_rejects_bad_completion_digest_without_moving_anything(self):
        self.finished.joinpath('rows.jsonl').write_bytes(b'{"changed":true}\n')
        with self.assertRaisesRegex(ValueError, 'completed output differs'):
            restart.completed_prefix(self.waves, self.configs, 'pilot', self.state)
        self.assertTrue(self.prefix.is_dir())
        self.assertFalse(self.root.joinpath('restarts').exists())

    def test_does_not_repeat_a_successful_cell_after_a_gap(self):
        self.waves[1]['runs'].append(dict(task='maze4', arm='arm', seed=60, limit_seconds=120))
        self.waves[1]['tasks'] = 2
        self.root.joinpath('submissions/w02-0.json').unlink()
        self.root.joinpath('assignments/w02-0.json').unlink()
        self.accept(2, 0, 203, 'COMPLETED', 40)
        with self.assertRaisesRegex(ValueError, 'no successful cells in the unfinished waves'):
            restart.completed_prefix(self.waves, self.configs, 'pilot', self.state)

    def test_prefix_checks_complete_binary64_rows_and_ignores_measured_time(self):
        run = grid.assignments(self.waves[1], self.configs)[0]['runs'][0]
        archive = self.root / 'restarts/old/attempts' / run_key(run)
        archive.mkdir(parents=True)
        previous = dict(value=-0.0, wall_seconds_total=4.5, greedy_probe={'cpu_seconds': 0.1, 'successes': 1},
                        test_caps={'extended': {'cumulative_cpu_seconds': 0.1}},
                        trajectory_utility={'cost': {'scoring_cpu_seconds': 0.1, 'scoring_calls': 2}})
        archive.joinpath('rows.jsonl').write_text(json.dumps(previous) + '\n{"partial":')
        new = deepcopy(previous)
        new['wall_seconds_total'] = 75.0
        new['greedy_probe']['cpu_seconds'] = 3.2
        self.assertEqual(grid.verify_restart_prefixes(run, [new])[0]['rows'], 1)
        new['value'] = 0.0
        with self.assertRaisesRegex(ValueError, 'archived restart prefix'):
            grid.verify_restart_prefixes(run, [new])

    def test_restart_counts_prior_spend_and_links_only_remaining_waves(self):
        class Queue(FakeQueue):
            def __init__(self):
                super().__init__()
                self.gates.clear()
                self.scheduler = Mock()
                self.scheduler.query.return_value = ''
                self.measurement = 'pilot'
                self.budget = 1200
                self.prior_grid_seconds = 0

            def launch_gate(self, wave, dependencies):
                job = 400 if not dependencies else 401
                self.calls.append(('gate', wave, dependencies))
                self.count += 1
                self.gates.add(job)
                return job

            def launch(self, wave, index, array, dependencies):
                super().launch(wave, index, array, dependencies)
                return 500 + wave + index

        queue = Queue()
        stop = self.root / 'STOP.json'
        atomic_json(stop, {'error': 'timeout'})
        checksum = digest(stop)
        plan = dict(pilot=dict(charged_cpu_seconds=100), measurement=dict(commit='pilot'))
        options = dict(cpu_hour_limit=1200)
        pilot_account = dict(spent_seconds=100, pending=[], failed=[], reserved_seconds=0)
        with patch.multiple(grid, ROOT=self.root, Queue=lambda *_: queue,
                            registered_grid=lambda: (plan, options, self.waves, {}, self.configs, {})), \
                patch.multiple(restart.pilot, pin=lambda _: None, earlier_charge=lambda: 0,
                               account=lambda paths=None, scheduler=None: self.state if paths else pilot_account), \
                patch.object(restart.pilot, 'grant', return_value={}) as grant, patch('builtins.print'):
            restart.restart('new', checksum)
        info = read(self.root / 'restarts' / checksum / 'approval.json')
        self.assertEqual(info['committed_cpu_seconds'], 378)
        self.assertEqual(queue.prior_grid_seconds, 4)
        grant.assert_called_once_with(240, 0, queue.scheduler)
        self.assertEqual(queue.calls, [('disk', 2), ('gate', 2, []), ('disk', 2), ('array', 2, 0, [400]),
                                       ('gate', 2, [502]), ('release', 400), ('disk', 3), ('array', 3, 0, [401]),
                                       ('release', 401)])
        self.assertFalse(stop.exists())
