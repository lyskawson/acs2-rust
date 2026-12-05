import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import grid_run
from waves import admit_parallel_wave


class FakeSlurm:
    def __init__(self, mpx):
        self.outside = mpx
        self.jobs = {}
        self.sequence = []
        self.counter = 0

    def account_jobs(self):
        return self.outside + sum(job['count'] for job in self.jobs.values())

    def held(self, job):
        return job in self.jobs and self.jobs[job]['hold']

    def launch(self, spec, dependencies, hold):
        assert all(job in self.jobs for job in dependencies)
        self.counter += 1
        count = len(spec['runs']) or 1
        assert self.account_jobs() + count <= 500
        self.jobs[self.counter] = dict(count=count, dependencies=list(dependencies), hold=hold)
        self.sequence.append(('submit', self.counter, tuple(dependencies)))
        return self.counter

    def launch_gate(self, dependencies):
        return self.launch({'runs': []}, dependencies, True)

    def release(self, job):
        assert self.held(job) and any(job in item['dependencies'] for item in self.jobs.values())
        self.sequence.append(('release', job, ()))
        self.jobs[job]['hold'] = False

    def purge(self, jobs):
        for job in jobs:
            if not self.held(job):
                del self.jobs[job]


class GridExecutionTests(unittest.TestCase):
    def test_wave_needs_room_for_its_held_gate(self):
        arrays = [{'runs': ['first', 'second'], 'slots': 2}]
        queue = FakeSlurm(mpx=498)

        self.assertIsNone(admit_parallel_wave(queue, arrays, None, False))
        self.assertEqual(queue.sequence, [])
        self.assertEqual(queue.account_jobs(), 498)

        accepted = admit_parallel_wave(queue, arrays, None, True)
        self.assertEqual(accepted, dict(arrays=[1], gate=None, predecessor=None))
        self.assertEqual(queue.account_jobs(), 500)

    def test_account_jobs_counts_array_tasks_and_standalone_jobs(self):
        def squeue(command):
            if '--array' in command:
                return '123_0\n123_1\n123_2\n456\n'
            return '123_[0-2]\n456\n'

        plan = ({}, None, {}, None, None, [])
        with patch.object(grid_run, 'ledger', return_value={}), \
                patch.object(grid_run, 'call', side_effect=squeue):
            queue = grid_run.SlurmQueue(plan, 'operation-commit')
            self.assertEqual(queue.account_jobs(), 4)

    def test_exact_registered_waves_are_admitted_before_the_held_predecessor_is_released(self):
        waves = [[array for array in wave if array['runs']] for wave in grid_run.settings()[-1]]
        queue = FakeSlurm(mpx=7)
        first = admit_parallel_wave(queue, waves[0], None, False)
        second = admit_parallel_wave(queue, waves[1], first['gate'], False)
        self.assertEqual(queue.account_jobs(), 485)
        self.assertIsNone(admit_parallel_wave(queue, waves[2], second['gate'], False))
        queue.purge([*first['arrays'], first['gate'], second['gate']])
        self.assertTrue(queue.held(second['gate']))
        third = admit_parallel_wave(queue, waves[2], second['gate'], False)
        self.assertEqual(queue.account_jobs(), 485)
        queue.purge([*second['arrays'], second['gate']])
        fourth = admit_parallel_wave(queue, waves[3], third['gate'], True)
        self.assertEqual(queue.account_jobs(), 484)
        self.assertIsNone(fourth['gate'])
        for prev, wave in zip((first, second, third), (second, third, fourth)):
            self.assertEqual(wave['predecessor'], prev['gate'])
            release = queue.sequence.index(('release', prev['gate'], ()))
            for id in wave['arrays']:
                self.assertLess(queue.sequence.index(('submit', id, (prev['gate'],))), release)

    def test_over_limit_throttles_and_a_missing_gate_are_rejected(self):
        queue = FakeSlurm(mpx=7)
        with self.assertRaisesRegex(ValueError, 'concurrent-job'):
            admit_parallel_wave(queue, [{'runs': [None]*41, 'slots': 41}], None, False)
        with self.assertRaisesRegex(ValueError, 'no longer held'):
            admit_parallel_wave(queue, [{'runs': [None], 'slots': 1}], 45, True)
        self.assertEqual(queue.account_jobs(), 7)

    def test_sbatch_test_and_submission_use_same_hashed_gate_manifest_and_dependencies(self):
        plan = grid_run.settings()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for dir in ('assignments', 'submissions', 'logs'):
                (root/dir).mkdir()
            with patch.object(grid_run, 'GRID', root), patch.object(grid_run, 'grant', return_value={}) as grant, \
                    patch.object(grid_run, 'call', side_effect=['dry run', '1234;bem2']) as call:
                queue = grid_run.SlurmQueue(plan, 'operation-commit')
                queue.wave = 1
                self.assertEqual(queue.launch_gate([22, 23]), 1234)
                dry, submit = (result.args[0] for result in call.call_args_list)
                self.assertEqual(dry, ['sbatch', '--test-only', *submit[1:]])
                self.assertIn('--hold', submit)
                self.assertIn('--array=0-0%1', submit)
                self.assertIn('--dependency=afterok:22:23', submit)
                self.assertEqual(grant.call_args.args, (3_645_120, 1))
                receipt = grid_run.read(root/'submissions/w1-gate.json')
                self.assertEqual(receipt['committed_cpu_seconds'], 3_937_370)
                self.assertEqual(receipt['command'][-1], grid_run.digest(root/'assignments/w1-gate.json'))

    def test_accounting_charges_active_jobs_and_distinguishes_unallocated_cancellations(self):
        raw = ('JobID|JobIDRaw|State|ExitCode|CPUTimeRAW|ElapsedRaw|Start|End|NodeList|AllocCPUS\n'
               '100_0|101|COMPLETED|0:0|3|3|date|date|node|1\n'
               '100_1|102|RUNNING|0:0|14|14|date|None|node|1\n'
               '100_[2]|100|CANCELLED|0:0|0|0|None|date|None assigned|0\n')
        cells = dict(array={'job': 100, 'manifest': {'limit': 180, 'runs': [None]*4}})
        with patch.object(grid_run, 'call', return_value=raw):
            state = grid_run.accounting(cells)
        self.assertEqual(state['spent_seconds'], 17)
        self.assertEqual(state['reserved_seconds'], 346)
        self.assertEqual(state['pending'], ['100_1', '100_3'])
        self.assertEqual([row['selector'] for row in state['failed']], ['100_2'])
