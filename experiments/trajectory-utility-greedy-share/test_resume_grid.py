from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import grid_driver as grid
import resume_grid
from slurm_commands import SlurmFailure
from study import atomic_json, digest, read
from test_waves import FakeQueue


class ReconcileTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        for folder in ('assignments', 'submissions', 'attempts', 'slurm-commands'):
            (self.root / folder).mkdir()
        pin = self.root / 'registration.json'
        atomic_json(pin, {})
        for name, value in [('GRID', self.root), ('FINAL', pin), ('AUTHORIZATION', pin)]:
            change = patch.object(grid, name, value)
            change.start()
            self.addCleanup(change.stop)
        self.queue = Mock(commit='worker', measurement='pilot')
        self.queue.held.return_value = True
        self.queue.scheduler.receipts = self.root / 'slurm-commands'
        self.arrays = [dict(limit=180, slots=1, runs=[{}, {}]), dict(limit=120, slots=1, runs=[{}])]
        atomic_json(self.root / 'entry.json', dict(gate=100))
        self.write(100, 'entry', dict(limit=60, slots=1, runs=[]), '--hold')
        self.write(200, 0, self.arrays[0], '--dependency=afterok:100')
        self.orphan = self.write(None, 1, self.arrays[1], '--dependency=afterok:100')
        self.live = ('100|tu-greedy-w01-entry-label|PD|JobHeldUser\n'
                     '200_0|tu-greedy-w01-0-label|PD|Dependency\n'
                     '200_1|tu-greedy-w01-0-label|PD|Dependency\n'
                     '500|MPX|R|None\n')
        self.queue.scheduler.query.return_value = self.live
        self.pending = dict(failed=[], spent_seconds=0, reserved_seconds=420, pending=['100', '200_1', '200_0'])
        self.account = patch.object(resume_grid.pilot, 'account', return_value=self.pending)
        self.account.start()
        self.addCleanup(self.account.stop)

    def write(self, job, index, array, option):
        name = f'w01-{index}.json'
        path = self.root / 'assignments' / name
        manifest = resume_grid.manifest(self.queue, index, array)
        atomic_json(path, manifest)
        command = ['sbatch', '--parsable', option, f'--job-name=tu-greedy-w01-{index}-label', str(path), digest(path)]
        test = dict(command=command[:1] + ['--test-only'] + command[1:], output='', exit_code=0, stderr='')
        if job is not None:
            atomic_json(self.root / 'submissions' / name, dict(job=job, command=command, manifest=manifest, test=test))
        else:
            self.test = dict(test, exit_code=1, stderr='allocation failure: Socket timed out on send/recv operation')
            self.stop = dict(operation='submit grid', error=str(SlurmFailure([self.test])))
            atomic_json(self.queue.scheduler.receipts / 'failed.json', self.test)
        return path

    def test_accepts_exact_held_prefix(self):
        self.assertEqual(resume_grid.reconcile(self.queue, self.arrays, self.stop)[:3], (100, {0: 200}, self.orphan))

    def test_rejects_actual_submission_even_if_queue_looks_unchanged(self):
        real = dict(self.test, command=['sbatch', *self.test['command'][2:]])
        atomic_json(self.queue.scheduler.receipts / 'real.json', real)
        with self.assertRaisesRegex(ValueError, 'actual submission was attempted'):
            resume_grid.reconcile(self.queue, self.arrays, self.stop)

    def test_rejects_hidden_duplicate_or_unheld_gate(self):
        extra = '300_0|tu-greedy-w01-1-label|PD|Dependency\n'
        self.queue.scheduler.query.return_value = self.live + extra
        with self.assertRaisesRegex(ValueError, 'live grid allocations differ'):
            resume_grid.reconcile(self.queue, self.arrays, self.stop)
        self.queue.held.return_value = False
        with self.assertRaisesRegex(ValueError, 'no longer held'):
            resume_grid.reconcile(self.queue, self.arrays, self.stop)

    def test_rejects_accounting_that_counts_the_prefix_incorrectly(self):
        self.pending['reserved_seconds'] -= 180
        with self.assertRaisesRegex(ValueError, 'CPU accounting differs'):
            resume_grid.reconcile(self.queue, self.arrays, self.stop)


class AdmissionTest(unittest.TestCase):
    def test_admission_counts_only_new_jobs_and_records_all_ids(self):
        class Queue(FakeQueue):
            def launch(self, wave, index, array, dependencies):
                if wave == 1 and index == 0:
                    return 169
                return super().launch(wave, index, array, dependencies)

        arrays = [dict(runs=[{}] * 80, slots=13), dict(runs=[{}] * 158, slots=27)]
        queue = Queue(326)
        attempts = []

        def wait(current_queue, _key, _gate, attempt):
            self.assertIs(current_queue, queue)
            attempts.append(attempt(327))
            receipt = attempt(326)
            self.assertIsNotNone(receipt)
            return receipt

        with tempfile.TemporaryDirectory() as folder, patch.object(grid, 'GRID', Path(folder)), \
                patch.object(grid, 'assignments', return_value=arrays), patch.object(grid, 'wait_for_capacity', wait):
            with patch('builtins.print'):
                resume_grid.submit_waves(queue, [{}], {}, 100, 80)
            receipt = read(Path(folder) / 'wave-01.json')
        self.assertEqual(attempts, [None])
        self.assertEqual(receipt['arrays'], [169, 201])
        self.assertEqual(queue.peak_count, 484)
        self.assertEqual(queue.calls, [('disk', 1), ('array', 1, 1, [100]), ('release', 100)])

    def test_resume_queue_delegates_new_arrays(self):
        queue = object.__new__(resume_grid.ResumeQueue)
        queue.reused = {0: 169}
        with patch.object(grid.Queue, 'launch', return_value=201) as original:
            self.assertEqual(queue.launch(1, 0, {}, [100]), 169)
            original.assert_not_called()
            self.assertEqual(queue.launch(2, 0, {}, [100]), 201)
            original.assert_called_once_with(2, 0, {}, [100])
