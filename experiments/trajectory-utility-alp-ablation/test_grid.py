from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from grid import SlurmQueue, admit_wave, main, prior_grid_spent, reservation, settings, slots, stop_grid, worker
from slurm_commands import Slurm, SlurmFailure
from study import atomic_json, read


class FakeQueue:
    def __init__(self, account_jobs, live_gate=None):
        self.jobs = account_jobs
        self.live_gate = live_gate
        self.events = []

    def account_jobs(self):
        return self.jobs

    def held(self, job):
        return job == self.live_gate

    def preflight(self, specs):
        self.events.append(('disk and grant', sum(map(reservation, specs))))

    def launch(self, spec, after, hold):
        job = 100 + len(self.events)
        self.jobs += slots(spec)
        self.events.append((spec['name'], job, after, hold))
        return job

    def accept_wave(self, wave, receipt):
        self.events.append(('persist', wave, receipt))

    def release(self, gate):
        self.events.append(('release', gate))


def wave(array_slots=(18, 22)):
    return [
        dict(name='w2-01', wave=2, limit=240, slots=array_slots[0], runs=[{}] * 100),
        dict(name='w2-02', wave=2, limit=180, slots=array_slots[1], runs=[{}] * 113),
        dict(name='w2-gate', wave=2, limit=180, slots=1, runs=[]),
    ]


class Waves(unittest.TestCase):
    def test_final_plan_has_exact_limits_and_scope(self):
        pilot = Path.home() / 'Desktop/tu-runs/trajectory-utility-alp-ablation/accounting.json'
        _, final, _, _, waves = settings(pilot)
        self.assertEqual([sum(len(spec['runs']) for spec in w) for w in waves], [213] * 4 + [212])
        self.assertEqual(sum(reservation(spec) for w in waves for spec in w), 3207540)
        self.assertEqual(final['binary_sha256'], '88455c619eda2bdcbf21298f7cb4a9f86943f2b998444aa8b1cfa790c123efc4')
        self.assertTrue(all(sum(s['slots'] for s in w if s['runs']) == 40 for w in waves))

    def test_every_array_is_attached_before_releasing_predecessor(self):
        queue = FakeQueue(286, 91)
        receipt = admit_wave(queue, wave(), 91)
        self.assertEqual(receipt, dict(arrays=[101, 102], gate=103, predecessor=91))
        self.assertEqual(queue.jobs, 500)
        self.assertEqual(queue.events, [
            ('disk and grant', 100 * 240 + 114 * 180),
            ('w2-01', 101, [91], False), ('w2-02', 102, [91], False),
            ('w2-gate', 103, [101, 102], True), ('persist', 2, receipt), ('release', 91),
        ])

    def test_capacity_includes_gate_and_all_account_jobs(self):
        queue = FakeQueue(287, 91)
        self.assertIsNone(admit_wave(queue, wave(), 91))
        self.assertEqual(queue.events, [])
        self.assertIsNotNone(admit_wave(queue, wave()[:2], 91))

    def test_bad_throttle_or_missing_gate_leaves_queue_unmodified(self):
        queue = FakeQueue(10, 91)
        with self.assertRaisesRegex(ValueError, 'concurrency'):
            admit_wave(queue, wave((19, 22)), 91)
        with self.assertRaisesRegex(ValueError, 'gate is not held'):
            admit_wave(queue, wave(), 92)
        self.assertEqual(queue.events, [])

    def test_stopped_grid_cancels_its_pending_gates_and_blocks_worker_entry(self):
        receipts = {
            'w1-gate': dict(hold=True, job=91), 'w2-gate': dict(hold=True, job=103),
            'w2-array': dict(hold=False, job=101), 'w3-gate': dict(hold=True, job=None),
        }
        with tempfile.TemporaryDirectory() as work:
            grid = Path(work)
            (grid / 'waves').mkdir()
            results = FakeCommands([(0, '91\n5872880\n101\n'), (0, '')])
            slurm = Slurm(grid / 'slurm', run=results)
            stop_grid(grid, receipts, dict(error='a task timed out'), slurm)
            self.assertEqual(results.calls[-1], ['scancel', '--state=PENDING', '91'])
            self.assertEqual(len(results.calls), 2)
            self.assertEqual(read(grid / 'waves/cancel-91.json')['slurm_commands'][0]['exit_code'], 0)
            self.assertTrue((grid / 'STOP.json').is_file())
            with patch('grid.GRID', grid), patch('grid.load_plan') as load:
                with self.assertRaisesRegex(ValueError, 'grid has stopped'):
                    worker(grid / 'assignments' / 'w2-01.json', 'irrelevant', slurm)
                load.assert_not_called()


class FakeCommands:
    def __init__(self, results):
        self.results = iter(results)
        self.calls = []

    def __call__(self, args, **kwargs):
        self.calls.append(args)
        code, output = next(self.results)
        return subprocess.CompletedProcess(args, code, output)


class QueryQueue(FakeQueue):
    def __init__(self, slurm):
        super().__init__(6, 91)
        self.slurm = slurm

    def account_jobs(self):
        return len(self.slurm.query(['squeue', '-h', '-o', '%i']).splitlines())


class SlurmRecovery(unittest.TestCase):
    def run_advance(self, grid, slurm, operation):
        with patch('grid.GRID', grid), patch('grid.Slurm', return_value=slurm), patch(
                'grid.advance', side_effect=operation), patch('sys.argv', ['grid.py', 'advance', 'commit']):
            main()

    def test_two_transient_failures_are_logged_and_wave_is_admitted(self):
        results = FakeCommands([(1, 'controller busy'), (1, 'RPC timeout'), (0, '5872880\n')])
        waits = []
        with tempfile.TemporaryDirectory() as work:
            grid = Path(work)
            slurm = Slurm(grid / 'slurm', run=results, wait=waits.append)
            queue = QueryQueue(slurm)
            self.run_advance(grid, slurm, lambda *_: admit_wave(queue, wave(), 91))
            self.assertEqual(queue.events[-1], ('release', 91))
            self.assertFalse((grid / 'STOP.json').exists())
            self.assertEqual(waits, [60, 60])
            self.assertEqual([r['exit_code'] for r in slurm.records], [1, 1, 0])
            self.assertEqual([r['output'] for r in slurm.records[:2]], ['controller busy', 'RPC timeout'])
            self.assertEqual({p.stem for p in (grid / 'slurm').glob('*.json')}, {r['id'] for r in slurm.records})
            for record in slurm.records:
                self.assertEqual(read(grid / 'slurm' / f"{record['id']}.json"), record)

    def test_three_failed_queries_stop_the_grid_with_each_captured_message(self):
        results = FakeCommands([(1, 'controller busy'), (2, 'RPC timeout'), (1, 'controller unavailable')])
        waits = []
        with tempfile.TemporaryDirectory() as work:
            grid = Path(work)
            slurm = Slurm(grid / 'slurm', run=results, wait=waits.append)
            queue = QueryQueue(slurm)
            with self.assertRaisesRegex(SlurmFailure, 'controller unavailable'):
                self.run_advance(grid, slurm, lambda *_: admit_wave(queue, wave(), 91))
            self.assertEqual(queue.events, [])
            self.assertEqual(waits, [60, 60])
            self.assertEqual(len(results.calls), 3)
            stop = read(grid / 'STOP.json')
            self.assertEqual([r['output'] for r in stop['slurm_commands']],
                             ['controller busy', 'RPC timeout', 'controller unavailable'])

    def test_failed_sbatch_reconciles_then_stops_without_a_second_submission(self):
        results = FakeCommands([(0, 'allocation forecast'), (1, 'lost submission response'), (0, '')])
        waits = []
        with tempfile.TemporaryDirectory() as work:
            grid = Path(work)
            slurm = Slurm(grid / 'slurm', run=results, wait=waits.append)
            spec = wave()[0]
            plan = dict(pilot=dict(memory_mib=2048, partition='lem-cpu-normal'))
            final = dict(pilot_spent_cpu_seconds=246803)
            prepared = (plan, final, {}, {}, [[spec]])
            for name in ('assignments', 'submissions', 'waves'):
                (grid / name).mkdir()
            with patch('grid.GRID', grid), patch('grid.grant', return_value={}) as grant:
                queue = SlurmQueue(prepared, 'commit', slurm, 1205)
                with self.assertRaisesRegex(SlurmFailure, 'lost submission response'):
                    self.run_advance(grid, slurm, lambda *_: queue.launch(spec, [91], False))
                self.assertEqual(grant.call_args.args[-1], slurm.query)
            actual = [args for args in results.calls if args[0] == 'sbatch' and '--test-only' not in args]
            self.assertEqual(len(actual), 1)
            self.assertEqual(results.calls[-1][0], 'squeue')
            self.assertEqual(waits, [])
            receipt = read(grid / 'submissions' / 'w2-01.json')
            self.assertIsNone(receipt['job'])
            self.assertEqual(receipt['reconciliation_candidates'], [])
            self.assertEqual([r['exit_code'] for r in receipt['slurm_commands']], [0, 1, 0])
            self.assertEqual(receipt['committed'], 246803 + 1205 + reservation(spec))
            self.assertEqual(read(grid / 'STOP.json')['slurm_commands'][-1]['output'], 'lost submission response')

    def test_release_error_checks_live_gate_and_does_not_repeat_the_action(self):
        results = FakeCommands([(0, 'JobState=PENDING Priority=0'),
                                (1, 'release response was lost'),
                                (0, 'JobState=RUNNING Priority=10')])
        with tempfile.TemporaryDirectory() as work:
            grid = Path(work)
            (grid / 'waves').mkdir()
            slurm = Slurm(grid / 'slurm', run=results)
            spec = wave()[0]
            prepared = ({}, dict(pilot_spent_cpu_seconds=246803), {}, {}, [[spec]])
            with patch('grid.GRID', grid):
                queue = SlurmQueue(prepared, 'commit', slurm, 1205)
                queue.release(91)
                queue.release(91)
            receipt = read(grid / 'waves/released-91.json')
            self.assertTrue(receipt['released'])
            self.assertTrue(receipt['reconciled'])
            self.assertEqual([r['exit_code'] for r in receipt['slurm_commands']], [0, 1, 0])
            self.assertEqual(sum(args[:2] == ['scontrol', 'release'] for args in results.calls), 1)

    def test_prior_attempt_keeps_raw_job_charge_and_no_measurements(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            archive = root / 'prior-grid-attempts' / '91'
            (archive / 'submissions').mkdir(parents=True)
            atomic_json(archive / 'STOP.json', {})
            atomic_json(archive / 'cancellation.json', {})
            receipt = dict(job=91, manifest=dict(limit=180, runs=[{}, {}]))
            atomic_json(archive / 'submissions' / 'w1-01.json', receipt)
            raw = ('JobID|JobIDRaw|State|ExitCode|CPUTimeRAW\n'
                   '91_0|91|FAILED|1:0|17\n91_0|91|FAILED|1:0|17\n'
                   '91_1|91|CANCELLED|0:0|0\n')
            from pilot import accounting
            state = accounting([receipt], raw)
            atomic_json(archive / 'accounting.json', dict(state, unresolved=[], raw=raw))
            self.assertEqual(prior_grid_spent(root), 17)
            atomic_json(archive / 'accounting.json', dict(state, unresolved=[], raw=raw, spent_seconds=18))
            with self.assertRaisesRegex(ValueError, 'does not reconcile'):
                prior_grid_spent(root)
