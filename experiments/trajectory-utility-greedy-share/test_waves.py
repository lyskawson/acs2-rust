from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import grid_driver
from pilot import account
from study import atomic_json
from waves import admit, plan_waves


class FakeQueue:
    def __init__(self, account_jobs=6):
        self.count = account_jobs
        self.peak_count = account_jobs
        self.gates = {100}
        self.calls = []
        self.failure = None

    def guard(self):
        if self.failure == 'stop':
            raise ValueError('study STOP prevents launch')

    def account_jobs(self):
        return self.count

    def held(self, job):
        return job in self.gates

    def disk(self, wave):
        self.calls.append(('disk', wave))

    def launch(self, wave, index, array, dependencies):
        if self.failure == index:
            raise OSError('submission was denied')
        self.calls.append(('array', wave, index, dependencies))
        self.count += len(array['runs'])
        self.peak_count = max(self.peak_count, self.count)
        return 200 + index

    def launch_gate(self, wave, dependencies):
        self.calls.append(('gate', wave, dependencies))
        self.count += 1
        self.peak_count = max(self.peak_count, self.count)
        self.gates.add(300)
        return 300

    def release(self, gate):
        self.calls.append(('release', gate))
        self.gates.remove(gate)
        self.count -= 1


class WavesTest(unittest.TestCase):
    def arrays(self, size, slots):
        return dict(runs=[{}] * size, slots=slots)

    def test_wave_sizes_fit_two_waves_plus_mpx_and_held_gates(self):
        cells = [dict(task='maze4', arm='a', seed=seed, limit_seconds=60 + seed) for seed in range(952)]
        for mpx, sizes in [(6, [238] * 4), (20, [191, 191, 190, 190, 190]),
                           (30, [191, 191, 190, 190, 190])]:
            with self.subTest(mpx=mpx):
                waves = plan_waves(cells, mpx)
                self.assertEqual(list(map(len, waves)), sizes)
                self.assertEqual({row['seed'] for wave in waves for row in wave}, set(range(952)))
                self.assertTrue(all(mpx + 2 + len(a) + len(b) <= 484 for a, b in zip(waves, waves[1:])))
                self.assertGreater(waves[0][0]['limit_seconds'], waves[-1][0]['limit_seconds'])
                queue = FakeQueue(mpx + 238 + 1)
                incoming = [self.arrays(238, 40)]
                result = admit(queue, 2, incoming, 100, False)
                if mpx == 6:
                    self.assertIsNotNone(result)
                else:
                    self.assertIsNone(result)
                    self.assertEqual(queue.calls, [])
                    queue.count -= mpx - 6
                    self.assertIsNotNone(admit(queue, 2, incoming, 100, False))
                self.assertEqual(queue.peak_count, 484)

    def test_mpx_counts_at_limit_and_held_gate_released_only_after_afterok_links(self):
        arrays = [self.arrays(10, 3), self.arrays(7, 7)]
        queue = FakeQueue(467)
        self.assertIsNone(admit(queue, 2, arrays, 100, False))
        self.assertEqual(queue.calls, [])
        queue.count = 466
        self.assertEqual(admit(queue, 2, arrays, 100, False),
                         dict(arrays=[200, 201], gate=300, predecessor=100))
        self.assertEqual(queue.calls, [('disk', 2), ('array', 2, 0, [100]), ('array', 2, 1, [100]),
                                       ('gate', 2, [200, 201]), ('release', 100)])
        queue.count = 467
        self.assertIsNone(admit(queue, 3, arrays, 100, False))
        self.assertEqual(admit(queue, 3, arrays, 300, True)['gate'], None)

    def test_submit_waits_for_room_and_detects_a_gate_lost_during_the_wait(self):
        pilot_state = dict(spent_seconds=0, pending=[], failed=[], reserved_seconds=0)
        plan = dict(pilot=dict(charged_cpu_seconds=0), measurement=dict(commit='measurement'))
        waves = [dict(reserved_cpu_seconds=60)]
        for mpx, lost in [(6, False), (20, False), (30, False), (30, True)]:
            with self.subTest(mpx=mpx, lost=lost), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                queue = FakeQueue(mpx)
                launch_gate = queue.launch_gate

                def launch_entry(*args):
                    gate = launch_gate(*args)
                    queue.count = 484
                    return gate

                queue.launch_gate = launch_entry
                sleeps = []

                def tick(seconds):
                    sleeps.append(seconds)
                    self.assertEqual(len(sleeps), 1)
                    if lost:
                        queue.gates.remove(300)
                    else:
                        queue.count = mpx

                with patch.multiple(grid_driver, ROOT=root, GRID=root / 'grid',
                                    registered_grid=lambda: (plan, dict(cpu_hour_limit=1), waves, None, {}, None),
                                    assignments=lambda *_: [self.arrays(1, 1)],
                                    Queue=lambda *_: queue), \
                        patch.multiple(grid_driver.pilot, guard=lambda: None, pin=lambda _: None,
                                       account=lambda **_: pilot_state, earlier_charge=lambda: 0,
                                       grant=lambda *_: None), \
                        patch.object(grid_driver.time, 'sleep', side_effect=tick):
                    if lost:
                        with self.assertRaisesRegex(ValueError, 'gate was lost while waiting'):
                            grid_driver.submit('operations')
                        self.assertTrue((root / 'STOP.json').is_file())
                        self.assertNotIn(('array', 1, 0, [300]), queue.calls)
                    else:
                        grid_driver.submit('operations')
                        self.assertIn(('array', 1, 0, [300]), queue.calls)
                        self.assertTrue((root / 'grid/wave-01.json').is_file())
                self.assertEqual(sleeps, [60])
                wait = grid_driver.json.loads((root / 'grid/wait-wave-01.json').read_text())
                self.assertEqual(wait['account_jobs'], 484)
                self.assertLessEqual(queue.peak_count, 484)
                self.assertGreater(wait['started'], 0)

    def test_long_wait_is_recorded_and_continues_until_capacity_returns(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            queue = FakeQueue(484)
            admit_later = iter([None, None, None, dict(gate=300)])
            with patch.object(grid_driver, 'GRID', root), \
                    patch.object(grid_driver.time, 'monotonic', side_effect=[0, 43201, 43261]), \
                    patch.object(grid_driver.time, 'sleep') as sleep, patch('builtins.print') as output:
                result = grid_driver.wait_for_capacity(queue, 'wave-02', 100, lambda _: next(admit_later))
            self.assertEqual(result, dict(gate=300))
            self.assertEqual(sleep.call_count, 3)
            self.assertEqual(output.call_count, 2)
            receipt = grid_driver.json.loads((root / 'wait-wave-02.json').read_text())
            self.assertEqual(receipt['account_jobs'], 484)
            self.assertIn('reported_over_12_hours', receipt)
            self.assertEqual(queue.gates, {100})

    def test_stop_lost_gate_bad_throttle_and_partial_submission(self):
        arrays = [self.arrays(30, 30), self.arrays(20, 10)]
        queue = FakeQueue()
        queue.failure = 'stop'
        with self.assertRaisesRegex(ValueError, 'STOP'):
            admit(queue, 1, arrays, 100, False)
        queue.failure = None
        with self.assertRaisesRegex(ValueError, 'gate'):
            admit(queue, 1, arrays, 101, False)
        with self.assertRaisesRegex(ValueError, '40'):
            admit(queue, 1, [self.arrays(42, 42)], 100, False)
        self.assertEqual(queue.calls, [])
        queue.failure = 1
        with self.assertRaises(OSError):
            admit(queue, 1, arrays, 100, False)
        self.assertIn(100, queue.gates)
        self.assertEqual(queue.calls, [('disk', 1), ('array', 1, 0, [100])])

    def test_pending_and_cancelled_array_reservations_including_prior_spend(self):
        class Accounting:
            def query(self, args):
                self.args = args
                return ('JobID|JobIDRaw|State|ExitCode|CPUTimeRAW|ElapsedRaw|Start|End|NodeList\n'
                        '14_0|14|COMPLETED|0:0|37|37|today|today|n\n'
                        '14_[1-2]|14|CANCELLED|0:0|0|0|None|today|None\n'
                        '14_3|15|RUNNING|0:0|15|15|today|Unknown|n\n')

        with tempfile.TemporaryDirectory() as folder:
            ledger = Path(folder)
            atomic_json(ledger / 'one.json', dict(job=14, manifest=dict(runs=[{}]*5, limit=60)))
            atomic_json(ledger / 'absent.json', dict(job=None, submission_state='not_accepted'))
            result = account(ledger, Accounting())
            self.assertEqual(result['pending'], ['14_3', '14_4'])
            self.assertEqual(result['reserved_seconds'], 105)
            self.assertEqual(result['spent_seconds'], 52)
            self.assertEqual(len(result['failed']), 2)

    def test_grid_worker_checks_study_stop_before_opening_manifest(self):
        with patch.object(grid_driver.pilot, 'guard', side_effect=ValueError('STOP')), \
                patch.object(grid_driver, 'load_plan') as load:
            with self.assertRaisesRegex(ValueError, 'STOP'):
                grid_driver.worker(Path('missing'), 'sha')
            load.assert_not_called()

    def test_status_records_a_timed_out_allocation_and_stops_the_grid(self):
        plan = dict(pilot=dict(charged_cpu_seconds=10), forecast=dict(remaining_runs=1))
        state = dict(spent_seconds=60, reserved_seconds=0, pending=[],
                     failed=[dict(JobID='54_0', State='TIMEOUT')])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            grid = root / 'grid'
            grid.mkdir()
            with patch.multiple(grid_driver, ROOT=root, GRID=grid,
                                registered_grid=lambda: (plan, dict(cpu_hour_limit=1), [], None, {}, None)), \
                    patch.multiple(grid_driver.pilot, pin=lambda _: None, account=lambda *_: state):
                with self.assertRaisesRegex(ValueError, 'TIMEOUT'):
                    grid_driver.status('operations')
            self.assertTrue((root / 'STOP.json').is_file())
            self.assertTrue((grid / 'accounting.json').is_file())

    def test_wave_forecast_charges_both_arms_using_observed_cost_and_full_attempt_margin(self):
        from finalize import forecast
        from study import ADAPTIVE, SCHEDULED

        plan = dict(seeds=[42, 43, 44], pilot=dict(adaptive_seeds=[42, 43]),
                    forecast=dict(attempt_spread=1.8), remaining_runs=3)
        maze = 'a'
        archived = {(maze, seed): value for seed, value in [(42, (100, 105)), (43, (125, 140)), (44, (110, 150))]}
        costs = [
            dict(task=maze, arm=ADAPTIVE, seed=42, process_cpu_seconds=120, elapsed_seconds=121),
            dict(task=maze, arm=ADAPTIVE, seed=43, process_cpu_seconds=140, elapsed_seconds=155),
            dict(task=maze, arm=SCHEDULED, seed=42, process_cpu_seconds=96, elapsed_seconds=106),
        ]
        rows = {(row['arm'], row['seed']): row for row in forecast(plan, {maze: {}}, archived, costs)}
        self.assertAlmostEqual(rows[ADAPTIVE, 44]['expected_cpu_seconds'], 110 * (1.2 + 1.12) / 2)
        self.assertAlmostEqual(rows[SCHEDULED, 43]['expected_cpu_seconds'], 125 * .96)
        self.assertEqual(rows[ADAPTIVE, 44]['limit_seconds'], 480)
        self.assertEqual(rows[SCHEDULED, 44]['limit_seconds'], 420)
