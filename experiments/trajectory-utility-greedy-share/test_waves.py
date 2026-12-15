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
        return 200 + index

    def launch_gate(self, wave, dependencies):
        self.calls.append(('gate', wave, dependencies))
        self.gates.add(300)
        return 300

    def release(self, gate):
        self.calls.append(('release', gate))
        self.gates.remove(gate)


class WavesTest(unittest.TestCase):
    def arrays(self, size, slots):
        return dict(runs=[{}] * size, slots=slots)

    def test_wave_sizes_fit_two_waves_plus_mpx_and_held_gates(self):
        cells = [dict(task='maze4', arm='a', seed=seed, limit_seconds=60 + seed) for seed in range(952)]
        waves = plan_waves(cells, 6)
        self.assertEqual(list(map(len, waves)), [238] * 4)
        self.assertEqual({row['seed'] for wave in waves for row in wave}, set(range(952)))
        self.assertTrue(all(6 + 2 + len(a) + len(b) <= 500 for a, b in zip(waves, waves[1:])))
        self.assertGreater(waves[0][0]['limit_seconds'], waves[-1][0]['limit_seconds'])

    def test_mpx_counts_at_limit_and_held_gate_released_only_after_afterok_links(self):
        arrays = [self.arrays(10, 3), self.arrays(7, 7)]
        queue = FakeQueue(483)
        self.assertIsNone(admit(queue, 2, arrays, 100, False))
        self.assertEqual(queue.calls, [])
        queue.count = 482
        self.assertEqual(admit(queue, 2, arrays, 100, False),
                         dict(arrays=[200, 201], gate=300, predecessor=100))
        self.assertEqual(queue.calls, [('disk', 2), ('array', 2, 0, [100]), ('array', 2, 1, [100]),
                                       ('gate', 2, [200, 201]), ('release', 100)])
        queue.count = 483
        self.assertIsNone(admit(queue, 3, arrays, 100, False))
        self.assertEqual(admit(queue, 3, arrays, 300, True)['gate'], None)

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
