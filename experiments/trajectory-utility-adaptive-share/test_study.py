from math import ceil
import unittest

from pilot import batches, reservation
from study import ADAPTIVE, RANDOM, S1, SCHEDULED, calibrate, checked_arm, pilot_runs, registration, scheduled_lambda
from waves import admit_wave, plan_waves


class ProtocolTest(unittest.TestCase):
    def test_pilot_derives_180_unique_cells_and_stays_within_reservations(self):
        plan, configs, _ = registration()
        first = pilot_runs('adaptive', plan, configs)
        second = pilot_runs('scheduled', plan, configs)
        self.assertEqual(len(first), 152)
        self.assertEqual(len(second), 28)
        self.assertEqual({row['seed'] for row in first if row['arm'] == ADAPTIVE}, set(range(42, 47)))
        self.assertEqual({row['seed'] for row in second}, {42})
        self.assertEqual(len({(row['task'], row['arm'], row['seed']) for row in [*first, *second]}), 180)
        spend = plan['pilot']['build_limit_seconds'] + plan['pilot']['calibration_limit_seconds']
        for phase in (first, second):
            arrays = batches(phase, 40)
            self.assertLessEqual(sum(slots for _, slots, _ in arrays), 40)
            spend += sum(reservation(dict(limit=limit, runs=runs)) for limit, _, runs in arrays)
        self.assertLessEqual(spend, 250 * 3600)

    def test_only_new_arms_and_group_references_are_valid(self):
        _, configs, _ = registration()
        for task, fixed, excluded in [('maze4', RANDOM, RANDOM+'_p1of4'),
                                      ('littman57_alcs', RANDOM+'_p1of4', RANDOM)]:
            for arm in (ADAPTIVE, SCHEDULED, fixed, S1):
                self.assertEqual(checked_arm(arm, configs[task]), arm)
            for arm in (excluded, RANDOM+'_p3of4', RANDOM+'_unreached', 'acs2'):
                with self.assertRaises(ValueError):
                    checked_arm(arm, configs[task])

    def test_schedule_calibration_weights_draws_within_seed_and_seeds_equally(self):
        records = []
        checkpoints = {'small': [10, 30], 'large': [10, 40]}
        for task, seed, point, draws, share in (
                ('small', 42, 10, 3, 0.1), ('small', 43, 10, 30, 0.7),
                ('small', 42, 30, 60, 0.4), ('small', 43, 30, 69, 0.6),
                ('large', 42, 10, 5, 0.2), ('large', 43, 10, 11, 0.4),
                ('large', 42, 40, 30, 0.8), ('large', 43, 40, 37, 0.9)):
            records.append(dict(task=task, seed=seed, nominal_step=point, actual_steps=point + 1,
                                agent=ADAPTIVE, routes={}, realized_routes={}, share={'nominal_interval': {
                                    'draws': draws, 'lambda_sum': share * draws, 'mean_lambda': share},
                                    'since_previous_checkpoint': {'draws': 100, 'mean_lambda': 0.11}}))
        schedule = {'mazes': calibrate(records, checkpoints, [42, 43])}
        self.assertAlmostEqual(scheduled_lambda(schedule, 'small', 10), 0.4)
        self.assertAlmostEqual(scheduled_lambda(schedule, 'small', 11), 0.5)
        self.assertAlmostEqual(scheduled_lambda(schedule, 'large', 10), 0.3)
        self.assertAlmostEqual(scheduled_lambda(schedule, 'large', 30), 0.85)
        self.assertAlmostEqual(scheduled_lambda(schedule, 'large', 42), 0.85)
        for bad in (records[:-1], records + records[:1], [dict(records[0], success=0.1), *records[1:]]):
            with self.assertRaises(ValueError):
                calibrate(bad, checkpoints, [42, 43])


class FakeQueue:
    def __init__(self, mpx):
        self.mpx = mpx
        self.jobs = {}
        self.ids = 0
        self.maximum = mpx
        self.links = []
        self.tested = None

    def account_jobs(self):
        return self.mpx + sum(count for count, _, _ in self.jobs.values())

    def known(self, job):
        return job in self.jobs

    def test_array(self, array, afterok, concurrency):
        assert concurrency <= 40
        assert self.account_jobs() + len(array) <= 500
        assert afterok is None or self.known(afterok)
        self.tested = len(array), afterok

    def submit_array(self, array, afterok, concurrency):
        assert self.tested == (len(array), afterok)
        return self.submit(len(array), afterok, False)

    def test_held_gate(self, afterok):
        self.test_array([None], afterok, 1)

    def submit_held_gate(self, afterok):
        assert self.tested == (1, afterok)
        return self.submit(1, afterok, True)

    def submit(self, count, afterok, held):
        self.ids += 1
        self.jobs[self.ids] = (count, afterok, held)
        self.maximum = max(self.maximum, self.account_jobs())
        self.links.append((self.ids, afterok))
        return self.ids

    def release(self, gate):
        count, afterok, held = self.jobs[gate]
        assert held and any(predecessor == gate for _, predecessor in self.links)
        self.jobs[gate] = (count, afterok, False)

    def finish_through(self, last):
        self.jobs = {job: data for job, data in self.jobs.items() if job > last or data[2]}


class WaveTest(unittest.TestCase):
    def test_each_next_wave_is_linked_while_its_predecessor_cannot_be_purged(self):
        mpx = 17
        cells = [dict(task='maze4', arm=ADAPTIVE, seed=index, limit_seconds=index+1) for index in range(952)]
        waves = plan_waves(cells, mpx)
        self.assertEqual(sum(map(len, waves)), 952)
        self.assertEqual(len(waves), ceil(952/240))
        queue = FakeQueue(mpx)
        first = admit_wave(queue, [waves[0][:119], waves[0][119:]], None, False)
        second = admit_wave(queue, [waves[1]], first['gate'], False)
        self.assertIsNotNone(second)
        self.assertIn((second['last_array'], first['gate']), queue.links)
        self.assertIsNone(admit_wave(queue, [waves[2]], second['gate'], False))
        queue.finish_through(first['gate'])
        third = admit_wave(queue, [waves[2]], second['gate'], False)
        self.assertIn((third['last_array'], second['gate']), queue.links)
        queue.finish_through(second['gate'])
        fourth = admit_wave(queue, [waves[3]], third['gate'], True)
        self.assertIn((fourth['last_array'], third['gate']), queue.links)
        self.assertLessEqual(queue.maximum, 500)
        self.assertGreater(queue.maximum, 480)

    def test_purged_predecessor_blocks_admission_even_with_free_slots(self):
        queue = FakeQueue(7)
        with self.assertRaises(ValueError):
            admit_wave(queue, [[{}]], 42, True)
        self.assertEqual(queue.account_jobs(), 7)


class AccountingTest(unittest.TestCase):
    def test_compressed_unallocated_cancellations_and_allocated_rows(self):
        from pilot import terminal_array_rows

        raw = ('JobID|JobIDRaw|State|ExitCode|CPUTimeRAW|ElapsedRaw|Start|End|NodeList\n'
               '6482107|6482107|FAILED|1:0|1|1|date|date|node\n'
               '6482109_[0-2,4%4]|6482109|CANCELLED|0:0|0|0|None|date|None assigned\n'
               '6482109_3|6482110|COMPLETED|0:0|5|5|date|date|node\n'
               '6482111_[0-1%2]|6482111|PENDING|0:0|0|0|None|None|None assigned\n')
        cancelled = terminal_array_rows(raw)
        self.assertEqual(list(cancelled), ['6482109_0', '6482109_1', '6482109_2', '6482109_4'])
        self.assertEqual(sum(int(row['CPUTimeRAW']) for row in cancelled.values()), 0)
        with self.assertRaises(ValueError):
            terminal_array_rows(raw.replace('CANCELLED|0:0|0|0', 'CANCELLED|0:0|1|0'))


class ExecutionTests(unittest.TestCase):
    def test_pilot_queues_calibration_after_every_adaptive_array_and_schedule_after_calibration(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import pilot

        submitted = []

        def submit(name, manifest, dependencies, plan):
            job = len(submitted) + 1
            submitted.append((job, name, manifest, dependencies))
            return job

        with TemporaryDirectory() as temporary, patch.object(pilot, 'HERE', Path(temporary)), \
                patch.object(pilot, 'ROOT', Path(temporary)/'runs'), \
                patch.object(pilot, 'pin'), patch.object(pilot, 'grant') as grant, \
                patch.object(pilot, 'submit_one', side_effect=submit):
            pilot.submit('measurement', 'measurement')
            self.assertEqual(grant.call_args.args[1], 182)
        adapt = [entry for entry in submitted if entry[2]['phase'] == 'adaptive']
        schedule = [entry for entry in submitted if entry[2]['phase'] == 'scheduled']
        calibration, = [entry for entry in submitted if entry[2]['phase'] == 'calibration']
        self.assertEqual(sum(len(entry[2]['runs']) for entry in adapt), 152)
        self.assertEqual(sum(len(entry[2]['runs']) for entry in schedule), 28)
        self.assertTrue(all(entry[3] == [1] for entry in adapt))
        self.assertEqual(calibration[3], [entry[0] for entry in adapt])
        self.assertTrue(all(entry[3] == [calibration[0]] for entry in schedule))

    def test_forecast_uses_seed_specific_costs_and_the_larger_scheduled_envelope(self):
        from finalize import forecast

        plan = dict(seeds=[42, 43, 44], pilot={'adaptive_seeds': [42, 43]},
                    forecast={'attempt_spread': 1.8}, remaining_runs=3)
        archived = {('maze4', 42): (10, 12), ('maze4', 43): (40, 50), ('maze4', 44): (20, 25)}
        costs = [dict(task='maze4', arm=arm, seed=seed, process_cpu_seconds=cpu, elapsed_seconds=wall)
                 for arm, seed, cpu, wall in [(ADAPTIVE, 42, 20, 22), (ADAPTIVE, 43, 20, 30),
                                               (SCHEDULED, 42, 30, 66)]]
        result = forecast(plan, {'maze4': {}}, archived, costs)
        self.assertEqual([(row['arm'], row['seed'], row['expected_cpu_seconds'], row['limit_seconds']) for row in result],
                         [(ADAPTIVE, 44, 25.0, 300), (SCHEDULED, 43, 120.0, 420), (SCHEDULED, 44, 60.0, 420)])

    def test_measurement_collects_the_childs_cpu_and_rss_without_gnu_time(self):
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import pilot

        with TemporaryDirectory() as temporary, patch.object(pilot, 'ROOT', Path(temporary)):
            attempt = Path(temporary)
            args = [sys.executable, '-c', 'print(sum(x*x for x in range(100000)))']
            usage = pilot.process(args, attempt, 4)
            self.assertGreater(usage['user_cpu_seconds'] + usage['system_cpu_seconds'], 0)
            self.assertGreater(usage['peak_rss'], 0)
            expected = sum(x*x for x in range(100000))
            self.assertEqual((attempt/'stdout.txt').read_text().strip(), str(expected))
            with self.assertRaisesRegex(ValueError, 'exited 7'):
                pilot.process([sys.executable, '-c', 'raise SystemExit(7)'], attempt, 4)
