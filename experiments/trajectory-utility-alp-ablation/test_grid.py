from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from grid import admit_wave, reservation, settings, slots, stop_grid, worker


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
            with patch('grid.call', side_effect=['91\n5872880\n101\n', '']) as call:
                stop_grid(grid, receipts, dict(error='a task timed out'))
                self.assertEqual(call.call_args_list[-1].args[0], ['scancel', '91'])
                self.assertEqual(call.call_count, 2)
            self.assertTrue((grid / 'STOP.json').is_file())
            with patch('grid.GRID', grid), patch('grid.load_plan') as load:
                with self.assertRaisesRegex(ValueError, 'grid has stopped'):
                    worker(grid / 'assignments' / 'w2-01.json', 'irrelevant')
                load.assert_not_called()
