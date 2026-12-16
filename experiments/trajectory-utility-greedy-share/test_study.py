import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from slurm_commands import Slurm, SlurmFailure
from study import ADAPTIVE, PHASE_8, RANDOM, S1, SCHEDULED, calibrate, checked_arm, pilot_runs, registration
from subprocess import CompletedProcess


class StudyTest(unittest.TestCase):
    def test_registration_and_reference_whitelist(self):
        plan, configs, _ = registration()
        adaptive = pilot_runs('adaptive', plan, configs)
        scheduled = pilot_runs('scheduled', plan, configs)
        self.assertEqual(len(adaptive), 152)
        self.assertEqual(len(scheduled), 28)
        self.assertEqual({row['task'] for row in adaptive if row.get('lambda_constant') == 0.25},
                         {'littman57_alcs', 'woods101_5_alcs', 'woods102_alcs'})
        for config in configs.values():
            fixed = RANDOM if config['group'] == 'no_aliasing' else RANDOM + '_p1of4'
            for arm in (ADAPTIVE, SCHEDULED, PHASE_8, S1, fixed):
                self.assertEqual(checked_arm(arm, config), arm)
            for arm in ({RANDOM, RANDOM + '_p1of4'} - {fixed}) | {'acs2', RANDOM + '_scheduled'}:
                with self.assertRaises(ValueError):
                    checked_arm(arm, config)

    def test_calibration_weights_draws_within_seed_then_each_seed_equally(self):
        seeds = [42, 43, 44]
        checkpoints = {'a': [10, 20], 'b': [12, 24]}
        records = []
        for maze, means in [('a', [[0.2, 0.7], [0.3, 0.8], [0.7, 0.9]]),
                            ('b', [[0.1, 0.2], [0.2, 0.4], [0.6, 0.9]])]:
            for seed, shares, draws in zip(seeds, means, [10, 100, 25]):
                for target, share in zip(checkpoints[maze], shares):
                    records.append(dict(task=maze, agent=ADAPTIVE, seed=seed, nominal_step=target,
                                        actual_steps=target + 3, routes={}, realized_routes={},
                                        share=dict(nominal_interval=dict(draws=draws, lambda_sum=share*draws,
                                                                        mean_lambda=share))))
        schedule = calibrate(records[::-1], checkpoints, seeds)
        for maze, expected in [('a', [0.4, 0.8]), ('b', [0.3, 0.5])]:
            self.assertEqual(schedule[maze]['checkpoints'], checkpoints[maze])
            for observed, value in zip(schedule[maze]['lambda'], expected):
                self.assertAlmostEqual(observed, value)
        for tampered in (records[:-1], [*records, records[0]]):
            with self.assertRaises(ValueError):
                calibrate(tampered, checkpoints, seeds)
        tainted = copy.deepcopy(records)
        tainted[0]['test'] = 1.0
        with self.assertRaises(ValueError):
            calibrate(tainted, checkpoints, seeds)


class SlurmTest(unittest.TestCase):
    def fake(self, answers, folder):
        calls, pauses = [], []
        answers = iter(answers)

        def run(args, **kwargs):
            calls.append(args[0])
            return CompletedProcess(args, *next(answers))

        return Slurm(Path(folder), run=run, wait=pauses.append), calls, pauses

    def test_read_retries_code_and_malformed_success_and_records_messages(self):
        with tempfile.TemporaryDirectory() as folder:
            queue, calls, pauses = self.fake([(1, '', 'Socket timed out'), (0, 'bad', ''), (0, '42|mpx', '')], folder)
            self.assertEqual(queue.query(['squeue', '-h', '-o', '%A|%j']), '42|mpx')
            self.assertEqual(calls, ['squeue'] * 3)
            self.assertEqual(pauses, [60, 60])
            self.assertEqual([row['exit_code'] for row in queue.records], [1, 0, 0])
            self.assertEqual(queue.records[0]['stderr'], 'Socket timed out')
            self.assertEqual(len(list(Path(folder).glob('*.json'))), 3)

    def test_read_exhaustion_and_action_reconciliation(self):
        with tempfile.TemporaryDirectory() as folder:
            queue, calls, _ = self.fake([(1, '', 'failed')] * 3, folder)
            with self.assertRaises(SlurmFailure):
                queue.query(['sshare'])
            self.assertEqual(calls, ['sshare'] * 3)
            queue, calls, _ = self.fake([(1, '', 'Broken pipe'), (0, '12|mpx\n54|greedy', ''), (0, '', '')], folder)
            self.assertEqual(queue.submit(['sbatch'], 'user', 'greedy')[0], 54)
            self.assertEqual(calls, ['sbatch', 'squeue', 'sacct'])

    def test_stop_prevents_measurement_launch(self):
        import pilot
        with tempfile.TemporaryDirectory() as folder, patch.object(pilot.subprocess, 'Popen') as launch:
            root = Path(folder)
            stop = root / 'STOP.json'
            stop.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'STOP'):
                pilot.process(['measurement'], root, 5, stop)
            launch.assert_not_called()

    def test_release_checks_priority_when_slurm_response_is_uncertain(self):
        for priority, released in [(0, False), (10, True)]:
            with self.subTest(priority=priority), tempfile.TemporaryDirectory() as folder:
                queue, calls, _ = self.fake([(1, '', 'Socket timed out'), (0, '54|greedy', ''),
                                             (0, f'JobId=54 JobState=PENDING Priority={priority} Reason=Dependency', '')], folder)
                if released:
                    self.assertEqual(queue.release(54, 'user')['exit_code'], 1)
                else:
                    with self.assertRaises(SlurmFailure):
                        queue.release(54, 'user')
                self.assertEqual(calls, ['scontrol', 'squeue', 'scontrol'])

    def test_retained_pilot_binary_must_match_both_commit_and_bytes(self):
        import pilot
        from study import atomic_json, digest

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            build = root / 'build'
            build.mkdir()
            binary = build / 'acs2-measure'
            binary.write_bytes(b'pilot executable')
            metadata = dict(commit='measurement', sha256=digest(binary))
            atomic_json(build / 'binary.json', metadata)
            self.assertEqual(pilot.retained_binary(root, 'measurement'), (binary, metadata))
            with self.assertRaises(ValueError):
                pilot.retained_binary(root, 'operations')
            binary.write_bytes(b'another executable')
            with self.assertRaises(ValueError):
                pilot.retained_binary(root, 'measurement')
