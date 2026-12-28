import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from finalize import finalize, forecast, wave_cells
from pilot import accounting, grant, measure, missions
from study import (ARMS, HERE, FULL, VALUES, S1, checked_arm, pilot_runs, registration, run_key, validate_row, verify_identity)


class PilotRegistration(unittest.TestCase):
    def test_cells_limits_and_throttles_are_derived_from_the_registration(self):
        plan, configs, _ = registration()
        runs = pilot_runs(plan, configs)
        grouped = missions(plan, configs)
        self.assertEqual(len(runs), 196)
        self.assertEqual(grouped['build']['runs'], [])
        scheduled = [run for value in grouped.values() for run in value['runs']]
        self.assertCountEqual(runs, scheduled)
        for phase, expected in (('full', 140), ('new', 56)):
            jobs = [job for name, job in grouped.items() if name.startswith(phase)]
            self.assertEqual(sum(len(job['runs']) for job in jobs), expected)
            self.assertLessEqual(sum(job['slots'] for job in jobs), 40)
            self.assertGreater(len({len(job['runs']) for job in jobs}), 1)
        self.assertLess(sum(job['limit'] * (len(job['runs']) or 1) for job in grouped.values()), 250 * 3600)
        self.assertEqual(set(map(checked_arm, ARMS)), set(ARMS))
        for name in ('acs2tuher_trial_update', 'acs2tuher_random_goal_p1of4', S1 + '_v2', VALUES + '_v2'):
            with self.assertRaises(ValueError):
                checked_arm(name)

    def test_accounting_uses_array_allocations_and_cpu_reservations(self):
        ledger = [
            dict(job=19, manifest=dict(limit=600, runs=[])),
            dict(job=20, manifest=dict(limit=180, runs=[{}, {}])),
            dict(job=45, manifest=dict(limit=240, runs=[{}])),
        ]
        data = """JobID|JobIDRaw|State|ExitCode|CPUTimeRAW
19|19|COMPLETED|0:0|51
20_0|201|COMPLETED|0:0|77
20_0|201|COMPLETED|0:0|77
20_0.batch|201.batch|COMPLETED|0:0|72
45_0|451|FAILED|1:0|61
"""
        state = accounting(ledger, data)
        self.assertEqual(state['spent_seconds'], 189)
        self.assertEqual(state['reserved_seconds'], 180)
        self.assertEqual(state['pending'], ['20_1'])
        self.assertEqual(state['failed'], ['45_0'])
        with self.assertRaises(ValueError):
            accounting(ledger, data + '20_0|201|COMPLETED|0:0|78\n')
        shared = data + '20_1|20|PENDING|0:0|0\n20_0|20|PENDING|0:0|0\n'
        pending = accounting(ledger, shared)
        self.assertEqual(pending['pending'], ['20_1'])
        self.assertEqual(pending['spent_seconds'], 189)
        self.assertEqual(pending['reserved_seconds'], 180)
        self.assertEqual(pending['failed'], ['45_0'])
        cancelled = data + '20_1|20|CANCELLED|0:0|0\n'
        stopped = accounting(ledger, cancelled)
        self.assertEqual(stopped['spent_seconds'], 189)
        self.assertEqual(stopped['reserved_seconds'], 0)
        self.assertCountEqual(stopped['failed'], ['20_1', '45_0'])


    def test_measurement_collects_child_cpu_and_rss_and_detects_exit_errors(self):
        with tempfile.TemporaryDirectory() as work:
            stop = Path(work) / 'STOP.json'
            usage = measure([sys.executable, '-c', 'sum(range(10000))'], 5, stop)
            self.assertGreater(usage['cpu_seconds'], 0)
            self.assertGreater(usage['elapsed_seconds'], 0)
            self.assertGreater(usage['peak_rss_kib'], 0)
            with self.assertRaises(subprocess.CalledProcessError) as error:
                measure([sys.executable, '-c', 'raise SystemExit(7)'], 5, stop)
            self.assertEqual(error.exception.returncode, 7)
            with self.assertRaises(TimeoutError):
                measure([sys.executable, '-c', 'import time; time.sleep(10)'], 0, stop)

    def test_forecast_uses_matching_seed_and_maze_and_reserves_with_attempt_margin(self):
        plan, _, _ = registration()
        values, episode = plan['arms']
        costs = [
            dict(task='maze4', arm=FULL, seed=seed, allocation_cpu_seconds=value)
            for seed, value in zip(range(42, 47), (100, 80, 110, 150, 100))
        ] + [
            dict(task='maze4', arm=values, seed=42, allocation_cpu_seconds=75),
            dict(task='maze4', arm=episode, seed=42, allocation_cpu_seconds=120),
        ]
        past = {('maze4', seed): {'measurement_step_or_allocation_cpu_seconds': str(100 + (seed - 42) * 10)}
                for seed in range(42, 62)}
        lower, higher = forecast(costs, past)
        self.assertEqual(lower['forecast_cpu_seconds'], 2850)
        self.assertEqual(higher['forecast_cpu_seconds'], 4560)
        self.assertEqual(lower['limit_seconds'], 540)
        self.assertEqual(higher['limit_seconds'], 780)
        self.assertEqual(higher['reservation_cpu_seconds'], 19 * 780)

    def test_full_step_allocation_can_raise_a_grid_limit(self):
        plan, _, _ = registration()
        costs = [dict(task='maze4', arm=FULL, seed=seed, allocation_cpu_seconds=value)
                 for seed, value in zip(range(42, 47), (100, 110, 125, 400, 90))]
        costs += [dict(task='maze4', arm=arm, seed=42, allocation_cpu_seconds=100)
                  for arm in plan['arms']]
        past = {('maze4', seed): {'measurement_step_or_allocation_cpu_seconds': '100'}
                for seed in range(42, 62)}
        for row in forecast(costs, past):
            self.assertEqual(row['forecast_cpu_seconds'], 1900)
            self.assertEqual(row['limit_seconds'], 840)
            self.assertEqual(row['reservation_cpu_seconds'], 19 * 840)

    def test_grant_counts_the_new_submission_against_all_account_jobs(self):
        queue = ''.join(f'{job}|mpx|PD|0:10|1\n' for job in range(499))
        with patch('pilot.call', side_effect=['0', 'hpc-alelys2099-1784823245|cpu=1200000', queue]):
            self.assertEqual(grant(20, 1, 500)['count'], 499)
        with patch('pilot.call', side_effect=['0', 'hpc-alelys2099-1784823245|cpu=1200000', queue]):
            with self.assertRaisesRegex(ValueError, 'account job limit'):
                grant(20, 2, 500)

    def test_validator_rejects_mutations_of_a_real_values_only_pilot_row(self):
        root = Path(os.environ.get('TU_ALP_PILOT', Path.home() / 'Desktop/tu-runs/trajectory-utility-alp-ablation'))
        plan, configs, preset = registration()
        run = next(run for run in pilot_runs(plan, configs) if run['task'] == 'maze4' and run['arm'] == VALUES)
        with (root / 'attempts' / run_key(run) / 'rows.jsonl').open() as stream:
            original = json.loads(next(stream))
        parameters = (run, configs[run['task']], preset, original['commit'], run['targets'][0])
        validate_row(original, *parameters)

        learning = ('tu_alp', 'learning_steps')
        legacy = ('learning_update_counts',)
        tu_alp = ('tu_alp', 'alp_by_route', 'trajectory_utility')
        full = original['tu_alp']['learning_steps']['full']
        values = original['tu_alp']['learning_steps']['values_only']
        self.assertGreater(min(full, values), 0)
        cases = [
            ('values-only count', [(learning + ('values_only',), values + 1),
                                  (legacy + ('values_only',), values + 1)]),
            ('values-only count with offsetting full count', [
                (learning + ('values_only',), values + 1), (legacy + ('values_only',), values + 1),
                (learning + ('full',), full - 1), (legacy + ('full',), full - 1),
            ]),
            ('numerosity', [(tu_alp + ('numerosity_added_to_existing',), 1)]),
            ('mode', [(('agent_parameters', 'trajectory_utility', 'copy_update'), 'episode_goal_alp')]),
            ('TU ALP', [(tu_alp + ('steps',), 1)]),
            ('requested dose', [(('goal_reach', 'requested_tu_share'), 0.30)]),
            ('long test', [(('test_caps', 'extended', 'cap'), 101)]),
            ('extra RL step', [(learning + ('full',), full + 1), (legacy + ('full',), full + 1)]),
        ]
        for label, changes in cases:
            with self.subTest(label=label):
                mutated = copy.deepcopy(original)
                for path, value in changes:
                    parent = mutated
                    for part in path[:-1]:
                        parent = parent[part]
                    parent[path[-1]] = value
                with self.assertRaises(ValueError):
                    validate_row(mutated, *parameters)

    def test_wave_assignment_covers_every_remaining_cell_with_room_for_adjacent_waves(self):
        plan, configs, _ = registration()
        seeds = list(range(43, 62))
        forecast_rows = [dict(task=task, arm=arm, runs=len(seeds), limit_seconds=limit)
                         for task, limit in plan['pilot']['full_budget_limit_seconds'].items()
                         for arm in plan['arms']]
        cells = wave_cells(forecast_rows, seeds, 5)
        self.assertCountEqual(
            [(cell['task'], cell['arm'], cell['seed']) for cell in cells],
            [(task, arm, seed) for task in configs for arm in plan['arms'] for seed in seeds],
        )
        sizes = [sum(cell['wave'] == wave for cell in cells) for wave in range(1, 6)]
        self.assertEqual(sizes, [213, 213, 213, 213, 212])
        self.assertLessEqual(max(a + b + 2 + 6 for a, b in zip(sizes, sizes[1:])), 500)
        self.assertEqual(cells, wave_cells(list(reversed(forecast_rows)), seeds, 5))

    def test_final_registration_regenerates_byte_for_byte_from_the_pilot(self):
        root = Path(os.environ.get('TU_ALP_PILOT', Path.home() / 'Desktop/tu-runs/trajectory-utility-alp-ablation'))
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / 'registration'
            finalize(root, root.parent, root / '6a-inputs', output)
            self.assertEqual((output / 'final-plan.json').read_bytes(), (HERE / 'final-plan.json').read_bytes())

    def test_identity_checks_binary64_pair_values_at_each_checkpoint(self):
        shared = dict(task='maze4', agent=FULL, seed=42, trajectory_utility=dict(cost={'cpu_seconds': 1.0}, diagnostics={'tu_fallbacks': 5}))
        archive = [
            dict(shared, nominal_step=point, knowledge=knowledge,
                 evaluation_blocks={name: dict(evaluation_pairs=1, starts=[dict(value=value)])
                                    for name in ('training', 'validation', 'test')})
            for point, knowledge, value in [(1000, 0.1, 0.25), (3000, 0.4, -0.0)]
        ]
        run = dict(task='maze4', arm=FULL, seed=42, targets=[1000, 3000])
        actual = copy.deepcopy(archive)
        actual[-1]['test_caps'] = {'extended': 'new'}
        actual[-1]['tu_alp'] = {'new': 'counter'}
        self.assertEqual(verify_identity(actual, archive, run)['pair_records']['test'], 2)
        actual[-1]['evaluation_blocks']['test']['starts'][0]['value'] = 0.0
        with self.assertRaisesRegex(ValueError, '3000'):
            verify_identity(actual, archive, run)
        with self.assertRaises(ValueError):
            verify_identity(actual[:1], archive, run)
        actual = copy.deepcopy(archive)
        actual[-1]['trajectory_utility']['diagnostics']['tu_fallbacks'] += 1
        with self.assertRaisesRegex(ValueError, 'trajectory_utility'):
            verify_identity(actual, archive, run)
        no_pairs = copy.deepcopy(archive)
        no_pairs[-1]['evaluation_blocks']['test']['starts'] = []
        with self.assertRaisesRegex(ValueError, 'missing pair records'):
            verify_identity(no_pairs, no_pairs, run)



if __name__ == '__main__':
    unittest.main()
