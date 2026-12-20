from hashlib import sha256
import os
from pathlib import Path
from statistics import stdev
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import check_registered_outputs as check
import grid_audit
import registered_results as results
from registered_inputs import ADAPTIVE, HALF, PHASE_8, S1, SCHEDULED, archived_charge, probe_checkpoint, realized_route_shares
from study import HERE, REPO, atomic_json, digest, read


class AnalysisTest(unittest.TestCase):
    def test_analysis_entry_point_runs_directly_from_the_repository(self):
        script = HERE.relative_to(REPO) / 'registered_results.py'
        env = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
        run = subprocess.run([sys.executable, '-B', str(script), '--help'], cwd=REPO, env=env,
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('--archives', run.stdout)

    def test_archived_allocation_seconds_accept_integer_decimal_encoding(self):
        self.assertEqual(archived_charge('2577.0'), 2577)
        self.assertEqual(archived_charge('83'), 83)
        with self.assertRaises(ValueError):
            archived_charge('83.5')

    def test_registered_caps_and_contrast_directions(self):
        for group, extended in [('no_aliasing', [2, 4]), ('aliasing', [1, 2, 3, 4])]:
            self.assertEqual([x[0] for x in results.contrasts(group, 'registered')], [1, 2, 3, 4, 5])
            self.assertEqual([x[0] for x in results.contrasts(group, 'extended')], extended)
            self.assertEqual(results.contrasts(group, 'registered')[3], (4, ADAPTIVE, PHASE_8))

    def test_intervals_use_paired_nonconstant_samples(self):
        left = [seed / 100 for seed in range(20)]
        right = [seed / 200 for seed in range(20)]
        diffs = results.differences(left, right)
        stats = results.interval(diffs)
        self.assertAlmostEqual(stats['mean'], .0475)
        self.assertAlmostEqual(stats['se'], stdev(diffs) / 20 ** .5)
        self.assertAlmostEqual(stats['ci_high'] - stats['mean'], 2.093024054408263 * stats['se'])
        five = results.interval(diffs[:5])
        self.assertAlmostEqual(five['ci_high'] - five['mean'], 2.7764451051977987 * five['se'])
        self.assertIsNone(results.interval([None] + diffs[1:])['mean'])

    def test_probe_cost_uses_elapsed_time_from_that_checkpoint(self):
        row = dict(actual_steps=100, wall_seconds_total=10, wall_seconds_train=4,
                   evaluation_blocks={'training': {'success': .75}},
                   greedy_probe={'s': .25, 'lambda': .25, 'interactions': 2, 'episodes': 2,
                                 'successes': 1, 'cpu_seconds': 2})
        probe = probe_checkpoint(row)
        self.assertEqual(probe['probe_interaction_share'], .02)
        self.assertEqual(probe['checkpoint_time_basis'], 'wall_seconds_total')
        self.assertEqual(probe['probe_cpu_share'], .2)
        cpu = probe_checkpoint(dict(row, process_cpu_seconds=5))
        self.assertEqual(cpu['checkpoint_time_basis'], 'process_cpu_seconds')
        self.assertEqual(cpu['probe_cpu_share'], .4)

    def test_realized_route_shares_use_the_actual_destinations(self):
        reach = dict(realized_draws={'original': 7, 'hindsight': 2, 'trajectory_utility': 1},
                     draw_requests={'original': 3, 'hindsight': 4, 'trajectory_utility': 3})
        self.assertEqual(realized_route_shares(reach), {'original': .7, 'hindsight': .2, 'trajectory_utility': .1})

    def test_test_tables_pair_both_grids_without_relabeling_contrast_three(self):
        task, points = 'maze4', [1000, 3000]
        configs = {task: {'group': 'no_aliasing', 'targets': points, 'cap': 5}}
        refs = {task: {'shortest': 2, 'easy': False, 'registered': 0, 'extended': 0}}
        scores = {}
        for grid in results.GRIDS:
            for arm, base in [(ADAPTIVE, .35 if grid == 'total' else .7), (SCHEDULED, .55),
                              (HALF, .5), (PHASE_8, .57), (S1, .6)]:
                for seed in results.SEEDS:
                    for i, point in enumerate(points):
                        success = base + (seed - 42) / (1000 if arm == ADAPTIVE else 2000) + i / 20
                        scores[grid, task, arm, seed, point] = dict(registered=success, extended=success,
                            registered_steps=4., extended_steps=25.)
        with patch.object(results, 'CONFIGS', configs):
            computed = results.success_tables(scores, refs)
        eligible = {(x['grid'], x['test_cap'], x['contrast'], x['measure']): x for x in computed['comparisons']}
        total, train = (eligible[grid, 'registered', 2, 'primary'] for grid in results.GRIDS)
        self.assertLess(total['ci_high'], 0)
        self.assertGreater(train['ci_low'], 0)
        self.assertEqual(eligible['total', 'registered', 3, 'final']['mean'],
                         eligible['training', 'registered', 3, 'final']['mean'])
        self.assertEqual({key[2] for key in eligible if key[1] == 'extended'}, {2, 4})

    def test_carry_uses_only_total_validation_and_the_group_specific_tie_order(self):
        setups = [('maze4', 'no_aliasing', HALF), ('littman57_alcs', 'aliasing', PHASE_8)]
        fake = {task: {'group': group, 'targets': [1000, 3000]} for task, group, _ in setups}
        score = {}
        for task, _, base in setups:
            for grid in ('total', 'training'):
                for arm, value in [(base, .7), (SCHEDULED, .7 + 4e-13), (ADAPTIVE, .7 + 8e-13)]:
                    for seed in results.SEEDS:
                        for point in (1000, 3000):
                            offset = (seed - 51.5) / 200 + (point - 2000) / 10000
                            score[grid, task, arm, seed, point] = dict(
                                validation=(value + offset if grid == 'total' else float(arm == ADAPTIVE)),
                                registered=float(arm == ADAPTIVE),
                            )
        with patch.object(results, 'CONFIGS', fake):
            carry, rows = results.carried(score)
        self.assertEqual(len(rows), 120)
        for _, group, base in setups:
            self.assertEqual(carry[group]['carried'], base)

    def test_distance_view_weights_pairs_within_seed_and_uses_registered_seed_counts(self):
        mazes = ['maze4', 'maze5']
        sums = {}
        for seed in results.SEEDS:
            for arm in (ADAPTIVE, SCHEDULED, PHASE_8, HALF, S1):
                for i, task in enumerate(mazes):
                    pairs = 2 if not i else 8
                    wins = (1 + seed % 2) if arm == ADAPTIVE else 0
                    sums[task, arm, seed, 1000] = {1: dict(pairs=pairs, fallbacks=0, eligible=pairs,
                        optimal=wins, error=0, absolute_error=0, overestimated=0, successes=wins)}
        with patch.object(results, 'checkpoints_by_group', return_value=iter([('no_aliasing', 1000, mazes)])):
            view = list(results.distance_view(sums))
        first = {row['contrast']: row for row in view if row['measure'] == 'F' and row['distance_bin'] == '1-2'}
        self.assertEqual([first[n]['n'] for n in range(1, 6)], [5, 20, 5, 20, 5])
        self.assertAlmostEqual(first[2]['mean'], .3)
        self.assertGreater(first[2]['se'], 0)
        self.assertEqual(first[3]['mean'], 0)

    def test_predictions_use_training_grid_and_requested_nominal_share(self):
        task = 'maze4'
        points = [1000, 3000, 30000, 100000, 300000]
        policy = {1000: .2, 3000: .49, 30000: .8, 100000: .8, 300000: .2}
        score, counters = {}, []
        for grid in ('training', 'total'):
            for seed in results.SEEDS:
                for point in points:
                    counters.append(dict(task=task, seed=seed, nominal_step=point, arm=ADAPTIVE, grid=grid,
                                         **{'share.nominal_interval.mean_lambda': policy[point] if grid == 'training' else .5}))
                    score[grid, task, ADAPTIVE, seed, point] = dict(registered=(.7 if grid == 'training' else .3) + seed / 1000)
                    score[grid, task, HALF, seed, point] = dict(registered=.5)
        with patch.object(results, 'CONFIGS', {task: {'group': 'no_aliasing', 'targets': points}}):
            rows = {r['nominal_step']: r for r in results.predictions_t(score, counters)}
        self.assertEqual(rows[1000]['verdict'], 'supported')
        self.assertFalse(rows[3000]['entered'])
        self.assertEqual(rows[30000]['verdict'], 'supported')
        self.assertEqual(rows[300000]['verdict'], 'contradicted')

    def test_comparison_checker_detects_changed_pairing_and_clock_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            paired, comparisons = [], []
            for grid in results.GRIDS:
                values = [seed / 100 - .5 for seed in results.SEEDS]
                common = dict(task='maze4', grid=grid, test_cap='registered', contrast=3, measure='primary')
                paired.extend(dict(common, seed=seed, difference=value)
                              for seed, value in zip(results.SEEDS, values, strict=True))
                comparisons.append(dict(common, **results.interval(values)))
            results.write_csv(output / 'paired-differences.csv', paired)
            results.write_csv(output / 'comparisons.csv', comparisons)
            check.verify_comparisons(output)
            paired[20]['difference'] += 0.1
            results.write_csv(output / 'paired-differences.csv', paired)
            with self.assertRaisesRegex(ValueError, 'differs'):
                check.verify_comparisons(output)


class AuditTest(unittest.TestCase):
    def test_restart_chain_verifies_the_new_entry_and_its_afterok_link(self):
        waves = [dict(wave=i, runs=[dict(task='maze4', arm=ADAPTIVE, seed=46 + i, limit_seconds=60)]) for i in (1, 2)]
        configs = {'maze4': {'targets': [1000]}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            submissions = root / 'submissions'
            submissions.mkdir()
            atomic_json(root / 'entry.json', dict(gate=100))
            atomic_json(root / 'wave-01.json', dict(arrays=[101], gate=102, predecessor=100))
            atomic_json(root / 'wave-02.json', dict(arrays=[201], gate=None, predecessor=200))
            stop = root / 'STOP.example'
            atomic_json(stop, dict(error='timeout'))
            checksum = digest(stop)
            archived = root / 'restarts' / checksum
            archived.mkdir(parents=True)
            stop.rename(archived / 'STOP.json')
            atomic_json(archived / 'approval.json', dict(first_wave=2))
            atomic_json(root / 'restart-entry-02.json', dict(stop_sha256=checksum))
            atomic_json(root / 'restart-gate-02.json', dict(stop_sha256=checksum, gate=200))
            for name, job, command in [('w01-entry', 100, ['--hold']), ('w02-entry', 200, ['--hold']),
                                       ('w01-gate', 102, ['--hold', '--dependency=afterok:101'])]:
                atomic_json(submissions / f'{name}.json', dict(job=job, command=command))
            for number, job, predecessor in [(1, 101, 100), (2, 201, 200)]:
                manifest, = grid_audit.assignments(waves[number - 1], configs)
                atomic_json(submissions / f'w{number:02}-0.json',
                            dict(job=job, command=[f'--dependency=afterok:{predecessor}'], manifest=manifest))
            self.assertEqual(grid_audit.registered_chain(root, waves, configs)[0], {100, 102, 200})
            changed = read(submissions / 'w02-0.json')
            atomic_json(submissions / 'w02-0.json', dict(changed, command=['--dependency=afterok:102']))
            with self.assertRaisesRegex(ValueError, 'dependency'):
                grid_audit.registered_chain(root, waves, configs)

    def test_manifest_verifies_exact_inventory_and_contents(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lines = []
            for index in range(181):
                payload = str(index).encode()
                name = str(index)
                (root / name).write_bytes(payload)
                lines.append(f'{sha256(payload).hexdigest()}  ./{name}\n')
            (root / 'cluster-manifest.sha256').write_text(''.join(lines))
            self.assertEqual(grid_audit.grid_manifest(root)['files'], 181)
            (root / 'unlisted').write_text('extra')
            with self.assertRaisesRegex(ValueError, 'inventory'):
                grid_audit.grid_manifest(root)
            (root / '0').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'identity'):
                grid_audit.grid_manifest(root)

    def test_recovery_inventory_preserves_verified_cells_and_records_partial_prefixes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'submissions').mkdir()
            (root / 'attempts').mkdir()
            good, partial = [dict(task='maze4', arm=ADAPTIVE, seed=seed, targets=[1000, 3000]) for seed in (47, 48)]
            atomic_json(root / 'submissions/1.json', dict(manifest=dict(runs=[good, partial])))
            fingerprints = []
            for run in (good, partial):
                folder = root / 'attempts' / grid_audit.run_key(run)
                folder.mkdir()
                raw = str(run['seed']).encode()
                (folder / 'rows.jsonl').write_bytes(raw)
                fingerprints.append(sha256(raw).hexdigest())
                if run == good:
                    atomic_json(folder / 'completion.json', dict(rows_sha256=fingerprints[-1], checkpoints=run['targets']))
            self.assertEqual(grid_audit.inventory(root),
                             dict(preserved=[dict(run=good, sha256=fingerprints[0])],
                                  pending=[dict(run=partial, prefix_sha256=fingerprints[1])]))

    def test_cpu_ledger_rejects_duplicate_raw_ids(self):
        row = dict(JobID='10_0', JobIDRaw='23', CPUTimeRAW='100')
        account = dict(records=[row], spent_seconds=100)
        self.assertEqual(grid_audit.slurm_charges([account]), 100)
        with self.assertRaisesRegex(ValueError, 'multiple accounting'):
            grid_audit.slurm_charges([account, account])
