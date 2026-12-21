from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from statistics import stdev
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

import check_registered_outputs as check
import grid_audit
import registered_inputs as inputs
import registered_results as results
from registered_inputs import ADAPTIVE, HALF, PHASE_8, S1, SCHEDULED, archived_charge, probe_checkpoint, realized_route_shares
from study import HERE, REPO, atomic_json, digest, read


class AnalysisTest(unittest.TestCase):
    def test_group_verdict_keeps_single_maze_and_mixed_results_as_counts(self):
        for intervals, expected in (
            ([(.01, .04)], (1, 0, 1, None)),
            ([(.01, .04)] * 4 + [(-.07, -.02)], (4, 1, 5, None)),
            ([(.01, .04)] + [(-.02, .02)] * 4, (1, 0, 5, 'not shown')),
            ([(.01, .04)] * 2 + [(-.02, .02)], (2, 0, 3, 'improves')),
            ([(-.07, -.02)] * 2 + [(-.02, .02)], (0, 2, 3, 'worsens')),
        ):
            with self.subTest(intervals=intervals):
                tags = dict(group='no_aliasing', grid='total', test_cap='registered', contrast=1, measure='primary')
                rows = [dict(tags, counted=True, ci_low=low, ci_high=high) for low, high in intervals]
                rows.append(dict(tags, counted=False, ci_low=-.07, ci_high=-.02))
                verdict, = results.aggregate_comparisons(rows)
                self.assertEqual(tuple(verdict[key] for key in ('A_plus', 'A_minus', 'n', 'verdict')), expected)

    def test_probe_cost_removes_only_an_effect_present_at_equal_training(self):
        cases = [('improves', 'not shown', True), ('not shown', 'improves', False),
                 ('worsens', None, True), ('improves', 'worsens', False), (None, None, False)]
        rows = [dict(group=group, grid=grid, measure=measure, contrast=contrast,
                     test_cap='registered', A_plus=0, A_minus=0, n=9,
                     verdict=(training if grid == 'training' else total))
                for group in results.GROUPS for grid in results.GRIDS for measure in results.METRICS
                for contrast, (training, total, _) in enumerate(cases, 1)]
        observed = [row['probe_cost_removes_effect'] for row in results.readings(rows)
                    if row['group'] == 'no_aliasing' and row['measure'] == 'primary']
        self.assertEqual(observed, [expected for _, _, expected in cases])

    def test_speed_includes_near_boundary_and_excludes_a_drop_beyond_tolerance(self):
        points = [1000, 3000, 10000, 30000]
        means = [.95 - 5e-13, .95 - 1e-9, .95, .95 + 5e-13]
        speed = results.speed_points(points, means, .95)
        self.assertEqual(speed, dict(first_095=1000, sustained_095=10000, reaches_s1_final=10000))
        speed = results.speed_points(points, [.95 - 1e-9, .95 - 5e-13, .95 + 1e-9, .95], None)
        self.assertEqual(speed, dict(first_095=3000, sustained_095=3000, reaches_s1_final=None))
        self.assertIsNone(results.speed_points(points, [.95] * 3 + [.95 - 1e-9], None)['sustained_095'])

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

    def test_final_ceiling_requires_both_arms_at_or_near_point_ninety_nine(self):
        task, points = 'maze4', [1000, 3000]
        configs = {task: {'group': 'no_aliasing', 'targets': points, 'cap': 5}}
        refs = {task: {'shortest': 2, 'easy': False, 'registered': 0, 'extended': 0}}
        for left, right, ceiling in ((.99, .99, True), (.99 - 5e-13, .99 + 5e-13, True),
                                     (.99 - 1e-9, 1., False), (1., .99 - 1e-9, False)):
            with self.subTest(left=left, right=right):
                values = {ADAPTIVE: left, HALF: right, SCHEDULED: .7, PHASE_8: .6, S1: .5}
                scores = {(grid, task, arm, seed, point): dict(registered=value if point == points[-1] else .6,
                          extended=.7, registered_steps=4., extended_steps=25.)
                          for grid in results.GRIDS for arm, value in values.items()
                          for seed in results.SEEDS for point in points}
                with patch.object(results, 'CONFIGS', configs):
                    comparisons = results.success_tables(scores, refs)['comparisons']
                rows = {row['measure']: row for row in comparisons
                        if row['grid'] == 'total' and row['test_cap'] == 'registered' and row['contrast'] == 1}
                self.assertEqual(rows['final']['ceiling'], ceiling)
                self.assertEqual(rows['final']['counted'], not ceiling)
                self.assertTrue(rows['primary']['counted'])

    def test_contrast_three_uses_total_grid_floor_even_when_training_leaves_the_floor(self):
        task, points = 'maze4', [1000, 3000]
        configs = {task: {'group': 'no_aliasing', 'targets': points, 'cap': 5}}
        refs = {task: {'shortest': 2, 'easy': False, 'registered': .5, 'extended': 0}}
        values = {ADAPTIVE: .4, HALF: .4, SCHEDULED: .5, PHASE_8: .4, S1: .4}
        scores = {(grid, task, arm, seed, point): dict(
            registered=.8 if grid == 'training' and arm == ADAPTIVE else value,
            extended=.7, registered_steps=4., extended_steps=25.)
            for grid in results.GRIDS for arm, value in values.items() for seed in results.SEEDS for point in points}
        with patch.object(results, 'CONFIGS', configs):
            comparisons = results.success_tables(scores, refs)['comparisons']
        rows = {(row['grid'], row['contrast'], row['measure']): row for row in comparisons
                if row['test_cap'] == 'registered'}
        for measure in results.METRICS:
            for grid in results.GRIDS:
                self.assertTrue(rows[grid, 3, measure]['floor'])
                self.assertFalse(rows[grid, 3, measure]['counted'])
            self.assertTrue(rows['total', 1, measure]['floor'])
            self.assertFalse(rows['training', 1, measure]['floor'])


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
        for task, group, base in setups:
            self.assertEqual(carry[group]['carried'], base)
            for seed in results.SEEDS:
                for point in (1000, 3000):
                    score['total', task, base, seed, point]['validation'] -= 2e-12
        with patch.object(results, 'CONFIGS', fake):
            carry, _ = results.carried(score)
        self.assertTrue(all(row['carried'] == SCHEDULED for row in carry.values()))
        for task, _, _ in setups:
            for seed in results.SEEDS:
                for point in (1000, 3000):
                    score['total', task, ADAPTIVE, seed, point]['validation'] += 2e-12
        with patch.object(results, 'CONFIGS', fake):
            carry, _ = results.carried(score)
        self.assertTrue(all(row['carried'] == ADAPTIVE for row in carry.values()))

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

    def test_prediction_threshold_is_inclusive_for_both_signs(self):
        task = 'maze4'
        policy = {1000: .6, 3000: .4, 30000: .6 - 1e-9, 100000: .4 + 1e-9, 300000: .7}
        scores, counters = {}, []
        for point, share in policy.items():
            for seed in results.SEEDS:
                counters.append(dict(task=task, seed=seed, nominal_step=point, arm=ADAPTIVE, grid='training',
                                     **{'share.nominal_interval.mean_lambda': share}))
                scores['training', task, ADAPTIVE, seed, point] = dict(registered=.7 + seed / 1000)
                scores['training', task, HALF, seed, point] = dict(registered=.5)
        with patch.object(results, 'CONFIGS', {task: {'group': 'no_aliasing', 'targets': list(policy)}}):
            rows = {row['nominal_step']: row for row in results.predictions_t(scores, counters)}
        self.assertEqual([row['entered'] for row in rows.values()], [True, True, False, False, True])
        self.assertEqual((rows[1000]['expected_sign'], rows[3000]['expected_sign']), (-1, 1))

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

    def test_output_checker_detects_changed_table_and_changed_paired_statistics(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            meta = dict(task='maze4', grid='total', test_cap='registered', contrast=2, measure='primary')
            differences = [(seed - 46) / 100 for seed in results.SEEDS]
            paired = [dict(meta, seed=seed, difference=value) for seed, value in zip(results.SEEDS, differences)]
            table = dict(meta, **results.interval(differences))
            comparison = output / 'comparisons.csv'
            pairs = output / 'paired-differences.csv'
            manifest = output / 'table-checksums.json'
            results.write_csv(comparison, [table])
            results.write_csv(pairs, paired)
            atomic_json(manifest, {path.name: digest(path) for path in (comparison, pairs)})

            def regenerate(_runs, _archives, target):
                target.mkdir()
                atomic_json(target / manifest.name, read(manifest))

            with patch.object(check, 'analyze', side_effect=regenerate) as analyze, patch('builtins.print'):
                check.check(output, output, output)
                analyze.assert_called_once()
                results.write_csv(comparison, [dict(table, se=table['se'] * 2)])
                with self.assertRaisesRegex(ValueError, 'registered table checksum differs'):
                    check.check(output, output, output)
                atomic_json(manifest, {path.name: digest(path) for path in (comparison, pairs)})
                with self.assertRaisesRegex(ValueError, 'paired statistics differ'):
                    check.check(output, output, output)
                analyze.assert_called_once()

    def test_lambda_figure_uses_training_draw_means_and_band(self):
        import registered_figures as figures

        task, points = 'maze4', [1000, 3000]
        rows = [dict(task=task, grid=grid, arm=arm, seed=seed, nominal_step=point,
                     **{'share.nominal_interval.mean_lambda': value if grid == 'training' else .875})
                for grid in ('training', 'total') for seed in results.SEEDS
                for arm, shares in ((ADAPTIVE, (.125 if seed < 52 else .375, .375 if seed < 52 else .875)),
                                    (SCHEDULED, (.25, .75)))
                for point, value in zip(points, shares)]
        plot = Mock()
        plot.plot.side_effect = [(object(),), (object(),)]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            results.write_csv(folder / 'counters.csv', rows)
            with patch.multiple(figures, MAZES=[task], CONFIGS={task: {'group': 'no_aliasing', 'targets': points}},
                                axes_grid=lambda: (object(), [plot]), emit=Mock()):
                figures.lambda_paths(folder, folder)
        self.assertEqual([call.args for call in plot.plot.call_args_list], [(points, [.25, .75]), (points, [.25, .625])])
        self.assertEqual(plot.fill_between.call_args.args, (points, [.125, .375], [.375, .875]))


class AuditTest(unittest.TestCase):
    def test_packed_member_with_wrong_hash_is_rejected(self):
        payload = b'{"measurement": 7}\n'
        bundle = BytesIO()
        with tarfile.open(fileobj=bundle, mode='w') as archive:
            member = tarfile.TarInfo('batch/cell/rows.jsonl')
            member.size = len(payload)
            archive.addfile(member, BytesIO(payload))
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / 'reference').mkdir()
            subprocess.run(['zstd', '-q', '-o', str(folder / 'reference/batch.tar.zst')],
                           input=bundle.getvalue(), check=True)
            source = dict(path='reference/batch/cell/rows.jsonl', sha256=sha256(payload).hexdigest())
            self.assertEqual(list(inputs.archived_payloads({'cell': source}, folder)), [('cell', payload)])
            wrong = dict(source, sha256=sha256(payload + b'changed').hexdigest())
            with self.assertRaisesRegex(ValueError, 'changed archive member: batch/cell/rows.jsonl'):
                list(inputs.archived_payloads({'cell': wrong}, folder))

    def test_fixed_and_s1_reference_pairs_stop_at_seed_46(self):
        task, point = 'maze4', 1000
        cells = [(task, arm, seed) for arm in (HALF, S1, PHASE_8) for seed in (46, 47)]
        universe = ['registered pair']

        def payloads(_paths, _sources, costs, _roots):
            for key in cells:
                _, arm, seed = key
                test = dict(evaluation_pairs=1, success=.5, mean_success_steps=2, starts=[f'{arm}:{seed}'])
                row = dict(task=task, agent=inputs.RANDOM if arm == HALF else arm, seed=seed, cap=5,
                           nominal_step=point, evaluation_blocks=dict(test=test, validation={'success': .6}),
                           test_caps={'extended': {'cap': 100, 'success': .7, 'mean_steps': 10}})
                costs[key] = {}
                yield key, None, json.dumps(row).encode()

        with patch.multiple(inputs, CONFIGS={task: {'targets': [point], 'cap': 5}},
                            PAIR_PLAN={'test_pair_universe_sha256': {task: sha256(json.dumps(universe).encode()).hexdigest()}},
                            measured_runs=lambda *_: ({}, {}), pilot_identity=lambda *_: [],
                            geometry=lambda _: {task: {'pairs': 1, 'truth': {}}}, references=lambda _: {},
                            measurement_payloads=payloads, pair_universe=Mock(return_value=universe)), \
                patch.object(inputs.pm, 'attach', side_effect=lambda starts, _: starts), \
                patch.object(inputs.pm, 'distance_sums', side_effect=lambda starts: starts):
            scores, distances, *_ = inputs.measurements(None, None, None, None, None, None)
        self.assertEqual(set(distances), {(*key, point) for key in cells if key[1] == PHASE_8 or key[2] == 46})
        self.assertEqual(set(scores), {(grid, *key, point) for grid in results.GRIDS for key in cells})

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
