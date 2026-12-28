from collections import Counter
import math
from pathlib import Path
from statistics import mean, stdev
import unittest
from unittest.mock import patch

import registered_results as result

A, S, H, Q, BASE = result.ADAPTIVE, result.SCHEDULED, result.HALF, result.QUARTER, result.S1
T19, T4 = 2.093024054408263, 2.7764451051977987
NO, ALIAS = 'no_aliasing', 'aliasing'


class RegisteredResultsTests(unittest.TestCase):
    def configs(self, rows):
        patcher = patch.multiple(result, CONFIGS={task: dict(group=group, targets=points, cap=9)
                                                  for task, group, points in rows},
                                 NAMES={task: task for task, _, _ in rows})
        patcher.start()
        self.addCleanup(patcher.stop)

    def interval_matches(self, row, values, critical):
        center = mean(values)
        error = stdev(values) / math.sqrt(len(values))
        self.assertGreater(error, 0)
        self.assertEqual(row['n'], len(values))
        for field, expected in [('mean', center), ('se', error), ('ci_low', center-critical*error),
                                ('ci_high', center+critical*error)]:
            self.assertAlmostEqual(row[field], expected, places=14)

    def maze_success_tables(self, final, floor):
        points = [1000, 3000]
        self.configs([('maze', NO, points)])
        scores = {}
        for index, (arm, final_mean) in enumerate(final.items(), 1):
            for seed in result.SEEDS:
                noise = (.001 if seed % 2 else -.001) * index
                for point, center in zip(points, (.12 + index * .01, final_mean)):
                    scores['maze', arm, seed, point] = dict(
                        registered=center + noise, registered_steps=4,
                        extended=center + noise, extended_steps=8)
        refs = {'maze': dict(registered=floor, extended=floor, shortest=3)}
        return result.success_tables(scores, refs, {'maze': False})

    def test_one_arm_above_the_floor_keeps_maze_in_comparisons(self):
        tables = self.maze_success_tables({A: .45, S: .10, H: .15, BASE: .16}, floor=.25)
        finalists = [row for row in tables['arm-success']
                     if row['test_cap'] == 'registered' and row['measure'] == 'final']
        self.assertEqual(len(finalists), 4)
        self.assertEqual([row['arm'] for row in finalists if row['ci_low'] > .25], [A])

        comparisons = [row for row in tables['comparisons'] if row['test_cap'] == 'registered']
        self.assertEqual(len(comparisons), 8)
        self.assertTrue(all(not row['floor'] and row['counted'] for row in comparisons))

    def test_final_means_between_point_95_and_point_99_do_not_trigger_ceiling(self):
        tables = self.maze_success_tables({A: .98, S: .97, H: .995, BASE: .93}, floor=.01)
        finals = [row for row in tables['comparisons'] if row['contrast'] == 2 and row['measure'] == 'final']
        self.assertCountEqual([row['test_cap'] for row in finals], ['registered', 'extended'])
        for row in finals:
            with self.subTest(cap=row['test_cap']):
                self.assertFalse(row['ceiling'])
                self.assertTrue(row['counted'])
                self.interval_matches(row, [.01 + (.001 if seed % 2 == 0 else -.001)
                                            for seed in result.SEEDS], T19)

    def test_floor_ease_ceiling_verdicts_at_both_caps(self):
        tasks = ['floor', 'easy', 'ceiling', 'positive', 'negative']
        self.configs([(t, NO, [1000, 3000]) for t in tasks] + [('alias', ALIAS, [1000, 3000])])
        scores = {}
        for task in result.CONFIGS:
            fixed = Q if task == 'alias' else H
            for arm in (A, S, fixed, BASE):
                for seed in result.SEEDS:
                    noise = .01 if seed % 2 else -.01
                    for point in (1000, 3000):
                        base = .25 if point == 1000 else .45
                        treatment = (.10 + noise) if point == 1000 else (.20 + 2*noise)
                        if task == 'floor':
                            base, treatment = .05, .01 + noise/2
                        if task == 'ceiling' and point == 3000:
                            base, treatment = .995, noise/10
                        if task == 'negative':
                            treatment = -treatment
                        effect = treatment if arm == A else 0
                        scores[task, arm, seed, point] = dict(registered=base+effect, registered_steps=4,
                                                              extended=base+effect, extended_steps=8)
        refs = {t: dict(registered=.1 if t=='floor' else .01, extended=.8 if t=='alias' else .01,
                        shortest=3) for t in result.CONFIGS}
        data = result.success_tables(scores, refs, {t:t=='easy' for t in refs})
        pairs = {(r['task'],r['test_cap'],r['contrast'],r['measure']):r for r in data['comparisons']}
        row = lambda task, measure, cap='registered', contrast=1: pairs[task,cap,contrast,measure]
        self.assertTrue(row('floor','primary')['floor'])
        self.assertFalse(row('floor','primary')['counted'])
        self.assertFalse(row('floor','final')['counted'])
        self.assertTrue(row('easy','final')['too_easy'])
        self.assertFalse(row('easy','primary')['counted'])
        self.assertTrue(row('easy','final')['counted'])
        self.assertTrue(row('ceiling','final')['ceiling'])
        self.assertFalse(row('ceiling','final')['counted'])
        self.assertTrue(row('ceiling','primary')['counted'])
        self.interval_matches(row('positive','primary'), [.15 + (.015 if s%2 else -.015) for s in result.SEEDS], T19)
        self.interval_matches(row('positive','final'), [.20 + (.02 if s%2 else -.02) for s in result.SEEDS], T19)
        g = next(r for r in data['grouped'] if (r['group'],r['test_cap'],r['contrast'],r['measure']) ==
                 (NO,'registered',2,'primary'))
        self.assertEqual((g['n'],g['A_plus'],g['A_minus'],g['verdict']), (3,2,1,'mixed'))
        secondary = {(r['task'],r['contrast']) for r in data['comparisons'] if r['test_cap']=='extended'}
        self.assertEqual(secondary, {(t,2) for t in refs} | {('alias',1)})
        self.assertTrue(row('alias','primary','extended')['floor'])
        self.assertFalse(row('alias','primary','extended')['counted'])
        g = next(r for r in data['grouped'] if (r['group'],r['test_cap'],r['contrast'],r['measure']) ==
                 (ALIAS,'extended',1,'primary'))
        self.assertEqual((g['n'],g['verdict']), (0,'not assessed'))
        self.assertEqual(result.verdict(2,0,3),'improves')
        self.assertEqual(result.verdict(0,2,3),'worsens')
        self.assertEqual(result.verdict(1,0,3),'no clear effect')

    def test_t_predictions_use_nominal_draw_means_with_equal_seed_weights(self):
        points = [1000, 3000, 30000, 100000, 300000]
        self.configs([('one', NO, points), ('two', NO, points), ('alias', ALIAS, points)])
        design = {
            'one': [(.30,.09),(.30,-.09),(.30,-.09),(.30,.09),(.30,0)],
            'two': [(.30,0),(.46,.20),(.46,-.20),(.30,-.09),(.70,.09)],
            'alias': [(.43,-.09),(.21,-.09),(.30,.09),(.30,.09),(.30,.09)],
        }
        scores, shares = {}, []
        for task, values in design.items():
            for point, (center, effect) in zip(points, values):
                for seed in result.SEEDS:
                    fixed = Q if task == 'alias' else H
                    scores[task, fixed, seed, point] = {'registered':.5}
                    scores[task, A, seed, point] = {'registered':.5+effect+(.02 if seed%2 else -.02)}
                    high = seed == 61
                    shares.append(dict(task=task, seed=seed, nominal_step=point, arm=A, **{
                        'share.nominal_interval.mean_lambda': center + (.19 if high else -.01),
                        'share.nominal_interval.draws': 9000 if high else 1,
                        'share.since_previous.mean_lambda': .5}))
        out = {(r['task'],r['prediction'],r['nominal_step']):r for r in result.predictions_t(scores,shares)}
        expected = {
            ('one','T1',1000):'supported', ('one','T1',3000):'contradicted',
            ('two','T1',1000):'inconclusive', ('two','T1',3000):None,
            ('one','T2',30000):'supported', ('one','T2',100000):'contradicted',
            ('one','T2',300000):'inconclusive', ('two','T2',30000):None,
            ('two','T2',300000):'supported', ('alias','T1',1000):'supported',
        }
        for key, verdict in expected.items():
            with self.subTest(key=key):
                row=out[key]
                self.assertEqual(row['verdict'], verdict)
                self.assertEqual(row['entered'], verdict is not None)
        self.assertNotIn(('alias','T2',30000),out)
        self.assertAlmostEqual(out['one','T1',1000]['delta_lambda'],-.20)
        self.assertEqual(out['one','T1',1000]['expected_sign'],1)
        self.assertEqual(out['one','T2',30000]['expected_sign'],-1)
        self.assertEqual(out['alias','T1',1000]['expected_sign'],-1)

    def test_distance_prediction_weights_reverse_and_five_of_nine_threshold(self):
        self.configs([(str(i), NO, [30000,100000]) for i in range(9)])
        bins = []
        for task in result.CONFIGS:
            for seed in result.SEEDS:
                much, little = (9,1) if int(task)<5 else (1,9)
                entries = [('trajectory_utility',False,1,little,99),
                           ('trajectory_utility',False,7+seed%2,much,1),
                           ('trajectory_utility',True,4,10,10),
                           ('hindsight',True,3,10,20)]
                for route,reached,distance,draws,writes in entries:
                    bins.append(dict(task=task,group=NO,arm=A,seed=seed,nominal_step=100000,
                                     route=route,reached=reached,distance=distance,draws=draws,writes=writes))
                bins.append(dict(bins[-1],nominal_step=30000,distance=99))
        _, out = result.prediction_d(bins)
        draws = {(r['task'],r['reference']):r for r in out if r['weight']=='draws'}
        writes = {(r['task'],r['reference']):r for r in out if r['weight']=='writes'}
        values = [(.1+.9*(7+s%2))-4 for s in result.SEEDS]
        self.interval_matches(draws['0','tu_reached'],values,T19)
        self.assertGreater(draws['0','tu_reached']['ci_low'],0)
        self.assertLess(writes['0','tu_reached']['ci_high'],0)
        self.assertIsNone(writes['0','tu_reached']['maze_verdict'])
        counts=Counter(draws[task,'hindsight']['maze_verdict'] for task in result.CONFIGS)
        self.assertEqual(counts,{'supported':5,'contradicted':4})
        self.assertTrue(result.distance_prediction_supported(counts))
        self.assertFalse(result.distance_prediction_supported({'supported':4,'contradicted':5}))

    def test_t_predictions_exclude_share_differences_between_point_05_and_point_1(self):
        design = {1000: (.43, .12), 3000: (.38, .08), 30000: (.57, .15),
                  100000: (.62, .06), 300000: (.48, .02)}
        self.configs([('maze', NO, list(design))])
        scores, shares = {}, []
        for point, (center, effect) in design.items():
            for seed in result.SEEDS:
                noise = .005 if seed % 2 else -.005
                shares.append(dict(task='maze', seed=seed, nominal_step=point, arm=A,
                                   **{'share.nominal_interval.mean_lambda': center + noise}))
                scores['maze', H, seed, point] = {'registered': .5}
                scores['maze', A, seed, point] = {'registered': .5 + effect + noise}
        rows = {(row['prediction'], row['nominal_step']): row for row in result.predictions_t(scores, shares)}
        for name, point, delta in [('T1', 1000, -.07), ('T2', 30000, .07)]:
            with self.subTest(prediction=name):
                row = rows[name, point]
                self.assertAlmostEqual(row['delta_lambda'], delta)
                self.assertFalse(row['entered'])
                self.assertIsNone(row['verdict'])
        self.assertEqual(rows['T1', 3000]['verdict'], 'supported')
        self.assertEqual(rows['T2', 100000]['verdict'], 'supported')

    def test_distance_prediction_needs_support_against_both_references(self):
        self.configs([('maze', NO, [30000, 100000])])
        bins = []
        for seed in result.SEEDS:
            at_checkpoint = [('trajectory_utility', False, 4 if seed % 2 else 6),
                             ('trajectory_utility', True, 3), ('hindsight', True, 5)]
            for route, reached, distance in at_checkpoint:
                bins.append(dict(task='maze', group=NO, arm=A, seed=seed, nominal_step=100000,
                                 route=route, reached=reached, distance=distance, draws=10, writes=20))
            bins.append(dict(bins[-1], nominal_step=30000, distance=8))
        _, outcomes = result.prediction_d(bins)
        draws = {row['reference']: row for row in outcomes if row['weight'] == 'draws'}
        self.assertEqual(set(draws), {'tu_reached', 'hindsight'})
        self.interval_matches(draws['tu_reached'], [1 if seed % 2 else 3 for seed in result.SEEDS], T19)
        self.interval_matches(draws['hindsight'], [-1 if seed % 2 else 1 for seed in result.SEEDS], T19)
        self.assertGreater(draws['tu_reached']['ci_low'], 0)
        self.assertLess(draws['hindsight']['ci_low'], 0)
        self.assertGreater(draws['hindsight']['ci_high'], 0)
        self.assertEqual([row['maze_verdict'] for row in draws.values()], ['inconclusive'] * 2)

    def test_time_view_averages_paired_seed_differences_before_interval(self):
        self.configs([('one',NO,[1000,3000]),('two',NO,[1000])])
        scores = {}
        for task, cfg in result.CONFIGS.items():
            for point in cfg['targets']:
                for seed in result.SEEDS:
                    swing = -.16 if seed%2 else .16
                    effect = (.14+swing) if task=='one' else (-.06-swing/2)
                    if point==3000:
                        effect = -.20+swing/2
                    for arm in (A,S,H,BASE):
                        scores[task,arm,seed,point] = {'registered':.5+(effect if arm==A else 0)}
        rows = {r['nominal_step']:r for r in result.time_view(scores) if r['contrast']==2}
        self.assertEqual([rows[p]['mazes'] for p in (1000,3000)],[2,1])
        self.interval_matches(rows[1000],[.04+(-.04 if s%2 else .04) for s in result.SEEDS],T19)
        self.interval_matches(rows[3000],[-.20+(-.08 if s%2 else .08) for s in result.SEEDS],T19)

    def test_distance_view_uses_unequal_pair_counts_and_prescribed_paired_seeds(self):
        self.configs([('one',NO,[1000,3000]),('two',NO,[1000])])
        distances = {}
        for task,cfg in result.CONFIGS.items():
            for point in cfg['targets']:
                for arm in (A,S,H,BASE):
                    for seed in (result.SEEDS if arm in (A,S) else result.SEEDS[:5]):
                        n = 20 if task=='one' else 40
                        base = 5 if task=='one' else 8
                        gain = seed%3+1 if task=='one' else seed%2
                        if point==3000:
                            gain += 3
                        success = base+gain if arm==A else base+(2 if arm==H else 0)
                        distances[task,arm,seed,point] = {2:dict(pairs=n,eligible=n-1,successes=success,
                            optimal=success-1,error=-2*success,absolute_error=2*success,
                            fallbacks=1,overestimated=0)}
        rows = {(r['contrast'],r['nominal_step'],r['measure']):r for r in result.distance_view(distances)
                if r['distance_bin']=='1-2'}
        gains = [seed%3+1+seed%2 for seed in result.SEEDS]
        self.interval_matches(rows[2,1000,'success'],[g/60 for g in gains],T19)
        self.interval_matches(rows[2,1000,'F'],[g/58 for g in gains],T19)
        self.interval_matches(rows[2,3000,'success'],[(seed%3+4)/20 for seed in result.SEEDS],T19)
        self.interval_matches(rows[1,1000,'success'],[(g-4)/60 for g in gains[:5]],T4)
        self.interval_matches(rows[4,1000,'value_error'],[-2*g/60 for g in gains[:5]],T4)
        self.assertEqual(rows[1,1000,'success']['registered_seed_count'],5)
        self.assertEqual(rows[2,1000,'success']['registered_seed_count'],20)

    def test_carry_uses_validation_checkpoints_and_ties_in_registered_order(self):
        self.configs([('one',NO,[1000,3000]),('two',NO,[1000]),('alias',ALIAS,[1000,3000])])
        scores = {}
        for task, cfg in result.CONFIGS.items():
            for arm in (A,S,result.FIXED[cfg['group']]):
                for seed in result.SEEDS:
                    for point in cfg['targets']:
                        center = {'one':.68,'two':.52,'alias':.6}[task]
                        bonus = {A:.7e-12,S:.6e-12}.get(arm,0) if task!='alias' else (
                            .5e-12 if arm==A else (-.1 if arm==Q else 0))
                        offset = (.1 if point==1000 else -.1) if len(cfg['targets'])==2 else 0
                        scores[task,arm,seed,point] = {'validation':center+bonus+offset+(.01 if seed%2 else -.01),
                                                     'registered':.99 if arm==A else .02}
        chosen, cells = result.carried(scores)
        self.assertEqual(chosen[NO]['carried'],H)
        self.assertEqual(chosen[ALIAS]['carried'],S)
        self.assertAlmostEqual(chosen[NO]['means'][H],.6)
        self.assertEqual(len(cells),180)
        for seed in result.SEEDS:
            scores['one',A,seed,1000]['validation'] += .10
        chosen, _ = result.carried(scores)
        self.assertEqual(chosen[NO]['carried'],A)
        self.assertAlmostEqual(chosen[NO]['means'][A],.625)

    def test_archive_path_relocates_exact_reference_without_changing_provenance(self):
        original = 'old/root/trajectory-utility-proportions/grid/attempts/run/rows.jsonl'
        archives = Path('relocated')
        path = result.reference_path(original, archives)
        self.assertEqual(path, archives/'trajectory-utility-proportions/grid/attempts/run/rows.jsonl')
        container, member = result.archive_member(path, archives)
        self.assertEqual(container, archives/'trajectory-utility-proportions/grid.tar.zst')
        self.assertEqual(member,'grid/attempts/run/rows.jsonl')


if __name__ == '__main__':
    unittest.main()
