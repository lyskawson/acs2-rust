import unittest

from paired_analysis import comparisons, describe, estimate, ratio


class PairedAnalysisTests(unittest.TestCase):
    def series(self, censored):
        return [dict(seed=100+i, trials=t if i in censored else t+200, W=None if i in censored else t)
                for i,t in enumerate([20,22,25,29,30,40,44,55,60,71])]

    def test_censoring_before_between_and_after_middle_events(self):
        for positions in ([],[9],[0],[4],[5],[1,3,7],range(10)):
            estimate_ = estimate(self.series(positions)[::-1], 'W')
            self.assertEqual(estimate_['median'], 35)
            self.assertEqual(estimate_['events'], 10-len(positions))
            self.assertEqual(estimate_['relation'], '>=' if any(i<=5 for i in positions) else '=')
        tied = self.series([6])
        tied[6]['trials'] = 40
        self.assertEqual(estimate(tied,'W')['relation'], '>=')
        bad = self.series([])
        bad[0]['seed'] = 101
        with self.assertRaises(ValueError):
            estimate(bad,'W')

    def test_ratio_directions_and_unidentified_double_censoring(self):
        bound = dict(median=72, relation='>=')
        exact = dict(median=8, relation='=')
        self.assertEqual(ratio(bound,exact), ('>=',9))
        self.assertEqual(ratio(exact,bound), ('<=',1/9))
        self.assertEqual(ratio(bound,dict(median=12,relation='>=')), ('unidentified',None))
        rows = [dict(encoding=enc,arm=arm,seed=seed,trials=90,W=t,T99=t+1,TK=t+2)
                for enc in ('outcome','flip') for arm,t in [('plain',80),('choice',25),('full',10)]
                for seed in range(100,110)]
        results = list(comparisons(rows))
        self.assertEqual(len(results),18)
        self.assertEqual(results[1]['plain_over_arm'],8)
        self.assertEqual(results[2]['arm_over_plain'],25/80)
        with self.assertRaises(ValueError):
            list(comparisons(rows[1:]))

    def test_isolated_points_final_sample_and_changes_use_last_grid(self):
        points = [dict(trial=i*50000,knowledge=.04 if i in (3,5,6,1007) else 0,
                       E=2000-i,accuracy=i/2000,rules=i) for i in range(1,1008)]
        r = dict(part='paired',k=264,encoding='flip',arm='plain',seed=105,begin=0,W=None,
                 last_grid=50350000,trials=50390000)
        out, samples, isolated = describe(r,points)
        self.assertEqual([p['trial'] for p in isolated],[150000])
        self.assertEqual([p['rules'] for p in samples],[1000,1007])
        self.assertEqual(out['trial_10M_ago'],40350000)
        self.assertEqual(out['start_status'],'no start within 50390000 trials')
        self.assertEqual(out['E_change_10M'],-200)
        self.assertTrue(out['knowledge_rose'] and out['accuracy_rose'])
        self.assertFalse(out['E_rose'])
        with self.assertRaises(ValueError):
            describe(r,points[1:])
        r.update(last_grid=50000000,trials=50000000)
        self.assertEqual(len(describe(r,points[:1000])[1]),1)
