from fractions import Fraction
import unittest

from dose import check_dose, realized_tu_share
from study import EPISODE, FULL, VALUES


class DoseCheck(unittest.TestCase):
    def test_share_uses_all_draws_and_subtracts_only_tu_fallbacks(self):
        row = dict(trajectory_utility=dict(diagnostics=dict(
            draw_requests=dict(original=20, hindsight=35, trajectory_utility=45),
            hindsight_fallbacks=7, tu_fallbacks=15,
        )))
        self.assertEqual(realized_tu_share(row), Fraction(30, 100))

    def test_threshold_uses_the_maze_point_seed_mean_with_inclusive_start(self):
        seeds = range(42, 62)
        configs = {
            'maze4': dict(group='no_aliasing', targets=[3000, 10000, 30000]),
            'maze5': dict(group='no_aliasing', targets=[10000]),
        }
        shares = {(task, arm, seed, point): Fraction(30, 100)
                  for task, cfg in configs.items() for arm in (FULL, VALUES, EPISODE)
                  for point in cfg['targets'] for seed in seeds}
        for seed in seeds:
            shares['maze4', VALUES, seed, 3000] = Fraction(40, 100)
            shares['maze4', VALUES, seed, 10000] = Fraction(33, 100)
            shares['maze4', EPISODE, seed, 10000] = Fraction(269, 1000)
        shares['maze4', VALUES, 42, 10000] += Fraction(2, 100)
        shares['maze5', EPISODE, 42, 10000] -= Fraction(10, 100)
        rows, confounded = check_dose(shares, configs, seeds)
        self.assertEqual(confounded, {('maze4', VALUES): [(10000, 0.031)],
                                      ('maze4', EPISODE): [(10000, -0.031)]})
        keyed = {(row['task'], row['arm'], row['nominal_step']): row for row in rows}
        self.assertFalse(keyed['maze4', VALUES, 3000]['assessed'])
        self.assertTrue(keyed['maze4', VALUES, 10000]['assessed'])
        self.assertEqual(keyed['maze5', EPISODE, 10000]['difference_from_full'], -0.005)
        shares['maze4', VALUES, 42, 10000] -= Fraction(2, 100)
        self.assertNotIn(('maze4', VALUES), check_dose(shares, configs, seeds)[1])
        del shares['maze4', EPISODE, 48, 10000]
        with self.assertRaises(KeyError):
            check_dose(shares, configs, seeds)
