import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paired_grid as grid


class PairedGridTests(unittest.TestCase):
    def setUp(self):
        self.rows = grid.read(grid.HERE/'paired_plain.json')
        self.groups = grid.groups(self.rows)

    def test_exact_paired_design(self):
        for enc, hours, eps in [('outcome', 28, .8), ('flip', 20, 1.)]:
            g = self.groups[enc]
            self.assertEqual(g['minutes'], hours*60+50)
            self.assertEqual([r['seed'] for r in g['rows']], list(range(100, 110)))
            for r in g['rows']:
                self.assertEqual((r['encoding'], r['epsilon'], r['beta'], r['u']), (enc, eps, .05, 13))
                self.assertEqual((r['grid'], r['late_grid'], r['cpu_cap'], r['max_trials']),
                                 (50000, 50000, hours*3600, 3000000000))
                self.assertFalse(r['places'] or r['quota'] or r['shuffled'] or 'input' in r)
        for bad in (self.rows[:-1], self.rows[:-1]+[self.rows[0]], [dict(self.rows[0], u=14)]+self.rows[1:]):
            with self.assertRaises(ValueError):
                grid.groups(bad)

    def test_both_budgets_include_allocations(self):
        self.assertEqual(grid.reservation(858940, self.groups), 1788000)
        with self.assertRaises(ValueError):
            grid.reservation(740*3600-1788000+1, self.groups)
        self.groups['flip']['minutes'] += 21
        with self.assertRaises(ValueError):
            grid.reservation(0, self.groups)

    def test_node_binds_task_to_one_seed_and_stops_on_mismatch(self):
        env = dict(SLURM_ARRAY_TASK_ID='7', SLURM_CPUS_PER_TASK='1', SLURM_ARRAY_TASK_COUNT='10',
                   SLURM_JOB_PARTITION='lem-cpu-normal', SLURM_JOB_ID='42', SLURMD_NODENAME='local')
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, env), patch.object(grid, 'DEST', Path(tmp)):
            (grid.DEST/'runs').mkdir()
            p = dict(groups=self.groups)
            grid.atomic_json(grid.DEST/'plan.json', p)
            digest = grid.sha(grid.DEST/'plan.json')
            with patch.object(grid, 'plan', return_value=p), patch.object(grid, 'measured') as measure, patch.object(grid, 'check_run'):
                grid.node('flip', digest)
                r = self.rows[17]
                measure.assert_called_once_with(grid.DEST/'runs'/grid.key(r), r)
                os.environ['SLURM_CPUS_PER_TASK'] = '2'
                with self.assertRaises(ValueError):
                    grid.node('outcome', digest)
                self.assertTrue((grid.DEST/'STOP').exists())
                measure.assert_called_once()
