from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from check_registered_outputs import verify_outputs
from finalize import csv_file
from registered_results import CAPS, CONTRASTS, SUCCESS_MEASURES
from study import ARMS, FULL, NEW, S1, atomic_json


class OutputCheck(unittest.TestCase):
    def test_registered_comparison_scope_and_byte_for_byte_check(self):
        plan = dict(arms=list(NEW), references={FULL: {}, S1: {}},
                    pilot=dict(full_arm_seeds=list(range(42, 47))))
        configs = {'maze4': dict(targets=[1000, 10000])}
        with tempfile.TemporaryDirectory() as work, patch(
                'check_registered_outputs.registration', return_value=(plan, configs, {})):
            result = Path(work) / 'results'
            result.mkdir()
            atomic_json(result / 'verification.json', dict(
                decomposition=dict(cells=40, absolute_tolerance=1e-12, maximum_absolute_difference=1e-16),
                grid_runs=1064, pilot_identity_cells=5,
            ))
            csv_file(result / 'comparisons.csv', [
                dict(task='maze4', test_cap=cap, contrast=number, measure=measure, n=20)
                for cap in CAPS for number, _, _ in (CONTRASTS if cap == 'registered' else CONTRASTS[2:3])
                for measure in SUCCESS_MEASURES
            ])
            csv_file(result / 'dose.csv', [
                dict(task='maze4', arm=arm, nominal_step=point, assessed=(point >= 10000 and arm in NEW))
                for arm in ARMS for point in (1000, 10000)
            ])
            for name in ('arm-success', 'curves-registered', 'curves-extended', 'knowledge', 'paired-differences',
                         'grouped', 'labels', 'speed', 'time_view', 'distance_view', 'run-costs', 'costs-by-maze',
                         'learning-steps-and-population', 'routes-and-alp'):
                csv_file(result / f'{name}.csv', [dict(value=1)])
            for name in ('goal-reach-and-write-distances', 'pilot-identity'):
                atomic_json(result / f'{name}.json', [])
            (result / 'figures').mkdir()
            for group in ('no_aliasing', 'aliasing'):
                for measure in ('success', 'knowledge'):
                    (result / 'figures' / f'{measure}-{group}.png').write_bytes(b'figure bytes')
            repeat = shutil.copytree(result, Path(work) / 'repeat')
            verify_outputs(result, repeat)
            self.assertTrue((result / 'output-sha256.json').is_file())
            with (repeat / 'comparisons.csv').open('a') as stream:
                stream.write('maze4,extended,1,primary,20\n')
            with self.assertRaisesRegex(ValueError, 'comparison table'):
                verify_outputs(result, repeat)
            shutil.copyfile(result / 'comparisons.csv', repeat / 'comparisons.csv')
            (repeat / 'knowledge.csv').write_text('value\n2\n')
            with self.assertRaisesRegex(ValueError, 'byte for byte'):
                verify_outputs(result, repeat)
