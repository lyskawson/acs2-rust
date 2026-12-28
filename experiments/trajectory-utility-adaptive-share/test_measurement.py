from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import pilot
from study import (ADAPTIVE, BLOCKS, RANDOM, REPO, S1, SCHEDULED, STUDY, compare_identity,
                   identity_projection, registration, validate_row)
from grid_identity import fields

BINARY = REPO / 'target/release/acs2-measure'
ARCHIVED = {
    'maze4': (False, 'b5a9b02bb4673c749793ceeef6fbd56427eccb704ebe7c16135d9120cb4166e8'),
    'littman57_alcs': (True, '0fff20aa5642f765dd0d723975050a9edf5577fcb6403f5dcc7b770da35717de'),
}


@unittest.skipUnless(BINARY.is_file(), 'requires the release measurement executable')
class MeasurementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.configs, cls.preset = registration()

    def run_rows(self, task, arm, points, *, share=None, schedule=None):
        run = dict(task=task, seed=42, arm=arm, targets=points)
        if share is not None:
            run['lambda_constant'] = share
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / 'rows.jsonl'
            with patch.object(pilot, 'BINARY', BINARY), patch.object(pilot, 'SCHEDULE', Path(temporary) / 'schedule.json'):
                if schedule is not None:
                    pilot.SCHEDULE.write_text(json.dumps(schedule))
                subprocess.run(pilot.command(run, self.configs[task], out), check=True, capture_output=True)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
        return rows, run

    def test_constant_half_and_quarter_reproduce_archive_fingerprints_and_pairs(self):
        for task, (caps, expected) in ARCHIVED.items():
            with self.subTest(task=task):
                share = self.plan['pilot']['identity'][task]['share']
                (row,), _ = self.run_rows(task, RANDOM, [1000], share=share)
                self.assertTrue(row['evaluation_blocks']['test']['starts'])
                registered = fields(identity_projection(row, caps), BLOCKS)
                content = json.dumps(registered, sort_keys=True, separators=(',', ':')).encode()
                self.assertEqual(sha256(content).hexdigest(), expected)

    def test_constant_zero_reproduces_s_plus_one_with_pairs_at_both_caps(self):
        points = [101, 421, 803]
        actual, run = self.run_rows('maze4', RANDOM, points, share=0)
        expected, _ = self.run_rows('maze4', S1, points)
        self.assertEqual(compare_identity(actual, expected, run)['rows'], len(points))

    def test_variable_share_cli_and_registered_diagnostics(self):
        task = 'maze4'
        points = [101, 421, 803]
        schedule = dict(study=STUDY, mazes={task: dict(checkpoints=points, **{'lambda': [0.17, 0.43, 0.83]})})
        for arm in (ADAPTIVE, SCHEDULED):
            rows, run = self.run_rows(task, arm, points, schedule=schedule if arm == SCHEDULED else None)
            for row, point in zip(rows, points, strict=True):
                row['source_state'] = 'clean'
                validate_row(row, run, self.configs[task], self.preset, row['commit'], point, schedule)
            self.assertTrue(all(row['trajectory_utility']['share']['since_previous_checkpoint']['draws'] > 0 for row in rows))
            if arm == SCHEDULED:
                for row, expected in zip(rows, (0.17, 0.43, 0.83), strict=True):
                    self.assertAlmostEqual(row['trajectory_utility']['share']['nominal_interval']['mean_lambda'], expected)
                self.assertTrue(any(row['trajectory_utility']['share']['since_previous_checkpoint']['mean_lambda']
                                    != row['trajectory_utility']['share']['nominal_interval']['mean_lambda'] for row in rows))

    def test_scheduled_replay_routes_follow_the_share_of_each_batch(self):
        task = 'maze4'
        points = [2000, 5000, 9000]
        lambdas = [0.19, 0.5, 0.81]
        schedule = dict(study=STUDY, mazes={task: {'checkpoints': points, 'lambda': lambdas}})
        rows, _ = self.run_rows(task, SCHEDULED, points, schedule=schedule)
        routes = ('original', 'hindsight', 'trajectory_utility')
        previous = dict.fromkeys(routes, 0)
        for row, nominal in zip(rows, lambdas, strict=True):
            info = row['trajectory_utility']
            requested = info['diagnostics']['draw_requests']
            interval = [requested[route] - previous[route] for route in routes]
            previous = requested
            mean = info['share']['since_previous_checkpoint']['mean_lambda']
            self.assertAlmostEqual(mean, nominal, delta=0.002)
            self.assertGreaterEqual(sum(interval), 5900)
            for count, expected in zip(interval, (1/3, (1-mean)*2/3, mean*2/3), strict=True):
                self.assertAlmostEqual(count/sum(interval), expected, delta=0.025)

    def test_validate_row_rejects_unreconciled_write_distance_draws_and_writes(self):
        task = 'maze4'
        (row,), run = self.run_rows(task, ADAPTIVE, [1000])
        row['source_state'] = 'clean'
        args = (run, self.configs[task], self.preset, row['commit'], 1000, None)
        validate_row(row, *args)
        for field in ('draws', 'writes'):
            with self.subTest(field=field):
                tampered = json.loads(json.dumps(row))
                bin = next(b for b in tampered['goal_reach']['write_distances'] if b['writes'] > 0)
                bin[field] += 1
                with self.assertRaisesRegex(ValueError, 'write-distance bins do not reconcile'):
                    validate_row(tampered, *args)
