from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import pilot
from grid_identity import fields
from study import ADAPTIVE, BLOCKS, RANDOM, REPO, S1, compare_identity, identity_projection, registration, validate_run

BINARY = REPO / 'target/release/acs2-measure'


@unittest.skipUnless(BINARY.is_file(), 'requires the release measurement executable')
class MeasurementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.configs, cls.preset = registration()

    def measure(self, task, arm, targets, share=None):
        run = dict(task=task, seed=42, arm=arm, targets=targets)
        if share is not None:
            run['lambda_constant'] = share
        with tempfile.TemporaryDirectory() as temporary, patch.object(pilot, 'BINARY', BINARY):
            out = Path(temporary) / 'rows.jsonl'
            result = subprocess.run(pilot.command(run, self.configs[task], out), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
        return rows, run

    def test_constant_half_and_quarter_reproduce_archive_fingerprints_and_pairs(self):
        for task, share, caps, expected in (
                ('maze4', 0.5, False, 'b5a9b02bb4673c749793ceeef6fbd56427eccb704ebe7c16135d9120cb4166e8'),
                ('littman57_alcs', 0.25, True, '0fff20aa5642f765dd0d723975050a9edf5577fcb6403f5dcc7b770da35717de')):
            with self.subTest(task=task):
                rows, run = self.measure(task, RANDOM, [1000], share)
                for row in rows:
                    row['source_state'] = 'clean'
                    self.assertGreater(row['greedy_probe']['episodes'], 0)
                    self.assertTrue(row['evaluation_blocks']['test']['starts'])
                (row,) = validate_run(rows, run, self.configs[task], self.preset, rows[0]['commit'], None)
                registered = fields(identity_projection(row, caps), BLOCKS)
                content = json.dumps(registered, sort_keys=True, separators=(',', ':')).encode()
                self.assertEqual(sha256(content).hexdigest(), expected)

    def test_constant_zero_reproduces_s_plus_one_with_pairs_at_both_caps(self):
        targets = [101, 421, 803]
        actual, run = self.measure('maze4', RANDOM, targets, 0)
        expected, _ = self.measure('maze4', S1, targets)
        self.assertTrue(all(row['greedy_probe']['episodes'] for row in actual))
        self.assertTrue(any(row['greedy_probe']['s'] > 0 for row in actual))
        self.assertEqual(compare_identity(actual, expected, run)['rows'], len(targets))

    def test_rejects_a_total_row_claiming_a_later_boundary(self):
        rows, run = self.measure('maze4', ADAPTIVE, [1000, 1300])
        for row in rows:
            row['source_state'] = 'clean'
        args = run, self.configs['maze4'], self.preset, rows[0]['commit'], None
        validate_run(rows, *args)
        total = next(row for row in rows if row['evaluation_grid'] == 'total')
        total['greedy_probe']['previous_boundary_total_interactions'] = total['nominal_step']
        with self.assertRaisesRegex(ValueError, 'equal-total boundary'):
            validate_run(rows, *args)
