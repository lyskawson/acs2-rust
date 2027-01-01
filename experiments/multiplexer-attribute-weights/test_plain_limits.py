import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from plain_grid import check_run, groups, HERE, read


class PlainLimitsTests(unittest.TestCase):
    def test_grid_is_plain_and_covers_all_seeds_with_cpu_headroom(self):
        rows=read(HERE/'plain_limits.json')
        assignments=groups(rows)
        self.assertEqual(sum(g['minutes']*len(g['tasks']) for g in assignments.values()),8100)
        self.assertEqual([len(g['tasks']) for g in assignments.values()],[4,4,10,5])
        self.assertEqual({(r['u'],r['seed']) for r in rows if 'input' in r},
                         {(u,s) for u in (13,14) for s in (42,43)})
        for r in rows:
            self.assertEqual(r.get('cpu_cap'),dict(P1=57600,P2=28800,P3=9000,P4=None)[r['part']])
            self.assertEqual(r['epsilon'],.8 if r['part']=='P1' else 1.)
        with self.assertRaises(ValueError):
            groups(rows[:-1]+[rows[0]])

    def test_driver_requires_the_first_resumed_point(self):
        r=read(HERE/'plain_limits.json')[0]
        with tempfile.TemporaryDirectory() as tmp, patch('plain_grid.subprocess.run') as validate:
            d=Path(tmp)
            (d/'row.json').write_text(json.dumps(dict(begin=30000000,trials=30100000)))
            for t in (50000,30000000,30100000):
                (d/'panel.jsonl').write_text(json.dumps(dict(trial=t)))
                with self.assertRaisesRegex(ValueError,'resume'):
                    check_run(d,r)
            (d/'panel.jsonl').write_text(json.dumps(dict(trial=30050000)))
            check_run(d,r)
            validate.assert_called_once_with(['zstd','-qt',d/'30100000.ckpt.zst'],check=True)
