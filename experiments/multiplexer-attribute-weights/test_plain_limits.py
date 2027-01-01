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

    def test_event_straddles_resume_and_window_is_aligned_to_last_observation(self):
        from plain_analysis import joined, windows, endpoints
        points=[dict(trial=i*50000,knowledge=.01 if i>=600 else i/100000,E=i,accuracy=.5)
                for i in range(1,604)]
        result=joined(points[:600],points[600:])
        self.assertEqual(endpoints(result)['W'],30000000)
        self.assertEqual(windows(result)['E_last_5M'],553.5)
        self.assertEqual(windows(result)['E_previous_5M'],453.5)
        self.assertEqual(windows(result)['E_10M_ago'],403)
        self.assertEqual(windows(result)['knowledge_10M_ago'],.00403)
        self.assertNotIn('E_10M_ago',windows(result[-200:]))
        self.assertEqual(windows(result[-201:])['E_10M_ago'],403)
        with self.assertRaises(ValueError):
            joined(points[:600],points[601:])

    def test_ratios_use_matched_pilot_seeds_and_respect_censoring(self):
        from plain_analysis import compare
        def series(offset,times):
            return [dict(seed=offset+i,TK=t,T99=5+i,trials=t or 100,k=135,arm='x',part='P3')
                    for i,t in enumerate(times)]
        a=series(42,[20,10,None])
        b=series(42,[40,60,30])
        c=series(42,[1,5,4])
        row=compare(a,b,c)
        self.assertEqual(row['TK_new_over_full'],5.)
        self.assertEqual(row['TK_reduction_from_chosen_pct'],50.)
        a[0]['TK']=None
        self.assertIsNone(compare(a,b,c)['TK_new_over_full'])
        with self.assertRaises(ValueError):
            compare(a,b,series(43,[1,5,4]))
