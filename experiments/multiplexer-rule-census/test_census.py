import io
import json
from pathlib import Path
import tempfile
import unittest
import hashlib
from unittest.mock import patch

from analyze import three, events, phases, concordance
from batch import groups, HERE, baseline
from checks import compare
from family import genealogy


class CensusTests(unittest.TestCase):
    def test_registered_grid(self):
        plan = groups(json.loads((HERE/'registration.json').read_text()))
        self.assertEqual(sum(g['hours']*len(g['tasks']) for k,g in plan.items() if k.isnumeric()),272)
        runs=[run for k,g in plan.items() if k.isnumeric() for task in g['tasks'] for run in task]
        self.assertEqual(len({(r['k'],r['encoding'],r['seed']) for r in runs}),44)
        self.assertEqual(sum(bool(r['expected']) for r in runs),15)
        self.assertEqual(sum(r['lineage'] for r in runs),12)
        self.assertEqual(sum(bool(r['snapshots']) for r in runs),10)

    def test_three_in_a_row_and_distinct_grids(self):
        rows=[dict(trial=10*i, E=e, knowledge=0 if i%2==0 else None, accuracy=.99 if i%2==0 else None,
                   peak=[80,14],fifty=19,stats=[{'r':r}]) for i,(e,r) in enumerate(
                   zip([2,2,1.9,2,2.1,2,3],[.2,None,.2,.3,.2,.1,.4]),1)]
        rows[-1]['knowledge']=1.
        rows[-1]['accuracy']=.97
        a=events(rows)
        self.assertEqual([a[x] for x in ('T2','T3','T99','TK','r20')],[40,None,20,70,30])
        self.assertIsNone(three(rows,lambda r:r['accuracy'],.99))

    def test_unequal_intervals_include_event_endpoint(self):
        def row(t,dt,n):
            return dict(trial=t,turnover=dict(trials=dt,counts=[0,0,0,n,0,0,0,n,0,0,0],
                                              applications=[0,n],death_hist=[[],[0,n]]))
        p=list(phases([row(10,10,5),row(30,20,4),row(50,20,1),row(80,30,1)],dict(T2=30,T99=50)))
        self.assertEqual([x['trials'] for x in p],[30,20,30])
        self.assertEqual(p[0]['genetic_rate'],.3)
        self.assertEqual(p[1]['mean'],1.)

    def test_pair_ties_and_censoring(self):
        values=[dict(T2=t,TK=k) for t,k in [(1,3),(1,4),(2,2),(4,5),(5,None)]]
        self.assertEqual(concordance(values,'TK'),dict(other='TK',same=3,reversed=2,tie_T2=1,tie_other=0,tie_both=0,missing=4))

    def test_checksum_and_every_learning_byte(self):
        def write(p,run='trials=1 peak_pop=7',payload='rng 2',wall='0',rss=4):
            text=f'v\ni\nrun {run} peak_rss={rss} wall={wall*16} k=0\n{payload}\n'
            p.write_text(text+'sha256 '+hashlib.sha256(text.encode()).hexdigest()+'\n')
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b'
            write(a)
            write(b,wall='f',rss=800)
            compare(a,b)
            for args in [dict(payload='rng 3'),dict(run='trials=2 peak_pop=7'),dict(run='trials=1 peak_pop=8'),dict(payload='rng 2\nc')]:
                write(b,**args)
                with self.assertRaises(ValueError):
                    compare(a,b)
            write(b)
            b.write_text(b.read_text()+'trailing')
            with self.assertRaises(ValueError):
                compare(a,b)

    def test_siblings_both_parents_edits_and_absorption(self):
        buf=io.StringIO()
        for i in range(1,54):
            birth=(3,1,2,3,1,5) if i==3 else (1,1,0,1,1,3) if i in (4,53) else (1,2,0,1,1,3) if i==5 else (0,0,0,0,0,0)
            op,*fields=birth
            buf.write(','.join(map(str,[op,i,i,*fields]))+'\n')
            if i==53:
                buf.write('5,53,53,3,0,0,0,0\n')
            else:
                buf.write(f'13,{i},{i},0,0,0,0,0\n')
                if i>=3:
                    buf.write(f'12,{i},{i},5,0,0,0,0\n')
        buf.write('11,54,3,5,4,0,0,0\n7,55,4,8,0,0,0,0\n')
        buf.seek(0)
        data=genealogy(buf,70)
        x=data['ancestors'][2]
        self.assertEqual(x['siblings'],2)
        self.assertEqual((x['siblings_dead'],x['lifetime'],x['depth'],x['absorbed']),(1,67,1,1))
        self.assertEqual(data['roots'][0]['ancestors'],2)
        self.assertEqual([e['operator'] for e in data['edits'] if e['id']==3],['mutation','crossover','parent_generalization'])

    def test_driver_rejects_wrong_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp, patch('batch.subprocess.run') as proc:
            import os
            cwd=os.getcwd()
            try:
                os.chdir(tmp)
                proc.side_effect=lambda *a,stdout,**kw: stdout.write('{"success":true,"trials":6}')
                with self.assertRaisesRegex(ValueError,'endpoint mismatch'):
                    baseline(dict(expected=7))
            finally:
                os.chdir(cwd)
