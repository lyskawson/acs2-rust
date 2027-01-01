import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from collections import Counter
import grid
from protocol import endpoints, key, pilot, registered, select, ranked, proceed


class WeightTests(unittest.TestCase):
    def test_registration_and_branch_gate(self):
        p=list(pilot())
        self.assertEqual(len(set(map(key,p))),1026)
        self.assertEqual(Counter(x['part'] for x in p),dict(A=495,B=280,C=160,D=41,E=50))
        self.assertEqual(len([x for x in p if x['u']=='B']),210)
        groups=grid.pilot_groups()
        self.assertLessEqual(sum(g['minutes']*len(g['tasks']) for g in groups.values()),18000)
        self.assertEqual(groups['interventions']['after'],['weights'])
        self.assertTrue(all(sum(x['shuffled'] for x in t)==1 for t in groups['interventions']['tasks']))
        rows=[dict(x,TK=100+x['u'] if x['u']!='B' else None,T99=10) for x in p if x['part'] in ('A','B')]
        choices=select(rows)
        main=list(registered(choices))
        self.assertEqual(Counter(x['arm'] for x in main),dict(plain=150,tuned=160,choice=240,full=250))
        self.assertEqual({x['seed'] for x in main if x['part']=='C2'},set(range(100,105)))
        self.assertEqual({x['u'] for x in main if x['k']==1034},{11})
        self.assertTrue(all(x['u']==12 and x['places']==['choice'] for x in main if x['k']==264 and x['arm']=='choice'))
        self.assertTrue(all(x['max_trials']==500000000 and x['epsilon']==1 for x in main
                            if x['k']==135 and x['arm']=='tuned' and x['encoding']=='flip'))
        for r in rows:
            if r['part']=='B' and r['k']==135 and r['seed']>=46:
                r['TK']=None
        self.assertFalse(proceed(select(rows)))
        self.assertEqual(list(registered(select(rows))),[])
        with self.assertRaises(ValueError):
            select(main)

    def test_four_historical_shuffled_choice_limits_differ_from_the_card(self):
        controls=[r for r in pilot() if r['part']=='D' and r['k']==264 and 'input' not in r]
        self.assertEqual(len(controls),20)
        actual={key(r):r['max_trials'] for r in controls if r['max_trials']!=30000000}
        self.assertEqual(actual,{f'D_264_{enc}_shuffled_choice_{seed}':20000000
                                 for enc in ('flip','outcome') for seed in (42,43)})

    def test_ranking_and_fallback(self):
        rows=[dict(k=70,encoding='flip',part='A',arm=name,seed=seed,u=u,TK=tk,T99=t99)
              for name,u,ts,t99 in [('default',8,[100,200,None,None,None],1),('u7',7,[20,None,50,60,None],11)]
              for seed,tk in enumerate(ts,42)]
        self.assertEqual(ranked(rows[:5],'TK'),float('inf'))
        self.assertEqual(select(rows)['A']['70_flip']['median'],60)
        rows[-2]['TK']=None
        self.assertEqual(select(rows)['A']['70_flip']['arm'],'default')
        self.assertEqual(select(rows)['A']['70_flip']['metric'],'T99')
        self.assertEqual(ranked([{'TK':4},{'TK':None}],'TK'),float('inf'))

    def test_first_of_three_and_zero_knowledge(self):
        values=[(0,.99),(.03,.98),(.01,.99),(.01,1),(.009,.995),(1,1)]
        rows=[dict(knowledge=k,accuracy=a,trial=t) for (k,a),t in zip(values,[1,2,3,5,7,9])]
        self.assertEqual(endpoints(rows),dict(W=2,TK=9,T99=3))
        self.assertEqual(endpoints(rows[:3]),dict(W=None,TK=None,T99=None))

    def test_driver_validates_grid_and_saved_population(self):
        r=dict(next(pilot()),grid=10,late_grid=10,max_trials=30)
        with tempfile.TemporaryDirectory() as tmp, patch('grid.subprocess.run') as proc:
            root=Path(tmp)
            def fake(*args,stdout,**kw):
                json.dump(dict(trials=30,begin=0,success=False),stdout)
                (root/'30.ckpt.zst').write_text('population')
            proc.side_effect=fake
            def setup(ts):
                (root/'panel.jsonl').write_text(''.join(json.dumps(dict(trial=t,knowledge=.9,accuracy=.995,E=t))+'\n' for t in ts))
            setup([10,20,30])
            grid.measured(root,r)
            self.assertEqual(grid.read(root/'row.json')['T99'],10)
            (root/'result.json').unlink()
            setup([10,30])
            with self.assertRaisesRegex(ValueError,'grid'):
                grid.measured(root,r)

    def test_empty_population_fails_with_an_otherwise_valid_panel(self):
        r=dict(next(pilot()),grid=10,late_grid=10,max_trials=10)
        with tempfile.TemporaryDirectory() as tmp, patch('grid.subprocess.run') as proc:
            root=Path(tmp)
            def fake(*args,stdout,**kw):
                json.dump(dict(trials=10,begin=0,success=False),stdout)
            proc.side_effect=fake
            (root/'panel.jsonl').write_text(json.dumps(dict(trial=10,knowledge=.3,accuracy=.8,E=2)))
            archive=root/'10.ckpt.zst'
            archive.touch()
            with self.assertRaisesRegex(ValueError,'invalid population'):
                grid.measured(root,r)
            self.assertFalse((root/'row.json').exists())
            (root/'result.json').unlink()
            archive.write_bytes(b'population')
            grid.measured(root,r)
            self.assertEqual(grid.read(root/'row.json')['last_grid'],10)

    def test_verdict_boundaries_and_same_seed_pairs(self):
        from analysis import criterion, paired, summary
        p=[dict(x,TK=100,T99=50,W=None,trials=100) for x in pilot()]
        choices=select([r for r in p if r['part'] in ('A','B')])
        rows=p+[dict(x,TK=100,T99=50,W=None,trials=100) for x in registered(choices)]
        for r in rows:
            if r['arm']=='tuned':
                r.update(TK=1000,T99=500,trials=1000)
            if r['arm']=='shuffled':
                r.update(TK=None,T99=None,trials=500)
            if r['part']=='registered' and r['seed']>126 and r['arm'] in ('choice','full'):
                r.update(TK=None,T99=None,trials=300)
        self.assertTrue(all(v['met'] for v in criterion(rows,choices).values()))
        for r in rows:
            if r['arm']=='plain_continued':
                r['W']=120000000
            if r['part']=='registered' and r['seed']==126 and r['arm']=='full' and r['encoding']=='flip':
                r['TK']=None
            if r['arm']=='shuffled' and r['encoding']=='outcome':
                r['trials']=499
        self.assertFalse(any(v['met'] for v in criterion(rows,choices).values()))
        pair=[dict(k=70,encoding='flip',seed=s,arm=a,T99=t,TK=t,trials=t or 1000,train_cpu=1,peak_rules=10,rules=5)
              for a,s,t in [('full',102,100),('tuned',101,500),('tuned',102,None)]]
        self.assertIsNone(summary(pair[1:],'TK')['median'])
        got=list(paired(pair))
        self.assertEqual(len(got),1)
        self.assertEqual((got[0]['TK_relation'],got[0]['TK_bound']),('<',.1))

    def test_registered_allocation_and_large_size_gate(self):
        rows=[dict(x,TK=100,T99=10) for x in pilot() if x['part'] in ('A','B')]
        groups=grid.registered_groups(select(rows))
        for k in (521,1034):
            self.assertEqual(groups[f'large{k}']['after'],['criterion'])
            self.assertEqual(len(groups[f'large{k}']['tasks']),5)
        tasks=groups['criterion']['tasks']
        control=[dict(x,TK=20000000 if x['seed']<127 else None) for t in tasks for x in t]
        self.assertTrue(grid.gate_passed(control))
        control[0]['TK']=20000001
        self.assertFalse(grid.gate_passed(control))
        with self.assertRaises(ValueError):
            grid.gate_passed(control[1:])
        self.assertEqual([len(t) for t in groups['comparison']['tasks']],[76]*10)

    def test_only_confirmed_continuation_timeout_can_use_the_last_panel(self):
        from analysis import continuation_panel
        r=next(x for x in pilot() if x['arm']=='plain_continued')
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'allocation.json').write_text(json.dumps(dict(job='123',options=r)))
            accounting=d/'accounting.psv'
            def state(value):
                accounting.write_text('JobIDRaw|JobName|State\n123|mpx-w-continuation|'+value+'\n')
            def points(ts):
                (d/'panel.jsonl').write_text(''.join(json.dumps(dict(trial=t,knowledge=.01,accuracy=.5,
                    E=1,rules=i+10,train_cpu=i+3,eval_cpu=i+1))+'\n' for i,t in enumerate(ts)))
            state('RUNNING')
            points([103375000,103380000,103385000])
            with self.assertRaisesRegex(ValueError,'timeout'):
                continuation_panel(d,r,accounting)
            state('TIMEOUT')
            a=continuation_panel(d,r,accounting)
            self.assertEqual((a['W'],a['trials'],a['rules'],a['train_cpu']),(103375000,103385000,12,5))
            self.assertIsNone(a['peak'][0])
            self.assertFalse(a['archive'])
            points([103375000,103385000])
            with self.assertRaisesRegex(ValueError,'grid'):
                continuation_panel(d,r,accounting)

    def test_extra_grid_is_checked_and_exported_separately(self):
        from analysis import additional
        from protocol import HERE
        import csv
        expected=[dict(r,seed=r['seed']+5) for r in grid.read(HERE/'runs.json') if r['part']=='C2']
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'registered').mkdir()
            (d/'extra').mkdir()
            plan={'binary':'b','commit':'c'}
            (d/'registered/plan.json').write_text(json.dumps(plan))
            plan['groups']={'extra':{'tasks':[[r] for r in expected]}}
            path=d/'extra/plan.json'
            path.write_text(json.dumps(plan))
            for r in expected:
                out=d/'extra/runs'/key(r)
                out.mkdir(parents=True)
                t=r['grid']
                stats=dict(TK=t,T99=None,W=None,trials=t,train_cpu=r['seed'],eval_cpu=2,
                  peak=[5000,t],rules=3000,E=3,reliable=300,imperfect_reliable=0,rank=5000)
                (out/'row.json').write_text(json.dumps(dict(r,**stats)))
                (out/'complete.json').write_text('{}')
                (out/'panel.jsonl').write_text(json.dumps(dict(trial=t,knowledge=1,accuracy=1)))
            additional(d,d)
            with (d/'additional_arms.csv').open() as f:
                self.assertEqual([(r['part'],r['k'],r['n']) for r in csv.DictReader(f)],
                                 [('additional','521','5'),('additional','1034','5')])
            self.assertFalse((d/'criteria.json').exists())
            expected[0]['u']+=1
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'grid drift'):
                additional(d,d)
