from pathlib import Path
from statistics import mean, stdev
import unittest
from unittest.mock import patch

import check_registered_outputs as checks
import registered_figures as figures


class ExportTests(unittest.TestCase):
    def test_check_export_uses_seed_values_not_only_exported_group_counts(self):
        meta = dict(task='m',test_cap='extended',contrast='2',measure='final',group='aliasing')
        values = [.03 + .002*index for index in range(20)]
        error = stdev(values) / 20**.5
        row = dict(meta,mean=mean(values),se=error,ci_low=mean(values)-2.093024054408263*error,
                   ci_high=mean(values)+2.093024054408263*error,
                   floor='False',too_easy='True',ceiling='False',counted='True')
        seeds = [dict(meta,seed=str(seed),difference=value) for seed,value in zip(range(42,62),values)]
        group = dict(meta,n='1',A_plus='1',A_minus='0',verdict='improves')
        checks.verify_contrasts([row],seeds,[group])
        for altered in ([dict(seeds[0],difference=.01),*seeds[1:]],seeds[:-1],
                        [*seeds[:-1],seeds[0]]):
            with self.assertRaises(AssertionError):
                checks.verify_contrasts([row],altered,[group])
        with self.assertRaises(AssertionError):
            checks.verify_contrasts([row],seeds,[dict(group,A_plus='0')])

    def test_figure_series_use_both_checkpoints_with_pinned_archived_cap(self):
        configs = {'m': {'cap':6,'group':'no_aliasing','targets':[1000,3000]}}
        counters = [dict(task='m',arm=arm,nominal_step=str(point),
                         **{'share.nominal_interval.mean_lambda':str(center + .01*(seed % 2))})
                    for arm,base in [(figures.ADAPTIVE,.2),(figures.SCHEDULED,.4)]
                    for point,center in [(1000,base),(3000,base+.1)] for seed in range(20)]
        curves = [dict(task='m',arm=arm,nominal_step=str(point),success=str(.15+i/20+j/10))
                  for i,arm in enumerate((figures.S1,figures.HALF,figures.SCHEDULED,figures.ADAPTIVE))
                  for j,point in enumerate((1000,3000))]
        extras = [dict(task='m',arm=arm,nominal_step=str(point),test_cap=cap,
                       success=str(.25+i/20+j/10+.01*(seed%2) if cap=='registered' else .99))
                  for i,arm in enumerate((figures.QUARTER,*figures.ORDER[3:5]))
                  for j,point in enumerate((1000,3000)) for seed in range(20)
                  for cap in ('registered','extended')]
        sets = {'counters.csv':counters,'curves-registered.csv':curves,'individual-checkpoints.csv':extras}
        captured = {}

        def emit(fig,name,title,note,handles,output):
            captured[name]={arm:(list(line.get_xdata()),list(line.get_ydata())) for arm,line in handles.items()}
            figures.plt.close(fig)

        with patch.multiple(figures, CONFIGS=configs, MAZES=['m'], NAMES={'m':'m'}), \
                patch.object(figures,'csv_rows',side_effect=lambda path, sha=None:sets[path.name]), \
                patch.object(figures,'emit',side_effect=emit):
            figures.lambda_paths(Path('analysis'),Path('figures'))
            figures.success_curves(Path('analysis'),Path('archives'),Path('figures'))
        self.assertEqual(set(captured['success']),set(figures.ORDER))
        for name, arm, values in [('lambda',figures.ADAPTIVE,[.205,.305]),
                                  ('lambda',figures.SCHEDULED,[.405,.505]),
                                  ('success',figures.S1,[.15,.25]),
                                  ('success',figures.QUARTER,[.255,.355]),
                                  ('success',figures.ORDER[4],[.355,.455])]:
            x,y = captured[name][arm]
            self.assertEqual(x,[1000,3000])
            for actual, expected in zip(y,values,strict=True):
                self.assertAlmostEqual(actual,expected)


if __name__ == '__main__':
    unittest.main()
