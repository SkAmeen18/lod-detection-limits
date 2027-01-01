"""Merge the 15 new bootstrap fits with the 18 kept fits (33 in total).
usage: python -I merge_bootstrap.py progress_new0.csv progress_new1.csv
Needs boot_fits.csv, bootstrap_plan.csv, first_run_summary.csv, first_run_replicates.csv next to this file."""
import os, sys, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); p = lambda n: os.path.join(here, n)
KEY = ['variant', 'series', 'start', 'model']
assert len(sys.argv) > 1, __doc__
q = pd.read_csv(p('boot_fits.csv')); assert len(q) == 15
b = pd.concat([pd.read_csv(f, on_bad_lines='skip') for f in sys.argv[1:]]).dropna(subset=['limit_4', 'cap', 'n_ok', 'fun', 'winner'], how='all').drop_duplicates(KEY+['rep'])
count = b.merge(q[KEY]).groupby(KEY).rep.nunique()
assert len(count) == 15 and (count == 200).all(), 'not complete: run the notebooks again\n' + count.to_string()
g = b.groupby(KEY).limit
new = pd.DataFrame(dict(lo=g.quantile(.025), med=g.median(), hi=g.quantile(.975), dropped=g.apply(lambda z: int(z.isna().sum())))).reset_index()
new = new.merge(q[KEY+['limit80', 'dAIC', 'adequate']]); new['source'] = 'new run'
old = pd.read_csv(p('first_run_summary.csv')); reps = pd.read_csv(p('first_run_replicates.csv'))
plan = pd.read_csv(p('bootstrap_plan.csv'))
kept = plan[plan.action == 'keep old interval'][KEY]
keep = old.merge(pd.concat([kept, old[old.model.isin(['GGM', 'plateau']) & (old.series == 'AOH')][KEY]]).drop_duplicates())
d = reps.groupby(KEY).limit.apply(lambda z: int(z.isna().sum())).rename('dropped').reset_index()
keep = keep.drop(columns=[c for c in ['dropped'] if c in keep]).merge(d); keep['source'] = 'first run'
t = pd.concat([new, keep[[c for c in new.columns if c in keep.columns]]]).sort_values(KEY)
assert len(t) == 33, f'expected 33 fits, got {len(t)}'
t.to_csv(p('bootstrap_33_fits.csv'), index=False)
print(t.to_string(index=False))
print(f'\nsmallest 2.5th percentile: {t.lo.min():.4f} ms/yr (ice 0.0085, rigid Earth 0.0113)')
print('dropped replicates, new fits:', int(new.dropped.sum()), '; kept fits:', int(keep.dropped.sum()))
print('median below fitted limit in', int((t.med < t.limit80).sum()), 'of', len(t), 'fits')
rb = b.merge(q[KEY]); print('replicates below 0.0113:', int((rb.limit < .0113).sum()), '; below 0.0085:', int((rb.limit < .0085).sum()), f'(new fits, of {len(rb)})')
