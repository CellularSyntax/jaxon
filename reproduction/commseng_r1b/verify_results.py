"""Audit the pooled analysis using target-level outputs. Run in the source directory."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, mannwhitneyu, spearmanr, wilcoxon
d=Path('rev1_results/multiseed')
a=pd.read_csv(d/'sparse_realizations.csv')
qc=pd.read_csv(d/'sparse_realizations_qc.csv')
keys=['nerve','target_seed','realization','rng_seed']
a=a.merge(qc[keys+['degenerate','targets_match']],on=keys,validate='many_to_one')
assert len(a)==2668 and a.targets_match.all()
a=a.loc[~a.degenerate].copy()
assert len(a[['nerve','target_seed']].drop_duplicates())==111
a['label']=np.where(a.strategy=='centroid','centroid',a.n_per_fascicle.astype(str)+'/fasc')
a['overest']=a.si_sparse-a.si_transfer
a['penalty']=a.si_dense-a.si_transfer
keys=['species','nerve','label']
cols=['si_dense','si_sparse','si_transfer','overest','penalty']
m=a.groupby(keys+['rng_seed'])[cols].mean()
b=m.groupby(keys).mean()
ref=pd.read_csv('analysis/pooled_R1b.csv').set_index(keys)
assert b.index.equals(ref.index)
np.testing.assert_allclose(b[cols],ref[cols],atol=1e-12)
assert m.xs('centroid',level='label').groupby('nerve').penalty.std().max()<1e-10
for k,g in b.groupby(['species','label']):
 print(k,'penalty, signed error, absolute error, Wilcoxon p',g.penalty.median(),g.overest.median(),g.overest.abs().median(),wilcoxon(g.overest).pvalue)
for lab,t in b.groupby('label'):
 print(lab,mannwhitneyu(t.loc['human'].penalty,t.loc['swine'].penalty))
 v=t.penalty.groupby(t.index.get_level_values('nerve').str.split('_sam').str[0]).mean()
 print('Subject-level comparison',mannwhitneyu(v[v.index.str.startswith('human')],v[~v.index.str.startswith('human')]))
x=b.loc['human'].penalty.unstack()[['1/fasc','3/fasc','10/fasc']]
print('Human density test',friedmanchisquare(*x.values.T))
print('Above 0.1 at ten fibers',sum(x['10/fasc']>.1))
g=pd.read_csv('analysis/per_nerve_geometry_penalty.csv').set_index('nerve')
v=m.xs(42,level='rng_seed').groupby('nerve').penalty.mean()
np.testing.assert_allclose(v,g.loc[v.index].pen_avg,atol=1e-12)
print('Original strategy average vs fibers per fascicle',spearmanr(v,g.loc[v.index].fpf))
c=pd.read_csv('rev1_results/convergence/convergence.csv')
c=c[c.design.isin(['paper','paper_design_rescored'])].pivot(index=['species','nerve','target_seed','strategy'],columns='N',values='penalty')
z=(c[500]-c[1000]).abs()
print('Maximum change, maximum cell median',z.max(),z.groupby(['species','strategy']).median().max())
