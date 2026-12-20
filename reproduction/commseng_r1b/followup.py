"""Cross-check published follow-up summaries, without treating repeated targets as independent."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon,mannwhitneyu
root=Path('rev_followup')
df=pd.read_csv(root/'n10k_paired_vs_1000.csv').query("design=='paper_design_rescored'")
assert len(df)==24 and len(df[['nerve','target_seed']].drop_duplicates())==6
print('10k median change, four strategies',df.d_penalty.median())
print('10k centroid changes',df.query("strategy=='centroid'").d_penalty.agg(['min','median','max']).to_dict())
a=pd.read_csv('analysis/fiber_variability_cv015_per_nerve.csv')
for sp,v in a.groupby('species'):
    print(sp,'Diameter sensitivity',v.pen_0.median(),v.pen_15.median(),wilcoxon(v.pen_0,v.pen_15).pvalue)
print('Variable diameter species p',mannwhitneyu(*[v.pen_15 for _,v in a.groupby('species')]).pvalue)
s=pd.read_csv(root/'fascicle_spread_per_nerve.csv')
h=s[s.nerve.str.startswith('human')]
# Rows are nerve means. Recover target sums before computing the reported fractions.
assert h.n_seeds.sum()==39
for name in ['comp_whole_tgt','comp_partial_tgt','comp_whole_off','comp_partial_off']:
    print(name, h[name].dot(h.n_seeds)/h.pen_cen_dc.dot(h.n_seeds))
w=pd.read_csv(root/'waveform_rerun_units.csv')
assert len(w)==48
p=w.pivot(index=['target','start'],columns='arm',values='si_final')
assert p.shape==(24,2) and p.notna().all().all()
print('Waveform and amplitude arms',p.columns.tolist(),'matched final SI',np.isclose(p.iloc[:,0],p.iloc[:,1],atol=1e-8,rtol=0).sum(),'of',len(p))
