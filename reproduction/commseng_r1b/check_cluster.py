"""CPU checks for retrieved model outputs. Never load serialized checkpoints."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
root=Path("rev1")
def table(name):
    return pd.read_csv(root/name)
def match(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10)
for name,jx,cn,jcol,ccol,title in [
    ('results/gpu_benchmark','peak_vmid','spikes_only|cell_permute=1','jaxon_gpu_median_s','coreneuron_gpu_psolve_median_s','benchmark_headline.csv'),
    ('coreneuron_field/results/summary','field|percall_host','field|spikes_only|cell_permute=1','jaxon_field_percall_s','cn_field_psolve_s','benchmark_field_headline.csv')]:
    raw=table(name+'/timings_raw.csv')
    h=table(name+'/'+title).sort_values(['model','N'])
    for variant,col in [(jx,jcol),(cn,ccol)]:
        g=raw[(~raw.warmup)&(raw.variant==variant)].groupby(['model','N']).wall_s
        assert len(g)==6 and g.count().eq(5).all()
        match(g.median().values,h[col].values)
    ratio=h[ccol]/h[jcol]
    print(name,len(raw),'timing rows including warm-ups. CN/jaxon per-call range',ratio.min(),ratio.max())
    if 'field' in name:
        print('Field-driven jaxon/CN time ratio', (1/ratio).min(), (1/ratio).max())
        match(h.n_fired_jaxon,h.n_fired_cn)
thr=table('coreneuron_field/results/summary/validation_thresholds.csv')
worst=thr.filter(regex='^reldiff').abs().max().max()
assert len(thr)==40 and worst<1e-6
print('Maximum relative threshold deviation across 40 cases',worst)
loo=table('n10k/results/local_analysis/n10k_loo_si_validation.csv')
loo=loo[loo.design=='loo_paper_design_rescored']
assert len(loo)==24
print('Leave-one-out, fixed designs only. Maximum absolute penalty change',loo.d_penalty.abs().max())
dc=table('double_cable/results/rescore_per_seed.csv')
assert len(dc)==116
assert len(table('waveform_rerun/analysis/waveform_rerun_baselines.csv'))==24
runs=pd.read_csv('rev_followup/waveform_rerun_units.csv')
trials=0
for row in runs.itertuples():
    unit=root/'waveform_rerun/results'/row.unit_dir
    hist=json.loads((unit/'OPT.json').read_text())['history']
    assert len(hist)==row.n_eval
    trials+=len(hist)
    with np.load(unit/'final.npz',allow_pickle=False) as d:
        u=d['u_final_scaled']
        assert u.shape==(12,1200) and np.isfinite(u).all()
        match(np.abs(u).max(),row.peak_contact_final_mA)
assert trials==772
print(len(runs),'optimized waveforms and',trials,'objective evaluations checked')
for phase in ['p1','p2']:
    files=list((root/'scale_check/results'/phase).glob('*.json'))
    assert len(files)==29
    count=0
    for f in files:
        with np.load(f.with_suffix('.npz'),allow_pickle=False) as a:
            for d in json.loads(f.read_text())['designs']:
                for ev in d.get('evals',[]):
                    k="s"+str(d['seed'])
                    tm=a[k+'_target_mask'].astype(bool)
                    active=a[f"{k}_{d['design']}_hard_{ev['s']:.6f}"]
                    match(active[tm].mean()-active[~tm].mean(),ev['si'])
                    count+=1
    print(phase,count,'amplitude evaluations rescored from activation arrays')

# Compare target-level diameter exports to the published per-nerve summaries.
v=pd.read_csv('analysis/diameter_cv015_targets.csv')
assert len(v)==111 and not v.duplicated(['nerve','seed']).any()
assert v.diam_seed.eq(1).all() and v.cv.eq(0.15).all()
d=v.groupby('nerve')[['dense','sparse','transfer']].mean()
b=pd.read_csv('analysis/fiber_variability_cv015_per_nerve.csv').set_index('nerve')
assert set(b.index)==set(d.index) and len(d)==29
match(d.values,b.loc[d.index,['dense_15','sparse_15','tr_15']].values)
match(d.dense-d.transfer,b.loc[d.index,'pen_15'])
settings=json.loads(Path('environment/run_settings.json').read_text())
assert len(settings['sampling_units'])==523 and len(settings['waveform_rerun_units'])==72
assert settings['build']['CMAKE_PROJECT_VERSION']=='9.0.1'
print('Diameter variation matched on 111 targets aggregated to 29 nerves. Build and unit counts verified.')
