"""Reproduce the R1b analyses from released data, without running a GPU solver."""
import argparse, os, shutil, runpy, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np

def cohort(root):
    rows=[]
    original=pd.read_csv("analysis/sparse_rows_valid.csv")
    assert len(original)==444
    seeds=pd.read_csv("analysis/sparse_rows_valid.csv").query('strategy=="centroid"')
    assert len(seeds)==111
    for v in seeds.itertuples():
        folder=root/"outputs/duke_sweeps"/v.nerve
        d=json.loads((folder/f"data_seed_{v.seed:04d}.json").read_text())
        s=json.loads((folder/f"sparse_sampling_seed_{v.seed:04d}.json").read_text())
        c=next(r for r in s["results"] if r["strategy"]=="centroid")
        np.testing.assert_allclose([d["rect"]["achievable_si"],c["si_transfer"],c["si"]],
                                  [v.si_dense,v.si_transfer,v.si_sparse],atol=1e-10,rtol=0)
        subset=original[(original.nerve==v.nerve)&(original.seed==v.seed)]
        for trial in subset.itertuples():
            found=[r for r in s["results"] if r["strategy"]==trial.strategy and r["n_per_fascicle"]==trial.npf]
            assert len(found)==1
            np.testing.assert_allclose([found[0]["si"],found[0]["si_transfer"]],[trial.si_sparse,trial.si_transfer],rtol=0,atol=1e-10)
        row=dict(nerve=v.nerve,species=v.species)
        for tag,rec,amps,si in [('d',d['rect'],d['rect']['amps_mA'],v.si_dense),
                                ('s',c['transfer'],c['amps_mA'],v.si_transfer)]:
            fire=rec['firing']
            for metric,num in [('si',si),('on',100*fire['frac_fired_target']),
                               ('off',100*fire['frac_fired_nontarget']),('cur',np.abs(amps).sum())]:
                row[metric+'_'+tag]=num
        rows.append(row)
    print("Validated 444 sparse designs and 111 paired targets against original Zenodo data")
    return pd.DataFrame(rows).groupby(['nerve','species']).mean().reset_index()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('revision',type=Path,help='Extracted r1b folder')
    parser.add_argument('output',type=Path,help='New directory for generated files')
    parser.add_argument('--base',type=Path,help='Extracted Zenodo folder containing outputs and duke_Ves')
    args=parser.parse_args()
    base=args.base.resolve() if args.base else None
    src=args.revision.resolve()
    here=Path(__file__).resolve().parent
    if args.output.resolve().is_relative_to(src):
        parser.error('Choose an output path outside the revision folder')
    shutil.copytree(src,args.output)
    os.chdir(args.output)
    for script in ['rebuild_panels.py','verify_results.py','followup.py','check_cluster.py']:
        runpy.run_path(str(here/script))
    assert Path('pooled_rows.tex').read_bytes()==(src/'pooled_rows.tex').read_bytes()
    if not base:
        print("Original data not supplied. Skipping Figures 2, 3 and S71.")
        return
    import hashlib
    records=Path('environment/validation.sha256').read_text().splitlines()
    assert len(records)==12
    for line in records:
        checksum,filename=line.split()
        assert hashlib.sha256((base/filename).read_bytes()).hexdigest()==checksum, filename
    print("All 12 archived validation files match the simulation tree")
    os.environ['JAXON_BASE_DATA']=str(base)
    import fig2_validation_portrait as f2
    assert len(f2.rows_all())==943
    f2.build('fig2_validation_R1')
    f2.build_supp('figS_threshold_breakdown_R1')
    import fig3_cohort_portrait as f3
    metrics=cohort(base)
    metrics.to_csv('fig3b.csv',index=False)
    examples=[('swine','sub-11_sam-3',2),('human','human_sub-56_sam-1',2)]
    f3.build('fig3_cohort_R1',examples,metrics,pd.read_csv('rev1_results/multiseed/multiseed_per_nerve.csv'),
             pd.read_csv('rev1_results/convergence/convergence.csv'),
             pd.read_csv('analysis/fiber_variability_cv015_per_nerve.csv'))

if __name__=='__main__':
    main()
