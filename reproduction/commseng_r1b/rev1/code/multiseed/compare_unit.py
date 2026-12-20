
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import json,sys
R=_ARCHIVE_ROOT
for K,n,s in [(int(a.split(':')[0]),a.split(':')[1],int(a.split(':')[2])) for a in sys.argv[1:]]:
    new=json.load(open(f'{R}/outputs/rev1/multiseed/sparse_rs{K}/{n}/sparse_sampling_seed_{s:04d}.json'))
    ref=json.load(open(f'{R}/outputs/duke_sweeps_fixed/{n}/sparse_sampling_seed_{s:04d}.json'))
    dd=json.load(open(f'{R}/outputs/duke_sweeps_fixed/{n}/data_seed_{s:04d}.json'))
    rc={(e['strategy'],e['n_per_fascicle']):e for e in ref['results']}
    print('unit',K,n,s,'targets_match',new['target_ids']==dd['cluster']['target_ids'],'pulse',new['pulse_shape'],new['pulse_pw_ms'],'si_dense',dd['rect']['achievable_si'])
    for e in new['results']:
        r0=rc[(e['strategy'],e['n_per_fascicle'])]
        print('  ',e['strategy'],e['n_per_fascicle'],'n',e['n_fibers'],'si',e['si'],'si_tr',e['si_transfer'],'| paper(rng42) si',r0['si'],'si_tr',r0['si_transfer'],'amps_equal',e['amps_mA']==r0['amps_mA'],'max|damp|',max(abs(a-b) for a,b in zip(e['amps_mA'],r0['amps_mA'])),'wall',round(e['wall_s']),'paper wall',round(r0['wall_s']))
