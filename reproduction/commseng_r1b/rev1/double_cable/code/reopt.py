"""Optional step: re-optimise one cohort target UNDER the calibrated single-cable reduction (sc_area, rest-balanced,
field x kappa from results/kappa.json) with the paper's
unchanged sweep driver and settings (env_paper.json), dense + centroid only, then score the SC-optimal
designs with the double cable.  Usage: python reopt.py <nerve> <seed>
Writes $DC_OUT/reopt/<nerve>/data_seed_NNNN.json (+ sparse json) and $DC_OUT/reopt/<nerve>_sNNNN_scored.json
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import json, os, sys, time
from pathlib import Path

ROOT = _ARCHIVE_ROOT
HERE = os.path.dirname(os.path.abspath(__file__))
nerve, seed = sys.argv[1], int(sys.argv[2])
RESB = Path(os.environ.get("DC_OUT", f"{ROOT}/rev1/double_cable/results"))
OUTB = RESB / "reopt"
KAPPA = float(json.load(open(RESB / "kappa.json"))["kappa"])
cfg = json.load(open(f"{ROOT}/rev1/code/multiseed/env_paper.json"))
for k in list(os.environ):
    if k in cfg["sbatch_defaults"] or k.startswith("JAXLEY_FIBERS_"):
        del os.environ[k]
os.environ.update(cfg["env"])
os.environ.update({"DUKE_SAMPLE_DIR": f"{ROOT}/duke_Ves/{nerve}", "SEED_START": str(seed),
                   "SEED_END": str(seed + 1), "SPARSE_SAMPLING_SWEEP": "true",
                   "SPARSE_N_PER_FASCICLE_LIST": "", "SPARSE_SWEEP_RNG_SEED": "42",
                   "JAXLEY_FIBERS_OUTPUT_DIR": str(OUTB / nerve)})
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import sc_model as SC
import experiments_v2.selectivity_sweep_duke as S
import jaxfibers.optim.optimizer as OPT

t0 = time.time()
print("[reopt] kappa", KAPPA, flush=True)
with SC.single_cable_everywhere("sc_area", kappa=KAPPA, modules=[S, OPT]):
    S.main()
t_opt = time.time() - t0

# ---- score SC-optimal designs (dense + centroid) under dc and sc_area, next to the paper's dc designs
from experiments_v2.duke_loader import load_duke_sample, cluster_target_mask
from jaxfibers.stim.batch_solve import initial_states_batch
from jaxfibers.optim.losses import activation_proxy_batch, selectivity_index
import rescore as R

duke = load_duke_sample(f"{ROOT}/duke_Ves/{nerve}", fiber_diam_um=5.7, n_nodes=21, verbose=False)
geoms = duke["geoms"]; Ve_unit = jnp.asarray(duke["Ve_unit"]); node_idx = jnp.asarray(duke["node_indices"])
s0 = initial_states_batch(geoms); pm = jnp.asarray(R.pulse_mask())
d_sc = json.load(open(OUTB / nerve / f"data_seed_{seed:04d}.json"))
sp_sc = json.load(open(OUTB / nerve / f"sparse_sampling_seed_{seed:04d}.json"))
d_dc = json.load(open(f"{ROOT}/outputs/duke_sweeps_fixed/{nerve}/data_seed_{seed:04d}.json"))
sp_dc = json.load(open(f"{ROOT}/outputs/duke_sweeps_fixed/{nerve}/sparse_sampling_seed_{seed:04d}.json"))
tmask = cluster_target_mask(duke["nerve_geom"], duke["fasc_id"], duke["fasc_meta"], d_dc["cluster"]["target_ids"])
assert d_sc["cluster"]["target_ids"] == d_dc["cluster"]["target_ids"]
cen = lambda sp: [r for r in sp["results"] if r["strategy"] == "centroid"][0]["amps_mA"]
designs = {"dense_scopt": d_sc["rect"]["amps_mA"], "centroid_scopt": cen(sp_sc),
           "dense_dcopt": d_dc["rect"]["amps_mA"], "centroid_dcopt": cen(sp_dc)}
out = dict(nerve=nerve, seed=seed, t_opt_s=t_opt, target_frac=float(tmask.mean()), kappa=KAPPA,
           si_sc_in_driver=dict(dense=d_sc["rect"]["achievable_si"],
                                centroid_transfer=[r for r in sp_sc["results"] if r["strategy"] == "centroid"][0]["si_transfer"]),
           scores={})
for m, scale in (("dc", 1.0), ("sc_area", KAPPA)):
    fs = SC.stack_statics(geoms, R.DT, m)
    b = jax.vmap(lambda f: SC.bias_nA(f, m))(fs)
    run = jax.jit(lambda f, s, v, b, pin=SC.PIN_ALL[m]: SC.batch_m_max(f, s, v, R.DT, pin, b))
    tag = "dc" if m == "dc" else "sccal"
    for dn, amps in designs.items():
        u = jnp.asarray(amps)[:, None] * pm[None, :]
        a = np.asarray(activation_proxy_batch(run(fs, s0, scale * jnp.einsum("kt,kfn->ftn", -u, Ve_unit), b), node_idx))
        out["scores"][f"{dn}__{tag}"] = selectivity_index(a, tmask)
json.dump(out, open(OUTB / f"{nerve}_s{seed:04d}_scored.json", "w"), indent=1)
print(json.dumps(out, indent=1))
print("REOPT_OK", nerve, seed, flush=True)
