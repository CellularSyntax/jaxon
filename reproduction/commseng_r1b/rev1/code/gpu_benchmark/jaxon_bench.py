"""jaxon (Jaxley) batched intracellular forward pass timing, using the paper's scaling.py code path unchanged:
MODEL_REGISTRY + build_jaxley_forward + jax.jit(jax.vmap(fwd)), amps = linspace(0.95, 1.05)*i_amp.
1 compile call (excluded) + R timed calls (block_until_ready), median reported.
Usage: python jaxon_bench.py <out_dir> <model> N1 N2 ...
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import os, sys, json, time, pathlib
ROOT = pathlib.Path(_ARCHIVE_ROOT)
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from experiments_v2.scaling import MODEL_REGISTRY, build_jaxley_forward

OUT, model = sys.argv[1], sys.argv[2]
Ns = [int(x) for x in sys.argv[3:]]
R = int(os.environ.get("REPEATS", "5"))
os.makedirs(OUT, exist_ok=True)
cfg = MODEL_REGISTRY[model]
dev = jax.devices("gpu")[0]
print(f"[jaxon_bench] {model} N={Ns} R={R} device={dev} kind={getattr(dev,'device_kind','?')} jax={jax.__version__}", flush=True)
rows = []
for N in Ns:
    with jax.default_device(dev):
        fwd, _ = build_jaxley_forward(cfg)
        batch_fwd = jax.jit(jax.vmap(fwd))
        amps = jnp.linspace(0.95 * cfg.i_amp_nA, 1.05 * cfg.i_amp_nA, N, dtype=jnp.float64)
        t0 = time.time(); out = jax.block_until_ready(batch_fwd(amps)); comp = time.time() - t0
        walls = []
        for r in range(R):
            t0 = time.time(); out = jax.block_until_ready(batch_fwd(amps)); walls.append(time.time() - t0)
        peaks = np.asarray(out)
    if N == 1000:
        np.savez(f"{OUT}/jaxon_peaks_{model}_N1000.npz", amps=np.asarray(amps), peak=peaks)
    for r, w in enumerate(walls, 1):
        rows.append(dict(model=model, N=N, engine="jaxon_gpu", variant="peak_vmid", repeat=r, warmup=False,
                         wall_s=w, compile_s=comp, n_fibers_fired=int((peaks > -30).sum()),
                         device=str(dev), device_kind=getattr(dev, "device_kind", "?")))
    json.dump(rows, open(f"{OUT}/time_jaxon_{model}.json", "w"), indent=1)
    print(f"TIME {model} N={N} jaxon_gpu compile={comp:.2f}s median={np.median(walls):.4f}s walls={walls} fired={(peaks>-30).sum()}/{N}", flush=True)
print("JAXON_DONE", model, flush=True)
