"""jaxon field-driven batched forward pass timing (extracellular solve), same protocol as
rev1/code/gpu_benchmark/jaxon_bench.py: 1 compile call (excluded) + R timed calls, median.
Two timings per N: 'percall_host' = host numpy V_e array in -> host peaks out (includes H2D/D2H transfer);
'device' = inputs already on the GPU, block_until_ready (stepping only).
Usage: python jx_field_bench.py <out_dir> <model> N1 N2 ..."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jx_field import *  # noqa

OUT, model = sys.argv[1], sys.argv[2]
Ns = [int(x) for x in sys.argv[3:]]
R = int(os.environ.get("REPEATS", "5"))
os.makedirs(OUT, exist_ok=True)
F = np.load(field_path(model))
Uc, A_ref = F["Ve_cath_unit"], float(F["A_ref"])
P = Uc.shape[0]
dev = jax.devices("gpu")[0]
print(f"[jx_field_bench] {model} N={Ns} R={R} device={dev} kind={getattr(dev, 'device_kind', '?')} jax={jax.__version__} A_ref={A_ref}", flush=True)
fn = jax.jit(jax.vmap(make_single(model, "field")))
rows = []
for N in Ns:
    idx, amps = pop_indices(N, P), pop_amps(N, A_ref)
    X = np.ascontiguousarray(amps[:, None] * Uc[idx])
    t0 = time.perf_counter(); out = np.asarray(fn(jnp.asarray(X))); comp = time.perf_counter() - t0
    walls_h = []
    for r in range(R):
        t0 = time.perf_counter(); out = np.asarray(fn(jnp.asarray(X))); walls_h.append(time.perf_counter() - t0)
    Xd = jax.block_until_ready(jax.device_put(X, dev))
    walls_d = []
    for r in range(R):
        t0 = time.perf_counter(); od = jax.block_until_ready(fn(Xd)); walls_d.append(time.perf_counter() - t0)
    assert np.array_equal(np.asarray(od), out)
    nf = int((out > AP_THRESH).sum())
    if N == 1000:
        np.savez(f"{OUT}/jaxon_field_peaks_{model}_N1000.npz", idx=idx, amps=amps, peak=out)
    for var, walls in [("field|percall_host", walls_h), ("field|device", walls_d)]:
        for r, w in enumerate(walls, 1):
            rows.append(dict(model=model, N=N, engine="jaxon_gpu", variant=var, repeat=r, warmup=False, wall_s=w,
                             compile_s=comp, n_fibers_fired=nf, device=str(dev),
                             device_kind=getattr(dev, "device_kind", "?")))
    json.dump(rows, open(f"{OUT}/time_jaxon_field_{model}.json", "w"), indent=1)
    print(f"TIME {model} N={N} jaxon field compile={comp:.2f}s host-median={np.median(walls_h):.4f}s "
          f"device-median={np.median(walls_d):.4f}s fired={nf}/{N}", flush=True)
print("JAXON_FIELD_DONE", model, flush=True)
