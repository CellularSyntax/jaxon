"""Stage 'prep' (jaxfibers.sqsh, GPU): lead field -> 51 compartment V_e for every fiber path of one cohort
nerve, AF currents, jaxon thresholds (field solve) for the pool, validation fibers with jaxon thresholds
(field solve AND AF injection), traces.  Usage: python prep_jx.py <model>"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jx_field import *  # noqa

model = sys.argv[1]
U = f"{TRACK}/results/{model}"
os.makedirs(U, exist_ok=True)
t00 = time.time()
dev = jax.devices("gpu")[0]
print(f"[prep] {model} nerve={NERVE} contact={CONTACT} device={dev} {getattr(dev, 'device_kind', '?')}", flush=True)

npz = np.load(f"{ROOT}/duke_Ves/{NERVE}/paths_Ve.npz")
pf, pl, vm = npz["paths_flat"], npz["path_lengths"], npz["Ve_mat"]
assert int(pl.sum()) == pf.shape[0]
off = np.concatenate([[0], np.cumsum(pl)])
cz = centers_m()
P = len(pl)
Ve_unit = np.zeros((P, N_COMP))
nnan = 0
for f in range(P):                      # same interpolation as experiments_v2/duke_loader.py
    a, b = off[f], off[f + 1]
    z = pf[a:b, 2]
    o = np.argsort(z)
    zs, v = z[o], vm[a:b, CONTACT][o]
    fin = np.isfinite(v)
    nnan += int((~fin).sum())
    if not fin.any():
        continue
    vf = np.interp(zs, zs[fin], v[fin])
    Ve_unit[f] = np.interp(cz, zs, vf)
sgn = -1.0 if np.median(Ve_unit[:, MID]) > 0 else 1.0     # cathodic primary phase
Ve_cath = sgn * Ve_unit                                    # mV per mA of cathodic amplitude
I_unit = af_current(Ve_cath)                               # nA per mA
print(f"[prep] P={P} NaN filled={nnan} sign={sgn} Ve_unit mid median={np.median(Ve_unit[:, MID]):.4g} mV/mA "
      f"AF sum check max|sum_k I_k|={np.abs(I_unit.sum(1)).max():.3e} nA/mA", flush=True)

f_field = jax.jit(jax.vmap(make_single(model, "field")))
f_af = jax.jit(jax.vmap(make_single(model, "af")))


def fires(fn, base, amps):
    return np.asarray(fn(jnp.asarray(amps[:, None] * base))) > AP_THRESH


# pool thresholds (jaxon field solve): doubling bracket, then 30 bisection steps
hi = np.full(P, 0.05)
ok = fires(f_field, Ve_cath, hi)
for it in range(25):
    if ok.all():
        break
    hi = np.where(ok, hi, 2 * hi)
    ok = fires(f_field, Ve_cath, hi)
lo = np.where(hi == 0.05, 0.0, hi / 2)
for it in range(30):
    mid = 0.5 * (lo + hi)
    fm = fires(f_field, Ve_cath, mid)
    hi, lo = np.where(fm, mid, hi), np.where(fm, lo, mid)
thr = np.where(ok, hi, np.nan)
fin = np.isfinite(thr)
A_ref = float(np.median(thr[fin]))
print(f"[prep] pool thresholds: finite {fin.sum()}/{P}, median {A_ref:.5g} mA, "
      f"IQR {np.nanpercentile(thr, 25):.4g}-{np.nanpercentile(thr, 75):.4g}, range {np.nanmin(thr):.4g}-{np.nanmax(thr):.4g} "
      f"({time.time() - t00:.1f} s)", flush=True)

# validation fibres: N_VAL quantiles of the finite threshold distribution
order = np.where(fin)[0][np.argsort(thr[fin])]
val_idx = order[np.round(np.linspace(0.02, 0.98, N_VAL) * (len(order) - 1)).astype(int)]
lo0, hi0 = 0.8 * thr[val_idx], 1.25 * thr[val_idx]
res = {}
for mode, fn, base in [("field", f_field, Ve_cath[val_idx]), ("af", f_af, I_unit[val_idx])]:
    lo, hi = lo0.copy(), hi0.copy()
    assert fires(fn, base, hi).all() and not fires(fn, base, lo).any(), f"bracket fails ({mode})"
    for it in range(N_BISECT):
        mid = 0.5 * (lo + hi)
        fm = fires(fn, base, mid)
        hi, lo = np.where(fm, mid, hi), np.where(fm, lo, mid)
    res[mode] = hi
thr_val_field, thr_val_af = res["field"], res["af"]

# traces at 1.05 / 0.95 x pool threshold (both modes)
fr_field = jax.jit(jax.vmap(make_single(model, "field", True)))
fr_af = jax.jit(jax.vmap(make_single(model, "af", True)))
tr = {}
for lab, fac in [("hi", 1.05), ("lo", 0.95)]:
    a = fac * thr[val_idx]
    tr[f"tr_field_{lab}"] = np.asarray(fr_field(jnp.asarray(a[:, None] * Ve_cath[val_idx]))[1])
    tr[f"tr_af_{lab}"] = np.asarray(fr_af(jnp.asarray(a[:, None] * I_unit[val_idx]))[1])

# whole-pool internal check: peaks at A_ref, field vs AF
pk_field = np.asarray(f_field(jnp.asarray(A_ref * Ve_cath)))
pk_af = np.asarray(f_af(jnp.asarray(A_ref * I_unit)))

np.savez(field_path(model), Ve_cath_unit=Ve_cath, I_unit=I_unit, thr_pool=thr, A_ref=A_ref, sign=sgn,
         val_idx=val_idx, val_lo0=lo0, val_hi0=hi0, thr_val_field=thr_val_field, thr_val_af=thr_val_af,
         pk_pool_field=pk_field, pk_pool_af=pk_af, **tr)
summ = dict(model=model, nerve=NERVE, contact=CONTACT, n_paths=P, nan_filled=nnan, sign=sgn,
            n_finite_thr=int(fin.sum()), A_ref_mA=A_ref,
            thr_pool_q25_mA=float(np.nanpercentile(thr, 25)), thr_pool_q75_mA=float(np.nanpercentile(thr, 75)),
            thr_pool_min_mA=float(np.nanmin(thr)), thr_pool_max_mA=float(np.nanmax(thr)),
            frac_pool_fire_at_Aref=float((pk_field > AP_THRESH).mean()),
            jaxon_field_vs_af_thr_maxreldiff=float(np.max(np.abs(thr_val_af - thr_val_field) / thr_val_field)),
            jaxon_field_vs_af_trace_maxabs_mV=float(max(np.abs(tr["tr_field_hi"] - tr["tr_af_hi"]).max(),
                                                        np.abs(tr["tr_field_lo"] - tr["tr_af_lo"]).max())),
            jaxon_field_vs_af_pool_peak_maxabs_mV=float(np.abs(pk_field - pk_af).max()),
            device=str(dev), device_kind=getattr(dev, "device_kind", "?"), wall_s=time.time() - t00)
json.dump(summ, open(f"{U}/prep.json", "w"), indent=1)
print("PREP", json.dumps(summ), flush=True)
