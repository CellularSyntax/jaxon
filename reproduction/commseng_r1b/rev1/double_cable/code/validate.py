"""Step 1: verify the single-cable (V_pax := V_e) MRG reduction and measure threshold differences.

T1 gauge test      : spatially uniform V_e step -> node V_m must be unchanged (all models).
T2 identity test   : periaxonal layer inactive -> double cable with short-circuited myelin must equal the
                     single cable with axolemma-only internodes (traces + thresholds, 9 diameters).
T3 intracellular   : centre-node current injection (0.1 ms) thresholds, dc vs sc_area vs sc_jaxley.
T4 extracellular   : the paper's MRG validation grid (9 diameters x 8 pulse shapes x 6 PWs, point source
                     1 mm above the centre node, sigma 0.3 S/m), thresholds for dc / sc_area / sc_jaxley;
                     dc is also compared to the stored paper values (outputs/mrg_validation/data_mrg_sd.json).
T5 conduction velocity (package method: 1.3x mono_c 0.1 ms threshold, centre node vs node 2).
Writes to $DC_OUT/validation/.
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = os.environ.get("DC_ROOT", _ARCHIVE_ROOT)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jaxfibers.fibers.mrg import _mrg_geometry, node_indices, section_centers_um, V_REST
from jaxfibers.stim.extracellular import point_source_potentials_mV
from jaxfibers.channels.mrg_axnode import AxnodeMyel
from experiments_v2.utils import PULSES, make_pulse_array
import sc_model as SC

OUT = Path(os.environ.get("DC_OUT", f"{ROOT}/rev1/double_cable/results")) / "validation"
OUT.mkdir(parents=True, exist_ok=True)
DT, TSTOP, DELAY, N_NODES, SRC_H = 0.005, 8.0, 1.0, 21, 1000.0
N_STEPS = int(TSTOP / DT)
DIAMS = [5.7, 7.3, 8.7, 10.0, 11.5, 12.8, 14.0, 15.0, 16.0]
PWS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
KEYS = list(PULSES.keys())
MODELS = ["dc", "sc_area", "sc_jaxley"]
QUICK = os.environ.get("DC_QUICK", "0") == "1"
if QUICK:
    DIAMS, PWS = [5.7, 10.0], [0.1, 0.5]
print("[validate] devices", jax.devices(), "quick", QUICK, flush=True)


def setup(D):
    g = _mrg_geometry(D, N_NODES)
    nodes = node_indices(g)
    centers = np.array(section_centers_um(g))
    mid = nodes[len(nodes) // 2]
    Ve_unit = np.array(point_source_potentials_mV(list(centers), src_x_um=0., src_y_um=SRC_H,
                                                  src_z_um=float(centers[mid]), i0_mA=-1.0))
    isn = np.asarray(g.is_node, bool)
    (a_m, b_m), (a_h, b_h), (a_mp, b_mp), (a_s, b_s) = AxnodeMyel._alpha_beta(jnp.float64(V_REST), 37.0)
    s0 = tuple(jnp.asarray(np.where(isn, float(a / (a + b)), 0.0))
               for a, b in ((a_m, b_m), (a_h, b_h), (a_mp, b_mp), (a_s, b_s)))
    return g, nodes, centers, mid, jnp.asarray(Ve_unit), s0


_runners = {}


def runner(pin_all, intra=False):
    """jit(vmap) over configs: (fs, s0, Ve_unit, amps[B], shapes[B,T], cur_vec) -> (vmax[B,n], tr[B,T,k])."""
    key = (pin_all, intra)
    if key not in _runners:
        def one(fs, s0, Ve_unit, amp, shape, cur_vec, rec, bias):
            if intra:
                return SC.run_peak(fs, s0, None, shape, DT, pin_all, i_intra_vec=cur_vec * amp, rec_nodes=rec,
                                   bias=bias)[0::2]
            return SC.run_peak(fs, s0, Ve_unit * (amp / -1.0), shape, DT, pin_all, rec_nodes=rec, bias=bias)[0::2]
        _runners[key] = jax.jit(jax.vmap(one, in_axes=(None, None, None, 0, 0, None, None, None)))
    return _runners[key]


def bisect(fires_fn, sign, lo_mag=5.0, hi_mag=1e-5, n_iter=26, max_expand=10):
    """Vectorised log-bisection.  fires_fn(amps[B]) -> bool[B].  Returns thresholds (signed) [B]."""
    B = len(sign)
    lo = np.full(B, lo_mag); hi = np.full(B, hi_mag)
    ok = fires_fn(sign * lo)
    for _ in range(max_expand):
        if ok.all():
            break
        lo = np.where(ok, lo, lo * 2.0)
        ok = fires_fn(sign * lo)
    bad_hi = fires_fn(sign * hi)
    for _ in range(n_iter):
        mid = np.sqrt(lo * hi)
        f = fires_fn(sign * mid)
        lo = np.where(f, mid, lo); hi = np.where(f, hi, mid)
    thr = sign * np.sqrt(lo * hi)
    return np.where(ok & ~bad_hi, thr, np.nan)


def main():
    t0 = time.time()
    tests = {}
    stored = json.load(open(f"{ROOT}/outputs/mrg_validation/data_mrg_sd.json"))
    stored_cv = json.load(open(f"{ROOT}/outputs/mrg_validation/data_mrg_cv.json"))

    # ---------------- T1 gauge + T2 identity (traces), D = 5.7 and 10
    rec_all = None
    for D in [5.7, 10.0]:
        g, nodes, centers, mid, Ve_unit, s0 = setup(D)
        n = g.n_comp
        rec_all = jnp.arange(n)
        mono = jnp.asarray(make_pulse_array("mono_c", 0.5, N_STEPS, DT, DELAY))
        for m in MODELS:
            fs = SC.fiber_statics(g, DT, m)
            r = runner(SC.PIN_ALL[m])
            bz = SC.bias_nA(fs, m)
            uni = jnp.full(n, 50.0)
            _, tr_u = r(fs, s0, uni, jnp.array([-1.0]), mono[None], jnp.zeros(n), rec_all, bz)
            _, tr_0 = r(fs, s0, uni, jnp.array([0.0]), mono[None], jnp.zeros(n), rec_all, bz)
            dmax = float(jnp.max(jnp.abs(tr_u - tr_0)))
            tests[f"T1_gauge_uniform50mV_D{D}_{m}_max_abs_dVm_mV"] = dmax
            # T0 rest stability: 40 ms without any stimulus, with and without the rest-balancing bias
            long0 = jnp.zeros((1, 8000))
            for bal in (False, True):
                b0 = SC.bias_nA(fs, m, balance=bal)
                vmx, _ = r(fs, s0, uni, jnp.array([0.0]), long0, jnp.zeros(n), rec_all[:1], b0)
                tests[f"T0_rest40ms_D{D}_{m}_balance{int(bal)}_max_node_Vm_mV"] = float(
                    jnp.max(jnp.where(jnp.asarray(g.is_node), vmx[0], -jnp.inf)))
        for amp in (-0.3, -1.5):
            pk = jnp.asarray(make_pulse_array("mono_c", 0.1, N_STEPS, DT, DELAY))
            fa = SC.fiber_statics(g, DT, "dc_myelin_short"); fb = SC.fiber_statics(g, DT, "sc_axolemma_only")
            z0 = jnp.zeros(n)
            _, ta = runner(False)(fa, s0, Ve_unit, jnp.array([amp]), pk[None], jnp.zeros(n), rec_all, z0)
            _, tb = runner(True)(fb, s0, Ve_unit, jnp.array([amp]), pk[None], jnp.zeros(n), rec_all, z0)
            tests[f"T2_identity_D{D}_amp{amp}_max_abs_dVm_mV"] = float(jnp.max(jnp.abs(ta - tb)))
            tests[f"T2_identity_D{D}_amp{amp}_peak_Vm_mV"] = float(jnp.max(ta))
    print("[T1/T2]", json.dumps(tests, indent=1), flush=True)

    rows_grid, rows_intra, rows_cv, rows_id = [], [], [], []
    for D in DIAMS:
        g, nodes, centers, mid, Ve_unit, s0 = setup(D)
        n = g.n_comp
        nodes_j = jnp.asarray(nodes)
        is_node = jnp.asarray(g.is_node)
        cfg = [(k, pw) for k in KEYS for pw in PWS]
        shapes = jnp.asarray(np.stack([make_pulse_array(k, pw, N_STEPS, DT, DELAY) for k, pw in cfg]))
        sign = np.array([np.sign(PULSES[k].lo) for k, _ in cfg])
        zero = jnp.zeros(n)

        def ext_fires(fs, pin, bz):
            r = runner(pin)
            def f(amps):
                vmax, _ = r(fs, s0, Ve_unit, jnp.asarray(amps), shapes, zero, nodes_j[:1], bz)
                return np.asarray(jnp.max(jnp.where(is_node[None], vmax, -jnp.inf), axis=1) > -30.0)
            return f

        # T2 thresholds (mono_c 0.1 ms) for the identity pair
        i01 = [i for i, (k, pw) in enumerate(cfg) if k == "mono_c" and pw == 0.1]
        thr_id = {}
        for m in ("dc_myelin_short", "sc_axolemma_only"):
            fs = SC.fiber_statics(g, DT, m)
            r = runner(SC.PIN_ALL[m])
            sh1 = shapes[jnp.asarray(i01)]
            def f1(amps, fs=fs, r=r):
                vmax, _ = r(fs, s0, Ve_unit, jnp.asarray(amps), sh1, zero, nodes_j[:1], zero)
                return np.asarray(jnp.max(jnp.where(is_node[None], vmax, -jnp.inf), axis=1) > -30.0)
            thr_id[m] = float(bisect(f1, np.array([-1.0]))[0])
        rows_id.append(dict(D=D, thr_dc_myelin_short=thr_id["dc_myelin_short"],
                            thr_sc_axolemma_only=thr_id["sc_axolemma_only"],
                            rel_diff=(thr_id["sc_axolemma_only"] / thr_id["dc_myelin_short"] - 1)))

        thr = {}
        for m in MODELS:
            fs = SC.fiber_statics(g, DT, m)
            t1 = time.time()
            thr[m] = bisect(ext_fires(fs, SC.PIN_ALL[m], SC.bias_nA(fs, m)), sign)
            print(f"[T4] D={D} {m} done in {time.time()-t1:.0f}s", flush=True)
        for i, (k, pw) in enumerate(cfg):
            st = stored.get(str(D), {}).get(k, {}).get(str(pw), {})
            rows_grid.append(dict(D=D, shape=k, pw_ms=pw,
                                  thr_dc=thr["dc"][i], thr_sc_area=thr["sc_area"][i],
                                  thr_sc_jaxley=thr["sc_jaxley"][i],
                                  paper_jax=st.get("jax", np.nan), paper_pyfibers=st.get("pyfibers", np.nan)))

        # T3 intracellular (centre node, 0.1 ms, nA); fires = AP reaches node 2 and node N-3
        cur = jnp.zeros(n).at[mid].set(1.0)
        sh_i = jnp.asarray(make_pulse_array("mono_c", 0.1, N_STEPS, DT, DELAY))[None]
        rec = jnp.asarray([nodes[2], nodes[-3]])
        for m in MODELS:
            fs = SC.fiber_statics(g, DT, m)
            ri = runner(SC.PIN_ALL[m], intra=True)
            def fi(amps, fs=fs, ri=ri, bz=SC.bias_nA(fs, m)):
                vmax, _ = ri(fs, s0, Ve_unit, jnp.asarray(amps), sh_i.repeat(len(amps), 0), cur, rec, bz)
                return np.asarray(jnp.minimum(vmax[:, nodes[2]], vmax[:, nodes[-3]]) > -30.0)
            ti = float(bisect(fi, np.array([1.0]), lo_mag=50.0, hi_mag=1e-8, n_iter=34)[0])
            rows_intra.append(dict(D=D, model=m, thr_nA=ti))

        # T5 CV: extracellular 1.3x mono_c 0.1 ms threshold, peak times centre vs node 2 (package method)
        t_steps = (np.arange(N_STEPS) + 1) * DT
        onset = int(DELAY / DT)
        k_ctr, k_end = len(nodes) // 2, 2
        dist = abs(centers[nodes[k_ctr]] - centers[nodes[k_end]])
        for m in MODELS:
            fs = SC.fiber_statics(g, DT, m)
            i_m = i01[0]
            amp = 1.3 * thr[m][i_m]
            _, tr = runner(SC.PIN_ALL[m])(fs, s0, Ve_unit, jnp.array([amp]), shapes[i_m][None], zero,
                                          jnp.asarray([nodes[k_ctr], nodes[k_end]]), SC.bias_nA(fs, m))
            tr = np.asarray(tr[0])
            tc = t_steps[onset + int(np.argmax(tr[onset:, 0]))]
            te = t_steps[onset + int(np.argmax(tr[onset:, 1]))]
            # sub-step: first rising crossing of 0 mV, linear interpolation
            def cross(v):
                j = np.where((v[onset:-1] < 0) & (v[onset + 1:] >= 0))[0]
                if len(j) == 0:
                    return np.nan
                j = j[0] + onset
                return t_steps[j] + DT * (0 - v[j]) / (v[j + 1] - v[j])
            cv_peak = dist / abs(te - tc) * 1e-3 if te != tc else np.nan
            cv_x = dist / abs(cross(tr[:, 1]) - cross(tr[:, 0])) * 1e-3
            rows_cv.append(dict(D=D, model=m, cv_peak_m_s=cv_peak, cv_cross0_m_s=cv_x,
                                paper_cv_jax=stored_cv.get(str(D), {}).get("jax", np.nan)))
        print(f"[D={D}] done  t={time.time()-t0:.0f}s", flush=True)

    # T6 cohort pulse (biphasic_asym 0.5 ms + 2.0 ms at 1/4), D = 5.7 um, cohort activation criterion
    #    (AP at both end nodes), current-distance relation for a point source at height H above the centre node
    rows_cd = []
    g, nodes, centers, mid, _, s0 = setup(5.7)
    n = g.n_comp
    tt = (np.arange(N_STEPS) + 1) * DT
    pc = np.zeros(N_STEPS); pc[(tt >= DELAY) & (tt < DELAY + 0.5)] = 1.0; pc[(tt >= DELAY + 0.5) & (tt < DELAY + 2.5)] = -0.25
    ends = jnp.asarray([nodes[0], nodes[-1]])
    for H in [100.0, 250.0, 500.0, 1000.0, 2000.0]:
        Vh = jnp.asarray(point_source_potentials_mV(list(centers), src_x_um=0., src_y_um=H,
                                                    src_z_um=float(centers[mid]), i0_mA=-1.0))
        e = dict(H_um=H)
        for m in MODELS:
            fs = SC.fiber_statics(g, DT, m); r = runner(SC.PIN_ALL[m]); bz = SC.bias_nA(fs, m)
            def fc(amps, fs=fs, r=r, bz=bz, Vh=Vh):
                vmax, _ = r(fs, s0, Vh, jnp.asarray(amps), jnp.asarray(pc)[None].repeat(len(amps), 0),
                            jnp.zeros(n), ends, bz)
                return np.asarray(jnp.minimum(vmax[:, nodes[0]], vmax[:, nodes[-1]]) > -30.0)
            e[f"thr_{m}"] = float(bisect(fc, np.array([-1.0]), lo_mag=5.0, hi_mag=1e-6)[0])
        e["ratio_sc_area"] = e["thr_sc_area"] / e["thr_dc"]; e["ratio_sc_jaxley"] = e["thr_sc_jaxley"] / e["thr_dc"]
        rows_cd.append(e); print("[T6]", e, flush=True)

    import csv
    for name, rows in (("thresholds_grid.csv", rows_grid), ("thresholds_intracellular.csv", rows_intra),
                       ("cv.csv", rows_cv), ("identity_thresholds.csv", rows_id),
                       ("cohort_pulse_current_distance.csv", rows_cd)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    g = np.array([[r["thr_dc"], r["paper_jax"], r["paper_pyfibers"], r["thr_sc_area"], r["thr_sc_jaxley"]]
                  for r in rows_grid], float)
    ok = np.all(np.isfinite(g), axis=1)
    rel = lambda a, b: 100 * (np.abs(a) / np.abs(b) - 1)
    summ = dict(tests=tests, n_grid=int(len(rows_grid)), n_grid_finite=int(ok.sum()),
                dc_vs_paper_jax_maxabs_pct=float(np.max(np.abs(rel(g[ok, 0], g[ok, 1])))),
                dc_vs_paper_jax_median_pct=float(np.median(rel(g[ok, 0], g[ok, 1]))),
                dc_vs_pyfibers_median_pct=float(np.median(rel(g[ok, 0], g[ok, 2]))),
                dc_vs_pyfibers_maxabs_pct=float(np.max(np.abs(rel(g[ok, 0], g[ok, 2])))),
                sc_area_vs_dc_pct_quantiles=[float(x) for x in np.percentile(rel(g[ok, 3], g[ok, 0]), [0, 25, 50, 75, 100])],
                sc_jaxley_vs_dc_pct_quantiles=[float(x) for x in np.percentile(rel(g[ok, 4], g[ok, 0]), [0, 25, 50, 75, 100])],
                identity_rel_diff_max=float(max(abs(r["rel_diff"]) for r in rows_id)),
                cohort_pulse_current_distance=rows_cd, intracellular=rows_intra, cv=rows_cv, identity=rows_id,
                i_net_rest_mA_cm2=SC.I_NET_REST,
                wall_s=time.time() - t0, devices=str(jax.devices()), quick=QUICK)
    json.dump(summ, open(OUT / "validation_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    print("VALIDATION_OK", flush=True)


if __name__ == "__main__":
    main()
