"""CPU reference in the paper's environment (jaxfibers.sqsh: NEURON 9.0.1 wheel + PyFibers 0.8.5, original MOD files).
(A) original PyFibers IntraStim run (extracellular inserted, trainIClamp, steady-state protocol)
(B) plain-NEURON replica (no extracellular, IClamp) built from the dumped template -> must reproduce (A).
Outputs: <OUT>/template_<model>.json, <OUT>/ref_<model>.npz, <OUT>/ref_summary.json
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyfibers import build_fiber, FiberModel, IntraStim
from neuron import h
import nrn_common as C

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
REL_TOL = 1e-4
summary = {"neuron_version": h.nrnversion(), "rel_tol": REL_TOL}

def bisect(fires, lo=0.001, hi=5.0):
    assert fires(hi) and not fires(lo), "bad bisection bounds"
    while (hi - lo) / hi > REL_TOL:
        mid = 0.5 * (lo + hi)
        if fires(mid): hi = mid
        else: lo = mid
    return hi

for model, fm in [("Sundt", FiberModel.SUNDT), ("Rattay", FiberModel.RATTAY)]:
    cfg = C.SCALING_CFG[model]
    fiber = build_fiber(fiber_model=fm, diameter=cfg["diameter"], n_nodes=cfg["n_nodes"],
                        temperature=37.0, passive_end_nodes=False)
    tpl = C.dump_template(fiber, f"{OUT}/template_{model}.json", model)
    probe = fiber.loc_index(0.5)
    assert probe == tpl["n_sections"] // 2, (probe, tpl["n_sections"])
    # (A) original PyFibers run at the scaling-benchmark stimulus
    fiber.record_vm()
    stim = IntraStim(dt=cfg["dt"], tstop=cfg["tstop"], istim_ind=probe,
                     clamp_kws=dict(delay=cfg["delay"], pw=cfg["pw"], dur=cfg["tstop"],
                                    freq=1000.0 / max(cfg["tstop"], 1.0), amp=1.0))
    stim.run_sim(stimamp=cfg["amp"], fiber=fiber, ap_detect_location=0.5, fail_on_end_excitation=False)
    tA = np.array(fiber.time); vA = np.array(fiber.vm[probe])
    def firesA(a):
        n_ap, _ = stim.run_sim(stimamp=a, fiber=fiber, ap_detect_location=0.5, fail_on_end_excitation=False)
        return n_ap > 0
    t0 = time.time(); thrA = bisect(firesA); tbA = time.time() - t0
    # (B) plain replica, same process / same NEURON / same (original) MOD files
    pop = C.build_population(tpl, 1, [cfg["amp"]], cfg, record_v=True, register_gids=False)
    tvec = h.Vector().record(h._ref_t)
    h.celsius = tpl["temperature"]
    def runB(a):
        pop["stims"][0].amp = a
        C.pyfibers_init(tpl["v_rest"], cfg["dt"])
        n = int(cfg["tstop"] / cfg["dt"])
        for _ in range(n): h.fadvance()
        return np.array(tvec), np.array(pop["vrec"][0])
    tB, vB = runB(cfg["amp"])
    firesB = lambda a: C.first_crossing(*runB(a)) is not None
    thrB = bisect(firesB)
    n = min(len(vA), len(vB))
    s = dict(probe=probe, n_steps_A=len(vA), n_steps_B=len(vB),
             max_abs_dV_A_vs_B_mV=float(np.max(np.abs(vA[:n] - vB[:n]))),
             spike_t_A_ms=C.first_crossing(tA, vA), spike_t_B_ms=C.first_crossing(tB, vB),
             peak_v_A=float(vA.max()), peak_v_B=float(vB.max()),
             threshold_A_pyfibers_nA=thrA, threshold_B_replica_nA=thrB,
             threshold_rel_diff_B_vs_A=(thrB - thrA) / thrA, bisect_time_A_s=tbA)
    summary[model] = s
    np.savez(f"{OUT}/ref_{model}.npz", tA=tA, vA=vA, tB=tB, vB=vB)
    print(model, json.dumps(s), flush=True)
    # release replica + fiber
    del pop
json.dump(summary, open(f"{OUT}/ref_summary.json", "w"), indent=1)
print("REF_DONE", flush=True)
