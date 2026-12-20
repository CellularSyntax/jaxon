"""Shared helpers: replicate a PyFibers Sundt/Rattay fiber in plain NEURON (no `extracellular`).

The template JSON is dumped from a PyFibers-0.8.5-built fiber (pyfibers_ref.py) and contains the
exact per-section geometry, cable parameters, mechanism parameters and ion reversal potentials.
Replicas are built through a generated HOC template (fast for 1e5 fibers x 51 sections).
"""
import json
import numpy as np
from neuron import h

# Mechanism parameters copied from the PyFibers fiber (everything else = MOD defaults).
MECH_PARAMS = {
    "nahh": ["gnabar", "ishift", "mshift", "hshift"],
    "borgkdr": ["gkdrbar"],
    "pas": ["g", "e"],
    "RattayAberham": ["gnabar", "gkbar", "gl", "el"],
}
ION_VARS = {"na": ["ena"], "k": ["ek"]}

SCALING_CFG = {  # experiments_v2/scaling.py MODEL_REGISTRY (paper scaling benchmark)
    "Sundt":  dict(diameter=0.8, n_nodes=51, dt=0.005, tstop=10.0, amp=0.5, delay=1.0, pw=0.5),
    "Rattay": dict(diameter=0.8, n_nodes=51, dt=0.005, tstop=10.0, amp=0.5, delay=1.0, pw=0.2),
}
T_INIT_SS, DT_INIT_SS = -200.0, 5.0    # PyFibers Stimulation defaults
AP_THRESH = -30.0                      # PyFibers default ap_detect_threshold


def dump_template(fiber, path, model):
    secs = list(fiber.sections)
    out = dict(model=model, v_rest=float(fiber.v_rest), temperature=float(fiber.temperature),
               n_sections=len(secs), sections=[])
    for s in secs:
        ps = s.psection()
        d = dict(L=s.L, diam=s.diam, nseg=s.nseg, Ra=s.Ra, cm=s.cm, mechs={}, ions={})
        for m, plist in MECH_PARAMS.items():
            if m in ps["density_mechs"]:
                d["mechs"][m] = {p: float(ps["density_mechs"][m][p][0]) for p in plist}
        for ion, vl in ION_VARS.items():
            if ion in ps["ions"]:
                d["ions"].update({v: float(ps["ions"][ion][v][0]) for v in vl})
        d["parent"] = None
        out["sections"].append(d)
    # topology: PyFibers connects node i (0-end) to node i-1 (1-end); verify
    for i, s in enumerate(secs):
        sr = s.trueparentseg()
        if i == 0:
            assert sr is None, "unexpected parent of first section"
        else:
            assert sr.sec == secs[i - 1] and abs(sr.x - 1.0) < 1e-12, f"unexpected topology at {i}"
            assert abs(s.orientation()) < 1e-12
    json.dump(out, open(path, "w"), indent=1)
    return out


def _fmt(x):
    return repr(float(x))


_TEMPLATES = {}


def define_template(tpl, name="FiberRep"):
    """Generate + load a HOC template replicating the PyFibers fiber section-by-section (cached)."""
    if name in _TEMPLATES:
        return _TEMPLATES[name]
    n = tpl["n_sections"]
    lines = [f"begintemplate {name}", "public sec", f"create sec[{n}]", "proc init() { local i"]
    for i, d in enumerate(tpl["sections"]):
        body = [f"L={_fmt(d['L'])}", f"diam={_fmt(d['diam'])}", f"nseg={int(d['nseg'])}",
                f"Ra={_fmt(d['Ra'])}", f"cm={_fmt(d['cm'])}"]
        for m, pv in d["mechs"].items():
            body.append(f"insert {m}")
            for p, v in pv.items():
                body.append(f"{p}_{m}={_fmt(v)}")
        for v, val in d["ions"].items():
            body.append(f"{v}={_fmt(val)}")
        lines.append(f"  sec[{i}] {{ " + " ".join(body) + " }")
    lines.append(f"  for i=1,{n-1} connect sec[i](0), sec[i-1](1)")
    lines += ["}", f"endtemplate {name}"]
    src = "\n".join(lines)
    assert h(src) == 1, "HOC template definition failed"
    _TEMPLATES[name] = getattr(h, name)
    return _TEMPLATES[name]


def build_population(tpl, n, amps, cfg, record_v=False, register_gids=True):
    """n replica fibers, IClamp at middle section (index n_sections//2), NetCon spike detector there."""
    Rep = define_template(tpl, name="Rep" + tpl["model"])
    mid = tpl["n_sections"] // 2
    pc = h.ParallelContext()
    fibers, stims, ncs, vrec = [], [], [], []
    for i in range(n):
        f = Rep()
        sec = f.sec[mid]
        st = h.IClamp(sec(0.5))
        st.delay, st.dur, st.amp = cfg["delay"], cfg["pw"], float(amps[i])
        nc = h.NetCon(sec(0.5)._ref_v, None, sec=sec)
        nc.threshold = AP_THRESH
        if register_gids:
            pc.set_gid2node(i, pc.id())
            pc.cell(i, nc)
        if record_v:
            v = h.Vector()
            v.record(sec(0.5)._ref_v)
            vrec.append(v)
        fibers.append(f); stims.append(st); ncs.append(nc)
    return dict(fibers=fibers, stims=stims, ncs=ncs, vrec=vrec, mid=mid, pc=pc)


def pyfibers_init(v_rest, dt):
    """PyFibers protocol: finitialize(v_rest), steady state t=-200..0 at dt=5, then t=0, dt, fcurrent."""
    h.finitialize(v_rest)
    h.t = -abs(T_INIT_SS)
    h.dt = DT_INIT_SS
    while h.t < 0:
        h.fadvance()
    h.dt = dt
    h.t = 0
    h.fcurrent()
    h.frecord_init()


def first_crossing(t, v, thr=AP_THRESH):
    v = np.asarray(v); t = np.asarray(t)
    idx = np.nonzero((v[:-1] < thr) & (v[1:] >= thr))[0]
    if len(idx) == 0:
        return None
    k = idx[0]
    return float(t[k] + (thr - v[k]) * (t[k + 1] - t[k]) / (v[k + 1] - v[k]))
