"""jaxon single-cable field-driven forward pass (Sundt / Rattay) built from the library's own pieces:
jaxfibers.stim.batch_solve_generic step functions + extracellular_coupled._be_step (the coupled
(V_i, V_pax) backward-Euler block-Thomas solve; for unmyelinated fibers every compartment is a node,
so V_pax is pinned to V_e = the 'extracellular solve').  V_e(t) = pulse[s] * Ve_comb is formed inside the
scan (as batch_solve._integrate_one_fiber_m_max_fd does for the cohort MRG path).
mode='field': imposed V_e.  mode='af': V_e = 0 and per-compartment injected current pulse[s] * I_comb (nA).
Returns peak V_m at the middle compartment (and optionally the full V_m(mid) trace).
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import sys
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, _ARCHIVE_ROOT)
from common_af import *  # noqa
from jaxfibers.stim.extracellular_coupled import arrays_from_geometry, _be_step
from jaxfibers.stim.batch_solve_generic import _MODEL_REGISTRY
from jaxfibers.fibers.sundt import _sundt_geometry
from jaxfibers.fibers.rattay import _rattay_geometry


def make_single(model, mode="field", record=False):
    M = _MODEL_REGISTRY[model.lower()]
    gfn = _sundt_geometry if model == "Sundt" else _rattay_geometry
    geom = gfn(D_UM, N_COMP, L_UM)
    s = arrays_from_geometry(geom, DT)
    has_ch = s["is_node"]
    assert bool(np.all(np.asarray(has_ch))), "single cable: every compartment must be a node"
    pulse = jnp.asarray(pulse_seq())
    pulse_prev = jnp.concatenate([jnp.zeros(1), pulse[:-1]])
    step_fn, v_rest = M["step_fn"], float(M["v_rest"])
    assert v_rest == V_REST[model], (v_rest, V_REST[model])
    st0 = M["state0_fn"](has_ch)
    n = N_COMP
    zeros = jnp.zeros(n, dtype=jnp.float64)

    def single(X):
        def step(carry, k):
            Vi, Vp, st, pk = carry
            Vm = Vi - Vp
            g, i_ion, st2 = step_fn(Vm, st, DT, s["A_in_cm2"], has_ch)
            if mode == "field":
                ve, vep = pulse[k] * X, pulse_prev[k] * X
            else:
                ve, vep = zeros, zeros
                i_ion = i_ion - pulse[k] * X          # positive X depolarizes
            Vi2, Vp2 = _be_step(Vi, Vp, ve, vep, g, i_ion,
                                s["Cm_dt"], s["Cmy_dt"], s["gmy"],
                                s["Gi_diag"], s["Gp_diag"], s["Up"], s["Low"], s["is_node"])
            vmid = Vi2[MID] - Vp2[MID]
            return (Vi2, Vp2, st2, jnp.maximum(pk, vmid)), (vmid if record else None)

        init = (jnp.full(n, v_rest, dtype=jnp.float64), jnp.zeros(n, dtype=jnp.float64), st0,
                jnp.asarray(-1e9, dtype=jnp.float64))
        (_, _, _, pk), tr = jax.lax.scan(step, init, jnp.arange(NSTEP))
        return (pk, tr) if record else pk

    return single
