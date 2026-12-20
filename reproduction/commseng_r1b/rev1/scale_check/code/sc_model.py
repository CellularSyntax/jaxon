"""Opt-in single-cable reduction of the jaxfibers MRG double cable (rev1 / double_cable track).

Nothing in the jaxfibers package is modified.  The reduction re-uses the package's coupled
backward-Euler step (`extracellular_coupled._be_step`) and its 2x2 block-Thomas solver; it only
changes WHICH periaxonal rows are pinned to V_e and the internodal membrane parameters.

Double cable (package, "dc")
    nodes      : V_pax := V_e (pinned row), axolemma = nodal channels, C = 2 uF/cm2 * A_in
    internodes : V_pax is a state; axolemma (C_ax = 2 uF/cm2 * A_in, G_ax = g_pas * A_in) between V_i and
                 V_pax; myelin (C_my = xc * A_out, G_my = xg * A_out) between V_pax and V_e; periaxonal
                 axial conductance G_p between neighbouring periaxonal nodes.

Single cable (V_pax := V_e everywhere)
    every periaxonal row is pinned to V_e (so G_p carries no current) and the internodal transverse path is
    the SERIES combination of axolemma and myelin (finite-impedance single cable, cf. Richardson, McIntyre &
    Grill 2000, Med Biol Eng Comput 38:438, model B):

    "sc_area"   (primary)  C_eff = C_ax*C_my/(C_ax+C_my),  G_eff = G_ax*G_my/(G_ax+G_my) with the TOTAL
                           compartment admittances, i.e. axolemma on the inner (axon) area A_in = pi*d_ax*L and
                           myelin on the outer (fibre) area A_out = pi*D*L, exactly the elements of the double
                           cable.  This is the double cable with the periaxonal axial pathway removed and the
                           axolemma-myelin junction collapsed.  Leak reversal unchanged (V_rest = -80 mV).
    "sc_jaxley" (sensitivity) the per-unit-area series values that jaxfibers.fibers.mrg already stores for its
                           Jaxley single-cable cell (cm_uF_cm2 = 1/(1/2 + 1/xc), gleak = 1/(1/g_pas + 1/xg)),
                           applied on the inner area A_in (ignores the D/d_ax area ratio -> myelin admittance
                           smaller by d_ax/D).

    Nodes are identical in all variants, except for a rest-balancing bias (see I_NET_REST below): the MRG node
    is not at equilibrium at -80 mV on its own (net ionic current -1.37 uA/cm2 with steady-state gates).  In the
    double cable this is absorbed by the internodal axolemma leak through the periaxonal space; in the single
    cable the internodal path is myelin-limited, the residual current is not absorbed and the fibre fires
    spontaneously.  SC variants therefore add a constant nodal bias -I_NET_REST (equivalent to moving the nodal
    leak reversal E_L from -90 to -90.196 mV) so that -80 mV is an equilibrium.  balance=False disables it.

Test-only variants
    "dc_myelin_short"   double cable with G_my -> 1e12 uS (myelin short-circuited: V_pax ~= V_e)
    "sc_axolemma_only"  single cable with C_eff = C_ax, G_eff = G_ax (no myelin)
    These two must agree to solver precision (periaxonal layer inactive).
"""
from __future__ import annotations

import contextlib
import numpy as np
import jax
import jax.numpy as jnp
from jaxley.solver_gate import solve_gate_exponential

jax.config.update("jax_enable_x64", True)

from jaxfibers.stim.extracellular_coupled import _be_step
from jaxfibers.stim import batch_solve as _bs
from jaxfibers.stim.batch_solve import FiberStatics, build_fiber_statics
from jaxfibers.channels.mrg_axnode import AxnodeMyel
from jaxfibers.fibers.mrg import V_REST, CM_AXON, G_PAS_MYSA, G_PAS_FLUT, G_PAS_STIN

_GNABAR, _GNAPBAR, _GKBAR, _GL = 3.0, 0.01, 0.08, 0.007
_ENA, _EK, _EL, _CELSIUS = 50.0, -90.0, -90.0, 37.0
_STYPE_GP = {"node": 0.0, "mysa": G_PAS_MYSA, "flut": G_PAS_FLUT, "stin": G_PAS_STIN}

VARIANTS = ("dc", "sc_area", "sc_jaxley", "dc_myelin_short", "sc_axolemma_only")
PIN_ALL = {"dc": False, "dc_myelin_short": False,
           "sc_area": True, "sc_jaxley": True, "sc_axolemma_only": True}


def _i_net_rest(v=V_REST):
    """Net nodal ionic current density (mA/cm2) at v with steady-state gates."""
    ab = [(float(a), float(b)) for a, b in AxnodeMyel._alpha_beta(jnp.float64(v), _CELSIUS)]
    m, h, mp, s = [a / (a + b) for a, b in ab]
    return (_GNABAR * m ** 3 * h * (v - _ENA) + _GNAPBAR * mp ** 3 * (v - _ENA)
            + _GKBAR * s * (v - _EK) + _GL * (v - _EL))


I_NET_REST = _i_net_rest()


def bias_nA(fs, variant, balance=True):
    """Constant nodal bias current (nA, subtracted from i_ion) for rest balancing of pinned variants."""
    if not (balance and PIN_ALL[variant]):
        return jnp.zeros_like(fs.A_in_cm2)
    return jnp.where(fs.is_node, I_NET_REST * fs.A_in_cm2 * 1e6, 0.0)


def _areas(geom):
    L = np.asarray(geom.length_um, float)
    din = np.asarray(geom.diam_um, float)
    dout = np.full_like(din, float(geom.diameter))
    return np.pi * din * L * 1e-8, np.pi * dout * L * 1e-8          # cm^2


def membrane_params(geom, variant):
    """Per-compartment (C [nF], G [uS]) of the transverse path that the solver's membrane row sees."""
    isn = np.asarray(geom.is_node, bool)
    A_in, A_out = _areas(geom)
    gpas = np.array([_STYPE_GP[s] for s in geom.section_type])
    C_ax = CM_AXON * A_in * 1e3
    G_ax = gpas * A_in * 1e6
    C_my = np.where(isn, 1.0, np.asarray(geom.xc_myelin_uF_cm2, float) * A_out * 1e3)
    G_my = np.where(isn, 1.0, np.asarray(geom.xg_myelin_S_cm2, float) * A_out * 1e6)
    if variant in ("dc", "dc_myelin_short", "sc_axolemma_only"):
        return C_ax, G_ax
    if variant == "sc_area":
        C = np.where(isn, C_ax, C_ax * C_my / (C_ax + C_my))
        G = np.where(isn, 0.0, G_ax * G_my / (G_ax + G_my))
        return C, G
    if variant == "sc_jaxley":
        C = np.asarray(geom.cm_uF_cm2, float) * A_in * 1e3       # 2 at nodes, 1/(1/2+1/xc) internodes
        G = np.asarray(geom.gleak_S_cm2, float) * A_in * 1e6     # 0 at nodes, series per-area internodes
        return C, G
    raise ValueError(variant)


def fiber_statics(geom, dt, variant="dc") -> FiberStatics:
    """FiberStatics for one fibre under `variant`.  'dc' is exactly the package's build_fiber_statics."""
    fs = build_fiber_statics(geom, dt)
    if variant == "dc":
        return fs
    isn = np.asarray(geom.is_node, bool)
    A_in, _ = _areas(geom)
    if variant == "dc_myelin_short":
        return fs._replace(gmy=jnp.asarray(np.where(isn, 0.0, 1e12)))
    C, G = membrane_params(geom, variant)
    Up = np.array(fs.Up); Low = np.array(fs.Low)
    Up[:, 1, 1] = 0.0; Low[:, 1, 1] = 0.0                     # no periaxonal axial current
    return fs._replace(
        Cm_dt=jnp.asarray(C / dt),
        g_pas=jnp.asarray(G / (A_in * 1e6)),                   # integrator multiplies by A_in*1e6
        Cmy_dt=jnp.zeros_like(fs.Cmy_dt), gmy=jnp.zeros_like(fs.gmy),
        Gp_diag=jnp.zeros_like(fs.Gp_diag), Up=jnp.asarray(Up), Low=jnp.asarray(Low))


def stack_statics(geoms, dt, variant="dc") -> FiberStatics:
    sts = [fiber_statics(g, dt, variant) for g in geoms]
    return FiberStatics(*[jnp.stack([getattr(s, f) for s in sts]) for f in FiberStatics._fields])


def _membrane(fs, Vm, st, dt):
    M, H, MP, S = st
    (a_m, b_m), (a_h, b_h), (a_mp, b_mp), (a_s, b_s) = AxnodeMyel._alpha_beta(Vm, _CELSIUS)
    M2 = solve_gate_exponential(M, dt, a_m, b_m)
    H2 = solve_gate_exponential(H, dt, a_h, b_h)
    MP2 = solve_gate_exponential(MP, dt, a_mp, b_mp)
    S2 = solve_gate_exponential(S, dt, a_s, b_s)
    g_na = _GNABAR * M2 ** 3 * H2
    g_nap = _GNAPBAR * MP2 ** 3
    g_k = _GKBAR * S2
    A_in = fs.A_in_cm2
    g_pas_us = fs.g_pas * A_in * 1e6
    g_node = (g_na + g_nap + g_k + _GL) * A_in * 1e6
    i_node = ((g_na + g_nap) * (Vm - _ENA) + g_k * (Vm - _EK) + _GL * (Vm - _EL)) * A_in * 1e6
    i_pas = g_pas_us * (Vm - V_REST)
    g_eff = jnp.where(fs.is_node, g_node, g_pas_us)
    i_ion = jnp.where(fs.is_node, i_node, i_pas)
    return g_eff, i_ion, (M2, H2, MP2, S2)


# ---------------------------------------------------------------- cohort path (m_max, Ve_seq)
def _one_fiber_m_max(fs, state0, Ve_seq, dt, pin_all, bias=None):
    """Copy of batch_solve._integrate_one_fiber_m_max, except that the periaxonal pin mask passed to
    _be_step is all-True when pin_all (single cable)."""
    n = fs.is_node.shape[0]
    T = Ve_seq.shape[0]
    pin = jnp.ones_like(fs.is_node) if pin_all else fs.is_node
    Ve_prev = jnp.concatenate([jnp.zeros((1, n), dtype=jnp.float64), Ve_seq[:-1]], axis=0)

    @jax.checkpoint
    def step(carry, s):
        Vi, Vp, st, m_max = carry
        Vm = Vi - Vp
        g_eff, i_ion, st2 = _membrane(fs, Vm, st, dt)
        if bias is not None:
            i_ion = i_ion - bias
        Vi2, Vp2 = _be_step(Vi, Vp, Ve_seq[s], Ve_prev[s], g_eff, i_ion,
                            fs.Cm_dt, fs.Cmy_dt, fs.gmy, fs.Gi_diag, fs.Gp_diag,
                            fs.Up, fs.Low, pin)
        return (Vi2, Vp2, st2, jnp.maximum(m_max, st2[0])), None

    Vi0 = jnp.full(n, V_REST, dtype=jnp.float64)
    Vp0 = jnp.zeros(n, dtype=jnp.float64)
    (_, _, _, m_max_f), _ = jax.lax.scan(step, (Vi0, Vp0, state0, jnp.zeros(n, dtype=jnp.float64)),
                                         jnp.arange(T))
    return m_max_f


def batch_m_max(fs_batch, s0_batch, Ve_seq_batch, dt, pin_all, bias_batch=None):
    if bias_batch is None:
        return jax.vmap(lambda fs, s0, ve: _one_fiber_m_max(fs, s0, ve, dt, pin_all))(
            fs_batch, s0_batch, Ve_seq_batch)
    return jax.vmap(lambda fs, s0, ve, b: _one_fiber_m_max(fs, s0, ve, dt, pin_all, b))(
        fs_batch, s0_batch, Ve_seq_batch, bias_batch)


def _one_fiber_m_max_fd(fs, state0, Ve_comb, pulse, dt, pin_all, bias, pulse_prev=None):
    """Ve(t) = pulse[t] * Ve_comb (static profile); field off before t=0.  Returns m_max [n]."""
    n = fs.is_node.shape[0]
    pin = jnp.ones_like(fs.is_node) if pin_all else fs.is_node
    if pulse_prev is None:
        pulse_prev = jnp.concatenate([jnp.zeros(1, dtype=jnp.float64), pulse[:-1]])

    def step(carry, s):
        Vi, Vp, st, m_max = carry
        g_eff, i_ion, st2 = _membrane(fs, Vi - Vp, st, dt)
        i_ion = i_ion - bias
        Vi2, Vp2 = _be_step(Vi, Vp, pulse[s] * Ve_comb, pulse_prev[s] * Ve_comb, g_eff, i_ion,
                            fs.Cm_dt, fs.Cmy_dt, fs.gmy, fs.Gi_diag, fs.Gp_diag, fs.Up, fs.Low, pin)
        return (Vi2, Vp2, st2, jnp.maximum(m_max, st2[0])), None

    Vi0 = jnp.full(n, V_REST, dtype=jnp.float64)
    (_, _, _, m_max_f), _ = jax.lax.scan(step, (Vi0, jnp.zeros(n), state0, jnp.zeros(n)),
                                         jnp.arange(pulse.shape[0]))
    return m_max_f


def batch_m_max_fd(fs_batch, s0_batch, Ve_comb_batch, pulse, dt, pin_all, bias_batch, pulse_prev=None):
    return jax.vmap(lambda fs, s0, vc, b: _one_fiber_m_max_fd(fs, s0, vc, pulse, dt, pin_all, b, pulse_prev))(
        fs_batch, s0_batch, Ve_comb_batch, bias_batch)


# ---------------------------------------------------------------- validation path (peak Vm)
def run_peak(fs, state0, Ve_vec, shape, dt, pin_all, i_intra_vec=None, rec_nodes=None, bias=None):
    """Single fibre; Ve(t) = Ve_vec*shape[t] (package `integrate` convention, field off before t=0);
    if i_intra_vec is given, Ve = 0 and an intracellular current i_intra_vec*shape[t] (nA, +depolarising)
    is injected.  Returns (max over time of Vm [n], m_max [n], Vm traces at rec_nodes [T, k])."""
    n = fs.is_node.shape[0]
    pin = jnp.ones_like(fs.is_node) if pin_all else fs.is_node
    shape = jnp.asarray(shape, dtype=jnp.float64)
    shape_prev = jnp.concatenate([jnp.zeros(1), shape[:-1]])
    rec = jnp.asarray(rec_nodes if rec_nodes is not None else [0], dtype=jnp.int32)
    ext = i_intra_vec is None

    def step(carry, s):
        Vi, Vp, st, vmax, m_max = carry
        Vm = Vi - Vp
        g_eff, i_ion, st2 = _membrane(fs, Vm, st, dt)
        if ext:
            ve, ve_prev = Ve_vec * shape[s], Ve_vec * shape_prev[s]
        else:
            ve = ve_prev = jnp.zeros(n)
            i_ion = i_ion - i_intra_vec * shape[s]
        if bias is not None:
            i_ion = i_ion - bias
        Vi2, Vp2 = _be_step(Vi, Vp, ve, ve_prev, g_eff, i_ion,
                            fs.Cm_dt, fs.Cmy_dt, fs.gmy, fs.Gi_diag, fs.Gp_diag,
                            fs.Up, fs.Low, pin)
        Vm2 = Vi2 - Vp2
        return (Vi2, Vp2, st2, jnp.maximum(vmax, Vm2), jnp.maximum(m_max, st2[0])), Vm2[rec]

    Vi0 = jnp.full(n, V_REST); Vp0 = jnp.zeros(n)
    (_, _, _, vmax, m_max), tr = jax.lax.scan(
        step, (Vi0, Vp0, state0, jnp.full(n, -jnp.inf), jnp.zeros(n)), jnp.arange(shape.shape[0]))
    return vmax, m_max, tr


# ---------------------------------------------------------------- package-wide patch (re-optimisation)
@contextlib.contextmanager
def single_cable_everywhere(variant="sc_area", kappa=1.0, modules=()):
    """Within the block, every jaxfibers batch forward pass used by the sweep driver / optimiser runs the
    rest-balanced single cable `variant` with the extracellular field multiplied by `kappa` (global
    excitability calibration).  Replaces stack_fiber_statics / batch_integrate_m_max(_fd) in batch_solve and
    in each module of `modules` (names are looked up at call time).  Restored on exit."""
    pin = PIN_ALL[variant]

    def sc_stack(geoms, dt):
        return stack_statics(geoms, dt, variant)

    def sc_m_max(fsb, s0b, Ve_seq_b, dt):
        b = jax.vmap(lambda f: bias_nA(f, variant))(fsb)
        return batch_m_max(fsb, s0b, kappa * Ve_seq_b, dt, pin, b)

    def sc_m_max_fd(fsb, s0b, Ve_comb_b, pulse_seq, pulse_prev_seq, dt):
        b = jax.vmap(lambda f: bias_nA(f, variant))(fsb)
        return batch_m_max_fd(fsb, s0b, kappa * Ve_comb_b, pulse_seq, dt, pin, b, pulse_prev_seq)

    repl = {"stack_fiber_statics": sc_stack, "batch_integrate_m_max": sc_m_max,
            "batch_integrate_m_max_fd": sc_m_max_fd}
    saved = []
    for m in (_bs, *modules):
        for name, obj in repl.items():
            if hasattr(m, name):
                saved.append((m, name, getattr(m, name)))
                setattr(m, name, obj)
    try:
        yield
    finally:
        for m, name, obj in saved:
            setattr(m, name, obj)


# ---------------------------------------------------------------- mixed-model batched forward (cohort re-scoring)
def _one_fiber_m_max_fd_pin(fs, state0, Ve_comb, pulse, dt, pin, bias):
    """As _one_fiber_m_max_fd, but the periaxonal pin mask is a per-fibre ARRAY, so double-cable and
    single-cable fibres can share one vmapped (latency-bound) forward pass."""
    n = fs.is_node.shape[0]
    pulse_prev = jnp.concatenate([jnp.zeros(1, dtype=jnp.float64), pulse[:-1]])

    def step(carry, s):
        Vi, Vp, st, m_max = carry
        g_eff, i_ion, st2 = _membrane(fs, Vi - Vp, st, dt)
        i_ion = i_ion - bias
        Vi2, Vp2 = _be_step(Vi, Vp, pulse[s] * Ve_comb, pulse_prev[s] * Ve_comb, g_eff, i_ion,
                            fs.Cm_dt, fs.Cmy_dt, fs.gmy, fs.Gi_diag, fs.Gp_diag, fs.Up, fs.Low, pin)
        return (Vi2, Vp2, st2, jnp.maximum(m_max, st2[0])), None

    Vi0 = jnp.full(n, V_REST, dtype=jnp.float64)
    (_, _, _, m_max_f), _ = jax.lax.scan(step, (Vi0, jnp.zeros(n), state0, jnp.zeros(n)),
                                         jnp.arange(pulse.shape[0]))
    return m_max_f


@jax.jit
def batch_m_max_fd_pin(fs_batch, s0_batch, Ve_comb_batch, pulse, pin_batch, bias_batch, dt=0.005):
    return jax.vmap(lambda fs, s0, vc, p, b: _one_fiber_m_max_fd_pin(fs, s0, vc, pulse, dt, p, b))(
        fs_batch, s0_batch, Ve_comb_batch, pin_batch, bias_batch)
