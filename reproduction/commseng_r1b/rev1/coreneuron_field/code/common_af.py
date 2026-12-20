"""Shared constants/helpers (numpy only) for the rev1 coreneuron_field track.
Field-driven single-cable benchmark: Sundt / Rattay, D = 0.8 um, 51 x 8.333 um compartments,
dt = 0.005 ms, 10 ms, 37 C, backward Euler, float64 -- identical to rev1/code/gpu_benchmark --
driven by a golgi FEM lead field (one cohort nerve, one ring-cuff contact) times the cohort
pulse (charge-balanced asymmetric biphasic: 0.5 ms primary, 2.0 ms recharge at 1/4 amplitude).
"""
import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import os
import numpy as np

ROOT = _ARCHIVE_ROOT
TRACK = ROOT + "/rev1/coreneuron_field"
REF = ROOT + "/outputs/rev1/gpu_benchmark/ref"          # PyFibers templates (read-only)
NERVE = os.environ.get("AF_NERVE", "sub-10_sam-1")
CONTACT = int(os.environ.get("AF_CONTACT", "4"))          # middle ring (z = 0), phi = 0

DT, TSTOP = 0.005, 10.0
NSTEP = 2000
DELAY, PW1, PW2, A2 = 1.0, 0.5, 2.0, -0.25
I0, I1, I2 = 200, 300, 700                                # step indices of the pulse edges
N_COMP, L_UM, D_UM, RA = 51, 8.333, 0.8, 100.0
V_REST = {"Sundt": -60.0, "Rattay": -70.0}
MID = 25
AP_THRESH = -30.0
N_VAL, N_BISECT = 20, 25


def pulse_seq():
    """pulse[s] multiplies V_e on the backward-Euler step s -> s+1 (jaxon convention)."""
    p = np.zeros(NSTEP)
    p[I0:I1] = 1.0
    p[I1:I2] = A2
    return p


def centers_m():
    """Compartment centres along z (m), centred on the cuff midplane (duke_loader convention)."""
    c = (np.arange(N_COMP) + 0.5) * L_UM
    return (c - c.mean()) * 1e-6


def axial_G_uS():
    """Discretised axial conductance between adjacent compartment centres (uS); identical to
    jaxfibers.stim.extracellular_coupled.arrays_from_geometry Gi for uniform compartments."""
    rin = D_UM / 2 * 1e-4
    lcm = L_UM * 1e-4
    rhalf = RA * (lcm / 2) / (np.pi * rin ** 2)            # Ohm
    return np.full(N_COMP - 1, 1e6 / (2 * rhalf))


def af_current(ve):
    """Activating-function currents I_k = sum_j G_kj (Ve_j - Ve_k) (nA, depolarizing > 0),
    sealed ends (end compartments have one neighbour). ve: [..., N_COMP] mV."""
    g = axial_G_uS()
    out = np.zeros_like(ve)
    d = ve[..., 1:] - ve[..., :-1]
    out[..., :-1] += g * d
    out[..., 1:] -= g * d
    return out


def area_um2():
    return np.pi * D_UM * L_UM


def pop_indices(n, p):
    return np.random.default_rng(20261105).integers(0, p, n)


def pop_amps(n, a_ref):
    return np.linspace(0.95, 1.05, n) * a_ref


def field_path(model):
    return f"{TRACK}/results/field_{model}.npz"
