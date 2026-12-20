COMMENT
Activating-function (AF) current injection for single-cable fibers driven by an
imposed extracellular potential (rev1 coreneuron_field track).

For a single cable with sealed ends, an imposed V_e at the compartment centres is
EXACTLY equivalent to injecting into compartment k the depolarizing current
  I_k(t) = sum_j G_kj * (V_e,j(t) - V_e,k(t))       (nA; G_kj = axial conductance, uS)
(the end compartments have a single neighbour = sealed ends). Here V_e(t) = amp * shape(t) * Ve_unit,
so I_k(t) = shape(t) * Iunit_k. ia holds -100 * amp * Iunit_k / area_k (mA/cm2, outward
convention), shape(t) = cohort asymmetric biphasic pulse: +1 on [del, del+pw1),
a2 on [del+pw1, del+pw1+pw2), 0 otherwise. Evaluated at the mid-step time NEURON and
CoreNEURON use for currents (t_n + dt/2), which reproduces jaxon's step-wise pulse_mask
when the pulse edges lie on the dt grid.
All parameters RANGE (no written GLOBALs) -> thread safe / CoreNEURON-GPU compatible.
ENDCOMMENT

NEURON {
    SUFFIX afield
    NONSPECIFIC_CURRENT i
    RANGE ia, del, pw1, pw2, a2
    THREADSAFE
}

UNITS {
    (mA) = (milliamp)
}

PARAMETER {
    ia  = 0    (mA/cm2)
    del = 1    (ms)
    pw1 = 0.5  (ms)
    pw2 = 2.0  (ms)
    a2  = -0.25 (1)
}

ASSIGNED {
    i (mA/cm2)
}

BREAKPOINT {
    if (t >= del && t < del + pw1) {
        i = ia
    } else if (t >= del + pw1 && t < del + pw1 + pw2) {
        i = a2 * ia
    } else {
        i = 0
    }
}
