"""rev1 grad_diagnosis -- per-fibre activation thresholds and their exact gradients.

Pure-array library (no driver imports).  Works on the cohort arrays produced by
experiments_v2.selectivity_sweep_duke._build_seed (see wavelib.load_unit):

    fs      FiberStatics batched [N, n_comp, ...]
    s0      (M, H, MP, S) initial gates, each [N, n_comp]
    Ve_unit [K, N, n_comp]   per-contact lead field, mV per mA
    nidx    [N, n_nodes]     node compartment indices
    dt      ms

Stimulus u[K, T] in mA (cohort convention: Ve(t) = -sum_k u_k(t) Ve_unit_k,
i.e. the same sign as wavelib / run_waveform_optimization).

Forward model = the library MRG double-cable step of jaxfibers.stim.batch_solve
(_integrate_one_fiber_m_max), with the extracellular field formed inside the
scan (algebraically identical; avoids the [N, T, n_comp] Ve tensor).

Firing (cohort hard criterion) : G_i(u) = min(m_max[first node], m_max[last node]) > 0.5
Threshold                      : theta_i(u) = lowest scale s with G_i(s u) > 0.5
Implicit-function gradient     : G_i(theta_i u) = 0.5  =>
        d log theta_i / du = - gamma_i / (gamma_i . u),   gamma_i = dG_i/dx at x = theta_i u
Smooth selectivity objective   : J_tau(u, s) = mean_T sig((log s - log theta_i)/tau)
                                              - mean_O sig((log s - log theta_i)/tau)
with s = s*(u) = argmax_s J (envelope theorem: dJ*/du = dJ/du at s*).
"""
from __future__ import annotations

import os as _archive_os
_ARCHIVE_ROOT = _archive_os.environ["JAXON_CLUSTER_ROOT"]
import os
import sys
import time
_ROOT = _ARCHIVE_ROOT
if os.path.isdir(_ROOT) and _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
from jaxley.solver_gate import solve_gate_exponential
from jaxfibers.stim.extracellular_coupled import _be_step
from jaxfibers.channels.mrg_axnode import AxnodeMyel
from jaxfibers.fibers.mrg import V_REST
from jaxfibers.stim import batch_solve as _BS
from jaxfibers.stim.batch_solve import FiberStatics

_GNABAR, _GNAPBAR, _GKBAR, _GL = _BS._GNABAR, _BS._GNAPBAR, _BS._GKBAR, _BS._GL
_ENA, _EK, _EL, _CELSIUS = _BS._ENA, _BS._EK, _BS._EL, _BS._CELSIUS
FIRE_THR = 0.5


# ---------------------------------------------------------------- single fibre
def _fiber_mmax(fs, s0, veu, x, dt):
    """One fibre. veu [K, n_comp]; x [K, T] stimulus (mA).  Returns m_max [n_comp].

    Identical update to batch_solve._integrate_one_fiber_m_max with
    Ve_seq[t] = -x[:, t] @ veu and Ve_prev[0] = 0.
    """
    n = fs.is_node.shape[0]

    @jax.checkpoint
    def step(carry, xt):
        Vi, Vp, st, m_max, ve_prev = carry
        M, H, MP, S = st
        ve = -(xt @ veu)
        Vm = Vi - Vp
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
        Vi2, Vp2 = _be_step(Vi, Vp, ve, ve_prev, g_eff, i_ion, fs.Cm_dt, fs.Cmy_dt, fs.gmy,
                            fs.Gi_diag, fs.Gp_diag, fs.Up, fs.Low, fs.is_node)
        return (Vi2, Vp2, (M2, H2, MP2, S2), jnp.maximum(m_max, M2), ve), None

    Vi0 = jnp.full(n, V_REST, dtype=jnp.float64)
    Vp0 = jnp.zeros(n, dtype=jnp.float64)
    z = jnp.zeros(n, dtype=jnp.float64)
    (_, _, _, m_max, _), _ = jax.lax.scan(step, (Vi0, Vp0, tuple(s0), z, z), x.T)
    return m_max


def _fiber_ends(fs, s0, veu, ends, x, dt):
    m = _fiber_mmax(fs, s0, veu, x, dt)
    return m[ends]                       # [2] = m_max at first and last node


# ---------------------------------------------------------------- engine
class Engine:
    """Batched forward / threshold / gradient engine for one population.

    chunk : fibres per device call for reverse-mode passes (memory knob; sums
            over fibres are exact under chunking).  Forward passes use
            fwd_tile simulations per call.
    """

    def __init__(self, fs, s0, Ve_unit, nidx, dt, target_mask, weights=None,
                 chunk=1000, fwd_tile=8000, soft_T=0.1, verbose=True):
        self.fs = FiberStatics(*[jnp.asarray(f) for f in fs])
        self.s0 = tuple(jnp.asarray(s) for s in s0)
        self.veu = jnp.asarray(np.transpose(np.asarray(Ve_unit), (1, 0, 2)))  # [N, K, n_comp]
        nidx = np.asarray(nidx)
        self.ends = jnp.asarray(np.stack([nidx[:, 0], nidx[:, -1]], 1), jnp.int32)
        self.N, self.K, self.ncomp = self.veu.shape
        self.dt = float(dt)
        self.tmask = np.asarray(target_mask, bool)
        self.w = (np.ones(self.N) / self.N if weights is None else np.asarray(weights, float))
        self.chunk = int(min(chunk, self.N)) if chunk else self.N
        self.fwd_tile = int(fwd_tile)
        self.soft_T = float(soft_T)
        self.verbose = verbose
        self.n_fwd_sims = 0          # bookkeeping: simulated fibre-forwards
        dt_ = self.dt

        # packed forward: sims j = (config cfg[j], fibre fib[j], scale sc[j]); X [C, K, T]
        def fwd_sims(X, cfg, fib, sc, fs, s0, veu, ends):
            fsj = FiberStatics(*[f[fib] for f in fs]); s0j = tuple(z[fib] for z in s0)
            return jax.vmap(lambda f, z, v, e, c, si: _fiber_ends(f, z, v, e, si * X[c], dt_))(
                fsj, s0j, veu[fib], ends[fib], cfg, sc)
        self._fwd = jax.jit(fwd_sims)

        # per-fibre G and gamma = dG/dx at x = s_i * u (reverse mode, vmapped)
        def g_one(u, s, f, z, v, e):
            m = _fiber_ends(f, z, v, e, s * u, dt_)
            return jnp.min(m)
        def g_and_gamma(u, s, fs, s0, veu, ends):
            val, gu = jax.vmap(jax.value_and_grad(g_one), in_axes=(None, 0, 0, 0, 0, 0))(u, s, fs, s0, veu, ends)
            return val, gu / s[:, None, None]          # d G / d x  (x = s u)
        self._g_gamma = jax.jit(g_and_gamma)

        # per-fibre JVPs (cheap directional derivatives): returns (G, dG/dx . v) at x = s_i u
        def g_jvp(u, s, v, fs, s0, veu, ends):
            f = lambda uu: jax.vmap(g_one, in_axes=(None, 0, 0, 0, 0, 0))(uu, s, fs, s0, veu, ends)
            val, tan = jax.jvp(f, (u,), (v,))
            return val, tan / s
        self._g_jvp = jax.jit(g_jvp)

        # training loss of the waveform demo (wq_loss on soft proxy) and its exact gradient
        def soft_loss(u, fs, s0, veu, ends, tgt, w):
            m = jax.vmap(lambda f, z, v, e: _fiber_ends(f, z, v, e, u, dt_))(fs, s0, veu, ends)
            acts = jnp.min(jax.nn.sigmoid((m - 0.5) / self.soft_T), axis=1)
            return jnp.sum(w * (tgt * (1.0 - acts) + (1.0 - tgt) * acts))
        self._loss_vg = jax.jit(jax.value_and_grad(soft_loss))

    # ---------------- slicing helpers
    def _sub(self, idx):
        j = jnp.asarray(idx)
        return (FiberStatics(*[f[j] for f in self.fs]), tuple(s[j] for s in self.s0), self.veu[j], self.ends[j])

    def _chunks(self, idx=None):
        idx = np.arange(self.N) if idx is None else np.asarray(idx)
        out = []
        for a in range(0, len(idx), self.chunk):
            ii = idx[a:a + self.chunk]
            nreal = len(ii)
            if nreal < self.chunk:
                ii = np.concatenate([ii, np.full(self.chunk - nreal, ii[0])])
            out.append((ii, nreal))
        return out

    # ---------------- forward: arbitrary list of (config, fibre, scale) sims
    def ends_sims(self, X, cfg, fib, scale):
        """Simulate sims (cfg[j], fib[j], scale[j]) with X [C, K, T].  Returns m_ends [nsim, 2].
        Fixed tile size fwd_tile (one compile per X shape); last tile padded."""
        X = jnp.asarray(X, jnp.float64)
        cfg = np.asarray(cfg, np.int32); fib = np.asarray(fib, np.int32); scale = np.asarray(scale, float)
        nsim = len(cfg)
        tile = next((t for t in (64, 256, 512, 1024, 2048, 4096) if t >= nsim and t < self.fwd_tile), self.fwd_tile)
        out = np.zeros((nsim, 2))
        for a in range(0, nsim, tile):
            sl = slice(a, min(a + tile, nsim)); m = sl.stop - sl.start
            c_ = np.zeros(tile, np.int32); f_ = np.zeros(tile, np.int32); s_ = np.ones(tile)
            c_[:m], f_[:m], s_[:m] = cfg[sl], fib[sl], scale[sl]
            c_[m:], f_[m:], s_[m:] = cfg[sl][0], fib[sl][0], scale[sl][0]
            r = self._fwd(X, jnp.asarray(c_), jnp.asarray(f_), jnp.asarray(s_), self.fs, self.s0, self.veu, self.ends)
            out[sl] = np.asarray(r)[:m]
        self.n_fwd_sims += nsim
        return out

    def ends_scaled(self, u, scales, idx=None):
        """m_ends for fibres idx at per-fibre scales (array [n]) or a list of scale vectors [C, n]."""
        idx = np.arange(self.N) if idx is None else np.asarray(idx)
        S = np.atleast_2d(np.asarray(scales, float))
        C = S.shape[0]
        X = np.asarray(u, float)[None]
        cfg = np.zeros(C * len(idx), int)
        fib = np.tile(idx, C)
        return self.ends_sims(X, cfg, fib, S.reshape(-1)).reshape(C, len(idx), 2)

    def fires(self, m_ends):
        return np.min(m_ends, axis=-1) > FIRE_THR

    # ---------------- thresholds
    def thresholds(self, u, idx=None, **kw):
        """Lowest firing scale theta_i for fibres idx under stimulus shape u (see thresholds_sims)."""
        idx = np.arange(self.N) if idx is None else np.asarray(idx)
        return self.thresholds_sims(np.asarray(u, float)[None], np.zeros(len(idx), int), idx, **kw)

    def thresholds_sims(self, X, cfg, fib, grid=None, rtol=1e-9, warm=None, warm_delta=None,
                        max_iter=80, log=None, snap_rtols=()):
        """Thresholds for a list of (shape X[cfg_j], fibre fib_j) pairs, bisected jointly.

        Cold start: log grid scan (25 scales 0.1..10 by default; firing pattern kept).
        Warm start: warm = predicted theta [n]; bracket [warm e^-d, warm e^d], d expanded x4
        (3 rounds) until bracketed; unbracketed pairs fall back to the cold grid.
        Bisection in log s until log(hi/lo) < rtol.  theta := hi (first firing scale found).
        status: 0 ok, 1 fires at grid min (theta <= grid[0]), 2 never fires up to grid max.
        """
        X = np.asarray(X, float); cfg = np.asarray(cfg, int); fib = np.asarray(fib, int)
        n = len(fib)
        lo = np.zeros(n); hi = np.zeros(n); Glo = np.zeros(n); Ghi = np.zeros(n)
        status = np.zeros(n, int); grid_fire = None
        need_cold = np.ones(n, bool)
        t0 = time.time(); nsim0 = self.n_fwd_sims
        if warm is not None:
            warm = np.asarray(warm, float)
            d = np.full(n, 2e-3) if warm_delta is None else np.asarray(warm_delta, float) * np.ones(n)
            todo = np.isfinite(warm) & (warm > 0)
            for rnd in range(4):
                ii = np.where(todo)[0]
                if len(ii) == 0:
                    break
                sl, sh = warm[ii] * np.exp(-d[ii]), warm[ii] * np.exp(d[ii])
                me = self.ends_sims(X, np.tile(cfg[ii], 2), np.tile(fib[ii], 2), np.concatenate([sl, sh]))
                me = me.reshape(2, len(ii), 2)
                fl, fh = self.fires(me[0]), self.fires(me[1])
                ok = (~fl) & fh
                lo[ii[ok]], hi[ii[ok]] = sl[ok], sh[ok]
                Glo[ii[ok]], Ghi[ii[ok]] = me[0][ok].min(1), me[1][ok].min(1)
                todo[ii[ok]] = False
                d[ii[~ok]] *= 4.0
            need_cold = todo | ~(np.isfinite(warm) & (warm > 0))
        if need_cold.any():
            grid = np.geomspace(0.1, 10.0, 25) if grid is None else np.asarray(grid, float)
            ii = np.where(need_cold)[0]
            G_ = len(grid)
            me = self.ends_sims(X, np.tile(cfg[ii], G_), np.tile(fib[ii], G_), np.repeat(grid, len(ii)))
            me = me.reshape(G_, len(ii), 2)
            F = self.fires(me)
            grid_fire = np.zeros((G_, n), bool); grid_fire[:, ii] = F
            first = np.argmax(F, axis=0); anyf = F.any(0)
            for jj, i in enumerate(ii):
                if not anyf[jj]:
                    status[i] = 2; lo[i] = hi[i] = grid[-1]; continue
                if first[jj] == 0:
                    status[i] = 1; lo[i] = hi[i] = grid[0]; continue
                lo[i], hi[i] = grid[first[jj] - 1], grid[first[jj]]
                Glo[i], Ghi[i] = me[first[jj] - 1, jj].min(), me[first[jj], jj].min()
        act = status == 0
        it = 0
        snaps = {}
        pend = sorted([r for r in snap_rtols], reverse=True)
        while it < max_iter:
            while pend and np.all(np.log(hi[act] / lo[act]) <= pend[0]):
                snaps[pend[0]] = dict(lo=lo.copy(), hi=hi.copy(), G_lo=Glo.copy(), G_hi=Ghi.copy())
                pend.pop(0)
            ii = np.where(act & (np.log(hi / lo) > rtol))[0]
            if len(ii) == 0:
                break
            mid = np.sqrt(lo[ii] * hi[ii])
            me = self.ends_sims(X, cfg[ii], fib[ii], mid)
            f = self.fires(me); g = me.min(1)
            hi[ii[f]] = mid[f]; Ghi[ii[f]] = g[f]
            lo[ii[~f]] = mid[~f]; Glo[ii[~f]] = g[~f]
            it += 1
        wall = time.time() - t0
        if log:
            log(f"thresholds: n={n} cold={int(need_cold.sum())} bisect_iters={it} ok={int(act.sum())} "
                f"below={int((status == 1).sum())} never={int((status == 2).sum())} sims={self.n_fwd_sims - nsim0} {wall:.1f}s")
        for r in pend:
            snaps[r] = dict(lo=lo.copy(), hi=hi.copy(), G_lo=Glo.copy(), G_hi=Ghi.copy())
        return dict(theta=hi.copy(), lo=lo, hi=hi, G_lo=Glo, G_hi=Ghi, status=status,
                    grid_fire=grid_fire, grid=grid, n_bisect=it, wall=wall, sims=self.n_fwd_sims - nsim0,
                    snaps=snaps)

    # ---------------- implicit-function gradients
    def gamma(self, u, scales, idx=None):
        """Per-fibre (G, gamma=dG/dx [n, K, T]) at x = scale_i u (reverse mode)."""
        idx = np.arange(self.N) if idx is None else np.asarray(idx)
        u = jnp.asarray(u, jnp.float64); scales = np.asarray(scales, float)
        G = np.zeros(len(idx)); gam = np.zeros((len(idx),) + tuple(u.shape))
        pos = 0
        for ii, nreal in self._chunks(idx):
            fs, s0, veu, ends = self._sub(ii)
            sc = np.concatenate([scales[pos:pos + nreal], np.ones(len(ii) - nreal)])
            v, g = self._g_gamma(u, jnp.asarray(sc), fs, s0, veu, ends)
            G[pos:pos + nreal] = np.asarray(v[:nreal]); gam[pos:pos + nreal] = np.asarray(g[:nreal])
            pos += nreal
        return G, gam

    def dlogtheta(self, u, theta, idx=None):
        """n_i = d log theta_i / du  [n, K, T] (implicit function theorem at x = theta_i u)."""
        G, gam = self.gamma(u, theta, idx)
        u = np.asarray(u, float)
        den = np.einsum("nkt,kt->n", gam, u)
        return -gam / den[:, None, None], dict(G=G, gamma_dot_u=den)

    def dlogtheta_dir(self, u, theta, V, idx=None):
        """Directional derivatives D_v log theta_i for directions V [D, K, T] via JVPs.
        Returns [D, n] and the denominators."""
        idx = np.arange(self.N) if idx is None else np.asarray(idx)
        u = jnp.asarray(u, jnp.float64)
        V = [jnp.asarray(v, jnp.float64) for v in np.atleast_3d(V)] if np.ndim(V) == 3 else [jnp.asarray(V)]
        out = np.zeros((len(V), len(idx))); den = np.zeros(len(idx))
        pos = 0
        for ii, nreal in self._chunks(idx):
            fs, s0, veu, ends = self._sub(ii)
            sc = jnp.asarray(np.concatenate([np.asarray(theta)[pos:pos + nreal], np.ones(len(ii) - nreal)]))
            _, du = self._g_jvp(u, sc, u, fs, s0, veu, ends)
            den[pos:pos + nreal] = np.asarray(du[:nreal])
            for j, v in enumerate(V):
                _, dv = self._g_jvp(u, sc, v, fs, s0, veu, ends)
                out[j, pos:pos + nreal] = -np.asarray(dv[:nreal]) / den[pos:pos + nreal]
            pos += nreal
        return out, den

    # ---------------- training loss of the waveform demo
    def loss_grad(self, u):
        u = jnp.asarray(u, jnp.float64)
        L = 0.0; g = jnp.zeros_like(u)
        tgt = jnp.asarray(self.tmask, jnp.float64); w = jnp.asarray(self.w)
        for ii, nreal in self._chunks():
            fs, s0, veu, ends = self._sub(ii)
            wc = w[jnp.asarray(ii)]
            if nreal < len(ii):
                wc = wc.at[nreal:].set(0.0)
            l, gg = self._loss_vg(u, fs, s0, veu, ends, tgt[jnp.asarray(ii)], wc)
            L += float(l); g = g + gg
        return L, np.asarray(g)

    def loss_from_ends(self, m_ends):
        acts = np.min(1.0 / (1.0 + np.exp(-(np.asarray(m_ends) - 0.5) / self.soft_T)), axis=-1)
        t = self.tmask.astype(float)
        return np.sum(self.w * (t * (1 - acts) + (1 - t) * acts), axis=-1), acts

    def hard_si_from_ends(self, m_ends):
        f = self.fires(m_ends)
        return f[..., self.tmask].mean(-1) - f[..., ~self.tmask].mean(-1)


# ---------------------------------------------------------------- objective
def _sig(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def soft_si(logtheta, tmask, logs, tau, valid=None):
    """J(s) = mean_T sig((log s - log th)/tau) - mean_O sig(...).  logs scalar or array."""
    logs = np.atleast_1d(logs)
    z = (logs[:, None] - logtheta[None, :]) / tau
    p = _sig(z)
    return p[:, tmask].mean(1) - p[:, ~tmask].mean(1)


def hard_si_theta(theta, tmask, s):
    s = np.atleast_1d(s)
    f = theta[None, :] < s[:, None]
    return f[:, tmask].mean(1) - f[:, ~tmask].mean(1)


def best_scale(logtheta, tmask, tau, n_grid=4001, pad=1.0):
    """argmax_s J_tau: dense grid in log s + golden refinement.  Returns (log s*, J*)."""
    a, b = np.min(logtheta) - pad, np.max(logtheta) + pad
    g = np.linspace(a, b, n_grid)
    J = soft_si(logtheta, tmask, g, tau)
    j = int(np.argmax(J))
    lo, hi = g[max(j - 1, 0)], g[min(j + 1, n_grid - 1)]
    phi = (np.sqrt(5) - 1) / 2
    for _ in range(60):
        c1 = hi - phi * (hi - lo); c2 = lo + phi * (hi - lo)
        if soft_si(logtheta, tmask, c1, tau)[0] > soft_si(logtheta, tmask, c2, tau)[0]:
            hi = c2
        else:
            lo = c1
    ls = 0.5 * (lo + hi)
    return float(ls), float(soft_si(logtheta, tmask, ls, tau)[0])


def best_hard_scale(theta, tmask):
    """Exact max over s of the theta-indicator hard SI (scan all breakpoints)."""
    th = np.sort(np.unique(theta[np.isfinite(theta)]))
    cand = np.concatenate([[th[0] * 0.999], 0.5 * (th[1:] + th[:-1]) if len(th) > 1 else [], [th[-1] * 1.001]])
    si = hard_si_theta(theta, tmask, cand)
    j = int(np.argmax(si))
    return float(cand[j]), float(si[j])


def objective_and_grad(eng, u, thr, tau, log_s=None, want_normals=True):
    """J_tau(u) at the optimal scale (or at fixed log_s) and dJ/du via the IFT.

    thr : output of eng.thresholds(u).  Fibres with status != 0 (outside the
    scan grid) are held at the grid edge with zero gradient (their sigmoid weight
    is < sig(-|log 10|/tau) ~ 0 at any useful tau).
    Envelope theorem: at s = s*(u), dJ*/du = partial dJ/du (s held fixed).
    Returns dict(J, log_s, s, grad [K,T], lam [N], normals [n_ok,K,T] for status-0
    fibres (d log theta_i / du), ok_idx).
    """
    th = thr["theta"].copy()
    th = np.where(thr["status"] == 2, th * np.e ** 3, th)    # never fired up to grid max: park far above
    lt = np.log(th)
    tm = eng.tmask
    if log_s is None:
        ls, J = best_scale(lt, tm, tau)
    else:
        ls = float(log_s); J = float(soft_si(lt, tm, ls, tau)[0])
    z = (ls - lt) / tau
    p = _sig(z)
    dp = p * (1 - p) / tau
    wT = tm / tm.sum(); wO = (~tm) / (~tm).sum()
    lam = -(wT - wO) * dp                        # dJ / d log theta_i
    ok = thr["status"] == 0
    lam[~ok] = 0.0
    ok_idx = np.where(ok)[0]
    if not want_normals:
        ok_idx = ok_idx[np.abs(lam[ok_idx]) > 1e-14]
    grad = np.zeros_like(np.asarray(u, float)); nvec = None; info = {}
    if len(ok_idx):
        nvec, info = eng.dlogtheta(u, th[ok_idx], idx=ok_idx)
        grad = np.einsum("n,nkt->kt", lam[ok_idx], nvec)
    return dict(J=J, log_s=ls, s=float(np.exp(ls)), grad=grad, lam=lam, normals=nvec, ok_idx=ok_idx, info=info)
