"""rev1 n10k track -- within-fascicle interpolation of golgi per-contact lead fields.

The golgi bundle stores the 12 per-contact lead fields (V/A) only along the ~1000
sampled fibre paths (paths_Ve.npz).  All stored paths are straight lines parallel to
z on ONE common z grid, so the field of a new fibre at (x, y) inside fascicle f is
obtained by interpolating, independently at every z sample and for every contact,
the stored values of the fibres of the SAME fascicle (never across the perineurium).

Method: thin-plate-spline (TPS) radial-basis interpolation in the transverse plane,
phi(r) = r^2 log r with an affine polynomial tail (degree 1), exact at the data
points (no smoothing).  The interpolant is linear in the data, so one factorisation
per fascicle serves all (z, contact) columns at once.  Exact leave-one-out (LOO)
residuals come from Rippa's identity e_i = c_i / (M^-1)_ii on the augmented
saddle-point system M = [[Phi, P], [P^T, 0]].
Fallbacks: fascicles with < 3 training fibres use inverse-distance weighting
(power 2); a fascicle with one training fibre uses that fibre's field.

New fibre positions follow the golgi seeding observed in the bundles: per-fascicle
counts proportional to fascicle area (largest-remainder rounding, >= 1 per fascicle)
and positions uniform-random inside the fascicle polygon (rejection sampling).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath


# ---------------------------------------------------------------- loading ----
def fill_nan_along_z(z, V):
    """V [F, L, K] on common z [L]; per (fibre, contact) linear fill over NaNs
    (np.interp semantics, constant extrapolation), mirroring duke_loader."""
    V = V.copy()
    bad = ~np.isfinite(V)
    if not bad.any():
        return V, 0
    order = np.argsort(z)
    zs = z[order]
    F, L, K = V.shape
    for f in range(F):
        for k in range(K):
            v = V[f, order, k]
            fin = np.isfinite(v)
            if fin.all():
                continue
            V[f, order, k] = np.interp(zs, zs[fin], v[fin]) if fin.any() else 0.0
    return V, int(bad.sum())


def load_bundle(d):
    d = Path(d)
    nx = json.loads((d / "nerve_xsec.json").read_text())
    npz = np.load(d / "paths_Ve.npz")
    xy = np.asarray(nx["fibers"]["xy_um"], float)
    fid = np.asarray(nx["fibers"]["fascicle"], int)
    pl = npz["path_lengths"]
    F = len(fid)
    assert len(pl) == F and np.all(pl == pl[0]), "paths must share one length"
    L = int(pl[0])
    P = npz["paths_flat"].reshape(F, L, 3)
    z = P[0, :, 2].copy()
    assert np.abs(P[:, :, 2] - z[None]).max() < 1e-9, "paths must share the z grid"
    assert np.abs(P[:, :, :2] * 1e6 - xy[:, None, :]).max() < 1e-6, "paths must be parallel to z"
    V = npz["Ve_mat"].reshape(F, L, -1).astype(np.float64)
    V, n_nan = fill_nan_along_z(z, V)
    extra = {k: npz[k] for k in npz.files if k not in ("paths_flat", "path_lengths", "Ve_mat")}
    return dict(nx=nx, xy=xy, fid=fid, z=z, V=V, n_nan=n_nan, extra=extra, dir=str(d))


# ------------------------------------------------------------------- TPS -----
def _tps_phi(r):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = r * r * np.log(r)
    return np.where(r > 0, out, 0.0)


def _mode(k):
    return "tps" if k >= 3 else ("idw" if k == 2 else ("const" if k == 1 else "none"))


class FascicleTPS:
    """TPS interpolant for one fascicle; values Y [k, m] (m = L*K columns)."""

    def __init__(self, pts, Y):
        self.k = len(pts)
        self.c0 = pts.mean(0)
        self.s = max(float(np.sqrt(((pts - self.c0) ** 2).sum(1).mean())), 1e-9)
        self.p = (pts - self.c0) / self.s
        self.Y = Y
        self.mode = _mode(self.k)
        if self.mode == "tps":
            k = self.k
            r = np.linalg.norm(self.p[:, None] - self.p[None], axis=-1)
            M = np.zeros((k + 3, k + 3))
            M[:k, :k] = _tps_phi(r)
            M[:k, k] = 1.0
            M[:k, k + 1:] = self.p
            M[k, :k] = 1.0
            M[k + 1:, :k] = self.p.T
            self.Minv = np.linalg.inv(M)
            rhs = np.zeros((k + 3, Y.shape[1]))
            rhs[:k] = Y
            self.coef = self.Minv @ rhs

    def __call__(self, q):
        q = (np.atleast_2d(q) - self.c0) / self.s
        if self.mode == "const":
            return np.repeat(self.Y[:1], len(q), 0)
        if self.mode == "idw":
            d = np.linalg.norm(q[:, None] - self.p[None], axis=-1)
            w = 1.0 / np.maximum(d, 1e-12) ** 2
            w /= w.sum(1, keepdims=True)
            return w @ self.Y
        r = np.linalg.norm(q[:, None] - self.p[None], axis=-1)
        A = np.concatenate([_tps_phi(r), np.ones((len(q), 1)), q], 1)
        return A @ self.coef

    def loo(self):
        """Exact LOO predictions at the data points [k, m] (NaN if k == 1)."""
        if self.mode == "tps" and self.k >= 4:
            c = self.coef[: self.k]
            dii = np.diag(self.Minv)[: self.k]
            return self.Y - c / dii[:, None]
        out = np.full_like(self.Y, np.nan)
        pts = self.p * self.s + self.c0
        for i in range(self.k):
            keep = np.arange(self.k) != i
            if keep.sum() == 0:
                continue
            out[i] = FascicleTPS(pts[keep], self.Y[keep])(pts[i:i + 1])[0]
        return out


def loo_bundle(b):
    """LOO-interpolated field for every stored fibre: V_loo [F, L, K] and the
    per-fibre LOO interpolation mode ('tps' | 'idw' | 'const' | 'none')."""
    F, L, K = b["V"].shape
    V_loo = np.full_like(b["V"], np.nan)
    mode = np.empty(F, dtype=object)
    for f in np.unique(b["fid"]):
        m = np.where(b["fid"] == f)[0]
        t = FascicleTPS(b["xy"][m], b["V"][m].reshape(len(m), -1))
        V_loo[m] = t.loo().reshape(len(m), L, K)
        mode[m] = _mode(len(m) - 1)
    return V_loo, mode


# ------------------------------------------------------------- seeding -------
def seed_counts(areas, n_total):
    a = np.asarray(areas, float)
    q = a / a.sum() * n_total
    n = np.floor(q).astype(int)
    rem = int(n_total - n.sum())
    n[np.argsort(-(q - n))[:rem]] += 1
    return np.maximum(n, 1)


def seed_positions(nx, n_total, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    fas = nx["fascicles"]
    counts = seed_counts([f["area_um2"] for f in fas], n_total)
    xy, fid = [], []
    for f, n in zip(fas, counts):
        poly = np.asarray(f["polygon_xy_um"], float)
        path = MPath(poly)
        lo, hi = poly.min(0), poly.max(0)
        got, ng = [], 0
        while ng < n:
            cand = rng.uniform(lo, hi, size=(max(4 * n, 64), 2))
            cand = cand[path.contains_points(cand)]
            got.append(cand)
            ng += len(cand)
        xy.append(np.concatenate(got)[:n])
        fid.append(np.full(n, int(f["id"])))
    return np.concatenate(xy), np.concatenate(fid), counts


def interpolate_new(b, xy_new, fid_new, block=2000):
    F, L, K = b["V"].shape
    V_new = np.empty((len(fid_new), L, K))
    for f in np.unique(fid_new):
        m = np.where(b["fid"] == f)[0]
        assert len(m) > 0, f"fascicle {f} has no stored fibre"
        t = FascicleTPS(b["xy"][m], b["V"][m].reshape(len(m), -1))
        idx = np.where(fid_new == f)[0]
        for s in range(0, len(idx), block):
            ii = idx[s:s + block]
            V_new[ii] = t(xy_new[ii]).reshape(len(ii), L, K)
    return V_new


# ------------------------------------------------------------- writing -------
def write_bundle(b, out_dir, xy, fid, V, src_dir, note):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nx = dict(b["nx"])
    nx["fibers"] = {"xy_um": np.asarray(xy).tolist(), "fascicle": [int(v) for v in fid]}
    nx["rev1_n10k_note"] = note
    F, L, K = V.shape
    P = np.empty((F, L, 3))
    P[:, :, 0] = xy[:, None, 0] * 1e-6
    P[:, :, 1] = xy[:, None, 1] * 1e-6
    P[:, :, 2] = b["z"][None]
    extra = dict(b["extra"])
    if "branch_idx" in extra:
        extra["branch_idx"] = np.zeros(F, dtype=np.asarray(extra["branch_idx"]).dtype)
    with open(out / "paths_Ve.tmp.npz", "wb") as fh:
        np.savez(fh, paths_flat=P.reshape(F * L, 3), path_lengths=np.full(F, L, dtype=np.int64),
                 Ve_mat=V.reshape(F * L, K), **extra)
    os.replace(out / "paths_Ve.tmp.npz", out / "paths_Ve.npz")
    (out / "nerve_xsec.json.tmp").write_text(json.dumps(nx))
    os.replace(out / "nerve_xsec.json.tmp", out / "nerve_xsec.json")
    for fn in ("electrode_config.json", "fascicles.json"):
        src = Path(src_dir) / fn
        if src.exists():
            (out / fn).write_text(src.read_text())
