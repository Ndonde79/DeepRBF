"""
DeepRBF 4.0 - reference implementation (NumPy/SciPy).

Three components on top of an implicit RBF model with generalised
covariance K(r) = -b*r and linear drift (universal kriging of an IRF-k):

  1. Fast leave-one-out (Rippa) - exact (dense) and probing (FMM-ready)
     + exact leave-one-HOLE-out, + slope (amplitude) estimate.
  2. Conditional realisations of the implicit field (conditioning by kriging)
     with a spectral (random Fourier feature) unconditional simulation.
  3. Learned diffeomorphic warp: stationary velocity field, RK4 flow,
     Jacobian check, LOO + orientation objective, automatic fallback.

This file is the numerical reference that the C++ core (deeprbf4.hpp) is
tested against. Dense linear algebra here; in production every
`B @ v` is the ScalFMM mat-vec and every solve is the existing
preconditioned Krylov solver (see `LinearSystem`).

Conventions
-----------
X      : (n,3) data coordinates (already warped when a warp is used)
f      : (n,)  signed values; s(x) < 0 means INSIDE the domain
B      : (n+4, n+4) saddle-point matrix [[K + b*tau*I, P], [P^T, 0]]
tau    : nugget as a ratio of the slope b (so that b scales out)

Licence: same as the DeepRBF engine. Author: DeepFusion Geoscience Ltd.
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Optional, Sequence

import numpy as np
import scipy.linalg as sla
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, gmres

# ----------------------------------------------------------------------------
# 0. Implicit RBF system
# ----------------------------------------------------------------------------

M_DRIFT = 4  # linear drift in 3D: 1, x, y, z


def kernel(r: np.ndarray, b: float = 1.0) -> np.ndarray:
    """Generalised covariance of the linear (biharmonic-in-3D) RBF: K = -b r."""
    return -b * r


def drift(X: np.ndarray) -> np.ndarray:
    return np.hstack([np.ones((len(X), 1)), X])


def pairwise(A: np.ndarray, Bp: np.ndarray) -> np.ndarray:
    d = A[:, None, :] - Bp[None, :, :]
    return np.sqrt(np.einsum("ijk,ijk->ij", d, d))


def build_B(X: np.ndarray, tau: float = 0.0, b: float = 1.0) -> np.ndarray:
    n = len(X)
    B = np.zeros((n + M_DRIFT, n + M_DRIFT))
    B[:n, :n] = kernel(pairwise(X, X), b) + b * tau * np.eye(n)
    P = drift(X)
    B[:n, n:] = P
    B[n:, :n] = P.T
    return B


class LinearSystem:
    """Solver abstraction. Dense LU here; in production wrap the FMM.

    `solve(rhs)` accepts (n+4,) or (n+4, k) right-hand sides.
    Replace with: GMRES(LinearOperator(matvec=fmm_matvec), M=preconditioner).
    """

    def __init__(self, X: np.ndarray, tau: float = 0.0, b: float = 1.0,
                 mode: str = "dense"):
        self.X, self.tau, self.b, self.n = X, tau, b, len(X)
        self.mode = mode
        self.B = build_B(X, tau, b)
        if mode == "dense":
            self.lu = sla.lu_factor(self.B)
        self.nsolves = 0

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        self.nsolves += 1 if rhs.ndim == 1 else rhs.shape[1]
        if self.mode == "dense":
            return sla.lu_solve(self.lu, rhs)
        # iterative path - same interface the FMM operator will use
        op = LinearOperator(self.B.shape, matvec=lambda v: self.B @ v)
        cols = rhs[:, None] if rhs.ndim == 1 else rhs
        out = np.empty_like(cols)
        for j in range(cols.shape[1]):
            out[:, j], info = gmres(op, cols[:, j], rtol=1e-12, restart=200,
                                    maxiter=2000)
            if info != 0:
                raise RuntimeError(f"GMRES did not converge (info={info})")
        return out[:, 0] if rhs.ndim == 1 else out

    def fit(self, f: np.ndarray) -> np.ndarray:
        """Returns coef = [lambda (n), c (4)]."""
        return self.solve(np.concatenate([f, np.zeros(M_DRIFT)]))


def evaluate(coef: np.ndarray, X: np.ndarray, Y: np.ndarray, b: float = 1.0,
             chunk: int = 20000) -> np.ndarray:
    """s(Y) for coefficients fitted at X. (FMM evaluation in production.)"""
    n = len(X)
    lam, c = coef[:n], coef[n:]
    out = np.empty(len(Y))
    for s in range(0, len(Y), chunk):
        Yc = Y[s:s + chunk]
        out[s:s + chunk] = kernel(pairwise(Yc, X), b) @ lam + drift(Yc) @ c
    return out


def gradient(coef: np.ndarray, X: np.ndarray, Y: np.ndarray,
             b: float = 1.0) -> np.ndarray:
    """grad_u s(Y), shape (len(Y), 3). d(-b r)/du = -b (u - x)/r."""
    n = len(X)
    lam, c = coef[:n], coef[n:]
    d = Y[:, None, :] - X[None, :, :]
    r = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
    r = np.where(r < 1e-12, 1e-12, r)
    g = -b * np.einsum("ij,ijk->ik", lam[None, :] / r, d)
    return g + c[1:][None, :]


# ----------------------------------------------------------------------------
# 1. Fast leave-one-out
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class LOOResult:
    e: np.ndarray        # LOO residual f_k - s_{-k}(x_k)
    dinv: np.ndarray     # (B^-1)_kk, k < n
    var1: np.ndarray     # LOO error variance for unit slope = 1/(B^-1)_kk
    b_hat: float         # slope (amplitude), REML
    nsolves: int


def loo_exact(sys: LinearSystem, f: np.ndarray) -> LOOResult:
    """Rippa (1999): e_k = lambda_k / (B^-1)_kk. Dense inverse diagonal."""
    n = sys.n
    coef = sys.fit(f)
    dinv = np.diag(sla.lu_solve(sys.lu, np.eye(n + M_DRIFT)))[:n]
    e = coef[:n] / dinv
    return LOOResult(e, dinv, 1.0 / dinv, slope_reml(coef[:n], f, sys.b),
                     n + 1)


def distance_colours(X: np.ndarray, radius: float) -> np.ndarray:
    """Greedy graph colouring: two points closer than `radius` never share a
    colour. Number of colours ~ max neighbours inside `radius`."""
    from scipy.spatial import cKDTree
    tree = cKDTree(X)
    nbrs = tree.query_ball_point(X, radius)
    order = np.argsort([-len(nb) for nb in nbrs], kind="stable")
    col = -np.ones(len(X), dtype=np.int64)
    for k in order:
        taken = {col[j] for j in nbrs[k] if col[j] >= 0}
        c = 0
        while c in taken:
            c += 1
        col[k] = c
    return col


def loo_probing(sys: LinearSystem, f: np.ndarray, radius: float,
                batch: int = 64) -> LOOResult:
    """Diagonal of B^-1 by distance-coloured probing (one solve per colour).

    Row k of B^-1 holds the coefficients of the k-th Lagrange function. Where
    those coefficients are small beyond `radius`, (B^-1 z_c)_k ~ (B^-1)_kk
    for every k of colour c. Cost = number of colours. Accuracy must be
    checked against `loo_exact` on a subset (see tests); use exact or
    leave-one-hole-out whenever n allows a dense factorisation.
    """
    n = sys.n
    col = distance_colours(sys.X, radius)
    ncol = int(col.max()) + 1
    dinv = np.empty(n)
    for c0 in range(0, ncol, batch):
        cs = np.arange(c0, min(ncol, c0 + batch))
        Z = np.zeros((n + M_DRIFT, len(cs)))
        sel = np.isin(col, cs)
        Z[np.flatnonzero(sel), col[sel] - c0] = 1.0
        Y = sys.solve(Z)
        dinv[sel] = Y[np.flatnonzero(sel), col[sel] - c0]
    coef = sys.fit(f)
    e = coef[:n] / dinv
    return LOOResult(e, dinv, 1.0 / dinv, slope_reml(coef[:n], f, sys.b),
                     ncol + 1)


def loo_hutchinson(sys: LinearSystem, f: np.ndarray, nprobe: int = 64,
                   seed: int = 0) -> LOOResult:
    """Fallback: Rademacher (Hutchinson/Bekas) diagonal estimator."""
    rng = np.random.default_rng(seed)
    n = sys.n
    Z = np.zeros((n + M_DRIFT, nprobe))
    Z[:n] = rng.choice([-1.0, 1.0], size=(n, nprobe))
    Y = sys.solve(Z)
    dinv = (Z[:n] * Y[:n]).sum(1) / (Z[:n] ** 2).sum(1)
    coef = sys.fit(f)
    e = coef[:n] / dinv
    return LOOResult(e, dinv, 1.0 / dinv, slope_reml(coef[:n], f, sys.b),
                     nprobe + 1)


def loho_exact(sys: LinearSystem, f: np.ndarray, hole_id: np.ndarray,
               holes: Optional[Sequence] = None):
    """Leave-one-HOLE-out (block Rippa): e_H = [(B^-1)_HH]^-1 lambda_H.

    Exact; dense path. Withheld-hole errors support geometry decisions
    (kernel/warp choice, drill targeting), not resource validation.
    Returns dict hole -> residual vector (in data order of that hole).
    """
    coef = sys.fit(f)
    sel = list(np.unique(hole_id) if holes is None else holes)
    idx = [np.flatnonzero(hole_id == h) for h in sel]
    cols = np.concatenate(idx) if idx else np.zeros(0, int)
    out = {}
    # only the columns of B^-1 that the selected holes need (one solve per sample, factor reused)
    for s0 in range(0, len(cols), 2048):
        cc = cols[s0:s0 + 2048]
        E = np.zeros((sys.n + M_DRIFT, len(cc))); E[cc, np.arange(len(cc))] = 1.0
        Y = sys.solve(E)
        for j, c_ in enumerate(cc):
            out.setdefault('_col', {})[c_] = Y[:, j]
    colmap = out.pop('_col', {})
    for h, H in zip(sel, idx):
        BiHH = np.array([colmap[c_][H] for c_ in H])      # (B^-1)_HH (symmetric)
        out[h] = np.linalg.solve(BiHH, coef[H])
    return out


def tune_nugget(X: np.ndarray, f: np.ndarray, hole_id: Optional[np.ndarray] = None,
                taus: Sequence[float] = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
                ) -> tuple[float, dict]:
    """Choose the nugget ratio tau by withheld-hole (or LOO) error.
    Run BEFORE the warp so the warp never compensates for a wrong nugget."""
    scores = {}
    for t in taus:
        sysn = LinearSystem(X, t)
        if hole_id is not None:
            r = np.concatenate(list(loho_exact(sysn, f, hole_id).values()))
        else:
            r = loo_exact(sysn, f).e
        scores[t] = float(np.mean(r ** 2))
    return min(scores, key=scores.get), scores


def slope_loho(sys: LinearSystem, f: np.ndarray, hole_id: np.ndarray,
               holes: Optional[Sequence] = None, max_holes: int = 200, seed: int = 0) -> float:
    """Slope b from withheld whole holes (default for drillhole data).

    For hole H at unit slope, e_H = M_H^-1 lambda_H with M_H = (B^-1)_HH, and Cov(e_H) = b M_H^-1,
    so E[e_H^T M_H e_H] = b |H|. Averaging over holes gives b. Unlike REML, which is dominated by the
    smoothness along each densely sampled hole, this scales the uncertainty to what matters: the
    variation between holes (SYN-LODE test, 13 Dec 2026: REML left 90% intervals covering 29%).
    Up to max_holes holes are used (random, seeded)."""
    sel = np.unique(hole_id) if holes is None else np.asarray(holes)
    if len(sel) > max_holes:
        sel = np.random.default_rng(seed).choice(sel, max_holes, replace=False)
    coef = sys.fit(f)
    num = den = 0.0
    cols = np.concatenate([np.flatnonzero(hole_id == h) for h in sel])
    Y = {}
    for s0 in range(0, len(cols), 2048):
        cc = cols[s0:s0 + 2048]
        E = np.zeros((sys.n + M_DRIFT, len(cc))); E[cc, np.arange(len(cc))] = 1.0
        Z = sys.solve(E)
        for j, c_ in enumerate(cc):
            Y[c_] = Z[:, j]
    for h in sel:
        H = np.flatnonzero(hole_id == h)
        M = np.array([Y[c_][H] for c_ in H])
        lam = coef[H]
        num += float(lam @ np.linalg.solve(M, lam)); den += len(H)
    return float(sys.b * num / den)


def slope_contacts(sys: LinearSystem, f: np.ndarray, hole_id: np.ndarray,
                   contact_tol: float = 1e-9, max_holes: int = 200, seed: int = 0) -> float:
    """Slope b calibrated on CONTACT positions at withheld holes (implicit geometry data).

    Contacts are the on-surface points (|f| <= contact_tol). For each hole H holding a contact p,
    withholding H gives the error e_p of the field at the contact and its unit-slope variance
    v_p = [(M_H)^-1]_pp, M_H = (B^-1)_HH. Then b = mean(e_p^2 / v_p): the slope that makes the
    predicted contact position as uncertain as the contact positions actually are between holes.
    REML and the all-point withheld-hole estimate are dominated by points far from the contact and
    left contact uncertainty too narrow on SYN-LODE (13 Dec 2026). Falls back to slope_loho when
    the data hold no contacts (indicator coding)."""
    contacts = np.abs(f) <= contact_tol
    sel = np.unique(hole_id[contacts])
    if len(sel) == 0:
        return slope_loho(sys, f, hole_id, max_holes=max_holes, seed=seed)
    if len(sel) > max_holes:
        sel = np.random.default_rng(seed).choice(sel, max_holes, replace=False)
    res = loho_exact(sys, f, hole_id, sel)
    coef = sys.fit(f)
    ratios = []
    cols = np.concatenate([np.flatnonzero(hole_id == h) for h in sel])
    Y = {}
    for s0 in range(0, len(cols), 2048):
        cc = cols[s0:s0 + 2048]
        E = np.zeros((sys.n + M_DRIFT, len(cc))); E[cc, np.arange(len(cc))] = 1.0
        Z = sys.solve(E)
        for j, c_ in enumerate(cc):
            Y[c_] = Z[:, j]
    for h in sel:
        H = np.flatnonzero(hole_id == h)
        Minv = np.linalg.inv(np.array([Y[c_][H] for c_ in H]))
        for j in np.flatnonzero(contacts[H]):
            ratios.append(res[h][j] ** 2 / Minv[j, j])
    return float(sys.b * np.mean(ratios))


def slope_reml(lam: np.ndarray, f: np.ndarray, b_used: float) -> float:
    """REML estimate of the slope b (default):
    b_hat = b_used * lambda^T f / (n - m), lambda from the system at b_used.
    lambda^T f = f^T Z (Z^T K Z)^-1 Z^T f >= 0 (drift-filtered quadratic form)."""
    return float(b_used * np.dot(lam, f) / (len(f) - M_DRIFT))


def slope_from_loo(lam: np.ndarray, e: np.ndarray, b_used: float) -> float:
    """b_hat = mean(e_k^2 / var_k) with var_k = b/(B_b^-1)_kk.
    Since e_k = lam_k/(B^-1)_kk this equals b_used * mean(lam_k e_k) ...
    for unit-slope systems (b_used = 1) simply mean(lam*e)."""
    return float(b_used * np.mean(lam * e))


# ----------------------------------------------------------------------------
# 2. Conditional realisations
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# Counter-based random numbers (identical to deeprbf4.hpp splitmix64 streams)
# ----------------------------------------------------------------------------
_U = np.uint64


def _splitmix(z):
    z = np.asarray(z, dtype=np.uint64) + _U(0x9E3779B97F4A7C15)
    z = (z ^ (z >> _U(30))) * _U(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> _U(27))) * _U(0x94D049BB133111EB)
    return z ^ (z >> _U(31))


def rng_key(seed, r, stream, ids):
    with np.errstate(over="ignore"):
        k = _splitmix(_splitmix(_splitmix(np.array([seed], np.uint64)) ^ _U(r)) ^ _U(stream))
        return _splitmix(k ^ np.asarray(ids, dtype=np.uint64))


def rng_u01(h):
    return ((np.asarray(h, np.uint64) >> _U(11)).astype(np.float64) + 0.5) * (1.0 / 9007199254740992.0)


def keyed_normal(seed, r, stream, ids):
    with np.errstate(over="ignore"):
        h = rng_key(seed, r, stream, ids)
        return np.sqrt(-2.0 * np.log(rng_u01(h))) * np.cos(2 * np.pi * rng_u01(_splitmix(h)))


def extent_diagonal(X: np.ndarray) -> float:
    X = np.asarray(X, float)
    return float(np.linalg.norm(np.ptp(X, axis=0))) if len(X) else 0.0


def collocated_pairs(X: np.ndarray, tol: float) -> np.ndarray:
    """(i, j) pairs, i < j, of data closer than tol."""
    from scipy.spatial import cKDTree
    pairs = cKDTree(np.asarray(X, float)).query_pairs(tol, output_type="ndarray")
    return np.sort(pairs, axis=1) if len(pairs) else np.zeros((0, 2), int)


def validate_conditioning(X: np.ndarray, f: np.ndarray, tau: float, coincide_tol: Optional[float] = None) -> dict:
    """Same rules as deeprbf4::validate_conditioning: finite inputs, identifiable affine drift, and no
    collocated data when tau = 0 (the exact system is singular whether their values agree or not)."""
    X = np.asarray(X, float); f = np.asarray(f, float)
    if len(f) != len(X): raise ValueError("X and f sizes differ")
    if len(X) <= M_DRIFT: raise ValueError("need more than 4 data for the linear drift")
    if not np.isfinite(tau) or tau < 0: raise ValueError("tau must be finite and >= 0")
    if not (np.isfinite(X).all() and np.isfinite(f).all()): raise ValueError("non-finite coordinate or value")
    c = X - X.mean(0); sc = np.abs(c).max()
    if not sc > 0: raise ValueError("all data at one location")
    V = np.column_stack([np.ones(len(X)), c / sc]); G = V.T @ V / len(X)
    piv = np.linalg.eigvalsh(G).min()
    if not piv > 1e-12: raise ValueError("data are coplanar or collinear; the affine drift is not identifiable")
    tol = 1e-9 * max(1.0, extent_diagonal(X)) if coincide_tol is None or coincide_tol < 0 else coincide_tol
    pairs = collocated_pairs(X, tol)
    if len(pairs) and tau == 0:
        raise ValueError(f"{len(pairs)} collocated data pair(s) (first: {tuple(pairs[0])}) with tau = 0; resolve by "
                         "support and provenance (resolve_collocated) or model replicates with a nugget")
    return dict(n=len(X), collocated_pairs=len(pairs), drift_min_eig=float(piv))


class SpectralField:
    """Unconditional Gaussian field by random Fourier features.

    Exponential covariance C exp(-h/a) has spectral density proportional to
    (1 + a^2 |w|^2)^-2 in 3D: a multivariate Student-t with nu = 1 scaled
    by 1/a. With a >> domain size its variogram C(1-exp(-h/a)) ~ (C/a) h,
    i.e. the linear GC -b r with b = C/a. The large-scale remainder is
    ~linear over the domain and is removed by the drift when conditioning.
    """

    def __init__(self, b: float, a: float, nfeat: int = 2000, seed: int = 0, realisation: int = 0):
        m = np.arange(nfeat, dtype=np.uint64)
        g = keyed_normal(seed, realisation, 4, m)                                   # chi^2_1 = g^2
        W = keyed_normal(seed, realisation, 3, (3 * m[:, None] + np.arange(3, dtype=np.uint64)[None]).ravel()).reshape(nfeat, 3)
        self.W = W / (a * np.maximum(np.abs(g), 1e-300))[:, None]                    # t_1 / a frequencies
        self.phi = 2 * np.pi * rng_u01(rng_key(seed, realisation, 5, m))
        self.amp = np.sqrt(2.0 * b * a / nfeat)   # C = b a

    def __call__(self, Y: np.ndarray) -> np.ndarray:
        return self.amp * np.cos(Y @ self.W.T + self.phi).sum(1)


@dataclasses.dataclass
class Realisations:
    p_inside: np.ndarray            # P(s<0) per grid node
    fields: Optional[np.ndarray]    # (R, N) if kept
    mean_field: np.ndarray
    masks: Optional[np.ndarray] = None   # (R, N) bool inside masks if kept


def conditional_realisations(sys: LinearSystem, f: np.ndarray,
                             grid: np.ndarray, nreal: int, b: float,
                             a_factor: float = 20.0, nfeat: int = 2000,
                             seed: int = 0, keep: bool = False,
                             batch: int = 32, keep_masks: bool = False,
                             target_nugget: float = 1.0, spectral_range: float = 0.0,
                             node_ids=None, boundary_inside: bool = True,
                             coincide_tol: Optional[float] = None) -> Realisations:
    """Conditioning by kriging (Journel 1974), batched solves.

    s_c = s*(x) + Z(x) - Z*(x), with Z unconditional (+ nugget noise at data)
    and * the RBF/UK interpolant through the data locations (same B).

    target_nugget: share of the nugget variance b*tau added, independently per
    node and realisation, at the prediction points. 1.0 = sample (composite)
    support; use the variance-reduction factor of the block for block support;
    0.0 = the smooth latent field (contacts / geometry only). Leaving the nugget
    out where tau is large makes P(inside) badly overconfident (Kilamongo test,
    13 Dec 2026: predicted 0.4% inside where 16.7% was observed).

    4.0.1: the spectral range comes from the data extent (or ``spectral_range``), never from the
    query nodes, and every draw is keyed by (seed, realisation, stream, id), so adding nodes or
    tiling a grid cannot change another node's result. With tau = 0, nodes on data take the
    datum exactly; nodes on a zero contact follow ``boundary_inside``. Invalid conditioning raises.
    """
    X, n = sys.X, sys.n
    f = np.asarray(f, float); grid = np.asarray(grid, float)
    if nreal < 1 or nfeat < 1 or not a_factor > 0 or not np.isfinite(spectral_range) or spectral_range < 0 \
            or not np.isfinite(target_nugget) or target_nugget < 0 or not (np.isfinite(b) and b > 0):
        raise ValueError("invalid realisation options")
    if not np.isfinite(grid).all(): raise ValueError("non-finite node")
    validate_conditioning(X, f, sys.tau, coincide_tol)
    a = spectral_range if spectral_range > 0 else a_factor * extent_diagonal(X)
    ids = np.arange(len(grid), dtype=np.uint64) if node_ids is None else np.asarray(node_ids, dtype=np.uint64)
    if len(ids) != len(grid): raise ValueError("node_ids must have one ID per node")
    tie = np.full(len(grid), -1)
    if sys.tau == 0:
        from scipy.spatial import cKDTree
        tol = 1e-9 * max(1.0, extent_diagonal(X)) if coincide_tol is None or coincide_tol < 0 else coincide_tol
        d, j = cKDTree(X).query(grid, distance_upper_bound=tol if tol > 0 else 1e-300)
        tie = np.where(np.isfinite(d), j, -1)
    tied = tie >= 0
    coef0 = sys.fit(f)
    s_star = evaluate(coef0, X, grid, sys.b)
    count = np.zeros(len(grid))
    acc = np.zeros(len(grid))
    keepers = [] if keep else None
    masks = np.zeros((nreal, len(grid)), dtype=bool) if keep_masks else None
    for r0 in range(0, nreal, batch):
        rs = range(r0, min(nreal, r0 + batch))
        fields = [SpectralField(b, a, nfeat, seed, r) for r in rs]
        rhs = np.zeros((n + M_DRIFT, len(fields)))
        for j, (r, Zf) in enumerate(zip(rs, fields)):
            noise = np.sqrt(b * sys.tau) * keyed_normal(seed, r, 1, np.arange(n, dtype=np.uint64)) if sys.tau > 0 else 0.0
            rhs[:n, j] = Zf(X) + noise
        # unit-slope system: interpolant is slope-free when tau is a ratio
        coefs = sys.solve(rhs)
        if not np.isfinite(coefs).all(): raise RuntimeError("solve returned non-finite coefficients")
        for j, (r, Zf) in enumerate(zip(rs, fields)):
            sc = s_star + Zf(grid) - evaluate(coefs[:, j], X, grid, sys.b)
            if target_nugget > 0 and sys.tau > 0:
                sc = sc + np.sqrt(target_nugget * b * sys.tau) * keyed_normal(seed, r, 2, ids)
            sc[tied] = f[tie[tied]]
            if not np.isfinite(sc).all(): raise RuntimeError("non-finite field; run invalidated")
            inside = (sc < 0.0) | ((sc == 0.0) & boundary_inside)
            count += inside
            acc += sc
            if keep:
                keepers.append(sc)
            if keep_masks:
                masks[r] = inside
    return Realisations(count / nreal,
                        np.array(keepers) if keep else None, acc / nreal,
                        masks)


# ----------------------------------------------------------------------------
# 3. Learned diffeomorphic warp
# ----------------------------------------------------------------------------

class VelocityWarp:
    """phi(x) = flow at t=1 of dx/dt = v(x), v(x) = W psi(x).

    psi: 2M random Fourier features (cos, sin) at length scale `ell`
    (geological wavelength). Parameters theta = W (3 x 2M).
    Invertibility: each Euler/RK step with h * Lip(v) < 1/2 is injective;
    `nsteps` is chosen from the Lipschitz bound. Jacobian determinant is also
    checked on the grid before a warp is accepted.
    """

    def __init__(self, nfeat: int, ell: float, centre: np.ndarray,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        self.Om = rng.standard_normal((nfeat, 3)) / ell
        self.ph = rng.uniform(0, 2 * np.pi, nfeat)
        self.centre = centre
        self.nfeat = nfeat
        self.theta = np.zeros((3, 2 * nfeat))

    @property
    def nparams(self) -> int:
        return 3 * 2 * self.nfeat

    def set(self, flat: np.ndarray):
        self.theta = flat.reshape(3, 2 * self.nfeat)

    def v(self, Y: np.ndarray) -> np.ndarray:
        arg = (Y - self.centre) @ self.Om.T + self.ph
        psi = np.hstack([np.cos(arg), np.sin(arg)])
        return psi @ self.theta.T

    def lipschitz(self) -> float:
        w = np.linalg.norm(self.Om, axis=1)
        wn = np.concatenate([w, w])
        return float(np.sum(np.linalg.norm(self.theta, axis=0) * wn))

    def nsteps(self) -> int:
        return max(4, int(np.ceil(2.0 * self.lipschitz())) * 2)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        T = self.nsteps()
        h = 1.0 / T
        Y = X.copy()
        for _ in range(T):  # RK4
            k1 = self.v(Y)
            k2 = self.v(Y + 0.5 * h * k1)
            k3 = self.v(Y + 0.5 * h * k2)
            k4 = self.v(Y + h * k3)
            Y = Y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return Y

    def jacobian(self, X: np.ndarray, eps: float = 1e-3) -> np.ndarray:
        """(N,3,3) by central differences of the flow map."""
        J = np.empty((len(X), 3, 3))
        for d in range(3):
            dx = np.zeros(3)
            dx[d] = eps
            J[:, :, d] = (self(X + dx) - self(X - dx)) / (2 * eps)
        return J


@dataclasses.dataclass
class WarpFit:
    accepted: bool
    theta: np.ndarray
    loss0: float
    loss1: float
    min_detJ: float
    message: str


def warp_objective(warp: VelocityWarp, X: np.ndarray, f: np.ndarray,
                   tau: float, orient_pts: Optional[np.ndarray] = None,
                   orient_nrm: Optional[np.ndarray] = None,
                   alpha: float = 1.0, beta: float = 1e-3,
                   hole_id: Optional[np.ndarray] = None,
                   holes: Optional[Sequence] = None,
                   loo: str = "exact", radius: float = 1.0,
                   vol_pts: Optional[np.ndarray] = None,
                   gamma: float = 0.1) -> float:
    U = warp(X)
    sys = LinearSystem(U, tau)
    if hole_id is not None:
        res = loho_exact(sys, f, hole_id, holes)
        mse = float(np.mean(np.concatenate(list(res.values())) ** 2))
    elif loo == "exact":
        mse = float(np.mean(loo_exact(sys, f).e ** 2))
    else:
        mse = float(np.mean(loo_probing(sys, f, radius).e ** 2))
    loss = mse / (np.var(f) + 1e-12)
    if orient_pts is not None and len(orient_pts):
        coef = sys.fit(f)
        J = warp.jacobian(orient_pts)
        gu = gradient(coef, U, warp(orient_pts))
        gx = np.einsum("nji,nj->ni", J, gu)       # J^T grad_u
        cos2 = (np.sum(gx * orient_nrm, 1) ** 2 /
                (np.sum(gx * gx, 1) * np.sum(orient_nrm ** 2, 1) + 1e-30))
        loss += alpha * float(np.mean(1.0 - cos2))
    loss += beta * float(np.sum(warp.theta ** 2))
    if vol_pts is not None and gamma > 0:
        # penalise strong local compression/expansion: (log det J)^2
        det = np.linalg.det(warp.jacobian(vol_pts))
        if np.any(det <= 0):
            return 1e6
        loss += gamma * float(np.mean(np.log(det) ** 2))
    return loss


def fit_warp(X: np.ndarray, f: np.ndarray, grid_check: np.ndarray,
             nfeat: int = 6, ell: Optional[float] = None, tau: float = 0.0,
             orient_pts=None, orient_nrm=None, alpha: float = 1.0,
             beta: float = 1e-3, gamma: float = 0.1, hole_id=None,
             min_gain: float = 0.10, min_det: float = 0.2,
             max_det: float = 5.0, maxiter: int = 3000,
             seed: int = 0, max_points: int = 3000) -> tuple[VelocityWarp, WarpFit]:
    """Train the warp; accept only if
      (i)  the withheld-hole error on CHECK holes (never used for tuning)
           improves by > min_gain (relative), and
      (ii) min_det < det J < max_det everywhere on grid_check.
    Otherwise return the identity warp (automatic fallback).
    Without hole_id, every sample is treated as its own 'hole'."""
    if hole_id is None:
        hole_id = np.arange(len(X))
    rsplit = np.random.default_rng(seed + 31)
    uh = rsplit.permutation(np.unique(hole_id))
    tune, chk = uh[: len(uh) // 2], uh[len(uh) // 2:]
    # The tuning objective sees ONLY the tuning holes: check holes are neither predicted nor used as
    # conditioning data while the warp is fitted (4.0.1; 4.0.0 kept them in the tuning system, so their
    # values shaped the warp they were then used to accept). Large problems: a random subset of whole
    # tuning holes holding at most max_points samples. Acceptance is judged on the check holes with the
    # full data set (exact block leave-one-hole-out from one factorisation).
    in_tune = np.isin(hole_id, tune)
    Xo, fo, ho = X[in_tune], f[in_tune], hole_id[in_tune]
    if len(Xo) > max_points:
        keep_h, cnt = [], 0
        for h in rsplit.permutation(np.unique(ho)):
            m = int(np.sum(ho == h))
            if cnt + m > max_points:
                continue
            keep_h.append(h); cnt += m
        msk = np.isin(ho, keep_h)
        Xo, fo, ho = Xo[msk], fo[msk], ho[msk]
        tune = np.array([h for h in tune if h in set(keep_h)])
    L = float(np.linalg.norm(np.ptp(X, axis=0)))
    ell = ell or 0.5 * L
    warp = VelocityWarp(nfeat, ell, X.mean(0), seed)
    scale = L  # theta in units of length
    rs = np.random.default_rng(seed + 17)
    vol_pts = grid_check[rs.choice(len(grid_check),
                                   min(150, len(grid_check)), replace=False)]

    def obj(t):
        warp.set(t * scale)
        if warp.lipschitz() > 20.0:
            return 1e6
        return warp_objective(warp, Xo, fo, tau, orient_pts, orient_nrm,
                              alpha, beta / scale ** 2, ho, tune,
                              vol_pts=vol_pts, gamma=gamma)

    def check_err(t):
        warp.set(t * scale)
        res = loho_exact(LinearSystem(warp(X), tau), f, hole_id, chk)
        return float(np.mean(np.concatenate(list(res.values())) ** 2))

    t0 = np.zeros(warp.nparams)
    c0 = check_err(t0)
    res = minimize(obj, t0, method="Powell",
                   options={"maxfev": maxiter, "xtol": 1e-4, "ftol": 1e-6})
    c1 = check_err(res.x)
    loss0, loss1 = c0, c1          # reported: check-hole MSE before/after
    warp.set(res.x * scale)
    det = np.linalg.det(warp.jacobian(grid_check))
    mind, maxd = float(det.min()), float(det.max())
    gain_ok = loss1 < (1 - min_gain) * loss0
    det_ok = (mind > min_det) and (maxd < max_det)
    ok = gain_ok and det_ok
    msg = "accepted" if ok else (
        "rejected: gain below threshold" if not gain_ok
        else f"rejected: det J range [{mind:.3f}, {maxd:.3f}] outside "
             f"[{min_det}, {max_det}]")
    if not ok:
        warp.set(np.zeros(warp.nparams))
    return warp, WarpFit(ok, warp.theta.copy(), loss0, loss1, mind, msg)


# ----------------------------------------------------------------------------
# 4. Pipeline
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class PipelineResult:
    warp: WarpFit
    loo: LOOResult
    real: Realisations


def run_pipeline(X, f, grid, nreal=200, tau=None, hole_id=None,
                 orient_pts=None, orient_nrm=None, use_warp=True,
                 seed=0, nfeat=6, maxiter=3000) -> PipelineResult:
    """nugget -> warp (optional, with fallback) -> LOO + slope -> realisations."""
    if tau is None:
        tau, _ = tune_nugget(X, f, hole_id)
    if use_warp:
        warp, wf = fit_warp(X, f, grid, nfeat=nfeat, tau=tau,
                            orient_pts=orient_pts, orient_nrm=orient_nrm,
                            hole_id=hole_id, seed=seed, maxiter=maxiter)
    else:
        warp = VelocityWarp(1, 1.0, X.mean(0))
        wf = WarpFit(False, warp.theta, np.nan, np.nan, 1.0, "not requested")
    U, G = warp(X), warp(grid)
    sys = LinearSystem(U, tau)
    lo = loo_exact(sys, f)
    b_use = slope_contacts(sys, f, hole_id) if hole_id is not None else lo.b_hat
    real = conditional_realisations(sys, f, G, nreal, max(b_use, 1e-12),
                                    seed=seed)
    return PipelineResult(wf, lo, real)


def shell_levels(p_inside: np.ndarray) -> dict:
    """Iso-levels on P(inside) to contour into P10/P50/P90 shells.
    P90 shell = the volume inside with probability >= 0.9 (conservative)."""
    return {"P90": 0.9, "P50": 0.5, "P10": 0.1}
