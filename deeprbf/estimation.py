# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
# Founder and CEO: Ramadhani W. Ndonde.
"""Regression kriging / kriging with external drift, empirical Bayes kriging and Bayesian maximum entropy (4.1).

All three share one covariance model (nugget + spherical / exponential / gaussian structures, anisotropy in the
dip / dip-azimuth / pitch convention of workflow.anisotropy) and a moving neighbourhood (k nearest samples in the
anisotropic metric), so they run on real data sizes.

* kriging_external_drift / regression_kriging: the trend is a linear function of covariates (for example a
  geophysics grid, depth below surface, another element) plus optionally the coordinates; the residual is kriged.
  With GLS, regression kriging and kriging with external drift give the same prediction (Hengl et al. 2007); the
  variance includes the trend-estimation term.
* empirical_bayes_kriging: the semivariogram is not fixed. For each local subset, semivariograms are re-estimated
  from data simulated with the subset's fitted model; prediction and variance are the mixture over that spectrum,
  so semivariogram uncertainty reaches the prediction variance (Krivoruchko 2012).
* bme: hard data plus soft data, either intervals [low, high] (e.g. below detection, visual estimates) or Gaussian
  (mean, sd). Under a Gaussian prior, the posterior at a node is obtained by sampling the soft values from the
  truncated conditional distribution (Gibbs) and averaging the conditional Gaussians (Christakos 1990; Serre and
  Christakos 1999). Gaussian soft data reduce to kriging with measurement error.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree

_TYPES = ('spherical', 'exponential', 'gaussian')


class Covariance:
    """C(h) = nugget * [h = 0] + sum sill_i * rho_i(h_i), h_i the anisotropic distance with ranges r_i (practical
    ranges for exponential and gaussian)."""
    def __init__(self, nugget, structures, dip=0.0, dip_azimuth=0.0, pitch=0.0):
        from .workflow.anisotropy import axes
        self.nugget = float(nugget); self.structures = [(t, float(s), np.asarray(r, float)) for t, s, r in structures]
        for t, s, r in self.structures:
            if t not in _TYPES or s < 0 or r.shape != (3,) or (r <= 0).any(): raise ValueError(f'bad structure {(t, s, r)}')
        if self.nugget < 0: raise ValueError('nugget must be >= 0')
        self.A = axes(dip, dip_azimuth, pitch); self.angles = (dip, dip_azimuth, pitch)

    @property
    def sill(self): return self.nugget + sum(s for _, s, _ in self.structures)

    def __call__(self, P, Q, same=False):
        P = np.atleast_2d(P) @ self.A.T; Q = np.atleast_2d(Q) @ self.A.T; C = np.zeros((len(P), len(Q)))
        for t, s, r in self.structures:
            h = np.sqrt((((P[:, None, :] - Q[None, :, :]) / r) ** 2).sum(-1))
            C += s * (np.where(h < 1, 1 - 1.5 * h + 0.5 * h ** 3, 0.0) if t == 'spherical' else np.exp(-3 * h) if t == 'exponential' else np.exp(-3 * h * h))
        d = np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1)); C += self.nugget * (d < 1e-9)   # coincident points
        if same: C[np.diag_indices_from(C)] += 1e-10 * self.sill                                       # duplicates stay solvable
        return C

    def metric(self, X):
        """Coordinates in which the first structure's anisotropy is isotropic (for neighbour search)."""
        return (np.atleast_2d(X) @ self.A.T) / self.structures[0][2]


def experimental_variogram(X, v, nlags=15, maxdist=None, cov=None):
    """Omnidirectional experimental semivariogram (in the anisotropic metric of `cov` if given; then lag distances
    are in units of the first structure's ranges)."""
    P = cov.metric(X) if cov is not None else np.asarray(X, float); v = np.asarray(v, float)
    n = len(P); i, j = np.triu_indices(n, 1)
    if len(i) > 2_000_000:
        sel = np.random.default_rng(0).choice(len(i), 2_000_000, replace=False); i, j = i[sel], j[sel]
    d = np.linalg.norm(P[i] - P[j], axis=1); g = 0.5 * (v[i] - v[j]) ** 2
    md = maxdist or np.percentile(d, 50); e = np.linspace(0, md, nlags + 1); k = np.digitize(d, e) - 1; ok = (k >= 0) & (k < nlags)
    cnt = np.bincount(k[ok], minlength=nlags); gam = np.bincount(k[ok], g[ok], nlags) / np.maximum(cnt, 1); lag = np.bincount(k[ok], d[ok], nlags) / np.maximum(cnt, 1)
    m = cnt > 0; return lag[m], gam[m], cnt[m]


def fit_variogram(lag, gam, cnt, kind='exponential'):
    """Weighted least squares fit of nugget + one isotropic structure (weights n / gamma^2, Cressie 1985).
    Returns (nugget, sill, range)."""
    from scipy.optimize import least_squares
    rho = {'spherical': lambda h: np.where(h < 1, 1.5 * h - 0.5 * h ** 3, 1.0), 'exponential': lambda h: 1 - np.exp(-3 * h),
           'gaussian': lambda h: 1 - np.exp(-3 * h * h)}[kind]
    s0 = max(float(np.max(gam)), 1e-12); r0 = float(np.max(lag)) / 2 or 1.0
    def res(p): m = p[0] + p[1] * rho(lag / p[2]); return np.sqrt(cnt) * (m - gam) / np.maximum(m, 1e-12)
    r = least_squares(res, [0.1 * s0, 0.9 * s0, r0], bounds=([0, 1e-12, 1e-6 * r0], [s0 * 2, s0 * 4, 20 * r0]))
    return float(r.x[0]), float(r.x[1]), float(r.x[2])


def _neighbours(cov, X, Q, k):
    tree = cKDTree(cov.metric(X)); k = min(k, len(X)); return tree.query(cov.metric(Q), k=k)[1].reshape(len(Q), k)


def _drift(X, covariates, coords):
    F = [np.ones((len(X), 1))]
    if covariates is not None: F.append(np.asarray(covariates, float).reshape(len(X), -1))
    if coords: F.append(np.asarray(X, float) - 0.0)
    return np.hstack(F)


def kriging_external_drift(X, v, Q, cov, covariates=None, covariates_q=None, coords=False, k=32):
    """Kriging with external drift (universal kriging with covariates as drift functions), moving neighbourhood.
    Returns (prediction, variance). With no covariates and coords=False this is ordinary kriging."""
    X, Q, v = np.asarray(X, float), np.asarray(Q, float), np.asarray(v, float)
    F = _drift(X, covariates, coords); Fq = _drift(Q, covariates_q, coords)
    if F.shape[1] != Fq.shape[1]: raise ValueError('covariates and covariates_q must have the same columns')
    J = _neighbours(cov, X, Q, k); p = F.shape[1]; pred = np.empty(len(Q)); var = np.empty(len(Q))
    for i, j in enumerate(J):
        C = cov(X[j], X[j], same=True); c0 = cov(X[j], Q[i:i + 1])[:, 0]; Fj = F[j]
        A = np.block([[C, Fj], [Fj.T, np.zeros((p, p))]]); b = np.r_[c0, Fq[i]]
        try: w = np.linalg.solve(A, b)
        except np.linalg.LinAlgError: w = np.linalg.lstsq(A, b, rcond=None)[0]
        pred[i] = w[:len(j)] @ v[j]; var[i] = cov.sill - w @ b
    return pred, np.maximum(var, 0.0)


def regression_kriging(X, v, Q, cov, covariates, covariates_q, coords=False, k=32, method='gls'):
    """Regression kriging: trend = covariates (and optionally coordinates) fitted by GLS (global, with `cov`) or OLS,
    plus simple kriging of the residuals in a moving neighbourhood. Returns dict(prediction, variance, trend,
    residual, coefficients). The variance adds the trend-estimation term (x0 - X' lambda)' (F' C^-1 F)^-1 (...)."""
    X, Q, v = np.asarray(X, float), np.asarray(Q, float), np.asarray(v, float)
    F = _drift(X, covariates, coords); Fq = _drift(Q, covariates_q, coords)
    if method == 'gls':
        if len(X) > 6000: raise ValueError('GLS trend needs n <= 6000; use method="ols" or kriging_external_drift')
        C = cov(X, X, same=True); Ci_F = np.linalg.solve(C, F); M = F.T @ Ci_F; beta = np.linalg.solve(M, Ci_F.T @ v); Minv = np.linalg.inv(M)
    elif method == 'ols':
        beta = np.linalg.lstsq(F, v, rcond=None)[0]; Minv = np.linalg.pinv(F.T @ F) * np.var(v - F @ beta)
    else: raise ValueError('method must be "gls" or "ols"')
    r = v - F @ beta; trend = Fq @ beta
    J = _neighbours(cov, X, Q, k); res = np.empty(len(Q)); var = np.empty(len(Q))
    for i, j in enumerate(J):
        Cj = cov(X[j], X[j], same=True); c0 = cov(X[j], Q[i:i + 1])[:, 0]; w = np.linalg.solve(Cj, c0)
        res[i] = w @ r[j]; d = Fq[i] - F[j].T @ w; var[i] = cov.sill - w @ c0 + d @ Minv @ d
    return dict(prediction=trend + res, variance=np.maximum(var, 0.0), trend=trend, residual=res, coefficients=beta)


# ----------------------------------------------------------------------------------------------- empirical Bayes kriging
def _rho(kind, h):
    return (np.where(h < 1, 1 - 1.5 * h + 0.5 * h ** 3, 0.0) if kind == 'spherical' else np.exp(-3 * h) if kind == 'exponential' else np.exp(-3 * h * h))


def _mixture_quantiles(mu, sd, qs, iters=60):
    """Quantiles of equal-weight Gaussian mixtures: mu, sd shaped (m, S)."""
    from scipy.special import ndtr
    lo = (mu - 6 * sd).min(1); hi = (mu + 6 * sd).max(1); out = []
    for q in qs:
        a, b = lo.copy(), hi.copy()
        for _ in range(iters):
            c = 0.5 * (a + b); F = ndtr((c[:, None] - mu) / sd).mean(1); a = np.where(F < q, c, a); b = np.where(F < q, b, c)
        out.append(0.5 * (a + b))
    return out


def empirical_bayes_kriging(X, v, Q, subset_size=100, n_sim=100, kind='exponential', transform=None, k=24, frame=None,
                            seed=0, quantiles=(0.1, 0.5, 0.9)):
    """Empirical Bayes kriging. Data are split into overlapping local subsets (`subset_size` nearest samples to each of
    ceil(n / subset_size) k-means centres). In each subset a semivariogram (nugget + `kind`) is fitted, then `n_sim`
    times: data are simulated at the subset's locations from that semivariogram and the semivariogram is re-fitted,
    giving a spectrum of semivariograms. Each node uses the spectrum of its nearest subset centre: ordinary kriging
    with every member (k nearest samples), mixed with equal weights; the variance is the mixture variance (mean of
    variances + variance of means), so semivariogram uncertainty is included. transform='log' works on log values
    and back-transforms each member as a lognormal. `frame` (callable) maps coordinates first (anisotropy).
    Returns dict(prediction, variance, p10/p50/p90 by default, spectra)."""
    from scipy.cluster.vq import kmeans2
    rng = np.random.default_rng(seed); X = np.asarray(X, float); Q = np.asarray(Q, float); v = np.asarray(v, float)
    if transform == 'log':
        if (v <= 0).any(): raise ValueError('log transform needs positive values')
        y = np.log(v)
    elif transform is None: y = v.copy()
    else: raise ValueError('transform must be None or "log"')
    P = frame(X) if frame is not None else X; PQ = frame(Q) if frame is not None else Q
    ns = max(1, int(np.ceil(len(P) / subset_size)))
    cent = P[rng.choice(len(P), ns, replace=False)] if ns > 1 else P.mean(0, keepdims=True)
    if ns > 1: cent, _ = kmeans2(P, cent, minit='matrix', seed=seed)
    tree = cKDTree(P); spectra = []
    for c in cent:
        idx = tree.query(c, k=min(subset_size, len(P)))[1]; Ps, ys = P[idx], y[idx]
        lag, gam, cnt = experimental_variogram(Ps, ys, nlags=12)
        nug, sil, rng_ = fit_variogram(lag, gam, cnt, kind); members = []
        D = np.linalg.norm(Ps[:, None] - Ps[None], axis=2)
        for _ in range(n_sim):
            C = sil * _rho(kind, D / rng_) + nug * np.eye(len(Ps)) + 1e-10 * np.eye(len(Ps))
            L = np.linalg.cholesky(C); z = ys.mean() + L @ rng.standard_normal(len(Ps))
            l2, g2, c2 = experimental_variogram(Ps, z, nlags=12)
            try: members.append(fit_variogram(l2, g2, c2, kind))
            except Exception: members.append((nug, sil, rng_))
        spectra.append(np.asarray(members))
    which = cKDTree(cent).query(PQ)[1]; J = tree.query(PQ, k=min(k, len(P)))[1].reshape(len(PQ), -1)
    mu = np.empty((len(PQ), n_sim)); sd = np.empty((len(PQ), n_sim))
    for i in range(len(PQ)):
        S = spectra[which[i]]; j = J[i]; nug, sil, rr = S[:, 0, None, None], S[:, 1, None, None], S[:, 2, None, None]
        Dd = np.linalg.norm(P[j][:, None] - P[j][None], axis=2)[None]; d0 = np.linalg.norm(P[j] - PQ[i], axis=1)[None, :, None]
        C = sil * _rho(kind, Dd / rr) + nug * np.eye(len(j))[None]; c0 = sil * _rho(kind, d0 / rr) + nug * (d0 < 1e-9)
        n = len(j); A = np.zeros((n_sim, n + 1, n + 1)); A[:, :n, :n] = C; A[:, :n, n] = 1; A[:, n, :n] = 1
        b = np.concatenate([c0, np.ones((n_sim, 1, 1))], 1)
        w = np.linalg.solve(A, b)[..., 0]
        mu[i] = w[:, :n] @ y[j]; var = (S[:, 0] + S[:, 1]) - (w * b[..., 0]).sum(1); sd[i] = np.sqrt(np.maximum(var, 1e-12))
    if transform == 'log':
        m_b = np.exp(mu + sd ** 2 / 2); v_b = (np.exp(sd ** 2) - 1) * np.exp(2 * mu + sd ** 2)
        pred = m_b.mean(1); varm = v_b.mean(1) + m_b.var(1)
        qv = [np.exp(q) for q in _mixture_quantiles(mu, sd, quantiles)]
    else:
        pred = mu.mean(1); varm = (sd ** 2).mean(1) + mu.var(1); qv = _mixture_quantiles(mu, sd, quantiles)
    out = dict(prediction=pred, variance=varm, spectra=[s.tolist() for s in spectra], subsets=int(ns), n_sim=n_sim, kind=kind, transform=transform)
    for q, a in zip(quantiles, qv): out[f'p{int(round(100 * q))}'] = a
    return out


# --------------------------------------------------------------------------------------- Bayesian maximum entropy (BME)
def bme(X_hard, v_hard, Q, cov, mean=None, X_soft=None, soft_low=None, soft_high=None, soft_mean=None, soft_sd=None,
        k_hard=20, k_soft=10, n_samples=400, burn=100, seed=0, quantiles=(0.1, 0.5, 0.9)):
    """BME posterior at nodes Q under a Gaussian prior (constant `mean`, default the hard-data mean; covariance `cov`).

    Soft data at X_soft are either intervals (soft_low / soft_high; use -inf / inf for one-sided, e.g. below
    detection limit: low = -inf, high = DL) or Gaussian (soft_mean / soft_sd; treated as hard data with measurement
    error variance soft_sd^2). Per node, the k nearest hard and soft data are used. Interval values are sampled from
    their truncated Gaussian distribution conditional on the hard data (Gibbs sampling) and the posterior of the node
    is the mixture of the resulting conditional Gaussians. Returns dict(mean, variance, p10/p50/p90)."""
    from scipy.special import ndtr, ndtri
    rng = np.random.default_rng(seed); Xh = np.asarray(X_hard, float); vh = np.asarray(v_hard, float); Q = np.asarray(Q, float)
    mu0 = float(vh.mean()) if mean is None else float(mean); E = np.zeros(len(Xh))
    Xi = np.empty((0, 3)); lo = hi = np.empty(0)
    if X_soft is not None:
        Xs = np.asarray(X_soft, float)
        if soft_mean is not None:                                         # Gaussian soft data -> hard with error
            Xh = np.vstack([Xh, Xs]); vh = np.r_[vh, np.asarray(soft_mean, float)]; E = np.r_[E, np.asarray(soft_sd, float) ** 2]
        else:
            lo = np.asarray(soft_low, float) * np.ones(len(Xs)); hi = np.asarray(soft_high, float) * np.ones(len(Xs))
            if (lo >= hi).any(): raise ValueError('soft_low must be below soft_high')
            inf = np.isfinite(lo) | np.isfinite(hi)                         # unbounded intervals carry no information
            Xi, lo, hi = Xs[inf], lo[inf], hi[inf]
    Jh = _neighbours(cov, Xh, Q, k_hard); Ji = _neighbours(cov, Xi, Q, k_soft) if len(Xi) else None
    out_m = np.empty(len(Q)); out_v = np.empty(len(Q)); qs = np.empty((len(quantiles), len(Q)))
    for i in range(len(Q)):
        jh = Jh[i]; ji = Ji[i] if Ji is not None else np.array([], int)
        Hh = Xh[jh]; Ch = cov(Hh, Hh, same=True) + np.diag(E[jh]); rh = vh[jh] - mu0
        U = np.vstack([Xi[ji], Q[i:i + 1]]) if len(ji) else Q[i:i + 1]
        Cuh = cov(U, Hh); Cuu = cov(U, U, same=True)
        W = np.linalg.solve(Ch, Cuh.T).T; m = mu0 + W @ rh; S = Cuu - W @ Cuh.T; S = 0.5 * (S + S.T)
        if not len(ji):
            out_m[i], out_v[i] = m[0], max(S[0, 0], 0.0)
            qs[:, i] = m[0] + np.sqrt(max(S[0, 0], 1e-300)) * ndtri(np.asarray(quantiles)); continue
        ns = len(ji); ms, m0 = m[:ns], m[ns]; Sss = S[:ns, :ns] + 1e-10 * np.eye(ns); S0s = S[ns, :ns]
        P_ = np.linalg.inv(Sss); a, b = lo[ji], hi[ji]
        s = np.clip(ms, a, b); s = np.where(np.isfinite(s), s, np.where(np.isfinite(a), a, b)); draws = []
        for it in range(burn + n_samples):
            for t in range(ns):
                pv = 1.0 / P_[t, t]; cm = ms[t] - pv * (P_[t] @ (s - ms) - P_[t, t] * (s[t] - ms[t])); sd_ = np.sqrt(pv)
                ua, ub = ndtr((a[t] - cm) / sd_), ndtr((b[t] - cm) / sd_)
                s[t] = cm + sd_ * ndtri(np.clip(ua + (ub - ua) * rng.random(), 1e-12, 1 - 1e-12))
            if it >= burn: draws.append(s.copy())
        Dr = np.asarray(draws); g = np.linalg.solve(Sss, S0s); cmean = m0 + (Dr - ms) @ g; cvar = max(S[ns, ns] - S0s @ g, 0.0)
        out_m[i] = cmean.mean(); out_v[i] = cvar + cmean.var()
        x = cmean + np.sqrt(cvar) * rng.standard_normal(len(cmean)); qs[:, i] = np.quantile(x, quantiles)
    out = dict(mean=out_m, variance=out_v, prior_mean=mu0, soft_intervals=int(len(Xi)))
    for q, a_ in zip(quantiles, qs): out[f'p{int(round(100 * q))}'] = a_
    return out
