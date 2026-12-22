"""
DeepRBF 4.0 - decision layer (reference implementation).

Built on the conditional realisations of deeprbf4_ref:

  * Tonnage and volume uncertainty per realisation (P10/P50/P90).
  * Drill targeting: boundary-entropy score and an ensemble value-of-
    information score (expected reduction of tonnage variance), with greedy
    multi-hole selection that conditions on earlier picks.
  * Multi-domain categorical model by precedence: one label per block per
    realisation, so no gaps or overlaps by construction.
  * Known-fault blocks (EXPERIMENTAL): independent models per fault block.
  * Adaptive octree evaluation: fine cells only near the boundary band.

Withheld-hole and VOI numbers support geometry and drilling decisions; they
are not a measure of the resource model.
"""
from __future__ import annotations

import dataclasses
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree

from . import _reference as d4

# ----------------------------------------------------------------------------
# Tonnage and volume uncertainty
# ----------------------------------------------------------------------------


@dataclasses.dataclass
class TonnageResult:
    volume: np.ndarray       # (R,) m3 per realisation
    tonnes: np.ndarray       # (R,) t per realisation
    p10: float               # tonnes exceeded with 90% probability
    p50: float
    p90: float               # tonnes exceeded with 10% probability
    mean: float
    cv: float


def tonnage(masks: np.ndarray, block_volume, density=1.0) -> TonnageResult:
    """masks: (R, N) bool inside; block_volume: scalar or (N,) m3 (octree
    leaves have variable volume); density: scalar or (N,) t/m3.

    Convention: P10 is the LOW case (10th percentile), P90 the HIGH case.
    """
    v = np.broadcast_to(np.asarray(block_volume, float), masks.shape[1:])
    rho = np.broadcast_to(np.asarray(density, float), masks.shape[1:])
    vol = masks @ v
    t = masks @ (v * rho)
    q10, q50, q90 = np.percentile(t, [10, 50, 90])
    return TonnageResult(vol, t, float(q10), float(q50), float(q90),
                         float(t.mean()), float(t.std() / max(t.mean(), 1e-30)))


# ----------------------------------------------------------------------------
# Drill targeting
# ----------------------------------------------------------------------------


@dataclasses.dataclass
class Candidate:
    collar: np.ndarray       # (3,) x, y, z
    azimuth: float           # degrees clockwise from north (+y)
    dip: float               # degrees, negative downwards (e.g. -60)
    length: float            # m
    name: str = ""

    def trace(self, spacing: float) -> np.ndarray:
        az, dp = np.deg2rad(self.azimuth), np.deg2rad(self.dip)
        d = np.array([np.sin(az) * np.cos(dp), np.cos(az) * np.cos(dp),
                      np.sin(dp)])
        t = np.arange(0.0, self.length + 1e-9, spacing)
        return np.asarray(self.collar, float)[None, :] + t[:, None] * d


def _trace_nodes(tree: cKDTree, cand: Candidate, spacing: float,
                 max_dist: float) -> np.ndarray:
    pts = cand.trace(spacing)
    dist, idx = tree.query(pts)
    return idx[dist <= max_dist]


def entropy_scores(p_inside: np.ndarray, grid: np.ndarray,
                   cands: Sequence[Candidate], spacing: float,
                   max_dist: float, block_volume=1.0) -> np.ndarray:
    """Sum of binary entropy H(p) x volume of the blocks a hole passes
    through: high where the boundary is most uncertain. Fast screening."""
    p = np.clip(p_inside, 1e-12, 1 - 1e-12)
    H = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    v = np.broadcast_to(np.asarray(block_volume, float), p.shape)
    tree = cKDTree(grid)
    return np.array([float(np.sum((H * v)[_trace_nodes(tree, c, spacing, max_dist)]))
                     for c in cands])


def _outcome_keys(masks: np.ndarray, idx: np.ndarray, nbins: int) -> np.ndarray:
    """Summarise what a hole would see in each realisation: inside intercept
    length (binned) and depth of first entry (binned). Returns (R,) int keys."""
    if len(idx) == 0:
        return np.zeros(masks.shape[0], dtype=np.int64)
    seg = masks[:, idx]                                   # (R, m)
    m = seg.shape[1]
    length = seg.sum(1)
    first = np.where(seg.any(1), seg.argmax(1), m)
    lb = np.minimum((length * nbins) // max(m, 1), nbins - 1)
    fb = np.minimum((first * nbins) // (m + 1), nbins)
    return lb.astype(np.int64) * (nbins + 1) + fb.astype(np.int64)


def _within_ms(T: np.ndarray, keys: np.ndarray, seed: int = 0) -> float:
    """Expected var(T | outcome), estimated out of sample (2-fold cross-fitting over realisations).

    Group means are learned on one half of the realisations and used to predict T on the other
    half (unseen outcome -> overall mean of the fitting half); the mean squared prediction error
    estimates E[var(T | outcome)]. Unlike the in-sample within-group variance, it cannot fall to
    zero when outcomes are nearly unique (high nugget, many holes): it then tends to var(T).
    Found necessary on Kilamongo, 13 Dec 2026 (in-sample estimate claimed 100% of the variance
    removed by 5 holes)."""
    R = len(T)
    perm = np.random.default_rng(seed).permutation(R)
    halves = (perm[: R // 2], perm[R // 2:])
    se = 0.0
    for a_idx, b_idx in (halves, halves[::-1]):
        means = {}
        for k_, t_ in zip(keys[a_idx], T[a_idx]):
            means.setdefault(k_, []).append(t_)
        means = {k_: float(np.mean(v)) for k_, v in means.items()}
        mu = float(np.mean(T[a_idx]))
        pred = np.array([means.get(k_, mu) for k_ in keys[b_idx]])
        se += float(np.sum((T[b_idx] - pred) ** 2))
    return se / R


@dataclasses.dataclass
class TargetingResult:
    order: list              # selected candidate indices, best first
    gain: list               # tonnage variance removed by each pick (t^2)
    gain_frac: list          # cumulative fraction of prior variance removed
    p_hit: np.ndarray        # P(hole intersects the domain), per candidate
    entropy: np.ndarray      # entropy score, per candidate


def select_holes(masks: np.ndarray, grid: np.ndarray,
                 cands: Sequence[Candidate], k: int, spacing: float,
                 max_dist: float, block_volume=1.0, density=1.0,
                 nbins: int = 4) -> TargetingResult:
    """Greedy ensemble value of information.

    Each realisation is treated as a possible truth. A hole's outcome is
    summarised by (intercept length, entry depth). The value of a hole is
    the expected drop in tonnage variance once its outcome is known:
        VOI = var(T) - E[var(T | outcome)].
    Later picks are scored on the JOINT outcome with earlier picks, so two
    holes that tell the same story are not both chosen. No extra solves.
    """
    v = np.broadcast_to(np.asarray(block_volume, float), masks.shape[1:])
    rho = np.broadcast_to(np.asarray(density, float), masks.shape[1:])
    T = masks @ (v * rho)
    var0 = _within_ms(T, np.zeros(len(T), dtype=np.int64))   # same estimator, no information
    tree = cKDTree(grid)
    idxs = [_trace_nodes(tree, c, spacing, max_dist) for c in cands]
    keys = [_outcome_keys(masks, ix, nbins) for ix in idxs]
    p_hit = np.array([masks[:, ix].any(1).mean() if len(ix) else 0.0 for ix in idxs])
    pin = masks.mean(0)
    ent = entropy_scores(pin, grid, cands, spacing, max_dist, block_volume)
    joint = np.zeros(len(T), dtype=np.int64)
    order, gains, fracs = [], [], []
    cur = var0
    for _ in range(min(k, len(cands))):
        best, best_ms, best_key = None, np.inf, None
        for j, kj in enumerate(keys):
            if j in order:
                continue
            jk = joint * 1_000_003 + kj
            ms = _within_ms(T, jk)
            if ms < best_ms:
                best, best_ms, best_key = j, ms, jk
        if best is None or best_ms >= cur:
            break                                   # no remaining hole removes variance
        order.append(best)
        gains.append(max(cur - best_ms, 0.0))
        cur = min(cur, best_ms)
        fracs.append(1.0 - cur / var0 if var0 > 0 else 0.0)
        joint = np.unique(best_key, return_inverse=True)[1].astype(np.int64)
    return TargetingResult(order, gains, fracs, p_hit, ent)


# ----------------------------------------------------------------------------
# Probability recalibration from withheld holes
# ----------------------------------------------------------------------------


@dataclasses.dataclass
class IsotonicMap:
    """Monotone map p -> calibrated p learned from withheld-hole predictions (pool-adjacent-violators).
    Fit it on predictions for holes that were NOT used to fit the model, then apply it to the
    production P(inside). Thalanga test (13 Dec 2026): raw P above 0.6 was overconfident."""
    x: np.ndarray        # block upper bounds of p (sorted)
    y: np.ndarray        # calibrated value per block

    @staticmethod
    def fit(p: np.ndarray, y: np.ndarray, min_block: int = 20) -> "IsotonicMap":
        p, y = np.asarray(p, float), np.asarray(y, float)
        if p.shape != y.shape or not (np.isfinite(p).all() and np.isfinite(y).all()): raise ValueError("finite, aligned p and y required")
        # 4.0.1: equal predictions are pooled before PAV (order of tied inputs no longer matters)
        up, inv = np.unique(p, return_inverse=True)
        ysum = np.bincount(inv, y, len(up)); cnt = np.bincount(inv, minlength=len(up)).astype(float)
        vals, wts, ups = [], [], []
        for pi, yi, wi in zip(up, ysum / cnt, cnt):
            vals.append(yi); wts.append(wi); ups.append(pi)
            while len(vals) > 1 and (vals[-2] > vals[-1] or wts[-2] < min_block):
                v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
                w = wts[-2] + wts[-1]; u = ups[-1]
                vals[-2:] = [v]; wts[-2:] = [w]; ups[-2:] = [u]
        return IsotonicMap(np.array(ups), np.array(vals))

    def __call__(self, p: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.x, np.asarray(p, float), side="left")
        return self.y[np.clip(i, 0, len(self.y) - 1)]


# ----------------------------------------------------------------------------
# Multi-domain categorical model
# ----------------------------------------------------------------------------


def categorical(inside_by_domain: Sequence[np.ndarray],
                precedence: Sequence[int]) -> np.ndarray:
    """One label per block: the first domain in `precedence` (youngest /
    cross-cutting first) whose field says inside; 0 = background.
    Domain d gets label d + 1. Works on (N,) or (R, N) boolean arrays.
    Each block has exactly one label: no gaps, no overlaps."""
    shape = np.asarray(inside_by_domain[0]).shape
    lab = np.zeros(shape, dtype=np.int16)
    free = np.ones(shape, dtype=bool)
    for d in precedence:
        hit = free & np.asarray(inside_by_domain[d], bool)
        lab[hit] = d + 1
        free &= ~hit
    return lab


def domain_probabilities(labels: np.ndarray, ndomains: int) -> np.ndarray:
    """(ndomains + 1, N) probabilities from (R, N) labels; columns sum to 1."""
    return np.stack([(labels == c).mean(0) for c in range(ndomains + 1)])


# ----------------------------------------------------------------------------
# Known-fault blocks (EXPERIMENTAL)
# ----------------------------------------------------------------------------


@dataclasses.dataclass
class PlaneFault:
    point: np.ndarray
    normal: np.ndarray

    def side(self, P: np.ndarray) -> np.ndarray:
        return (P - self.point) @ np.asarray(self.normal, float) > 0


class FaultBlocks:
    """Partition space by known fault surfaces; model each block from its
    own data only. Faults are inputs (planes here; any object with
    .side(P) -> bool works, e.g. an implicit fault surface).
    EXPERIMENTAL: blocks with too few data are flagged, not filled."""

    def __init__(self, faults: Sequence, min_points: int = 12):
        self.faults = list(faults)
        self.min_points = min_points

    def block_id(self, P: np.ndarray) -> np.ndarray:
        code = np.zeros(len(P), dtype=np.int64)
        for j, flt in enumerate(self.faults):
            code |= flt.side(P).astype(np.int64) << j
        return code

    def fit(self, X: np.ndarray, f: np.ndarray, tau: float = 0.0):
        self.X, self.f, self.tau = X, f, tau
        b = self.block_id(X)
        self.models = {}
        for c in np.unique(b):
            m = b == c
            if m.sum() < self.min_points:
                continue
            sysb = d4.LinearSystem(X[m], tau)
            self.models[int(c)] = (X[m], f[m], sysb, sysb.fit(f[m]))
        return self

    def evaluate(self, Y: np.ndarray) -> np.ndarray:
        out = np.full(len(Y), np.nan)
        b = self.block_id(Y)
        for c, (Xb, _, _, coef) in self.models.items():
            m = b == c
            if m.any():
                out[m] = d4.evaluate(coef, Xb, Y[m])
        return out

    def realisations(self, Y: np.ndarray, nreal: int, seed: int = 0) -> np.ndarray:
        """(R, N) inside masks; nodes in unmodelled blocks are False and
        reported via `self.unmodelled`."""
        masks = np.zeros((nreal, len(Y)), dtype=bool)
        b = self.block_id(Y)
        self.unmodelled = np.ones(len(Y), dtype=bool)
        for c, (Xb, fb, sysb, coef) in self.models.items():
            m = b == c
            if not m.any():
                continue
            self.unmodelled[m] = False
            bh = max(d4.slope_reml(coef[: len(Xb)], fb, 1.0), 1e-12)
            R = d4.conditional_realisations(sysb, fb, Y[m], nreal, bh,
                                            seed=seed + 101 * c, keep_masks=True)
            masks[:, m] = R.masks
        return masks


# ----------------------------------------------------------------------------
# Adaptive octree evaluation
# ----------------------------------------------------------------------------


@dataclasses.dataclass
class OctreeResult:
    centres: np.ndarray      # (L, 3) leaf centres
    sizes: np.ndarray        # (L,) leaf edge length
    values: np.ndarray       # (L,) field at leaf centres
    n_evals: int
    lo: np.ndarray = None
    hi: np.ndarray = None

    @property
    def volumes(self) -> np.ndarray:
        """Leaf volumes clipped to the model box (4.0.1: exact clipped boxes from adaptive_evaluate)."""
        if getattr(self, "_volumes", None) is not None:
            return self._volumes
        h = self.sizes[:, None] / 2
        a = np.maximum(self.centres - h, self.lo)
        b = np.minimum(self.centres + h, self.hi)
        return np.prod(np.clip(b - a, 0, None), axis=1)


def adaptive_evaluate(fun: Callable[[np.ndarray], np.ndarray],
                      lo: np.ndarray, hi: np.ndarray, base: float,
                      levels: int, band: float, lipschitz: float = 1.0) -> OctreeResult:
    """Evaluate a signed field on an octree of boxes clipped to [lo, hi].

    Start with cells of edge `base` (the last ones clipped to the box); the field is evaluated at the centre of the
    CLIPPED cell, and a cell is split (up to `levels` times) while |value| <= band + lipschitz * half its clipped
    diagonal. `band` should cover the boundary uncertainty, e.g. 3 x the largest realisation standard deviation, or
    the LOO RMSE. `lipschitz` bounds |grad s| (1 for signed-distance-like fields; supply it otherwise).
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if not (base > 0 and levels >= 0 and band >= 0 and lipschitz > 0 and (hi > lo).all()):
        raise ValueError("need base > 0, levels >= 0, band >= 0, lipschitz > 0 and hi > lo")
    n = np.ceil((hi - lo) / base).astype(int)
    g = [lo[d] + base * np.arange(n[d]) for d in range(3)]
    A = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3); Bx = np.minimum(A + base, hi)
    E = np.full(len(A), base)
    leaves_c, leaves_s, leaves_v, leaves_vol = [], [], [], []
    n_evals = 0
    for lev in range(levels + 1):
        C = (A + Bx) / 2
        val = np.asarray(fun(C), float)
        n_evals += len(C)
        if val.shape != (len(C),) or not np.isfinite(val).all(): raise ValueError("fun must return one finite value per point")
        hd = 0.5 * np.linalg.norm(Bx - A, axis=1)
        split = (np.abs(val) <= band + lipschitz * hd) if lev < levels else np.zeros(len(C), bool)
        leaves_c.append(C[~split]); leaves_s.append(E[~split]); leaves_v.append(val[~split])
        leaves_vol.append(np.prod(Bx[~split] - A[~split], axis=1))
        if not split.any():
            break
        a, b, m = A[split], Bx[split], C[split]
        kids_a, kids_b = [], []
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    sel = np.array([i, j, k], bool)
                    kids_a.append(np.where(sel, m, a)); kids_b.append(np.where(sel, b, m))
        A = np.stack(kids_a, 1).reshape(-1, 3); Bx = np.stack(kids_b, 1).reshape(-1, 3); E = np.repeat(E[split] / 2, 8)
    res = OctreeResult(np.vstack(leaves_c), np.concatenate(leaves_s), np.concatenate(leaves_v), n_evals, lo, hi)
    res._volumes = np.concatenate(leaves_vol)
    return res
