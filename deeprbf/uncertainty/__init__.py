# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Geometry uncertainty and decisions for implicit models (DeepRBF 4.0).

All functions work on the same implicit model: kernel ``-r`` (linear generalised covariance),
linear drift and a nugget ratio ``tau``. Points are ``(n, 3)`` arrays; ``f`` is the signed
field (negative inside, zero on contacts).

Native functions (C++/OpenMP, from ``deeprbf_recovered.v4``):
``interpolate``, ``loo``, ``loho``, ``slope_loho``, ``slope_contacts``, ``realisations``,
``VelocityWarp``, ``select_holes``, ``isotonic_fit_apply``, ``categorical``,
``fault_block_id``, ``adaptive_evaluate``.

Python functions (NumPy/SciPy): ``tune_nugget`` (native LOO/LOHO underneath), ``slope_reml``,
``fit_warp`` (the learned warp, with its acceptance rule), ``tonnage``, ``IsotonicMap``,
``domain_probabilities``, ``shell_levels``.

Withheld-hole statistics support geometry decisions (nugget, anisotropy, warp acceptance,
drill targeting). They are not a measure of a resource model.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from deeprbf_recovered import v4 as _v4

from ._reference import slope_reml, fit_warp, WarpFit, shell_levels
from ._reference import VelocityWarp as ReferenceWarp
from ._decision_reference import (TonnageResult, tonnage, IsotonicMap,
                                  domain_probabilities)

__all__ = [
    "interpolate", "loo", "loho", "tune_nugget", "slope_loho", "slope_contacts", "slope_reml",
    "realisations", "VelocityWarp", "ReferenceWarp", "fit_warp", "WarpFit", "tonnage", "TonnageResult",
    "select_holes", "isotonic_fit_apply", "IsotonicMap", "categorical", "domain_probabilities",
    "fault_block_id", "adaptive_evaluate", "shell_levels", "contact_support",
]

VelocityWarp = _v4.VelocityWarp
if not (VelocityWarp.__doc__ or "").strip():
    VelocityWarp.__doc__ = (
        "Learned diffeomorphic warp (native): RK4 flow of a random-feature velocity field.\n\n"
        "VelocityWarp(Om, ph, theta, centre); .map(X) warps (n, 3) points, .jacobian_det(X) gives det J,\n"
        ".lipschitz() a bound on the velocity's Lipschitz constant. Train it with fit_warp, which accepts a\n"
        "warp only if withheld-hole error drops by more than 10 % and 0.2 < det J < 5 on the check grid.")


def _pts(a, name="points") -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"{name} must be an (n, 3) array; got shape {a.shape}")
    return a


def _hole_codes(hole_id, n: int):
    """Integer codes for hole identifiers (4.0.2): integer IDs pass unchanged; any other IDs (text such as
    'TH046') are coded 0..k-1 in sorted order. Returns (codes, labels); labels is None for integer input."""
    h = np.asarray(hole_id).ravel()
    if h.size != n:
        raise ValueError(f"hole_id has {h.size} values; expected one per point ({n})")
    if np.issubdtype(h.dtype, np.integer):
        return h.astype(np.int64), None
    if np.issubdtype(h.dtype, np.floating):
        if not np.all(np.isfinite(h)) or np.any(h != np.round(h)):
            raise ValueError("hole_id must be integers or text labels; got non-integer numbers")
        return h.astype(np.int64), None
    labels, codes = np.unique(h.astype(str), return_inverse=True)
    return codes.astype(np.int64), labels


def _vec(a, n: Optional[int] = None, name="f") -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=float).ravel()
    if n is not None and a.size != n:
        raise ValueError(f"{name} has {a.size} values; expected {n}")
    return a


def interpolate(X, f, grid, tau: float = 0.0, factor_once_limit: int = 8000) -> np.ndarray:
    """Deterministic implicit field at ``grid`` (the interpolant, no simulation noise).

    Same sign as ``f``: negative inside, zero on contacts.

    Solves the saddle system once (dense factorisation up to ``factor_once_limit`` points,
    the engine's iterative solver above) and evaluates at every node. For large models use
    :func:`deeprbf.evaluate.evaluate_tiled`, which calls this per tile.
    """
    X = _pts(X, "X")
    return _v4.interpolate(X, _vec(f, len(X)), _pts(grid, "grid"), float(tau), int(factor_once_limit))


def loo(X, f, tau: float = 0.0, method: str = "probing", radius: float = 0.0,
        factor_once_limit: int = 8000) -> dict:
    """Leave-one-out residuals (Rippa) and the REML slope.

    ``method="exact"`` inverts the diagonal exactly; ``"probing"`` uses distance colouring with
    ``radius`` (> 0) and needs a fraction of the solves. Returns ``e`` (residuals), ``dinv``,
    ``b_hat`` (REML slope), ``nsolves`` and ``solver``.
    """
    X = _pts(X, "X")
    return _v4.loo(X, _vec(f, len(X)), float(tau), method, float(radius), int(factor_once_limit))


def loho(X, f, hole_id, tau: float = 0.0, holes: Sequence[int] = ()) -> dict:
    """Leave-one-hole-out residuals: ``{hole: residuals of that hole's samples}``.

    Each hole is withheld as a block (exact on the dense path). ``holes`` limits the holes
    withheld (default: all). Hole IDs may be integers or text (4.0.2); the result is keyed by the
    IDs as given.
    """
    X = _pts(X, "X")
    hid, labels = _hole_codes(hole_id, len(X))
    if labels is None:
        sel = [int(h) for h in holes]
    else:
        pos = {str(l): k for k, l in enumerate(labels)}
        missing = [h for h in holes if str(h) not in pos]
        if missing:
            raise ValueError(f"holes not in hole_id: {missing[:5]}")
        sel = [pos[str(h)] for h in holes]
    out = _v4.loho(X, _vec(f, len(X)), hid.tolist(), float(tau), sel)
    return out if labels is None else {labels[int(k)]: v for k, v in out.items()}


def tune_nugget(X, f, hole_id=None,
                taus: Sequence[float] = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)):
    """Choose the nugget ratio by withheld-hole error (LOO without hole ids).

    Returns ``(best_tau, {tau: mean squared residual})``. Tune the nugget before any warp, so
    a warp never compensates for a wrong nugget.
    """
    X = _pts(X, "X"); fv = _vec(f, len(X))
    scores = {}
    for t in taus:
        if hole_id is not None:
            r = np.concatenate(list(loho(X, fv, hole_id, t).values()))
        else:
            r = loo(X, fv, t, method="exact")["e"]
        scores[float(t)] = float(np.mean(np.asarray(r) ** 2))
    return min(scores, key=scores.get), scores


def slope_loho(X, f, hole_id, tau: float = 0.0, max_holes: int = 200, seed: int = 0) -> float:
    """Amplitude (slope) of the realisations from withheld whole holes.

    Use for indicator data, and for capped signed distances of thin, discontinuous bodies where
    :func:`contact_support` shows that many withheld contacts are not predicted by neighbouring holes.
    Hole IDs may be integers or text (4.0.2)."""
    X = _pts(X, "X")
    hid, _ = _hole_codes(hole_id, len(X))
    return _v4.slope_loho(X, _vec(f, len(X)), hid.tolist(), float(tau), int(max_holes), int(seed))


def slope_contacts(X, f, hole_id, tau: float = 0.0, tol: float = 1e-9,
                   max_holes: int = 200, seed: int = 0, check: bool = True,
                   max_unsupported: float = 0.10) -> float:
    """Slope calibrated on contact positions at withheld holes; use for implicit geometry data.

    The calibration treats each withheld contact's error as a POSITION error. That holds when the body
    continues between holes. Where neighbouring holes do not see the body at all (thin, discontinuous
    lenses coded as a capped signed distance), the error is a presence/absence error of the order of the
    cap, and the slope - and with it the spread of the realisations - is far too large (Thalanga FarEast,
    19 Dec 2026: b = 249 against 18 from whole-hole withholding; realisation volumes 0.44-4.69 Mm3 P10-P90
    against a 0.16 Mm3 shell). With ``check`` (default, 4.0.2), :func:`contact_support` is run (same ``max_holes`` and
    ``seed``; with more contact holes than ``max_holes`` its sample of holes may differ) and a warning is raised when more than ``max_unsupported`` of the withheld contacts are
    unsupported; :func:`slope_loho` is then the better choice. ``check=False`` skips the extra solves.
    Hole IDs may be integers or text (4.0.2).
    """
    X = _pts(X, "X"); fv = _vec(f, len(X))
    hid, _ = _hole_codes(hole_id, len(X))
    b = _v4.slope_contacts(X, fv, hid.tolist(), float(tau), float(tol), int(max_holes), int(seed))
    if check:
        cs = contact_support(X, fv, hid, tau=tau, tol=tol, max_holes=max_holes, seed=seed)
        if cs["n_contacts"] and cs["unsupported_share"] > max_unsupported:
            import warnings
            warnings.warn(f"{cs['unsupported_share']:.0%} of {cs['n_contacts']} withheld contacts are not predicted by "
                          f"neighbouring holes (error > half of max |f| = {cs['f_max']:.3g}); the contact slope "
                          "measures presence/absence there, not position, and over-states the spread. Consider "
                          "slope_loho, or model the bodies separately.", RuntimeWarning, stacklevel=2)
    return b


def contact_support(X, f, hole_id, tau: float = 0.0, tol: float = 1e-9, max_holes: int = 200,
                    seed: int = 0, level: float = 0.5) -> dict:
    """How well neighbouring holes predict each withheld hole's contacts (4.0.2).

    Withholds every hole that holds a contact point (|f| <= ``tol``; at most ``max_holes``, chosen with
    ``seed``) and returns the absolute field error at its contacts. A contact is *unsupported* when the
    error exceeds ``level`` x max |f|: the neighbours place it far inside or far outside the body, i.e.
    they do not see the body at all. Returns dict(n_contacts, n_holes, unsupported_share, median_error,
    p90_error, f_max). SYN-LODE (a continuous lode, 90 holes): 0 % unsupported; Thalanga FarEast massive
    sulphide (patchy lenses, signed distance capped at 20 m): 32 %.
    """
    X = _pts(X, "X"); fv = _vec(f, len(X))
    hid, _ = _hole_codes(hole_id, len(X))
    con = np.abs(fv) <= tol
    sel = np.unique(hid[con])
    if len(sel) > max_holes:
        sel = np.sort(np.random.default_rng(seed).choice(sel, max_holes, replace=False))
    fmax = float(np.abs(fv).max()) if fv.size else 0.0
    if not len(sel):
        return dict(n_contacts=0, n_holes=0, unsupported_share=0.0, median_error=float("nan"),
                    p90_error=float("nan"), f_max=fmax)
    res = _v4.loho(X, fv, hid.tolist(), float(tau), [int(h) for h in sel])
    err = []
    for h in sel:
        idx = np.flatnonzero(hid == h)
        err.append(np.abs(np.asarray(res[int(h)]))[con[idx]])
    e = np.concatenate(err)
    return dict(n_contacts=int(e.size), n_holes=int(len(sel)),
                unsupported_share=float(np.mean(e > level * fmax)), median_error=float(np.median(e)),
                p90_error=float(np.percentile(e, 90)), f_max=fmax)


def realisations(X, f, grid, b: float, tau: float = 0.0, nreal: int = 200, seed: int = 0,
                 nfeat: int = 2000, a_factor: float = 20.0, keep_masks: bool = False,
                 block_tonnes=None, factor_once_limit: int = 8000, target_nugget: float = 1.0,
                 spectral_range: float = 0.0, node_ids=None, boundary_inside: bool = True,
                 coincide_tol: float = -1.0) -> dict:
    """Conditional realisations of the implicit field; returns ``p_inside`` per node.

    Sign convention: ``f`` is NEGATIVE inside the body and zero on its contacts (a signed distance
    measured positive outward). ``p_inside`` is the share of realisations with a negative field at the
    node. Data coded positive inside give the probability of being OUTSIDE.

    ``b`` is the slope (from :func:`slope_contacts` or :func:`slope_loho`). ``mean_field`` is
    the average of the simulated fields: with few realisations it is NOT the interpolant; use
    :func:`interpolate` for the deterministic field. ``target_nugget``: 1 for sample support,
    the block variance-reduction factor for blocks, 0 for smooth geometry. Optional ``masks`` and
    ``tonnes`` (with ``block_tonnes``).

    Since 4.0.1 the simulated model does not depend on the query nodes: the spectral range is
    ``a_factor`` x the DATA extent, or ``spectral_range`` if given (reuse the returned
    ``spectral_range`` for every tile or pit shell of one study), and each random draw is keyed by
    (seed, realisation, node ID), with ``node_ids`` = stable block IDs. Invalid conditioning
    (collocated data with ``tau = 0``, coplanar data, non-finite input) raises instead of
    producing zero probability; see :func:`resolve_collocated`. With ``tau = 0`` a node on a
    datum takes the datum; nodes on zero contacts are inside when ``boundary_inside``
    (counts returned as ``hard_nodes`` / ``contact_nodes``).
    """
    X = _pts(X, "X"); G = _pts(grid, "grid")
    bt = None if block_tonnes is None else _vec(block_tonnes, len(G), "block_tonnes")
    ids = None
    if node_ids is not None:
        ids = np.asarray(node_ids)
        if ids.shape != (len(G),) or not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or len(np.unique(ids)) != len(ids):
            raise ValueError("node_ids must be unique non-negative integers, one per node")
        ids = ids.astype(np.uint64)
    out = _v4.realisations(X, _vec(f, len(X)), G, float(b), float(tau), int(nreal), int(seed),
                           int(nfeat), float(a_factor), bool(keep_masks), bt,
                           int(factor_once_limit), float(target_nugget), float(spectral_range),
                           ids, bool(boundary_inside), float(coincide_tol))
    if out["domain_ratio"] > 0.25:
        import warnings
        warnings.warn(f"query nodes extend to {out['domain_ratio']:.2f} of the spectral range; the linear-variogram "
                      "proxy is only valid well inside it: raise a_factor or spectral_range", RuntimeWarning, stacklevel=2)
    return out


def resolve_collocated(X, f, tol: float = None, rule: str = "reject", atol: float = 0.0, support=None):
    """Group data closer than ``tol`` (default 1e-9 x extent) before an exact (tau = 0) fit.

    ``rule='reject'`` (default) raises on any group whose values differ by more than ``atol`` and merges
    agreeing replicates; ``rule='mean'`` averages conflicting values too (an explicit replicate model);
    ``rule='support'`` keeps, per group, the value with the largest ``support`` (e.g. interval length),
    ties to the first. Returns (X, f, groups) with ``groups`` the original indices of each kept datum.
    """
    from ._reference import collocated_pairs, extent_diagonal
    X = _pts(X, "X"); f = _vec(f, len(X))
    if rule not in ("reject", "mean", "support"): raise ValueError("rule must be 'reject', 'mean' or 'support'")
    if rule == "support" and (support is None or len(support) != len(X)): raise ValueError("rule='support' needs one support value per datum")
    tol = 1e-9 * max(1.0, extent_diagonal(X)) if tol is None else float(tol)
    parent = np.arange(len(X))
    def root(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in collocated_pairs(X, tol): parent[root(j)] = root(i)
    roots = np.array([root(i) for i in range(len(X))]); keepX, keepf, groups = [], [], []
    for r in np.unique(roots):
        g = np.flatnonzero(roots == r); v = f[g]
        if len(g) > 1 and rule == "reject" and np.ptp(v) > atol:
            raise ValueError(f"conflicting collocated values at datum {g[0]} ({v.min():g} to {v.max():g}); choose rule='support' or 'mean' explicitly")
        if rule == "support" and len(g) > 1:
            k = g[int(np.argmax(np.asarray(support, float)[g]))]; keepX.append(X[k]); keepf.append(f[k])
        else:
            keepX.append(X[g].mean(0)); keepf.append(v.mean())
        groups.append(g)
    return np.array(keepX), np.array(keepf), groups


def select_holes(masks, grid, collars, azimuth, dip, length, k: int, spacing: float,
                 max_dist: float, block_tonnes, nbins: int = 4) -> dict:
    """Greedy drill targeting by cross-fitted value of information on realisation masks.

    Returns ``order`` (candidate indices chosen), ``gain``, ``gain_frac`` and ``p_hit``. Picks
    stop when no candidate removes tonnage variance.
    """
    return _v4.select_holes(np.ascontiguousarray(masks, dtype=bool), _pts(grid, "grid"),
                            _pts(collars, "collars"), _vec(azimuth), _vec(dip), _vec(length),
                            int(k), float(spacing), float(max_dist), _vec(block_tonnes), int(nbins))


def isotonic_fit_apply(p_withheld, y_withheld, p_apply, min_block: float = 20.0) -> np.ndarray:
    """Recalibrate probabilities with an isotonic map fitted on withheld outcomes."""
    return _v4.isotonic_fit_apply(_vec(p_withheld), _vec(y_withheld), _vec(p_apply), float(min_block))


def categorical(inside_by_domain: Sequence[np.ndarray], precedence: Sequence[int]) -> np.ndarray:
    """One categorical label per node from per-domain inside masks.

    ``precedence`` lists domain indices from highest to lowest priority; a node inside
    several domains takes the first in that order. Label 0 = outside all, ``i + 1`` = domain i.
    """
    masks = [np.ascontiguousarray(m, dtype=bool).ravel() for m in inside_by_domain]
    if len({m.size for m in masks}) > 1:
        raise ValueError("all masks must have the same length")
    return _v4.categorical(masks, [int(p) for p in precedence])


def fault_block_id(points, fault_points, fault_normals) -> np.ndarray:
    """Fault-block code per point for known planar faults (experimental)."""
    return _v4.fault_block_id(_pts(points), _pts(fault_points, "fault_points"),
                              _pts(fault_normals, "fault_normals"))


def adaptive_evaluate(fun, lo, hi, base: float, levels: int, band: float, lipschitz: float = 1.0) -> dict:
    """Octree evaluation of ``fun`` (a callable on (n, 3) arrays), refined near the zero level.

    Cells are boxes clipped to [lo, hi]; ``fun`` is evaluated at the centre of each clipped cell, and a cell is split
    (up to ``levels`` times from ``base``) while |value| <= band + lipschitz x half its clipped diagonal. Give
    ``lipschitz`` (a bound on |grad fun|) for fields that are not distance-like. Returns leaf ``centres`` (clipped),
    ``sizes`` (nominal edge), ``values``, ``volumes`` (clipped) and ``n_evals``.
    """
    return _v4.adaptive_evaluate(fun, _vec(lo, 3, "lo"), _vec(hi, 3, "hi"), float(base),
                                 int(levels), float(band), float(lipschitz))
