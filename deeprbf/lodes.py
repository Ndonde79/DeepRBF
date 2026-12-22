# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Lode (vein) modelling: intercepts, linking across holes, per-lode fields, one categorical model.

Workflow
--------
1. :func:`geometry_samples` keeps the sample types that define geometry (drillholes by default;
   channel and blast-hole samples are flagged and left out unless asked for).
2. :func:`build_intercepts` turns flagged samples (economic composites above cut-off) into
   one intercept per run of ore in a hole, merging logged internal waste up to ``max_internal_waste``
   (unsampled ground is not bridged unless ``max_unknown`` allows it).
3. :func:`link_intercepts` links intercepts across holes in a vein frame (:class:`VeinFrame`):
   two intercepts join only where they line up across the vein plane, each lode takes at most
   one intercept per hole, and a candidate must also sit on the lode's own local plane, so dense
   drilling cannot chain separate lodes together. :func:`compare_frames` ranks candidate frames.
4. :func:`lode_fields` builds one implicit field per lode from signed along-hole distances
   (this lode's intercept inside, the rest of its holes and the neighbouring holes outside),
   evaluated with :func:`deeprbf.evaluate.evaluate_tiled`, and closes each lode one range past
   its last intercept.
5. :func:`assemble_categorical` combines the lodes into one categorical model through
   ``deeprbf.uncertainty.categorical`` (no overlaps; larger lodes take precedence).

Required sample columns: hole id, from, to, x, y, z and a boolean or 0/1 ore flag.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

from .evaluate import Anisotropy, evaluate_tiled
from .uncertainty import categorical

__all__ = ["SAMPLE_TYPES", "geometry_samples", "build_intercepts", "VeinFrame", "link_intercepts",
           "compare_frames", "lode_fields", "assemble_categorical", "LodeFields"]

#: Recognised sample types. Only ``drillhole`` defines geometry by default.
SAMPLE_TYPES = ("drillhole", "channel", "blasthole")


def geometry_samples(samples, type_col: str = "SAMPLE_TYPE",
                     use: Sequence[str] = ("drillhole",)):
    """Samples whose type defines geometry. Rows without a type count as drillholes.

    Channel and blast-hole samples lie along benches or in short vertical holes; linked like
    drillholes they create false flat continuity, so they are left out unless ``use`` names them.
    """
    if type_col not in samples.columns:
        return samples
    t = samples[type_col].fillna("drillhole").astype(str).str.lower()
    bad = set(t.unique()) - set(SAMPLE_TYPES)
    if bad:
        raise ValueError(f"unknown sample types {sorted(bad)}; expected {SAMPLE_TYPES}")
    return samples[t.isin([u.lower() for u in use])]


def build_intercepts(samples, ore_col: str = "ORE", hole_col: str = "HID", from_col: str = "FROM",
                     to_col: str = "TO", xyz=("X", "Y", "Z"), max_internal_waste: float = 3.0,
                     max_cumulative_waste: Optional[float] = None, max_unknown: float = 0.0):
    """One intercept per run of ore samples in a hole, merging internal waste only where it is evidence.

    Between two ore samples the gap is split into *logged waste* (sample rows whose ore flag is false) and
    *unknown ground* (no sample row, or an ore flag that is missing). Two ore runs merge only if the logged
    waste between them is at most ``max_internal_waste``, the unknown length at most ``max_unknown`` (default 0:
    unknown ground is never bridged without an explicit decision), and the intercept's total internal waste
    stays within ``max_cumulative_waste`` (default ``max_internal_waste``).

    4.0.1: the default ``max_internal_waste`` is 3 m (was 10 m), and 4.0.0 bridged unsampled intervals as if
    they were logged waste: two 1 m ore samples 8 m apart with nothing logged between became one 10 m span
    with 2 m observed (system audit, 18 Dec 2026).

    Returns ``(intercepts, members)``: a DataFrame with HID, FROM, TO, ORE_LENGTH, LENGTH (sampled length),
    WASTE_LENGTH, UNKNOWN_LENGTH, and the index labels of the samples in each intercept (``members``).
    """
    import pandas as pd
    if not (np.isfinite(max_internal_waste) and max_internal_waste >= 0 and np.isfinite(max_unknown) and max_unknown >= 0):
        raise ValueError("max_internal_waste and max_unknown must be finite and >= 0")
    cum = max_internal_waste if max_cumulative_waste is None else float(max_cumulative_waste)
    if not (np.isfinite(cum) and cum >= 0):
        raise ValueError("max_cumulative_waste must be finite and >= 0")
    S = samples.sort_values([hole_col, from_col])
    rows, members = [], []
    for hid, h in S.groupby(hole_col, sort=False):
        fr_all, to_all = h[from_col].to_numpy(float), h[to_col].to_numpy(float)
        if (to_all <= fr_all).any() or (fr_all[1:] < to_all[:-1] - 1e-6).any():
            raise ValueError(f"hole {hid}: intervals must have positive length and must not overlap")
        flag = h[ore_col]
        known = flag.notna().to_numpy()
        ore = np.array([bool(v) if k else False for v, k in zip(flag.to_numpy(object), known)], dtype=bool)
        idx = np.flatnonzero(ore)
        if not len(idx):
            continue
        runs = [[idx[0], idx[0], 0.0, 0.0]]          # first row, last row, waste, unknown
        for k in idx[1:]:
            a = runs[-1][1]
            between = slice(a + 1, k)
            L = to_all[between] - fr_all[between]
            waste = float(L[known[between]].sum())
            unknown = float((fr_all[k] - to_all[a]) - waste)   # unsampled gaps and rows with no ore flag
            if waste <= max_internal_waste + 1e-9 and unknown <= max_unknown + 1e-9 and runs[-1][2] + waste <= cum + 1e-9:
                runs[-1][1] = k; runs[-1][2] += waste; runs[-1][3] += unknown
            else:
                runs.append([k, k, 0.0, 0.0])
        for a, b, waste, unknown in runs:
            seg = h.iloc[a:b + 1]
            L = (seg[to_col] - seg[from_col]).to_numpy(float)
            rows.append((hid, fr_all[a], to_all[b], float(L[ore[a:b + 1]].sum()), float(L.sum()), waste, unknown))
            members.append(seg.index.to_numpy())
    I = pd.DataFrame(rows, columns=["HID", "FROM", "TO", "ORE_LENGTH", "LENGTH", "WASTE_LENGTH", "UNKNOWN_LENGTH"])
    return I, members


@dataclass(frozen=True)
class VeinFrame:
    """Vein plane: ``strike`` (degrees), ``dip`` (0-90) toward ``strike + 90`` (right-hand rule).

    ``u`` runs along strike, ``v`` up dip in the plane, ``w`` across the plane.
    """
    strike: float
    dip: float

    def axes(self) -> np.ndarray:
        return Anisotropy(self.strike, self.dip, 0.0).axes()[[0, 1, 2]] * np.array([[1], [-1], [1]])

    def coords(self, P) -> np.ndarray:
        return np.asarray(P, float) @ self.axes().T


def _uf_find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i


def link_intercepts(intercepts, members, samples, frame: VeinFrame, xyz=("X", "Y", "Z"),
                    tol0: float = 8.0, tol1: float = 0.06, range_strike: float = 85.0,
                    range_dip: float = 42.5, local_radius: float = 40.0, min_holes: int = 5):
    """Link intercepts into lodes in a vein frame.

    Two intercepts in different holes are candidates when their in-plane separation is within
    the ellipse (``range_strike``, ``range_dip``) and their across-plane offset is at most
    ``tol0 + tol1 * distance``. Candidates are joined nearest first; a join is refused when the
    two lodes share a hole, or when either intercept is off the other lode's local plane (the
    median across-plane position of that lode's intercepts within ``local_radius``).

    Returns a copy of ``intercepts`` with columns u, v, w (frame coordinates of the intercept
    centre), LODE (0 = not in a lode of ``min_holes`` or more holes; 1 = the lode with most
    holes, and so on) and NHOLES.
    """
    from scipy.spatial import cKDTree
    A = frame.axes()
    P = samples.loc[:, list(xyz)]
    UVW = np.array([(P.loc[m].to_numpy(float) @ A.T).mean(0) for m in members]).reshape(-1, 3)
    I = intercepts.copy()
    I["u"], I["v"], I["w"] = UVW[:, 0], UVW[:, 1], UVW[:, 2]
    u, v, w = UVW.T; H = I["HID"].to_numpy()
    n = len(I)
    if n == 0:
        I["LODE"] = np.zeros(0, int); I["NHOLES"] = np.zeros(0, int); return I
    pairs = np.array(sorted(cKDTree(np.c_[u / range_strike, v / range_dip]).query_pairs(1.0)), dtype=int).reshape(-1, 2)
    d = np.hypot(u[pairs[:, 0]] - u[pairs[:, 1]], v[pairs[:, 0]] - v[pairs[:, 1]])
    ok = (np.abs(w[pairs[:, 0]] - w[pairs[:, 1]]) <= tol0 + tol1 * d) & (H[pairs[:, 0]] != H[pairs[:, 1]])
    pairs, d = pairs[ok], d[ok]
    parent = np.arange(n); mem = {i: [i] for i in range(n)}; holes = {i: {H[i]} for i in range(n)}

    def plane_at(ms, q):
        ms = np.asarray(ms); dd = np.hypot(u[ms] - u[q], v[ms] - v[q])
        near = ms[dd <= local_radius]
        return np.median(w[near]) if len(near) else w[ms[np.argmin(dd)]]

    for p, q in pairs[np.argsort(d, kind="stable")]:
        a, b = _uf_find(parent, p), _uf_find(parent, q)
        if a == b or holes[a] & holes[b]:
            continue
        tol = tol0 + tol1 * np.hypot(u[p] - u[q], v[p] - v[q])
        if abs(plane_at(mem[a], q) - w[q]) > tol or abs(plane_at(mem[b], p) - w[p]) > tol:
            continue
        if len(mem[a]) < len(mem[b]):
            a, b = b, a
        parent[b] = a; mem[a] += mem.pop(b); holes[a] |= holes.pop(b)
    root = np.array([_uf_find(parent, i) for i in range(n)])
    nh = {r: len(holes[r]) for r in set(root)}
    kept = sorted([r for r in nh if nh[r] >= min_holes], key=lambda r: (-nh[r], r))
    rank = {r: k + 1 for k, r in enumerate(kept)}
    I["LODE"] = [rank.get(r, 0) for r in root]
    I["NHOLES"] = [nh[r] for r in root]
    return I


def compare_frames(intercepts, members, samples, frames: Iterable[VeinFrame], **kw):
    """Capture and continuity for each candidate frame (choose the frame, then build lodes).

    Returns a DataFrame sorted best first: strike, dip, lodes, ore_captured (share of intercept
    ore length in lodes), top5_share (share held by the five largest lodes) and spread_m (median
    across-plane spread of intercept centres within a lode). Ties go to fewer, then thinner lodes.
    """
    import pandas as pd
    out = []
    tot = intercepts["ORE_LENGTH"].sum()
    for fr in frames:
        I = link_intercepts(intercepts, members, samples, fr, **kw)
        k = I[I.LODE > 0]
        top = k[k.LODE <= 5]["ORE_LENGTH"].sum()
        spread = k.groupby("LODE").w.agg(lambda w: w.max() - w.min()).median() if len(k) else np.nan
        out.append(dict(strike=fr.strike, dip=fr.dip, lodes=int(k.LODE.nunique()),
                        ore_captured=round(float(k.ORE_LENGTH.sum() / tot), 4) if tot else 0.0,
                        top5_share=round(float(top / tot), 4) if tot else 0.0,
                        spread_m=float(spread)))
    return (pd.DataFrame(out)
            .sort_values(["top5_share", "ore_captured", "lodes", "spread_m"], ascending=[False, False, True, True])
            .reset_index(drop=True))


@dataclass
class LodeFields:
    """Per-lode fields on a shared node set: ``index[L]`` (node indices) and ``value[L]``."""
    nodes: np.ndarray
    index: Dict[int, np.ndarray]
    value: Dict[int, np.ndarray]


def _signed_along_hole(mid, a, b, clip):
    inside = (mid >= a) & (mid <= b)
    d_in = -np.maximum(np.minimum(mid - a, b - mid), 0.5)
    d_out = np.minimum(np.minimum(np.abs(mid - a), np.abs(mid - b)), clip)
    return np.where(inside, d_in, d_out)


def lode_fields(samples, intercepts, members, nodes, anisotropy: Anisotropy, tau: float = 0.1,
                hole_col: str = "HID", from_col: str = "FROM", to_col: str = "TO", xyz=("X", "Y", "Z"),
                window: float = 12.0, outside_value: float = 8.0, clip: float = 15.0,
                close_range: float = 6.0, lodes: Optional[Sequence[int]] = None,
                **tiled) -> LodeFields:
    """One implicit field per lode on ``nodes`` (the shared evaluation grid).

    Data for lode L: within each of its holes, the signed along-hole distance to L's intercept
    (negative inside, clipped at ``clip``); samples of other holes within ``window`` (scaled
    anisotropic distance) of L's intercepts are outside (``outside_value``). The field is
    evaluated with :func:`evaluate_tiled` at nodes within ``close_range + 1`` of L, then closed
    smoothly at ``close_range`` (scaled distance) past L's intercepts, about one variogram
    range when ``anisotropy`` ratios are the ranges.
    """
    from scipy.spatial import cKDTree
    S = samples
    P = S.loc[:, list(xyz)].to_numpy(float)
    pos = {lab: i for i, lab in enumerate(S.index)}
    hid = S[hole_col].to_numpy(); mid = 0.5 * (S[from_col].to_numpy(float) + S[to_col].to_numpy(float))
    centre = P.mean(0); TP = anisotropy.transform(P, centre)
    N = np.asarray(nodes, float); TN = anisotropy.transform(N, centre)
    treeP, treeN = cKDTree(TP), cKDTree(TN)
    which = lodes if lodes is not None else sorted(int(x) for x in intercepts["LODE"].unique() if x > 0)
    index, value = {}, {}
    for L in which:
        rows = np.flatnonzero(intercepts["LODE"].to_numpy() == L)
        sL = np.unique(np.concatenate([[pos[m] for m in members[r]] for r in rows])).astype(int)
        lst = treeP.query_ball_point(TP[sL], window)
        dwin = np.unique(np.fromiter((i for l_ in lst for i in l_), dtype=np.int64, count=sum(map(len, lst))))
        f = np.full(len(dwin), outside_value)
        for r in rows:
            h = intercepts["HID"].iat[r]; a, b = intercepts["FROM"].iat[r], intercepts["TO"].iat[r]
            k = np.flatnonzero(hid[dwin] == h)
            f[k] = _signed_along_hole(mid[dwin[k]], a, b, clip)
        lst = treeN.query_ball_point(TP[sL], close_range + 1.0)
        nidx = np.unique(np.fromiter((i for l_ in lst for i in l_), dtype=np.int64, count=sum(map(len, lst))))
        vals = evaluate_tiled(P[dwin], f, N[nidx], tau=tau, anisotropy=anisotropy, fill=clip, **tiled)
        dT, _ = cKDTree(TP[sL]).query(TN[nidx])
        c = dT - close_range
        vals = 0.5 * (vals + c + np.sqrt((vals - c) ** 2 + 1.0))        # smooth max: close past the data
        index[L], value[L] = nidx, vals
    return LodeFields(N, index, value)


def assemble_categorical(fields: LodeFields, below=None):
    """One categorical label per node (0 = outside every lode; L = lode L).

    Lodes take precedence by size (more inside nodes first), through
    ``deeprbf.uncertainty.categorical``. ``below`` is an optional boolean mask per node (for
    example below the current pit surface) applied after assembly.
    """
    n = len(fields.nodes)
    Ls = sorted(fields.index)
    masks = []
    for L in Ls:
        m = np.zeros(n, bool); m[fields.index[L]] = fields.value[L] < 0; masks.append(m)
    sizes = [m.sum() for m in masks]
    prec = [i for i in np.argsort(sizes)[::-1]]
    lab = np.asarray(categorical(masks, prec)).astype(np.int32)
    out = np.zeros(n, np.int32); nz = lab > 0
    out[nz] = np.asarray(Ls)[lab[nz] - 1]
    if below is not None:
        out[~np.asarray(below, bool)] = 0
    return out
