# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
# Founder and CEO: Ramadhani W. Ndonde.
"""Geometry checks reported with every shell (4.1).

* True widths of drillhole intercepts, measured along the modelled contact normal (the normalised field gradient),
  not along the hole and not along a fixed axis: width = length x max(|u . N|, floor). A fixed-axis width (for example
  horizontal width for a steep body) is length x max(|u . N|, floor) / |N . axis|.
* Boundary-offset volumes: the shell moved out and in by fixed distances, (f - iso) + d |grad f| = 0 (first-order
  boundary shift; d = 0 is the shell itself), so a +/-1 m change in the boundary position can be read as a volume range.
* Contact support: how well neighbouring holes predict each withheld hole's contacts (uncertainty.contact_support on
  signed-distance codes in the model frame); a high unsupported share flags a shell drawn across gaps in the data.
"""
import numpy as np
import pandas as pd


def intercepts(composites, inside):
    """Contiguous runs of composites inside the shell, per hole: hole, from, to, length, mid X/Y/Z and the hole
    direction (unit vector from the first to the last composite of the hole; vertical if the hole has one composite)."""
    c = composites.reset_index(drop=True); ins = np.asarray(inside, bool); rows = []
    for h, g in c.groupby('hole', sort=False):
        i = g.index.to_numpy(); P = g[['X', 'Y', 'Z']].to_numpy(float)
        u = P[-1] - P[0]; u = u / np.linalg.norm(u) if np.linalg.norm(u) > 0 else np.array([0, 0, -1.0])
        flag = ins[i]; k = 0
        while k < len(i):
            if not flag[k]: k += 1; continue
            j = k
            while j + 1 < len(i) and flag[j + 1] and abs(g['from'].iloc[j + 1] - g['to'].iloc[j]) < 1e-6: j += 1
            a, b = float(g['from'].iloc[k]), float(g['to'].iloc[j]); m = P[k:j + 1].mean(0)
            hk = 0.5 * (float(g['to'].iloc[k]) - float(g['from'].iloc[k])); hj = 0.5 * (float(g['to'].iloc[j]) - float(g['from'].iloc[j]))
            top, bot = P[k] - u * hk, P[j] + u * hj                          # contact positions at the intercept ends
            rows.append((h, a, b, b - a, *m, *u, *top, *bot)); k = j + 1
    return pd.DataFrame(rows, columns=['hole', 'from', 'to', 'length', 'X', 'Y', 'Z', 'ux', 'uy', 'uz',
                                       'X_top', 'Y_top', 'Z_top', 'X_bot', 'Y_bot', 'Z_bot'])


def intercept_normals(field, ax, ic):
    """Contact normal of each intercept from the field gradients at its two ends (the gradient at the middle of a thin
    body is near zero). The two end gradients point into the body from opposite sides, so their difference is used;
    an end outside the grid falls back to the other end."""
    if not len(ic): return np.empty((0, 3))
    Na = field_normals(field, ax, ic[['X_top', 'Y_top', 'Z_top']].to_numpy())
    Nb = field_normals(field, ax, ic[['X_bot', 'Y_bot', 'Z_bot']].to_numpy())
    Na = np.where(np.isnan(Na), -np.nan_to_num(Nb), Na); Nb = np.where(np.isnan(Nb), -Na, Nb)
    N = Na - Nb; n = np.linalg.norm(N, axis=1, keepdims=True)
    return np.where(n > 1e-12, N / np.where(n > 1e-12, n, 1), np.nan)


def field_normals(field, ax, points):
    """Unit field gradients at points (trilinear interpolation of the grid gradient)."""
    from scipy.interpolate import RegularGridInterpolator
    G = np.gradient(field, *[a[1] - a[0] for a in ax]); P = np.asarray(points, float)
    N = np.c_[[RegularGridInterpolator(ax, g, bounds_error=False, fill_value=np.nan)(P) for g in G]].T if len(P) else np.empty((0, 3))
    n = np.linalg.norm(N, axis=1, keepdims=True)
    return np.where(n > 0, N / np.where(n > 0, n, 1), np.nan)


def true_widths(ic, normals, floor=0.25, axis=None):
    """Width of each intercept along the contact normal (or along `axis`). Returns a copy of `ic` with columns
    cos_hole_normal, true_width (and axis_width)."""
    U = ic[['ux', 'uy', 'uz']].to_numpy(float); N = np.asarray(normals, float)
    cosn = np.abs((U * N).sum(1)); cosn = np.where(np.isnan(cosn), 1.0, cosn)
    out = ic.copy(); out['cos_hole_normal'] = cosn; out['true_width'] = ic['length'].to_numpy() * np.clip(cosn, floor, 1.0)
    if axis is not None:
        a = np.asarray(axis, float); a = a / np.linalg.norm(a)
        out['axis_width'] = out['true_width'] / np.clip(np.abs(N @ a), 1e-6, None)
    return out


def width_summary(w):
    t = w['true_width'].to_numpy(float)
    if not len(t): return dict(intercepts=0)
    return dict(intercepts=int(len(t)), holes=int(w.hole.nunique()), true_width_p10_p50_p90=[round(float(np.percentile(t, q)), 2) for q in (10, 50, 90)],
                true_width_mean=round(float(t.mean()), 2), apparent_length_mean=round(float(w['length'].mean()), 2),
                floored_share=round(float((w['cos_hole_normal'] < 0.25).mean()), 3))


def offset_volumes(field, ax, iso, offsets=(-2.0, -1.0, 1.0, 2.0), min_gradient=1e-9):
    """Volume (m3) and body count of the shell moved by each offset (metres; positive = outward), using
    (field - iso) / |grad field| as a local signed distance."""
    from scipy.ndimage import label, generate_binary_structure
    from .workflow import mesh as ms
    h = [a[1] - a[0] for a in ax]; G = np.gradient(field, *h); gm = np.maximum(np.sqrt(sum(g * g for g in G)), min_gradient); out = {}
    for d in (0.0,) + tuple(offsets):
        # boundary moved by d metres to first order: (f - iso) + d |grad f| = 0. At d = 0 this is exactly the shell's own
        # contour (contouring a derived signed distance instead changes thin bodies on coarse grids).
        g = (field - iso) + float(d) * gm; m = g >= 0; lab, nb = label(m, generate_binary_structure(3, 3))
        vol = ms.volume(*ms.contour(g, ax, 0.0)) if m.any() and not m.all() else float(m.sum()) * float(np.prod(h))
        out[f'{d:+g} m'] = dict(volume_m3=round(vol), bodies=int(nb))
    v0 = out['+0 m']['volume_m3']
    for k, v in out.items(): v['change'] = round(v['volume_m3'] / v0 - 1, 4) if v0 else None
    return out


def contact_support_for_shell(xyz, ore, holes, frame, max_holes=200, seed=0, level=0.5, cap=None, k=200):
    """Contact support of a shell's data, computed locally (fast enough to run with every shell).

    Signed-distance codes (ore negative, model-frame units, capped at +/-cap; default cap = twice the median distance
    from a contact to the nearest point of another hole, i.e. about two hole spacings in the model frame) are fitted, for each withheld hole, to the k nearest points of the OTHER holes
    around each of its contacts (linear RBF, linear drift), and the field is predicted at the contact. A contact is
    unsupported when |prediction| > level x cap: the neighbours place it far inside or far outside the body. Same
    meaning as uncertainty.contact_support (global refit per hole, 4.0.2), at a fraction of the cost."""
    import deeprbf_recovered as native
    from scipy.spatial import cKDTree
    from .workflow.distance import contact_points
    X = np.asarray(xyz, float); o = np.asarray(ore, bool); h = np.asarray(holes).astype(str)
    if o.all() or not o.any(): return dict(n_contacts=0, n_holes=0, unsupported_share=0.0, note='one class only')
    P = frame(X)
    C, CH = [], []
    for u in np.unique(h):
        i = np.flatnonzero(h == u); c = contact_points(X[i], o[i], h[i])
        if len(c): C.append(frame(c)); CH.append(np.full(len(c), u))
    if not C: return dict(n_contacts=0, n_holes=0, unsupported_share=0.0, note='no in-hole contacts')
    C, CH = np.vstack(C), np.concatenate(CH)
    if cap is None:
        sp = [cKDTree(P[h != u]).query(C[CH == u])[0] for u in np.unique(CH)]
        cap = 2.0 * float(np.median(np.concatenate(sp)))
    cap = float(cap)
    sel = np.unique(CH)
    if len(sel) > max_holes: sel = np.sort(np.random.default_rng(seed).choice(sel, max_holes, replace=False))
    err = []
    for u in sel:                                                       # codes from the other holes only (no leakage)
        kp, kc = h != u, CH != u; Pk, ok, Ck = P[kp], o[kp], C[kc]
        if ok.all() or not ok.any():
            err += [cap] * int((CH == u).sum()); continue
        d = np.empty(len(Pk)); d[ok] = cKDTree(Pk[~ok]).query(Pk[ok])[0]; d[~ok] = cKDTree(Pk[ok]).query(Pk[~ok])[0]
        if len(Ck): d = np.minimum(d, cKDTree(Ck).query(Pk)[0])
        d = np.clip(np.where(ok, -d, d), -cap, cap)
        Ak = np.vstack([Pk, Ck]); Fk = np.r_[d, np.zeros(len(Ck))]; tree = cKDTree(Ak)
        for p in C[CH == u]:
            j = tree.query(p, k=min(k, len(Ak)))[1]; Q, inv = np.unique(Ak[j].round(7), axis=0, return_inverse=True)
            v = np.bincount(inv.ravel(), Fk[j]) / np.bincount(inv.ravel()); m0 = Q.mean(0)
            m = native.NativeExactRBFImplicitModel('linear', 1.0, 0.0); m.set_drift('linear'); m.fit((Q - m0).tolist(), v.tolist())
            err.append(min(abs(float(m.predict([(p - m0).tolist()])[0])), cap))
    e = np.asarray(err)
    return dict(method='local (k nearest points of other holes)', n_contacts=int(e.size), n_holes=int(len(sel)), cap=cap, level=level,
                unsupported_share=round(float(np.mean(e > level * cap)), 4), median_error=round(float(np.median(e)), 4),
                p90_error=round(float(np.percentile(e, 90)), 4),
                note='share of withheld-hole contacts that neighbouring holes place more than level x cap from the boundary')
