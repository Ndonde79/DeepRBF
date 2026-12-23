# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Table 10 and Fig. 4. Bootu Creek north: DeepRBF against GSTools, LoopStructural and GemPy on the same withheld holes.
usage: python compare_tools.py West|East SEED   (5 folds, whole holes withheld; one line of JSON per method and fold)
Indicator tools see every composite of the training holes. Contact tools (LoopStructural, GemPy, DeepRBF contacts) see the first and
last ore composite boundary of each training hole with ore; barren training holes cannot be given to them."""
import sys, os, time, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import seam_lib as N
from deeprbf.workflow import contacts as ct
seam, seed = sys.argv[1], int(sys.argv[2]); R, T, NUG = 240., 20., .75
d = N.load(); d = d[d.seam == seam].reset_index(drop=True); X = d[['X', 'Y', 'Z']].to_numpy() + np.random.default_rng(3).normal(0, .005, (len(d), 3)); o = d.o.to_numpy(); h = d.hole.to_numpy().astype(str)
def picks(k):
    """Top and base of the ore in each training hole, world coordinates (composite centre moved half a metre along the hole)."""
    a = []
    for _, g in d[k & (o == 1)].sort_values('depth').groupby('hole'):
        q = d[(d.hole == g.hole.iloc[0])].sort_values('depth')[['X', 'Y', 'Z']].to_numpy(); u = q[-1] - q[0]; u /= max(np.linalg.norm(u), 1e-9); p = g[['X', 'Y', 'Z']].to_numpy(); a.append(np.r_[p[0] - .5*u, p[-1] + .5*u])
    a = np.array(a); return a[:, :3], a[:, 3:]
CURVED = os.environ.get('FRAME') == 'curved'
def prep(k, Q):
    """Contacts, targets, normal and box for the contact tools: world coordinates, or the same curved and scaled frame DeepRBF uses."""
    top, base = picks(k)
    if CURVED: U = N.Unfold(X[k], o[k] == 1, h[k], 40); S = np.array([1, 1, R/T]); top, base, Q, A = U(top)*S, U(base)*S, U(Q)*S, U(X)*S; n = np.array([0., 0, 1])
    else: n = N.frame(*N.seam_frame((top + base)/2))[2]; A = X
    s = (top - base) @ n < 0; top[s], base[s] = base[s], top[s].copy(); return top, base, Q, n, A.min(0) - 60, A.max(0) + 60
def deeprbf(k, Q): U = N.Unfold(X[k], o[k] == 1, h[k], 40); return N.predict(U(X[k]), o[k], U(Q), R, T, NUG, 'DeepRBF'), 'share'
def gstools(k, Q):
    import gstools as gs
    U = N.Unfold(X[k], o[k] == 1, h[k], 40); S = np.array([1, 1, R/T]); A, B = U(X[k])*S, U(Q)*S
    m = gs.Spherical(dim=3, var=1 - NUG, len_scale=R, nugget=NUG); kr = gs.krige.Ordinary(m, A.T, o[k], exact=False, cond_err='nugget', pseudo_inv=False); return kr(B.T, return_var=False, chunk_size=2000), 'share'
def contacts(k, Q):
    U = N.Unfold(X[k], o[k] == 1, h[k], 40); A = U(X[k]); S = np.array([1, 1, R/T]); c = pd.DataFrame(dict(hole=h[k], X=A[:, 0], Y=A[:, 1], Z=A[:, 2])); c['from'] = d.depth.to_numpy()[k] - .5; c['to'] = c['from'] + 1
    con = ct.extract_contacts(c, o[k] == 1, max_gap=2.); nr, _ = ct.estimate_normals(con, k=8); p1, v1 = ct.constraint_points(con, nr, 2.); p2, v2 = ct.interval_points(con, nr, 10.)
    P, y = np.vstack([p1, p2]), -np.r_[v1, v2]; P = P + np.random.default_rng(5).normal(0, .002, P.shape); N.Mdl.set_sparse_solver(True); m = N.Mdl('spherical', R, .309/(12 - .309)); m.set_drift('constant'); m.fit((P*S).tolist(), y.tolist())
    return np.asarray(m.predict((U(Q)*S).tolist())), 0.
def loop(k, Q):
    from LoopStructural import GeologicalModel
    top, base, Q, n, lo, hi = prep(k, Q)
    D = pd.concat([pd.DataFrame(np.c_[top, np.full(len(top), 1.)], columns=['X', 'Y', 'Z', 'val']), pd.DataFrame(np.c_[base, np.full(len(base), 0.)], columns=['X', 'Y', 'Z', 'val']),
                   pd.DataFrame(np.c_[(top + base)/2, np.tile(n, (len(top), 1))], columns=['X', 'Y', 'Z', 'gx', 'gy', 'gz'])], ignore_index=True); D['feature_name'] = 'seam'
    m = GeologicalModel(lo, hi); m.data = D; m.create_and_add_foliation('seam', interpolatortype=os.environ.get('LOOP_INT', 'FDI'), nelements=int(os.environ.get('LOOP_N', '200000'))); m.update(verbose=False)
    f = np.asarray(m.evaluate_feature_value('seam', Q)); return np.where(np.isfinite(f), .5 - np.abs(f - .5), -1.), 0.
def gempy(k, Q):
    """Two GemPy models, one per contact (top, base); every fourth contact also carries the seam normal. GP_ONE=1: both contacts in one series.
    update_transform() is needed after the data are added: without it real-world coordinates are used unscaled and the result is noise."""
    import gempy as gp
    top, base, Q, n, lo, hi = prep(k, Q); above = []
    if os.environ.get('GP_ONE'):
        j = np.arange(0, len(top), 4); g = gp.create_geomodel(project_name='b', extent=[lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]], resolution=[2, 2, 2], structural_frame=gp.data.StructuralFrame.initialize_default_structure())
        g.structural_frame.structural_elements[0].name = 'top'; gp.add_surface_points(g, *top.T, ['top']*len(top)); gp.add_orientations(g, *top[j].T, ['top']*len(j), pole_vector=np.tile(n, (len(j), 1)))
        g.structural_frame.structural_groups[0].append_element(gp.data.StructuralElement(name='base', color=next(g.structural_frame.color_generator), surface_points=gp.data.SurfacePointsTable.from_arrays(*base.T, 'base'), orientations=gp.data.OrientationsTable.from_arrays(*base[j].T, *[np.full(len(j), x) for x in n], 'base')))
        g.update_transform(); return np.where(np.round(np.asarray(gp.compute_model_at(g, Q))) == 2, 1., -1.), 0.
    for C in (top, base):
        j = np.arange(0, len(C), 4); g = gp.create_geomodel(project_name='b', extent=[lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]], resolution=[2, 2, 2], structural_frame=gp.data.StructuralFrame.initialize_default_structure())
        g.structural_frame.structural_elements[0].name = 's'; gp.add_surface_points(g, C[:, 0], C[:, 1], C[:, 2], ['s']*len(C)); gp.add_orientations(g, C[j, 0], C[j, 1], C[j, 2], ['s']*len(j), pole_vector=np.tile(n, (len(j), 1))); g.update_transform()
        L = np.round(np.asarray(gp.compute_model_at(g, Q))); hi_side = (Q - C.mean(0)) @ n; up = L[np.argmax(hi_side)]; above.append(L == up)
    return np.where(~above[0] & above[1], 1., -1.), 0.
M = dict(DeepRBF=deeprbf, GSTools=gstools, DeepRBF_contacts=contacts, LoopStructural=loop, GemPy=gempy)
fo = N.folds(h, 5, seed); P = {}; ti = {}
for nm in (sys.argv[3].split(',') if len(sys.argv) > 3 else M):
    p = np.full(len(o), np.nan); t0 = time.time()
    try:
        for i in range(5): p[fo == i], th = M[nm](fo != i, X[fo == i])
    except Exception as e:
        import traceback; print(json.dumps(dict(seam=seam, seed=seed, method=nm, error=traceback.format_exc()[-700:])), flush=True); continue
    c = np.quantile(p, 1 - o.mean()) if th == 'share' else th; b = (p >= c); P[nm] = p
    r = dict(seam=seam, seed=seed, method=nm + os.environ.get('LABEL', ''), frame='curved' if CURVED or nm in ('DeepRBF', 'GSTools', 'DeepRBF_contacts') else 'world', F1=N.f1(o, b*1.), precision=float((b & (o == 1)).sum()/max(b.sum(), 1)), recall=float((b & (o == 1)).sum()/o.sum()), share=float(b.mean()), ore_share=float(o.mean()), seconds=round(time.time()-t0, 1))
    if th == 'share': r.update(AUC=N.auc(o, p), Brier=N.brier(o, p))
    print(json.dumps(r), flush=True)
if 'DeepRBF' in P and 'GSTools' in P: print(json.dumps(dict(seam=seam, seed=seed, max_diff_DeepRBF_GSTools=float(np.abs(P['DeepRBF'] - P['GSTools']).max()))), flush=True)
