# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""DeepRBF geostatistics benchmark suite (G1-G3).

G1  kriging_gslib: agreement with a direct solve of the same system; speed from 10^4 to 10^6 targets
G2  sgs_gslib, 3-D: 400,000 nodes, nested anisotropic variogram, skewed grades; time per realisation,
    histogram and directional variogram reproduction, single grid vs multiple grid
G3  sis_gslib, 3-D: 400,000 nodes; time, proportions and directional indicator variogram

The conditioning data of G2 and G3 are drawn from a known field with the same variogram that the simulation is
given (exact Gaussian simulation by Cholesky factorisation, written here in NumPy, independent of the engine), so the
data and the model agree and reproduction is a fair test. "white_noise" repeats a case with uncorrelated data, as in
the results of 3.3.4: there the data contradict the variogram, and the case only shows the effect of that mismatch.
Every case runs in its own process with a time limit; one JSON line per case in results/bench_geostats_<version>.jsonl.
"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("DEEPRBF_BENCH_OUT") or HERE / "results"); RES.mkdir(exist_ok=True)
import deeprbf_recovered as n
OUT = RES / os.environ.get("BENCH_GEOSTATS_OUT", f"bench_geostats_{n.__version__}.jsonl")


def emit(r):
    r["t_wall"] = time.strftime("%Y-%m-%dT%H:%M:%S"); r["native"] = n.__version__
    with open(OUT, "a", encoding="utf-8") as f: f.write(json.dumps(r, default=float) + "\n")
    print(json.dumps(r, default=float)[:300], flush=True)


def child(case, timeout):
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, __file__, "--case", json.dumps(case)], capture_output=True, text=True, timeout=timeout, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return dict(status="timeout", seconds=round(time.perf_counter() - t0, 1))
    lines = [l for l in p.stdout.splitlines() if l.startswith("@@")]
    if p.returncode != 0 or not lines: return dict(status="error", stderr=p.stderr[-800:])
    return json.loads(lines[-1][2:])


def vario():   # nested, anisotropic, rotated: a typical gold model in normal-score units
    return n.GSLIBVariogram(0.15, [n.GSLIBStructure("spherical", 0.55, 25, 15, 5, 30, 20, 0),
                                   n.GSLIBStructure("spherical", 0.30, 80, 50, 15, 30, 20, 0)])


def search():
    return n.SearchEllipsoid(160, 100, 30, 30, 20, 0)


STRUCT = [(0.55, 25, 15, 5), (0.30, 80, 50, 15)]   # the structures of vario(): sill, ranges; angles 30, 20, 0
IND_STRUCT = [(0.9, 60, 40, 12)]                   # the indicator variogram of G3 (nugget 0.1), standardised to sill 1


def covariance(X, struct):
    """Covariance matrix of nested anisotropic spherical structures (total sill 1, the rest is nugget)."""
    C = np.zeros((len(X), len(X)))
    for c, a1, a2, a3 in struct:
        Y = X @ np.asarray(n.gslib_rotation(30, 20, 0, a1, a2, a3)).reshape(3, 3).T
        h = np.sqrt(np.maximum(((Y[:, None] - Y[None]) ** 2).sum(-1), 0.0))
        C += c * np.where(h < 1, 1 - 1.5 * h + 0.5 * h ** 3, 0.0)
    C[np.diag_indices(len(X))] = 1.0
    return C


def gaussian_field(C, rg):
    w, U = np.linalg.eigh(C)                       # small negative eigenvalues (indicator case) are clipped and reported
    y = U @ (np.sqrt(np.maximum(w, 0)) * rg.normal(size=len(C)))
    return y, float(-w[w < 0].sum() / len(C))


def locations(nd, rg):
    return np.c_[rg.uniform(0, 400, nd), rg.uniform(0, 400, nd), rg.uniform(0, 100, nd)]


def data(nd, seed, white_noise=False):
    """Lognormal grades at random locations; their normal scores follow vario()."""
    rg = np.random.default_rng(seed); X = locations(nd, rg)
    y = rg.normal(size=nd) if white_noise else gaussian_field(covariance(X, STRUCT), rg)[0]
    return X, np.exp(0.9 * y - 0.4)


def indicator_data(nd, seed, p=0.25, white_noise=False):
    """Indicators with proportion p and the standardised indicator covariance of IND_STRUCT: a Gaussian field is cut at
    its p quantile; its correlation is the one that gives the wanted indicator covariance after the cut."""
    from scipy.special import owens_t
    from scipy.stats import norm
    rg = np.random.default_rng(seed); X = locations(nd, rg); t = norm.ppf(1 - p)
    if white_noise:
        return X, (rg.normal(size=nd) > t).astype(int), 0.0
    r = np.linspace(0, 1, 4001)
    joint = p - 2 * owens_t(t, np.sqrt((1 - r) / (1 + r)))          # P(both above t) for correlation r
    ind = (joint - p * p) / (p - p * p)
    C = np.interp(covariance(X, IND_STRUCT), ind, r); C[np.diag_indices(nd)] = 1.0
    y, clipped = gaussian_field(C, rg)
    return X, (y > t).astype(int), clipped


def grid(nx, ny, nz, s):
    return np.stack(np.meshgrid(np.arange(nx) * s + s / 2, np.arange(ny) * s + s / 2, np.arange(nz) * s / 2 + s / 4, indexing="ij"), -1).reshape(-1, 3)


def dir_vario(G, vals, shape, axis_step):   # semivariogram along grid axes, lags 1..L nodes
    A = vals.reshape(shape)
    out = {}
    for ax, name in [(0, "x"), (1, "y"), (2, "z")]:
        g = []
        for L in axis_step:
            if L >= A.shape[ax]: g.append(None); continue
            a = np.take(A, range(0, A.shape[ax] - L), axis=ax); b = np.take(A, range(L, A.shape[ax]), axis=ax)
            g.append(round(float(0.5 * np.mean((a - b) ** 2)), 4))
        out[name] = g
    return out


def case_g1(c):
    X, v = data(2000, 1)
    T = np.random.default_rng(2).uniform([0, 0, 0], [400, 400, 100], (c["targets"], 3))
    t = time.perf_counter()
    r = n.kriging_gslib(X.tolist(), np.log(v).tolist(), T.tolist(), vario(), search(), max_data=24, min_data=1, kriging_type="ordinary")
    secs = time.perf_counter() - t
    out = dict(seconds=secs, targets_per_s=c["targets"] / secs, estimated=int(np.isfinite(r["estimate"]).sum()))
    if c["targets"] <= 10000:   # direct solve of the same system on 200 targets
        V = vario(); lv = np.log(v); errs = []
        for i in range(200):
            q = T[i]
            # same neighbours: the engine's anisotropic search, reproduced with the search rotation
            R = np.asarray(n.gslib_rotation(30, 20, 0, 160, 100, 30)).reshape(3, 3)
            d = np.linalg.norm((X - q) @ R.T, axis=1); nb = np.argsort(d)[:24]; nb = nb[d[nb] <= 1.0]
            P = X[nb]; k = len(nb)
            A = np.ones((k + 1, k + 1)); A[k, k] = 0
            A[:k, :k] = [[V.covariance(a.tolist(), b.tolist()) for b in P] for a in P]
            b = np.r_[[V.covariance(a.tolist(), q.tolist()) for a in P], 1.0]
            w = np.linalg.solve(A, b); errs.append(abs(w[:k] @ lv[nb] - r["estimate"][i]))
        out["max_abs_diff_vs_direct"] = float(np.max(errs))
    return out


def mean_dir_vario(G, F, shape):
    dv = [dir_vario(G, F[:, r], tuple(shape), LAGS) for r in range(min(F.shape[1], 4))]
    return {a: [round(float(np.mean([d[a][i] for d in dv])), 3) if dv[0][a][i] is not None else None for i in range(len(LAGS))] for a in "xyz"}


def model_dir_vario(struct):
    out = {}
    for a, step in zip("xyz", [(4.0, 0, 0), (0, 4.0, 0), (0, 0, 2.0)]):
        out[a] = [round(float(1 - covariance(np.array([[0.0, 0, 0], np.multiply(step, L)]), struct)[0, 1]), 3) for L in LAGS]
    return out


LAGS = [1, 3, 6, 12]


def case_g2(c):
    X, v = data(1500, 3, c.get("white_noise", False))
    G = grid(*c["shape"], 4.0)
    t = time.perf_counter()
    R = np.asarray(n.sgs_gslib(X.tolist(), v.tolist(), G.tolist(), vario(), search(), n_realizations=c["nreal"], max_data=16, max_nodes=16,
                               kriging_type="simple", normal_score=True, multigrid_levels=c["levels"], seed=11))
    secs = time.perf_counter() - t
    q = [0.1, 0.5, 0.9, 0.99]
    from scipy.stats import norm
    ys = np.empty_like(R)
    for r in range(R.shape[1]):
        ys[:, r] = norm.ppf((np.argsort(np.argsort(R[:, r])) + 0.5) / R.shape[0])
    return dict(nodes=len(G), realisations=R.shape[1], seconds=secs, seconds_per_realisation=secs / R.shape[1],
                data_quantiles=np.round(np.quantile(v, q), 3).tolist(), sim_quantiles=np.round(np.quantile(R, q), 3).tolist(),
                sim_mean=float(R.mean()), data_mean=float(v.mean()), normal_score_variogram_by_axis=mean_dir_vario(G, ys, c["shape"]),
                model_variogram_by_axis=model_dir_vario(STRUCT), lags_nodes=LAGS, node_spacing_m=[4.0, 4.0, 2.0])


def case_g3(c):
    X, cat, clipped = indicator_data(1500, c.get("seed", 4), white_noise=c.get("white_noise", False))
    G = grid(*c["shape"], 4.0)
    V = n.GSLIBVariogram(0.1, [n.GSLIBStructure("spherical", 0.9, 60, 40, 12, 30, 20, 0)])
    t = time.perf_counter()
    R = np.asarray(n.sis_gslib(X.tolist(), cat.tolist(), G.tolist(), [0, 1], [V, V], search(), n_realizations=c["nreal"], max_data=16,
                               max_nodes=16, multigrid_levels=3, seed=5))
    secs = time.perf_counter() - t
    I = (R == 1).astype(float); p = I.mean(0)
    return dict(nodes=len(G), realisations=R.shape[1], seconds=secs, seconds_per_realisation=secs / R.shape[1],
                field_proportion=0.25, data_proportion=float(cat.mean()), sim_proportion=float(p.mean()),
                proportion_sd_between_realisations=float(p.std()), eigenvalue_share_clipped=clipped,
                indicator_variogram_by_axis=mean_dir_vario(G, I / np.sqrt(p * (1 - p)), c["shape"]),
                model_variogram_by_axis=model_dir_vario(IND_STRUCT), lags_nodes=LAGS, node_spacing_m=[4.0, 4.0, 2.0])


CASES = dict(G1=case_g1, G2=case_g2, G3=case_g3)

if __name__ == "__main__":
    if "--case" in sys.argv:
        c = json.loads(sys.argv[sys.argv.index("--case") + 1])
        print("@@" + json.dumps(CASES[c["g"]](c), default=float), flush=True); sys.exit(0)
    # python bench_geostats.py [--shape NX NY NZ] [--nreal N]: a smaller grid for G2 and G3 on a small machine
    a = sys.argv; shape = [int(v) for v in a[a.index("--shape") + 1:][:3]] if "--shape" in a else [100, 100, 40]
    nreal = int(a[a.index("--nreal") + 1]) if "--nreal" in a else 10
    t0 = time.perf_counter()
    emit(dict(bench="G0", threads=n.get_openmp_threads(), mkl=bool(getattr(n, "__has_mkl__", False))))
    for T in [10000, 100000, 1000000]:
        emit(dict(bench="G1", targets=T, **child(dict(g="G1", targets=T), 1800)))
    for lev, wn in [(3, False), (0, False), (3, True)]:
        emit(dict(bench="G2", engine="sgs_gslib", shape=shape, multigrid_levels=lev, white_noise=wn,
                  **child(dict(g="G2", shape=shape, levels=lev, nreal=nreal, white_noise=wn), 3000)))
    for wn in (False, True):
        emit(dict(bench="G3", engine="sis_gslib", shape=shape, white_noise=wn,
                  **child(dict(g="G3", shape=shape, nreal=nreal, white_noise=wn), 2400)))
    emit(dict(bench="END", total_minutes=round((time.perf_counter() - t0) / 60, 1)))
