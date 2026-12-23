# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Figures of the software paper. Fig. 1: parts of the program. Fig. 2: a Bootu Creek section and 3-D views
(needs ore_shell_study/grade_inside_shell.py and pyvista).
Fig. 3: fitting time and memory (results/repeats_<version>.jsonl).

    python figures_software_paper.py        writes results/figures/"""
import json, os
from pathlib import Path
import matplotlib, matplotlib.ticker; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
HERE = Path(__file__).resolve().parent; RES = Path(os.environ.get('DEEPRBF_BENCH_OUT') or Path(__file__).resolve().parent / 'results'); OUT = RES / 'figures'; V = '4.2.0'
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .8, 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
BLUE, RUST, GREEN, GREY = '#1f5fa8', '#b5521b', '#3d7a4a', '#555555'
letter = lambda a, t, dx=-.12: a.text(dx, 1.03, t, transform=a.transAxes, fontsize=11, fontweight='bold', va='bottom')


def fig1():
    fig, a = plt.subplots(figsize=(7.2, 4.1)); a.set(xlim=(-.3, 72.3), ylim=(0, 41.5)); a.axis('off')
    def box(x, y, w, h, title, text, c, fs=7.6): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.8', fc=c + '14', ec=c, lw=1)); a.text(x + w / 2, y + h - 1.0, title, ha='center', va='top', fontsize=8.6, fontweight='bold', color='#222'); a.text(x + w / 2, y + h - 3.6, text, ha='center', va='top', fontsize=fs, color='#222', linespacing=1.35)
    def arrow(p, q, **k): a.annotate('', q, p, arrowprops=dict(arrowstyle='-|>', color='#444', lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=9, **k))
    a.text(0, 40.3, 'Python workflow', fontsize=9, color=GREY, va='center'); a.text(0, 14.6, 'C++ core', fontsize=9, color=GREY, va='center')
    box(0, 27.5, 15, 10.5, 'Inputs', 'Collar, survey and\ninterval tables;\ntopography', GREY); box(0, 17.5, 15, 7.8, 'Settings file', 'Every choice (JSON)', GREY)
    box(20, 17.5, 15, 20.5, 'Data', 'Composite, desurvey\nCode ore and waste\n\nConstraints: indicator,\nsigned distance\nor contacts', BLUE); box(39, 17.5, 15, 20.5, 'Shell', 'Evaluate on a grid\nThreshold from\nwithheld holes\nLimits and\nsmall bodies\nMarching cubes', BLUE); box(58, 17.5, 14, 20.5, 'Grades', 'Composites and\nblocks in the shell\n\nBlock kriging\nor simulation', GREEN)
    box(14, 1, 25, 11.5, 'RBF engine', 'Kernels, drift, anisotropy, curved trend\nDense, sparse and iterative solvers\nCompressed matrix', RUST, 7.4); box(43, 1, 29, 11.5, 'Geostatistics', 'Variogram and search (GSLIB conventions)\nOrdinary and simple kriging\nGaussian and indicator simulation', RUST, 7.4)
    for p, q in (((15, 32.5), (20, 32.5)), ((15, 21.4), (20, 21.4)), ((35, 28), (39, 28)), ((54, 28), (58, 28))): arrow(p, q)
    arrow((27.5, 17.5), (27.5, 12.5)); arrow((37, 12.5), (43.5, 17.5)); arrow((63, 17.5), (63, 12.5)); arrow((67, 12.5), (67, 17.5))
    a.text(46.5, 39.6, 'Wireframe (Surpac, DXF) and report (JSON)', ha='center', va='center', fontsize=7.8, color=BLUE); arrow((46.5, 38), (46.5, 39)); fig.savefig(OUT / 'sw_fig1_design.png'); plt.close(fig)


def fig2(name='east', y=7933094., half=8.):
    """Bootu Creek: one drill section and two 3-D views. Needs ore_shell_study/grade_inside_shell.py and pyvista."""
    import pyvista as pv
    S = HERE / 'ore_shell_study'; out = S / 'run' / f'grade_{name}'; F = np.load(next(out.glob('*_field.npy'))); r = json.load(open(next(out.glob('*_report.json')))); g = r['wireframe']['grid']; iso = r['wireframe']['iso']; h = np.broadcast_to(g['spacing'], 3); ax_ = [g['lo'][i] + h[i] * np.arange(F.shape[i]) for i in range(3)]
    c = pd.read_csv(S / 'data' / 'bootu_composites_1m.csv'); col = pd.read_csv(S / 'settings' / f'{name}_north_collar.csv').merge(pd.read_csv(S / 'data' / 'bootu_collar.csv')[['HoleID']]); c = c[c.hole.isin(col.HoleID)]; b = pd.read_csv(S / 'run' / f'blocks_{name}.csv'); cut = json.load(open(S / 'settings' / f'{name}_surface.json'))['cutoff']
    t = (y - ax_[1][0]) / h[1]; k = int(t); f = F[:, k] * (1 - t + k) + F[:, k + 1] * (t - k); H = c.groupby('hole').agg(X=('X', 'first'), Y=('Y', 'first'), Z=('Z', 'max')); H = H[(H.Y - y).abs() <= half].sort_values('X'); q = c[c.hole.isin(H.index)]; B = b[(b.share_inside >= .5)]; B = B[B.Y == B.Y.iloc[(B.Y - y).abs().argmin()]]
    cm = plt.get_cmap('YlOrRd'); vmax = 45.; xl = (H.X.min() - 12, H.X.max() + 12); zl = (q.Z.min() - 3, H.Z.max() + 8)
    fig = plt.figure(figsize=(7.2, 6.6)); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.45], hspace=.26, wspace=.08, left=.1, right=.89, top=.965, bottom=.01); ax = [fig.add_subplot(gs[i, j]) for i in range(3) for j in range(2)]
    ground = lambda a: a.plot(H.X, H.Z + .5, color='#7a5c3a', lw=1.1, zorder=2); shell = lambda a, **w: a.contour(ax_[0], ax_[2], f.T, levels=[iso], colors=[BLUE], **{'linewidths': 1.3, **w})
    a = ax[0]; a.set_title('Drill holes and assays', loc='left'); ground(a)
    for n, w in q.groupby('hole'):
        a.plot(w.X, w.Z, color='#999999', lw=.7, zorder=1); w = w[w.assayed]; a.scatter(w.X, w.Z, c=w.mn, cmap=cm, vmin=0, vmax=vmax, s=11, marker='s', lw=.25, edgecolors='#555555', zorder=3)
    a = ax[1]; a.set_title('Ore indicator field and threshold', loc='left'); fm = a.contourf(ax_[0], ax_[2], np.clip(f, 0, 1).T, levels=np.arange(0, 1.01, .1), cmap='Blues'); a.contour(ax_[0], ax_[2], f.T, levels=[iso], colors='k', linewidths=1.1); ground(a)
    ca = a.inset_axes([.56, .23, .37, .05]); cb = fig.colorbar(fm, cax=ca, orientation='horizontal', ticks=[0, .5, 1])
    a = ax[2]; a.set_title(f'Shell and composites', loc='left'); a.contourf(ax_[0], ax_[2], f.T, levels=[iso, 9], colors=[BLUE], alpha=.2); shell(a); ground(a); o = q.o == 1; a.scatter(q.X[~o], q.Z[~o], s=2.5, color='#999999', lw=0); a.scatter(q.X[o], q.Z[o], s=9, marker='s', color=RUST, lw=0, zorder=3)
    a = ax[3]; a.set_title('Kriged blocks, 10 × 10 × 2 m', loc='left'); ground(a)
    for w in B.itertuples(): a.add_patch(Rectangle((w.X - 5, w.Z - 1), 10, 2, fc=cm(min(w.Mn / vmax, 1)), ec='w', lw=.25))
    shell(a)
    for a, l in zip(ax, 'abcd'): a.set(aspect='equal', xlim=xl, ylim=zl); a.ticklabel_format(useOffset=False, style='plain'); a.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(50)); a.text(.985, .95, l, transform=a.transAxes, fontsize=11, fontweight='bold', ha='right', va='top')
    for a in ax[1:4:2]: a.set_yticklabels([])
    for a in ax[:4:2]: a.set_ylabel('Elevation (m)')
    for a in ax[:2]: a.set_xticklabels([])
    for a in ax[2:4]: a.set_xlabel('Easting (m)')
    p0, p1 = ax[3].get_position(), ax[1].get_position(); cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, vmax), cm), cax=fig.add_axes([.905, p0.y0 + .05, .014, p1.y1 - p0.y0 - .1])); cb.set_label('Mn (%)')
    ze = 3.; G = pv.ImageData(dimensions=F.shape, spacing=tuple(h), origin=tuple(g['lo'])); G['f'] = F.ravel(order='F'); m = G.contour([iso], scalars='f').smooth(30); org = np.array([m.center[0], m.center[1], 0.]); T = lambda P: (np.asarray(P, float) - org) * [1, 1, ze]; m.points = T(m.points)
    def view(what):
        P = pv.Plotter(off_screen=True, window_size=(1800, 1300)); P.set_background('white'); P.enable_anti_aliasing('ssaa'); P.enable_depth_peeling(10)
        if what == 'shell': P.add_mesh(m, color='#4a86c5', opacity=.5, smooth_shading=True, specular=.2)
        else:
            K = b[b.share_inside >= .5]; w = pv.PolyData(T(K[['X', 'Y', 'Z']])); w['Mn'] = K.Mn.to_numpy(); P.add_mesh(w.glyph(geom=pv.Cube(x_length=10, y_length=10, z_length=2 * ze), scale=False, orient=False), scalars='Mn', cmap='YlOrRd', clim=(0, vmax), show_scalar_bar=False, ambient=.25)
        L = [T(w[['X', 'Y', 'Z']].iloc[[0, -1]]) for _, w in c.groupby('hole') if len(w) > 1]
        for l in L: P.add_mesh(pv.Line(*l), color='#333333' if what == 'shell' else '#b5b5b5', line_width=2)
        if what == 'shell': w = pv.PolyData(T(c.loc[c.o == 1, ['X', 'Y', 'Z']])); P.add_mesh(w, color=RUST, point_size=6, render_points_as_spheres=True)
        z = T([[0, 0, 195]])[0, 2]; e = m.bounds; A = np.array([e[0] - 170, e[2] + 60, z]); P.add_mesh(pv.Line(A, A + [0, 470, 0]).tube(radius=7), color='#222222'); P.add_mesh(pv.Cone(center=A + [0, 485, 0], direction=(0, 1, 0), height=70, radius=26), color='#222222')
        P.add_point_labels([A + [-40, 760, 0]], ['N, 500 m'], font_size=44, text_color='#222222', shape=None, show_points=False, always_visible=True)
        if what == 'shell': P.add_mesh(pv.lines_from_points(T([[xl[0], y, zl[0]], [xl[1], y, zl[0]], [xl[1], y, zl[1]], [xl[0], y, zl[1]], [xl[0], y, zl[0]]])).tube(radius=5), color='#111111')
        P.camera_position = [(e[0] - 1700, e[2] - 700, z + 1700), (0, 0, T([[0, 0, 235]])[0, 2]), (0, 0, 1)]; P.camera.parallel_projection = True; P.camera.zoom(1.); P.reset_camera(); P.camera.zoom(1.35); im = P.screenshot(None, return_img=True)
        N = P.camera; P.close(); return im
    for a, w, l, n in zip(ax[4:], ('shell', 'blocks'), 'ef', ('Shell, holes and ore composites', 'Block model')):
        im = view(w); k = (im < 250).any(2); i, j = np.flatnonzero(k.any(1)), np.flatnonzero(k.any(0)); a.imshow(im[max(i[0] - 10, 0):i[-1] + 10, max(j[0] - 10, 0):j[-1] + 10]); a.axis('off'); a.set_title(n, loc='left'); a.text(.985, .98, l, transform=a.transAxes, fontsize=11, fontweight='bold', ha='right', va='top')
    fig.savefig(OUT / 'sw_fig2_bootu_section.png'); plt.close(fig)


def fig3():
    t = pd.DataFrame([json.loads(l) for l in open(RES / f'repeats_{V}.jsonl')]); t = t[t.kind == 'scaling']; L = [('sparse', 'spherical', 'Spherical, sparse', BLUE, 'o', '-'), ('hmatrix', 'gen_cauchy', 'Cauchy, iterative', RUST, 'D', '-'), ('dense', 'spherical', 'Spherical, dense', GREY, 's', '--')]; fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for s, k, l, c, m, ls in L:
        q = t[(t.solver == s) & (t.kernel == k)].groupby('n'); f = q.fit_s.agg(['median', 'min', 'max']); ax[0].errorbar(f.index, f['median'], [f['median'] - f['min'], f['max'] - f['median']], color=c, marker=m, ms=4.5, ls=ls, lw=1.3, capsize=2, label=l); p = q.peak_mb.median() / 1000; ax[1].plot(p.index, p, color=c, marker=m, ms=4.5, ls=ls, lw=1.3)
    for a, y in zip(ax, ('Fitting time (s)', 'Peak memory (GB)')): a.set(xscale='log', yscale='log', xlabel='Points', ylabel=y); a.set_xticks([5000, 10000, 20000, 40000, 80000], ['5k', '10k', '20k', '40k', '80k']); a.minorticks_off(); a.grid(color='#e6e6e6', lw=.6); a.set_axisbelow(True)
    ax[0].set_yticks([1, 10, 100, 1000], ['1', '10', '100', '1,000']); ax[1].set_yticks([.2, .5, 1, 2, 5], ['0.2', '0.5', '1', '2', '5']); ax[0].legend(loc='upper left'); letter(ax[0], 'a', -.16); letter(ax[1], 'b', -.16); fig.tight_layout(); fig.savefig(OUT / 'sw_fig3_scaling.png'); plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3):
        try: f(); print(f.__name__, 'written')
        except (FileNotFoundError, StopIteration, ImportError) as e: print(f.__name__, 'not drawn, input missing:', e)
