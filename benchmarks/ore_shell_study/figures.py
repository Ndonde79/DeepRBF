# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Figures 1 to 4 of the paper, drawn from the numbers in a results folder.

    python figures.py [run|results]        run (default): your own run; results: the stored numbers of the paper (Figs. 2 to 4)

Fig. 1 needs the base shells, which thin_intercepts.py writes to run/."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent; SRC = HERE / (sys.argv[1] if len(sys.argv) > 1 else 'run'); OUT = SRC / 'figures'
C = dict(West='#1f5fa8', East='#b5521b'); MK = dict(West='o', East='D'); SEAMS = ('West', 'East')
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .8, 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
rows = lambda *f: pd.DataFrame([json.loads(l) for n in f for l in open(SRC / n) if l.startswith('{')])
letter = lambda a, t, dx=-.12: a.text(dx, 1.04, t, transform=a.transAxes, fontsize=11, fontweight='bold', va='bottom')


def fig1():
    d = pd.read_csv(HERE / 'data' / 'bootu_composites_1m.csv'); hol = d.groupby(['seam', 'hole']).agg(X=('X', 'first'), Y=('Y', 'first'), ore=('o', 'max')).reset_index()
    line = np.array([[406950, 7932416], [407730, 7932510]]); side = hol.Y - (line[0, 1] + (hol.X - line[0, 0]) * 94 / 780) > 0; SEC = dict(West=7933770, East=7933200)
    fig = plt.figure(figsize=(7.2, 5.2)); gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.75], hspace=.45, wspace=.32, left=.09, right=.98, top=.94, bottom=.16); ax = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
    a = ax[0]; e, n = hol.X - 406000, hol.Y - 7930000; a.scatter(e[~side], n[~side], s=5, facecolor='none', edgecolor='#777', lw=.6)
    for s in SEAMS: m = side & (hol.seam == s); f = hol.ore == 1; a.scatter(e[m & f], n[m & f], s=6, color=C[s]); a.scatter(e[m & ~f], n[m & ~f], s=8, facecolor='w', edgecolor=C[s], lw=.7)
    a.plot(line[:, 0] - 406000, line[:, 1] - 7930000, 'k--', lw=1); a.set(aspect='equal', xlabel='Easting − 406,000 (m)', ylabel='Northing − 7,930,000 (m)', xlim=(650, 2000), ylim=(1950, 4500))
    a.text(960, 4280, 'West seam\n(Shekuma)', color=C['West'], fontsize=8, ha='center'); a.text(1500, 4320, 'East seam\n(Gogo)', color=C['East'], fontsize=8); a.text(1330, 2130, 'left out', fontsize=8, color='#555', ha='center'); a.text(1350, 2270, 'domain boundary', fontsize=8, ha='center')
    for i, s in enumerate(SEAMS): x = 1130 if s == 'West' else 1690; a.plot([x, x + 70], [SEC[s] - 7930000] * 2, color='k', lw=1.2); a.text(x + 80, SEC[s] - 7930000, 'bc'[i], fontsize=8, va='center')
    for i, (s, lim) in enumerate(zip(SEAMS, ((885, 1035), (1465, 1640)))):
        a = ax[i + 1]; p = HERE / 'run' / f'base_{s.lower()}'; r = json.load(open(next(p.glob('*_report.json')))); F = np.load(next(p.glob('*_field.npy'))); lo = r['wireframe']['grid']['lo']; iso = r['wireframe']['iso']
        x, y, z = lo[0] + 5 * np.arange(F.shape[0]) - 406000, lo[1] + 5 * np.arange(F.shape[1]), lo[2] + np.arange(F.shape[2]); j = np.argmin(abs(y - SEC[s])); a.contourf(x, z, F[:, j].T, levels=[iso, max(2, F.max())], colors=[C[s]], alpha=.25); a.contour(x, z, F[:, j].T, levels=[iso], colors=[C[s]], linewidths=1.2)
        for _, k in d[(d.seam == s) & (abs(d.Y - y[j]) <= 15)].groupby('hole'): a.plot(k.X - 406000, k.Z, color='#999', lw=.8); w = k[k.o == 1]; a.scatter(w.X - 406000, w.Z, s=7, color='k', marker='s', lw=0)
        a.set(aspect='equal', xlim=lim, ylim=(195, 285), xlabel='Easting − 406,000 (m)', ylabel='Elevation (m)'); a.set_title(f'{s} seam, section {y[j]:,.0f} N', loc='left')
    for a, t in zip(ax, 'abc'): letter(a, t)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color='#444', ms=3, label='Hole with ore'), Line2D([], [], marker='o', ls='', mfc='w', mec='#444', ms=3.5, label='Hole without ore'), Line2D([], [], marker='s', ls='', color='k', ms=3, label='Composite ≥ 15% Mn'), Line2D([], [], color='#444', lw=1.2, label='Shell outline')], loc='lower center', ncol=4)
    fig.savefig(OUT / 'fig1_holes_sections.png'); plt.close(fig)


def fig2():
    ch, fh = rows('choices_West.jsonl', 'choices_East.jsonl'), rows('fewer_holes_West.jsonl', 'fewer_holes_East.jsonl'); base = fh[fh.test == 'all holes'].set_index('seam').volume
    for t in (ch, fh): t['chg'] = 100 * (t.volume / t.seam.map(base) - 1)
    P = pd.concat([ch[['seam', 'tag', 'chg']], fh[fh.test == 'setting'].rename(columns=dict(setting='tag'))[['seam', 'tag', 'chg']]]).drop_duplicates(['seam', 'tag'], keep='last').pivot(index='tag', columns='seam', values='chg')
    G = [('Data and rules', dict(assayed_only='Unassayed core ignored', ext50='Extension 50 m', ext15='Extension 15 m', cut10='Cut-off 10% Mn', cut18='Cut-off 18% Mn')),
         ('Method and frame', dict(signed_distance_nugget75='Signed distance', signed_distance='Signed distance, nugget 2.6%', threshold_half='Threshold 0.5', contacts_nugget75='Contacts', contacts='Contacts, nugget 2.6%', flat_plane='Flat plane')),
         ('Interpolant settings', dict(thickness_range_30='Range across 30 m', ranges_160='Ranges along 160 m', thickness_range_12='Range across 12 m', ranges_320='Ranges along 320 m', nugget_85='Nugget 0.85', bandwidth_30='Bandwidth 30 m', bandwidth_60='Bandwidth 60 m', nugget_50='Nugget 0.50', cauchy='Cauchy kernel', no_drift='No drift'))]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 5.), gridspec_kw=dict(width_ratios=[1.45, 1])); a = ax[0]; y = 0; yt, yl = [], []
    for name, g in G:
        a.text(-60, y, name, fontsize=8, fontweight='bold', va='center'); y += 1
        for t, l in g.items():
            w, e = P.West[t], P.East[t]; a.plot([0, 0], [y - .4, y + .4], color='#aaa', lw=.8)
            if max(w, e) > 58: a.text(52, y, f'{w:+.0f}% / {e:+.0f}%', ha='right', va='center', fontsize=8); a.scatter([57, 60], [y, y], marker='>', color=[C['West'], C['East']], s=16, zorder=3)
            else: a.plot([w, e], [y, y], color='#bbb', lw=1.2, zorder=1); a.scatter(w, y, color=C['West'], s=18, zorder=3); a.scatter(e, y, color=C['East'], s=18, marker='D', zorder=3)
            yt.append(y); yl.append(l); y += 1
        y += .3
    a.set_yticks(yt, yl); a.set(ylim=(y, -.7), xlim=(-62, 64), xlabel='Change in shell volume (%)'); a.axvspan(-10, 10, color='#eee', zorder=0); a.tick_params(axis='y', length=0)
    a = ax[1]; rg = np.random.default_rng(1)
    for s, dx in (('West', -.17), ('East', .17)):
        for x, fr in enumerate((.75, .5, .33)): v = fh[(fh.seam == s) & (fh.fraction == fr)].chg.to_numpy(); a.scatter(x + dx + rg.uniform(-.07, .07, len(v)), v, color=C[s], s=14, marker=MK[s], alpha=.75, lw=0); a.plot([x + dx - .12, x + dx + .12], [np.median(v)] * 2, color='k', lw=1.6)
    a.axhline(0, color='#aaa', lw=.8); a.set_xticks([0, 1, 2], ['75%', '50%', '33%']); a.set(xlabel='Share of holes kept', ylabel='Change in shell volume (%)', xlim=(-.5, 2.5), ylim=(-25, 68))
    a.legend(handles=[Line2D([], [], marker='o', ls='', color=C['West'], ms=4, label='West seam'), Line2D([], [], marker='D', ls='', color=C['East'], ms=4, label='East seam'), Line2D([], [], color='k', lw=1.6, label='Median of 10 draws')], loc='upper left')
    letter(ax[0], 'a', -.55); letter(ax[1], 'b', -.2); fig.tight_layout(); fig.savefig(OUT / 'fig2_volume_changes.png'); plt.close(fig)


def fig3():
    f = rows('choices_West.jsonl', 'choices_East.jsonl').set_index(['tag', 'seam']); h = rows('fewer_holes_West.jsonl', 'fewer_holes_East.jsonl'); fp = h[h.setting == 'flat_plane'].set_index('seam').f1_folds
    T = dict(base='Base shell', flat_plane='Flat plane', threshold_half='Threshold 0.5', ext50='Extension 50 m', cut18='Cut-off 18% Mn', cut10='Cut-off 10% Mn', assayed_only='Unassayed core ignored'); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for a, s in zip(ax, SEAMS):
        for i, t in enumerate(T): r = f.loc[('base' if t == 'flat_plane' else t, s)]; v = fp[s] if t == 'flat_plane' else r.f1; a.plot([r.base, v], [i, i], color='#bbb', lw=1.4, zorder=1); a.scatter(r.base, i, s=26, facecolor='w', edgecolor='#444', zorder=3); a.scatter(v, i, s=26, color=C[s], marker=MK[s], zorder=3)
        a.set_yticks(range(7), T.values()); a.set(xlim=(.2, .9), ylim=(6.6, -.6), xlabel='F1 on withheld holes'); a.set_title(f'{s} seam', loc='left'); a.tick_params(axis='y', length=0)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='w', mec='#444', ms=5, label='Calling every composite ore'), Line2D([], [], marker='o', ls='', color=C['West'], ms=5, label='Model, West'), Line2D([], [], marker='D', ls='', color=C['East'], ms=5, label='Model, East')], loc='lower center', ncol=3)
    letter(ax[0], 'a', -.1); letter(ax[1], 'b', -.08); fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(OUT / 'fig3_f1_baseline.png'); plt.close(fig)


def fig4():
    m = rows('other_interpolators.jsonl'); t = pd.concat([rows('other_programs.jsonl').dropna(subset=['F1']), m.assign(frame='curved')]); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
    L = [('DeepRBF', 'curved', 'DeepRBF, indicator'), ('GSTools', 'curved', 'GSTools (one split)'), ('SciPy', 'curved', 'SciPy RBF'), ('IK', 'curved', 'Indicator kriging'), ('DeepRBF_contacts', 'curved', 'DeepRBF, contacts'), ('GemPy', 'world', 'GemPy, two surfaces (map)'), ('GemPy', 'curved', 'GemPy, one series (seam)'), ('LoopStructural', 'world', 'LoopStructural (map)'), ('LoopStructural', 'curved', 'LoopStructural (seam)')]
    for a, s in zip(ax, SEAMS):
        for i, (k, fr, _) in enumerate(L):
            v = t[(t.method == k) & (t.frame == fr) & (t.seam == s)].F1.to_numpy()
            if len(v): a.scatter(v, [i] * len(v), s=20, color=C[s], marker=MK[s], alpha=.7, lw=0, zorder=3); a.plot([v.mean()] * 2, [i - .3, i + .3], color='k', lw=1.6, zorder=4)
        b = .2949 if s == 'West' else .3196; a.axvline(b, color='#777', ls='--', lw=1); a.text(b + .008, 8.35, 'all ore', fontsize=7.5, color='#555', va='center'); a.axhline(3.5, color='#ddd', lw=.8); a.set_yticks(range(9), [x[2] for x in L]); a.set(xlim=(.27, .68), ylim=(8.7, -.6), xlabel='F1 on withheld holes'); a.set_title(f'{s} seam', loc='left'); a.tick_params(axis='y', length=0)
    letter(ax[0], 'a', -.1); letter(ax[1], 'b', -.08); fig.tight_layout(); fig.savefig(OUT / 'fig4_programs.png'); plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for n, f in (('1', fig1), ('2', fig2), ('3', fig3), ('4', fig4)):
        try: f(); print('Fig.', n, 'written to', OUT)
        except (FileNotFoundError, StopIteration, KeyError) as e: print('Fig.', n, 'not drawn, input missing:', e)
