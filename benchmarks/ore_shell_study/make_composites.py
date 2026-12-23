"""1 m composites of the 341 Bootu Creek holes from the NTGS collar, survey and assay tables (data/). Writes data/bootu_composites_1m.csv.
mn: % Mn, blank where less than half of the metre was assayed; mn0: the same with unassayed metres as 0; o: 1 at or above 15% Mn."""
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parent / 'data'


def main():
    c, s, a = (pd.read_csv(D / f'bootu_{k}.csv') for k in ('collar', 'survey', 'assay')); c = c.merge(s, on='HoleID'); g = dict(list(a.groupby('HoleID'))); R = []
    for r in c.itertuples():
        d = np.arange(.5, r.MaxDepth, 1.); dip, az = np.radians(r.Dip), np.radians(r.Azimuth); q = g[r.HoleID]; q = q[q.Mn_pct.notna()]
        w = np.clip(np.minimum(q.To.to_numpy(), d[:, None] + .5) - np.maximum(q.From.to_numpy(), d[:, None] - .5), 0, None); t = w.sum(1)
        R.append(pd.DataFrame(dict(hole=r.HoleID, depth=d, X=r.East + d * np.cos(dip) * np.sin(az), Y=r.North + d * np.cos(dip) * np.cos(az), Z=r.RL + d * np.sin(dip),
                                   mn=np.where(t >= .5, w @ q.Mn_pct.to_numpy() / np.maximum(t, 1e-9), np.nan))))
        R[-1]['seam'] = 'West' if R[-1].X.iloc[0] < 407180 else 'East'
    t = pd.concat(R, ignore_index=True); t['assayed'] = t.mn.notna(); t['mn0'] = t.mn.fillna(0); t['o'] = (t.mn0 >= 15).astype(float); return t


if __name__ == '__main__':
    t = main(); t.to_csv(D / 'bootu_composites_1m.csv', index=False); print(t.hole.nunique(), 'holes,', len(t), 'composites')
