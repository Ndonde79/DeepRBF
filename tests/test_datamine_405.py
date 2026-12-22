"""4.0.5: Datamine extended-precision reader (synthetic files written in the documented layout)."""
import struct, numpy as np, pandas as pd, pytest
from deeprbf import datamine as dm
from deeprbf.workflow import drillholes as dh, surfaces as sf, mesh as ms

PAGE = 512


def write_dm(path, df, alpha_words=None, first_page_entries=None):
    """Test-only writer: numeric fields 1 word; alphanumeric fields alpha_words[name] words of 4 characters."""
    alpha_words = alpha_words or {}; entries = []; pos = 1
    for c in df.columns:
        nw = alpha_words.get(c, 0)
        if nw:
            for k in range(nw): entries.append((c, 'A', pos, k + 1, 0.0)); pos += 1
        else:
            entries.append((c, 'N', pos, 1, -1e30)); pos += 1
    rec = pos - 1; per = (PAGE - 1) // rec
    words = {}; o = 28; fpe = first_page_entries or (PAGE - 1 - 28) // 7; n_on_page = 0
    for name, t, p, sub, dflt in entries:
        if (o // PAGE == 0 and n_on_page >= fpe) or o + 7 > (o // PAGE + 1) * PAGE - 1:
            o = (o // PAGE + 1) * PAGE; n_on_page = 0
        nm = name.ljust(8)[:8]
        words[o] = nm[:4].encode(); words[o + 1] = nm[4:].encode(); words[o + 2] = t.ljust(4).encode()
        words[o + 3] = float(p); words[o + 4] = float(sub); words[o + 5] = 0.0; words[o + 6] = float(dflt)
        o += 7; n_on_page += 1
    hp = o // PAGE + 1 if o % PAGE else o // PAGE
    n = len(df); dpages = max(1, -(-n // per)); last = n - (dpages - 1) * per
    npg = hp + dpages; buf = bytearray(npg * PAGE * 8)
    def put(i, v):
        buf[i * 8:(i + 1) * 8] = (v.ljust(8, b' ') if isinstance(v, bytes) else struct.pack('<d', v))
    for i in range(npg * PAGE): put(i, b'')
    put(25, float(len(entries))); put(26, float(npg)); put(27, float(last))
    for i, v in words.items(): put(i, v)
    for r in range(n):
        base = (hp + r // per) * PAGE + (r % per) * rec
        for name, t, p, sub, _ in entries:
            v = df[name].iloc[r]
            if t == 'A': put(base + p - 1, str(v).ljust(4 * alpha_words[name])[4 * (sub - 1):4 * sub].encode())
            else: put(base + p - 1, -1e30 if pd.isna(v) else float(v))
    open(path, 'wb').write(bytes(buf))


def test_tables_round_trip_with_nan_and_text(tmp_path):
    df = pd.DataFrame(dict(BHID=['DH001', 'LONGHOLE22', 'X'], FROM=[0.0, 1.5, 3.0], TO=[1.5, 3.0, 4.5], AU=[0.12, np.nan, 2.5]))
    write_dm(tmp_path / 'a.dm', df, {'BHID': 3})
    t = dm.read(tmp_path / 'a.dm')
    assert t.BHID.tolist() == ['DH001', 'LONGHOLE22', 'X'] and t.FROM.tolist() == [0.0, 1.5, 3.0]
    assert np.isnan(t.AU[1]) and t.AU[2] == 2.5 and dm.info(tmp_path / 'a.dm')['records'] == 3


def test_reserved_last_word_four_word_records(tmp_path):
    n = 300; df = pd.DataFrame(dict(XP=np.arange(n) + 1.0, YP=np.arange(n) * 2.0 + 1, ZP=np.full(n, 5.0), PID=np.arange(1, n + 1.0)))
    write_dm(tmp_path / 'p.dm', df)
    t = dm.read(tmp_path / 'p.dm'); assert len(t) == n and t.PID.tolist() == list(range(1, n + 1))
    assert dm.info(tmp_path / 'p.dm')['records_per_page'] == 127


def test_multipage_header_and_streaming(tmp_path):
    cols = {f'F{i:03d}': np.arange(50) * 1.0 + i for i in range(120)}; df = pd.DataFrame(cols)
    write_dm(tmp_path / 'm.dm', df, first_page_entries=68)
    I = dm.info(tmp_path / 'm.dm'); assert I['header_pages'] == 2 and len(I['fields']) == 120
    t = dm.read(tmp_path / 'm.dm', columns=['F000', 'F119']); assert t.F119.tolist() == (np.arange(50) + 119.0).tolist()
    parts = list(dm.iter_chunks(tmp_path / 'm.dm', ['F005'], rows=7, start=10, stop=30))
    assert sum(len(p) for p in parts) == 20 and parts[0].F005.iloc[0] == 15.0
    with pytest.raises(KeyError): dm.read(tmp_path / 'm.dm', columns=['NOPE'])


def test_refuses_non_dm_and_single_precision(tmp_path):
    (tmp_path / 'x.dm').write_bytes(b'\0' * 100)
    with pytest.raises(ValueError): dm.read(tmp_path / 'x.dm')
    b = bytearray(2 * PAGE * 4); b[26 * 4:27 * 4] = struct.pack('<f', 2.0); b[25 * 4:26 * 4] = struct.pack('<f', 3.0)
    (tmp_path / 's.dm').write_bytes(bytes(b))
    with pytest.raises(ValueError, match='single-precision'): dm.read(tmp_path / 's.dm')


def test_wireframe_points_and_drillhole_pipeline(tmp_path):
    pt = pd.DataFrame(dict(XP=[0., 1, 0, 0], YP=[0., 0, 1, 0], ZP=[0., 0, 0, 1], PID=[10., 11, 12, 13]))
    tr = pd.DataFrame(dict(PID1=[10., 10, 10, 11], PID2=[12., 11, 13, 12], PID3=[11., 13, 12, 13]))
    write_dm(tmp_path / 'tetpt.dm', pt); write_dm(tmp_path / 'tettr.dm', tr)
    V, F = dm.read_wireframe(str(tmp_path / 'tettr.dm')); T = ms.read_wireframe(str(tmp_path / 'tettr.dm'))
    assert F.shape == (4, 3) and T.shape == (4, 3, 3) and abs(ms.volume(V, F) - 1 / 6) < 1e-12
    assert sf.read_points(str(tmp_path / 'tetpt.dm')).shape == (4, 3)
    col = pd.DataFrame(dict(BHID=['H1', 'H2'], XCOLLAR=[0., 50], YCOLLAR=[0., 0], ZCOLLAR=[100., 100]))
    sur = pd.DataFrame(dict(BHID=['H1', 'H2'], AT=[0., 0], DIP=[90., 60], BRG=[0., 90]))
    asy = pd.DataFrame(dict(BHID=['H1'] * 5 + ['H2'] * 5, FROM=[0., 2, 4, 6, 8] * 2, TO=[2., 4, 6, 8, 10] * 2, AU=np.arange(10) / 10))
    for n_, t_ in (('c', col), ('s', sur), ('a', asy)):
        write_dm(tmp_path / f'{n_}.dm', t_, {'BHID': 2}); t_.to_csv(tmp_path / f'{n_}.csv', index=False)
    A, sa = dh.composites_from_tables(*(str(tmp_path / f'{n}.dm') for n in 'csa'), 'AU', composite_length=4.0)
    B, sb = dh.composites_from_tables(*(str(tmp_path / f'{n}.csv') for n in 'csa'), 'AU', composite_length=4.0)
    pd.testing.assert_frame_equal(A, B); assert sa == sb and sa['holes'] == 2
