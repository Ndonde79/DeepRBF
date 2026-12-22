# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
# Founder and CEO: Ramadhani W. Ndonde.
"""Datamine binary tables (.dm), extended precision (4.1).

Layout, reverse-engineered from file headers (8-byte little-endian words, pages of 512 words):
header page word 25 = number of field entries, 26 = number of pages, 27 = records on the last page; field entries of
7 words from word 28: name (2 words of 4 characters), type ('A' alphanumeric / 'N' numeric), record word (0 = the
field is a constant held in the header), word within the field (alphanumeric fields span several words), unit,
default. Data pages hold floor(511 / record words) records each (the last word of a page is not used for records;
with 4-word records, reading 512 / 4 = 128 per page would add one empty record per page). Numeric absent values (-1e30) read as NaN.

Single-precision (4-byte word) files are detected and refused with a clear message: no sample has been available to
verify their layout. Export them from Datamine in extended precision, or as CSV.
"""
import struct
import numpy as np
import pandas as pd

PAGE = 512


def _header(path):
    import os
    size = os.path.getsize(path)
    with open(path, 'rb') as fh:
        b = fh.read(PAGE * 8)
        if len(b) == PAGE * 8:                                             # many fields: the header runs on (4.1)
            nf = struct.unpack('<d', b[25 * 8:26 * 8])[0]
            if 0 < nf < 100000: b += fh.read(int(nf // 60 + 2) * PAGE * 8)
    return b, size


def _layout(b, size):
    if len(b) < PAGE * 8: raise ValueError('not a Datamine .dm file (shorter than one header page)')
    num = lambda i: struct.unpack('<d', b[i * 8:(i + 1) * 8])[0]
    nf, npg, last = num(25), num(26), num(27)
    ok = (abs(nf - round(nf)) < 1e-9 and 0 < nf < 100000 and abs(npg - round(npg)) < 1e-9
          and int(round(npg)) * PAGE * 8 == size and 0 <= last <= PAGE)
    if ok: return int(round(nf)), int(round(npg)), int(round(last))
    f = lambda i: struct.unpack('<f', b[i * 4:(i + 1) * 4])[0]
    if size % (PAGE * 4) == 0 and abs(f(26) * PAGE * 4 - size) < 1e-3:
        raise ValueError('single-precision Datamine file: not supported (layout unverified); export it in extended precision or as CSV')
    raise ValueError('not a Datamine extended-precision .dm file (header does not match the file size)')


def _entries(b, nf):
    """Field entries (7 words each) from word 28 of the header; an entry never straddles a page end, and when a page
    has no room left (or the next slot is empty) the entries continue at the start of the next page."""
    num = lambda i: struct.unpack('<d', b[i * 8:(i + 1) * 8])[0]; txt = lambda i: b[i * 8:i * 8 + 4].decode('latin1')
    out, o = [], 28
    while len(out) < nf:
        pg_end = (o // PAGE + 1) * PAGE - 1                                 # last word of a page is reserved
        if o + 7 > pg_end or txt(o + 2).strip() not in ('A', 'N'):
            o = (o // PAGE + 1) * PAGE
            if (o + 7) * 8 > len(b) or txt(o + 2).strip() not in ('A', 'N'):
                raise ValueError(f'Datamine header: found {len(out)} of {nf} field entries')
            continue
        out.append(dict(name=(txt(o) + txt(o + 1)).strip(), type=txt(o + 2).strip(), pos=int(num(o + 3)),
                        sub=int(num(o + 4)), default=num(o + 6), word=o))
        o += 7
    return out


def fields(path):
    """Field descriptions: name, type, record word (0 = constant), word within field, default."""
    b, size = _header(path); nf, _, _ = _layout(b, size)
    return [{k: v for k, v in e.items() if k != 'word'} for e in _entries(b, nf)]


def info(path):
    """Fields, record length, records per page and number of records, from the header only."""
    b, size = _header(path); nf, npg, last = _layout(b, size); E = _entries(b, nf)
    hp = E[-1]['word'] // PAGE + 1                                          # header pages
    rec = max([f['pos'] for f in E] + [1]); per = (PAGE - 1) // rec          # last word of each page is reserved
    return dict(fields=list(dict.fromkeys(f['name'] for f in E)), record_words=rec, records_per_page=per, header_pages=hp,
                records=(npg - hp - 1) * per + last if npg > hp else 0, pages=npg, bytes=size)


def iter_chunks(path, columns=None, rows=1_000_000, start=0, stop=None):
    """Yield DataFrames of up to `rows` records from records [start, stop), memory-mapped (files far larger than RAM
    can be streamed)."""
    I = info(path); F = fields(path); per, rec = I['records_per_page'], I['record_words']
    names = I['fields'] if columns is None else list(columns)
    miss = [c for c in names if c not in I['fields']]
    if miss: raise KeyError(f'{path}: no fields {miss}; fields are {I["fields"]}')
    mm = np.memmap(path, '<f8', 'r'); raw = np.memmap(path, 'S8', 'r'); n = I['records'] if stop is None else min(int(stop), I['records'])
    for r0 in range(max(0, int(start)), n, rows):
        r = np.arange(r0, min(n, r0 + rows), dtype=np.int64)
        idx = (I['header_pages'] + r // per) * PAGE + (r % per) * rec; out = {}
        for nm in names:
            fs = sorted([f for f in F if f['name'] == nm], key=lambda f: f['sub'])
            if fs[0]['pos'] == 0:
                out[nm] = np.full(len(idx), fs[0]['default']) if fs[0]['type'] != 'A' else np.full(len(idx), ''); continue
            if fs[0]['type'] == 'A':
                s = None
                for f in fs:
                    part = np.char.decode(np.asarray(raw[idx + f['pos'] - 1]).astype('S4'), 'latin1')
                    s = part if s is None else np.char.add(s, part)
                out[nm] = np.char.strip(s)
            else:
                v = np.asarray(mm[idx + fs[0]['pos'] - 1]).copy(); v[v <= -1e29] = np.nan; out[nm] = v
        yield pd.DataFrame(out)


def read(path, columns=None):
    """Datamine extended-precision table -> pandas DataFrame (all fields, or `columns`, in file order)."""
    parts = list(iter_chunks(path, columns, rows=2_000_000))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns or info(path)['fields'])


def read_points(path):
    """XYZ from a Datamine table with XP/YP/ZP (wireframe points, strings) or X/Y/Z (points) or XC/YC/ZC (blocks)."""
    t = read(path); up = {c.upper(): c for c in t.columns}
    for c in (('XP', 'YP', 'ZP'), ('X', 'Y', 'Z'), ('XC', 'YC', 'ZC'), ('XCOLLAR', 'YCOLLAR', 'ZCOLLAR')):
        if all(k in up for k in c): return t[[up[k] for k in c]].to_numpy(float)
    raise ValueError(f'{path}: no XP/YP/ZP, X/Y/Z or XC/YC/ZC fields ({list(t.columns)[:10]})')


def read_wireframe(tr_path, pt_path=None):
    """Datamine wireframe pair -> (V, F): triangle file (PID1, PID2, PID3) and point file (PID, XP, YP, ZP). The point
    file defaults to the triangle file's name with 'tr' replaced by 'pt' at the end of the stem."""
    import os
    if pt_path is None:
        stem, ext = os.path.splitext(tr_path)
        if not stem.lower().endswith('tr'): raise ValueError('give pt_path: triangle file name does not end in "tr"')
        pt_path = stem[:-2] + ('PT' if stem[-2:].isupper() else 'pt') + ext
    tr, pt = read(tr_path), read(pt_path)
    for c in ('PID1', 'PID2', 'PID3'):
        if c not in tr.columns: raise ValueError(f'{tr_path}: no {c} field')
    for c in ('PID', 'XP', 'YP', 'ZP'):
        if c not in pt.columns: raise ValueError(f'{pt_path}: no {c} field')
    pid = pt.PID.to_numpy(np.int64); V = pt[['XP', 'YP', 'ZP']].to_numpy(float)
    lut = np.full(pid.max() + 1, -1, np.int64); lut[pid] = np.arange(len(pid))
    F = lut[tr[['PID1', 'PID2', 'PID3']].to_numpy(np.int64)]
    if (F < 0).any(): raise ValueError('triangle file refers to point ids missing from the point file')
    return V, F
