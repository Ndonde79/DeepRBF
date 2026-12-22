# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Lode intercepts keep unknown ground separate from logged waste (system audit, 18 Dec 2026, section 06)."""
import numpy as np
import pandas as pd
import pytest
from deeprbf.lodes import build_intercepts


def hole(rows):
    return pd.DataFrame([dict(HID='H1', FROM=a, TO=b, X=0., Y=0., Z=-a, ORE=o) for a, b, o in rows])


def test_unrecorded_interval_is_not_bridged():
    S = hole([(0, 1, True), (9, 10, True)])                       # 8 m with no sample row
    I, _ = build_intercepts(S)
    assert len(I) == 2 and I.LENGTH.tolist() == [1.0, 1.0]       # 4.0.0: one 10 m span with 2 m observed
    I, _ = build_intercepts(S, max_internal_waste=10.0)
    assert len(I) == 2                                           # waste allowance does not cover unknown ground
    I, _ = build_intercepts(S, max_unknown=8.0)
    assert len(I) == 1 and I.UNKNOWN_LENGTH.iloc[0] == 8.0 and I.LENGTH.iloc[0] == 2.0 and I.WASTE_LENGTH.iloc[0] == 0.0


def test_missing_flag_counts_as_unknown():
    S = hole([(0, 1, True), (1, 3, None), (3, 4, True)])
    I, _ = build_intercepts(S)
    assert len(I) == 2
    I, _ = build_intercepts(S, max_unknown=2.0)
    assert len(I) == 1 and I.UNKNOWN_LENGTH.iloc[0] == 2.0


def test_logged_waste_default_and_cumulative_limit():
    S = hole([(0, 1, True), (1, 3, False), (3, 4, True), (4, 6, False), (6, 7, True), (7, 11, False), (11, 12, True)])
    I, M = build_intercepts(S)                                    # gaps of 2, 2, 4 m; default 3 m, cumulative 3 m
    assert I[['FROM', 'TO']].values.tolist() == [[0, 4], [6, 7], [11, 12]]
    assert I.WASTE_LENGTH.tolist() == [2.0, 0.0, 0.0] and len(M[0]) == 3
    I, _ = build_intercepts(S, max_cumulative_waste=4.0)
    assert I[['FROM', 'TO']].values.tolist() == [[0, 7], [11, 12]]
    with pytest.raises(ValueError):
        build_intercepts(hole([(0, 2, True), (1, 3, True)]))
