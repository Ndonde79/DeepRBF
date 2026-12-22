# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Material routing and excavation (system audit, 18 Dec 2026, section 07)."""
import numpy as np
import pytest
from deeprbf.ard import material_routes
from deeprbf.pit import excavation_fraction


def test_oxide_needs_an_approved_rule_and_probabilities_are_checked():
    ore = np.zeros(4, bool); w = np.array(['OXIDE', 'OXIDE', 'PRIMARY', 'PRIMARY']); sup = np.array([False, True, True, True])
    p = np.array([np.nan, 0.99, 0.01, 0.5])
    assert material_routes(ore, w, sup, p, None).tolist() == ['PAG_CONTROLLED'] * 4       # 4.0.0: oxide -> NAG
    assert material_routes(ore, w, sup, p, 0.05).tolist() == ['PAG_CONTROLLED', 'PAG_CONTROLLED', 'NAG', 'PAG_CONTROLLED']
    assert material_routes(ore, w, sup, p, 0.05, oxide_rule='NAG').tolist()[:2] == ['NAG', 'NAG']
    assert material_routes(ore, w, sup, np.array([np.nan, 0.01, 0.01, 0.5]), 0.05, oxide_rule='probability').tolist()[:2] == ['PAG_CONTROLLED', 'NAG']
    with pytest.raises(ValueError): material_routes(ore, w, sup, np.array([0.1, 0.1, -0.2, 0.5]), 0.05)   # 4.0.0: -0.2 -> NAG
    with pytest.raises(ValueError): material_routes(ore, w, sup, p, 0.05, oxide_rule='assume')
    assert material_routes(np.array([True, False, False, False]), w, sup, p, 0.05)[0] == 'ORE'


def test_ambiguous_excavation_is_reported_not_intact():
    z = np.array([10.0, 10.0]); h = np.array([[10.0, 10.0], [np.nan, np.nan]]); amb = np.array([[False, False], [True, False]])
    assert np.allclose(excavation_fraction(z, h, block_height=5.0), [0.5, 0.0])
    ex, unk = excavation_fraction(z, h, block_height=5.0, ambiguous=amb)
    assert np.allclose(ex, [0.5, 0.0]) and np.allclose(unk, [0.0, 0.5])
