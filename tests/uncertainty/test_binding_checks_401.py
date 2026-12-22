"""Binding-side input checks for the 4.0 decision functions (system audit, release criterion 1)."""
import numpy as np
import pytest
from deeprbf_recovered import v4


def test_select_holes_inputs():
    G = np.random.default_rng(0).uniform(0, 100, (20, 3)); M = np.zeros((5, 20), bool); bt = np.ones(20)
    C = np.array([[50.0, 50, 0]]); args = dict(azimuth=np.zeros(1), dip=np.full(1, -90.0), length=np.full(1, 50.0), k=1, spacing=5.0, max_dist=10.0)
    v4.select_holes(M, G, C, block_tonnes=bt, **args)
    for bad in (dict(block_tonnes=np.ones(19)), dict(block_tonnes=-bt)):
        with pytest.raises(ValueError): v4.select_holes(M, G, C, **{**dict(block_tonnes=bt), **bad}, **args)
    with pytest.raises(ValueError): v4.select_holes(np.zeros((5, 19), bool), G, C, block_tonnes=bt, **args)
    with pytest.raises(ValueError): v4.select_holes(M, G, C, block_tonnes=bt, **{**args, 'spacing': 0.0})
    with pytest.raises(ValueError): v4.select_holes(M, G, C, block_tonnes=bt, **{**args, 'length': np.full(1, 2.0)})
    with pytest.raises(ValueError): v4.select_holes(M, G, C, block_tonnes=bt, **{**args, 'azimuth': np.zeros(2)})


def test_categorical_fault_and_callback_inputs():
    a = np.array([True, False, True]); b = np.array([False, True, True])
    assert v4.categorical([a, b], [1, 0]).tolist() == [1, 2, 2]
    with pytest.raises(ValueError): v4.categorical([a, b], [2, 0])
    with pytest.raises(ValueError): v4.categorical([a, b], [0, 0])
    with pytest.raises(ValueError): v4.categorical([a, b[:2]], [0, 1])
    P = np.zeros((2, 3))
    with pytest.raises(ValueError): v4.fault_block_id(P, np.zeros((1, 3)), np.zeros((1, 3)))
    with pytest.raises(ValueError): v4.fault_block_id(P, np.zeros((2, 3)), np.ones((1, 3)))
    with pytest.raises(ValueError): v4.adaptive_evaluate(lambda X: np.zeros(1), [0, 0, 0], [2, 2, 2], 1.0, 1, 0.0)
