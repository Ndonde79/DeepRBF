import numpy as np
from ._decision_reference import IsotonicMap as IsotonicMap, TonnageResult as TonnageResult, domain_probabilities as domain_probabilities, tonnage as tonnage
from ._reference import VelocityWarp as ReferenceWarp, WarpFit as WarpFit, fit_warp as fit_warp, shell_levels as shell_levels, slope_reml as slope_reml
from typing import Sequence

__all__ = ['interpolate', 'loo', 'loho', 'tune_nugget', 'slope_loho', 'slope_contacts', 'slope_reml', 'realisations', 'VelocityWarp', 'ReferenceWarp', 'fit_warp', 'WarpFit', 'tonnage', 'TonnageResult', 'select_holes', 'isotonic_fit_apply', 'IsotonicMap', 'categorical', 'domain_probabilities', 'fault_block_id', 'adaptive_evaluate', 'shell_levels']

class VelocityWarp:
    """Native diffeomorphic warp (RK4 flow of a random-feature velocity field)."""
    def __init__(self, Om: np.ndarray, ph: np.ndarray, theta: np.ndarray, centre: np.ndarray) -> None: ...
    def map(self, X: np.ndarray) -> np.ndarray: ...
    def jacobian_det(self, X: np.ndarray) -> np.ndarray: ...
    def lipschitz(self) -> float: ...

def interpolate(X, f, grid, tau: float = 0.0, factor_once_limit: int = 8000) -> np.ndarray:
    """Deterministic implicit field at ``grid`` (the interpolant, no simulation noise).

    Solves the saddle system once (dense factorisation up to ``factor_once_limit`` points,
    the engine's iterative solver above) and evaluates at every node. For large models use
    :func:`deeprbf.evaluate.evaluate_tiled`, which calls this per tile.
    """
def loo(X, f, tau: float = 0.0, method: str = 'probing', radius: float = 0.0, factor_once_limit: int = 8000) -> dict:
    '''Leave-one-out residuals (Rippa) and the REML slope.

    ``method="exact"`` inverts the diagonal exactly; ``"probing"`` uses distance colouring with
    ``radius`` (> 0) and needs a fraction of the solves. Returns ``e`` (residuals), ``dinv``,
    ``b_hat`` (REML slope), ``nsolves`` and ``solver``.
    '''
def loho(X, f, hole_id, tau: float = 0.0, holes: Sequence[int] = ()) -> dict:
    """Leave-one-hole-out residuals: ``{hole: residuals of that hole's samples}``.

    Each hole is withheld as a block (exact on the dense path). ``holes`` limits the holes
    withheld (default: all).
    """
def tune_nugget(X, f, hole_id=None, taus: Sequence[float] = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)):
    """Choose the nugget ratio by withheld-hole error (LOO without hole ids).

    Returns ``(best_tau, {tau: mean squared residual})``. Tune the nugget before any warp, so
    a warp never compensates for a wrong nugget.
    """
def slope_loho(X, f, hole_id, tau: float = 0.0, max_holes: int = 200, seed: int = 0) -> float:
    """Amplitude (slope) of the realisations from withheld whole holes; use for indicator data."""
def slope_contacts(X, f, hole_id, tau: float = 0.0, tol: float = 1e-09, max_holes: int = 200, seed: int = 0) -> float:
    """Slope calibrated on contact positions at withheld holes; use for implicit geometry data."""
def realisations(X, f, grid, b: float, tau: float = 0.0, nreal: int = 200, seed: int = 0, nfeat: int = 2000, a_factor: float = 20.0, keep_masks: bool = False, block_tonnes=None, factor_once_limit: int = 8000, target_nugget: float = 1.0) -> dict:
    """Conditional realisations of the implicit field; returns ``p_inside`` per node.

    ``b`` is the slope (from :func:`slope_contacts` or :func:`slope_loho`). ``mean_field`` is
    the average of the simulated fields: with few realisations it is NOT the interpolant; use
    :func:`interpolate` for the deterministic field. ``target_nugget``: 1 for sample support,
    the block variance-reduction factor for blocks, 0 for smooth geometry. Seeds are
    deterministic. Optional ``masks`` and ``tonnes`` (with ``block_tonnes``).
    """
def select_holes(masks, grid, collars, azimuth, dip, length, k: int, spacing: float, max_dist: float, block_tonnes, nbins: int = 4) -> dict:
    """Greedy drill targeting by cross-fitted value of information on realisation masks.

    Returns ``order`` (candidate indices chosen), ``gain``, ``gain_frac`` and ``p_hit``. Picks
    stop when no candidate removes tonnage variance.
    """
def isotonic_fit_apply(p_withheld, y_withheld, p_apply, min_block: float = 20.0) -> np.ndarray:
    """Recalibrate probabilities with an isotonic map fitted on withheld outcomes."""
def categorical(inside_by_domain: Sequence[np.ndarray], precedence: Sequence[int]) -> np.ndarray:
    """One categorical label per node from per-domain inside masks.

    ``precedence`` lists domain indices from highest to lowest priority; a node inside
    several domains takes the first in that order. Label 0 = outside all, ``i + 1`` = domain i.
    """
def fault_block_id(points, fault_points, fault_normals) -> np.ndarray:
    """Fault-block code per point for known planar faults (experimental)."""
def adaptive_evaluate(fun, lo, hi, base: float, levels: int, band: float) -> dict:
    """Octree evaluation of ``fun`` (a callable on (n, 3) arrays), refined near the zero level.

    Cells whose |value| is under ``band`` are split up to ``levels`` times from ``base``.
    Returns leaf ``centres``, ``sizes``, ``values``, ``volumes`` and ``n_evals``.
    """
