import numpy as np
from dataclasses import dataclass

__all__ = ['Anisotropy', 'evaluate_tiled', 'thin_voxel']

@dataclass(frozen=True)
class Anisotropy:
    """Orientation and range ratios of continuity.

    ``strike`` (degrees from north, right-hand rule: the plane dips to ``strike + 90``),
    ``dip`` (0-90), ``plunge`` (rake of the major axis within the plane, measured from the
    strike line, positive down) and ``ratios`` = (major, semi-major, minor) ranges (any scale;
    only ratios matter). Axes: major in the plane along the plunge; semi in the plane normal to
    it; minor normal to the plane.
    """
    strike: float = ...
    dip: float = ...
    plunge: float = ...
    ratios: tuple = ...
    def axes(self) -> np.ndarray: ...
    def transform(self, P, centre=None) -> np.ndarray:
        """Points in scaled anisotropic coordinates (distances there are isotropic)."""

def thin_voxel(P: np.ndarray, cell: float) -> np.ndarray:
    """Indices of one point per occupied voxel of size ``cell`` (first point kept)."""
def evaluate_tiled(X, f, nodes, tau: float = 0.0, anisotropy: Anisotropy | None = None, tile: float = 60.0, margin: float = 30.0, max_points: int = 7000, thin_cell: float = 2.5, fill: float = ..., factor_once_limit: int = 8000) -> np.ndarray:
    """Deterministic implicit field at ``nodes``, solved in plan-view tiles.

    Parameters
    ----------
    X, f : data points (n, 3) and signed values (negative inside, 0 on contacts).
    nodes : (m, 3) evaluation points.
    tau : nugget ratio.
    anisotropy : optional :class:`Anisotropy`; data and nodes are transformed together.
    tile, margin : tile size and data margin in metres (plan view).
    max_points : cap on data per tile; outside points are thinned first, then inside ones.
    fill : value for nodes whose tile has no data.

    Returns the field at each node (``fill`` where a tile has no data).
    """
