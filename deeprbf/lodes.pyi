import numpy as np
from .evaluate import Anisotropy
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = ['SAMPLE_TYPES', 'geometry_samples', 'build_intercepts', 'VeinFrame', 'link_intercepts', 'compare_frames', 'lode_fields', 'assemble_categorical', 'LodeFields']

SAMPLE_TYPES: tuple[str, ...]

def geometry_samples(samples, type_col: str = 'SAMPLE_TYPE', use: Sequence[str] = ('drillhole',)):
    """Samples whose type defines geometry. Rows without a type count as drillholes.

    Channel and blast-hole samples lie along benches or in short vertical holes; linked like
    drillholes they create false flat continuity, so they are left out unless ``use`` names them.
    """
def build_intercepts(samples, ore_col: str = 'ORE', hole_col: str = 'HID', from_col: str = 'FROM', to_col: str = 'TO', xyz=('X', 'Y', 'Z'), max_internal_waste: float = 10.0):
    """One intercept per run of ore samples in a hole, with internal waste up to the limit merged.

    Returns ``(intercepts, members)``: a DataFrame with HID, FROM, TO, ORE_LENGTH, LENGTH and
    the index labels of the samples in each intercept (``members``, a list of arrays).
    """

@dataclass(frozen=True)
class VeinFrame:
    """Vein plane: ``strike`` (degrees), ``dip`` (0-90) toward ``strike + 90`` (right-hand rule).

    ``u`` runs along strike, ``v`` up dip in the plane, ``w`` across the plane.
    """
    strike: float
    dip: float
    def axes(self) -> np.ndarray: ...
    def coords(self, P) -> np.ndarray: ...

def link_intercepts(intercepts, members, samples, frame: VeinFrame, xyz=('X', 'Y', 'Z'), tol0: float = 8.0, tol1: float = 0.06, range_strike: float = 85.0, range_dip: float = 42.5, local_radius: float = 40.0, min_holes: int = 5):
    """Link intercepts into lodes in a vein frame.

    Two intercepts in different holes are candidates when their in-plane separation is within
    the ellipse (``range_strike``, ``range_dip``) and their across-plane offset is at most
    ``tol0 + tol1 * distance``. Candidates are joined nearest first; a join is refused when the
    two lodes share a hole, or when either intercept is off the other lode's local plane (the
    median across-plane position of that lode's intercepts within ``local_radius``).

    Returns a copy of ``intercepts`` with columns u, v, w (frame coordinates of the intercept
    centre), LODE (0 = not in a lode of ``min_holes`` or more holes; 1 = the lode with most
    holes, and so on) and NHOLES.
    """
def compare_frames(intercepts, members, samples, frames: Iterable[VeinFrame], **kw):
    """Capture and continuity for each candidate frame (choose the frame, then build lodes).

    Returns a DataFrame: strike, dip, lodes, ore_captured (share of intercept ore length in
    lodes), top5_share (share held by the five largest lodes).
    """

@dataclass
class LodeFields:
    """Per-lode fields on a shared node set: ``index[L]`` (node indices) and ``value[L]``."""
    nodes: np.ndarray
    index: dict[int, np.ndarray]
    value: dict[int, np.ndarray]

def lode_fields(samples, intercepts, members, nodes, anisotropy: Anisotropy, tau: float = 0.1, hole_col: str = 'HID', from_col: str = 'FROM', to_col: str = 'TO', xyz=('X', 'Y', 'Z'), window: float = 12.0, outside_value: float = 8.0, clip: float = 15.0, close_range: float = 6.0, lodes: Sequence[int] | None = None, **tiled) -> LodeFields:
    """One implicit field per lode on ``nodes`` (the shared evaluation grid).

    Data for lode L: within each of its holes, the signed along-hole distance to L's intercept
    (negative inside, clipped at ``clip``); samples of other holes within ``window`` (scaled
    anisotropic distance) of L's intercepts are outside (``outside_value``). The field is
    evaluated with :func:`evaluate_tiled` at nodes within ``close_range + 1`` of L, then closed
    smoothly at ``close_range`` (scaled distance) past L's intercepts, about one variogram
    range when ``anisotropy`` ratios are the ranges.
    """
def assemble_categorical(fields: LodeFields, below=None):
    """One categorical label per node (0 = outside every lode; L = lode L).

    Lodes take precedence by size (more inside nodes first), through
    ``deeprbf.uncertainty.categorical``. ``below`` is an optional boolean mask per node (for
    example below the current pit surface) applied after assembly.
    """
