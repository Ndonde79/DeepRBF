# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""4.0.2 regressions (Thalanga internal check, 19 Dec 2026): text hole IDs are accepted by the withheld-hole
functions; contact_support separates position errors (continuous body) from presence/absence errors (patchy lenses
coded as a capped signed distance), and slope_contacts warns in the second case."""
import warnings
import numpy as np
import pytest
from deeprbf import uncertainty as u

CAP = 10.0


def holes(patchy, seed=3):
    """Vertical holes on a 20 m grid through a flat body at z = 0 (2 m thick). Signed along-hole distance,
    negative inside, capped at CAP; contact points at 0. Patchy: the body is present in 30 % of holes only.
    Coordinates are scaled 10:1 across the body (anisotropy), as for a real thin lens."""
    rng = np.random.default_rng(seed)
    X, f, h = [], [], []
    k = 0
    for x in np.arange(0, 200, 20.0):
        for y in np.arange(0, 200, 20.0):
            present = (not patchy) or rng.random() < 0.3
            zc = 0.3 * np.sin(x / 50.0) + 0.2 * np.cos(y / 40.0)
            for z in np.arange(-15, 15.1, 2.0) + 0.5:
                X.append((x, y, 10 * z)); h.append(k)
                f.append(np.clip(abs(z - zc) - 1.0, -1.0, CAP) if present else CAP)
            if present:
                for z in (zc - 1.0, zc + 1.0):
                    X.append((x, y, 10 * z)); h.append(k); f.append(0.0)
            k += 1
    return np.array(X), np.array(f), np.array(h)


def test_text_hole_ids_match_integer_ids():
    X, f, h = holes(False)
    names = np.array([f"TH{i:03d}" for i in h])
    assert u.slope_loho(X, f, names, max_holes=20) == u.slope_loho(X, f, h, max_holes=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert u.slope_contacts(X, f, names, max_holes=20) == u.slope_contacts(X, f, h, max_holes=20)
    a = u.loho(X, f, h, holes=[4, 7]); b = u.loho(X, f, names, holes=["TH004", "TH007"])
    assert set(b) == {"TH004", "TH007"}
    assert np.array_equal(a[4], b["TH004"]) and np.array_equal(a[7], b["TH007"])
    with pytest.raises(ValueError):
        u.loho(X, f, names, holes=["TH999"])
    with pytest.raises(ValueError):
        u.slope_loho(X, f, h[:-1])                     # one ID per point
    t1, _ = u.tune_nugget(X, f, names, taus=[0.0, 0.1]); t2, _ = u.tune_nugget(X, f, h, taus=[0.0, 0.1])
    assert t1 == t2


def test_contact_support_continuous_body_is_supported():
    X, f, h = holes(False)
    cs = u.contact_support(X, f, h)
    assert cs["n_contacts"] == 200 and cs["n_holes"] == 100
    assert cs["unsupported_share"] == 0.0 and cs["f_max"] == CAP
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # no warning on a continuous body
        u.slope_contacts(X, f, h)


def test_patchy_lenses_warn_and_inflate_the_contact_slope():
    X, f, h = holes(True)
    cs = u.contact_support(X, f, h)
    assert cs["unsupported_share"] > 0.3               # isolated lenses are not seen by their neighbours
    with pytest.warns(RuntimeWarning, match="not predicted by neighbouring holes"):
        bc = u.slope_contacts(X, f, h)
    assert bc > 5 * u.slope_loho(X, f, h)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u.slope_contacts(X, f, h, check=False)          # check can be switched off


def test_no_contacts_reports_empty():
    X, f, h = holes(False)
    keep = f != 0
    cs = u.contact_support(X[keep], f[keep], h[keep])
    assert cs["n_contacts"] == 0 and cs["unsupported_share"] == 0.0
