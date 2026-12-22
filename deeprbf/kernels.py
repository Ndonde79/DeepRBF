# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
# Founder and CEO: Ramadhani W. Ndonde.
"""Kernel catalogue (4.1): one tested description per kernel, and kernel comparisons computed by the engine.

Values come from the native closed forms (deeprbf_recovered.kernel_value), the same code the solvers use, so a figure
such as "kernel A differs from kernel B by x % within the range" is computed, not quoted.
"""
import numpy as np

# definiteness: 'PD' positive definite (drift optional); 'CPD1' conditionally PD of order 1 (needs at least constant
# drift); 'CPD2' order 2 (needs linear drift). reg_sign: sign of the regularisation on the diagonal (kernels.hpp).
CATALOGUE = {
    'gaussian':             dict(formula='exp(-(r/eps)^2)', definiteness='PD', min_drift='none', reg_sign=+1,
                                 epsilon='scale: value exp(-1) at r = eps', decreasing=True),
    'inverse_multiquadric': dict(formula='1/sqrt(r^2 + eps^2)', definiteness='PD', min_drift='none', reg_sign=+1,
                                 epsilon='shape parameter', decreasing=True),
    'multiquadric':         dict(formula='sqrt(r^2 + eps^2)', definiteness='CPD1', min_drift='constant', reg_sign=-1,
                                 epsilon='shape parameter', decreasing=False),
    'linear':               dict(formula='r', definiteness='CPD1', min_drift='constant', reg_sign=-1,
                                 epsilon='not used', decreasing=False),
    'cubic':                dict(formula='r^3 (alias biharmonic)', definiteness='CPD2', min_drift='linear', reg_sign=+1,
                                 epsilon='not used', decreasing=False),
    'thin_plate':           dict(formula='(r/eps)^2 log(r/eps)', definiteness='CPD2', min_drift='linear', reg_sign=+1,
                                 epsilon='scale', decreasing=False),
    'spherical':            dict(formula='1 - 1.5 q + 0.5 q^3 for q = r/eps < 1, else 0', definiteness='PD',
                                 min_drift='none', reg_sign=+1, epsilon='range: zero at r = eps', decreasing=True),
    'exponential':          dict(formula='exp(-3 r/eps)', definiteness='PD', min_drift='none', reg_sign=+1,
                                 epsilon='practical range: value 0.05 at r = eps', decreasing=True),
    'gen_cauchy':           dict(formula='(1 + (r/b)^p)^(-a/p), a = 9, p = 1.667 by default ("gen_cauchy:a:p")',
                                 definiteness='PD', min_drift='none', reg_sign=+1,
                                 epsilon='practical range: value 0.04 at r = eps', decreasing=True),
}


def _base(kernel):
    k = kernel.split(':')[0]
    k = {'biharmonic': 'cubic', 'thin_plate_spline': 'thin_plate'}.get(k, k)
    if k not in CATALOGUE: raise ValueError(f'unknown kernel {kernel!r}; known: {sorted(CATALOGUE)}')
    return k


def describe(kernel):
    """Catalogue entry for a kernel string (gen_cauchy shapes accepted)."""
    d = dict(CATALOGUE[_base(kernel)]); d['kernel'] = kernel; return d


def values(kernel, r, epsilon):
    """Kernel values at distances r, from the native closed form."""
    import deeprbf_recovered as n
    _base(kernel); r = np.asarray(r, float)
    return np.array([n.kernel_value(kernel, float(x), float(epsilon)) for x in r.ravel()]).reshape(r.shape)


def practical_range(kernel, epsilon, level=0.05, r_max=None, n=20001):
    """Distance at which a decreasing kernel first falls to `level` x its value at 0."""
    if not CATALOGUE[_base(kernel)]['decreasing']: raise ValueError(f'{kernel} does not decrease with distance')
    r = np.linspace(0, r_max or 10 * epsilon, n); v = values(kernel, r, epsilon) / values(kernel, [0.0], epsilon)[0]
    i = np.flatnonzero(v <= level)
    return float(r[i[0]]) if len(i) else float('inf')


def compare(kernel_a, epsilon_a, kernel_b, epsilon_b, r_max, n=4001, normalise=True):
    """Differences between two kernels on [0, r_max] (normalised to 1 at r = 0 when both are decreasing).

    Returns max |a - b| and where it occurs, and |a - b| at r_max. For normalised decreasing kernels the differences
    are fractions of the value at r = 0 (the sill), so 0.054 reads as 5.4 % of the sill."""
    r = np.linspace(0, r_max, n); a = values(kernel_a, r, epsilon_a); b = values(kernel_b, r, epsilon_b)
    if normalise:
        if not (describe(kernel_a)['decreasing'] and describe(kernel_b)['decreasing']):
            raise ValueError('normalise=True needs decreasing (covariance-type) kernels')
        a, b = a / a[0], b / b[0]
    d = np.abs(a - b); i = int(np.argmax(d))
    return dict(kernel_a=kernel_a, epsilon_a=float(epsilon_a), kernel_b=kernel_b, epsilon_b=float(epsilon_b),
                r_max=float(r_max), max_abs_diff=float(d[i]), r_at_max=float(r[i]), abs_diff_at_r_max=float(d[-1]),
                normalised=bool(normalise))


def best_match(kernel_a, epsilon_a, kernel_b, r_max, epsilons):
    """epsilon_b among `epsilons` that minimises the max difference to kernel_a on [0, r_max]."""
    res = [compare(kernel_a, epsilon_a, kernel_b, e, r_max) for e in epsilons]
    return min(res, key=lambda x: x['max_abs_diff'])
