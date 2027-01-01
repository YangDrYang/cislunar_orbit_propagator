"""Fused spherical-harmonic potential, gradient and body-fixed acceleration.

One Legendre recursion returns U, the inertial acceleration and the body-fixed
acceleration. A Numba kernel is used when Numba is installed; otherwise the
same recursion runs in pure Python. ``fastmath`` is left off.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def deco(fn):
            return fn
        return deco if not (args and callable(args[0])) else args[0]


@njit(cache=True)
def harmonic_U_a_bf(r, E, n_max, m_max, Cnm, Snm, GM, R_ref, include_n0):
    """Return (U, a_inertial, a_body_fixed) from one normalized recursion."""
    x = E[0, 0] * r[0] + E[0, 1] * r[1] + E[0, 2] * r[2]
    y = E[1, 0] * r[0] + E[1, 1] * r[1] + E[1, 2] * r[2]
    z = E[2, 0] * r[0] + E[2, 1] * r[1] + E[2, 2] * r[2]

    rho = math.hypot(x, y)
    d = math.hypot(rho, z)
    inv_d = 1.0 / d
    s = z * inv_d
    c = rho * inv_d
    if rho > 0.0:
        cos_lon = x / rho
        sin_lon = y / rho
    else:
        cos_lon = 1.0
        sin_lon = 0.0

    r_ratio = R_ref * inv_d
    sum_V = 0.0
    sum_rad = 0.0
    sum_north = 0.0
    sum_east = 0.0
    cos_m = 1.0
    sin_m = 0.0
    p_mm = 1.0
    dp_mm = 0.0
    r_pow = 1.0

    for m in range(m_max + 1):
        if m > 0:
            f_diag = math.sqrt(3.0) if m == 1 else math.sqrt((2.0 * m + 1.0) / (2.0 * m))
            dp_mm = -m * s * f_diag * p_mm
            p_mm = f_diag * c * p_mm
            c_new = cos_m * cos_lon - sin_m * sin_lon
            s_new = sin_m * cos_lon + cos_m * sin_lon
            cos_m = c_new
            sin_m = s_new
            r_pow *= r_ratio

        C_val = Cnm[m, m]
        if m == 0 and not include_n0:
            C_val = C_val - 1.0
        S_val = Snm[m, m]
        cs = C_val * cos_m + S_val * sin_m
        sc = S_val * cos_m - C_val * sin_m
        sum_V += r_pow * p_mm * cs
        sum_rad += r_pow * (m + 1) * p_mm * cs
        sum_north += r_pow * dp_mm * cs
        if rho > 0.0:
            if m > 0:
                sum_east += r_pow * m * p_mm * sc
        elif m == 1:
            sum_east += r_pow * dp_mm * S_val

        if m < n_max:
            f_sub = math.sqrt(2.0 * m + 3.0)
            p_prev2 = p_mm
            dp_prev2 = dp_mm
            p_prev1 = f_sub * s * p_mm
            dp_prev1 = f_sub * (c * p_mm + s * dp_mm)
            n = m + 1
            w = r_pow * r_ratio
            C_val = Cnm[n, m]
            S_val = Snm[n, m]
            cs = C_val * cos_m + S_val * sin_m
            sc = S_val * cos_m - C_val * sin_m
            sum_V += w * p_prev1 * cs
            sum_rad += w * (n + 1) * p_prev1 * cs
            sum_north += w * dp_prev1 * cs
            if rho > 0.0:
                if m > 0:
                    sum_east += w * m * p_prev1 * sc
            elif m == 1:
                sum_east += w * dp_prev1 * S_val

            for n in range(m + 2, n_max + 1):
                a = math.sqrt((2.0 * n + 1.0) / ((n - m) * (n + m)))
                b = math.sqrt(((n + m - 1.0) * (n - m - 1.0)) / (2.0 * n - 3.0))
                a1 = a * math.sqrt(2.0 * n - 1.0)
                ab = a * b
                p_cur = a1 * s * p_prev1 - ab * p_prev2
                dp_cur = a1 * (s * dp_prev1 + c * p_prev1) - ab * dp_prev2
                w *= r_ratio
                C_val = Cnm[n, m]
                S_val = Snm[n, m]
                cs = C_val * cos_m + S_val * sin_m
                sc = S_val * cos_m - C_val * sin_m
                sum_V += w * p_cur * cs
                sum_rad += w * (n + 1) * p_cur * cs
                sum_north += w * dp_cur * cs
                if rho > 0.0:
                    if m > 0:
                        sum_east += w * m * p_cur * sc
                elif m == 1:
                    sum_east += w * dp_cur * S_val
                p_prev2 = p_prev1
                dp_prev2 = dp_prev1
                p_prev1 = p_cur
                dp_prev1 = dp_cur

    gm_d = GM * inv_d
    gm_d2 = gm_d * inv_d
    V = gm_d * sum_V
    radial = -gm_d2 * sum_rad
    north = gm_d2 * sum_north
    if rho > 0.0:
        east = gm_d2 * sum_east * (d / rho)
    else:
        sgn = 1.0 if z > 0.0 else (-1.0 if z < 0.0 else 0.0)
        east = -sgn * gm_d2 * sum_east

    horizontal = (rho * radial - z * north) * inv_d
    a_bf = np.empty(3)
    a_bf[0] = horizontal * cos_lon - east * sin_lon
    a_bf[1] = horizontal * sin_lon + east * cos_lon
    a_bf[2] = (z * radial + rho * north) * inv_d
    a_iner = np.empty(3)
    a_iner[0] = E[0, 0] * a_bf[0] + E[1, 0] * a_bf[1] + E[2, 0] * a_bf[2]
    a_iner[1] = E[0, 1] * a_bf[0] + E[1, 1] * a_bf[1] + E[2, 1] * a_bf[2]
    a_iner[2] = E[0, 2] * a_bf[0] + E[1, 2] * a_bf[1] + E[2, 2] * a_bf[2]
    return -V, a_iner, a_bf


def fused_harmonic_U_a(r, E, n_max, m_max, Cnm, Snm, GM, R_ref, include_n0=True):
    """Evaluate the fused harmonic field, with a degree-zero shortcut."""
    r = np.asarray(r, dtype=float)
    n_max = int(n_max)
    m_max = int(m_max)
    if n_max == 0:
        d2 = float(np.dot(r, r))
        if d2 == 0.0:
            raise ValueError("Gravity is undefined at the body center")
        d = math.sqrt(d2)
        scale = float(Cnm[0, 0]) if include_n0 else (float(Cnm[0, 0]) - 1.0)
        U = -scale * GM / d
        a_iner = -scale * GM * r / (d2 * d)
        a_bf = (np.asarray(E, dtype=float) @ a_iner) if E is not None else a_iner.copy()
        return U, a_iner, a_bf
    if E is None:
        raise ValueError("A body-fixed rotation is required above degree zero")
    E = np.ascontiguousarray(E, dtype=float)
    Cnm = np.ascontiguousarray(Cnm, dtype=float)
    Snm = np.ascontiguousarray(Snm, dtype=float)
    return harmonic_U_a_bf(
        np.ascontiguousarray(r, dtype=float), E, n_max, m_max, Cnm, Snm,
        float(GM), float(R_ref), bool(include_n0),
    )
