"""Normalized spherical harmonics adapted from prop/accelharmonic.py."""

from functools import lru_cache
import math
import os

import numpy as np

# Optional acceleration: the fused kernel is used only when numba is installed
# AND the environment variable CISLUNAR_NUMBA_HARMONICS is set to a truthy value.
# It reproduces the NumPy/scalar implementation to ~1e-15 relative per call; the
# default remains the original implementation so results are bit-identical.
try:
    from numba import njit
    _NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):  # pragma: no cover
        def deco(f):
            return f
        return deco if not (args and callable(args[0])) else args[0]

_HAS_NUMBA = _NUMBA_AVAILABLE and os.environ.get("CISLUNAR_NUMBA_HARMONICS", "0").strip().lower() in ("1", "true", "yes", "on")

# Below this degree a scalar Legendre recurrence beats the NumPy loops.
_SCALAR_DEGREE = 20


if _NUMBA_AVAILABLE:
    @njit(cache=True)
    def _accelharmonic_numba(r, E, n_max, m_max, Cnm, Snm, GM, R_ref):
        """Fused register-only spherical harmonics matching accelharmonic() to ~1e-15."""
        x = E[0, 0] * r[0] + E[0, 1] * r[1] + E[0, 2] * r[2]
        y = E[1, 0] * r[0] + E[1, 1] * r[1] + E[1, 2] * r[2]
        z = E[2, 0] * r[0] + E[2, 1] * r[1] + E[2, 2] * r[2]

        rho = math.hypot(x, y)
        d = math.hypot(rho, z)
        inv_d = 1.0 / d
        latgc = math.atan2(z, rho)
        s = math.sin(latgc)
        c = math.cos(latgc)

        lon = math.atan2(y, x) if rho > 0.0 else 0.0
        cos_lon = math.cos(lon)
        sin_lon = math.sin(lon)

        rad_n = np.zeros(n_max + 1)
        nor_n = np.zeros(n_max + 1)
        eas_n = np.zeros(n_max + 1)

        p_mm = 1.0
        dp_mm = 0.0

        for m in range(m_max + 1):
            if m > 0:
                f_diag = math.sqrt(3.0) if m == 1 else math.sqrt((2.0 * m + 1.0) / (2.0 * m))
                dp_mm = -m * s * f_diag * p_mm
                p_mm = f_diag * c * p_mm
            cos_m = math.cos(m * lon)
            sin_m = math.sin(m * lon)

            # n = m
            C_val = Cnm[m, m]
            S_val = Snm[m, m]
            cs = C_val * cos_m + S_val * sin_m
            sc = S_val * cos_m - C_val * sin_m
            rad_n[m] += p_mm * cs
            nor_n[m] += dp_mm * cs
            if rho > 0.0:
                eas_n[m] += m * p_mm * sc
            elif m == 1:
                eas_n[m] += dp_mm * S_val

            if m < n_max:
                f_sub = math.sqrt(2.0 * m + 3.0)
                p_prev2 = p_mm
                dp_prev2 = dp_mm
                p_prev1 = f_sub * s * p_mm
                dp_prev1 = f_sub * (c * p_mm + s * dp_mm)

                n = m + 1
                C_val = Cnm[n, m]
                S_val = Snm[n, m]
                cs = C_val * cos_m + S_val * sin_m
                sc = S_val * cos_m - C_val * sin_m
                rad_n[n] += p_prev1 * cs
                nor_n[n] += dp_prev1 * cs
                if rho > 0.0:
                    eas_n[n] += m * p_prev1 * sc
                elif m == 1:
                    eas_n[n] += dp_prev1 * S_val

                for n in range(m + 2, n_max + 1):
                    a = math.sqrt((2.0 * n + 1.0) / ((n - m) * (n + m)))
                    b = math.sqrt(((n + m - 1.0) * (n - m - 1.0)) / (2.0 * n - 3.0))
                    a1 = a * math.sqrt(2.0 * n - 1.0)
                    ab = a * b
                    p_cur = a1 * s * p_prev1 - ab * p_prev2
                    dp_cur = a1 * (s * dp_prev1 + c * p_prev1) - ab * dp_prev2

                    C_val = Cnm[n, m]
                    S_val = Snm[n, m]
                    cs = C_val * cos_m + S_val * sin_m
                    sc = S_val * cos_m - C_val * sin_m
                    rad_n[n] += p_cur * cs
                    nor_n[n] += dp_cur * cs
                    if rho > 0.0:
                        eas_n[n] += m * p_cur * sc
                    elif m == 1:
                        eas_n[n] += dp_cur * S_val

                    p_prev2 = p_prev1
                    dp_prev2 = dp_prev1
                    p_prev1 = p_cur
                    dp_prev1 = dp_cur

        gm_d2 = GM / (d * d)
        ratio = R_ref / d
        radial = 0.0
        north = 0.0
        east = 0.0
        for n in range(n_max + 1):
            w_n = gm_d2 * (ratio ** n)
            radial -= (w_n * (n + 1)) * rad_n[n]
            north += w_n * nor_n[n]
            east += w_n * eas_n[n]
        if rho > 0.0:
            east *= d / rho
        else:
            sgn_z = 1.0 if z > 0.0 else (-1.0 if z < 0.0 else 0.0)
            east *= -sgn_z

        horizontal = (rho * radial - z * north) * inv_d
        ab0 = horizontal * cos_lon - east * sin_lon
        ab1 = horizontal * sin_lon + east * cos_lon
        ab2 = (z * radial + rho * north) * inv_d

        out = np.empty(3)
        out[0] = E[0, 0] * ab0 + E[1, 0] * ab1 + E[2, 0] * ab2
        out[1] = E[0, 1] * ab0 + E[1, 1] * ab1 + E[2, 1] * ab2
        out[2] = E[0, 2] * ab0 + E[1, 2] * ab1 + E[2, 2] * ab2
        return out


def accelharmonic(r, E, n_max, m_max, Cnm, Snm, GM, R_ref):
    """Inertial gravity in km/s² for a position in km and inertial-to-fixed E."""
    if not 0 <= m_max <= n_max:
        raise ValueError("Harmonic order must be between zero and degree")
    r = np.asarray(r, dtype=float)
    if n_max == 0:
        # Degree-zero normalized harmonics reduce to a point mass C00*GM.
        d2 = float(np.dot(r, r))
        if d2 == 0.0:
            raise ValueError("Gravity is undefined at the body center")
        return -Cnm[0, 0] * GM * r / (d2 * math.sqrt(d2))

    if _HAS_NUMBA:
        if float(np.dot(r, r)) == 0.0:
            raise ValueError("Gravity is undefined at the body center")
        return _accelharmonic_numba(
            r, np.asarray(E, dtype=float), int(n_max), int(m_max),
            Cnm, Snm, float(GM), float(R_ref),
        )

    x, y, z = E @ r
    rho = np.hypot(x, y)
    d = np.hypot(rho, z)
    if d == 0:
        raise ValueError("Gravity is undefined at the body center")
    latgc = np.arctan2(z, rho)
    lon = np.arctan2(y, x) if rho else 0.0
    if n_max <= _SCALAR_DEGREE:
        pnm, dpnm = _legendre_scalar(n_max, m_max, latgc)
    else:
        pnm, dpnm = legendre(n_max, m_max, latgc)

    # Sum the original radial, latitude and longitude derivatives by degree.
    n = np.arange(n_max + 1)
    m = np.arange(m_max + 1)
    cos_m, sin_m = np.cos(m * lon), np.sin(m * lon)
    C = Cnm[:n_max + 1, :m_max + 1]
    S = Snm[:n_max + 1, :m_max + 1]
    terms = C * cos_m + S * sin_m
    weights = (GM / d**2) * (R_ref / d) ** n
    radial = -np.dot(weights * (n + 1), np.sum(pnm * terms, axis=1))
    north = np.dot(weights, np.sum(dpnm * terms, axis=1))
    if rho == 0:
        # At a pole, only m=1 survives in the limit of m*Pnm/cos(latitude).
        east = 0.0
        if m_max:
            east = -np.sign(z) * np.dot(weights, dpnm[:, 1] * S[:, 1])
    else:
        east = np.dot(weights, np.sum(pnm * m * (S * cos_m - C * sin_m), axis=1))
        east *= d / rho

    horizontal = (rho * radial - z * north) / d
    a_bf = np.array([
        horizontal * np.cos(lon) - east * np.sin(lon),
        horizontal * np.sin(lon) + east * np.cos(lon),
        (z * radial + rho * north) / d,
    ])
    return E.T @ a_bf


@lru_cache(maxsize=16)
def _scalar_factors(n, m):
    """Position-independent scalar recurrence coefficients."""
    diag = [0.0] * (m + 1)
    if m:
        diag[1] = math.sqrt(3.0)
        for j in range(2, m + 1):
            diag[j] = math.sqrt((2 * j + 1) / (2 * j))
    sub = [math.sqrt(2 * j + 3) for j in range(min(n, m + 1))]
    rec = []
    for i in range(2, n + 1):
        row = []
        for j in range(min(i - 2, m) + 1):
            a = math.sqrt((2 * i + 1) / ((i - j) * (i + j)))
            b = math.sqrt(((i + j - 1) * (i - j - 1)) / (2 * i - 3))
            row.append((a * math.sqrt(2 * i - 1), a * b))
        rec.append(tuple(row))
    return diag, sub, rec


def _legendre_scalar(n, m, fi):
    """Scalar evaluation of the same normalized recurrence as legendre()."""
    pnm = np.zeros((n + 1, m + 1))
    dpnm = np.zeros_like(pnm)
    s, c = math.sin(fi), math.cos(fi)
    pnm[0, 0] = 1.0
    diag, sub, rec = _scalar_factors(n, m)
    for j in range(1, m + 1):
        f = diag[j]
        pnm[j, j] = f * c * pnm[j - 1, j - 1]
        dpnm[j, j] = -j * s * f * pnm[j - 1, j - 1]
    for j in range(min(n, m + 1)):
        f = sub[j]
        pnm[j + 1, j] = f * s * pnm[j, j]
        dpnm[j + 1, j] = f * (c * pnm[j, j] + s * dpnm[j, j])
    for i, row in enumerate(rec, 2):
        for j, (a, b) in enumerate(row):
            prev = pnm[i - 1, j]
            pnm[i, j] = a * s * prev - b * pnm[i - 2, j]
            dpnm[i, j] = a * (s * dpnm[i - 1, j] + c * prev) - b * dpnm[i - 2, j]
    return pnm, dpnm


@lru_cache(maxsize=8)
def _factors(n, m):
    """Cache the position-independent factors of the normalized recurrence."""
    factors = []
    for i in range(2, n + 1):
        j = np.arange(min(i - 2, m) + 1)
        a = np.sqrt((2 * i + 1) / ((i - j) * (i + j)))
        b = np.sqrt(((i + j - 1) * (i - j - 1)) / (2 * i - 3))
        factors.append((a * np.sqrt(2 * i - 1), a * b))
    return factors


def legendre(n, m, fi):
    """Fully normalized Legendre functions and latitude derivatives, radians."""
    if not 0 <= m <= n:
        raise ValueError("Harmonic order must be between zero and degree")
    pnm = np.zeros((n + 1, m + 1))
    dpnm = np.zeros_like(pnm)
    s, c = np.sin(fi), np.cos(fi)
    pnm[0, 0] = 1.0

    # Diagonal and first subdiagonal.
    j = np.arange(1, m + 1)
    if m:
        factors = np.sqrt((2 * j + 1) / (2 * j))
        factors[0] = np.sqrt(3)
        pnm[j, j] = np.cumprod(factors * c)
        dpnm[j, j] = -j * s * factors * pnm[j - 1, j - 1]
    j = np.arange(min(n, m + 1))
    f = np.sqrt(2 * j + 3)
    pnm[j + 1, j] = f * s * pnm[j, j]
    dpnm[j + 1, j] = f * (c * pnm[j, j] + s * dpnm[j, j])

    # Apply each degree's recurrence across all remaining orders at once.
    for i, (a, b) in enumerate(_factors(n, m), 2):
        k = len(a)
        prev = pnm[i - 1, :k]
        pnm[i, :k] = a * s * prev - b * pnm[i - 2, :k]
        dpnm[i, :k] = (
            a * (s * dpnm[i - 1, :k] + c * prev) - b * dpnm[i - 2, :k]
        )
    return pnm, dpnm
