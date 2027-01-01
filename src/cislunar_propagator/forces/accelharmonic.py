"""Normalized spherical harmonics adapted from prop/accelharmonic.py."""

from functools import lru_cache
import math

import numpy as np

# Below this degree a scalar Legendre recurrence beats the NumPy loops.
_SCALAR_DEGREE = 20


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
