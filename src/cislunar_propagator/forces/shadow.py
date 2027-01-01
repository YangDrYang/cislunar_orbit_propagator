"""Shadow boundary functions and fixed-state solar radiation pressure.

The native model is the Cartesian binary lunar shadow. The conical model uses
Montenbruck-Gill apparent-disk angles. Boundary functions are zero on each
shadow edge so a terminal event can locate the crossing.
"""

from __future__ import annotations

import math

import numpy as np

R_SUN = 696000.0
R_EARTH = 6378.137
R_MOON = 1737.4


def binary_shadow_margin_km(r_km, r_sun, R_moon):
    """Signed distance to the native binary lunar-shadow boundary, km.

    Negative in shadow, zero on the boundary, positive in sunlight.
    """
    r = float(np.linalg.norm(r_sun))
    rL = float(np.linalg.norm(r_km))
    d = math.sqrt(max(r * r - R_moon * R_moon, 0.0))
    dL = float(np.linalg.norm(r_km - r_sun))
    eta = math.asin(min(1.0, R_moon / r))
    cross_norm = float(np.linalg.norm(np.cross(r_sun, r_km - r_sun)))
    etaL = math.atan2(cross_norm, float(np.dot(r_sun, r_sun - r_km)))
    if dL <= d:
        return (etaL + eta) * r
    return (etaL - eta) * r


def binary_shadowed(r_km, r_sun, R_moon):
    """True when the native Cartesian SRP model is in umbra."""
    return binary_shadow_margin_km(r_km, r_sun, R_moon) < 0.0


def apparent_disk_angles(r_km, r_sun, r_body, R_body, R_sun=R_SUN):
    """Return (a, b, c): solar radius, body radius and separation angles."""
    r_sc_sun = r_sun - r_km
    r_sc_b = r_body - r_km
    d_sun = float(np.linalg.norm(r_sc_sun))
    d_b = float(np.linalg.norm(r_sc_b))
    cos_c = float(np.clip(np.dot(r_sc_sun, r_sc_b) / (d_sun * d_b), -1.0, 1.0))
    return (
        math.asin(min(1.0, R_sun / d_sun)),
        math.asin(min(1.0, R_body / d_b)),
        math.acos(cos_c),
    )


def conical_boundary_values(r_km, r_sun, r_body, R_body):
    """Penumbra and umbra/antumbra edge values; each is zero on its edge."""
    a, b, c = apparent_disk_angles(r_km, r_sun, r_body, R_body)
    penumbra = c - (b + a)
    umbra = c - abs(b - a)
    return penumbra, umbra


def conical_shadow_factor(r_km, r_sun, r_body, R_body, R_sun=R_SUN):
    """Montenbruck-Gill illumination factor in [0, 1] for one occulting body."""
    r_sc_sun = r_sun - r_km
    r_sc_b = r_body - r_km
    d_sun = float(np.linalg.norm(r_sc_sun))
    d_b = float(np.linalg.norm(r_sc_b))
    cos_c = float(np.dot(r_sc_sun, r_sc_b)) / (d_sun * d_b)
    if cos_c <= 0.0 or d_b >= d_sun:
        return 1.0
    a, b, c = apparent_disk_angles(r_km, r_sun, r_body, R_body, R_sun)
    if c >= a + b:
        return 1.0
    if b > a and c <= b - a:
        return 0.0
    if a >= b and c <= a - b:
        return 1.0 - (b / a) ** 2
    x = (c * c + a * a - b * b) / (2.0 * c)
    y = math.sqrt(max(0.0, a * a - x * x))
    arg1 = float(np.clip(x / a, -1.0, 1.0))
    arg2 = float(np.clip((c - x) / b, -1.0, 1.0))
    area = a * a * math.acos(arg1) + b * b * math.acos(arg2) - c * y
    return float(np.clip(1.0 - area / (math.pi * a * a), 0.0, 1.0))


def srp_acceleration_fixed(r, r_sun, srp, const, shadowed=False, illumination=None):
    """Cannonball SRP with a caller-supplied shadow state.

    ``shadowed`` is the native binary state. ``illumination`` overrides it with
    a continuous conical factor when that model is selected.
    """
    u = r_sun - r
    dL = float(np.linalg.norm(u))
    if dL == 0.0:
        dL = 1e-10
    u = u / dL
    if illumination is None:
        nu = 0.0 if shadowed else 1.0
    else:
        nu = float(illumination)
    if nu == 0.0:
        return np.zeros(3)
    c = float(const["c"]) * 1e3
    Ls = float(const["Ls"])
    P = Ls / (4.0 * math.pi * c * dL * dL * 1e6)
    A = float(srp["A"])
    m = float(srp["m"])
    CR = float(srp["CR"])
    return -(nu * P * A * CR * 1e-3 / m) * u
