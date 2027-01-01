"""Spherical-harmonic potential energy U, acceleration, and exact ∂U/∂t.

The acceleration matches ``accelharmonic`` so M-GEqOE and the Cartesian
propagator share the same gravity field. Lunar harmonics exclude the central
point-mass term, which stays in the Keplerian core. Earth harmonics include
the direct field and the indirect Moon term.
"""

from __future__ import annotations

import math

import numpy as np
import spiceypy as spice

from .accelharmonic import _SCALAR_DEGREE, _legendre_scalar, accelharmonic, legendre
from .ephem import body_position


def harmonic_potential_and_accel(
    r, E, n_max, m_max, Cnm, Snm, GM, R_ref, include_n0=True,
):
    """Return (U, a_inertial, a_body_fixed) for normalized spherical harmonics.

    U = -V when ``include_n0`` is true. When it is false, the degree-0 row is
    reduced by 1 so U and a represent the non-spherical perturbation plus any
    (C00 - 1) residual.
    """
    r = np.asarray(r, dtype=float)
    if n_max == 0:
        d2 = float(np.dot(r, r))
        if d2 == 0.0:
            raise ValueError("Gravity is undefined at the body center")
        d = math.sqrt(d2)
        c00 = float(Cnm[0, 0])
        scale = c00 if include_n0 else (c00 - 1.0)
        U = -scale * GM / d
        a_iner = -scale * GM * r / (d2 * d)
        a_bf = (E @ a_iner) if E is not None else a_iner.copy()
        return U, a_iner, a_bf

    x, y, z = E @ r
    rho = math.hypot(x, y)
    d = math.hypot(rho, z)
    if d == 0.0:
        raise ValueError("Gravity is undefined at the body center")
    latgc = math.atan2(z, rho)
    lon = math.atan2(y, x) if rho else 0.0
    if n_max <= _SCALAR_DEGREE:
        pnm, dpnm = _legendre_scalar(n_max, m_max, latgc)
    else:
        pnm, dpnm = legendre(n_max, m_max, latgc)

    n = np.arange(n_max + 1)
    m = np.arange(m_max + 1)
    cos_m, sin_m = np.cos(m * lon), np.sin(m * lon)
    C = Cnm[: n_max + 1, : m_max + 1]
    S = Snm[: n_max + 1, : m_max + 1]
    terms = C * cos_m + S * sin_m
    row_pnm = np.sum(pnm * terms, axis=1)
    row_dpnm = np.sum(dpnm * terms, axis=1)
    if not include_n0:
        row_pnm = row_pnm.copy()
        row_pnm[0] -= 1.0

    r_pow = (R_ref / d) ** n
    weights_v = (GM / d) * r_pow
    weights_a = weights_v / d
    V = float(np.dot(weights_v, row_pnm))
    radial = -float(np.dot(weights_a * (n + 1), row_pnm))
    north = float(np.dot(weights_a, row_dpnm))
    if rho == 0.0:
        east = 0.0
        if m_max:
            east = -math.copysign(1.0, z) * float(np.dot(weights_a, dpnm[:, 1] * S[:, 1]))
    else:
        east = float(np.dot(weights_a, np.sum(pnm * m * (S * cos_m - C * sin_m), axis=1)))
        east *= d / rho

    cos_lon = math.cos(lon)
    sin_lon = math.sin(lon)
    horizontal = (rho * radial - z * north) / d
    a_bf = np.array([
        horizontal * cos_lon - east * sin_lon,
        horizontal * sin_lon + east * cos_lon,
        (z * radial + rho * north) / d,
    ])
    return -V, E.T @ a_bf, a_bf


def _rotation_and_rate(from_frame, to_frame, et):
    """Inertial-to-fixed rotation and its time derivative from SPICE sxform."""
    transform = spice.sxform(to_frame, from_frame, et)
    return transform[:3, :3], transform[3:, :3]


def lunar_harmonics_U_a_dUdt(r, et, model):
    """Moon perturbing potential, acceleration and ∂U/∂t, excluding −GM/r."""
    harm = model["prop"]["harmonics"]
    n_max, m_max = int(harm["degree"]), int(harm["order"])
    moon = model["centralPlanet"]
    r = np.asarray(r, dtype=float)
    if n_max == 0 and m_max == 0:
        U, a, _ = harmonic_potential_and_accel(
            r, None, 0, 0, harm["Cnm"], harm["Snm"], moon["GM"], moon["RE"],
            include_n0=False,
        )
        return U, a, 0.0

    frame = model["frame"]
    E, E_dot = _rotation_and_rate(frame["from"], frame["to"], et)
    U, a_U, a_bf = harmonic_potential_and_accel(
        r, E, n_max, m_max, harm["Cnm"], harm["Snm"], moon["GM"], moon["RE"],
        include_n0=False,
    )
    # Keep the compiled Cartesian kernel on the acceleration path when enabled.
    a_full = accelharmonic(
        r, E, n_max, m_max, harm["Cnm"], harm["Snm"], moon["GM"], moon["RE"],
    )
    d2 = float(np.dot(r, r))
    a_pm = -moon["GM"] * r / (d2 * math.sqrt(d2))
    a = a_full - a_pm
    dU_dt = -float(np.dot(a_bf, E_dot @ r))
    return U, a, dU_dt


def earth_harmonics_U_a_dUdt(r, et, model, r_E=None, v_E=None):
    """Earth disturbing potential, differential acceleration and ∂U/∂t."""
    earth = model["Earth"]
    GM_E = float(earth["GM"])
    if GM_E == 0.0:
        return 0.0, np.zeros(3), 0.0

    frame = model["frame"]
    if r_E is None or v_E is None:
        state_E = spice.spkezr("EARTH", et, frame["to"], "NONE", "MOON")[0]
        r_E = np.asarray(state_E[:3], dtype=float)
        v_E = np.asarray(state_E[3:6], dtype=float)
    else:
        r_E = np.asarray(r_E, dtype=float)
        v_E = np.asarray(v_E, dtype=float)

    harm = model["prop"]["harmonics"]
    n_e, m_e = int(harm["degreeE"]), int(harm["orderE"])
    R_E = float(earth["RE"])
    ECnm, ESnm = harm["ECnm"], harm["ESnm"]
    r = np.asarray(r, dtype=float)
    d_vec = r - r_E

    if n_e == 0 and m_e == 0:
        U_dir, a_dir, _ = harmonic_potential_and_accel(
            d_vec, None, 0, 0, ECnm, ESnm, GM_E, R_E, include_n0=True,
        )
        _, a_ind, _ = harmonic_potential_and_accel(
            -r_E, None, 0, 0, ECnm, ESnm, GM_E, R_E, include_n0=True,
        )
        rE2 = float(np.dot(r_E, r_E))
        rE = math.sqrt(rE2)
        c00 = float(ECnm[0, 0])
        a_ind_dot = c00 * GM_E * (
            v_E / (rE2 * rE) - 3.0 * float(np.dot(r_E, v_E)) * r_E / (rE2 * rE2 * rE)
        )
        U_E = U_dir + float(np.dot(r, a_ind))
        a_E = a_dir - a_ind
        dU_dt = float(np.dot(a_dir, v_E)) + float(np.dot(r, a_ind_dot))
        return U_E, a_E, dU_dt

    E, E_dot = _rotation_and_rate(frame["fromE"], frame["to"], et)
    U_dir, _, a_dir_bf = harmonic_potential_and_accel(
        d_vec, E, n_e, m_e, ECnm, ESnm, GM_E, R_E, include_n0=True,
    )
    a_dir = accelharmonic(d_vec, E, n_e, m_e, ECnm, ESnm, GM_E, R_E)
    a_ind = accelharmonic(-r_E, E, n_e, m_e, ECnm, ESnm, GM_E, R_E)

    rE2 = float(np.dot(r_E, r_E))
    rE = math.sqrt(rE2)
    c00 = float(ECnm[0, 0])
    a_ind_pm_dot = c00 * GM_E * (
        v_E / (rE2 * rE) - 3.0 * float(np.dot(r_E, v_E)) * r_E / (rE2 * rE2 * rE)
    )
    dt_fd = 1e-2
    _, a_ind_h_p, _ = harmonic_potential_and_accel(
        -(r_E + dt_fd * v_E), E + dt_fd * E_dot, n_e, m_e, ECnm, ESnm, GM_E, R_E,
        include_n0=False,
    )
    _, a_ind_h_m, _ = harmonic_potential_and_accel(
        -(r_E - dt_fd * v_E), E - dt_fd * E_dot, n_e, m_e, ECnm, ESnm, GM_E, R_E,
        include_n0=False,
    )
    a_ind_dot = a_ind_pm_dot + (a_ind_h_p - a_ind_h_m) / (2.0 * dt_fd)

    U_E = U_dir + float(np.dot(r, a_ind))
    a_E = a_dir - a_ind
    dU_dir_dt = float(np.dot(a_dir, v_E)) - float(np.dot(a_dir_bf, E_dot @ d_vec))
    dU_dt = dU_dir_dt + float(np.dot(r, a_ind_dot))
    return U_E, a_E, dU_dt


def sun_potential_battin_U_a_dUdt(r, r_S, v_S, GM_S):
    """Battin gauge-shifted solar disturbing potential and its derivatives."""
    r = np.asarray(r, dtype=float)
    r_S = np.asarray(r_S, dtype=float)
    v_S = np.asarray(v_S, dtype=float)
    d = r - r_S
    d2 = float(np.dot(d, d))
    d_norm = math.sqrt(d2)
    rS2 = float(np.dot(r_S, r_S))
    rS = math.sqrt(rS2)
    rS3 = rS2 * rS
    r_dot_rS = float(np.dot(r, r_S))
    q = (float(np.dot(r, r)) - 2.0 * r_dot_rS) / rS2
    sqrt1q = math.sqrt(1.0 + q)
    inv_diff = -q / (rS * sqrt1q * (1.0 + sqrt1q))
    U_S = -GM_S * (inv_diff - r_dot_rS / rS3)
    a_S = -GM_S * (d / (d2 * d_norm) + r_S / rS3)
    rS_dot_vS = float(np.dot(r_S, v_S))
    d_dot_vS = float(np.dot(d, v_S))
    inv3_diff = inv_diff * (1.0 / d2 + 1.0 / (d_norm * rS) + 1.0 / rS2)
    dU_S_dt = GM_S * (-d_dot_vS * inv3_diff - 3.0 * r_dot_rS * rS_dot_vS / (rS3 * rS2))
    return U_S, a_S, dU_S_dt


def total_potential_U_a_dUdt(r, et, model, U_offset, sun_in_U=False):
    """Total M-GEqOE potential U, conservative acceleration, and ∂U/∂t."""
    U_M, a_M, dUM_dt = lunar_harmonics_U_a_dUdt(r, et, model)
    U_E, a_E, dUE_dt = earth_harmonics_U_a_dUdt(r, et, model)
    U = U_M + U_E + float(U_offset)
    a_U = a_M + a_E
    dU_dt = dUM_dt + dUE_dt

    if sun_in_U:
        GM_S = float(model["pointMasses"]["GM"][0])
        if GM_S != 0.0:
            state_S = spice.spkezr(
                "SUN", et, model["frame"]["integr"], "NONE", "MOON"
            )[0]
            U_S, a_S, dUS_dt = sun_potential_battin_U_a_dUdt(
                r, state_S[:3], state_S[3:6], GM_S
            )
            U += U_S
            a_U = a_U + a_S
            dU_dt += dUS_dt
    return U, a_U, dU_dt


def cartesian_harmonic_acceleration(r, et, model):
    """Cartesian lunar + differential Earth harmonic acceleration."""
    frame = model["frame"]
    moon, earth = model["centralPlanet"], model["Earth"]
    harmonics = model["prop"]["harmonics"]
    degree, order = harmonics["degree"], harmonics["order"]
    rotation = None
    if degree or order:
        rotation = spice.pxform(frame["from"], frame["to"], et).T
    acc = accelharmonic(
        r, rotation, degree, order,
        harmonics["Cnm"], harmonics["Snm"], moon["GM"], moon["RE"],
    )
    if earth["GM"]:
        degree_e, order_e = harmonics["degreeE"], harmonics["orderE"]
        rotation = None
        if degree_e or order_e:
            rotation = spice.pxform(frame["fromE"], frame["to"], et).T
        earth_pos = body_position("EARTH", et, frame["to"], "MOON")
        args = (
            rotation, degree_e, order_e,
            harmonics["ECnm"], harmonics["ESnm"], earth["GM"], earth["RE"],
        )
        acc = acc + accelharmonic(r - earth_pos, *args) - accelharmonic(-earth_pos, *args)
    return acc
