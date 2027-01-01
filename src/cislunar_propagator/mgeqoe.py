"""Modified Generalized Equinoctial Orbital Elements (M-GEqOE).

Cartesian ↔ element maps and the variational equations follow Gupta & DeMars
(arXiv:2603.20110), with the two preprint corrections used by the companion
note: the transverse basis vector is e_f rather than e_h, and the third-body
potential energy is U = −U_P + U_offset.
"""

from __future__ import annotations

import math

import numpy as np

from .forces.accelalb import accelalb
from .forces.accelpntmasses import accelpntmasses
from .forces.accelrel import accelrel
from .forces.accelsrp import accelsrp
from .forces.ephem import evaluation_cache
from .forces.potential import total_potential_U_a_dUdt


def equinoctial_frame(q1, q2):
    """Equinoctial orthonormal basis {e_X, e_Y, e_Z} from q1, q2."""
    denom = 1.0 + q1 * q1 + q2 * q2
    e_X = np.array([1.0 - q1 * q1 + q2 * q2, 2.0 * q1 * q2, -2.0 * q1]) / denom
    e_Y = np.array([2.0 * q1 * q2, 1.0 + q1 * q1 - q2 * q2, 2.0 * q2]) / denom
    e_Z = np.array([2.0 * q1, -2.0 * q2, 1.0 - q1 * q1 - q2 * q2]) / denom
    return e_X, e_Y, e_Z


def cart_to_mgeqoe(r, v, mu_C, U):
    """Map a Cartesian state to [p_tilde, p1, p2, q1, q2, L]."""
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    r_norm = float(np.linalg.norm(r))
    h_vec = np.cross(r, v)
    h = float(np.linalg.norm(h_vec))
    if r_norm == 0.0 or h == 0.0:
        raise ValueError("M-GEqOE is undefined for a zero radius or angular momentum")

    e_r = r / r_norm
    e_h = h_vec / h
    e_f = np.cross(e_h, e_r)
    r_dot = float(np.dot(v, e_r))
    U_eff = (h * h) / (2.0 * r_norm * r_norm) + float(U)
    if U_eff <= 0.0:
        raise ValueError(
            f"Effective potential U_eff = {U_eff:.6e} <= 0; increase U_offset."
        )

    h_tilde = math.sqrt(2.0 * r_norm * r_norm * U_eff)
    p_tilde = (h_tilde * h_tilde) / mu_C
    v_tilde = r_dot * e_r + (h_tilde / r_norm) * e_f
    e_tilde = (np.cross(v_tilde, np.cross(r, v_tilde)) / mu_C) - e_r

    denom = 1.0 + e_h[2]
    if denom == 0.0:
        raise ValueError("M-GEqOE is singular for a retrograde equatorial orbit")
    q1 = e_h[0] / denom
    q2 = -e_h[1] / denom
    e_X, e_Y, _ = equinoctial_frame(q1, q2)
    p1 = float(np.dot(e_tilde, e_Y))
    p2 = float(np.dot(e_tilde, e_X))
    X = float(np.dot(r, e_X))
    Y = float(np.dot(r, e_Y))
    L = float(np.arctan2(Y, X))
    return np.array([p_tilde, p1, p2, q1, q2, L])


def mgeqoe_to_cart(x_M, mu_C, U_fn):
    """Map M-GEqOE elements back to Cartesian (r, v)."""
    p_tilde, p1, p2, q1, q2, L = np.asarray(x_M, dtype=float)
    h_tilde = math.sqrt(p_tilde * mu_C)
    cosL = math.cos(L)
    sinL = math.sin(L)
    denom = 1.0 + p1 * sinL + p2 * cosL
    if denom == 0.0:
        raise ValueError("M-GEqOE radius is undefined")
    r_norm = p_tilde / denom
    X = r_norm * cosL
    Y = r_norm * sinL
    e_X, e_Y, _ = equinoctial_frame(q1, q2)
    r_vec = X * e_X + Y * e_Y
    U = float(U_fn(r_vec))
    h_sq = h_tilde * h_tilde - 2.0 * r_norm * r_norm * U
    if h_sq <= 0.0:
        raise ValueError(f"Physical h^2 = {h_sq:.6e} <= 0 during M-GEqOE → Cartesian")
    h = math.sqrt(h_sq)
    r_dot = (mu_C / h_tilde) * (p2 * sinL - p1 * cosL)
    X_dot = (r_dot * X) / r_norm - (h * Y) / (r_norm * r_norm)
    Y_dot = (r_dot * Y) / r_norm + (h * X) / (r_norm * r_norm)
    v_vec = X_dot * e_X + Y_dot * e_Y
    return r_vec, v_vec


def required_U_offset(r, v, U_raw, mu_C):
    """Offset that makes U_eff positive at one Cartesian state (Eqs. 45–46)."""
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    r_norm = float(np.linalg.norm(r))
    h = float(np.linalg.norm(np.cross(r, v)))
    r_dot = float(np.dot(v, r)) / r_norm
    return (
        -float(U_raw)
        - (h * h) / (2.0 * r_norm * r_norm)
        - 0.25 * r_dot * r_dot
        + mu_C / (2.0 * r_norm)
    )


def nonpotential_acceleration(t, r, v, model, sun_in_U=False):
    """External acceleration P: Sun (default), Jupiter, GR, SRP and albedo."""
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    P = np.zeros(3)
    bodies = model["pointMasses"]
    names = list(bodies["stringName"])
    gms = list(bodies["GM"])
    if sun_in_U and names:
        names, gms = names[1:], gms[1:]
    if names and any(g != 0.0 for g in gms):
        P = P + accelpntmasses(
            r, names, gms, t, model["frame"]["integr"],
            model["centralPlanet"]["stringName"], model,
        )
    if model["sat"]["rel"]:
        P = P + accelrel(
            r, v, model["centralPlanet"]["GM"], model["sat"]["rel"], model["const"]["c"]
        )
    state = np.concatenate((r, v))
    srp = model["sat"]["srp"]
    if srp["stochastic"]:
        raise ValueError(
            "M-GEqOE propagation does not support stochastic SRP. "
            "Disable sat['srp']['stochastic'] or use the Cartesian propagator."
        )
    args = (t, model["frame"]["integr"], model["centralPlanet"]["stringName"], model)
    if srp["CR"]:
        P = P + accelsrp(state, srp, model["const"], "SUN", *args)
    if model["sat"]["alb"]["enabled"]:
        P = P + accelalb(state, model["sat"], model["const"], "EARTH", *args)
    return P


def mgeqoe_rhs(t, x_M, model, U_offset, sun_in_U=False, illumination=None):
    """Dimensional M-GEqOE time derivatives at ET t.

    ``illumination`` is the fixed SRP shadow factor for the current segment.
    When it is omitted, the native binary geometry is sampled at this epoch.
    """
    from .forces.shadow import binary_shadowed
    from .mgeqoe_kernel import evaluate_kernel_rhs, spice_epoch_data

    if illumination is None:
        if model["sat"]["srp"]["CR"]:
            epoch = spice_epoch_data(t, model)
            r = position_from_mgeqoe(x_M)
            illumination = 0.0 if binary_shadowed(
                r, epoch["r_sun"], model["centralPlanet"]["RE"]
            ) else 1.0
        else:
            epoch = None
            illumination = 1.0
    else:
        epoch = None
    rates, h, c_val, _r, _data = evaluate_kernel_rhs(
        t, x_M, model, U_offset, sun_in_U, float(illumination), epoch=epoch
    )
    if c_val <= 0.0:
        raise ValueError(
            f"h_tilde^2 - 2 r^2 U = {c_val:.3e} <= 0; increase U_offset."
        )
    if h < 2.0e3:
        raise ValueError(
            "M-GEqOE is ill-conditioned because the Moon-centered angular "
            f"momentum h = {h:.3e} km^2/s is too small. This Moon-centered "
            "element set is a poor fit for arcs that become nearly radial "
            "about the Moon, such as parts of a distant retrograde orbit."
        )
    return rates


def position_from_mgeqoe(x_M):
    """Moon-centered J2000 position reconstructed from M-GEqOE elements."""
    p_tilde, p1, p2, q1, q2, L = np.asarray(x_M, dtype=float)
    cosL = math.cos(L)
    sinL = math.sin(L)
    r_norm = p_tilde / (1.0 + p1 * sinL + p2 * cosL)
    e_X, e_Y, _ = equinoctial_frame(q1, q2)
    return (r_norm * cosL) * e_X + (r_norm * sinL) * e_Y
