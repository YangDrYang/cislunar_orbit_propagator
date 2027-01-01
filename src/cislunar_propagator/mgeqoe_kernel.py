"""Compiled M-GEqOE right-hand side.

SPICE supplies exact rotations, rotation rates and body states. One kernel call
then converts the elements, evaluates both harmonic fields and dU/dt, adds the
remaining forces and returns the element rates. General relativity is omitted.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import spiceypy as spice

from .forces.accelalb import accelalb
from .forces.harmonic_fused import fused_harmonic_U_a, harmonic_U_a_bf
from .forces.potential import sun_potential_battin_U_a_dUdt

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def deco(fn):
            return fn
        return deco if not (args and callable(args[0])) else args[0]


_GR_WARNED = False


def warn_if_relativity(model):
    """Warn once and ignore relativity. M-GEqOE does not model GR."""
    global _GR_WARNED
    if model["sat"].get("rel") and not _GR_WARNED:
        warnings.warn(
            "M-GEqOE ignores general relativity; sat['rel'] is treated as zero.",
            RuntimeWarning,
            stacklevel=2,
        )
        _GR_WARNED = True


@njit(cache=True)
def _harmonic(r, E, n_max, m_max, Cnm, Snm, GM, R_ref, include_n0):
    if n_max == 0:
        d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
        d = math.sqrt(d2)
        scale = Cnm[0, 0] if include_n0 else (Cnm[0, 0] - 1.0)
        U = -scale * GM / d
        a = np.empty(3)
        a[0] = -scale * GM * r[0] / (d2 * d)
        a[1] = -scale * GM * r[1] / (d2 * d)
        a[2] = -scale * GM * r[2] / (d2 * d)
        a_bf = np.empty(3)
        a_bf[0] = E[0, 0] * a[0] + E[0, 1] * a[1] + E[0, 2] * a[2]
        a_bf[1] = E[1, 0] * a[0] + E[1, 1] * a[1] + E[1, 2] * a[2]
        a_bf[2] = E[2, 0] * a[0] + E[2, 1] * a[1] + E[2, 2] * a[2]
        return U, a, a_bf
    return harmonic_U_a_bf(r, E, n_max, m_max, Cnm, Snm, GM, R_ref, include_n0)


@njit(cache=True)
def _third_body(r, r_b, GM):
    dx = r[0] - r_b[0]
    dy = r[1] - r_b[1]
    dz = r[2] - r_b[2]
    d2 = dx * dx + dy * dy + dz * dz
    d = math.sqrt(d2)
    rb2 = r_b[0] * r_b[0] + r_b[1] * r_b[1] + r_b[2] * r_b[2]
    rb = math.sqrt(rb2)
    out = np.empty(3)
    out[0] = -GM * (dx / (d2 * d) + r_b[0] / (rb2 * rb))
    out[1] = -GM * (dy / (d2 * d) + r_b[1] / (rb2 * rb))
    out[2] = -GM * (dz / (d2 * d) + r_b[2] / (rb2 * rb))
    return out


@njit(cache=True)
def _srp_fixed(r, r_sun, A, mass, CR, c_km, Ls, illumination):
    ux = r_sun[0] - r[0]
    uy = r_sun[1] - r[1]
    uz = r_sun[2] - r[2]
    dL = math.sqrt(ux * ux + uy * uy + uz * uz)
    out = np.zeros(3)
    if illumination == 0.0 or dL == 0.0:
        return out
    P = Ls / (4.0 * math.pi * (c_km * 1e3) * dL * dL * 1e6)
    scale = -(illumination * P * A * CR * 1e-3 / mass) / dL
    out[0] = scale * ux
    out[1] = scale * uy
    out[2] = scale * uz
    return out


@njit(cache=True)
def _battin(r, r_S, v_S, GM_S):
    dx = r[0] - r_S[0]
    dy = r[1] - r_S[1]
    dz = r[2] - r_S[2]
    d2 = dx * dx + dy * dy + dz * dz
    d = math.sqrt(d2)
    rS2 = r_S[0] * r_S[0] + r_S[1] * r_S[1] + r_S[2] * r_S[2]
    rS = math.sqrt(rS2)
    rS3 = rS2 * rS
    r_dot_rS = r[0] * r_S[0] + r[1] * r_S[1] + r[2] * r_S[2]
    q = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] - 2.0 * r_dot_rS) / rS2
    sqrt1q = math.sqrt(1.0 + q)
    inv_diff = -q / (rS * sqrt1q * (1.0 + sqrt1q))
    U = -GM_S * (inv_diff - r_dot_rS / rS3)
    a = np.empty(3)
    a[0] = -GM_S * (dx / (d2 * d) + r_S[0] / rS3)
    a[1] = -GM_S * (dy / (d2 * d) + r_S[1] / rS3)
    a[2] = -GM_S * (dz / (d2 * d) + r_S[2] / rS3)
    rS_dot_vS = r_S[0] * v_S[0] + r_S[1] * v_S[1] + r_S[2] * v_S[2]
    d_dot_vS = dx * v_S[0] + dy * v_S[1] + dz * v_S[2]
    inv3_diff = inv_diff * (1.0 / d2 + 1.0 / (d * rS) + 1.0 / rS2)
    dU = GM_S * (-d_dot_vS * inv3_diff - 3.0 * r_dot_rS * rS_dot_vS / (rS3 * rS2))
    return U, a, dU


@njit(cache=True)
def mgeqoe_rhs_kernel(
    x_M, mu, U_offset,
    E_M, E_M_dot, Cnm, Snm, n_M, m_M, GM_M, R_M,
    E_E, E_E_dot, ECnm, ESnm, n_E, m_E, GM_E, R_E,
    r_E, v_E, a_ind, a_ind_dot,
    r_sun, v_sun, GM_S, sun_in_U,
    r_jup, GM_J,
    srp_on, illumination, A, mass, CR, c_km, Ls,
    alb_acc,
):
    """Return (rates[6], h, c_val, r[3])."""
    p_tilde = x_M[0]
    p1 = x_M[1]
    p2 = x_M[2]
    q1 = x_M[3]
    q2 = x_M[4]
    L = x_M[5]
    h_tilde = math.sqrt(p_tilde * mu)
    cosL = math.cos(L)
    sinL = math.sin(L)
    r_norm = p_tilde / (1.0 + p1 * sinL + p2 * cosL)
    X = r_norm * cosL
    Y = r_norm * sinL
    q_fac = 1.0 + q1 * q1 + q2 * q2
    inv_q = 1.0 / q_fac
    eX0 = (1.0 - q1 * q1 + q2 * q2) * inv_q
    eX1 = (2.0 * q1 * q2) * inv_q
    eX2 = (-2.0 * q1) * inv_q
    eY0 = (2.0 * q1 * q2) * inv_q
    eY1 = (1.0 + q1 * q1 - q2 * q2) * inv_q
    eY2 = (2.0 * q2) * inv_q
    eh0 = 2.0 * q1 * inv_q
    eh1 = -2.0 * q2 * inv_q
    eh2 = (1.0 - q1 * q1 - q2 * q2) * inv_q
    er0 = cosL * eX0 + sinL * eY0
    er1 = cosL * eX1 + sinL * eY1
    er2 = cosL * eX2 + sinL * eY2
    ef0 = -sinL * eX0 + cosL * eY0
    ef1 = -sinL * eX1 + cosL * eY1
    ef2 = -sinL * eX2 + cosL * eY2
    r = np.empty(3)
    r[0] = X * eX0 + Y * eY0
    r[1] = X * eX1 + Y * eY1
    r[2] = X * eX2 + Y * eY2

    U_M, a_M, a_M_bf = _harmonic(r, E_M, n_M, m_M, Cnm, Snm, GM_M, R_M, False)
    erx = E_M_dot[0, 0] * r[0] + E_M_dot[0, 1] * r[1] + E_M_dot[0, 2] * r[2]
    ery = E_M_dot[1, 0] * r[0] + E_M_dot[1, 1] * r[1] + E_M_dot[1, 2] * r[2]
    erz = E_M_dot[2, 0] * r[0] + E_M_dot[2, 1] * r[1] + E_M_dot[2, 2] * r[2]
    dUM = -(a_M_bf[0] * erx + a_M_bf[1] * ery + a_M_bf[2] * erz)

    dvec = np.empty(3)
    dvec[0] = r[0] - r_E[0]
    dvec[1] = r[1] - r_E[1]
    dvec[2] = r[2] - r_E[2]
    if GM_E == 0.0:
        U_E = 0.0
        a_E = np.zeros(3)
        dUE = 0.0
    else:
        U_dir, a_dir, a_dir_bf = _harmonic(
            dvec, E_E, n_E, m_E, ECnm, ESnm, GM_E, R_E, True
        )
        U_E = U_dir + r[0] * a_ind[0] + r[1] * a_ind[1] + r[2] * a_ind[2]
        a_E = np.empty(3)
        a_E[0] = a_dir[0] - a_ind[0]
        a_E[1] = a_dir[1] - a_ind[1]
        a_E[2] = a_dir[2] - a_ind[2]
        edx = E_E_dot[0, 0] * dvec[0] + E_E_dot[0, 1] * dvec[1] + E_E_dot[0, 2] * dvec[2]
        edy = E_E_dot[1, 0] * dvec[0] + E_E_dot[1, 1] * dvec[1] + E_E_dot[1, 2] * dvec[2]
        edz = E_E_dot[2, 0] * dvec[0] + E_E_dot[2, 1] * dvec[1] + E_E_dot[2, 2] * dvec[2]
        dUE = (
            a_dir[0] * v_E[0] + a_dir[1] * v_E[1] + a_dir[2] * v_E[2]
            - (a_dir_bf[0] * edx + a_dir_bf[1] * edy + a_dir_bf[2] * edz)
            + r[0] * a_ind_dot[0] + r[1] * a_ind_dot[1] + r[2] * a_ind_dot[2]
        )

    U = U_M + U_E + U_offset
    aU0 = a_M[0] + a_E[0]
    aU1 = a_M[1] + a_E[1]
    aU2 = a_M[2] + a_E[2]
    dU_dt = dUM + dUE

    if sun_in_U and GM_S != 0.0:
        U_S, a_S, dUS = _battin(r, r_sun, v_sun, GM_S)
        U += U_S
        aU0 += a_S[0]
        aU1 += a_S[1]
        aU2 += a_S[2]
        dU_dt += dUS

    c_val = h_tilde * h_tilde - 2.0 * r_norm * r_norm * U
    h = math.sqrt(c_val) if c_val > 0.0 else 0.0
    r_dot = (mu / h_tilde) * (p2 * sinL - p1 * cosL)

    P0 = 0.0
    P1 = 0.0
    P2 = 0.0
    if (not sun_in_U) and GM_S != 0.0:
        aS = _third_body(r, r_sun, GM_S)
        P0 += aS[0]
        P1 += aS[1]
        P2 += aS[2]
    if GM_J != 0.0:
        aJ = _third_body(r, r_jup, GM_J)
        P0 += aJ[0]
        P1 += aJ[1]
        P2 += aJ[2]
    if srp_on:
        aR = _srp_fixed(r, r_sun, A, mass, CR, c_km, Ls, illumination)
        P0 += aR[0]
        P1 += aR[1]
        P2 += aR[2]
    P0 += alb_acc[0]
    P1 += alb_acc[1]
    P2 += alb_acc[2]

    F0 = aU0 + P0
    F1 = aU1 + P1
    F2 = aU2 + P2
    F_r = F0 * er0 + F1 * er1 + F2 * er2
    F_h = F0 * eh0 + F1 * eh1 + F2 * eh2
    P_r = P0 * er0 + P1 * er1 + P2 * er2
    P_f = P0 * ef0 + P1 * ef1 + P2 * ef2

    inv_h = 1.0 / h if h > 0.0 else 0.0
    inv_r2 = 1.0 / (r_norm * r_norm)
    w_X = F_h * (r_norm * inv_h) * cosL
    w_Y = F_h * (r_norm * inv_h) * sinL
    w_h = (F_h * inv_h) * (q1 * X - q2 * Y)
    E_dot = dU_dt + r_dot * P_r + (h / r_norm) * P_f
    inv_a_tilde = (1.0 - p1 * p1 - p2 * p2) / p_tilde
    term_U = 2.0 * U - r_norm * F_r
    inv_ht = 1.0 / h_tilde
    inv_ht2 = inv_ht * inv_ht
    hh_r2 = (h - h_tilde) * inv_r2

    rates = np.empty(6)
    rates[0] = (2.0 / mu) * (r_norm * r_norm * E_dot + r_norm * r_dot * term_U)
    rates[1] = (
        p2 * (hh_r2 - w_h)
        + inv_ht * (X * inv_a_tilde + 2.0 * p2) * term_U
        + inv_ht2 * (Y * (r_norm + p_tilde) + r_norm * r_norm * p1) * E_dot
    )
    rates[2] = (
        p1 * (w_h - hh_r2)
        - inv_ht * (Y * inv_a_tilde + 2.0 * p1) * term_U
        + inv_ht2 * (X * (r_norm + p_tilde) + r_norm * r_norm * p2) * E_dot
    )
    rates[3] = 0.5 * w_Y * q_fac
    rates[4] = 0.5 * w_X * q_fac
    rates[5] = (h * inv_r2) - w_h
    return rates, h, c_val, r


def _sxform_E(from_frame, to_frame, et):
    transform = spice.sxform(to_frame, from_frame, et)
    return (
        np.ascontiguousarray(transform[:3, :3], dtype=float),
        np.ascontiguousarray(transform[3:, :3], dtype=float),
    )


def _earth_indirect(et, model, r_E, v_E, E, E_dot):
    harm = model["prop"]["harmonics"]
    n_e, m_e = int(harm["degreeE"]), int(harm["orderE"])
    GM_E = float(model["Earth"]["GM"])
    R_E = float(model["Earth"]["RE"])
    _, a_ind, _ = fused_harmonic_U_a(
        -r_E, E, n_e, m_e, harm["ECnm"], harm["ESnm"], GM_E, R_E, True
    )
    rE2 = float(np.dot(r_E, r_E))
    rE = math.sqrt(rE2)
    c00 = float(harm["ECnm"][0, 0])
    a_pm_dot = c00 * GM_E * (
        v_E / (rE2 * rE) - 3.0 * float(np.dot(r_E, v_E)) * r_E / (rE2 * rE2 * rE)
    )
    if n_e == 0:
        return a_ind, a_pm_dot
    dt = 1e-2
    _, a_p, _ = fused_harmonic_U_a(
        -(r_E + dt * v_E), E + dt * E_dot, n_e, m_e,
        harm["ECnm"], harm["ESnm"], GM_E, R_E, False,
    )
    _, a_m, _ = fused_harmonic_U_a(
        -(r_E - dt * v_E), E - dt * E_dot, n_e, m_e,
        harm["ECnm"], harm["ESnm"], GM_E, R_E, False,
    )
    return a_ind, a_pm_dot + (a_p - a_m) / (2.0 * dt)


def spice_epoch_data(et, model):
    """Exact SPICE rotations, rates and body states at one epoch."""
    frame = model["frame"]
    E_M, E_M_dot = _sxform_E(frame["from"], frame["to"], et)
    E_E, E_E_dot = _sxform_E(frame["fromE"], frame["to"], et)
    earth = spice.spkezr("EARTH", et, frame["to"], "NONE", "MOON")[0]
    sun = spice.spkezr("SUN", et, frame["to"], "NONE", "MOON")[0]
    r_E = np.ascontiguousarray(earth[:3], dtype=float)
    v_E = np.ascontiguousarray(earth[3:6], dtype=float)
    GM_E = float(model["Earth"]["GM"])
    if GM_E == 0.0:
        a_ind = np.zeros(3)
        a_ind_dot = np.zeros(3)
    else:
        a_ind, a_ind_dot = _earth_indirect(et, model, r_E, v_E, E_E, E_E_dot)
    GM_J = float(model["pointMasses"]["GM"][1]) if len(model["pointMasses"]["GM"]) > 1 else 0.0
    if GM_J != 0.0:
        r_jup = np.ascontiguousarray(
            spice.spkpos("JUPITER BARYCENTER", et, frame["to"], "NONE", "MOON")[0],
            dtype=float,
        )
    else:
        r_jup = np.zeros(3)
    return {
        "E_M": E_M, "E_M_dot": E_M_dot,
        "E_E": E_E, "E_E_dot": E_E_dot,
        "r_E": r_E, "v_E": v_E,
        "a_ind": np.ascontiguousarray(a_ind, dtype=float),
        "a_ind_dot": np.ascontiguousarray(a_ind_dot, dtype=float),
        "r_sun": np.ascontiguousarray(sun[:3], dtype=float),
        "v_sun": np.ascontiguousarray(sun[3:6], dtype=float),
        "r_jup": r_jup, "GM_J": GM_J,
    }


def evaluate_kernel_rhs(t, x_M, model, U_offset, sun_in_U, illumination, epoch=None):
    """Python wrapper: SPICE epoch data, then one compiled RHS call."""
    warn_if_relativity(model)
    data = spice_epoch_data(t, model) if epoch is None else epoch
    harm = model["prop"]["harmonics"]
    srp = model["sat"]["srp"]
    alb_acc = np.zeros(3)
    if model["sat"]["alb"]["enabled"]:
        # Position is needed for albedo; reconstruct it with the same elements.
        from .mgeqoe import position_from_mgeqoe
        r = position_from_mgeqoe(x_M)
        state = np.concatenate((r, np.zeros(3)))
        alb_acc = accelalb(
            state, model["sat"], model["const"], "EARTH",
            t, model["frame"]["integr"], model["centralPlanet"]["stringName"], model,
        )
    rates, h, c_val, r = mgeqoe_rhs_kernel(
        np.ascontiguousarray(x_M, dtype=float),
        float(model["centralPlanet"]["GM"]),
        float(U_offset),
        data["E_M"], data["E_M_dot"],
        np.ascontiguousarray(harm["Cnm"], dtype=float),
        np.ascontiguousarray(harm["Snm"], dtype=float),
        int(harm["degree"]), int(harm["order"]),
        float(model["centralPlanet"]["GM"]), float(model["centralPlanet"]["RE"]),
        data["E_E"], data["E_E_dot"],
        np.ascontiguousarray(harm["ECnm"], dtype=float),
        np.ascontiguousarray(harm["ESnm"], dtype=float),
        int(harm["degreeE"]), int(harm["orderE"]),
        float(model["Earth"]["GM"]), float(model["Earth"]["RE"]),
        data["r_E"], data["v_E"], data["a_ind"], data["a_ind_dot"],
        data["r_sun"], data["v_sun"], float(model["pointMasses"]["GM"][0]),
        bool(sun_in_U),
        data["r_jup"], float(data["GM_J"]),
        bool(srp["CR"]), float(illumination),
        float(srp["A"]), float(srp["m"]), float(srp["CR"]),
        float(model["const"]["c"]), float(model["const"]["Ls"]),
        np.ascontiguousarray(alb_acc, dtype=float),
    )
    return rates, h, c_val, r, data
