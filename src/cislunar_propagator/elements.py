"""Modified equinoctial elements for lunar restart whitening.

The posigrade set ``(p, f, g, h, k, L)`` follows Walker. It is
nonsingular for circular and equatorial orbits and singular at
inclination 180 degrees. ``L`` is the true longitude.
"""

from __future__ import annotations

import numpy as np

MOON_GM_KM3_S2 = 4902.7999671


def cartesian_to_mee(states, mu=MOON_GM_KM3_S2):
    """Convert (n, 6) Cartesian states to modified equinoctial elements."""
    states = np.asarray(states, dtype=float)
    if states.ndim == 1:
        states = states[None, :]
        squeeze = True
    else:
        squeeze = False
    if states.ndim != 2 or states.shape[1] != 6:
        raise ValueError("states must have shape (n, 6)")

    out = np.empty_like(states)
    for i, state in enumerate(states):
        out[i] = _cartesian_to_mee_one(state, mu)
    return out[0] if squeeze else out


def mee_to_cartesian(elements, mu=MOON_GM_KM3_S2):
    """Convert (n, 6) modified equinoctial elements to Cartesian states."""
    elements = np.asarray(elements, dtype=float)
    if elements.ndim == 1:
        elements = elements[None, :]
        squeeze = True
    else:
        squeeze = False
    if elements.ndim != 2 or elements.shape[1] != 6:
        raise ValueError("elements must have shape (n, 6)")

    out = np.empty_like(elements)
    for i, row in enumerate(elements):
        out[i] = _mee_to_cartesian_one(row, mu)
    return out[0] if squeeze else out


def unwrap_true_longitude(elements):
    """Unwrap ``L`` about the ensemble circular mean."""
    elements = np.asarray(elements, dtype=float).copy()
    longitude = elements[:, 5]
    mean = np.arctan2(np.mean(np.sin(longitude)), np.mean(np.cos(longitude)))
    delta = (longitude - mean + np.pi) % (2.0 * np.pi) - np.pi
    elements[:, 5] = mean + delta
    return elements


def cartesian7_to_mee_cr(states, mu=MOON_GM_KM3_S2):
    """Convert (n, 7) ``[r, v, Cr]`` to ``[p, f, g, h, k, L, Cr]``."""
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 7:
        raise ValueError("states must have shape (n, 7)")
    mee = unwrap_true_longitude(cartesian_to_mee(states[:, :6], mu=mu))
    return np.column_stack([mee, states[:, 6]])


def mee_cr_to_cartesian7(elements, mu=MOON_GM_KM3_S2):
    """Convert (n, 7) ``[p, f, g, h, k, L, Cr]`` back to ``[r, v, Cr]``."""
    elements = np.asarray(elements, dtype=float)
    if elements.ndim != 2 or elements.shape[1] != 7:
        raise ValueError("elements must have shape (n, 7)")
    cart = mee_to_cartesian(elements[:, :6], mu=mu)
    return np.column_stack([cart, elements[:, 6]])


def _cartesian_to_mee_one(state, mu):
    r = state[:3]
    v = state[3:]
    rmag = np.linalg.norm(r)
    if rmag <= 0.0:
        raise ValueError("position magnitude must be positive")
    rhat = r / rmag
    rdv = float(np.dot(r, v))
    hvec = np.cross(r, v)
    hmag = np.linalg.norm(hvec)
    if hmag <= 0.0:
        raise ValueError("angular momentum must be positive")
    hhat = hvec / hmag
    if 1.0 + hhat[2] <= 1e-12:
        raise ValueError("modified equinoctial elements are singular at inclination 180 deg")
    vhat = (rmag * v - rdv * rhat) / hmag
    p = hmag * hmag / mu
    k = hhat[0] / (1.0 + hhat[2])
    h = -hhat[1] / (1.0 + hhat[2])
    kk = k * k
    hh = h * h
    s2 = 1.0 + hh + kk
    tkh = 2.0 * k * h
    ecc = np.cross(v, hvec) / mu - rhat
    fhat = np.array([1.0 - kk + hh, tkh, -2.0 * k]) / s2
    ghat = np.array([tkh, 1.0 + kk - hh, 2.0 * h]) / s2
    f = float(np.dot(ecc, fhat))
    g = float(np.dot(ecc, ghat))
    longitude = float(np.arctan2(rhat[1] - vhat[0], rhat[0] + vhat[1]))
    return np.array([p, f, g, h, k, longitude])


def _mee_to_cartesian_one(elements, mu):
    p, f, g, h, k, longitude = elements
    if p <= 0.0:
        raise ValueError("semi-latus rectum must be positive")
    kk = k * k
    hh = h * h
    tkh = 2.0 * k * h
    s2 = 1.0 + hh + kk
    cL = np.cos(longitude)
    sL = np.sin(longitude)
    w = 1.0 + f * cL + g * sL
    if w <= 0.0:
        raise ValueError("equinoctial radius factor must be positive")
    radius = p / w
    smp = np.sqrt(mu / p)
    fhat = np.array([1.0 - kk + hh, tkh, -2.0 * k]) / s2
    ghat = np.array([tkh, 1.0 + kk - hh, 2.0 * h]) / s2
    position = radius * cL * fhat + radius * sL * ghat
    velocity = (-smp * (g + sL)) * fhat + (smp * (f + cL)) * ghat
    return np.concatenate([position, velocity])
