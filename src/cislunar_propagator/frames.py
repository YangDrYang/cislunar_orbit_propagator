"""RTN and modified-equinoctial views of a Cartesian ensemble."""

from __future__ import annotations

import numpy as np

from .elements import cartesian_to_mee, mee_to_cartesian, unwrap_true_longitude
from .femc import MOON_GM_KM3_S2


def rtn_basis(nominal):
    """Return the radial, along-track and cross-track unit vectors."""
    nominal = np.asarray(nominal, dtype=float)
    position = nominal[:3]
    velocity = nominal[3:6]
    radius = np.linalg.norm(position)
    if radius <= 0.0:
        raise ValueError("nominal position must be nonzero")
    radial = position / radius
    angular = np.cross(position, velocity)
    angular_norm = np.linalg.norm(angular)
    if angular_norm <= 0.0:
        raise ValueError("nominal angular momentum must be nonzero")
    cross = angular / angular_norm
    along = np.cross(cross, radial)
    return radial, along, cross


def cartesian_to_rtn(states, nominal):
    """Express Cartesian states in RTN coordinates relative to ``nominal``.

    The returned array has columns
    ``[R, T, N, vR, vT, vN]`` and, when present, the unchanged seventh
    state component.
    """
    states = np.asarray(states, dtype=float)
    nominal = np.asarray(nominal, dtype=float)
    radial, along, cross = rtn_basis(nominal)
    basis = np.vstack([radial, along, cross])
    delta_r = states[:, :3] - nominal[:3]
    delta_v = states[:, 3:6] - nominal[3:6]
    rtn = np.column_stack([delta_r @ basis.T, delta_v @ basis.T])
    if states.shape[1] > 6:
        rtn = np.column_stack([rtn, states[:, 6:]])
    return rtn


def rtn_to_cartesian(rtn, nominal):
    """Inverse of :func:`cartesian_to_rtn`."""
    rtn = np.asarray(rtn, dtype=float)
    nominal = np.asarray(nominal, dtype=float)
    radial, along, cross = rtn_basis(nominal)
    basis = np.vstack([radial, along, cross])
    position = nominal[:3] + rtn[:, :3] @ basis
    velocity = nominal[3:6] + rtn[:, 3:6] @ basis
    cart = np.column_stack([position, velocity])
    if rtn.shape[1] > 6:
        cart = np.column_stack([cart, rtn[:, 6:]])
    return cart


def cartesian_to_mee_frame(states, mu=MOON_GM_KM3_S2):
    """Convert Cartesian states to MEE, unwrapping true longitude."""
    states = np.asarray(states, dtype=float)
    mee = unwrap_true_longitude(cartesian_to_mee(states[:, :6], mu=mu))
    if states.shape[1] > 6:
        return np.column_stack([mee, states[:, 6:]])
    return mee


def mee_frame_to_cartesian(elements, mu=MOON_GM_KM3_S2):
    """Convert an MEE ensemble, with optional extra columns, back to Cartesian."""
    elements = np.asarray(elements, dtype=float)
    cart = mee_to_cartesian(elements[:, :6], mu=mu)
    if elements.shape[1] > 6:
        return np.column_stack([cart, elements[:, 6:]])
    return cart
