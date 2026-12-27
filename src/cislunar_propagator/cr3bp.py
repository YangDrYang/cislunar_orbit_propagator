"""Rotating Earth–Moon CR3BP dynamics and the repository's J2000 mapping.

The reference tables span one loop. Time, lengths and velocities in the
rotating frame use dimensionless TU, LU and LU/TU, respectively.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
import spiceypy as sp

from .kernels import DATA

TU_SECONDS = 382981.0
MU = 1.215058560962404e-2
_FILES = {"dro": "statesDRO14.csv", "nrho": "statesNRHOCapstone.csv"}


def reference_orbit(family):
    """Return one full reference loop as (times_tu, states_rotating)."""
    try:
        filename = _FILES[family.lower()]
    except KeyError:
        raise ValueError("Choose dro or nrho for a rotating reference orbit") from None
    table = np.loadtxt(DATA / "orbits" / filename, delimiter=",", skiprows=1)
    return table[:, 0], table[:, 1:]


def relay_state(family, phase_deg=0.0):
    """Interpolate a starting state at a time phase along a reference loop."""
    times, states = reference_orbit(family)
    phase = (phase_deg % 360.0) / 360.0
    return interp1d(times, states, axis=0, kind="cubic")(
        times[0] + phase * (times[-1] - times[0])
    )


def _cr3bp_rhs(t_tu: float, s: np.ndarray, mu: float = MU) -> np.ndarray:
    """CR3BP equations of motion in the rotating barycentric frame.

    State s = [x,y,z,vx,vy,vz] in normalized units.
    """
    x, y, z, vx, vy, vz = s
    r1 = np.sqrt((x + mu) ** 2 + y**2 + z**2)
    r2 = np.sqrt((x - (1.0 - mu)) ** 2 + y**2 + z**2)
    # Avoid division by zero
    r1_3 = max(r1, 1e-12) ** 3
    r2_3 = max(r2, 1e-12) ** 3

    ax = 2.0 * vy + x - (1.0 - mu) * (x + mu) / r1_3 - mu * (x - (1.0 - mu)) / r2_3
    ay = -2.0 * vx + y - (1.0 - mu) * y / r1_3 - mu * y / r2_3
    az = -(1.0 - mu) * z / r1_3 - mu * z / r2_3
    return np.array([vx, vy, vz, ax, ay, az], dtype=float)


def propagate_cr3bp(state0, elapsed_tu):
    """Advance a rotating six-vector to each elapsed TU and return an N×6 array.

    As in cislunar_constellation.py, integrate between successive unique times.
    Only the initial state comes from the table. Later samples are integrated.
    """
    times = np.asarray(elapsed_tu, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("elapsed_tu must be a 1D array of finite nonnegative times")
    state = np.asarray(state0, dtype=float)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("state0 must be a finite rotating six-vector")
    unique, inverse = np.unique(times, return_inverse=True)
    states = np.empty((len(unique), 6))
    previous = 0.0
    for i, t in enumerate(unique):
        if t > previous:
            sol = solve_ivp(
                _cr3bp_rhs, (previous, t), state, t_eval=[t],
                rtol=1e-10, atol=1e-12, method="RK45",
            )
            if not sol.success:
                raise RuntimeError(f"CR3BP integration failed: {sol.message}")
            state = sol.y[:, -1]
        states[i] = state
        previous = t
    return states[inverse]


def cr3bp_to_mci(state_cr3bp, epoch, mu=MU):
    """Convert one normalized state to Moon-centered J2000 (km, km/s).

    Use inside kernels(). Epoch is ET seconds or a UTC string. As in
    CR3BPfitting.py, length and rate come from instantaneous SPICE geometry.
    This mapping is separate from the fixed TU used for CR3BP integration.
    """
    state_cr3bp = np.asarray(state_cr3bp, dtype=float)
    if state_cr3bp.shape != (6,) or not np.isfinite(state_cr3bp).all():
        raise ValueError("Expected a finite rotating six-vector")
    et = sp.str2et(epoch) if isinstance(epoch, str) else float(epoch)

    # State of Earth relative to Moon in J2000
    st_earth_moon, _ = sp.spkezr("EARTH", et, "J2000", "NONE", "MOON")
    r_earth_moon = st_earth_moon[:3]
    v_earth_moon = st_earth_moon[3:]

    # 2. Construct Rotating Frame Basis Vectors
    # X-axis (uR): Points from Earth to Moon.
    # Vector from Earth to Moon is -r_earth_moon (since r_earth_moon is Earth wrt Moon)
    vec_EM = -r_earth_moon
    uR = vec_EM / np.linalg.norm(vec_EM)

    # Z-axis (uZ): Parallel to orbital angular momentum
    h = np.cross(r_earth_moon, v_earth_moon)
    uZ = h / np.linalg.norm(h)

    # Y-axis (uTh): Completes the triad
    uTh = np.cross(uZ, uR)

    # 3. Calculate Instantaneous Rotation Rate (Omega)
    dt = 1.0  # 1 second step for finite difference
    st_earth_moon_m, _ = sp.spkezr("EARTH", et - dt, "J2000", "NONE", "MOON")
    vec_EM_m = -st_earth_moon_m[:3]
    uR_m = vec_EM_m / np.linalg.norm(vec_EM_m)

    # Angular velocity magnitude = |d(uR)/dt|
    d_uR = (uR - uR_m) / dt
    Omg = np.linalg.norm(d_uR)

    # 4. Dimensionalize the CR3BP State using instantaneous Earth-Moon geometry
    dist_EM = np.linalg.norm(r_earth_moon)
    lu_inst = dist_EM
    tu_inst = 1.0 / Omg

    r_rot = state_cr3bp[:3] * lu_inst
    v_rot = state_cr3bp[3:] * (lu_inst / tu_inst)

    # 5. Transform to Inertial Frame (Moon-Centered)

    # Position:
    # Barycenter is at distance d * (1-mu) from Moon along the Earth-Moon line.
    # R_B = (1-mu) * R_Earth_Moon
    R_B = (1 - mu) * r_earth_moon

    # Position in Rotating Frame (Barycentered) projected to Inertial Axes
    # BS = X*uR + Y*uTh + Z*uZ
    BS = r_rot[0] * uR + r_rot[1] * uTh + r_rot[2] * uZ

    # Final Position: Barycenter + Satellite relative to Barycenter
    RS = R_B + BS

    # Velocity:
    # V_inertial = V_origin + V_rel_rotating + Omega x r_rel
    V_B = (1 - mu) * v_earth_moon

    # V_rel_rotating projected to Inertial Axes
    V_rel = v_rot[0] * uR + v_rot[1] * uTh + v_rot[2] * uZ

    # Transport term
    V_transport = np.cross(Omg * uZ, BS)

    VS = V_B + V_rel + V_transport

    return np.concatenate((RS, VS))
