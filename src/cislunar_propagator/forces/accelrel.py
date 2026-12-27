import numpy as np


def accelrel(xJ2000, vJ2000, GM, rel_factor, c, gamma=1, beta=1):
    """
    Compute the acceleration due to general relativity.

    Parameters
    ----------
    xJ2000 : ndarray
        Satellite position in the inertial frame (km).
    vJ2000 : ndarray
        Satellite velocity in the inertial frame (km/second).
    GM : float
        Gravitational parameter of the central body (km³/s²).
    rel_factor : float
        Relativistic correction factor (dimensionless).
    c : float
        Speed of light (km/second).
    gamma : float, optional
        Parameter for general relativity (default is 1).
    beta : float, optional
        Parameter for general relativity (default is 1).

    Returns
    -------
    ndarray
        Acceleration due to general relativity (km/second²).
    """
    r_norm = np.linalg.norm(xJ2000)  # Magnitude of position vector
    v_norm = np.linalg.norm(vJ2000)  # Magnitude of velocity vector

    # Compute the general relativity acceleration
    acc_genRel = (
        rel_factor
        * GM
        / (c**2 * r_norm**3)
        * (
            (2 * (beta + gamma) * GM / r_norm - gamma * v_norm**2) * xJ2000
            + 2 * (1 + gamma) * np.dot(xJ2000, vJ2000) * vJ2000
        )
    )

    return acc_genRel
