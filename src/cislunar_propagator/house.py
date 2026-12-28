"""HOUSE and square-root HOUSE prediction for lunar uncertainty propagation.

Port of the prediction step in Yang Yang's orbDetHOUSE
(``filter/house.cpp``, ``filter/srhouse.cpp``). Sigma points match the
state mean, covariance, and the first two standardised moments
(skewness and kurtosis). Each point is propagated, then weighted
moments are recovered.

This module implements prediction only: no measurement update.
Process noise is omitted, so a 6-state problem uses 13 sigma points.
States follow this package: Moon-centered J2000, kilometres and km/s.

Default parameters follow the owner's Monte Carlo driver
``scripts/testOrbDetDenseMeasMC.cpp``:

- HOUSE: ``delta = 0``
- SR-HOUSE: ``delta = -0.5`` (falls back to the delta-adjusted set when
  the mean weight drops below ``delta``)
- Initial Gaussian: skewness 0, kurtosis 3

With ``delta = 0`` and a 6-D Gaussian, HOUSE raises any axis whose
``kurtosis - skewness**2`` is below 6, so the initial kurtosis becomes 6.
"""

from __future__ import annotations

import numpy as np

# Owner defaults from testOrbDetDenseMeasMC.cpp.
HOUSE_DELTA = 0.0
SRHOUSE_DELTA = -0.5
GAUSSIAN_SKEW = 0.0
GAUSSIAN_KURTOSIS = 3.0


def gaussian_distribution(mean, cov, skew=None, kurt=None):
    """HOUSE ``Dist`` for a state with optional skewness and kurtosis."""
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = mean.size
    if mean.shape != (n,) or cov.shape != (n, n):
        raise ValueError("mean must be (n,) and cov must be (n, n)")
    skew = np.zeros(n) if skew is None else np.asarray(skew, dtype=float)
    kurt = np.full(n, GAUSSIAN_KURTOSIS) if kurt is None else np.asarray(kurt, dtype=float)
    if skew.shape != (n,) or kurt.shape != (n,):
        raise ValueError("skew and kurt must match the state dimension")
    cov = 0.5 * (cov + cov.T)
    try:
        cov_l = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance must be positive definite") from exc
    return {
        "n": n,
        "mean": mean.copy(),
        "cov": cov,
        "covL": cov_l,
        "skew": skew.copy(),
        "kurt": kurt.copy(),
    }


def distribution_from_sigma_points(points, weights):
    """Recover a HOUSE ``Dist`` from propagated sigma points and weights.

    ``points`` has shape ``(n_pts, n)``. Matches ``Dist(X, w)`` in house.cpp:
    weighted mean and covariance, then skewness and kurtosis of the
    Cholesky-standardised state.
    """
    points = np.asarray(points, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if points.ndim != 2 or weights.shape != (points.shape[0],):
        raise ValueError("points must be (n_pts, n) and weights (n_pts,)")
    mean = weights @ points
    centered = points - mean
    cov = centered.T @ (weights[:, None] * centered)
    cov = 0.5 * (cov + cov.T)
    try:
        cov_l = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("HOUSE covariance is not positive definite") from exc
    standardised = np.linalg.solve(cov_l, centered.T).T
    skew = weights @ standardised**3
    kurt = weights @ standardised**4
    return {
        "n": points.shape[1],
        "mean": mean,
        "cov": cov,
        "covL": cov_l,
        "skew": skew,
        "kurt": kurt,
    }


def house_sigma_points(dist_x, delta=None, dist_w=None):
    """Generate HOUSE sigma points and weights.

    ``delta is None`` selects the unadjusted SR-HOUSE set. A numeric
    ``delta`` applies the kurtosis floor ``(nx + nw) / (1 - delta)``.
    """
    nx = int(dist_x["n"])
    if dist_w is None:
        nw = 0
        skew_w = np.zeros(0)
        kurt_w = np.zeros(0)
        mean_w = np.zeros(0)
        cov_l_w = np.zeros((0, 0))
    else:
        nw = int(dist_w["n"])
        skew_w = np.asarray(dist_w["skew"], dtype=float)
        kurt_w = np.asarray(dist_w["kurt"], dtype=float)
        mean_w = np.asarray(dist_w["mean"], dtype=float)
        cov_l_w = np.asarray(dist_w["covL"], dtype=float)

    skew_x = np.asarray(dist_x["skew"], dtype=float).copy()
    kurt_x = np.asarray(dist_x["kurt"], dtype=float).copy()
    if delta is not None:
        mmin = (nx + nw) / (1.0 - float(delta))
        for i in range(nx):
            m = kurt_x[i] - skew_x[i] ** 2
            if m < mmin:
                kurt_x[i] += mmin - m
        for i in range(nw):
            m = kurt_w[i] - skew_w[i] ** 2
            if m < mmin:
                kurt_w[i] += mmin - m

    cx = np.sqrt(4.0 * kurt_x - 3.0 * skew_x**2)
    ax = 0.5 * (skew_x + cx)
    bx = ax - skew_x
    n_pts = 2 * (nx + nw) + 1
    weights = np.empty(n_pts)
    weights[1:1 + nx] = 1.0 / (ax * cx)
    weights[1 + nx:1 + 2 * nx] = 1.0 / (bx * cx)
    if nw:
        cw = np.sqrt(4.0 * kurt_w - 3.0 * skew_w**2)
        aw = 0.5 * (skew_w + cw)
        bw = aw - skew_w
        weights[1 + 2 * nx:1 + 2 * nx + nw] = 1.0 / (aw * cw)
        weights[1 + 2 * nx + nw:] = 1.0 / (bw * cw)
    weights[0] = 1.0 - np.sum(1.0 / (kurt_x - skew_x**2))
    if nw:
        weights[0] -= np.sum(1.0 / (kurt_w - skew_w**2))

    state = np.repeat(np.asarray(dist_x["mean"], dtype=float)[None, :], n_pts, axis=0)
    cov_l = np.asarray(dist_x["covL"], dtype=float)
    state[1:1 + nx] += (cov_l * ax).T
    state[1 + nx:1 + 2 * nx] -= (cov_l * bx).T

    noise = np.zeros((n_pts, nw))
    if nw:
        noise[:] = mean_w
        noise[1 + 2 * nx:1 + 2 * nx + nw] += (cov_l_w * aw).T
        noise[1 + 2 * nx + nw:] -= (cov_l_w * bw).T
    return state, noise, weights, kurt_x


def _cholupdate(mat_l, mat_w, alpha):
    """Rank-1 Cholesky update/downdate from orbDetHOUSE ``cholupdate``."""
    mat_l = np.array(mat_l, dtype=float, copy=True)
    mat_w = np.array(mat_w, dtype=float, copy=True)
    if mat_w.ndim == 1:
        mat_w = mat_w[:, None]
    n_rows = mat_l.shape[0]
    mat_lo = mat_l
    for i in range(mat_w.shape[1]):
        mat_lo = mat_l.copy()
        b = 1.0
        for j in range(n_rows):
            ljj_pow2 = mat_l[j, j] * mat_l[j, j]
            wji_pow2 = mat_w[j, i] * mat_w[j, i]
            upsilon = (ljj_pow2 * b) + (alpha * wji_pow2)
            mat_lo[j, j] = np.sqrt(ljj_pow2 + ((alpha / b) * wji_pow2))
            for k in range(j + 1, n_rows):
                mat_w[k, i] -= (mat_w[j, i] / mat_l[j, j]) * mat_l[k, j]
                mat_lo[k, j] = (
                    (mat_lo[j, j] / mat_l[j, j]) * mat_l[k, j]
                    + (mat_lo[j, j] * alpha * mat_w[j, i] * mat_w[k, i] / upsilon)
                )
            b += alpha * (wji_pow2 / ljj_pow2)
        mat_l = mat_lo
    return mat_lo


def srhouse_distribution(points, weights):
    """Recover an SR-HOUSE distribution from propagated sigma points.

    Covariance uses the QR + ``cholupdate`` path in ``srhouse.cpp``.
    Skewness and kurtosis are then taken in the square-root whitened
    coordinates, matching the C++ prediction step.
    """
    points = np.asarray(points, dtype=float)
    weights = np.asarray(weights, dtype=float)
    nx = points.shape[1]
    n_pts = points.shape[0]
    nw = (n_pts - 1) // 2 - nx
    mean = weights @ points
    residual_cols = []
    # Columns 1..nx and nx+1..2*nx are the state sigma points.
    for start, stop in ((1, 1 + nx), (1 + nx, 1 + 2 * nx)):
        scale = np.sqrt(weights[start:stop])
        residual_cols.append((points[start:stop] - mean) * scale[:, None])
    if nw:
        start = 1 + 2 * nx
        scale = np.sqrt(weights[start:])
        residual_cols.append((points[start:] - mean) * scale[:, None])
    mat_res = np.vstack(residual_cols)  # (2*(nx+nw), nx)
    _, r = np.linalg.qr(mat_res, mode="reduced")
    mat_s = r.T
    cov_l = _cholupdate(mat_s, points[0] - mean, float(weights[0]))
    cov = cov_l @ cov_l.T
    standardised = np.linalg.solve(cov_l, (points - mean).T).T
    return {
        "n": nx,
        "mean": mean,
        "cov": cov,
        "covL": cov_l,
        "skew": weights @ standardised**3,
        "kurt": weights @ standardised**4,
    }


def cartesian_moments(points, weights, nominal=None):
    """Weighted Cartesian mean, std, skewness, raw fourth moment, excess kurtosis."""
    points = np.asarray(points, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mean = weights @ points
    centered = points - mean
    var = weights @ centered**2
    std = np.sqrt(np.maximum(var, 0.0))
    ss = np.maximum(std, 1e-12)
    skew = (weights @ centered**3) / ss**3
    raw4 = (weights @ centered**4) / ss**4
    out = {
        "mean": mean,
        "std": std,
        "skew": skew,
        "raw4": raw4,
        "exkurt": raw4 - 3.0,
    }
    if nominal is not None:
        out["mean_offset"] = mean - np.asarray(nominal, dtype=float)
    return out


def _propagate_points(points, propagator, seconds):
    betas = np.zeros(len(points))
    final = np.asarray(propagator(points, betas, seconds), dtype=float)
    if final.shape != points.shape:
        raise ValueError("propagator must return an array matching the sigma-point shape")
    return final


def house_predict(
    mean,
    cov,
    propagator,
    seconds,
    *,
    skew=None,
    kurt=None,
    delta=HOUSE_DELTA,
    square_root=False,
    sr_delta=SRHOUSE_DELTA,
    nominal=None,
    return_points=False,
):
    """One HOUSE or SR-HOUSE prediction over ``seconds``.

    Parameters
    ----------
    mean, cov : initial state mean and covariance
    propagator : callable(states, betas, seconds) -> final states
    seconds : prediction interval
    skew, kurt : initial standardised moments. Defaults are Gaussian
        (0 and 3).
    delta : HOUSE kurtosis-floor parameter (owner default 0)
    square_root : if true, use the SR-HOUSE sigma-point rule and
        square-root covariance recovery
    sr_delta : SR-HOUSE mean-weight threshold (owner default -0.5)
    """
    reset = getattr(propagator, "reset", None)
    if callable(reset):
        reset()
    dist = gaussian_distribution(mean, cov, skew=skew, kurt=kurt)
    if square_root:
        points, _, weights, kurt_used = house_sigma_points(dist, delta=None)
        if weights[0] < sr_delta:
            points, _, weights, kurt_used = house_sigma_points(dist, delta=HOUSE_DELTA)
            delta_used = HOUSE_DELTA
        else:
            delta_used = None
    else:
        points, _, weights, kurt_used = house_sigma_points(dist, delta=delta)
        delta_used = delta

    final = _propagate_points(points, propagator, seconds)
    if square_root:
        dist_f = srhouse_distribution(final, weights)
    else:
        dist_f = distribution_from_sigma_points(final, weights)

    result = cartesian_moments(final, weights, nominal=nominal)
    # Prefer the filter covariance diagonal for the reported std.
    result["std"] = np.sqrt(np.maximum(np.diag(dist_f["cov"]), 0.0))
    result["cov"] = dist_f["cov"]
    result["house_skew"] = dist_f["skew"]
    result["house_kurt"] = dist_f["kurt"]
    result["weights"] = weights
    result["delta_used"] = delta_used
    result["kurtosis_used"] = kurt_used
    result["n_propagations"] = len(points)
    if return_points:
        result["points"] = final
        result["sigma0"] = points
    return result
