"""Fourth-order marginal laws and equal-weight FEMC nodes.

Each axis is independent. The Monte Carlo law is a Johnson SU
distribution fitted to the requested mean, variance, skewness and
kurtosis. FEMC nodes are equal-weight and match those four moments
exactly when the node count can attain the requested kurtosis.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares, minimize, root
from scipy.stats import johnsonsu, norm


def johnson_su_params(skew, kurt):
    """Return Johnson SU shape parameters for a standardised target law."""
    skew = float(skew)
    kurt = float(kurt)
    if kurt <= skew**2 + 1.0:
        raise ValueError("kurtosis must exceed skewness**2 + 1")
    if abs(skew) < 1e-14 and abs(kurt - 3.0) < 1e-12:
        return None

    def fun(p):
        a, b = p
        if b <= 1e-6:
            return [1e3, 1e3]
        with np.errstate(over="ignore", invalid="ignore"):
            _, _, s, k = johnsonsu.stats(a, b, moments="mvsk")
        if not np.isfinite(s) or not np.isfinite(k):
            return [1e3, 1e3]
        return [s - skew, k - kurt]

    starts = [
        (-np.sign(skew) if skew else 0.0, 1.0),
        (-np.sign(skew) if skew else 0.0, 1.2),
        (-0.5 * np.sign(skew), 0.8),
        (0.0, 1.6),
    ]
    for start in starts:
        sol = root(fun, start)
        if np.max(np.abs(fun(sol.x))) <= 1e-6 and sol.x[1] > 0:
            return float(sol.x[0]), float(sol.x[1])
    raise RuntimeError("Johnson SU fit failed for the requested moments")


def sample_axis(n, mean, std, skew, kurt, rng):
    """Draw n independent samples from the fitted marginal law."""
    params = johnson_su_params(skew, kurt)
    if params is None:
        z = rng.normal(size=n)
    else:
        a, b = params
        raw = johnsonsu.rvs(a, b, size=n, random_state=rng)
        m, v, _, _ = johnsonsu.stats(a, b, moments="mvsk")
        z = (raw - m) / np.sqrt(v)
    return mean + std * z


def _raw_moments(z):
    return np.array([np.mean(z), np.mean(z**2), np.mean(z**3), np.mean(z**4)])


def max_equal_weight_kurtosis(n, skew):
    """Largest kurtosis attainable by n equal-weight nodes at this skewness."""
    return _max_equal_weight_kurtosis_cached(int(n), round(float(skew), 10))


@lru_cache(maxsize=256)
def _max_equal_weight_kurtosis_cached(n, skew):
    z0 = np.linspace(-2.0, 2.0, n)
    z0[-1] = 6.0
    z0[0] = -3.0

    def std_moments(z):
        c = z - z.mean()
        v = np.mean(c**2)
        return np.mean(c**3) / v**1.5, np.mean(c**4) / v**2

    cons = [
        {"type": "eq", "fun": lambda z: z.mean()},
        {"type": "eq", "fun": lambda z: np.mean((z - z.mean()) ** 2) - 1.0},
        {"type": "eq", "fun": lambda z, s=skew: std_moments(z)[0] - s},
    ]
    sol = minimize(
        lambda z: -std_moments(z)[1], z0, constraints=cons, method="SLSQP",
        options={"maxiter": 800, "ftol": 1e-12},
    )
    return float(std_moments(sol.x)[1])


def fourth_order_axis(n, mean, std, skew, kurt, *, allow_reduced_kurtosis=False):
    """Equal-weight nodes matching mean, variance, skewness and kurtosis.

    Returns ``(nodes, achieved_kurtosis)``. If the requested kurtosis is
    above the equal-weight bound and ``allow_reduced_kurtosis`` is true,
    the nodes match the largest feasible kurtosis instead.
    """
    if n < 4:
        raise ValueError("fourth-order nodes need at least 4 points")
    target_kurt = float(kurt)
    feasible = max_equal_weight_kurtosis(n, skew)
    if target_kurt > feasible + 1e-6:
        if not allow_reduced_kurtosis:
            raise ValueError(
                f"{n} equal-weight nodes cannot attain kurtosis {target_kurt:g} "
                f"at skewness {skew:g}; maximum is {feasible:.4f}"
            )
        target_kurt = feasible - 1e-4

    params = johnson_su_params(skew, target_kurt)
    if params is None:
        u = (np.arange(n) + 0.5) / n
        z0 = norm.ppf(u)
    else:
        a, b = params
        raw = johnsonsu.ppf((np.arange(n) + 0.5) / n, a, b)
        m, v, _, _ = johnsonsu.stats(a, b, moments="mvsk")
        z0 = (raw - m) / np.sqrt(v)
    z0 = np.asarray(z0, dtype=float)
    z0[-1] = max(z0[-1], 4.0)
    target = np.array([0.0, 1.0, float(skew), float(target_kurt)])
    sol = least_squares(
        lambda z: _raw_moments(z) - target, z0,
        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=8000,
    )
    err = np.max(np.abs(_raw_moments(sol.x) - target))
    if err > 1e-8:
        raise RuntimeError(f"fourth-order node match failed, max moment error {err:g}")
    nodes = mean + std * sol.x
    return nodes, float(target_kurt)


def fourth_order_ensemble(n, mean, std, skew, kurt, *, allow_reduced_kurtosis=False):
    """Build an (n, d) ensemble with exact per-axis fourth-order moments.

    Axis ``j`` uses a deterministic roll of the same 1-D node set so the
    construction is reproducible. Cross-moments are not matched.
    """
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    skew = np.asarray(skew, dtype=float)
    kurt = np.asarray(kurt, dtype=float)
    d = mean.size
    nodes = np.empty((n, d))
    achieved = np.empty(d)
    cache = {}
    for j in range(d):
        key = (float(skew[j]), float(kurt[j]))
        if key not in cache:
            axis, achieved_kurt = fourth_order_axis(
                n, 0.0, 1.0, skew[j], kurt[j],
                allow_reduced_kurtosis=allow_reduced_kurtosis,
            )
            cache[key] = (axis, achieved_kurt)
        axis, achieved_kurt = cache[key]
        rolled = np.roll(axis, j * max(1, n // d))
        nodes[:, j] = mean[j] + std[j] * rolled
        achieved[j] = achieved_kurt
    return nodes, achieved


def sample_independent(n, mean, std, skew, kurt, seed):
    """Independent Monte Carlo draws, one fitted marginal per axis.

    Each sample uses its own ``SeedSequence`` child, so the draw for
    sample ``i`` does not depend on the worker count or the batching.
    """
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    skew = np.asarray(skew, dtype=float)
    kurt = np.asarray(kurt, dtype=float)
    out = np.empty((int(n), mean.size))
    children = np.random.SeedSequence(seed).spawn(int(n))
    for i, child in enumerate(children):
        rng = np.random.default_rng(child)
        for j in range(mean.size):
            out[i, j] = sample_axis(1, mean[j], std[j], skew[j], kurt[j], rng)[0]
    return out


def axis_moments(samples):
    """Population mean, std, skewness and raw fourth moment of each column."""
    samples = np.asarray(samples, dtype=float)
    mean = samples.mean(0)
    c = samples - mean
    var = np.mean(c**2, 0)
    std = np.sqrt(var)
    ss = np.maximum(std, 1e-15)
    skew = np.mean(c**3, 0) / ss**3
    raw4 = np.mean(c**4, 0) / ss**4
    return {"mean": mean, "std": std, "skew": skew, "raw4": raw4, "exkurt": raw4 - 3.0}
