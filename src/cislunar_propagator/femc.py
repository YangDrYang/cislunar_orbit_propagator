"""Fixed-size Ensemble Moment Closure for lunar and cislunar uncertainty.

FEMC-fixed draws a 47-node ensemble that matches the initial mean and
diagonal covariance, propagates every node through the nonlinear dynamics
with no restarts, and reports the sample mean, standard deviation,
skewness, raw fourth moment and excess kurtosis.

States follow this package: Moon-centered J2000, kilometres and km/s.
There is no atmospheric drag. An optional per-node solar-radiation
scale ``beta = CR * A / m`` (m²/kg) replaces the drag coefficient used
in the original Earth-orbit implementation.

The Cornish-Fisher restart variant is included with lunar bounds: a
redraw is rejected when any node is below a minimum altitude, above an
optional maximum altitude, or on an unbound or impacting osculating
orbit about the Moon. FEMC-fixed remains the primary method; restarts
can accumulate mean drift over long arcs.
"""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

from .kernels import kernels
from .orbit_propagator import LunarOrbitPropagator

# Packaged lunar radius and GM, matching LoadModel.
MOON_RADIUS_KM = 1738.0
MOON_GM_KM3_S2 = 4902.7999671

# Floor used when a relative SRP draw would otherwise go non-positive.
_BETA_MIN = 1e-8


def make_ensemble(x0, sig, n=47, seed=7, beta0=0.0, sig_beta=0.0):
    """Create an n-node ensemble matching the initial mean and diagonal covariance.

    Parameters
    ----------
    x0 : (6,) Moon-centered J2000 position (km) and velocity (km/s)
    sig : (6,) standard deviations in the same units
    n : ensemble size (default 47)
    seed : RNG seed
    beta0 : nominal solar-radiation scale ``CR * A / m`` in m²/kg
    sig_beta : relative standard deviation on ``beta``. Zero keeps every
        node at ``beta0``.

    Returns
    -------
    states : (n, 6) Moon-centered J2000 states
    betas : (n,) solar-radiation scales
    """
    x0 = np.asarray(x0, dtype=float)
    sig = np.asarray(sig, dtype=float)
    if x0.shape != (6,) or sig.shape != (6,):
        raise ValueError("x0 and sig must be six-vectors")
    if n <= 6:
        raise ValueError("ensemble size n must be greater than 6 to match a 6-D covariance")
    if not np.isfinite(x0).all() or not np.isfinite(sig).all() or np.any(sig < 0):
        raise ValueError("x0 must be finite and sig must be finite and nonnegative")

    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 6))
    z -= z.mean(0)
    cov = (z.T @ z) / n
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("ensemble draw covariance is singular") from exc
    # Whiten so the population covariance is identity, then apply the
    # requested diagonal scales. Column-wise standardization alone would
    # leave nonzero cross-covariances.
    z = np.linalg.solve(chol, z.T).T
    z -= z.mean(0)
    states = x0 + z * sig

    if sig_beta > 0:
        if beta0 <= 0:
            raise ValueError("beta0 must be positive when sig_beta is nonzero")
        zs = rng.normal(size=n)
        zs -= zs.mean()
        s = zs.std()
        if s < 1e-15:
            raise RuntimeError("SRP draw has a vanishing standard deviation")
        zs /= s
        betas = np.clip(beta0 * (1.0 + zs * sig_beta), _BETA_MIN, None)
    else:
        betas = np.full(n, float(beta0))
    return states, betas


def moments(samples, nominal=None):
    """Compute mean offset, standard deviation, skewness and raw fourth moment.

    Population moments (``ddof=0``) are used, matching the ensemble design.
    Returns a dict with keys: mean, std, skew, raw4, exkurt, and optionally
    mean_offset when ``nominal`` is given.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 6:
        raise ValueError("samples must have shape (n, 6)")
    mean = samples.mean(0)
    c = samples - mean
    std = samples.std(0, ddof=0)
    ss = np.maximum(std, 1e-12)
    skew = np.mean(c**3, 0) / ss**3
    raw4 = np.mean(c**4, 0) / ss**4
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


def femc_fixed(x0, sig, propagator, seconds, n=47, seed=7,
               beta0=0.0, sig_beta=0.0, nominal=None, return_final=False):
    """Propagate a fixed n-node ensemble with no restarts.

    Parameters
    ----------
    propagator : callable(states, betas, seconds) -> (n, 6)
        Accepts an (n, 6) array of Moon-centered J2000 states, an (n,)
        array of SRP scales, and a duration in seconds, and returns the
        final states.
    seconds : total propagation time
    nominal : optional (6,) nominal final state for the mean-offset
    return_final : if true, also store the initial and final ensembles
        under ``initial`` and ``final``.
    """
    states, betas = make_ensemble(
        x0, sig, n=n, seed=seed, beta0=beta0, sig_beta=sig_beta
    )
    final = np.asarray(propagator(states, betas, seconds), dtype=float)
    if final.shape != states.shape:
        raise ValueError("propagator must return an array of shape (n, 6)")
    result = moments(final, nominal)
    if return_final:
        result["initial"] = states
        result["final"] = final
        result["betas"] = betas
    return result


def _perilune_radius(states, mu=MOON_GM_KM3_S2):
    """Osculating perilune radius (km) of each Moon-centered state."""
    pos = states[:, :3]
    vel = states[:, 3:]
    r = np.linalg.norm(pos, axis=1)
    v2 = np.sum(vel * vel, axis=1)
    energy = 0.5 * v2 - mu / np.maximum(r, 1e-12)
    h = np.linalg.norm(np.cross(pos, vel), axis=1)
    # e² = 1 + 2 ε h² / μ²
    e2 = 1.0 + 2.0 * energy * h * h / (mu * mu)
    bound = (energy < 0.0) & (e2 >= 0.0) & (e2 < 1.0)
    sma = np.full(len(states), np.nan)
    sma[bound] = -mu / (2.0 * energy[bound])
    ecc = np.sqrt(np.clip(e2, 0.0, None))
    rp = np.full(len(states), -np.inf)
    rp[bound] = sma[bound] * (1.0 - ecc[bound])
    return rp


def _cornish_fisher_restart(
    states,
    re=MOON_RADIUS_KM,
    alt_min=0.0,
    alt_max=None,
    mu=MOON_GM_KM3_S2,
    check_perilune=True,
):
    """Moment-matched redraw in whitened space with a mild Cornish-Fisher adjustment.

    Rejects the redraw if any node falls outside the altitude window, or
    (when ``check_perilune`` is true) if any osculating orbit is unbound
    or has perilune below ``re + alt_min``.
    """
    mean = states.mean(0)
    c = states - mean
    # Scale by the current marginal std before the covariance factorisation.
    # Position in km and velocity in km/s otherwise make the covariance
    # too ill-conditioned for a stable Cholesky whitening.
    scale = np.maximum(states.std(0, ddof=0), 1e-15)
    y = c / scale
    cov = np.cov(y.T, ddof=0)
    # The propagated cloud is nearly rank-deficient: position and velocity
    # become strongly correlated. A small ridge keeps the Cholesky factor
    # from amplifying the Cornish-Fisher step along those thin directions.
    cov = cov + np.eye(6) * 1e-6
    try:
        L = np.linalg.cholesky(cov)
        w = np.linalg.solve(L, y.T).T
    except np.linalg.LinAlgError:
        return states

    for j in range(6):
        zj = w[:, j]
        k = np.clip(np.mean(zj**4) - 3.0, -0.5, 1.0)
        zj = zj + (k / 24.0) * (zj**3 - 3.0 * zj)
        zj -= zj.mean()
        s = zj.std()
        if s > 1e-9:
            zj /= s
        w[:, j] = zj

    new = mean + (w @ L.T) * scale
    alts = np.linalg.norm(new[:, :3], axis=1) - re
    if alts.min() < alt_min:
        return states
    if alt_max is not None and alts.max() > alt_max:
        return states
    if check_perilune:
        rp = _perilune_radius(new, mu=mu)
        if np.any(rp < re + alt_min):
            return states
    # Independent Cornish-Fisher updates on a nearly rank-deficient orbital
    # cloud can create a Cartesian outlier even when the covariance is kept.
    # Reject that redraw and keep the propagated nodes.
    def _max_abs_z(cloud):
        centred = cloud - cloud.mean(0)
        spread = np.maximum(cloud.std(0, ddof=0), 1e-15)
        return np.max(np.abs(centred / spread))

    if _max_abs_z(new) > _max_abs_z(states) + 1e-12:
        return states
    return new


def femc_restart(x0, sig, propagator, seconds, chunk=3600.0, n=47, seed=7,
                 beta0=0.0, sig_beta=0.0, nominal=None,
                 alt_min=0.0, alt_max=None, re=MOON_RADIUS_KM,
                 mu=MOON_GM_KM3_S2, check_perilune=True, return_final=False):
    """Propagate with periodic Cornish-Fisher restarts every ``chunk`` seconds.

    The SRP scales are held fixed across restarts. Only the Cartesian
    state is reshaped. Defaults use the lunar radius and a surface
    altitude floor; there is no upper altitude cap unless ``alt_max`` is
    set. Prefer :func:`femc_fixed` unless a restart is specifically needed.
    """
    if chunk <= 0 or not np.isfinite(chunk):
        raise ValueError("chunk must be positive and finite")
    if seconds < 0 or not np.isfinite(seconds):
        raise ValueError("seconds must be finite and nonnegative")

    states, betas = make_ensemble(
        x0, sig, n=n, seed=seed, beta0=beta0, sig_beta=sig_beta
    )
    if seconds == 0:
        result = moments(states, nominal)
        if return_final:
            result["final"] = states
            result["betas"] = betas
            result["n_chunks"] = 0
        return result

    n_chunks = max(1, int(round(seconds / chunk)))
    dt = seconds / n_chunks
    for k in range(n_chunks):
        states = np.asarray(propagator(states, betas, dt), dtype=float)
        if k < n_chunks - 1:
            states = _cornish_fisher_restart(
                states, re=re, alt_min=alt_min, alt_max=alt_max,
                mu=mu, check_perilune=check_perilune,
            )
    result = moments(states, nominal)
    if return_final:
        result["final"] = states
        result["betas"] = betas
        result["n_chunks"] = n_chunks
    return result


def _apply_srp_beta(orb, beta):
    """Set the static and stochastic SRP scale on a model dictionary."""
    srp = orb["sat"]["srp"]
    area = float(srp["A"])
    mass = float(srp["m"])
    if area <= 0 or mass <= 0:
        raise ValueError("SRP area and mass must be positive")
    beta = float(beta)
    srp["beta"] = beta
    srp["CR"] = beta * mass / area


def _propagate_one(state, beta, seconds, orb, t0, tstep, options, apply_srp):
    local = copy.deepcopy(orb)
    if apply_srp:
        if beta is None:
            raise ValueError("apply_srp requires a per-node SRP scale")
        _apply_srp_beta(local, beta)
    runner_opts = dict(options or {})
    runner_opts["tstep"] = float(tstep)
    runner = LunarOrbitPropagator(t0, state, runner_opts)
    # Pass tref explicitly so a leftover orb['seq']['Time'] cannot override t0.
    _, traj = runner.propagate(local, tref=float(t0), tspan=float(seconds))
    return traj[-1]


def _worker_propagate(payload):
    state, beta, seconds, orb, t0, tstep, options, apply_srp = payload
    with kernels():
        return _propagate_one(
            state, beta, seconds, orb, t0, tstep, options, apply_srp
        )


def propagate_ensemble(
    states,
    seconds,
    *,
    orb,
    t0,
    betas=None,
    apply_srp=False,
    tstep=None,
    options=None,
    workers=1,
):
    """Propagate an (n, 6) ensemble with this package's inertial force model.

    Parameters
    ----------
    states : (n, 6) Moon-centered J2000 states in km and km/s
    seconds : duration in seconds
    orb : model dictionary from ``LoadModel`` / ``LoadState``
    t0 : start epoch, ET seconds past J2000
    betas : optional (n,) SRP scales ``CR * A / m`` in m²/kg
    apply_srp : if true, apply ``betas`` to each node. Leave false to keep
        the model SRP unchanged (the Fast ELFO model has SRP off).
    tstep : output interval. Defaults to ``seconds`` so only the endpoints
        are stored.
    options : extra ``LunarOrbitPropagator`` options
    workers : serial when 1; otherwise a spawn process pool. SPICE state
        is process-wide, so each worker loads the packaged kernels itself.

    Returns
    -------
    (n, 6) final states
    """
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 6:
        raise ValueError("states must have shape (n, 6)")
    if not np.isfinite(states).all():
        raise ValueError("states must be finite")
    seconds = float(seconds)
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("seconds must be finite and nonnegative")
    n = len(states)
    if apply_srp:
        if betas is None:
            raise ValueError("betas are required when apply_srp is true")
        betas = np.asarray(betas, dtype=float)
        if betas.shape != (n,) or not np.isfinite(betas).all():
            raise ValueError("betas must be a finite array of length n")
    else:
        betas = np.full(n, np.nan)

    if seconds == 0:
        return states.copy()

    if tstep is None:
        tstep = seconds
    workers = int(workers)
    if workers < 1:
        raise ValueError("workers must be at least 1")

    payloads = [
        (states[i], None if not apply_srp else float(betas[i]),
         seconds, orb, float(t0), float(tstep), options, apply_srp)
        for i in range(n)
    ]

    if workers == 1:
        out = np.empty((n, 6))
        with kernels():
            for i, payload in enumerate(payloads):
                out[i] = _propagate_one(*payload)
        return out

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        finals = list(pool.map(_worker_propagate, payloads))
    return np.asarray(finals, dtype=float)


def make_lunar_propagator(
    orb,
    t0,
    *,
    apply_srp=False,
    tstep=None,
    options=None,
    workers=1,
):
    """Return a FEMC propagator ``(states, betas, seconds) -> (n, 6)``.

    The callable uses :func:`propagate_ensemble` and this package's
    Moon-centered J2000 dynamics. Successive calls advance the start
    epoch by the requested duration, so restart chunks continue from the
    absolute time reached by the previous chunk.
    """
    epoch = {"t0": float(t0)}

    def propagator(states, betas, seconds):
        final = propagate_ensemble(
            states, seconds, orb=orb, t0=epoch["t0"], betas=betas,
            apply_srp=apply_srp, tstep=tstep, options=options, workers=workers,
        )
        epoch["t0"] += float(seconds)
        return final

    return propagator
