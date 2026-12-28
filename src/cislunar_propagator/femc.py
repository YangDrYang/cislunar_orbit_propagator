"""Fixed-size Ensemble Moment Closure for lunar and cislunar uncertainty.

FEMC-fixed draws a 47-node ensemble that matches the initial mean and
diagonal covariance, propagates every node through the nonlinear dynamics
with no restarts, and reports the sample mean, standard deviation,
skewness, raw fourth moment and excess kurtosis.

States follow this package: Moon-centered J2000, kilometres and km/s.
There is no atmospheric drag. An optional per-node solar-radiation
scale ``beta = CR * A / m`` (m²/kg) replaces the drag coefficient used
in the original Earth-orbit implementation.

The restart variant redraws the ensemble so it matches the current
mean, covariance, and per-axis skewness and kurtosis. The earlier
forward Cornish-Fisher map is not used: that map assumes a Gaussian
input and amplifies tails that are already kurtotic. A redraw is
rejected when any node is below a minimum altitude, above an optional
maximum altitude, or on an unbound or impacting osculating orbit about
the Moon. FEMC-fixed remains the primary method; restarts can
accumulate mean drift over long arcs.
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
    Returns a dict with keys: mean, std, skew, raw4, exkurt, the
    bias-corrected sample skewness ``skew_g1`` and excess kurtosis
    ``exkurt_g2``, and optionally mean_offset when ``nominal`` is given.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] < 1:
        raise ValueError("samples must have shape (n, d)")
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
        "skew_g1": _g1(samples),
        "exkurt_g2": _g2(samples),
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
    _reset_propagator(propagator)
    final = np.asarray(propagator(states, betas, seconds), dtype=float)
    if final.shape != states.shape:
        raise ValueError("propagator must return an array of shape (n, 6)")
    result = moments(final, nominal)
    if return_final:
        result["initial"] = states
        result["final"] = final
        result["betas"] = betas
    return result


def _g1(states):
    """Bias-corrected sample skewness G1 for each column."""
    n = len(states)
    if n < 3:
        return np.full(states.shape[1], np.nan)
    centered = states - states.mean(0)
    m2 = np.mean(centered**2, axis=0)
    m3 = np.mean(centered**3, axis=0)
    g1 = np.divide(m3, m2**1.5, out=np.zeros_like(m3), where=m2 > 0)
    return np.sqrt(n * (n - 1)) / (n - 2) * g1


def _g2(states):
    """Bias-corrected sample excess kurtosis G2 for each column."""
    n = len(states)
    if n < 4:
        return np.full(states.shape[1], np.nan)
    centered = states - states.mean(0)
    m2 = np.mean(centered**2, axis=0)
    m4 = np.mean(centered**4, axis=0)
    g2 = np.divide(m4, m2**2, out=np.full_like(m4, 3.0), where=m2 > 0) - 3.0
    return ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6.0)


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


def _moment_matched_redraw(states):
    """Redraw nodes so each whitened axis matches the current skew and kurtosis.

    The previous restart applied the forward Cornish-Fisher map
    ``z <- z + (k/24)(z**3 - 3z)`` to nodes that already had excess
    kurtosis ``k``. That map is derived for a Gaussian input, so applying
    it to an already kurtotic sample amplifies the tails. This redraw
    instead builds fourth-order nodes for the measured whitened moments
    and assigns them in the rank order of the current sample, which keeps
    the dependence structure. A second whitening restores the covariance
    after the rank assignment.
    """
    from .fourth_order import fourth_order_axis

    n, dim = states.shape
    mean = states.mean(0)
    scale = np.maximum(states.std(0, ddof=0), 1e-15)
    y = (states - mean) / scale
    cov = np.cov(y.T, ddof=0) + np.eye(dim) * 1e-8
    try:
        factor = np.linalg.cholesky(cov)
        whitened = np.linalg.solve(factor, y.T).T
    except np.linalg.LinAlgError:
        return states

    redrawn = np.empty_like(whitened)
    for j in range(dim):
        column = whitened[:, j]
        centered = column - column.mean()
        spread = centered.std()
        if spread <= 1e-12:
            redrawn[:, j] = column
            continue
        z = centered / spread
        skew = float(np.mean(z**3))
        kurt = float(np.mean(z**4))
        try:
            nodes, _ = fourth_order_axis(
                n, 0.0, 1.0, skew, kurt, allow_reduced_kurtosis=True,
            )
        except (ValueError, RuntimeError):
            redrawn[:, j] = column
            continue
        order = np.argsort(column)
        ranked = np.sort(nodes)
        assigned = np.empty(n)
        assigned[order] = ranked
        redrawn[:, j] = assigned

    redrawn -= redrawn.mean(0)
    redraw_cov = np.cov(redrawn.T, ddof=0) + np.eye(dim) * 1e-8
    try:
        redraw_factor = np.linalg.cholesky(redraw_cov)
        redrawn = np.linalg.solve(redraw_factor, redrawn.T).T
    except np.linalg.LinAlgError:
        return states
    return mean + (redrawn @ factor.T) * scale


def _cornish_fisher_restart(
    states,
    re=MOON_RADIUS_KM,
    alt_min=0.0,
    alt_max=None,
    mu=MOON_GM_KM3_S2,
    check_perilune=True,
):
    """Moment-matched Cartesian redraw.

    The name is kept for callers. The redraw no longer applies the
    forward Cornish-Fisher map. It matches the current mean, covariance,
    and per-axis skewness and kurtosis, then rejects the result if a node
    leaves the altitude window or the redraw creates a larger outlier
    than the propagated cloud.
    """
    new = _moment_matched_redraw(states)
    if states.shape[1] == 7:
        new = new.copy()
        new[:, 6], _ = clip_cr(new[:, 6])
    return _accept_redraw(
        states, new, re=re, alt_min=alt_min, alt_max=alt_max,
        mu=mu, check_perilune=check_perilune,
    )


def _reset_propagator(propagator):
    """Restore a stateful lunar propagator to its original start epoch."""
    reset = getattr(propagator, "reset", None)
    if callable(reset):
        reset()


def _element_restart(
    states,
    re=MOON_RADIUS_KM,
    alt_min=0.0,
    alt_max=None,
    mu=MOON_GM_KM3_S2,
    check_perilune=True,
):
    """Moment-matched redraw in modified equinoctial elements.

    ``L`` is unwrapped about the ensemble circular mean. A 7-D cloud
    keeps ``Cr`` as the last coordinate, so the whitening includes the
    state-``Cr`` correlation. The redraw matches the current element
    mean, covariance, skewness and kurtosis. Conversion failures and
    lunar bound violations keep the propagated nodes.
    """
    from .elements import (
        cartesian7_to_mee_cr,
        cartesian_to_mee,
        mee_cr_to_cartesian7,
        mee_to_cartesian,
        unwrap_true_longitude,
    )

    states = np.asarray(states, dtype=float)
    try:
        if states.shape[1] == 7:
            elements = cartesian7_to_mee_cr(states, mu=mu)
            redrawn = _moment_matched_redraw(elements)
            new = mee_cr_to_cartesian7(redrawn, mu=mu)
            new[:, 6], _ = clip_cr(new[:, 6])
        elif states.shape[1] == 6:
            elements = unwrap_true_longitude(cartesian_to_mee(states, mu=mu))
            redrawn = _moment_matched_redraw(elements)
            new = mee_to_cartesian(redrawn, mu=mu)
        else:
            return states
    except (ValueError, np.linalg.LinAlgError):
        return states
    if not np.isfinite(new).all():
        return states
    return _accept_redraw(
        states, new, re=re, alt_min=alt_min, alt_max=alt_max,
        mu=mu, check_perilune=check_perilune,
    )


def _accept_redraw(
    states,
    new,
    re=MOON_RADIUS_KM,
    alt_min=0.0,
    alt_max=None,
    mu=MOON_GM_KM3_S2,
    check_perilune=True,
):
    if states.shape[1] >= 3:
        alts = np.linalg.norm(new[:, :3], axis=1) - re
        if alts.min() < alt_min:
            return states
        if alt_max is not None and alts.max() > alt_max:
            return states
        if check_perilune and states.shape[1] >= 6:
            rp = _perilune_radius(new[:, :6], mu=mu)
            if np.any(rp < re + alt_min):
                return states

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
                 mu=MOON_GM_KM3_S2, check_perilune=True, return_final=False,
                 space="cartesian"):
    """Propagate with periodic moment-matched restarts every ``chunk`` seconds.

    ``space`` is ``"cartesian"`` or ``"elements"``. The element restart
    whitens modified equinoctial coordinates ``(p, f, g, h, k, L)``.
    The SRP scales are held fixed across 6-D restarts. Defaults use the
    lunar radius and a surface altitude floor; there is no upper altitude
    cap unless ``alt_max`` is set. Prefer :func:`femc_fixed` unless a
    restart is specifically needed.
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

    if space not in {"cartesian", "elements"}:
        raise ValueError("space must be 'cartesian' or 'elements'")
    restart = _element_restart if space == "elements" else _cornish_fisher_restart
    _reset_propagator(propagator)
    n_chunks = max(1, int(round(seconds / chunk)))
    dt = seconds / n_chunks
    n_rejected = 0
    for k in range(n_chunks):
        states = np.asarray(propagator(states, betas, dt), dtype=float)
        if k < n_chunks - 1:
            redrawn = restart(
                states, re=re, alt_min=alt_min, alt_max=alt_max,
                mu=mu, check_perilune=check_perilune,
            )
            if redrawn is states or np.array_equal(redrawn, states):
                n_rejected += 1
            states = redrawn
    result = moments(states, nominal)
    if return_final:
        result["final"] = states
        result["betas"] = betas
        result["n_chunks"] = n_chunks
        result["n_rejected"] = n_rejected
        result["space"] = space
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
    absolute time reached by the previous chunk. Call ``propagator.reset()``
    before reusing the same object for an independent run that should
    start at the original epoch. :func:`femc_fixed`, :func:`femc_restart`
    and :func:`~cislunar_propagator.house.house_predict` reset a
    propagator that provides ``reset``.
    """
    origin = float(t0)
    epoch = {"t0": origin}

    def propagator(states, betas, seconds):
        final = propagate_ensemble(
            states, seconds, orb=orb, t0=epoch["t0"], betas=betas,
            apply_srp=apply_srp, tstep=tstep, options=options, workers=workers,
        )
        epoch["t0"] += float(seconds)
        return final

    def reset():
        epoch["t0"] = origin

    propagator.reset = reset
    propagator.current_t0 = lambda: epoch["t0"]
    return propagator


CR_MIN = 1.0
CR_MAX = 2.0
AREA_TO_MASS_M2_KG = 0.02


def clip_cr(cr, cr_min=CR_MIN, cr_max=CR_MAX):
    """Clip reflectivity into ``[cr_min, cr_max]`` and count the changes."""
    cr = np.asarray(cr, dtype=float)
    clipped = np.clip(cr, cr_min, cr_max)
    return clipped, int(np.count_nonzero(clipped != cr))


def _propagate_one_7d(state7, seconds, orb, t0, tstep, options, area_to_mass, sample_dts=None):
    state7 = np.asarray(state7, dtype=float)
    cr = float(np.clip(state7[6], CR_MIN, CR_MAX))
    local = copy.deepcopy(orb)
    local["sat"]["srp"]["A"] = float(area_to_mass) * float(local["sat"]["srp"]["m"])
    local["sat"]["srp"]["CR"] = cr
    local["sat"]["srp"]["beta"] = cr * float(area_to_mass)
    runner_opts = dict(options or {})
    runner_opts["tstep"] = float(tstep)
    runner = LunarOrbitPropagator(t0, state7[:6], runner_opts)
    if sample_dts is None:
        _, traj = runner.propagate(local, tref=float(t0), tspan=float(seconds))
        out = np.empty(7)
        out[:6] = traj[-1]
        out[6] = cr
        return out
    times = float(t0) + np.asarray(sample_dts, dtype=float)
    traj, _ = runner._integrate(local, times, state7[:6], None, False)
    out = np.empty((len(times), 7))
    out[:, :6] = traj
    out[:, 6] = cr
    return out


def _worker_propagate_7d(payload):
    with kernels():
        return _propagate_one_7d(*payload)


def propagate_ensemble_7d(
    states,
    seconds,
    *,
    orb,
    t0,
    area_to_mass=AREA_TO_MASS_M2_KG,
    tstep=None,
    options=None,
    workers=1,
    sample_dts=None,
):
    """Propagate (n, 7) states ``[r, v, Cr]`` with SRP and lunar shadow.

    ``Cr`` is held constant. Area-to-mass is in m²/kg. The force model
    should be the Ref model, which already includes SRP and eclipse.
    If ``sample_dts`` is given, return the trajectory at those offsets
    from ``t0`` with shape ``(n, n_times, 7)``.
    """
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 7:
        raise ValueError("states must have shape (n, 7)")
    seconds = float(seconds)
    if sample_dts is not None:
        sample_dts = np.asarray(sample_dts, dtype=float)
    if seconds == 0:
        out = states.copy()
        out[:, 6], _ = clip_cr(out[:, 6])
        if sample_dts is None:
            return out
        return np.repeat(out[:, None, :], len(sample_dts), axis=1)
    if tstep is None:
        tstep = seconds
    payloads = [
        (states[i], seconds, orb, float(t0), float(tstep), options,
         float(area_to_mass), sample_dts)
        for i in range(len(states))
    ]
    if workers == 1:
        with kernels():
            finals = [_propagate_one_7d(*payload) for payload in payloads]
        return np.asarray(finals, dtype=float)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as pool:
        finals = list(pool.map(_worker_propagate_7d, payloads))
    return np.asarray(finals, dtype=float)


def make_lunar_propagator_7d(orb, t0, *, area_to_mass=AREA_TO_MASS_M2_KG, workers=1, options=None):
    """Return a 7-D propagator ``(states, betas, seconds) -> (n, 7)``.

    ``Cr`` is taken from the seventh state component. ``betas`` is
    ignored. Successive calls advance the epoch; call ``reset()`` before
    an independent reuse.
    """
    origin = float(t0)
    epoch = {"t0": origin}

    def propagator(states, betas, seconds):
        final = propagate_ensemble_7d(
            states, seconds, orb=orb, t0=epoch["t0"],
            area_to_mass=area_to_mass, options=options, workers=workers,
        )
        epoch["t0"] += float(seconds)
        return final

    def reset():
        epoch["t0"] = origin

    propagator.reset = reset
    propagator.current_t0 = lambda: epoch["t0"]
    return propagator


def femc_restart_7d(
    states,
    propagator,
    seconds,
    chunk=3600.0,
    nominal=None,
    space="cartesian",
    alt_min=0.0,
    alt_max=None,
    re=MOON_RADIUS_KM,
    mu=MOON_GM_KM3_S2,
    check_perilune=True,
    return_final=False,
):
    """Restart a 7-D ``[r, v, Cr]`` ensemble.

    Both Cartesian and element restarts include ``Cr`` in the whitening,
    so the state-``Cr`` correlation is kept. ``Cr`` is clipped to
    ``[1, 2]`` after each accepted redraw.
    """
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 7:
        raise ValueError("states must have shape (n, 7)")
    if chunk <= 0 or not np.isfinite(chunk):
        raise ValueError("chunk must be positive and finite")
    if seconds < 0 or not np.isfinite(seconds):
        raise ValueError("seconds must be finite and nonnegative")
    if space not in {"cartesian", "elements"}:
        raise ValueError("space must be 'cartesian' or 'elements'")

    states = states.copy()
    states[:, 6], _ = clip_cr(states[:, 6])
    betas = np.zeros(len(states))
    if seconds == 0:
        result = moments(states, nominal)
        if return_final:
            result["final"] = states
            result["n_chunks"] = 0
            result["n_rejected"] = 0
        return result

    restart = _element_restart if space == "elements" else _cornish_fisher_restart
    _reset_propagator(propagator)
    n_chunks = max(1, int(round(seconds / chunk)))
    dt = seconds / n_chunks
    n_rejected = 0
    for k in range(n_chunks):
        states = np.asarray(propagator(states, betas, dt), dtype=float)
        states[:, 6], _ = clip_cr(states[:, 6])
        if k < n_chunks - 1:
            redrawn = restart(
                states, re=re, alt_min=alt_min, alt_max=alt_max,
                mu=mu, check_perilune=check_perilune,
            )
            if np.array_equal(redrawn, states):
                n_rejected += 1
            states = redrawn
    result = moments(states, nominal)
    if return_final:
        result["final"] = states
        result["n_chunks"] = n_chunks
        result["n_rejected"] = n_rejected
        result["space"] = space
    return result
