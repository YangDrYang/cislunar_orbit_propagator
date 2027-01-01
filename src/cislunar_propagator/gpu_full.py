"""Batched Fast and Ref dynamics for GPU ensembles.

SPICE is sampled on the CPU onto a short time tape: Earth, Sun and Jupiter
barycenter positions, plus the Moon and Earth rotation matrices. The ensemble
is then integrated with SciPy's DOP853, the same method and the same default
tolerances as :class:`~cislunar_propagator.orbit_propagator.LunarOrbitPropagator`
(``rtol=1e-10``, ``atol=1e-12``). Every stage evaluates all spacecraft together:

* lunar spherical harmonics (8×8 Fast, 150×150 Ref, AIUB-GRL350B)
* differential Earth harmonics (2×2 Fast, 3×3 Ref, EGM2008)
* Sun and Jupiter as point masses when that mode gives them a nonzero GM
* direct solar radiation pressure with the same lunar-shadow test as ``accelsrp``
* Earth albedo and the lunar relativistic correction when they are enabled

:func:`propagate_full_batch` turns albedo and relativity off and turns SRP on
for both modes. JAX compiles the batch and uses a GPU when one is visible.
Without JAX, or with ``backend="numpy"``, the same formulas run as a
vectorized NumPy loop. Both paths use float64. The step-size controller is
the DOP853 controller; its error norm is the worst member of the batch, so
one orbit cannot loosen the tolerance of another.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.integrate._ivp.rk import DOP853

from .gpu_batch import _as_batch, _jax_device, _output_times, _select_backend
from .kernels import kernels
from .model import LoadModel

_SRP_CR = 1.3
_RTOL = 1e-10
_ATOL = 1e-12
_STATE = 6


def apply_force_switches(model, *, srp=True, albedo=False, relativity=False, cr=_SRP_CR):
    """Set SRP, albedo and relativity on a Fast or Ref model dictionary.

    Turning SRP on writes ``cr`` (default 1.3, the Ref spacecraft coefficient)
    so the Fast model, whose native coefficient is zero, produces a radiation
    acceleration. Albedo is the ``sat['alb']['enabled']`` flag. Relativity is
    the ``sat['rel']`` factor used by the CPU right-hand side.
    """
    cr = float(cr)
    if srp:
        if not np.isfinite(cr) or cr <= 0.0:
            raise ValueError("SRP requires a positive reflection coefficient")
        model["sat"]["srp"]["CR"] = cr
    else:
        model["sat"]["srp"]["CR"] = 0.0
    model["sat"]["srp"]["stochastic"] = False
    area = float(model["sat"]["srp"]["A"])
    mass = float(model["sat"]["srp"]["m"])
    if mass <= 0.0:
        raise ValueError("satellite mass must be positive")
    model["sat"]["srp"]["beta"] = model["sat"]["srp"]["CR"] * area / mass
    model["sat"]["alb"]["enabled"] = bool(albedo)
    model["sat"]["rel"] = 1 if relativity else 0
    return model


def prepare_model(model="Fast", *, srp=True, albedo=False, relativity=False, cr=_SRP_CR):
    """Load ``Fast`` or ``Ref`` and apply :func:`apply_force_switches`."""
    return apply_force_switches(
        LoadModel(model), srp=srp, albedo=albedo, relativity=relativity, cr=cr
    )


class _EnsembleDOP853(DOP853):
    """DOP853 that keeps a separate local-error test for every six-state.

    Stages and the step-size controller are SciPy's. The shared step is
    accepted only when every spacecraft meets ``atol + rtol * abs(y)``,
    using the same embedded 5th/3rd-order estimate as a one-orbit DOP853.
    """

    def __init__(self, fun, t0, y0, t_bound, ensemble_width=_STATE, **kwargs):
        width = int(ensemble_width)
        if width <= 0:
            raise ValueError("ensemble_width must be positive")
        self.ensemble_width = width
        super().__init__(fun, t0, y0, t_bound, **kwargs)
        if self.n % width:
            raise ValueError("state length is not a multiple of ensemble_width")

    def _estimate_error_norm(self, K, h, scale):
        err5 = np.dot(K.T, self.E5) / scale
        err3 = np.dot(K.T, self.E3) / scale
        width = self.ensemble_width
        err5 = np.reshape(err5, (-1, width))
        err3 = np.reshape(err3, (-1, width))
        err5_sq = np.sum(err5 * err5, axis=1)
        err3_sq = np.sum(err3 * err3, axis=1)
        denom = err5_sq + 0.01 * err3_sq
        norms = np.zeros(err5.shape[0], dtype=float)
        positive = denom > 0.0
        norms[positive] = (
            np.abs(h) * err5_sq[positive] / np.sqrt(denom[positive] * width)
        )
        if norms.size == 0:
            return 0.0
        return float(np.max(norms))


def propagate_full_batch(
    states0,
    t0,
    duration_s,
    step_s,
    *,
    model="Fast",
    srp=True,
    albedo=False,
    relativity=False,
    cr=_SRP_CR,
    rtol=_RTOL,
    atol=_ATOL,
    max_step=np.inf,
    ephem_step=5.0,
    backend="auto",
    device="auto",
):
    """Propagate many Moon-centered J2000 states with Fast or Ref forces.

    ``states0`` is km and km/s with shape ``(6,)`` or ``(N, 6)``. ``t0`` is
    ephemeris time in seconds past J2000. ``duration_s`` and ``step_s`` are
    seconds; the initial and final epochs are both returned.

    The integrator is DOP853 with the same default ``rtol`` and ``atol`` as
    :class:`~cislunar_propagator.orbit_propagator.LunarOrbitPropagator`.
    ``max_step`` is the same limit (infinite by default). The defaults switch
    SRP on and switch Earth albedo and relativity off. SPICE is sampled every
    ``ephem_step`` seconds and interpolated inside the right-hand side,
    including on the GPU path. Output times do not constrain the internal steps.

    Returns ``times`` of shape ``(T,)``, ``states`` of shape ``(N, T, 6)``
    and an ``info`` dict with the backend, device, method and the switches used.
    """
    states = _as_batch(states0)
    t0 = float(t0)
    duration_s = float(duration_s)
    max_step = float(max_step)
    ephem_step = float(ephem_step)
    rtol = float(rtol)
    atol = float(atol)
    if not np.isfinite(t0):
        raise ValueError("t0 must be finite")
    if not np.isfinite(duration_s) or duration_s < 0.0:
        raise ValueError("duration_s must be finite and nonnegative")
    if not max_step > 0.0:
        raise ValueError("max_step must be positive")
    if not np.isfinite(ephem_step) or ephem_step <= 0.0:
        raise ValueError("ephem_step must be positive and finite")
    if not (np.isfinite(rtol) and rtol > 0.0 and np.isfinite(atol) and atol > 0.0):
        raise ValueError("rtol and atol must be positive and finite")
    loaded = prepare_model(
        model, srp=srp, albedo=albedo, relativity=relativity, cr=cr
    )
    times = t0 + _output_times(duration_s, step_s)
    with kernels():
        tape = sample_ephemeris(t0, t0 + duration_s, ephem_step)
        if times.size == 1:
            propagated = states.copy()[:, None, :]
            chosen, device_name, _runner = _select_backend(backend, device)
            nfev = 0
        else:
            chosen, device_name, propagated, nfev = _integrate(
                states, times, loaded, tape, max_step, rtol, atol, backend, device
            )
    info = _info(
        chosen, device_name, model, loaded, max_step, ephem_step, rtol, atol, nfev
    )
    return times, np.asarray(propagated, dtype=float), info


def accelerations(t, states, model, *, backend="numpy"):
    """Acceleration of a batch at one ET, in km/s², shape ``(N, 3)``.

    ``states`` includes velocity so the relativistic term can be evaluated.
    SPICE is queried at ``t`` exactly. Kernels are loaded if they are not
    already loaded.
    """
    states = _as_batch(states)
    prepared = _StaticModel(model)
    with kernels():
        tape = sample_ephemeris(float(t), float(t), 1.0)
        chosen, _device, _runner = _select_backend(backend, "auto")
        acc = _accelerations(chosen, float(t), states, prepared, tape)
    return np.asarray(acc, dtype=float)


def sample_ephemeris(t_start, t_end, step):
    """Sample SPICE on ``[t_start, t_end]``. Kernels must already be loaded."""
    import spiceypy as spice

    t_start = float(t_start)
    t_end = float(t_end)
    step = float(step)
    if not np.isfinite([t_start, t_end, step]).all() or step <= 0.0 or t_end < t_start:
        raise ValueError("ephemeris span requires t_end >= t_start and a positive step")
    if t_end == t_start:
        times = np.array([t_start], dtype=float)
    else:
        count = int(np.floor((t_end - t_start) / step + 1e-12))
        times = t_start + step * np.arange(count + 1, dtype=float)
        if t_end - times[-1] > 1e-9:
            times = np.append(times, t_end)
        else:
            times[-1] = t_end
    earth = np.empty((times.size, 3))
    sun = np.empty_like(earth)
    jupiter = np.empty_like(earth)
    moon_rotation = np.empty((times.size, 3, 3))
    earth_rotation = np.empty_like(moon_rotation)
    for i, epoch in enumerate(times):
        earth[i] = spice.spkpos("EARTH", epoch, "J2000", "NONE", "MOON")[0]
        sun[i] = spice.spkpos("SUN", epoch, "J2000", "NONE", "MOON")[0]
        jupiter[i] = spice.spkpos("JUPITER BARYCENTER", epoch, "J2000", "NONE", "MOON")[0]
        moon_rotation[i] = spice.pxform("MOON_PA", "J2000", epoch).T
        earth_rotation[i] = spice.pxform("ITRF93", "J2000", epoch).T
    return {
        "times": times,
        "earth": earth,
        "sun": sun,
        "jupiter": jupiter,
        "moon_rotation": moon_rotation,
        "earth_rotation": earth_rotation,
    }


class _StaticModel:
    """Scalars and coefficient tables copied out of a LoadModel dictionary."""

    def __init__(self, model):
        harmonics = model["prop"]["harmonics"]
        srp = model["sat"]["srp"]
        self.moon_degree = int(harmonics["degree"])
        self.moon_order = int(harmonics["order"])
        self.earth_degree = int(harmonics["degreeE"])
        self.earth_order = int(harmonics["orderE"])
        self.moon_C = np.asarray(harmonics["Cnm"], dtype=float)
        self.moon_S = np.asarray(harmonics["Snm"], dtype=float)
        self.earth_C = np.asarray(harmonics["ECnm"], dtype=float)
        self.earth_S = np.asarray(harmonics["ESnm"], dtype=float)
        self.moon_gm = float(model["centralPlanet"]["GM"])
        self.moon_radius = float(model["centralPlanet"]["RE"])
        self.earth_gm = float(model["Earth"]["GM"])
        self.earth_radius = float(model["Earth"]["RE"])
        self.point_gm = tuple(float(value) for value in model["pointMasses"]["GM"])
        self.cr = float(srp["CR"])
        self.area = float(srp["A"])
        self.mass = float(srp["m"])
        self.albedo = bool(model["sat"]["alb"]["enabled"])
        self.albedo_cr = float(model["sat"]["alb"]["CR"])
        self.relativity = float(model["sat"]["rel"])
        self.c_km_s = float(model["const"]["c"])
        self.luminosity = float(model["const"]["Ls"])


def _info(backend, device, mode, model, max_step, ephem_step, rtol, atol, nfev):
    return {
        "backend": backend,
        "device": device,
        "method": "DOP853",
        "rtol": rtol,
        "atol": atol,
        "nfev": int(nfev),
        "mode": "Ref" if str(mode).lower() == "ref" else "Fast",
        "max_step": max_step,
        "ephem_step": ephem_step,
        "srp": model["sat"]["srp"]["CR"] > 0.0,
        "albedo": bool(model["sat"]["alb"]["enabled"]),
        "relativity": bool(model["sat"]["rel"]),
        "cr": float(model["sat"]["srp"]["CR"]),
        "moon_degree": int(model["prop"]["harmonics"]["degree"]),
        "earth_degree": int(model["prop"]["harmonics"]["degreeE"]),
    }


def _as_xp(array, xp):
    return xp.asarray(np.asarray(array, dtype=float))


def _bind(model, xp):
    model.moon_C = _as_xp(model.moon_C, xp)
    model.moon_S = _as_xp(model.moon_S, xp)
    model.earth_C = _as_xp(model.earth_C, xp)
    model.earth_S = _as_xp(model.earth_S, xp)
    return model


def _tape_arrays(tape, xp):
    return {key: _as_xp(value, xp) for key, value in tape.items()}


def _integrate(states, times, model, tape, max_step, rtol, atol, backend, device):
    chosen, device_name, _runner = _select_backend(backend, device)
    xp = np if chosen == "numpy" else _jax_numpy()
    prepared = _bind(_StaticModel(model), xp)
    geometry = _tape_arrays(tape, xp)
    count = states.shape[0]

    def derivatives(time, state):
        acc = _acceleration_state(xp, time, state, prepared, geometry)
        return xp.concatenate((state[..., 3:], acc), axis=-1)

    if chosen == "numpy":
        def fun(time, flat):
            return np.asarray(derivatives(float(time), flat.reshape(count, _STATE))).ravel()

        solution = _solve(fun, states, times, max_step, rtol, atol)
    else:
        import jax
        jax.config.update("jax_enable_x64", True)
        placed = _jax_device(jax, device)
        with jax.default_device(placed):
            compiled = jax.jit(derivatives)

            def fun(time, flat):
                state = xp.asarray(flat.reshape(count, _STATE))
                return np.asarray(compiled(float(time), state), dtype=float).ravel()

            solution = _solve(fun, states, times, max_step, rtol, atol)
    propagated = solution.y.reshape(count, _STATE, times.size).transpose(0, 2, 1)
    return chosen, device_name, propagated, solution.nfev


def _solve(fun, states, times, max_step, rtol, atol):
    solution = solve_ivp(
        fun, (float(times[0]), float(times[-1])), np.ascontiguousarray(states).ravel(),
        method=_EnsembleDOP853, t_eval=np.ascontiguousarray(times),
        rtol=rtol, atol=atol, max_step=max_step, ensemble_width=_STATE,
    )
    if not solution.success or solution.y.shape[1] != times.size:
        raise RuntimeError(f"Orbit integration failed: {solution.message}")
    return solution


def _jax_numpy():
    import jax.numpy as jnp
    return jnp


def _accelerations(backend, t, states, prepared, tape):
    if backend == "numpy":
        prepared = _bind(prepared, np)
        return _acceleration_state(np, t, states, prepared, _tape_arrays(tape, np))
    import jax

    jax.config.update("jax_enable_x64", True)
    jnp = _jax_numpy()
    prepared = _bind(prepared, jnp)
    geometry = _tape_arrays(tape, jnp)
    y = jnp.asarray(states)

    def eval_acc(time, state):
        return _acceleration_state(jnp, time, state, prepared, geometry)

    return np.asarray(jax.jit(eval_acc)(float(t), y))


def _interp_columns(xp, t, times, values):
    return xp.stack([xp.interp(t, times, values[:, column]) for column in range(values.shape[1])])


def _geometry_at(xp, t, tape):
    times = tape["times"]
    return {
        "earth": _interp_columns(xp, t, times, tape["earth"]),
        "sun": _interp_columns(xp, t, times, tape["sun"]),
        "jupiter": _interp_columns(xp, t, times, tape["jupiter"]),
        "moon_rotation": _interp_columns(xp, t, times, tape["moon_rotation"].reshape(-1, 9)).reshape(3, 3),
        "earth_rotation": _interp_columns(xp, t, times, tape["earth_rotation"].reshape(-1, 9)).reshape(3, 3),
    }


def _acceleration_state(xp, t, y, model, tape):
    pos = y[..., :3]
    geo = _geometry_at(xp, t, tape)
    acc = _harmonic_acceleration(
        xp, pos, geo["moon_rotation"],
        model.moon_degree, model.moon_order,
        model.moon_C, model.moon_S, model.moon_gm, model.moon_radius,
    )
    if model.earth_gm:
        acc = acc + _differential_earth(xp, pos, geo, model)
    centers = (geo["sun"], geo["jupiter"])
    for gm, center in zip(model.point_gm, centers):
        if gm:
            acc = acc + _point_mass(xp, pos, center, gm)
    if model.cr:
        acc = acc + _srp(xp, pos, geo["sun"], model)
    if model.albedo and model.albedo_cr:
        acc = acc + _albedo(xp, pos, geo["earth"], geo["sun"], model)
    if model.relativity:
        acc = acc + _relativity(xp, pos, y[..., 3:], model)
    return acc


def _differential_earth(xp, pos, geo, model):
    earth = geo["earth"]
    direct = _harmonic_acceleration(
        xp, pos - earth, geo["earth_rotation"],
        model.earth_degree, model.earth_order,
        model.earth_C, model.earth_S, model.earth_gm, model.earth_radius,
    )
    lunar = _harmonic_acceleration(
        xp, -earth.reshape(1, 3), geo["earth_rotation"],
        model.earth_degree, model.earth_order,
        model.earth_C, model.earth_S, model.earth_gm, model.earth_radius,
    )
    return direct - lunar


def _point_mass(xp, pos, center, gm):
    relative = pos - center
    center_norm = xp.sqrt(xp.sum(center * center))
    relative_norm = xp.sqrt(xp.sum(relative * relative, axis=-1))
    return gm * (
        -center / center_norm**3
        - relative / relative_norm[..., None]**3
    )


def _srp(xp, pos, sun, model):
    delta = sun - pos
    distance = xp.maximum(xp.sqrt(xp.sum(delta * delta, axis=-1)), 1e-10)
    direction = delta / distance[..., None]
    sun_norm = xp.sqrt(xp.sum(sun * sun))
    radius = xp.sqrt(xp.sum(pos * pos, axis=-1))
    limb = xp.sqrt(xp.maximum(sun_norm**2 - model.moon_radius**2, 0.0))
    cos_eta = limb / sun_norm
    cos_eta_sat = (sun_norm**2 + distance**2 - radius**2) / (2.0 * sun_norm * distance)
    shadow = (cos_eta_sat > cos_eta) & (distance > limb)
    c_m_s = model.c_km_s * 1.0e3
    pressure = model.luminosity / (4.0 * xp.pi * c_m_s * distance**2 * 1.0e6)
    acc = -(pressure * model.area * model.cr * 1.0e-3 / model.mass)[..., None] * direction
    return xp.where(shadow[..., None], xp.zeros_like(acc), acc)


def _albedo(xp, pos, earth, sun, model):
    delta = earth - pos
    distance = xp.maximum(xp.sqrt(xp.sum(delta * delta, axis=-1)), 1e-10)
    direction = delta / distance[..., None]
    sun_earth = xp.sqrt(xp.sum((sun - earth) ** 2))
    earth_norm = xp.sqrt(xp.sum(earth * earth))
    radius = xp.sqrt(xp.sum(pos * pos, axis=-1))
    limb = xp.sqrt(xp.maximum(earth_norm**2 - model.moon_radius**2, 0.0))
    cos_eta = limb / earth_norm
    cos_eta_sat = (earth_norm**2 + distance**2 - radius**2) / (2.0 * earth_norm * distance)
    shadow = (cos_eta_sat > cos_eta) & (distance > limb)
    c_m_s = model.c_km_s * 1.0e3
    solar = model.luminosity / (4.0 * xp.pi * c_m_s * sun_earth**2 * 1.0e6)
    pressure = (solar / 4.0) * model.albedo_cr * (6371.0 / distance) ** 2
    acc = -(pressure * model.area * model.cr / model.mass)[..., None] * direction * 1.0e-3
    return xp.where(shadow[..., None], xp.zeros_like(acc), acc)


def _relativity(xp, pos, vel, model):
    radius = xp.sqrt(xp.sum(pos * pos, axis=-1))
    speed2 = xp.sum(vel * vel, axis=-1)
    radial_velocity = xp.sum(pos * vel, axis=-1)
    gm = model.moon_gm
    scale = model.relativity * gm / (model.c_km_s**2 * radius**3)
    radial = (4.0 * gm / radius - speed2)[..., None] * pos
    along_track = (4.0 * radial_velocity)[..., None] * vel
    return scale[..., None] * (radial + along_track)


def _harmonic_acceleration(xp, pos, rotation, degree, order, cosine, sine, gm, radius):
    """Inertial acceleration, km/s². ``rotation`` maps inertial coordinates to body fixed."""
    if degree == 0:
        distance2 = xp.sum(pos * pos, axis=-1)
        distance = xp.sqrt(distance2)
        return -cosine[0, 0] * gm * pos / (distance2 * distance)[..., None]
    body = pos @ rotation.T
    x = body[..., 0]
    y = body[..., 1]
    z = body[..., 2]
    rho = xp.sqrt(x**2 + y**2)
    distance = xp.maximum(xp.sqrt(rho**2 + z**2), 1e-12)
    latitude = xp.arctan2(z, rho)
    longitude = xp.arctan2(y, x)
    pnm, dpnm = _legendre(xp, degree, order, latitude)
    degrees = xp.arange(degree + 1)
    orders = xp.arange(order + 1)
    c_nm = cosine[: degree + 1, : order + 1]
    s_nm = sine[: degree + 1, : order + 1]
    cos_m = xp.cos(longitude[..., None] * orders)
    sin_m = xp.sin(longitude[..., None] * orders)
    terms = c_nm * cos_m[..., None, :] + s_nm * sin_m[..., None, :]
    weights = (gm / distance[..., None] ** 2) * (radius / distance[..., None]) ** degrees
    summed = xp.sum(pnm * terms, axis=-1)
    radial = -xp.sum(weights * (degrees + 1.0) * summed, axis=-1)
    north = xp.sum(weights * xp.sum(dpnm * terms, axis=-1), axis=-1)
    east_terms = pnm * orders * (
        s_nm * cos_m[..., None, :] - c_nm * sin_m[..., None, :]
    )
    east = xp.sum(weights * xp.sum(east_terms, axis=-1), axis=-1)
    east = east * distance / xp.maximum(rho, 1e-30)
    if order:
        pole = -xp.sign(z) * xp.sum(weights * dpnm[..., 1] * s_nm[:, 1], axis=-1)
    else:
        pole = xp.zeros_like(east)
    east = xp.where(rho == 0.0, pole, east)
    horizontal = (rho * radial - z * north) / distance
    body_acc = xp.stack((
        horizontal * xp.cos(longitude) - east * xp.sin(longitude),
        horizontal * xp.sin(longitude) + east * xp.cos(longitude),
        (z * radial + rho * north) / distance,
    ), axis=-1)
    return body_acc @ rotation


def _put(array, index, value):
    if hasattr(array, "at"):
        return array.at[index].set(value)
    array[index] = value
    return array


def _legendre(xp, degree, order, latitude):
    """Fully normalized Legendre functions for a batch of latitudes, in radians."""
    count = latitude.shape[0]
    pnm = xp.zeros((count, degree + 1, order + 1))
    dpnm = xp.zeros((count, degree + 1, order + 1))
    sine = xp.sin(latitude)
    cosine = xp.cos(latitude)
    pnm = _put(pnm, (slice(None), 0, 0), 1.0)
    if order:
        orders = xp.arange(1, order + 1)
        factors = xp.sqrt((2.0 * orders + 1.0) / (2.0 * orders))
        factors = _put(factors, 0, xp.sqrt(3.0))
        diagonal = xp.cumprod(factors)
        pnm = _put(
            pnm, (slice(None), orders, orders),
            diagonal[None, :] * cosine[:, None] ** orders[None, :],
        )
        dpnm = _put(
            dpnm, (slice(None), orders, orders),
            -orders[None, :] * sine[:, None] * factors[None, :] * pnm[:, orders - 1, orders - 1],
        )
    sub = xp.arange(min(degree, order + 1))
    scale = xp.sqrt(2.0 * sub + 3.0)
    pnm = _put(
        pnm, (slice(None), sub + 1, sub),
        scale[None, :] * sine[:, None] * pnm[:, sub, sub],
    )
    dpnm = _put(
        dpnm, (slice(None), sub + 1, sub),
        scale[None, :] * (
            cosine[:, None] * pnm[:, sub, sub] + sine[:, None] * dpnm[:, sub, sub]
        ),
    )
    for index in range(2, degree + 1):
        orders = xp.arange(min(index - 2, order) + 1)
        ratio = xp.sqrt((2.0 * index + 1.0) / ((index - orders) * (index + orders)))
        recurrence = xp.sqrt(((index + orders - 1.0) * (index - orders - 1.0)) / (2.0 * index - 3.0))
        a = ratio * xp.sqrt(2.0 * index - 1.0)
        b = ratio * recurrence
        previous = pnm[:, index - 1, orders]
        pnm = _put(
            pnm, (slice(None), index, orders),
            a[None, :] * sine[:, None] * previous - b[None, :] * pnm[:, index - 2, orders],
        )
        dpnm = _put(
            dpnm, (slice(None), index, orders),
            a[None, :] * (
                sine[:, None] * dpnm[:, index - 1, orders] + cosine[:, None] * previous
            ) - b[None, :] * dpnm[:, index - 2, orders],
        )
    return pnm, dpnm
