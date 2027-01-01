"""Batched propagation of many independent cislunar trajectories.

The ephemeris force model in :mod:`cislunar_propagator.forces` calls SPICE
and is not resident on a GPU. This module integrates dynamics that vectorize
across a batch:

* ``cr3bp`` — Earth–Moon circular restricted three-body problem, in the same
  normalized rotating frame and mass parameter as :func:`propagate_cr3bp`.
* ``lunar_j2`` — Moon-centered two-body plus the zonal J2 acceleration, in
  km and km/s. It is an ensemble model, not a substitute for ``Fast`` or
  ``Ref``.

JAX evaluates the whole batch in one compiled scan and uses a GPU when one
is visible. Without JAX, or with ``backend="numpy"``, the same fixed-step
RK4 runs as a vectorized NumPy loop on the CPU. Both paths use float64.
"""

from __future__ import annotations

import numpy as np

from .cr3bp import MU

MOON_GM_KM3_S2 = 4902.800066
MOON_RADIUS_KM = 1738.0
# Unnormalized J2 consistent with GRAIL-scale lunar C20.
MOON_J2 = 2.0330530e-4

_DYNAMICS = ("cr3bp", "lunar_j2")
_DEFAULT_MAX_STEP = {"cr3bp": 5.0e-4, "lunar_j2": 10.0}


def propagate_batch(
    states0,
    duration,
    step,
    *,
    dynamics="cr3bp",
    mu=MU,
    gm=MOON_GM_KM3_S2,
    j2=MOON_J2,
    radius=MOON_RADIUS_KM,
    max_step=None,
    backend="auto",
    device="auto",
):
    """Propagate a batch of independent six-vectors on one time grid.

    Parameters
    ----------
    states0 :
        Initial conditions, shape ``(6,)`` or ``(N, 6)``. CR3BP states are
        dimensionless LU and LU/TU. Lunar J2 states are km and km/s.
    duration :
        Span after the initial epoch. CR3BP time is in TU; lunar J2 time is
        in seconds. Zero returns the initial states only.
    step :
        Positive output spacing in the same time unit. The initial epoch and
        the final epoch are always included.
    dynamics :
        ``"cr3bp"`` or ``"lunar_j2"``.
    mu, gm, j2, radius :
        Earth–Moon mass parameter, or lunar GM (km³/s²), unnormalized J2 and
        reference radius (km).
    max_step :
        Largest internal RK4 step. Defaults to ``5e-4`` TU or ``10`` s.
    backend :
        ``"auto"`` uses JAX when it imports, otherwise NumPy. ``"jax"`` and
        ``"numpy"`` select one implementation.
    device :
        JAX placement: ``"auto"`` prefers a GPU, otherwise CPU. Ignored by
        the NumPy backend.

    Returns
    -------
    times : ndarray, shape (T,)
    states : ndarray, shape (N, T, 6)
    info : dict
        ``backend``, ``device``, ``dynamics`` and ``max_step``.
    """
    dynamics = _check_dynamics(dynamics)
    states = _as_batch(states0)
    times = _output_times(duration, step)
    if max_step is None:
        max_step = _DEFAULT_MAX_STEP[dynamics]
    max_step = float(max_step)
    if not np.isfinite(max_step) or max_step <= 0.0:
        raise ValueError("max_step must be positive and finite")

    rhs = _rhs_factory(dynamics, mu=float(mu), gm=float(gm), j2=float(j2), radius=float(radius))
    chosen, device_name, propagate = _select_backend(backend, device)
    if times.size == 1:
        propagated = states.copy()[:, None, :]
    else:
        propagated = propagate(states, times, rhs, max_step)

    info = {
        "backend": chosen,
        "device": device_name,
        "dynamics": dynamics,
        "max_step": max_step,
    }
    return times, np.asarray(propagated, dtype=float), info


def _check_dynamics(dynamics):
    name = str(dynamics).lower()
    if name not in _DYNAMICS:
        raise ValueError(f"dynamics must be one of {', '.join(_DYNAMICS)}")
    return name


def _as_batch(states0):
    states = np.asarray(states0, dtype=float)
    if states.shape == (6,):
        states = states.reshape(1, 6)
    if states.ndim != 2 or states.shape[1] != 6 or not np.isfinite(states).all():
        raise ValueError("states0 must be a finite six-vector or an (N, 6) batch")
    return states


def _output_times(duration, step):
    duration = float(duration)
    step = float(step)
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError("duration must be finite and nonnegative")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be positive and finite")
    if duration == 0.0:
        return np.zeros(1, dtype=float)
    n_steps = int(np.floor(duration / step + 1e-12))
    times = step * np.arange(n_steps + 1, dtype=float)
    tol = max(1e-9, 10.0 * np.finfo(float).eps * max(duration, 1.0))
    if duration - times[-1] > tol:
        times = np.append(times, duration)
    else:
        times[-1] = duration
    return times


def _internal_steps(times, max_step):
    """Uniform RK4 steps that land exactly on every output epoch."""
    steps = []
    sample_after = []
    count = 0
    for start, stop in zip(times[:-1], times[1:]):
        span = float(stop - start)
        n_sub = max(1, int(np.ceil(span / max_step - 1e-12)))
        step = span / n_sub
        steps.extend([step] * n_sub)
        count += n_sub
        sample_after.append(count)
    return np.asarray(steps, dtype=float), np.asarray(sample_after, dtype=int)


def _rhs_factory(dynamics, *, mu, gm, j2, radius):
    if dynamics == "cr3bp":
        if not np.isfinite(mu) or not 0.0 < mu < 1.0:
            raise ValueError("mu must be a finite Earth–Moon mass parameter in (0, 1)")

        def rhs(xp, t, y):
            del t
            x = y[..., 0]
            yy = y[..., 1]
            z = y[..., 2]
            vx = y[..., 3]
            vy = y[..., 4]
            vz = y[..., 5]
            r1 = xp.maximum(xp.sqrt((x + mu) ** 2 + yy**2 + z**2), 1e-12)
            r2 = xp.maximum(xp.sqrt((x - (1.0 - mu)) ** 2 + yy**2 + z**2), 1e-12)
            r1_3 = r1**3
            r2_3 = r2**3
            ax = (
                2.0 * vy
                + x
                - (1.0 - mu) * (x + mu) / r1_3
                - mu * (x - (1.0 - mu)) / r2_3
            )
            ay = -2.0 * vx + yy - (1.0 - mu) * yy / r1_3 - mu * yy / r2_3
            az = -(1.0 - mu) * z / r1_3 - mu * z / r2_3
            return xp.stack((vx, vy, vz, ax, ay, az), axis=-1)

        return rhs

    if not all(np.isfinite(v) and v > 0.0 for v in (gm, radius)):
        raise ValueError("lunar GM and radius must be positive and finite")
    if not np.isfinite(j2) or j2 < 0.0:
        raise ValueError("J2 must be finite and nonnegative")

    def rhs(xp, t, y):
        del t
        pos = y[..., :3]
        vel = y[..., 3:]
        r2 = xp.sum(pos * pos, axis=-1)
        r = xp.maximum(xp.sqrt(r2), 1e-12)
        factor = 1.5 * j2 * gm * radius**2 / r**5
        z2 = pos[..., 2] ** 2
        radial = 1.0 - 5.0 * z2 / r2
        j2_xy = -factor[..., None] * pos[..., :2] * radial[..., None]
        j2_z = (-factor * pos[..., 2] * (3.0 - 5.0 * z2 / r2))[..., None]
        acc = -gm * pos / (r**3)[..., None] + xp.concatenate((j2_xy, j2_z), axis=-1)
        return xp.concatenate((vel, acc), axis=-1)

    return rhs


def _rk4(xp, rhs, t, y, h):
    k1 = rhs(xp, t, y)
    k2 = rhs(xp, t + 0.5 * h, y + 0.5 * h * k1)
    k3 = rhs(xp, t + 0.5 * h, y + 0.5 * h * k2)
    k4 = rhs(xp, t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _select_backend(backend, device):
    name = str(backend).lower()
    if name not in ("auto", "jax", "numpy"):
        raise ValueError("backend must be auto, jax, or numpy")
    if name in ("auto", "jax"):
        try:
            import jax
            import jax.numpy as jnp
        except ImportError:
            if name == "jax":
                raise ImportError(
                    "backend='jax' requires JAX. Install the gpu extra: "
                    "pip install 'cislunar-propagator[gpu]'"
                ) from None
        else:
            jax.config.update("jax_enable_x64", True)
            placed = _jax_device(jax, device)
            return "jax", placed.platform, _jax_runner(jax, jnp, placed)
    if str(device).lower() not in ("auto", "cpu"):
        raise ValueError("NumPy backend only runs on cpu")
    return "numpy", "cpu", _numpy_runner


def _jax_device(jax, device):
    choice = str(device).lower()
    if choice == "auto":
        gpus = [item for item in jax.devices() if item.platform == "gpu"]
        return gpus[0] if gpus else jax.devices()[0]
    try:
        matched = [item for item in jax.devices() if item.platform == choice]
    except RuntimeError as exc:
        raise ValueError(f"JAX has no {choice!r} device") from exc
    if not matched:
        raise ValueError(f"JAX has no {choice!r} device")
    return matched[0]


def _numpy_runner(states, times, rhs, max_step):
    steps, sample_after = _internal_steps(times, max_step)
    y = states
    t = float(times[0])
    stored = {0: y}
    cursor = 0
    wanted = set(sample_after.tolist())
    for h in steps:
        y = _rk4(np, rhs, t, y, float(h))
        t += float(h)
        cursor += 1
        if cursor in wanted:
            stored[cursor] = y
    out = np.empty((states.shape[0], times.size, 6), dtype=float)
    out[:, 0] = states
    for column, index in enumerate(sample_after, start=1):
        out[:, column] = stored[int(index)]
    return out


def _jax_runner(jax, jnp, placed):
    def run(states, times, rhs, max_step):
        steps, sample_after = _internal_steps(times, max_step)

        def advance(y, t, h, n_sub):
            def body(carry, _):
                time, state = carry
                state = _rk4(jnp, rhs, time, state, h)
                return (time + h, state), None

            (_, state), _ = jax.lax.scan(body, (t, y), None, length=n_sub)
            return state

        compiled = jax.jit(advance, static_argnames=("n_sub",))
        y = jnp.asarray(states)
        t = jnp.asarray(times[0])
        columns = [y]
        offset = 0
        with jax.default_device(placed):
            for stop in sample_after:
                width = int(stop) - offset
                h = jnp.asarray(steps[offset])
                y = compiled(y, t, h, width)
                t = t + h * width
                columns.append(y)
                offset = int(stop)
        return np.asarray(jnp.stack(columns, axis=1))

    return run
