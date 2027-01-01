"""Moon-centered J2000 equations of motion adapted from prop/prophpop.py."""

import numpy as np
import spiceypy as spice

from .accelalb import accelalb
from .accelharmonic import accelharmonic
from .accelpntmasses import accelpntmasses
from .accelrel import accelrel
from .accelsrp import accelsrp
from .ephem import body_position, evaluation_cache


def _gravity(t, state, model):
    pos = state[:3]
    frame = model["frame"]
    moon, earth = model["centralPlanet"], model["Earth"]
    harmonics = model["prop"]["harmonics"]
    degree, order = harmonics["degree"], harmonics["order"]
    rotation = None
    if degree or order:
        rotation = spice.pxform(frame["from"], frame["to"], t).T
    acc = accelharmonic(
        pos, rotation, degree, order,
        harmonics["Cnm"], harmonics["Snm"], moon["GM"], moon["RE"],
    )

    if earth["GM"]:
        degree_e, order_e = harmonics["degreeE"], harmonics["orderE"]
        rotation = None
        if degree_e or order_e:
            rotation = spice.pxform(frame["fromE"], frame["to"], t).T
        earth_pos = body_position("EARTH", t, frame["to"], "MOON")
        args = (
            rotation, degree_e, order_e,
            harmonics["ECnm"], harmonics["ESnm"], earth["GM"], earth["RE"],
        )
        # Subtract the Moon's acceleration in the same Earth gravity field.
        acc += accelharmonic(pos - earth_pos, *args) - accelharmonic(-earth_pos, *args)

    bodies = model["pointMasses"]
    acc += accelpntmasses(
        pos, bodies["stringName"], bodies["GM"], t, frame["integr"],
        moon["stringName"], model,
    )
    if model["sat"]["rel"]:
        acc += accelrel(
            pos, state[3:6], moon["GM"], model["sat"]["rel"], model["const"]["c"]
        )
    return acc


def _radiation(t, state, model, beta_interp=None):
    sat = model["sat"]
    srp = sat["srp"]
    if srp["stochastic"] and beta_interp is not None:
        # Keep the integrator's intermediate beta values local to this evaluation.
        srp = dict(srp, beta=float(beta_interp(t)))
        sat = dict(sat, srp=srp)
    args = (t, model["frame"]["integr"], model["centralPlanet"]["stringName"], model)
    acc = np.zeros(3)
    if srp["stochastic"] or srp["CR"]:
        acc = accelsrp(state, srp, model["const"], "SUN", *args)
    if sat["alb"]["enabled"]:
        acc += accelalb(state, sat, model["const"], "EARTH", *args)
    return acc


def gravity(t, state, model):
    """Lunar gravity, differential third-body forces and relativity in km/s²."""
    with evaluation_cache():
        return _gravity(t, state, model)


def radiation(t, state, model, beta_interp=None):
    """Solar radiation pressure and optional Earth albedo in km/s²."""
    with evaluation_cache():
        return _radiation(t, state, model, beta_interp)


def prophpop(t, X0, model, beta_interp=None):
    """Return [velocity, acceleration] at ET t for state X0 in km and km/s."""
    with evaluation_cache():
        acc = _gravity(t, X0, model) + _radiation(t, X0, model, beta_interp)
    return np.concatenate((X0[3:6], acc))


def prophpop_fixed_shadow(t, X0, model, illumination):
    """Cartesian RHS with a fixed native-shadow illumination factor."""
    from .shadow import srp_acceleration_fixed
    from .ephem import body_position

    with evaluation_cache():
        acc = _gravity(t, X0, model)
        sat = model["sat"]
        if sat["srp"]["CR"]:
            r_sun = body_position("SUN", t, model["frame"]["integr"], "MOON")
            acc = acc + srp_acceleration_fixed(
                X0[:3], r_sun, sat["srp"], model["const"],
                illumination=illumination,
            )
        if sat["alb"]["enabled"]:
            acc = acc + accelalb(
                X0, sat, model["const"], "EARTH",
                t, model["frame"]["integr"], model["centralPlanet"]["stringName"], model,
            )
    return np.concatenate((X0[3:6], acc))
