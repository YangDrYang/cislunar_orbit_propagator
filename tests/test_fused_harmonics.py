"""Fused harmonic U, gradient and dU/dt against the previous split evaluation."""

import numpy as np
from numpy.testing import assert_allclose

from cislunar_propagator import LoadModel, LoadState, kernels
from cislunar_propagator.forces.harmonic_fused import fused_harmonic_U_a
from cislunar_propagator.forces.potential import (
    earth_harmonics_U_a_dUdt,
    lunar_harmonics_U_a_dUdt,
    total_potential_U_a_dUdt,
)
import spiceypy as spice


def _rel(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)


def test_fused_kernel_matches_reference_potential():
    with kernels():
        for mode, orbit in (("Fast", "efo"), ("Ref", "llr")):
            model = LoadState(orbit, LoadModel(mode))
            t = model["sat"]["t0"]
            r = model["sat"]["X0iner"][:3]
            harm = model["prop"]["harmonics"]
            E = spice.sxform(model["frame"]["to"], model["frame"]["from"], t)[:3, :3]
            U, a, a_bf = fused_harmonic_U_a(
                r, E, harm["degree"], harm["order"], harm["Cnm"], harm["Snm"],
                model["centralPlanet"]["GM"], model["centralPlanet"]["RE"], False,
            )
            U2, a2, dU = lunar_harmonics_U_a_dUdt(r, t, model)
            assert abs(U - U2) / max(abs(U2), 1e-30) < 1e-14
            assert _rel(a, a2) < 1e-14
            assert np.isfinite(dU)


def test_total_potential_finite_difference():
    with kernels():
        model = LoadState("efo", LoadModel("Fast"))
        t = model["sat"]["t0"]
        r = model["sat"]["X0iner"][:3]
        _, _, dU = total_potential_U_a_dUdt(r, t, model, 0.0)
        dt = 0.05
        Up, _, _ = total_potential_U_a_dUdt(r, t + dt, model, 0.0)
        Um, _, _ = total_potential_U_a_dUdt(r, t - dt, model, 0.0)
        assert abs(dU - (Up - Um) / (2.0 * dt)) < 1e-9


def test_earth_dUdt_finite_difference():
    with kernels():
        model = LoadState("nrho", LoadModel("Ref"))
        t = model["sat"]["t0"]
        r = model["sat"]["X0iner"][:3]
        _, _, dU = earth_harmonics_U_a_dUdt(r, t, model)
        dt = 0.05
        Up, _, _ = earth_harmonics_U_a_dUdt(r, t + dt, model)
        Um, _, _ = earth_harmonics_U_a_dUdt(r, t - dt, model)
        assert abs(dU - (Up - Um) / (2.0 * dt)) < 1e-8
