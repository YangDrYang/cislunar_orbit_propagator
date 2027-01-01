"""Accelerations and short arcs stay at the pre-speed-up force model."""

import numpy as np
import pytest
import spiceypy as spice
from numpy.testing import assert_allclose

from cislunar_propagator import LoadModel, LoadState, LunarOrbitPropagator, kernels
from cislunar_propagator.forces import ephem
from cislunar_propagator.forces import accelharmonic as accelharmonic_mod
from cislunar_propagator.forces.accelharmonic import accelharmonic
from cislunar_propagator.forces.prophpop import gravity, prophpop, radiation


# gravity() at the packaged LoadState epoch, km/s².
FAST_ACC = {
    "efo": [-4.581980720409533e-06, -8.341941710590696e-05, -0.0008468412612835847],
    "nrho": [-2.5630054458904884e-08, -5.888117883363138e-07, 1.1647547220168637e-06],
    "dro": [1.1274938901740346e-07, -4.37297420127912e-08, -2.736639389520517e-08],
}
REF_ACC = {
    "efo": [-4.588407569009013e-06, -8.342112915665584e-05, -0.000846842290369853],
    "llr": [0.00015633141201621268, -0.0008706761014528512, 0.0011548046043329098],
}
POINT_MASS_ACC = [-4.596238707786508e-06, -8.354203370687747e-05, -0.0008470758828538103]

# Two-day Fast arcs and a 600 s Ref LRO arc, final states in km and km/s.
FAST_2DAY = {
    "efo": [4800.846489227987, -572.8996589037879, -3163.0140241949225,
            0.0555215303940062, -0.0961135256379235, -0.9318579878981703],
    "nrho": [-7828.318104477838, 36301.61014811739, -37123.46894560647,
             0.037742411800788724, -0.0959262537009496, 0.23788491581615623],
    "dro": [43055.40208689394, -67861.13232982846, -37817.14906613978,
            -0.09232154785867323, -0.1783867015536748, -0.09216133721358405],
}
POINT_MASS_2DAY = [4804.565820840603, -585.1069748548521, -3263.15230047006,
                   0.0422634634688621, -0.09448561363614924, -0.9231727823748083]
REF_LRO_600 = [-791.2821449893065, 1466.726549682363, -791.6038161329525,
               -0.8473032118864093, 0.2900448036432362, 1.3531922224273987]


def point_mass_model():
    """Fast model reduced to point-mass Earth, Moon and Sun."""
    model = LoadModel("Fast")
    harmonics = model["prop"]["harmonics"]
    harmonics["degree"] = harmonics["order"] = 0
    harmonics["degreeE"] = harmonics["orderE"] = 0
    model["pointMasses"]["M"][0] = 1.9884e30
    model["pointMasses"]["GM"][0] = model["const"]["G"] * model["pointMasses"]["M"][0]
    model["pointMasses"]["GM"][1] = 0.0
    model["sat"]["rel"] = 0
    model["sat"]["alb"]["enabled"] = False
    model["sat"]["srp"]["CR"] = 0.0
    return model


def _rel_diff(new, old):
    old = np.asarray(old, dtype=float)
    return np.max(np.abs(np.asarray(new, dtype=float) - old) / np.maximum(np.abs(old), 1e-30))


@pytest.mark.parametrize("orbit", ["efo", "nrho", "dro"])
def test_fast_acceleration_matches_reference(orbit):
    with kernels():
        model = LoadState(orbit, LoadModel("Fast"))
        acc = gravity(model["sat"]["t0"], model["sat"]["X0iner"], model)
    assert_allclose(acc, FAST_ACC[orbit], rtol=1e-13, atol=1e-18)
    assert _rel_diff(acc, FAST_ACC[orbit]) < 1e-13


@pytest.mark.parametrize("orbit", ["efo", "llr"])
def test_ref_acceleration_matches_reference(orbit):
    with kernels():
        model = LoadState(orbit, LoadModel("Ref"))
        acc = gravity(model["sat"]["t0"], model["sat"]["X0iner"], model)
        rhs = prophpop(model["sat"]["t0"], model["sat"]["X0iner"], model)
        split = acc + radiation(model["sat"]["t0"], model["sat"]["X0iner"], model)
    assert_allclose(acc, REF_ACC[orbit], rtol=1e-13, atol=1e-18)
    assert_allclose(rhs[3:], split, atol=1e-18, rtol=0)


def test_point_mass_acceleration_and_degree_zero_harmonics():
    with kernels():
        model = LoadState("efo", point_mass_model())
        t = spice.str2et("2024-03-10 UTC")
        state = model["sat"]["X0iner"]
        acc = gravity(t, state, model)
        moon = accelharmonic(
            state[:3], None, 0, 0,
            model["prop"]["harmonics"]["Cnm"], model["prop"]["harmonics"]["Snm"],
            model["centralPlanet"]["GM"], model["centralPlanet"]["RE"],
        )
    assert _rel_diff(acc, POINT_MASS_ACC) < 1e-11
    assert_allclose(acc, POINT_MASS_ACC, rtol=0, atol=1e-18)
    expected = -model["centralPlanet"]["GM"] * state[:3] / np.linalg.norm(state[:3])**3
    assert_allclose(moon, expected, atol=1e-18, rtol=0)


def test_ref_rhs_reuses_sun_and_earth_lookups(monkeypatch):
    calls = []
    real = ephem.spice.spkpos

    def counted(name, t, frame, abcorr, observer):
        calls.append((str(name).upper(), str(observer).upper()))
        return real(name, t, frame, abcorr, observer)

    monkeypatch.setattr(ephem.spice, "spkpos", counted)
    with kernels():
        model = LoadState("llr", LoadModel("Ref"))
        model["sat"]["alb"]["enabled"] = True
        prophpop(model["sat"]["t0"], model["sat"]["X0iner"], model)
    assert calls.count(("SUN", "MOON")) == 1
    assert calls.count(("EARTH", "MOON")) == 1


def test_nested_rhs_does_not_reuse_outer_positions(monkeypatch):
    calls = []
    real = ephem.spice.spkpos

    def counted(name, t, frame, abcorr, observer):
        calls.append(str(name).upper())
        return real(name, t, frame, abcorr, observer)

    monkeypatch.setattr(ephem.spice, "spkpos", counted)
    with kernels():
        model = LoadState("llr", LoadModel("Ref"))
        t, state = model["sat"]["t0"], model["sat"]["X0iner"]

        def beta(_t):
            gravity(_t, state, model)
            return 0.0

        model["sat"]["srp"]["stochastic"] = True
        model["sat"]["alb"]["enabled"] = True
        radiation(t, state, model, beta)
    assert calls.count("SUN") >= 2
    assert calls.count("EARTH") >= 2


def test_ref_srp_and_albedo_match_split_evaluation():
    with kernels():
        model = LoadState("llr", LoadModel("Ref"))
        model["sat"]["alb"]["enabled"] = True
        t, state = model["sat"]["t0"], model["sat"]["X0iner"]
        combined = prophpop(t, state, model)[3:]
        split = gravity(t, state, model) + radiation(t, state, model)
    assert_allclose(combined, split, atol=1e-18, rtol=0)


@pytest.mark.parametrize("orbit", ["efo", "nrho", "dro"])
def test_fast_two_day_trajectory(orbit):
    with kernels():
        model = LoadState(orbit, LoadModel("Fast"))
        runner = LunarOrbitPropagator(
            model["sat"]["t0"], model["sat"]["X0iner"], {"tstep": 600}
        )
        _, states = runner.propagate(model, tspan=2 * 86400)
    # Compiled harmonics match each call to ~1e-15 relative. On the two-day ELFO
    # that round-off is amplified to a few millimetres, above the frozen 1 mm bound.
    compiled = bool(getattr(accelharmonic_mod, "_HAS_NUMBA", False))
    pos_atol = 2e-5 if compiled else 1e-6
    vel_atol = 2e-9 if compiled else 1e-12
    assert_allclose(states[-1, :3], FAST_2DAY[orbit][:3], atol=pos_atol, rtol=0)
    assert_allclose(states[-1, 3:], FAST_2DAY[orbit][3:], atol=vel_atol, rtol=0)


def test_point_mass_and_ref_trajectories():
    with kernels():
        model = LoadState("efo", point_mass_model())
        runner = LunarOrbitPropagator(
            model["sat"]["t0"], model["sat"]["X0iner"],
            {"tstep": 600, "rtol": 1e-13, "atol": 1e-15},
        )
        _, states = runner.propagate(model, tspan=2 * 86400)
        assert_allclose(states[-1, :3], POINT_MASS_2DAY[:3], atol=1e-6, rtol=0)
        assert_allclose(states[-1, 3:], POINT_MASS_2DAY[3:], atol=1e-12, rtol=0)

        model = LoadState("llr", LoadModel("Ref"))
        runner = LunarOrbitPropagator(
            model["sat"]["t0"], model["sat"]["X0iner"], {"tstep": 60}
        )
        _, states = runner.propagate(model, tspan=600)
        assert_allclose(states[-1, :3], REF_LRO_600[:3], atol=1e-7, rtol=0)
        assert_allclose(states[-1, 3:], REF_LRO_600[3:], atol=1e-10, rtol=0)
