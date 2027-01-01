"""M-GEqOE maps, force split, and short-arc agreement with the Cartesian propagator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from cislunar_propagator import (
    LoadModel, LoadState, LunarOrbitPropagator, MGeqoePropagator, kernels, propagate,
)
from cislunar_propagator.forces.potential import (
    cartesian_harmonic_acceleration,
    lunar_harmonics_U_a_dUdt,
    total_potential_U_a_dUdt,
)
from cislunar_propagator.forces.prophpop import gravity
from cislunar_propagator.mgeqoe import cart_to_mgeqoe, mgeqoe_to_cart, required_U_offset


def test_cartesian_mgeqoe_roundtrip():
    with kernels():
        model = LoadState("efo", LoadModel("Fast"))
        t = model["sat"]["t0"]
        state = model["sat"]["X0iner"]
        U_raw, _, _ = total_potential_U_a_dUdt(state[:3], t, model, 0.0)
        offset = max(required_U_offset(
            state[:3], state[3:], U_raw, model["centralPlanet"]["GM"]
        ), 0.0) + 1.0
        U, _, _ = total_potential_U_a_dUdt(state[:3], t, model, offset)
        elements = cart_to_mgeqoe(state[:3], state[3:], model["centralPlanet"]["GM"], U)
        r, v = mgeqoe_to_cart(
            elements, model["centralPlanet"]["GM"],
            lambda pos: total_potential_U_a_dUdt(pos, t, model, offset)[0],
        )
    assert_allclose(r, state[:3], atol=1e-9, rtol=0)
    assert_allclose(v, state[3:], atol=1e-12, rtol=0)


@pytest.mark.parametrize("mode,orbit", [("Fast", "efo"), ("Ref", "llr")])
def test_potential_acceleration_matches_cartesian_gravity(mode, orbit):
    with kernels():
        model = LoadState(orbit, LoadModel(mode))
        # Isolate the harmonic field: no Sun, Jupiter, GR, SRP or albedo.
        model["pointMasses"]["GM"] = [0.0, 0.0]
        model["sat"]["rel"] = 0
        model["sat"]["srp"]["CR"] = 0.0
        t = model["sat"]["t0"]
        state = model["sat"]["X0iner"]
        _, a_U, _ = total_potential_U_a_dUdt(state[:3], t, model, 0.0)
        r = state[:3]
        a_pm = -model["centralPlanet"]["GM"] * r / np.linalg.norm(r) ** 3
        a_cart = gravity(t, state, model)
        a_harm = cartesian_harmonic_acceleration(r, t, model)
    assert_allclose(a_U + a_pm, a_harm, atol=1e-16, rtol=0)
    assert_allclose(a_harm, a_cart, atol=1e-16, rtol=0)


def test_lunar_dUdt_matches_finite_difference():
    with kernels():
        model = LoadState("efo", LoadModel("Fast"))
        t = model["sat"]["t0"]
        r = model["sat"]["X0iner"][:3]
        _, _, dU_dt = lunar_harmonics_U_a_dUdt(r, t, model)
        dt = 0.05
        U_p, _, _ = lunar_harmonics_U_a_dUdt(r, t + dt, model)
        U_m, _, _ = lunar_harmonics_U_a_dUdt(r, t - dt, model)
        fd = (U_p - U_m) / (2.0 * dt)
    assert abs(dU_dt - fd) < 1e-10


@pytest.mark.parametrize("orbit", ["llr", "efo", "nrho", "dro"])
def test_mgeqoe_short_arc_matches_cartesian(orbit):
    with kernels():
        model = LoadState(orbit, LoadModel("Fast"))
        t0, x0 = model["sat"]["t0"], model["sat"]["X0iner"]
        cart = LunarOrbitPropagator(t0, x0, {"tstep": 60})
        mgeqoe = MGeqoePropagator(t0, x0, {"tstep": 60})
        _, s_cart = cart.propagate(model, tspan=600)
        _, s_mg = mgeqoe.propagate(model, tspan=600)
    assert_allclose(s_mg[0], s_cart[0], atol=1e-9, rtol=0)
    pos_mm = np.max(np.linalg.norm(s_mg[:, :3] - s_cart[:, :3], axis=1)) * 1e6
    vel_mm_s = np.max(np.linalg.norm(s_mg[:, 3:] - s_cart[:, 3:], axis=1)) * 1e6
    assert pos_mm < 2.0, pos_mm
    assert vel_mm_s < 0.01, vel_mm_s


def test_propagate_flag_selects_mgeqoe():
    times_c, states_c = propagate("efo", 120, 60, propagator="cartesian")
    times_m, states_m = propagate("efo", 120, 60, propagator="mgeqoe")
    assert_allclose(times_c, times_m)
    assert np.max(np.linalg.norm(states_m[:, :3] - states_c[:, :3], axis=1)) * 1e6 < 1.0


def test_stochastic_srp_and_stm_are_rejected():
    with kernels():
        model = LoadState("efo", LoadModel("Fast"))
        model["sat"]["srp"]["stochastic"] = True
        runner = MGeqoePropagator(model["sat"]["t0"], model["sat"]["X0iner"])
        with pytest.raises(ValueError, match="stochastic SRP"):
            runner.propagate(model, tspan=60)
        model["sat"]["srp"]["stochastic"] = False
        with pytest.raises(NotImplementedError, match="state-transition"):
            runner.propagate_with_stm(model, tspan=60)


def test_dro_small_angular_momentum_raises():
    with kernels():
        model = LoadState("dro", LoadModel("Fast"))
        runner = MGeqoePropagator(
            model["sat"]["t0"], model["sat"]["X0iner"], {"tstep": 3600}
        )
        # Ten days remain well conditioned; the 14-day example arc does not.
        runner.propagate(model, tspan=10 * 86400)
        with pytest.raises(ValueError, match="ill-conditioned"):
            runner.propagate(model, tspan=14 * 86400)


def test_ref_short_arc_with_srp():
    with kernels():
        model = LoadState("llr", LoadModel("Ref"))
        t0, x0 = model["sat"]["t0"], model["sat"]["X0iner"]
        _, s_cart = LunarOrbitPropagator(t0, x0, {"tstep": 30}).propagate(model, tspan=600)
        _, s_mg = MGeqoePropagator(t0, x0, {"tstep": 30}).propagate(model, tspan=600)
    pos_mm = np.max(np.linalg.norm(s_mg[:, :3] - s_cart[:, :3], axis=1)) * 1e6
    assert pos_mm < 5.0, pos_mm
