"""Fast and Ref dynamics on the batched propagator.

Earth albedo and relativity are off. Solar radiation pressure is on.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from cislunar_propagator import LoadState, LunarOrbitPropagator, kernels
from cislunar_propagator.forces.prophpop import prophpop
from cislunar_propagator.gpu_full import accelerations, prepare_model, propagate_full_batch


def _batch(state):
    state = np.asarray(state, dtype=float)
    return np.stack([
        state,
        state + np.array([1.0, -0.5, 0.25, 1.0e-4, -2.0e-4, 5.0e-5]),
    ])


@pytest.mark.parametrize("mode,orbit", [("Fast", "efo"), ("Ref", "llr")])
def test_switched_acceleration_matches_cpu(mode, orbit):
    with kernels():
        model = prepare_model(mode)
        assert model["sat"]["alb"]["enabled"] is False
        assert model["sat"]["rel"] == 0
        assert model["sat"]["srp"]["CR"] == pytest.approx(1.3)
        LoadState(orbit, model)
        states = _batch(model["sat"]["X0iner"])
        got = accelerations(model["sat"]["t0"], states, model, backend="numpy")
        for i, state in enumerate(states):
            cpu = prophpop(model["sat"]["t0"], state, model)[3:]
            assert_allclose(got[i], cpu, rtol=1e-12, atol=1e-18)


def test_fast_srp_is_on():
    with kernels():
        enabled = prepare_model("Fast", srp=True)
        disabled = prepare_model("Fast", srp=False)
        LoadState("efo", enabled)
        LoadState("efo", disabled)
        epoch = enabled["sat"]["t0"]
        state = enabled["sat"]["X0iner"]
        delta = accelerations(epoch, state, enabled) - accelerations(epoch, state, disabled)
    assert disabled["sat"]["srp"]["CR"] == 0.0
    assert np.max(np.abs(delta)) > 1e-12


def test_ref_relativity_and_albedo_are_off():
    with kernels():
        off = prepare_model("Ref", relativity=False, albedo=False)
        on = prepare_model("Ref", relativity=True, albedo=False)
        LoadState("llr", off)
        LoadState("llr", on)
        epoch = off["sat"]["t0"]
        state = off["sat"]["X0iner"]
        gpu_off = accelerations(epoch, state, off)[0]
        cpu_off = prophpop(epoch, state, off)[3:]
        cpu_on = prophpop(epoch, state, on)[3:]
    assert off["sat"]["alb"]["enabled"] is False
    assert on["sat"]["alb"]["enabled"] is False
    assert_allclose(gpu_off, cpu_off, rtol=1e-12, atol=1e-18)
    assert np.max(np.abs(cpu_on - cpu_off)) > 1e-14


@pytest.mark.parametrize("mode,orbit,duration", [("Fast", "efo", 120.0), ("Ref", "llr", 60.0)])
def test_short_arc_matches_cpu(mode, orbit, duration):
    with kernels():
        model = prepare_model(mode)
        LoadState(orbit, model)
        t0 = float(model["sat"]["t0"])
        states0 = _batch(model["sat"]["X0iner"])
        _times, states, info = propagate_full_batch(
            states0, t0, duration, 30.0, model=mode,
            ephem_step=1.0, backend="numpy",
        )
        assert info["mode"] == mode
        assert info["method"] == "DOP853"
        assert info["rtol"] == 1e-10
        assert info["atol"] == 1e-12
        assert info["srp"] is True
        assert info["albedo"] is False
        assert info["relativity"] is False
        assert info["nfev"] > 12
        for i, seed in enumerate(states0):
            runner = LunarOrbitPropagator(t0, seed, {"tstep": 30.0})
            _cpu_t, cpu = runner.propagate(model, tspan=duration)
            assert_allclose(states[i], cpu, rtol=0, atol=1e-9)


def test_jax_matches_numpy():
    pytest.importorskip("jax")
    with kernels():
        for mode, orbit in (("Fast", "efo"), ("Ref", "llr")):
            model = prepare_model(mode)
            LoadState(orbit, model)
            states = _batch(model["sat"]["X0iner"])
            numpy_acc = accelerations(model["sat"]["t0"], states, model, backend="numpy")
            jax_acc = accelerations(model["sat"]["t0"], states, model, backend="jax")
            assert_allclose(jax_acc, numpy_acc, rtol=1e-12, atol=1e-18)
        model = prepare_model("Fast")
        LoadState("efo", model)
        t0 = float(model["sat"]["t0"])
        states = _batch(model["sat"]["X0iner"])
        _, numpy_states, _ = propagate_full_batch(
            states, t0, 60.0, 30.0, model="Fast",
            ephem_step=5.0, backend="numpy",
        )
        _, jax_states, info = propagate_full_batch(
            states, t0, 60.0, 30.0, model="Fast",
            ephem_step=5.0, backend="jax",
        )
    assert info["backend"] == "jax"
    assert info["method"] == "DOP853"
    assert_allclose(jax_states, numpy_states, rtol=1e-11, atol=1e-11)
