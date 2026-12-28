"""Frozen reference values use the original solver and full DE440 (AUDIT.md)."""

import json

import numpy as np
import pytest
import spiceypy as spice
from numpy.testing import assert_allclose, assert_array_equal

from cislunar_propagator import (
    LoadModel, LoadState, LunarOrbitPropagator, kernels, propagate, prophpop,
)
from cislunar_propagator.forces.accelharmonic import accelharmonic


# Moon-centered J2000 states at start + 600 ET seconds, in km and km/s.
FAST_600 = {
    "llr": [-791.2701007342422, 1466.721696389254, -791.6063331129898,
            -0.8472914130637986, 0.29000598498387997, 1.3531984060376177],
    "efo": [1073.101479590633, 162.72167192445258, 2240.2776706458426,
            1.6947028869146856, -0.14046267012612618, -0.47988599056471853],
    "nrho": [-13984.607684028339, 37959.37069768041, -59455.38329725154,
             0.038135869469242085, 0.05476476791087508, 0.02883738276325298],
    "dro": [63563.40588830696, -24861.153057335534, -15539.123497311482,
            -0.14525708729115527, -0.2905734084078832, -0.15031106937012362],
}
REF_LRO_600 = [-791.2821449893073, 1466.7265496823682, -791.6038161329517,
               -0.8473032118864127, 0.2900448036432455, 1.3531922224274056]


@pytest.mark.parametrize("name,canonical", [
    ("llr", "RefLRO_2024"), ("efo", "ELFO"), ("nrho", "NRHO"), ("dro", "DRO14"),
])
def test_fast_against_original(name, canonical, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    times, states = propagate(name, 600)
    with kernels():
        sat = LoadState(canonical, LoadModel())["sat"]
    assert times[0] == pytest.approx(757339269.1839061, abs=1e-6)
    assert_array_equal(times - times[0], np.arange(0, 601, 60))
    assert states.shape == (11, 6)
    assert_array_equal(states[0], sat["X0iner"])
    assert_allclose(states[-1, :3], FAST_600[name][:3], atol=1e-7, rtol=0)
    assert_allclose(states[-1, 3:], FAST_600[name][3:], atol=1e-10, rtol=0)


def test_ref_lro_against_original_and_spacecraft_ephemeris():
    _, states = propagate("RefLRO_2024", 600, model="Ref")
    assert_allclose(states[-1, :3], REF_LRO_600[:3], atol=1e-7, rtol=0)
    assert_allclose(states[-1, 3:], REF_LRO_600[3:], atol=1e-10, rtol=0)
    # Independent spacecraft SPK sample, not a general accuracy bound.
    spk_km = [-791.2821799756769, 1466.7265919459487, -791.6038340718062]
    assert np.linalg.norm(states[-1, :3] - spk_km) * 1000 < 0.1


def test_original_lro_2020_sequence_and_json(tmp_path):
    with kernels():
        orb = LoadState("RefLRO", LoadModel("Fast", {}))
        t0 = orb["sat"]["t0"]
        orb["seq"] = {"Time": t0, "a": {"type": "Propag", "span": 600}}
        runner = LunarOrbitPropagator(t0, orb["sat"]["X0iner"], {"tstep": 30})
        runner.propagate(orb)
    expected = [-349.07279771582887, 203.55521786180805, -1752.2188056025382,
                -0.7017153373177772, -1.5108395855603536, -0.030868990623442803]
    assert_allclose(runner.get_state_at_time(t0 + 600), expected, rtol=0, atol=1e-7)
    assert_array_equal(orb["seq"]["a"]["XJ2000"], runner.states)
    path = tmp_path / "orbit.json"
    runner.save_results(path)
    assert_array_equal(json.loads(path.read_text())["times"], runner.times)


def test_stm_and_one_step_match_perturbation():
    with kernels():
        orb = LoadState("ELFO", LoadModel())
        t0, x0 = orb["sat"]["t0"], orb["sat"]["X0iner"]
        runner = LunarOrbitPropagator(t0, x0, {"stm_options": {"include_vel_jac": True}})
        times, states, stms = runner.propagate_with_stm(orb, tspan=60)
        assert_array_equal(stms[0], np.eye(6))
        delta = np.array([0.001, -0.002, 0.003, -1e-6, 0.0, 2e-6])
        t1, x1, _ = runner.propagate_one_step(orb, t0, x0 + delta, 0.0)
        assert t1 == times[-1]
        assert_allclose(x1 - states[-1], stms[-1] @ delta, atol=1e-8, rtol=0)
        _, x, _, phi = runner.propagate_one_step(orb, t0, x0, 0.0, return_stm=True)
        assert_allclose(x, states[-1])
        assert_allclose(phi, stms[-1])


def test_seeded_beta_and_acceleration_components():
    with kernels():
        orb = LoadState("efo", LoadModel())
        sat = orb["sat"]
        sat["srp"].update(stochastic=True, beta=0.0026)
        options = {"sim_seed": 12, "tstep": 60}
        results = []
        for _ in range(2):
            runner = LunarOrbitPropagator(sat["t0"], sat["X0iner"], options)
            times, states = runner.propagate(orb, tspan=95)
            results.append(runner.beta_values)
        assert_array_equal(results[0], results[1])
        assert sat["srp"]["beta"] == 0.0026
        assert results[0][-1] != 0.0026
        gravity = runner.compute_gravitational_acceleration(
            states[:, :3], states[:, 3:], times, orb
        )
        radiation = runner.compute_specific_acceleration(states[:, :3], times, orb)
        for i, t in enumerate(times):
            rhs = prophpop(t, states[i], orb, lambda et: np.interp(et, times, results[0]))
            assert_allclose(gravity[i] + radiation[i], rhs[3:], atol=1e-18, rtol=0)


def test_kernels_are_scoped_and_survive_failures(tmp_path):
    initial = spice.ktotal("ALL")
    with kernels():
        loaded = spice.ktotal("ALL")
        with pytest.raises(ValueError, match="Unknown orbit"):
            propagate("absent", 60)
        assert spice.ktotal("ALL") == loaded
        assert spice.str2et("2024 JAN 01") > 0
    assert spice.ktotal("ALL") == initial
    with pytest.raises(FileNotFoundError):
        with kernels(tmp_path / "missing.bsp"):
            pytest.fail("Should detect missing kernel")
    assert spice.ktotal("ALL") == initial


def test_sampling_and_inputs():
    times, states = propagate("Kepl", 0)
    assert times.shape == (1,)
    assert states.shape == (1, 6)
    assert_allclose(np.linalg.norm(states[0, :3]), 1838.0)
    times, _ = propagate("efo", 121.5)
    assert_array_equal(times - times[0], [0, 60, 120, 121.5])
    for bad in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            propagate("llr", bad)
    with pytest.raises(ValueError):
        propagate("efo", 60, 0)
    with pytest.raises(ValueError):
        propagate("dro", 60, model="unknown")


def test_relativity_is_off_for_fast_and_ref():
    assert LoadModel("Fast")["sat"]["rel"] == 0
    assert LoadModel("Ref")["sat"]["rel"] == 0


def test_harmonics_at_poles_and_zero_order():
    r = np.array([0.0, 0.0, 2000.0])
    mu = 4902.7999671
    a = accelharmonic(r, np.eye(3), 0, 0, np.ones((1, 1)), np.zeros((1, 1)), mu, 1738)
    assert_allclose(a, -mu * r / np.linalg.norm(r)**3, atol=1e-18)
    h = LoadModel()["prop"]["harmonics"]
    for z in (-2000.0, 2000.0):
        args = np.eye(3), 8, 8, h["Cnm"], h["Snm"], mu, 1738
        pole = accelharmonic([0, 0, z], *args)
        for direction in ([1e-5, 0, z], [0, 1e-5, z]):
            assert_allclose(pole, accelharmonic(direction, *args), atol=1e-11, rtol=0)


def test_out_of_coverage_raises_instead_of_dropping_earth_gravity():
    count = spice.ktotal("ALL")
    with pytest.raises(RuntimeError, match="coverage"):
        propagate("RefClementine", 60)
    assert spice.ktotal("ALL") == count


def test_cli_csv(tmp_path, monkeypatch):
    from cislunar_propagator.__main__ import main

    output = tmp_path / "data" / "trajectory.csv"
    monkeypatch.setattr("sys.argv", [
        "cislunar-propagate", "dro", "--duration", "600", "--step", "60",
        "--csv", str(output),
    ])
    main()
    result = np.loadtxt(output, delimiter=",", skiprows=1)
    assert result.shape == (11, 7)
    assert_allclose(result[-1, 1:], FAST_600["dro"], atol=1e-7, rtol=0)
