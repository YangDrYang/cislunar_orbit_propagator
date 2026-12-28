"""FEMC ensemble design, identity self-test and a short ELFO smoke run."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from cislunar_propagator import LoadModel, LoadState, kernels
from cislunar_propagator.femc import (
    femc_fixed,
    femc_restart,
    make_ensemble,
    make_lunar_propagator,
    moments,
    propagate_ensemble,
)


def _identity_prop(states, betas, seconds):
    return np.asarray(states, dtype=float).copy()


def test_identity_propagator_recovers_initial_sigma():
    # Same construction as the reference FEMC self-test, in km and km/s.
    x0 = np.array([2400.0, 0.0, 0.0, 0.0, 1.2, 0.8])
    sig = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5])
    result = femc_fixed(x0, sig, _identity_prop, seconds=0.0)
    assert_allclose(result["mean"], x0, atol=1e-12, rtol=0)
    assert_allclose(result["std"], sig, rtol=1e-12, atol=0)
    assert result["raw4"].shape == (6,)
    states, betas = make_ensemble(x0, sig)
    assert states.shape == (47, 6)
    assert_allclose(states.mean(0), x0, atol=1e-12, rtol=0)
    centered = states - states.mean(0)
    cov = (centered.T @ centered) / len(states)
    assert_allclose(cov, np.diag(sig**2), atol=1e-12, rtol=0)
    assert_array_equal(betas, np.zeros(47))


def test_moments_match_definition():
    rng = np.random.default_rng(3)
    samples = rng.normal(size=(80, 6))
    samples[:, 0] = samples[:, 0] ** 2
    result = moments(samples, nominal=np.zeros(6))
    mean = samples.mean(0)
    centered = samples - mean
    std = samples.std(0, ddof=0)
    assert_allclose(result["mean"], mean)
    assert_allclose(result["std"], std)
    assert_allclose(result["skew"], np.mean(centered**3, 0) / std**3)
    assert_allclose(result["raw4"], np.mean(centered**4, 0) / std**4)
    assert_allclose(result["exkurt"], result["raw4"] - 3.0)
    assert_allclose(result["mean_offset"], mean)
    n = len(samples)
    g1 = np.sqrt(n * (n - 1)) / (n - 2) * result["skew"]
    g2 = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * result["exkurt"] + 6.0)
    assert_allclose(result["skew_g1"], g1)
    assert_allclose(result["exkurt_g2"], g2)


def test_restart_identity_keeps_finite_moments():
    x0 = np.array([2400.0, 0.0, 0.0, 0.0, 1.2, 0.8])
    sig = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5])
    result = femc_restart(x0, sig, _identity_prop, seconds=7200.0, chunk=3600.0)
    assert np.isfinite(result["std"]).all()
    assert_allclose(result["std"], sig, rtol=0.05)


def test_elfo_short_horizon_smoke():
    sig = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5])
    with kernels():
        orb = LoadState("ELFO", LoadModel("Fast"))
        sat = orb["sat"]
        x0 = sat["X0iner"]
        t0 = sat["t0"]
        propagator = make_lunar_propagator(orb, t0, workers=1)
        nominal = propagate_ensemble(x0[None, :], 600.0, orb=orb, t0=t0)[0]
        result = femc_fixed(
            x0, sig, propagator, seconds=600.0, nominal=nominal,
        )
    assert result["mean"].shape == (6,)
    assert np.isfinite(result["std"]).all()
    assert np.all(result["std"] > 0)
    # A 10-minute Fast arc is nearly linear, so the spread stays near 1 km.
    assert_allclose(result["std"][:3], sig[:3], rtol=0.25)
    assert np.linalg.norm(result["mean_offset"][:3]) < 1.0


def test_ensemble_rejects_bad_shapes():
    x0 = np.zeros(6)
    with pytest.raises(ValueError, match="six-vectors"):
        make_ensemble(x0, np.ones(3))
    with pytest.raises(ValueError, match="greater than 6"):
        make_ensemble(x0, np.ones(6), n=6)


def test_restart_does_not_inflate_small_velocity_sigma():
    x0 = np.array([2400.0, 0.0, 0.0, 0.0, 1.2, 0.8])
    sig = np.array([1.0, 1.0, 1.0, 1e-8, 1e-8, 1e-8])
    result = femc_restart(x0, sig, _identity_prop, seconds=7200.0, chunk=3600.0)
    assert_allclose(result["std"][3:], sig[3:], rtol=0.05)


def test_lunar_propagator_advances_epoch_across_chunks():
    with kernels():
        orb = LoadState("ELFO", LoadModel("Fast"))
        sat = orb["sat"]
        x0 = np.asarray(sat["X0iner"], dtype=float)
        t0 = float(sat["t0"])
        states = x0[None, :]
        betas = np.zeros(1)
        propagator = make_lunar_propagator(orb, t0, workers=1)
        mid = propagator(states, betas, 6 * 3600.0)
        continued = propagator(mid, betas, 6 * 3600.0)
        direct = propagate_ensemble(states, 12 * 3600.0, orb=orb, t0=t0)
        restarted_from_t0 = propagate_ensemble(mid, 6 * 3600.0, orb=orb, t0=t0)
    assert_allclose(continued, direct, atol=1e-7, rtol=0)
    # A 6 h Fast arc is long enough for the Earth ephemeris shift to matter.
    assert np.linalg.norm(continued[0, :3] - restarted_from_t0[0, :3]) > 0.05


def test_reused_lunar_propagator_resets_to_start_epoch():
    sig = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5])
    with kernels():
        orb = LoadState("ELFO", LoadModel("Fast"))
        sat = orb["sat"]
        x0 = np.asarray(sat["X0iner"], dtype=float)
        t0 = float(sat["t0"])
        propagator = make_lunar_propagator(orb, t0, workers=1)
        first = femc_fixed(x0, sig, propagator, seconds=600.0)
        # femc_fixed resets a reusable propagator, so a second independent
        # call must start at the original epoch rather than 600 s later.
        second = femc_fixed(x0, sig, propagator, seconds=600.0)
        propagator.reset()
        states = x0[None, :]
        betas = np.zeros(1)
        again = propagator(states, betas, 600.0)
        direct = propagate_ensemble(states, 600.0, orb=orb, t0=t0)
    assert_allclose(first["mean"], second["mean"], atol=1e-10, rtol=0)
    assert_allclose(again, direct, atol=1e-10, rtol=0)


def test_moment_matched_redraw_does_not_amplify_kurtosis():
    from cislunar_propagator.femc import _moment_matched_redraw

    rng = np.random.default_rng(4)
    states = rng.normal(size=(80, 6))
    states[:6, 0] *= 2.4
    before = moments(states)
    after = moments(_moment_matched_redraw(states))
    assert_allclose(after["mean"], before["mean"], atol=1e-10, rtol=0)
    assert_allclose(after["std"], before["std"], rtol=1e-8, atol=1e-10)
    # The old forward Cornish-Fisher map turned excess kurtosis near 1
    # into values of order 100. The redraw keeps each axis near its
    # current kurtosis.
    assert np.all(np.abs(after["raw4"] - before["raw4"]) < 1.5)


def test_propagate_ensemble_honors_explicit_t0_over_seq_time():
    with kernels():
        orb = LoadState("ELFO", LoadModel("Fast"))
        sat = orb["sat"]
        x0 = np.asarray(sat["X0iner"], dtype=float)
        t0 = float(sat["t0"])
        orb["seq"] = {"Time": t0 - 3600.0, "a": {"type": "Propag", "span": 60.0}}
        honored = propagate_ensemble(x0[None, :], 6 * 3600.0, orb=orb, t0=t0)
        expected = propagate_ensemble(
            x0[None, :], 6 * 3600.0, orb=LoadState("ELFO", LoadModel("Fast")), t0=t0
        )
        stale = propagate_ensemble(x0[None, :], 6 * 3600.0, orb=orb, t0=t0 - 3600.0)
    assert_allclose(honored, expected, atol=1e-10, rtol=0)
    assert np.linalg.norm(honored[0, :3] - stale[0, :3]) > 0.05
