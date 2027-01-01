"""Batched CR3BP and lunar-J2 propagation."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from cislunar_propagator.cr3bp import MU, propagate_cr3bp, relay_state
from cislunar_propagator.gpu_batch import MOON_GM_KM3_S2, propagate_batch


def _jacobi(states, mu=MU):
    x, y, z, vx, vy, vz = (states[..., i] for i in range(6))
    r1 = np.sqrt((x + mu) ** 2 + y**2 + z**2)
    r2 = np.sqrt((x - (1.0 - mu)) ** 2 + y**2 + z**2)
    potential = 0.5 * (x**2 + y**2) + (1.0 - mu) / r1 + mu / r2
    return 2.0 * potential - (vx**2 + vy**2 + vz**2)


def test_cr3bp_batch_matches_single_propagator():
    seeds = np.stack([relay_state("dro", phase) for phase in (0.0, 90.0, 180.0)])
    times, states, info = propagate_batch(
        seeds, duration=0.05, step=0.01, dynamics="cr3bp", max_step=1e-4, backend="numpy"
    )
    assert info["backend"] == "numpy"
    assert times[0] == 0.0 and times[-1] == pytest.approx(0.05)
    assert states.shape == (3, times.size, 6)
    for i, seed in enumerate(seeds):
        reference = propagate_cr3bp(seed, times)
        assert np.max(np.abs(states[i] - reference)) < 5e-6


def test_cr3bp_jacobi_is_nearly_constant():
    seed = relay_state("nrho", 30.0)
    _, states, _ = propagate_batch(
        seed, duration=0.2, step=0.02, dynamics="cr3bp", max_step=2e-4, backend="numpy"
    )
    constant = _jacobi(states[0])
    assert np.max(np.abs(constant - constant[0])) < 1e-6


def test_batch_matches_members_integrated_alone():
    rng = np.random.default_rng(0)
    base = relay_state("dro", 10.0)
    seeds = base + rng.normal(scale=1e-4, size=(4, 6))
    _, together, _ = propagate_batch(
        seeds, duration=0.04, step=0.01, max_step=1e-4, backend="numpy"
    )
    for i, seed in enumerate(seeds):
        _, alone, _ = propagate_batch(
            seed, duration=0.04, step=0.01, max_step=1e-4, backend="numpy"
        )
        assert np.allclose(together[i], alone[0])


def test_lunar_j2_matches_scipy_and_stays_bound():
    gm = MOON_GM_KM3_S2
    radius = 1838.0
    speed = np.sqrt(gm / radius)
    seed = np.array([radius, 0.0, 0.0, 0.0, speed, 0.0])
    times, states, _ = propagate_batch(
        seed, duration=3600.0, step=300.0, dynamics="lunar_j2", max_step=5.0, backend="numpy"
    )

    def rhs(_t, y):
        from cislunar_propagator.gpu_batch import _rhs_factory

        return _rhs_factory("lunar_j2", mu=MU, gm=gm, j2=2.0330530e-4, radius=1738.0)(
            np, _t, y
        )

    sol = solve_ivp(rhs, (0.0, 3600.0), seed, t_eval=times, rtol=1e-10, atol=1e-12, method="DOP853")
    assert sol.success
    assert np.max(np.abs(states[0] - sol.y.T)) < 1e-2
    radii = np.linalg.norm(states[0, :, :3], axis=1)
    assert np.max(np.abs(radii - radius)) < 5.0


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        propagate_batch(np.zeros(5), 1.0, 0.1)
    with pytest.raises(ValueError):
        propagate_batch(np.zeros(6), -1.0, 0.1)
    with pytest.raises(ValueError):
        propagate_batch(np.zeros(6), 1.0, 0.1, dynamics="spice")


def test_jax_matches_numpy():
    pytest.importorskip("jax")
    seed = relay_state("dro", 45.0)
    _, numpy_states, numpy_info = propagate_batch(
        seed, duration=0.05, step=0.01, max_step=1e-4, backend="numpy"
    )
    _, jax_states, jax_info = propagate_batch(
        seed, duration=0.05, step=0.01, max_step=1e-4, backend="jax"
    )
    assert numpy_info["backend"] == "numpy"
    assert jax_info["backend"] == "jax"
    assert np.allclose(jax_states, numpy_states, rtol=1e-12, atol=1e-12)
