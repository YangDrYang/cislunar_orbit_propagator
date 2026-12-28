"""Modified equinoctial conversion and element-space restart."""

import numpy as np
from numpy.testing import assert_allclose

from cislunar_propagator.elements import (
    cartesian7_to_mee_cr,
    cartesian_to_mee,
    mee_cr_to_cartesian7,
    mee_to_cartesian,
    unwrap_true_longitude,
)
from cislunar_propagator.femc import _element_restart, moments


ELFO = np.array([
    12.9336508, 235.557854, 2388.38,
    1.80518999, -0.0991001225, -1.62652011e-6,
])


def test_mee_roundtrip_on_elfo():
    mee = cartesian_to_mee(ELFO)
    back = mee_to_cartesian(mee)
    assert_allclose(back, ELFO, atol=1e-10, rtol=0)
    cloud = np.repeat(ELFO[None, :], 5, axis=0)
    cloud[:, 0] += np.linspace(-1.0, 1.0, 5)
    cloud7 = np.column_stack([cloud, np.linspace(1.2, 1.4, 5)])
    recovered = mee_cr_to_cartesian7(cartesian7_to_mee_cr(cloud7))
    assert_allclose(recovered, cloud7, atol=1e-10, rtol=0)


def test_true_longitude_unwrap_stays_near_mean():
    elements = np.zeros((4, 6))
    elements[:, 0] = 3800.0
    elements[:, 5] = np.array([3.0, -3.0, 3.1, -3.1])
    unwrapped = unwrap_true_longitude(elements)
    assert np.ptp(unwrapped[:, 5]) < 1.0


def test_element_restart_keeps_cartesian_spread():
    rng = np.random.default_rng(2)
    states = np.repeat(ELFO[None, :], 47, axis=0)
    states[:, :3] += rng.normal(scale=1.0, size=(47, 3))
    states[:, 3:] += rng.normal(scale=1e-5, size=(47, 3))
    restarted = _element_restart(states)
    assert restarted.shape == states.shape
    assert np.isfinite(restarted).all()
    before = moments(states)
    after = moments(restarted)
    assert_allclose(after["std"], before["std"], rtol=0.05, atol=0)
    elements = unwrap_true_longitude(cartesian_to_mee(restarted))
    target = unwrap_true_longitude(cartesian_to_mee(states))
    assert_allclose(moments(elements)["std"], moments(target)["std"], rtol=1e-6, atol=0)
