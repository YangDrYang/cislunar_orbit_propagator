"""HOUSE / SR-HOUSE sigma points and identity-propagator recovery."""

import numpy as np
from numpy.testing import assert_allclose

from cislunar_propagator.house import (
    GAUSSIAN_KURTOSIS,
    HOUSE_DELTA,
    SRHOUSE_DELTA,
    cartesian_moments,
    distribution_from_sigma_points,
    gaussian_distribution,
    house_predict,
    house_sigma_points,
    srhouse_distribution,
)


def _identity_prop(states, betas, seconds):
    return np.asarray(states, dtype=float).copy()


def test_gaussian_sigma_points_recover_mean_and_covariance():
    mean = np.array([2400.0, 0.0, 0.0, 0.0, 1.2, 0.8])
    sig = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5])
    cov = np.diag(sig**2)
    dist = gaussian_distribution(mean, cov)
    points, _, weights, kurt_used = house_sigma_points(dist, delta=HOUSE_DELTA)
    assert points.shape == (13, 6)
    recovered = distribution_from_sigma_points(points, weights)
    assert_allclose(recovered["mean"], mean, atol=1e-12, rtol=0)
    assert_allclose(recovered["cov"], cov, atol=1e-12, rtol=0)
    # delta=0 raises Gaussian kurtosis 3 to the 6-D floor of 6.
    assert_allclose(kurt_used, np.full(6, 6.0))
    assert_allclose(dist["kurt"], np.full(6, GAUSSIAN_KURTOSIS))


def test_identity_house_and_srhouse_recover_input_moments():
    mean = np.array([2400.0, 0.0, 0.0, 0.0, 1.2, 0.8])
    sig = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5])
    cov = np.diag(sig**2)
    house = house_predict(mean, cov, _identity_prop, seconds=0.0, nominal=mean)
    srhouse = house_predict(
        mean, cov, _identity_prop, seconds=0.0, square_root=True,
        sr_delta=SRHOUSE_DELTA, nominal=mean,
    )
    for result in (house, srhouse):
        assert_allclose(result["mean"], mean, atol=1e-10, rtol=0)
        assert_allclose(result["std"], sig, rtol=1e-8, atol=0)
        assert_allclose(result["mean_offset"], np.zeros(6), atol=1e-10)
        assert result["n_propagations"] == 13


def test_linear_propagator_transforms_mean_and_covariance():
    mean = np.array([1.0, -2.0, 0.5, 0.1, -0.2, 0.3])
    cov = np.diag([0.4, 0.5, 0.6, 0.01, 0.02, 0.03])
    scale = np.diag([1.1, 0.9, 1.2, 1.05, 0.95, 1.0])
    shift = np.array([0.2, -0.1, 0.0, 0.01, 0.0, -0.02])

    def linear_prop(states, betas, seconds):
        return states @ scale.T + shift

    result = house_predict(mean, cov, linear_prop, seconds=1.0)
    assert_allclose(result["mean"], scale @ mean + shift, atol=1e-10, rtol=0)
    assert_allclose(result["cov"], scale @ cov @ scale.T, atol=1e-10, rtol=0)


def test_srhouse_qr_covariance_matches_weighted_covariance_on_identity():
    mean = np.zeros(6)
    cov = np.diag([1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
    dist = gaussian_distribution(mean, cov)
    points, _, weights, _ = house_sigma_points(dist, delta=HOUSE_DELTA)
    house = distribution_from_sigma_points(points, weights)
    sr = srhouse_distribution(points, weights)
    assert_allclose(sr["mean"], house["mean"], atol=1e-10, rtol=0)
    assert_allclose(sr["cov"], house["cov"], atol=1e-8, rtol=0)
    cart = cartesian_moments(points, weights)
    assert_allclose(cart["std"], np.sqrt(np.diag(cov)), rtol=1e-8, atol=0)
