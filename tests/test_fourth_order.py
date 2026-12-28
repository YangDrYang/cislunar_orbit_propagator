"""Fourth-order nodes, 7-D HOUSE recovery, and SR-HOUSE separation."""

import numpy as np
from numpy.testing import assert_allclose

from cislunar_propagator.fourth_order import (
    axis_moments,
    fourth_order_ensemble,
    max_equal_weight_kurtosis,
)
from cislunar_propagator.house import (
    HOUSE_DELTA,
    SRHOUSE_DELTA,
    gaussian_distribution,
    house_predict,
    house_sigma_points,
)


MEAN = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.3])
STD = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5, 0.1])
SKEW = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
KURT = np.array([30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 3.0])


def _identity_prop(states, betas, seconds):
    return np.asarray(states, dtype=float).copy()


def test_fourth_order_nodes_hit_target_moments():
    nodes, achieved = fourth_order_ensemble(150, MEAN, STD, SKEW, KURT)
    moments = axis_moments(nodes)
    assert_allclose(achieved, KURT)
    assert_allclose(moments["mean"], MEAN, atol=1e-10, rtol=0)
    assert_allclose(moments["std"], STD, rtol=1e-10, atol=0)
    assert_allclose(moments["skew"], SKEW, atol=1e-8, rtol=0)
    assert_allclose(moments["raw4"], KURT, atol=1e-8, rtol=0)


def test_forty_seven_nodes_cannot_reach_kurtosis_30():
    assert max_equal_weight_kurtosis(47, 1.0) < 30.0
    nodes, achieved = fourth_order_ensemble(
        47, MEAN, STD, SKEW, KURT, allow_reduced_kurtosis=True,
    )
    moments = axis_moments(nodes)
    assert np.all(achieved[:6] < 30.0)
    assert_allclose(moments["skew"][:6], 1.0, atol=1e-8)
    assert_allclose(moments["raw4"][:6], achieved[:6], atol=1e-8)
    assert_allclose(moments["raw4"][6], 3.0, atol=1e-8)


def test_seven_d_house_identity_and_srhouse_difference():
    cov = np.diag(STD**2)
    house = house_predict(
        MEAN, cov, _identity_prop, 0.0, skew=SKEW, kurt=KURT, nominal=MEAN,
    )
    srhouse = house_predict(
        MEAN, cov, _identity_prop, 0.0, skew=SKEW, kurt=KURT,
        square_root=True, sr_delta=SRHOUSE_DELTA, nominal=MEAN,
    )
    dist = gaussian_distribution(MEAN, cov, skew=SKEW, kurt=KURT)
    _, _, weights, _ = house_sigma_points(dist, delta=None)
    assert weights[0] > SRHOUSE_DELTA
    assert_allclose(weights[0], 0.45977011494252873, atol=1e-12)
    assert_allclose(house["mean"], MEAN, atol=1e-10)
    assert_allclose(srhouse["mean"], MEAN, atol=1e-10)
    assert_allclose(house["std"], STD, rtol=1e-8)
    assert_allclose(srhouse["std"], STD, rtol=1e-8)
    # HOUSE raises Cr kurtosis from 3 to 7; unadjusted SR-HOUSE keeps 3.
    assert_allclose(house["kurtosis_used"][6], 7.0)
    assert_allclose(srhouse["kurtosis_used"][6], 3.0)
    assert abs(house["raw4"][6] - srhouse["raw4"][6]) > 0.5
    assert house["n_propagations"] == 15
