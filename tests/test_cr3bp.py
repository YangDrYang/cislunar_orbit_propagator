"""Rotating reference loops and the original frame conversion."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from cislunar_propagator import (
    cr3bp_to_mci, kernels, propagate_cr3bp, reference_orbit, relay_state,
)


@pytest.mark.parametrize("family", ["dro", "nrho"])
def test_entire_reference_loop(family):
    times, reference = reference_orbit(family)
    states = propagate_cr3bp(reference[0], times)
    assert_allclose(states, reference, atol=1e-8, rtol=0)
    assert_allclose(states[-1], states[0], atol=1e-8, rtol=0)


@pytest.mark.parametrize("family", ["dro", "nrho"])
def test_phase_and_closure(family):
    times, _ = reference_orbit(family)
    period = times[-1]
    for phase in (0, 120, 240):
        start = relay_state(family, phase)
        states = propagate_cr3bp(start, [2 * period, period / 3, 0, period / 3])
        assert_allclose(states[0], start, atol=1e-8, rtol=0)
        assert_allclose(states[1], relay_state(family, phase + 120), atol=1e-8, rtol=0)
        assert_allclose(states[2], start)
        assert_allclose(states[3], states[1])


@pytest.mark.parametrize("family,expected", [
    ("dro", [66094.84763196431, -25634.82221017615, -16042.200871055771,
             -0.12767371398890148, -0.26667450033811796, -0.13814705312842482]),
    ("nrho", [-14545.488992569968, 39384.17835186297, -61758.81915575181,
              0.035036116562681296, 0.05032025406730911, 0.025681919527154984]),
])
def test_original_mci_mapping(family, expected):
    with kernels():
        state = cr3bp_to_mci(relay_state(family), "2024 JAN 01")
    assert_allclose(state, expected, rtol=0, atol=1e-8)
