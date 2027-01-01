"""Optional Numba harmonics kernel: must match the reference implementation to round-off."""

import os

import numpy as np
import pytest

from cislunar_propagator.forces import accelharmonic as ah

pytestmark = pytest.mark.skipif(not getattr(ah, "_NUMBA_AVAILABLE", False), reason="numba not installed")


def _reference(r, E, n, m, C, S, GM, R):
    saved = ah._HAS_NUMBA
    ah._HAS_NUMBA = False
    try:
        return ah.accelharmonic(r, E, n, m, C, S, GM, R)
    finally:
        ah._HAS_NUMBA = saved


@pytest.mark.parametrize("n,m", [(8, 8), (20, 20), (150, 150)])
def test_numba_kernel_matches_reference_to_roundoff(n, m):
    rng = np.random.default_rng(42)
    C = rng.normal(scale=1e-4, size=(n + 1, m + 1))
    S = rng.normal(scale=1e-4, size=(n + 1, m + 1))
    C[0, 0] = 1.0
    worst = 0.0
    points = [rng.normal(size=3) for _ in range(50)]
    poles = [np.array([0.0, 0.0, 2000.0]), np.array([0.0, 0.0, -2000.0])]
    for r in points:
        r = r / np.linalg.norm(r) * rng.uniform(1750.0, 60000.0)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        a_nb = ah._accelharmonic_numba(r, q, n, m, C, S, 4902.8, 1738.0)
        a_ref = _reference(r, q, n, m, C, S, 4902.8, 1738.0)
        worst = max(worst, np.linalg.norm(a_nb - a_ref) / np.linalg.norm(a_ref))
    for r in poles:
        q = np.eye(3)
        a_nb = ah._accelharmonic_numba(r, q, n, m, C, S, 4902.8, 1738.0)
        a_ref = _reference(r, q, n, m, C, S, 4902.8, 1738.0)
        worst = max(worst, np.linalg.norm(a_nb - a_ref) / np.linalg.norm(a_ref))
    assert worst < 1e-13, worst


def test_default_path_is_reference_unless_enabled():
    flag = os.environ.get("CISLUNAR_NUMBA_HARMONICS", "0").strip().lower()
    assert ah._HAS_NUMBA is (flag in ("1", "true", "yes", "on"))


def test_public_accelharmonic_matches_reference_when_enabled():
    rng = np.random.default_rng(7)
    n = m = 8
    C = rng.normal(scale=1e-4, size=(n + 1, m + 1))
    S = rng.normal(scale=1e-4, size=(n + 1, m + 1))
    C[0, 0] = 1.0
    r = np.array([1200.0, -800.0, 1500.0])
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    a_ref = _reference(r, q, n, m, C, S, 4902.8, 1738.0)
    saved = ah._HAS_NUMBA
    ah._HAS_NUMBA = True
    try:
        a_nb = ah.accelharmonic(r, q, n, m, C, S, 4902.8, 1738.0)
    finally:
        ah._HAS_NUMBA = saved
    rel = np.linalg.norm(a_nb - a_ref) / np.linalg.norm(a_ref)
    assert rel < 1e-13, rel
