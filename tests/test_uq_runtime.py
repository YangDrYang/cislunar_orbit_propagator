"""Worker-count invariance, shard resume, and frame round trips."""

import numpy as np
from numpy.testing import assert_allclose

from cislunar_propagator import LoadModel, LoadState, kernels
from cislunar_propagator.elements import cartesian_to_mee, mee_to_cartesian
from cislunar_propagator.femc import propagate_ensemble
from cislunar_propagator.frames import cartesian_to_rtn, mee_frame_to_cartesian, rtn_to_cartesian
from cislunar_propagator.uq import assemble_shards, shard_complete, shard_path, write_shard


def test_rtn_and_mee_round_trip():
    nominal = np.array([
        12.9336508, 235.557854, 2388.38,
        1.80518999, -0.0991001225, -1.62652011e-6, 1.3,
    ])
    rng = np.random.default_rng(0)
    states = np.repeat(nominal[None, :], 12, axis=0)
    states[:, :3] += rng.normal(scale=1.0, size=(12, 3))
    states[:, 3:6] += rng.normal(scale=1e-5, size=(12, 3))
    recovered = rtn_to_cartesian(cartesian_to_rtn(states, nominal), nominal)
    assert_allclose(recovered, states, atol=1e-10, rtol=0)
    mee = cartesian_to_mee(states[:, :6])
    assert_allclose(mee_to_cartesian(mee), states[:, :6], atol=1e-9, rtol=0)
    assert_allclose(mee_frame_to_cartesian(np.column_stack([mee, states[:, 6]])), states, atol=1e-9)


def test_worker_count_does_not_change_propagation():
    with kernels():
        orb = LoadState("ELFO", LoadModel("Fast"))
        x0 = np.asarray(orb["sat"]["X0iner"], dtype=float)
        t0 = float(orb["sat"]["t0"])
    states = np.repeat(x0[None, :], 4, axis=0)
    states[:, 0] += np.linspace(-0.2, 0.2, 4)
    serial = propagate_ensemble(states, 120.0, orb=orb, t0=t0, workers=1)
    parallel = propagate_ensemble(states, 120.0, orb=orb, t0=t0, workers=4)
    assert_allclose(parallel, serial, atol=0, rtol=0)


def test_shard_resume_skips_completed_files(tmp_path):
    out = tmp_path / "run"
    first = np.arange(6, dtype=float).reshape(2, 3)
    saved = first[:, None, :]
    events = np.zeros((2, 1))
    write_shard(
        shard_path(out, "mc", 0), index0=0, final=first, initial=first,
        saved=saved, event_time=events, event_altitude_km=events,
        event_speed_km_s=events, save_dts=np.array([0.0]),
    )
    write_shard(
        shard_path(out, "mc", 1), index0=2, final=first + 10, initial=first,
        saved=saved + 10, event_time=events, event_altitude_km=events,
        event_speed_km_s=events, save_dts=np.array([0.0]),
    )
    assert shard_complete(shard_path(out, "mc", 0), 2)
    assert not shard_complete(shard_path(out, "mc", 2), 2)
    assembled = assemble_shards(out, "mc", 4)
    assert_allclose(assembled["final"][:2], first)
    assert_allclose(assembled["final"][2:], first + 10)
