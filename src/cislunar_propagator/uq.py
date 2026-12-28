"""Checkpointed ELFO uncertainty runs and saved-ensemble bookkeeping.

Propagation writes one shard per Monte Carlo batch. Post-processing reads
those shards and does not integrate the orbit again.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .femc import (
    AREA_TO_MASS_M2_KG,
    MOON_RADIUS_KM,
    clip_cr,
    femc_restart_7d,
    make_lunar_propagator_7d,
)
from .fourth_order import fourth_order_ensemble, sample_independent
from .house import (
    HOUSE_DELTA,
    SRHOUSE_DELTA,
    gaussian_distribution,
    house_sigma_points,
)
from .orbit_propagator import LunarOrbitPropagator
from .parallel import default_workers, map_batches

SIG_7D = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5, 0.1])
SKEW_7D = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
KURT_7D = np.array([30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 3.0])
CR0 = 1.3


def detection_grid(seconds, step):
    """Return offsets from 0 to ``seconds`` inclusive, spaced by ``step``."""
    seconds = float(seconds)
    step = float(step)
    if step <= 0.0:
        raise ValueError("detection step must be positive")
    grid = list(np.arange(0.0, seconds, step))
    if not grid or grid[-1] < seconds:
        grid.append(seconds)
    return np.asarray(grid, dtype=float)


def dense_offsets(perilune_dts, seconds, window_s, step_s):
    """Offsets within ``window_s`` of each perilune, spaced by ``step_s``."""
    if window_s <= 0.0 or step_s <= 0.0:
        return np.zeros(0)
    values = []
    for epoch in perilune_dts:
        start = max(0.0, float(epoch) - float(window_s))
        stop = min(float(seconds), float(epoch) + float(window_s))
        values.extend(np.arange(start, stop + 0.5 * step_s, step_s))
    if not values:
        return np.zeros(0)
    clipped = np.clip(np.asarray(values, dtype=float), 0.0, float(seconds))
    return np.unique(np.round(clipped, decimals=6))


def radial_rate(states):
    radius = np.linalg.norm(states[:, :3], axis=1)
    return np.sum(states[:, :3] * states[:, 3:6], axis=1) / np.maximum(radius, 1e-15)


def detect_perilunes(times, states, radius_km=MOON_RADIUS_KM):
    """Detect perilune crossings of one trajectory.

    Returns arrays of time, altitude and speed. A start at perilune is
    included when the initial radial rate is non-negative and the next
    sample is outbound, or when the initial radial rate is essentially zero.
    """
    times = np.asarray(times, dtype=float)
    states = np.asarray(states, dtype=float)
    rdot = radial_rate(states)
    speed = np.linalg.norm(states[:, 3:6], axis=1)
    altitude = np.linalg.norm(states[:, :3], axis=1) - radius_km
    found_t, found_alt, found_speed = [], [], []
    if abs(rdot[0]) < 1e-8 or (rdot[0] >= 0.0 and (len(rdot) == 1 or rdot[1] >= rdot[0])):
        found_t.append(float(times[0]))
        found_alt.append(float(altitude[0]))
        found_speed.append(float(speed[0]))
    for i in range(len(times) - 1):
        if rdot[i] < 0.0 <= rdot[i + 1]:
            denom = rdot[i + 1] - rdot[i]
            frac = 0.0 if denom == 0.0 else -rdot[i] / denom
            found_t.append(float(times[i] + frac * (times[i + 1] - times[i])))
            found_alt.append(float(altitude[i] + frac * (altitude[i + 1] - altitude[i])))
            found_speed.append(float(speed[i] + frac * (speed[i + 1] - speed[i])))
    return (
        np.asarray(found_t, dtype=float),
        np.asarray(found_alt, dtype=float),
        np.asarray(found_speed, dtype=float),
    )


def interpolate_states(times, states, query):
    """Linearly interpolate a trajectory onto ``query`` offsets."""
    times = np.asarray(times, dtype=float)
    states = np.asarray(states, dtype=float)
    query = np.asarray(query, dtype=float)
    out = np.empty((len(query), states.shape[1]))
    for j in range(states.shape[1]):
        out[:, j] = np.interp(query, times, states[:, j])
    return out


def _propagate_record_one(payload):
    state7, orb, t0, seconds, detect_step, save_dts, area_to_mass = payload
    state7 = np.asarray(state7, dtype=float)
    cr = float(np.clip(state7[6], 1.0, 2.0))
    local = _copy_orb(orb)
    local["sat"]["srp"]["A"] = float(area_to_mass) * float(local["sat"]["srp"]["m"])
    local["sat"]["srp"]["CR"] = cr
    local["sat"]["srp"]["beta"] = cr * float(area_to_mass)
    grid = detection_grid(seconds, detect_step)
    times = float(t0) + grid
    runner = LunarOrbitPropagator(t0, state7[:6], {"tstep": float(detect_step)})
    traj, _ = runner._integrate(local, times, state7[:6], None, False)
    states = np.empty((len(grid), 7))
    states[:, :6] = traj
    states[:, 6] = cr
    saved = interpolate_states(grid, states, save_dts)
    event_t, event_alt, event_speed = detect_perilunes(grid, states)
    return saved, event_t, event_alt, event_speed, states[-1]


def _copy_orb(orb):
    import copy
    return copy.deepcopy(orb)


def _worker_record_batch(batch):
    return [_propagate_record_one(item) for item in batch]


def propagate_recorded(
    states,
    *,
    orb,
    t0,
    seconds,
    save_dts,
    detect_step=60.0,
    area_to_mass=AREA_TO_MASS_M2_KG,
    workers=1,
):
    """Propagate states and return saved samples plus perilune events."""
    states = np.asarray(states, dtype=float)
    save_dts = np.asarray(save_dts, dtype=float)
    payloads = [
        (states[i], orb, float(t0), float(seconds), float(detect_step), save_dts, float(area_to_mass))
        for i in range(len(states))
    ]
    records = map_batches(_worker_record_batch, payloads, workers=workers)
    saved = np.stack([row[0] for row in records])
    finals = np.stack([row[4] for row in records])
    n_events = max((len(row[1]) for row in records), default=0)
    event_t = np.full((len(states), n_events), np.nan)
    event_alt = np.full((len(states), n_events), np.nan)
    event_speed = np.full((len(states), n_events), np.nan)
    for i, row in enumerate(records):
        count = len(row[1])
        event_t[i, :count] = row[1]
        event_alt[i, :count] = row[2]
        event_speed[i, :count] = row[3]
    return {
        "saved": saved,
        "final": finals,
        "event_time": event_t,
        "event_altitude_km": event_alt,
        "event_speed_km_s": event_speed,
    }


def nominal_perilunes(orb, t0, x0, seconds, detect_step=60.0):
    """Nominal perilune offsets, including the start if it is a perilune."""
    grid = detection_grid(seconds, detect_step)
    runner = LunarOrbitPropagator(t0, x0, {"tstep": float(detect_step)})
    times = float(t0) + grid
    traj, _ = runner._integrate(orb, times, x0, None, False)
    event_t, _, _ = detect_perilunes(grid, traj)
    return event_t, grid, traj


def build_initial_states(method, mean, sig, skew, kurt, n, seed, n_femc=47):
    """Build the initial ensemble for one method."""
    mean = np.asarray(mean, dtype=float)
    if method == "mc":
        states = sample_independent(n, mean, sig, skew, kurt, seed)
        states[:, 6], clips = clip_cr(states[:, 6])
        return states, None, clips
    if method == "femc":
        states, _ = fourth_order_ensemble(
            n_femc, mean, sig, skew, kurt, allow_reduced_kurtosis=True,
        )
        states[:, 6], clips = clip_cr(states[:, 6])
        return states, None, clips
    if method in {"house", "srhouse"}:
        dist = gaussian_distribution(mean, np.diag(np.asarray(sig, dtype=float) ** 2), skew=skew, kurt=kurt)
        if method == "srhouse":
            points, _, weights, _ = house_sigma_points(dist, delta=None)
            if weights[0] < SRHOUSE_DELTA:
                points, _, weights, _ = house_sigma_points(dist, delta=HOUSE_DELTA)
        else:
            points, _, weights, _ = house_sigma_points(dist, delta=HOUSE_DELTA)
        points[:, 6], clips = clip_cr(points[:, 6])
        return points, weights, clips
    raise ValueError(f"unknown method {method}")


def shard_path(out_dir, method, index):
    return Path(out_dir) / "shards" / f"{method}_{index:05d}.npz"


def write_shard(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def shard_complete(path, expected_n):
    path = Path(path)
    if not path.is_file():
        return False
    with np.load(path) as data:
        return "final" in data.files and len(data["final"]) == expected_n


def run_method(
    method,
    states,
    *,
    orb,
    t0,
    seconds,
    out_dir,
    workers,
    resume=False,
    shard_size=256,
    detect_step=60.0,
    dense_window_s=2400.0,
    dense_step_s=60.0,
    weights=None,
    area_to_mass=AREA_TO_MASS_M2_KG,
    restart_chunk=3600.0,
):
    """Propagate one method, writing resumable shards and an assembled file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = default_workers(workers)
    nominal_events, grid, nominal_traj = nominal_perilunes(
        orb, t0, np.asarray(orb["_nominal6"], dtype=float), seconds, detect_step,
    )
    dense = dense_offsets(nominal_events, seconds, dense_window_s, dense_step_s)
    save_dts = np.unique(np.concatenate([
        np.asarray([0.0, float(seconds)]),
        nominal_events,
        dense,
    ]))
    np.savez(
        out_dir / "nominal.npz",
        t0=float(t0),
        seconds=float(seconds),
        detect_grid=grid,
        nominal_traj=nominal_traj,
        perilune_dts=nominal_events,
        save_dts=save_dts,
        dense_dts=dense,
        cr=float(orb.get("_cr", 1.3)),
    )

    n = len(states)
    shard_size = max(1, int(shard_size))
    n_shards = (n + shard_size - 1) // shard_size
    started = time.perf_counter()
    done = 0
    for index in range(n_shards):
        start = index * shard_size
        stop = min(n, start + shard_size)
        path = shard_path(out_dir, method, index)
        if resume and shard_complete(path, stop - start):
            done += stop - start
            print(f"{method} shard {index + 1}/{n_shards} already complete", flush=True)
            continue
        shard_states = states[start:stop]
        if method == "element-restart":
            record = _run_element_restart_record(
                shard_states, orb, t0, seconds, save_dts, detect_step,
                area_to_mass, workers, restart_chunk,
            )
        else:
            record = propagate_recorded(
                shard_states, orb=orb, t0=t0, seconds=seconds, save_dts=save_dts,
                detect_step=detect_step, area_to_mass=area_to_mass, workers=workers,
            )
        write_shard(
            path,
            index0=start,
            initial=shard_states,
            saved=record["saved"],
            final=record["final"],
            event_time=record["event_time"],
            event_altitude_km=record["event_altitude_km"],
            event_speed_km_s=record["event_speed_km_s"],
            save_dts=save_dts,
        )
        done += stop - start
        elapsed = time.perf_counter() - started
        rate = done / max(elapsed, 1e-9)
        remaining = (n - done) / max(rate, 1e-9)
        print(
            f"{method} {done}/{n} samples, elapsed {elapsed:.1f} s, ETA {remaining:.1f} s",
            flush=True,
        )

    assembled = assemble_shards(out_dir, method, n)
    if weights is not None:
        assembled["weights"] = np.asarray(weights, dtype=float)
    np.savez(out_dir / f"{method}_ensemble.npz", **assembled)
    _write_moment_history(out_dir, method, assembled, weights)
    return assembled


def _run_element_restart_record(
    states, orb, t0, seconds, save_dts, detect_step, area_to_mass, workers, chunk,
):
    """Propagate with element-space restarts and record the requested epochs."""
    from .femc import _element_restart

    states = np.asarray(states, dtype=float).copy()
    states[:, 6], _ = clip_cr(states[:, 6])
    n_chunks = max(1, int(round(float(seconds) / float(chunk))))
    dt = float(seconds) / n_chunks
    save_dts = np.asarray(save_dts, dtype=float)
    saved = np.full((len(states), len(save_dts), 7), np.nan)
    trajectories = []
    elapsed = 0.0
    epoch = float(t0)
    for index in range(n_chunks):
        record = propagate_recorded(
            states, orb=orb, t0=epoch, seconds=dt, save_dts=detection_grid(dt, detect_step),
            detect_step=detect_step, area_to_mass=area_to_mass, workers=workers,
        )
        # propagate_recorded saves the requested offsets of this chunk.
        # Rebuild the chunk trajectory from those saved detection offsets.
        local_grid = detection_grid(dt, detect_step)
        chunk_states = record["saved"]
        trajectories.append((elapsed + local_grid, chunk_states))
        for j, query in enumerate(save_dts):
            if elapsed - 1e-9 <= query <= elapsed + dt + 1e-9:
                saved[:, j, :] = interpolate_ensemble(local_grid, chunk_states, query - elapsed)
        states = record["final"]
        states[:, 6], _ = clip_cr(states[:, 6])
        if index < n_chunks - 1:
            states = _element_restart(states)
            states[:, 6], _ = clip_cr(states[:, 6])
        elapsed += dt
        epoch += dt

    event_rows = []
    for member in range(len(states)):
        times = np.concatenate([item[0] for item in trajectories])
        series = np.concatenate([item[1][member] for item in trajectories])
        # Chunk boundaries repeat. Keep the first sample at each time.
        _, unique = np.unique(np.round(times, decimals=6), return_index=True)
        unique.sort()
        event_rows.append(detect_perilunes(times[unique], series[unique]))
    n_events = max((len(row[0]) for row in event_rows), default=0)
    event_t = np.full((len(states), n_events), np.nan)
    event_alt = np.full((len(states), n_events), np.nan)
    event_speed = np.full((len(states), n_events), np.nan)
    for member, row in enumerate(event_rows):
        count = len(row[0])
        event_t[member, :count] = row[0]
        event_alt[member, :count] = row[1]
        event_speed[member, :count] = row[2]
    if np.isnan(saved).any():
        raise RuntimeError("element-restart recording missed a requested epoch")
    return {
        "saved": saved,
        "final": states,
        "event_time": event_t,
        "event_altitude_km": event_alt,
        "event_speed_km_s": event_speed,
    }


def interpolate_ensemble(times, states, query):
    """Interpolate an ``(n, nt, d)`` trajectory to one offset."""
    out = np.empty((states.shape[0], states.shape[2]))
    for member in range(states.shape[0]):
        out[member] = interpolate_states(times, states[member], [query])[0]
    return out


def assemble_shards(out_dir, method, n):
    """Concatenate completed shards in sample order."""
    out_dir = Path(out_dir)
    shards = sorted((out_dir / "shards").glob(f"{method}_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards for {method} in {out_dir}")
    parts = [np.load(path) for path in shards]
    order = np.argsort([int(part["index0"]) for part in parts])
    parts = [parts[i] for i in order]
    assembled = {
        "initial": np.concatenate([part["initial"] for part in parts]),
        "saved": np.concatenate([part["saved"] for part in parts]),
        "final": np.concatenate([part["final"] for part in parts]),
        "event_time": _pad_concat([part["event_time"] for part in parts]),
        "event_altitude_km": _pad_concat([part["event_altitude_km"] for part in parts]),
        "event_speed_km_s": _pad_concat([part["event_speed_km_s"] for part in parts]),
        "save_dts": parts[0]["save_dts"],
    }
    for part in parts:
        part.close()
    if len(assembled["final"]) != n:
        raise RuntimeError(f"{method} assembled {len(assembled['final'])} of {n} samples")
    return assembled


def _pad_concat(arrays):
    width = max(array.shape[1] for array in arrays)
    padded = []
    for array in arrays:
        if array.shape[1] == width:
            padded.append(array)
            continue
        extra = np.full((array.shape[0], width - array.shape[1]), np.nan)
        padded.append(np.concatenate([array, extra], axis=1))
    return np.concatenate(padded)


def _write_moment_history(out_dir, method, assembled, weights):
    from .femc import moments
    from .house import cartesian_moments

    saved = assembled["saved"]
    dts = assembled["save_dts"]
    n_times = saved.shape[1]
    dim = saved.shape[2]
    hist = {key: np.empty((n_times, dim)) for key in ("mean", "std", "skew", "exkurt", "skew_g1", "exkurt_g2")}
    for k in range(n_times):
        if weights is None:
            stats = moments(saved[:, k, :])
        else:
            stats = cartesian_moments(saved[:, k, :], weights)
            stats["skew_g1"] = stats["skew"]
            stats["exkurt_g2"] = stats["exkurt"]
        for key in hist:
            hist[key][k] = stats[key]
    np.savez(Path(out_dir) / f"{method}_moment_history.npz", save_dts=dts, **hist)


def save_bootstrap_bands(out_dir, method, assembled, n_boot, seed):
    """Write bootstrap 16-84% bands for skewness and excess kurtosis."""
    saved = assembled["saved"]
    rng = np.random.default_rng(seed)
    n, n_times, dim = saved.shape
    skew = np.empty((n_boot, n_times, dim))
    exkurt = np.empty((n_boot, n_times, dim))
    from .femc import moments
    for b in range(n_boot):
        draw = saved[rng.integers(0, n, n)]
        for k in range(n_times):
            stats = moments(draw[:, k, :])
            skew[b, k] = stats["skew"]
            exkurt[b, k] = stats["exkurt"]
    np.savez(
        Path(out_dir) / f"{method}_bootstrap_bands.npz",
        save_dts=assembled["save_dts"],
        skew_lo=np.quantile(skew, 0.16, axis=0),
        skew_hi=np.quantile(skew, 0.84, axis=0),
        exkurt_lo=np.quantile(exkurt, 0.16, axis=0),
        exkurt_hi=np.quantile(exkurt, 0.84, axis=0),
        n_boot=n_boot,
    )


def write_manifest(out_dir, payload):
    path = Path(out_dir) / "manifest.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
