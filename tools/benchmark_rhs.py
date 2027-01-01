"""Time the force-model RHS before and after the evaluation speed-up.

The legacy path is the original gravity()/prophpop() implementation: pxfrm2,
spkezr, and the vectorized spherical-harmonic routine at every degree,
including degree zero.
"""

from __future__ import annotations

import argparse
import time
from functools import lru_cache

import numpy as np
import spiceypy as spice

from cislunar_propagator import LoadModel, LoadState, LunarOrbitPropagator, kernels
from cislunar_propagator.forces.accelrel import accelrel
from cislunar_propagator.forces.prophpop import prophpop


def point_mass_model():
    """Fast model reduced to point-mass Earth, Moon and Sun."""
    model = LoadModel("Fast")
    harmonics = model["prop"]["harmonics"]
    harmonics["degree"] = harmonics["order"] = 0
    harmonics["degreeE"] = harmonics["orderE"] = 0
    model["pointMasses"]["M"][0] = 1.9884e30
    model["pointMasses"]["GM"][0] = model["const"]["G"] * model["pointMasses"]["M"][0]
    model["pointMasses"]["GM"][1] = 0.0
    model["sat"]["rel"] = 0
    model["sat"]["alb"]["enabled"] = False
    model["sat"]["srp"]["CR"] = 0.0
    return model


@lru_cache(maxsize=8)
def _legacy_factors(n, m):
    factors = []
    for i in range(2, n + 1):
        j = np.arange(min(i - 2, m) + 1)
        a = np.sqrt((2 * i + 1) / ((i - j) * (i + j)))
        b = np.sqrt(((i + j - 1) * (i - j - 1)) / (2 * i - 3))
        factors.append((a * np.sqrt(2 * i - 1), a * b))
    return factors


def _legacy_legendre(n, m, fi):
    pnm = np.zeros((n + 1, m + 1))
    dpnm = np.zeros_like(pnm)
    s, c = np.sin(fi), np.cos(fi)
    pnm[0, 0] = 1.0
    j = np.arange(1, m + 1)
    if m:
        factors = np.sqrt((2 * j + 1) / (2 * j))
        factors[0] = np.sqrt(3)
        pnm[j, j] = np.cumprod(factors * c)
        dpnm[j, j] = -j * s * factors * pnm[j - 1, j - 1]
    j = np.arange(min(n, m + 1))
    f = np.sqrt(2 * j + 3)
    pnm[j + 1, j] = f * s * pnm[j, j]
    dpnm[j + 1, j] = f * (c * pnm[j, j] + s * dpnm[j, j])
    for i, (a, b) in enumerate(_legacy_factors(n, m), 2):
        k = len(a)
        prev = pnm[i - 1, :k]
        pnm[i, :k] = a * s * prev - b * pnm[i - 2, :k]
        dpnm[i, :k] = a * (s * dpnm[i - 1, :k] + c * prev) - b * dpnm[i - 2, :k]
    return pnm, dpnm


def _legacy_accelharmonic(r, E, n_max, m_max, Cnm, Snm, GM, R_ref):
    x, y, z = E @ r
    rho = np.hypot(x, y)
    d = np.hypot(rho, z)
    latgc = np.arctan2(z, rho)
    lon = np.arctan2(y, x) if rho else 0.0
    pnm, dpnm = _legacy_legendre(n_max, m_max, latgc)
    n = np.arange(n_max + 1)
    m = np.arange(m_max + 1)
    cos_m, sin_m = np.cos(m * lon), np.sin(m * lon)
    C = Cnm[:n_max + 1, :m_max + 1]
    S = Snm[:n_max + 1, :m_max + 1]
    terms = C * cos_m + S * sin_m
    weights = (GM / d**2) * (R_ref / d) ** n
    radial = -np.dot(weights * (n + 1), np.sum(pnm * terms, axis=1))
    north = np.dot(weights, np.sum(dpnm * terms, axis=1))
    if rho == 0:
        east = 0.0
        if m_max:
            east = -np.sign(z) * np.dot(weights, dpnm[:, 1] * S[:, 1])
    else:
        east = np.dot(weights, np.sum(pnm * m * (S * cos_m - C * sin_m), axis=1))
        east *= d / rho
    horizontal = (rho * radial - z * north) / d
    a_bf = np.array([
        horizontal * np.cos(lon) - east * np.sin(lon),
        horizontal * np.sin(lon) + east * np.cos(lon),
        (z * radial + rho * north) / d,
    ])
    return E.T @ a_bf


def _legacy_point_masses(r, names, gm, t, frame, central):
    acc = np.zeros(3)
    for j, name in enumerate(names):
        if gm[j] == 0:
            continue
        r0j = spice.spkezr(name, t, frame, "NONE", central)[0][:3]
        rjs = r - r0j
        acc += gm[j] * (-r0j / np.linalg.norm(r0j)**3 - rjs / np.linalg.norm(rjs)**3)
    return acc


def legacy_gravity(t, state, model):
    """Original gravity() evaluation used as the before timing."""
    pos = state[:3]
    frame = model["frame"]
    moon, earth = model["centralPlanet"], model["Earth"]
    harmonics = model["prop"]["harmonics"]
    rotation = spice.pxfrm2(frame["from"], frame["to"], t, t).T
    acc = _legacy_accelharmonic(
        pos, rotation, harmonics["degree"], harmonics["order"],
        harmonics["Cnm"], harmonics["Snm"], moon["GM"], moon["RE"],
    )
    if earth["GM"]:
        rotation = spice.pxfrm2(frame["fromE"], frame["to"], t, t).T
        earth_pos = spice.spkezr("EARTH", t, frame["to"], "NONE", "MOON")[0][:3]
        args = (
            rotation, harmonics["degreeE"], harmonics["orderE"],
            harmonics["ECnm"], harmonics["ESnm"], earth["GM"], earth["RE"],
        )
        acc += (
            _legacy_accelharmonic(pos - earth_pos, *args)
            - _legacy_accelharmonic(-earth_pos, *args)
        )
    bodies = model["pointMasses"]
    acc += _legacy_point_masses(
        pos, bodies["stringName"], bodies["GM"], t, frame["integr"],
        moon["stringName"],
    )
    if model["sat"]["rel"]:
        acc += accelrel(
            pos, state[3:6], moon["GM"], model["sat"]["rel"], model["const"]["c"]
        )
    return acc


def _legacy_srp(state, srp, const, t, frame, central, model):
    xb = spice.spkezr("SUN", t, frame, "NONE", central)[0]
    u = xb[:3] - state[:3]
    u_norm = np.linalg.norm(u)
    if u_norm == 0:
        u_norm = 1e-10
    u = u / u_norm
    r = np.linalg.norm(xb[:3])
    r_l = np.linalg.norm(state[:3])
    d = np.sqrt(r**2 - model["centralPlanet"]["RE"] ** 2)
    d_l = np.linalg.norm(state[:3] - xb[:3])
    cos_eta = d / r
    cos_eta_l = (r**2 + d_l**2 - r_l**2) / (2 * r * d_l)
    if (cos_eta_l > cos_eta) and (d_l > d):
        return np.zeros(3)
    pressure = const["Ls"] / (4 * np.pi * const["c"] * 1e3 * d_l**2 * 1e6)
    return -(pressure * srp["A"] * srp["CR"] * 1e-3 / srp["m"]) * u


def _legacy_albedo(state, sat, const, t, frame, central, model):
    xb = spice.spkezr("EARTH", t, frame, "NONE", central)[0]
    xs = spice.spkezr("SUN", t, frame, "NONE", central)[0]
    u = xb[:3] - state[:3]
    u = u / np.linalg.norm(u)
    r_s = np.linalg.norm(xs[:3] - xb[:3])
    r = np.linalg.norm(xb[:3])
    r_l = np.linalg.norm(state[:3])
    d = np.sqrt(r**2 - model["centralPlanet"]["RE"] ** 2)
    d_l = np.linalg.norm(state[:3] - xb[:3])
    cos_eta = d / r
    cos_eta_l = (r**2 + d_l**2 - r_l**2) / (2 * r * d_l)
    if (cos_eta_l > cos_eta) and (d_l > d):
        return np.zeros(3)
    pressure = const["Ls"] / (4 * np.pi * const["c"] * 1e3 * r_s**2 * 1e6)
    pressure = pressure / 4 * sat["alb"]["CR"] * (6371 / d_l) ** 2
    return -(pressure * sat["srp"]["A"] * sat["srp"]["CR"] / sat["srp"]["m"]) * u * 1e-3


def legacy_radiation(t, state, model):
    """Original radiation() path, including the zero-vector default."""
    sat = model["sat"]
    srp = sat["srp"]
    acc = np.zeros(3)
    if srp["stochastic"] or srp["CR"]:
        acc = _legacy_srp(
            state, srp, model["const"], t, model["frame"]["integr"],
            model["centralPlanet"]["stringName"], model,
        )
    if sat["alb"]["enabled"]:
        acc += _legacy_albedo(
            state, sat, model["const"], t, model["frame"]["integr"],
            model["centralPlanet"]["stringName"], model,
        )
    return acc


def legacy_prophpop(t, state, model):
    """Original RHS, including radiation with uncached SPICE lookups."""
    acc = legacy_gravity(t, state, model) + legacy_radiation(t, state, model)
    return np.concatenate((state[3:6], acc))


def _time_calls(fn, n, warmup):
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(n):
        fn()
    return 1e3 * (time.perf_counter() - start) / n


def _propagate(orbit, loader, duration, options):
    model = LoadState(orbit, loader())
    runner = LunarOrbitPropagator(model["sat"]["t0"], model["sat"]["X0iner"], options)
    start = time.perf_counter()
    runner.propagate(model, tspan=duration)
    return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=1500, help="RHS samples per case")
    parser.add_argument("--days", type=float, default=2.0, help="propagation length")
    args = parser.parse_args()

    cases = [
        ("point-mass ELFO", "efo", point_mass_model, False),
        ("Fast ELFO", "efo", lambda: LoadModel("Fast"), False),
        ("Fast NRHO", "nrho", lambda: LoadModel("Fast"), False),
        ("Fast DRO", "dro", lambda: LoadModel("Fast"), False),
        ("Ref ELFO", "efo", lambda: LoadModel("Ref"), True),
        ("Ref LRO", "llr", lambda: LoadModel("Ref"), True),
    ]

    print(f"{'case':<16} {'before ms':>10} {'after ms':>10} {'speedup':>8}")
    with kernels():
        t_pm = spice.str2et("2024-03-10 UTC")
        for label, orbit, loader, slow in cases:
            model = LoadState(orbit, loader())
            state = model["sat"]["X0iner"]
            t = t_pm if label.startswith("point-mass") else model["sat"]["t0"]
            n = max(200, args.calls // 5) if slow else args.calls
            warmup = 40 if slow else 150
            before = _time_calls(lambda: legacy_prophpop(t, state, model), n, warmup)
            after = _time_calls(lambda: prophpop(t, state, model), n, warmup)
            print(f"{label:<16} {before:10.4f} {after:10.4f} {before / after:7.2f}x")

        duration = args.days * 86400
        print(f"\nPropagation wall time, {args.days:g} day arcs (Ref LRO is 600 s)")
        print(f"{'case':<16} {'seconds':>10}")
        prop_cases = [
            ("point-mass ELFO", "efo", point_mass_model, duration,
             {"tstep": 600, "rtol": 1e-13, "atol": 1e-15}),
            ("Fast ELFO", "efo", lambda: LoadModel("Fast"), duration, {"tstep": 600}),
            ("Fast NRHO", "nrho", lambda: LoadModel("Fast"), duration, {"tstep": 600}),
            ("Fast DRO", "dro", lambda: LoadModel("Fast"), duration, {"tstep": 600}),
            ("Ref LRO", "llr", lambda: LoadModel("Ref"), 600.0, {"tstep": 60}),
        ]
        for label, orbit, loader, span, options in prop_cases:
            elapsed = _propagate(orbit, loader, span, options)
            print(f"{label:<16} {elapsed:10.3f}")


if __name__ == "__main__":
    main()
