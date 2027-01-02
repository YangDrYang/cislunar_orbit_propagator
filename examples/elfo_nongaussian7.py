"""Non-Gaussian 7-D ELFO comparison with SRP and Cr in the state.

The catalog ELFO state is already at perilune to within 0.002 s. This
script advances the nominal the remaining fraction of a second so the
scenario starts where radial velocity is zero.

Dynamics use the Ref model: 150x150 lunar gravity, Sun and Jupiter,
relativity, and solar radiation pressure with lunar shadow. The state is
``[x, y, z, vx, vy, vz, Cr]`` with ``dCr/dt = 0``. Area-to-mass is
0.02 m²/kg and nominal Cr is 1.3. Cr is clipped to [1, 2].

The six Cartesian axes use skewness +1 and kurtosis 30. Cr uses
skewness 0, kurtosis 3 and sigma 0.1. Position sigma is 1 km and
velocity sigma is 1 cm/s.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from cislunar_propagator import LoadModel, LoadState, LunarOrbitPropagator, kernels
from cislunar_propagator.femc import (
    AREA_TO_MASS_M2_KG,
    clip_cr,
    make_lunar_propagator_7d,
    moments,
    propagate_ensemble_7d,
)
from cislunar_propagator.fourth_order import (
    axis_moments,
    fourth_order_ensemble,
    sample_independent,
)
from cislunar_propagator.house import (
    HOUSE_DELTA,
    SRHOUSE_DELTA,
    cartesian_moments,
    gaussian_distribution,
    house_sigma_points,
)

LABELS = ("x", "y", "z", "vx", "vy", "vz", "Cr")
UNITS = ("km", "km", "km", "km/s", "km/s", "km/s", "1")
SIG = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5, 0.1])
SKEW = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
KURT = np.array([30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 3.0])
CR0 = 1.3
METHODS = ("MC", "FEMC-47", "FEMC-large", "HOUSE", "SR-HOUSE")


def _rdot(state):
    radius = np.linalg.norm(state[:3])
    return float(np.dot(state[:3], state[3:6]) / radius)


def perilune_state(orb, t0, x0):
    """Advance to the next perilune if the supplied state is not already there."""
    if abs(_rdot(x0)) < 1e-10:
        return t0, np.asarray(x0, dtype=float), 0.0

    def rdot_after(dt):
        if dt <= 0:
            return _rdot(x0)
        runner = LunarOrbitPropagator(t0, x0, {"tstep": max(float(dt), 1e-4)})
        _, states = runner.propagate(orb, tref=t0, tspan=float(dt))
        return _rdot(states[-1])

    dt = float(brentq(rdot_after, 0.0, 60.0))
    runner = LunarOrbitPropagator(t0, x0, {"tstep": max(dt, 1e-4)})
    _, states = runner.propagate(orb, tref=t0, tspan=dt)
    return t0 + dt, states[-1], dt


def _bootstrap(samples, n_boot, seed):
    rng = np.random.default_rng(seed)
    n, d = samples.shape
    skew = np.empty((n_boot, d))
    exkurt = np.empty((n_boot, d))
    std = np.empty((n_boot, d))
    for i in range(n_boot):
        stats = moments(samples[rng.integers(0, n, n)])
        std[i] = stats["std"]
        skew[i] = stats["skew"]
        exkurt[i] = stats["exkurt"]
    return {
        "std_se": std.std(0, ddof=1),
        "skew_se": skew.std(0, ddof=1),
        "exkurt_se": exkurt.std(0, ddof=1),
        "n_boot": n_boot,
    }


def _write_tables(path_csv, path_md, results, meta, noise, notes):
    mc_std = results["MC"]["std"]
    fields = [
        "method", "axis", "unit", "mean_offset", "std", "std_rel_err_vs_mc",
        "skew", "raw4", "exkurt", "skew_g1", "exkurt_g2",
        "n_propagations", "runtime_s",
    ]
    with path_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method in METHODS:
            stats = results[method]
            for i, axis in enumerate(LABELS):
                writer.writerow({
                    "method": method,
                    "axis": axis,
                    "unit": UNITS[i],
                    "mean_offset": stats["mean_offset"][i],
                    "std": stats["std"][i],
                    "std_rel_err_vs_mc": (stats["std"][i] - mc_std[i]) / mc_std[i],
                    "skew": stats["skew"][i],
                    "raw4": stats["raw4"][i],
                    "exkurt": stats["exkurt"][i],
                    "skew_g1": stats.get("skew_g1", np.full(7, np.nan))[i],
                    "exkurt_g2": stats.get("exkurt_g2", np.full(7, np.nan))[i],
                    "n_propagations": meta[method]["n_propagations"],
                    "runtime_s": meta[method]["runtime_s"],
                })
    lines = ["# Non-Gaussian 7-D ELFO comparison", "", *notes, ""]
    lines += ["| Method | Propagations | Runtime (s) |", "| --- | ---: | ---: |"]
    for method in METHODS:
        lines.append(
            f"| {method} | {meta[method]['n_propagations']} | {meta[method]['runtime_s']:.2f} |"
        )
    lines.append("")
    for i, axis in enumerate(LABELS):
        lines += [
            f"## {axis} ({UNITS[i]})",
            "",
            "| Method | Mean offset | Std | Std rel. err vs MC | Skew | Raw 4th | Excess kurtosis | G1 skew | G2 excess kurtosis |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for method in METHODS:
            stats = results[method]
            rel = (stats["std"][i] - mc_std[i]) / mc_std[i]
            g1 = stats.get("skew_g1", np.full(7, np.nan))[i]
            g2 = stats.get("exkurt_g2", np.full(7, np.nan))[i]
            lines.append(
                f"| {method} | {stats['mean_offset'][i]:.6e} | {stats['std'][i]:.6e} | "
                f"{rel:.4f} | {stats['skew'][i]:.4f} | {stats['raw4'][i]:.4f} | "
                f"{stats['exkurt'][i]:.4f} | {g1:.4f} | {g2:.4f} |"
            )
        lines.append("")
    lines += [
        "## Monte Carlo sampling noise",
        "",
        "| Axis | SE(std) | SE(skew) | SE(excess kurtosis) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for i, axis in enumerate(LABELS):
        lines.append(
            f"| {axis} | {noise['std_se'][i]:.4e} | {noise['skew_se'][i]:.4f} | "
            f"{noise['exkurt_se'][i]:.4f} |"
        )
    path_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sample_offsets(seconds, perilune_dts, step_s):
    grid = list(np.arange(0.0, seconds + 1e-9, step_s))
    if not grid or grid[-1] < seconds - 1e-6:
        grid.append(seconds)
    marks = []
    for dt in perilune_dts:
        if 0.0 <= dt <= seconds + 1e-6:
            grid.append(float(dt))
            marks.append(float(dt))
    offsets = np.unique(np.round(np.asarray(grid, dtype=float), decimals=6))
    return offsets, np.asarray(marks, dtype=float)


def _perilune_offsets(orb, t0, x0, seconds):
    runner = LunarOrbitPropagator(t0, x0, {"tstep": 60.0})
    times, states = runner.propagate(orb, tref=t0, tspan=seconds)
    radius = np.linalg.norm(states[:, :3], axis=1)
    rdot = np.sum(states[:, :3] * states[:, 3:], axis=1) / radius
    crossings = np.where((rdot[:-1] < 0.0) & (rdot[1:] >= 0.0))[0]
    offsets = [0.0]
    for i in crossings:
        dt = float(times[i] - t0)
        if dt > 60.0:
            offsets.append(dt)
    return np.unique(np.asarray(offsets, dtype=float))


def _history_moments(history, weights, nominal_hist):
    # history: (n, nt, 7)
    nt = history.shape[1]
    d = history.shape[2]
    out = {key: np.empty((nt, d)) for key in ("mean_offset", "std", "skew", "exkurt")}
    for k in range(nt):
        if weights is None:
            stats = moments(history[:, k, :], nominal_hist[k])
        else:
            stats = cartesian_moments(history[:, k, :], weights, nominal_hist[k])
        for key in out:
            out[key][k] = stats[key]
    return out


def _bootstrap_history(history, n_boot, seed):
    rng = np.random.default_rng(seed)
    n, nt, d = history.shape
    skew = np.empty((n_boot, nt, d))
    exkurt = np.empty((n_boot, nt, d))
    for b in range(n_boot):
        draw = history[rng.integers(0, n, n)]
        for k in range(nt):
            stats = moments(draw[:, k, :])
            skew[b, k] = stats["skew"]
            exkurt[b, k] = stats["exkurt"]
    return {
        "skew_lo": np.quantile(skew, 0.16, axis=0),
        "skew_hi": np.quantile(skew, 0.84, axis=0),
        "exkurt_lo": np.quantile(exkurt, 0.16, axis=0),
        "exkurt_hi": np.quantile(exkurt, 0.84, axis=0),
    }


def _plot_histories(path, offsets, perilune_dts, histories, bands, key, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hours = offsets / 3600.0
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    colors = {
        "MC": "0.2", "FEMC-47": "C0", "FEMC-large": "C1",
        "HOUSE": "C2", "SR-HOUSE": "C3",
    }
    for i, ax in enumerate(axes.ravel()):
        if i >= 7:
            ax.axis("off")
            continue
        ax.fill_between(
            hours, bands[f"{key}_lo"][:, i], bands[f"{key}_hi"][:, i],
            color="0.8", label="MC 16-84%",
        )
        for name in METHODS:
            ax.plot(hours, histories[name][key][:, i], color=colors[name], lw=1.1, label=name)
        for dt in perilune_dts:
            ax.axvline(dt / 3600.0, color="0.5", ls=":", lw=0.8)
        ax.set_title(f"{LABELS[i]} ({UNITS[i]})")
        ax.set_xlabel("hours")
        if i == 0:
            ax.legend(fontsize=6)
    fig.suptitle(title)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot(path, mc, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    colors = {
        "MC": "0.3", "FEMC-47": "C0", "FEMC-large": "C1",
        "HOUSE": "C2", "SR-HOUSE": "C3",
    }
    for i, ax in enumerate(axes.ravel()):
        if i >= 7:
            ax.axis("off")
            continue
        ax.hist(mc[:, i], bins=40, density=True, color="0.82", label="MC")
        for name in METHODS:
            ax.axvline(results[name]["mean"][i], color=colors[name], lw=1.1, label=name)
        ax.set_title(f"{LABELS[i]} ({UNITS[i]})")
        if i == 0:
            ax.legend(fontsize=7)
    fig.suptitle("Non-Gaussian 7-D ELFO final state")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=72.0)
    parser.add_argument("--mc", type=int, default=2000)
    parser.add_argument("--n-large", type=int, default=150)
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--step-min", type=float, default=20.0, help="history output step in minutes")
    parser.add_argument("--mc-fixed", type=int, default=200, help="Cr-fixed MC check samples")
    args = parser.parse_args()
    seconds = args.hours * 3600.0
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    with kernels():
        orb = LoadState("ELFO", LoadModel("Ref"))
        orb["sat"]["srp"]["A"] = AREA_TO_MASS_M2_KG * float(orb["sat"]["srp"]["m"])
        orb["sat"]["srp"]["CR"] = CR0
        orb["sat"]["srp"]["beta"] = CR0 * AREA_TO_MASS_M2_KG
        t_catalog = float(orb["sat"]["t0"])
        x_catalog = np.asarray(orb["sat"]["X0iner"], dtype=float)
        t0, x_peri, dt = perilune_state(orb, t_catalog, x_catalog)
        mean = np.concatenate([x_peri, [CR0]])
        print(f"Catalog epoch ET {t_catalog:.9f} s, rdot {_rdot(x_catalog):.6e} km/s")
        print(f"Perilune epoch ET {t0:.9f} s, advance {dt:.6f} s")
        print("Perilune state", x_peri)
        print("7-D mean", mean)

        results, meta, clouds = {}, {}, {}
        perilune_dts = _perilune_offsets(orb, t0, x_peri, seconds)
        offsets, perilune_marks = _sample_offsets(
            seconds, perilune_dts, args.step_min * 60.0,
        )
        print("History samples", len(offsets), "perilune offsets h", perilune_marks / 3600.0)

        t = time.perf_counter()
        nominal_hist = propagate_ensemble_7d(
            mean[None, :], seconds, orb=orb, t0=t0, workers=1, sample_dts=offsets,
        )[0]
        nominal = nominal_hist[-1]
        print(f"Nominal {time.perf_counter() - t:.2f} s", nominal)

        histories = {}
        weights = {}
        for name, n, reduce in (("FEMC-47", 47, True), ("FEMC-large", args.n_large, False)):
            nodes, achieved = fourth_order_ensemble(
                n, mean, SIG, SKEW, KURT, allow_reduced_kurtosis=reduce,
            )
            nodes[:, 6], n_clip = clip_cr(nodes[:, 6])
            print(name, "initial moments", axis_moments(nodes))
            print(name, "achieved kurtosis", achieved, "Cr clips", n_clip)
            t = time.perf_counter()
            hist = propagate_ensemble_7d(
                nodes, seconds, orb=orb, t0=t0, workers=args.workers, sample_dts=offsets,
            )
            histories[name] = hist
            weights[name] = None
            results[name] = moments(hist[:, -1, :], nominal)
            clouds[name] = hist[:, -1, :]
            meta[name] = {"n_propagations": n, "runtime_s": time.perf_counter() - t}
            print(name, meta[name])

        cov = np.diag(SIG**2)
        dist = gaussian_distribution(mean, cov, skew=SKEW, kurt=KURT)
        for name, square in (("HOUSE", False), ("SR-HOUSE", True)):
            if square:
                points, _, w, kurt_used = house_sigma_points(dist, delta=None)
                if w[0] < SRHOUSE_DELTA:
                    points, _, w, kurt_used = house_sigma_points(dist, delta=HOUSE_DELTA)
            else:
                points, _, w, kurt_used = house_sigma_points(dist, delta=HOUSE_DELTA)
            points[:, 6], _ = clip_cr(points[:, 6])
            t = time.perf_counter()
            hist = propagate_ensemble_7d(
                points, seconds, orb=orb, t0=t0, workers=args.workers, sample_dts=offsets,
            )
            histories[name] = hist
            weights[name] = w
            stats = cartesian_moments(hist[:, -1, :], w, nominal)
            stats["weights"] = w
            stats["kurtosis_used"] = kurt_used
            stats["n_propagations"] = len(points)
            results[name] = stats
            clouds[name] = hist[:, -1, :]
            meta[name] = {
                "n_propagations": len(points),
                "runtime_s": time.perf_counter() - t,
            }
            print(name, "w0", float(w[0]), "kurtosis used", kurt_used)
            print(name, meta[name])

        mc0 = sample_independent(args.mc, mean, SIG, SKEW, KURT, args.seed)
        mc0[:, 6], n_clip = clip_cr(mc0[:, 6])
        print("MC initial moments", axis_moments(mc0), "Cr clips", n_clip)
        t = time.perf_counter()
        mc_hist = propagate_ensemble_7d(
            mc0, seconds, orb=orb, t0=t0, workers=args.workers, sample_dts=offsets,
        )
        histories["MC"] = mc_hist
        weights["MC"] = None
        mc = mc_hist[:, -1, :]
        results["MC"] = moments(mc, nominal)
        meta["MC"] = {"n_propagations": args.mc, "runtime_s": time.perf_counter() - t}
        print("MC", meta["MC"])

        moment_hist = {
            name: _history_moments(histories[name], weights[name], nominal_hist)
            for name in METHODS
        }
        bands = _bootstrap_history(mc_hist, min(args.boot, 200), args.seed + 2)
        np.savez(
            out / "elfo_nongaussian7_history.npz",
            offsets=offsets,
            perilune_dts=perilune_marks,
            **{f"{name}_{key}": moment_hist[name][key] for name in METHODS for key in moment_hist[name]},
        )
        _plot_histories(
            out / "elfo_nongaussian7_skew.png", offsets, perilune_marks,
            moment_hist, bands, "skew", "Skewness history",
        )
        _plot_histories(
            out / "elfo_nongaussian7_exkurt.png", offsets, perilune_marks,
            moment_hist, bands, "exkurt", "Excess kurtosis history",
        )

        # Cheaper Cr-fixed check: same FEMC-large nodes and a smaller MC,
        # with Cr held at the nominal value.
        nodes_fixed, _ = fourth_order_ensemble(
            args.n_large, mean, SIG, SKEW, KURT, allow_reduced_kurtosis=False,
        )
        nodes_fixed[:, 6] = CR0
        mc_fixed = sample_independent(args.mc_fixed, mean, SIG, SKEW, KURT, args.seed + 3)
        mc_fixed[:, 6] = CR0
        t = time.perf_counter()
        femc_fixed_final = propagate_ensemble_7d(
            nodes_fixed, seconds, orb=orb, t0=t0, workers=args.workers,
        )
        mc_fixed_final = propagate_ensemble_7d(
            mc_fixed, seconds, orb=orb, t0=t0, workers=args.workers,
        )
        fixed_runtime = time.perf_counter() - t
        fixed_femc = moments(femc_fixed_final, nominal)
        fixed_mc = moments(mc_fixed_final, nominal)
        print(f"Cr-fixed check runtime {fixed_runtime:.2f} s")
        print("Cr-fixed FEMC-large std", fixed_femc["std"])
        print("Cr-uncertain FEMC-large std", results["FEMC-large"]["std"])
        print("Cr-fixed MC std", fixed_mc["std"])

        noise = _bootstrap(mc, args.boot, args.seed + 1)
        notes = [
            f"Perilune epoch ET {t0:.9f} s, state {x_peri.tolist()}, Cr {CR0}.",
            "Ref model with SRP and lunar shadow, area-to-mass 0.02 m^2/kg.",
            "Cartesian skewness +1 and kurtosis 30; Cr skewness 0 and kurtosis 3.",
            f"MC Cr values clipped to [1, 2]: {n_clip} of {args.mc}.",
            "FEMC-47 cannot attain kurtosis 30 with equal weights; it uses the largest feasible kurtosis.",
            "FEMC restart was skipped after the Gaussian 6-D run rejected 70 of 71 redraws.",
            f"SR-HOUSE unadjusted mean weight w0 = {float(results['SR-HOUSE']['weights'][0]):.6f}.",
            f"Cr-fixed check: FEMC-large and MC-{args.mc_fixed} with Cr held at {CR0}.",
            "Cr-fixed FEMC-large std: " + ", ".join(f"{v:.6e}" for v in fixed_femc["std"]),
            "Cr-uncertain FEMC-large std: " + ", ".join(
                f"{v:.6e}" for v in results["FEMC-large"]["std"]
            ),
        ]
        _write_tables(
            out / "elfo_nongaussian7.csv",
            out / "elfo_nongaussian7.md",
            results, meta, noise, notes,
        )
        _plot(out / "elfo_nongaussian7.png", mc, results)
        print("Perilune passage hours", perilune_marks / 3600.0)
        for i, axis in enumerate(LABELS):
            series = moment_hist["MC"]["exkurt"][:, i]
            jumps = []
            for dt in perilune_marks:
                k = int(np.argmin(np.abs(offsets - dt)))
                if 0 < k < len(offsets) - 1:
                    jumps.append(series[k] - 0.5 * (series[k - 1] + series[k + 1]))
            print(
                f"MC {axis} exkurt start {series[0]:.3f} end {series[-1]:.3f} "
                f"perilune jump median {np.median(jumps) if jumps else np.nan:.3f}"
            )
        payload = {
            "t0": t0,
            "perilune_state": x_peri.tolist(),
            "mean": mean.tolist(),
            "mc_cr_clips": n_clip,
            "methods": {
                name: {k: np.asarray(v).tolist() if isinstance(v, np.ndarray) else v
                       for k, v in results[name].items() if k not in {"cov", "weights"}}
                for name in METHODS
            },
            "meta": meta,
        }
        (out / "elfo_nongaussian7.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("HOUSE vs SR-HOUSE std difference", results["HOUSE"]["std"] - results["SR-HOUSE"]["std"])
        print("Wrote", out / "elfo_nongaussian7.md")


if __name__ == "__main__":
    main()
