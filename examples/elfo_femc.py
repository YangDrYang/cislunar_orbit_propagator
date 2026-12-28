"""ELFO uncertainty comparison: MC, FEMC, HOUSE and SR-HOUSE.

Initial 1-sigma values, in this package's units (km, km/s):

- 1 km on each Moon-centered J2000 position axis
- 1 cm/s = 1e-5 km/s on each velocity axis

HOUSE and SR-HOUSE start from a Gaussian: skewness 0, kurtosis 3.
HOUSE uses delta = 0; SR-HOUSE uses delta = -0.5, matching
orbDetHOUSE ``scripts/testOrbDetDenseMeasMC.cpp``.

The Fast force model matches ``examples/efo.py``. The default Monte
Carlo reference uses 2000 samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from cislunar_propagator import LoadModel, LoadState, kernels
from cislunar_propagator.femc import (
    femc_fixed,
    femc_restart,
    make_lunar_propagator,
    moments,
    propagate_ensemble,
)
from cislunar_propagator.house import (
    GAUSSIAN_KURTOSIS,
    GAUSSIAN_SKEW,
    HOUSE_DELTA,
    SRHOUSE_DELTA,
    house_predict,
)

SIG_POS_KM = 1.0
SIG_VEL_KM_S = 1.0e-5
SIG = np.array([SIG_POS_KM] * 3 + [SIG_VEL_KM_S] * 3)
LABELS = ("x", "y", "z", "vx", "vy", "vz")
UNITS = ("km", "km", "km", "km/s", "km/s", "km/s")
METHODS = ("MC", "FEMC-fixed", "FEMC-restart", "HOUSE", "SR-HOUSE")


def _print_moments(title, result):
    print(title)
    print(
        f"{'':6} {'mean':>16} {'offset':>14} {'std':>14} {'skew':>10} "
        f"{'raw4':>10} {'exkurt':>10}"
    )
    offset = result.get("mean_offset", np.full(6, np.nan))
    for i, name in enumerate(LABELS):
        print(
            f"{name:6} {result['mean'][i]:16.8e} {offset[i]:14.6e} "
            f"{result['std'][i]:14.6e} {result['skew'][i]:10.4f} "
            f"{result['raw4'][i]:10.4f} {result['exkurt'][i]:10.4f}"
        )


def _bootstrap_mc(samples, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(samples)
    skew = np.empty((n_boot, 6))
    exkurt = np.empty((n_boot, 6))
    std = np.empty((n_boot, 6))
    mean = np.empty((n_boot, 6))
    for i in range(n_boot):
        draw = samples[rng.integers(0, n, n)]
        stats = moments(draw)
        mean[i] = stats["mean"]
        std[i] = stats["std"]
        skew[i] = stats["skew"]
        exkurt[i] = stats["exkurt"]
    return {
        "mean_se": mean.std(0, ddof=1),
        "std_se": std.std(0, ddof=1),
        "skew_se": skew.std(0, ddof=1),
        "exkurt_se": exkurt.std(0, ddof=1),
        "n_boot": n_boot,
    }


def _save_plot(path, clouds, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "MC": "0.35",
        "FEMC-fixed": "C0",
        "FEMC-restart": "C1",
        "HOUSE": "C2",
        "SR-HOUSE": "C3",
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.0), constrained_layout=True)
    mc = clouds["MC"]
    for i, ax in enumerate(axes.ravel()):
        ax.hist(mc[:, i], bins=40, density=True, color="0.8", label=f"MC n={len(mc)}")
        for name in METHODS:
            ax.axvline(
                results[name]["mean"][i], color=colors[name],
                lw=1.2, ls="--" if name != "MC" else "-", label=f"{name} mean",
            )
        if "FEMC-fixed" in clouds:
            ax.plot(
                clouds["FEMC-fixed"][:, i],
                np.zeros(len(clouds["FEMC-fixed"])),
                "o", color="C0", markersize=3.5, label="FEMC-fixed nodes",
            )
        ax.set_title(f"{LABELS[i]} ({UNITS[i]})")
        if i == 0:
            ax.legend(fontsize=7)
    fig.suptitle("ELFO final-state uncertainty: MC, FEMC, HOUSE, SR-HOUSE")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _jsonable(result):
    skip = {"points", "sigma0", "weights", "cov"}
    out = {}
    for key, value in result.items():
        if key in skip:
            continue
        if isinstance(value, np.ndarray):
            out[key] = value.tolist()
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def _write_tables(out_dir, results, meta, mc_noise):
    csv_path = out_dir / "elfo_comparison.csv"
    fieldnames = [
        "method", "axis", "unit", "mean_offset", "std", "skew", "raw4",
        "exkurt", "std_rel_err_vs_mc", "n_propagations", "runtime_s",
    ]
    rows = []
    mc_std = results["MC"]["std"]
    for method in METHODS:
        stats = results[method]
        for i, axis in enumerate(LABELS):
            rel = (
                (stats["std"][i] - mc_std[i]) / mc_std[i]
                if mc_std[i] else np.nan
            )
            rows.append({
                "method": method,
                "axis": axis,
                "unit": UNITS[i],
                "mean_offset": stats["mean_offset"][i],
                "std": stats["std"][i],
                "skew": stats["skew"][i],
                "raw4": stats["raw4"][i],
                "exkurt": stats["exkurt"][i],
                "std_rel_err_vs_mc": rel,
                "n_propagations": meta[method]["n_propagations"],
                "runtime_s": meta[method]["runtime_s"],
            })
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_dir / "elfo_comparison.md"
    lines = [
        "# ELFO 72 h final-state moments",
        "",
        "Initial 1-sigma: 1 km and 1 cm/s per axis. HOUSE/SR-HOUSE use "
        f"Gaussian skew {GAUSSIAN_SKEW:g} and kurtosis {GAUSSIAN_KURTOSIS:g}; "
        f"HOUSE delta = {HOUSE_DELTA:g}, SR-HOUSE delta = {SRHOUSE_DELTA:g}.",
        "",
        "| Method | Propagations | Runtime (s) |",
        "| --- | ---: | ---: |",
    ]
    for method in METHODS:
        lines.append(
            f"| {method} | {meta[method]['n_propagations']} | "
            f"{meta[method]['runtime_s']:.2f} |"
        )
    lines += ["", "## Moments by axis", ""]
    for i, axis in enumerate(LABELS):
        lines += [
            f"### {axis} ({UNITS[i]})",
            "",
            "| Method | Mean offset | Std | Skew | Raw 4th | Excess kurtosis | Std rel. err vs MC |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for method in METHODS:
            stats = results[method]
            rel = (stats["std"][i] - mc_std[i]) / mc_std[i]
            lines.append(
                f"| {method} | {stats['mean_offset'][i]:.6e} | {stats['std'][i]:.6e} | "
                f"{stats['skew'][i]:.4f} | {stats['raw4'][i]:.4f} | "
                f"{stats['exkurt'][i]:.4f} | {rel:.4f} |"
            )
        lines.append("")
    lines += [
        "## Monte Carlo sampling noise",
        "",
        f"Bootstrap standard errors from {mc_noise['n_boot']} resamples of the "
        f"{meta['MC']['n_propagations']}-sample Monte Carlo cloud.",
        "",
        "| Axis | SE(mean) | SE(std) | SE(skew) | SE(excess kurtosis) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for i, axis in enumerate(LABELS):
        lines.append(
            f"| {axis} | {mc_noise['mean_se'][i]:.4e} | {mc_noise['std_se'][i]:.4e} | "
            f"{mc_noise['skew_se'][i]:.4f} | {mc_noise['exkurt_se'][i]:.4f} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=72.0, help="horizon in hours (72)")
    parser.add_argument("--model", choices=["Fast", "Ref"], default="Fast")
    parser.add_argument("--n", type=int, default=47, help="FEMC ensemble size (47)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mc", type=int, default=2000, help="Monte Carlo samples (2000)")
    parser.add_argument("--mc-seed", type=int, default=11)
    parser.add_argument("--boot", type=int, default=500, help="MC bootstrap resamples (500)")
    parser.add_argument("--chunk", type=float, default=3600.0, help="FEMC-restart chunk (s)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sig-beta", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    seconds = float(args.hours) * 3600.0
    apply_srp = args.model == "Ref"
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    with kernels():
        orb = LoadState("ELFO", LoadModel(args.model))
        sat = orb["sat"]
        t0 = float(sat["t0"])
        x0 = np.asarray(sat["X0iner"], dtype=float)
        beta0 = float(sat["srp"]["beta"]) if apply_srp else 0.0
        sig_beta = float(args.sig_beta) if apply_srp else 0.0
        cov = np.diag(SIG**2)

        print(f"ELFO {args.model}, t0 ET {t0:.6f} s, horizon {args.hours:g} h")
        print("X0 (km, km/s)", x0)
        print(
            f"Initial 1-sigma: {SIG_POS_KM:g} km position, "
            f"{SIG_VEL_KM_S:g} km/s velocity per axis"
        )
        print(
            f"HOUSE/SR-HOUSE: Gaussian skew={GAUSSIAN_SKEW:g}, "
            f"kurtosis={GAUSSIAN_KURTOSIS:g}, HOUSE delta={HOUSE_DELTA:g}, "
            f"SR-HOUSE delta={SRHOUSE_DELTA:g}"
        )

        t_nom = time.perf_counter()
        nominal = propagate_ensemble(
            x0[None, :], seconds, orb=orb, t0=t0, workers=1,
        )[0]
        print(f"Nominal propagation {time.perf_counter() - t_nom:.2f} s")
        print("Nominal final state (km, km/s)", nominal)

        results = {}
        clouds = {}
        meta = {}

        t0_femc = time.perf_counter()
        prop = make_lunar_propagator(orb, t0, apply_srp=apply_srp, workers=args.workers)
        femc = femc_fixed(
            x0, SIG, prop, seconds=seconds, n=args.n, seed=args.seed,
            beta0=beta0, sig_beta=sig_beta, nominal=nominal, return_final=True,
        )
        clouds["FEMC-fixed"] = femc.pop("final")
        femc.pop("initial")
        femc.pop("betas")
        results["FEMC-fixed"] = femc
        meta["FEMC-fixed"] = {
            "n_propagations": args.n,
            "runtime_s": time.perf_counter() - t0_femc,
        }
        print(f"FEMC-fixed n={args.n} runtime {meta['FEMC-fixed']['runtime_s']:.2f} s")
        _print_moments("FEMC-fixed moments", femc)

        t0_rst = time.perf_counter()
        prop = make_lunar_propagator(orb, t0, apply_srp=apply_srp, workers=args.workers)
        restart = femc_restart(
            x0, SIG, prop, seconds=seconds, chunk=args.chunk, n=args.n,
            seed=args.seed, beta0=beta0, sig_beta=sig_beta, nominal=nominal,
            return_final=True,
        )
        clouds["FEMC-restart"] = restart.pop("final")
        n_chunks = restart.pop("n_chunks")
        restart.pop("betas")
        results["FEMC-restart"] = restart
        meta["FEMC-restart"] = {
            "n_propagations": args.n * n_chunks,
            "runtime_s": time.perf_counter() - t0_rst,
        }
        print(
            f"FEMC-restart n={args.n} chunks={n_chunks} "
            f"runtime {meta['FEMC-restart']['runtime_s']:.2f} s"
        )
        _print_moments("FEMC-restart moments", restart)

        t0_house = time.perf_counter()
        prop = make_lunar_propagator(orb, t0, apply_srp=apply_srp, workers=args.workers)
        house = house_predict(
            x0, cov, prop, seconds, nominal=nominal, return_points=True,
        )
        clouds["HOUSE"] = house.pop("points")
        house.pop("sigma0")
        results["HOUSE"] = house
        meta["HOUSE"] = {
            "n_propagations": house["n_propagations"],
            "runtime_s": time.perf_counter() - t0_house,
        }
        print(f"HOUSE runtime {meta['HOUSE']['runtime_s']:.2f} s")
        _print_moments("HOUSE moments", house)

        t0_sr = time.perf_counter()
        prop = make_lunar_propagator(orb, t0, apply_srp=apply_srp, workers=args.workers)
        srhouse = house_predict(
            x0, cov, prop, seconds, square_root=True, nominal=nominal,
            return_points=True,
        )
        clouds["SR-HOUSE"] = srhouse.pop("points")
        srhouse.pop("sigma0")
        results["SR-HOUSE"] = srhouse
        meta["SR-HOUSE"] = {
            "n_propagations": srhouse["n_propagations"],
            "runtime_s": time.perf_counter() - t0_sr,
        }
        print(f"SR-HOUSE runtime {meta['SR-HOUSE']['runtime_s']:.2f} s")
        _print_moments("SR-HOUSE moments", srhouse)

        if args.mc <= 0:
            raise SystemExit("Monte Carlo reference is required for the comparison tables")
        rng = np.random.default_rng(args.mc_seed)
        mc_states = x0 + rng.normal(size=(args.mc, 6)) * SIG
        mc_betas = np.full(args.mc, beta0)
        if apply_srp and sig_beta > 0:
            zs = rng.normal(size=args.mc)
            mc_betas = np.clip(beta0 * (1.0 + zs * sig_beta), 1e-8, None)
        t0_mc = time.perf_counter()
        mc_final = propagate_ensemble(
            mc_states, seconds, orb=orb, t0=t0,
            betas=mc_betas if apply_srp else None,
            apply_srp=apply_srp, workers=args.workers,
        )
        mc = moments(mc_final, nominal)
        clouds["MC"] = mc_final
        results["MC"] = mc
        meta["MC"] = {
            "n_propagations": args.mc,
            "runtime_s": time.perf_counter() - t0_mc,
        }
        print(f"Monte Carlo n={args.mc} runtime {meta['MC']['runtime_s']:.2f} s")
        _print_moments("Monte Carlo moments", mc)

        mc_noise = _bootstrap_mc(mc_final, args.boot, seed=args.mc_seed + 1)
        print("MC bootstrap standard errors")
        print(f"{'':6} {'SE(std)':>12} {'SE(skew)':>10} {'SE(exkurt)':>12}")
        for i, name in enumerate(LABELS):
            print(
                f"{name:6} {mc_noise['std_se'][i]:12.4e} "
                f"{mc_noise['skew_se'][i]:10.4f} {mc_noise['exkurt_se'][i]:12.4f}"
            )

        csv_path, md_path = _write_tables(out_dir, results, meta, mc_noise)
        print("Wrote", csv_path)
        print("Wrote", md_path)

        payload = {
            "orbit": "ELFO",
            "model": args.model,
            "hours": args.hours,
            "sig": SIG.tolist(),
            "house_delta": HOUSE_DELTA,
            "srhouse_delta": SRHOUSE_DELTA,
            "gaussian_skew": GAUSSIAN_SKEW,
            "gaussian_kurtosis": GAUSSIAN_KURTOSIS,
            "nominal": nominal.tolist(),
            "methods": {name: _jsonable(results[name]) for name in METHODS},
            "meta": meta,
            "mc_noise": _jsonable(mc_noise),
        }
        json_path = out_dir / "elfo_femc.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("Wrote", json_path)

        np.savez(
            out_dir / "elfo_femc.npz",
            mc_final=mc_final,
            femc_final=clouds["FEMC-fixed"],
            restart_final=clouds["FEMC-restart"],
            house_final=clouds["HOUSE"],
            srhouse_final=clouds["SR-HOUSE"],
            nominal=nominal,
            sig=SIG,
        )

        if not args.no_plot:
            plot_path = out_dir / "elfo_femc.png"
            _save_plot(plot_path, clouds, results)
            print("Wrote", plot_path)


if __name__ == "__main__":
    main()
