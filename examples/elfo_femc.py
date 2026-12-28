"""FEMC-fixed uncertainty propagation for the 72-hour ELFO case.

Initial 1-sigma values, in this package's units (km, km/s):

- 1 km on each Moon-centered J2000 position axis
- 1 cm/s = 1e-5 km/s on each velocity axis

The Fast force model matches ``examples/efo.py`` (lunar 8×8 gravity and
differential Earth 2×2; no SRP). FEMC-fixed uses a 47-node ensemble.
A larger Monte Carlo sample is drawn independently from the same
diagonal Gaussian and compared on mean, standard deviation, skewness
and excess kurtosis.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cislunar_propagator import LoadModel, LoadState, kernels
from cislunar_propagator.femc import (
    femc_fixed,
    make_lunar_propagator,
    moments,
    propagate_ensemble,
)

# Documented ELFO initial uncertainty: 1 km and 1 cm/s per axis.
SIG_POS_KM = 1.0
SIG_VEL_KM_S = 1.0e-5
SIG = np.array([SIG_POS_KM] * 3 + [SIG_VEL_KM_S] * 3)
LABELS = ("x", "y", "z", "vx", "vy", "vz")
UNITS = ("km", "km", "km", "km/s", "km/s", "km/s")


def _print_moments(title, result):
    print(title)
    header = f"{'':6} {'mean':>16} {'offset':>14} {'std':>14} {'skew':>10} {'raw4':>10} {'exkurt':>10}"
    print(header)
    offset = result.get("mean_offset", np.full(6, np.nan))
    for i, name in enumerate(LABELS):
        print(
            f"{name:6} {result['mean'][i]:16.8e} {offset[i]:14.6e} "
            f"{result['std'][i]:14.6e} {result['skew'][i]:10.4f} "
            f"{result['raw4'][i]:10.4f} {result['exkurt'][i]:10.4f}"
        )


def _print_comparison(femc, mc):
    print("FEMC-fixed minus Monte Carlo")
    print(
        f"{'':6} {'d_mean':>14} {'d_std':>14} {'d_skew':>10} {'d_exkurt':>10} "
        f"{'std_rel':>10}"
    )
    for i, name in enumerate(LABELS):
        d_mean = femc["mean"][i] - mc["mean"][i]
        d_std = femc["std"][i] - mc["std"][i]
        rel = d_std / mc["std"][i] if mc["std"][i] else np.nan
        print(
            f"{name:6} {d_mean:14.6e} {d_std:14.6e} "
            f"{femc['skew'][i] - mc['skew'][i]:10.4f} "
            f"{femc['exkurt'][i] - mc['exkurt'][i]:10.4f} {rel:10.3f}"
        )


def _save_plot(path, femc_final, mc_final, femc, mc):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), constrained_layout=True)
    for i, ax in enumerate(axes.ravel()):
        ax.hist(
            mc_final[:, i], bins=30, density=True, color="0.75",
            label=f"MC n={len(mc_final)}",
        )
        ax.plot(
            femc_final[:, i], np.zeros(len(femc_final)), "o",
            color="C0", markersize=4, label="FEMC nodes",
        )
        ax.axvline(femc["mean"][i], color="C0", lw=1.2, label="FEMC mean")
        ax.axvline(mc["mean"][i], color="C3", lw=1.0, ls="--", label="MC mean")
        ax.set_title(f"{LABELS[i]} ({UNITS[i]})")
        if i == 0:
            ax.legend(fontsize=8)
    fig.suptitle("ELFO final-state uncertainty: FEMC-fixed vs Monte Carlo")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _jsonable(result):
    return {key: np.asarray(value).tolist() for key, value in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=72.0, help="horizon in hours (72)")
    parser.add_argument("--model", choices=["Fast", "Ref"], default="Fast")
    parser.add_argument("--n", type=int, default=47, help="FEMC ensemble size (47)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--mc", type=int, default=400,
        help="Monte Carlo sample count (400). Use 0 to skip.",
    )
    parser.add_argument("--mc-seed", type=int, default=11)
    parser.add_argument(
        "--workers", type=int, default=4,
        help="process-pool size for ensemble propagation (4)",
    )
    parser.add_argument(
        "--sig-beta", type=float, default=0.0,
        help="relative SRP-scale uncertainty; used only with --model Ref",
    )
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

        print(f"ELFO {args.model}, t0 ET {t0:.6f} s, horizon {args.hours:g} h")
        print("X0 (km, km/s)", x0)
        print(
            f"Initial 1-sigma: {SIG_POS_KM:g} km position, "
            f"{SIG_VEL_KM_S:g} km/s velocity per axis"
        )
        if apply_srp:
            print(f"SRP scale beta0={beta0:g} m²/kg, sig_beta={args.sig_beta:g}")
        else:
            print("Fast model: SRP off; ensemble nodes differ only in the Cartesian state")

        propagator = make_lunar_propagator(
            orb, t0, apply_srp=apply_srp, workers=args.workers,
        )

        t_nom = time.perf_counter()
        nominal = propagate_ensemble(
            x0[None, :], seconds, orb=orb, t0=t0, workers=1,
        )[0]
        print(f"Nominal propagation {time.perf_counter() - t_nom:.2f} s")
        print("Nominal final state (km, km/s)", nominal)

        t_femc = time.perf_counter()
        femc = femc_fixed(
            x0, SIG, propagator, seconds=seconds, n=args.n, seed=args.seed,
            beta0=beta0, sig_beta=args.sig_beta, nominal=nominal,
            return_final=True,
        )
        femc_states = femc.pop("initial")
        femc_final = femc.pop("final")
        femc.pop("betas")
        femc_runtime = time.perf_counter() - t_femc
        print(f"FEMC-fixed n={args.n} runtime {femc_runtime:.2f} s")
        _print_moments("FEMC-fixed moments", femc)

        payload = {
            "orbit": "ELFO",
            "model": args.model,
            "hours": args.hours,
            "seconds": seconds,
            "sig": SIG.tolist(),
            "n_femc": args.n,
            "seed": args.seed,
            "nominal": nominal.tolist(),
            "femc_runtime_s": femc_runtime,
            "femc": _jsonable(femc),
        }

        mc_final = None
        mc = None
        if args.mc > 0:
            rng = np.random.default_rng(args.mc_seed)
            mc_states = x0 + rng.normal(size=(args.mc, 6)) * SIG
            mc_betas = np.full(args.mc, beta0)
            if apply_srp and args.sig_beta > 0:
                zs = rng.normal(size=args.mc)
                mc_betas = np.clip(beta0 * (1.0 + zs * args.sig_beta), 1e-8, None)
            t_mc = time.perf_counter()
            mc_final = propagate_ensemble(
                mc_states, seconds, orb=orb, t0=t0,
                betas=mc_betas if apply_srp else None,
                apply_srp=apply_srp, workers=args.workers,
            )
            mc = moments(mc_final, nominal)
            mc_runtime = time.perf_counter() - t_mc
            print(f"Monte Carlo n={args.mc} runtime {mc_runtime:.2f} s")
            _print_moments("Monte Carlo moments", mc)
            _print_comparison(femc, mc)
            payload.update({
                "n_mc": args.mc,
                "mc_seed": args.mc_seed,
                "mc_runtime_s": mc_runtime,
                "mc": _jsonable(mc),
            })

        json_path = out_dir / "elfo_femc.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("Wrote", json_path)

        np.savez(
            out_dir / "elfo_femc.npz",
            femc_initial=femc_states,
            femc_final=femc_final,
            mc_final=np.asarray([] if mc_final is None else mc_final),
            nominal=nominal,
            sig=SIG,
        )

        if not args.no_plot and mc_final is not None:
            plot_path = out_dir / "elfo_femc.png"
            _save_plot(plot_path, femc_final, mc_final, femc, mc)
            print("Wrote", plot_path)


if __name__ == "__main__":
    main()
