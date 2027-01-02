"""Compare Cartesian and element-space FEMC restarts on the 7-D ELFO case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cislunar_propagator import LoadModel, LoadState, kernels
from cislunar_propagator.femc import (
    AREA_TO_MASS_M2_KG,
    clip_cr,
    femc_restart_7d,
    make_lunar_propagator_7d,
    moments,
    propagate_ensemble_7d,
)
from cislunar_propagator.fourth_order import fourth_order_ensemble, sample_independent

# Reuse the scenario helpers without importing the example as a package.
import importlib.util

_SPEC = importlib.util.spec_from_file_location(
    "elfo_nongaussian7", Path(__file__).with_name("elfo_nongaussian7.py"),
)
_SCENARIO = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SCENARIO)
CR0 = _SCENARIO.CR0
KURT = _SCENARIO.KURT
SIG = _SCENARIO.SIG
SKEW = _SCENARIO.SKEW
perilune_state = _SCENARIO.perilune_state

LABELS = ("x", "y", "z", "vx", "vy", "vz", "Cr")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=72.0)
    parser.add_argument("--n", type=int, default=47)
    parser.add_argument("--chunk", type=float, default=3600.0)
    parser.add_argument("--mc", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    seconds = args.hours * 3600.0
    args.output.mkdir(parents=True, exist_ok=True)

    with kernels():
        orb = LoadState("ELFO", LoadModel("Ref"))
        orb["sat"]["srp"]["A"] = AREA_TO_MASS_M2_KG * float(orb["sat"]["srp"]["m"])
        orb["sat"]["srp"]["CR"] = CR0
        orb["sat"]["srp"]["beta"] = CR0 * AREA_TO_MASS_M2_KG
        t0, x_peri, _ = perilune_state(
            orb, float(orb["sat"]["t0"]), np.asarray(orb["sat"]["X0iner"], dtype=float),
        )
        mean = np.concatenate([x_peri, [CR0]])
        nominal = propagate_ensemble_7d(mean[None, :], seconds, orb=orb, t0=t0)[0]
        nodes, _ = fourth_order_ensemble(
            args.n, mean, SIG, SKEW, KURT, allow_reduced_kurtosis=True,
        )
        nodes[:, 6], _ = clip_cr(nodes[:, 6])

        fixed = propagate_ensemble_7d(
            nodes, seconds, orb=orb, t0=t0, workers=args.workers,
        )
        results = {"FEMC-fixed": moments(fixed, nominal)}

        for name, space in (("FEMC-cartesian-restart", "cartesian"), ("FEMC-element-restart", "elements")):
            propagator = make_lunar_propagator_7d(orb, t0, workers=args.workers)
            stats = femc_restart_7d(
                nodes, propagator, seconds, chunk=args.chunk, nominal=nominal,
                space=space, return_final=True,
            )
            print(name, "rejected", stats.get("n_rejected"), "of", int(stats.get("n_chunks", 1)) - 1)
            results[name] = stats

        mc_path = args.output / "elfo_nongaussian7.json"
        if mc_path.exists() and args.mc == 2000:
            payload = json.loads(mc_path.read_text(encoding="utf-8"))
            results["MC"] = {
                key: np.asarray(value) for key, value in payload["methods"]["MC"].items()
            }
        else:
            mc0 = sample_independent(args.mc, mean, SIG, SKEW, KURT, 11)
            mc0[:, 6], _ = clip_cr(mc0[:, 6])
            mc = propagate_ensemble_7d(mc0, seconds, orb=orb, t0=t0, workers=args.workers)
            results["MC"] = moments(mc, nominal)

    mc_std = np.asarray(results["MC"]["std"], dtype=float)
    lines = [
        "# FEMC restart comparison, 7-D ELFO",
        "",
        "Both restarts redraw fourth-order nodes in whitened space so the",
        "ensemble matches the current mean, covariance, and per-axis skewness",
        "and kurtosis. The element restart uses modified equinoctial elements",
        "`(p, f, g, h, k, L)` with `L` unwrapped about the ensemble mean, and",
        "`Cr` is the seventh coordinate in both restarts.",
        "",
        "| Method | Rejected redraws |",
        "| --- | ---: |",
    ]
    for name, stats in results.items():
        rejected = stats.get("n_rejected", "n/a")
        lines.append(f"| {name} | {rejected} |")
    lines.append("")
    for i, axis in enumerate(LABELS):
        lines += [
            f"## {axis}",
            "",
            "| Method | Std | Std rel. err vs MC | Skew | Excess kurtosis | G1 | G2 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, stats in results.items():
            g1 = np.asarray(stats.get("skew_g1", np.full(7, np.nan)), dtype=float)
            g2 = np.asarray(stats.get("exkurt_g2", np.full(7, np.nan)), dtype=float)
            std = float(np.asarray(stats["std"], dtype=float)[i])
            rel = (std - mc_std[i]) / mc_std[i]
            lines.append(
                f"| {name} | {std:.6e} | {rel:.4f} | "
                f"{float(np.asarray(stats['skew'], dtype=float)[i]):.4f} | "
                f"{float(np.asarray(stats['exkurt'], dtype=float)[i]):.4f} | "
                f"{g1[i]:.4f} | {g2[i]:.4f} |"
            )
        lines.append("")
    path = args.output / "elfo_restart_compare.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    serial = {}
    for name, stats in results.items():
        serial[name] = {
            key: np.asarray(value).tolist() if isinstance(value, np.ndarray) else value
            for key, value in stats.items()
            if key not in {"final", "betas", "cov", "weights"}
        }
    (args.output / "elfo_restart_compare.json").write_text(
        json.dumps(serial, indent=2), encoding="utf-8",
    )
    print("Wrote", path)


if __name__ == "__main__":
    main()
