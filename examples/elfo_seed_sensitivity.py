"""Seed sensitivity of FEMC-fixed on the 72 h Fast ELFO case.

The original Gaussian ensemble depends on the RNG seed. The fourth-order
nodes are deterministic, so their seed spread is zero unless the axis
pairing is rolled. This script reports both spreads.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cislunar_propagator import LoadModel, LoadState, kernels
from cislunar_propagator.femc import make_ensemble, make_lunar_propagator, moments, propagate_ensemble
from cislunar_propagator.fourth_order import fourth_order_ensemble

SIG = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5])
LABELS = ("x", "y", "z", "vx", "vy", "vz")


def _spread(rows):
    stacked = {key: np.vstack([row[key] for row in rows]) for key in ("std", "skew", "exkurt")}
    return {
        key: {
            "mean": values.mean(0).tolist(),
            "std": values.std(0, ddof=1).tolist() if len(values) > 1 else np.zeros(values.shape[1]).tolist(),
            "min": values.min(0).tolist(),
            "max": values.max(0).tolist(),
        }
        for key, values in stacked.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=72.0)
    parser.add_argument("--seeds", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    seconds = args.hours * 3600.0
    args.output.mkdir(parents=True, exist_ok=True)

    with kernels():
        orb = LoadState("ELFO", LoadModel("Fast"))
        sat = orb["sat"]
        t0 = float(sat["t0"])
        x0 = np.asarray(sat["X0iner"], dtype=float)
        nominal = propagate_ensemble(x0[None, :], seconds, orb=orb, t0=t0)[0]
        propagator = make_lunar_propagator(orb, t0, workers=args.workers)

        gaussian_rows = []
        for seed in range(args.seeds):
            propagator.reset()
            states, betas = make_ensemble(x0, SIG, n=47, seed=seed)
            final = propagator(states, betas, seconds)
            stats = moments(final, nominal)
            gaussian_rows.append(stats)
            print(f"Gaussian seed {seed} std", stats["std"])

        fourth_rows = []
        mean = x0
        skew = np.zeros(6)
        kurt = np.full(6, 3.0)
        nodes, _ = fourth_order_ensemble(47, mean, SIG, skew, kurt)
        for seed in range(args.seeds):
            propagator.reset()
            rolled = np.column_stack([
                np.roll(nodes[:, j], seed * (j + 1)) for j in range(6)
            ])
            final = propagator(rolled, np.zeros(47), seconds)
            stats = moments(final, nominal)
            fourth_rows.append(stats)
            print(f"Fourth-order roll {seed} std", stats["std"])

    payload = {
        "hours": args.hours,
        "seeds": args.seeds,
        "gaussian": _spread(gaussian_rows),
        "fourth_order_roll": _spread(fourth_rows),
        "axes": list(LABELS),
    }
    path = args.output / "elfo_seed_sensitivity.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Wrote", path)
    print("Gaussian std spread", payload["gaussian"]["std"]["std"])
    print("Fourth-order roll std spread", payload["fourth_order_roll"]["std"]["std"])


if __name__ == "__main__":
    main()
