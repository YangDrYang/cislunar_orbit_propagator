"""Compare M-GEqOE and Cartesian propagation on the four packaged orbit types."""

import argparse
import time

import numpy as np

from cislunar_propagator import LoadModel, LoadState, LunarOrbitPropagator, MGeqoePropagator, kernels


CASES = (
    ("llr", "LRO", 12 * 3600, 60),
    ("efo", "ELFO", 72 * 3600, 60),
    ("nrho", "NRHO", 7 * 86400, 1800),
    ("dro", "DRO", 14 * 86400, 3600),
)


def run_one(orbit, duration, step, model_name, propagator):
    with kernels():
        model = LoadState(orbit, LoadModel(model_name))
        cls = MGeqoePropagator if propagator == "mgeqoe" else LunarOrbitPropagator
        runner = cls(model["sat"]["t0"], model["sat"]["X0iner"], {"tstep": step})
        t0 = time.perf_counter()
        times, states = runner.propagate(model, tspan=duration)
        elapsed = time.perf_counter() - t0
    return times, states, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["Fast", "Ref", "both"], default="both")
    parser.add_argument("--short", action="store_true", help="use 600 s arcs instead of the example durations")
    args = parser.parse_args()
    modes = ("Fast", "Ref") if args.mode == "both" else (args.mode,)

    print(f"{'orbit':6} {'mode':4} {'prop':10} {'runtime_s':>10} {'max_mm':>10} {'final_mm':>10} {'max_vel':>10}")
    for orbit, label, duration, step in CASES:
        if args.short:
            duration, step = 600, 60
        for mode in modes:
            _, cart, t_cart = run_one(orbit, duration, step, mode, "cartesian")
            print(f"{label:6} {mode:4} {'cartesian':10} {t_cart:10.3f} {'':>10} {'':>10} {'':>10}")
            try:
                _, mg, t_mg = run_one(orbit, duration, step, mode, "mgeqoe")
            except ValueError as exc:
                print(f"{label:6} {mode:4} {'mgeqoe':10} {'failed':>10} {exc}")
                continue
            dpos = np.linalg.norm(mg[:, :3] - cart[:, :3], axis=1) * 1e6
            dvel = np.linalg.norm(mg[:, 3:] - cart[:, 3:], axis=1) * 1e6
            print(
                f"{label:6} {mode:4} {'mgeqoe':10} {t_mg:10.3f} "
                f"{np.max(dpos):10.4f} {dpos[-1]:10.4f} {np.max(dvel):10.5f}"
            )


if __name__ == "__main__":
    main()
