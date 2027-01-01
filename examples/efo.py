"""Sample the 72-hour elliptical lunar frozen orbit from the ELFO scenario."""

import argparse

import numpy as np

from cislunar_propagator import (
    LoadModel, LoadState, LunarOrbitPropagator, MGeqoePropagator, kernels,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propagator", choices=["cartesian", "mgeqoe"], default="cartesian")
    parser.add_argument("--model", choices=["Fast", "Ref"], default="Fast")
    args = parser.parse_args()
    with kernels():
        model = LoadState("efo", LoadModel(args.model))
        sat = model["sat"]
        cls = MGeqoePropagator if args.propagator == "mgeqoe" else LunarOrbitPropagator
        orbit = cls(sat["t0"], sat["X0iner"], {"tstep": 60})
        times, states = orbit.propagate(model, tspan=72 * 3600)
        radius = np.linalg.norm(states[:, :3], axis=1)
        print(f"ELFO sampled radius {radius.min():.2f}–{radius.max():.2f} km")
        print("Midpoint J2000 state (km, km/s)", orbit.get_state_at_time(times[len(times) // 2]))


if __name__ == "__main__":
    main()
