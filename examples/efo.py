"""Sample the 72-hour elliptical lunar frozen orbit from the ELFO scenario."""

import numpy as np

from cislunar_propagator import LoadModel, LoadState, LunarOrbitPropagator, kernels


def main():
    with kernels():
        model = LoadState("efo", LoadModel("Fast"))
        sat = model["sat"]
        orbit = LunarOrbitPropagator(sat["t0"], sat["X0iner"], {"tstep": 60})
        times, states = orbit.propagate(model, tspan=72 * 3600)
        radius = np.linalg.norm(states[:, :3], axis=1)
        print(f"ELFO sampled radius {radius.min():.2f}–{radius.max():.2f} km")
        print("Midpoint J2000 state (km, km/s)", orbit.get_state_at_time(times[len(times) // 2]))


if __name__ == "__main__":
    main()
