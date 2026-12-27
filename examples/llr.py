"""Low lunar orbit using the 2024 Lunar Reconnaissance Orbiter state."""

import numpy as np

from cislunar_propagator import propagate


def main():
    # SPICE LRO relative to MOON in J2000, NONE, 600 ET seconds after start.
    # Source product lrorg_2023349_2024075_v01.bsp (see AUDIT.md).
    reference_km = np.array([-791.2821799756769, 1466.7265919459487, -791.6038340718062])
    for model in ("Fast", "Ref"):
        _, states = propagate("llr", duration_s=600, step_s=30, model=model)
        error_m = 1000 * np.linalg.norm(states[-1, :3] - reference_km)
        print(f"LRO {model} position difference from SPK at 600 s = {error_m:.3f} m")

    # The full 12-hour low lunar orbit arc from the 2024 navigation scenario.
    times, states = propagate("RefLRO_2024", 12 * 3600, step_s=60)
    radius = np.linalg.norm(states[:, :3], axis=1)
    print(f"{len(times)} samples, Moon-centered radius {radius.min():.2f}–{radius.max():.2f} km")


if __name__ == "__main__":
    main()
