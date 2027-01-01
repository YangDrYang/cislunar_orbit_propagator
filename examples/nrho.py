"""Near-rectilinear halo orbit in J2000 and a separate rotating reference."""

import argparse

import numpy as np

from cislunar_propagator import (
    TU_SECONDS, cr3bp_to_mci, kernels, propagate, propagate_cr3bp, reference_orbit,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propagator", choices=["cartesian", "mgeqoe"], default="cartesian")
    parser.add_argument("--model", choices=["Fast", "Ref"], default="Fast")
    args = parser.parse_args()
    times, states = propagate(
        "nrho", 7 * 86400, step_s=1800, model=args.model, propagator=args.propagator
    )
    r = np.linalg.norm(states[:, :3], axis=1)
    print(f"Seven-day J2000 arc, sampled radius {r.min():.1f}–{r.max():.1f} km")

    # Only the first CAPSTONE-like CSV state seeds the CR3BP integration.
    tu, reference = reference_orbit("nrho")
    rotating = propagate_cr3bp(reference[0], tu)
    print(f"CR3BP period {tu[-1] * TU_SECONDS / 86400:.3f} days")
    print("Largest normalized component difference", np.max(abs(rotating - reference)))
    with kernels():
        start = cr3bp_to_mci(rotating[0], times[0])
    print("Mapped CSV start (km, km/s)", start)
    print("Stored NRHO start (km, km/s)", states[0])


if __name__ == "__main__":
    main()
