"""Distant retrograde orbit with the original three-relay phase check."""

import argparse

import numpy as np

from cislunar_propagator import (
    TU_SECONDS, propagate, propagate_cr3bp, reference_orbit, relay_state,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propagator", choices=["cartesian", "mgeqoe"], default="cartesian")
    parser.add_argument("--model", choices=["Fast", "Ref"], default="Fast")
    args = parser.parse_args()
    # Adapted from test_dro_cr3bp_constellation.py. Advance for two periods.
    tu, _ = reference_orbit("dro")
    period = tu[-1]
    print(f"CR3BP period {period * TU_SECONDS / 86400:.3f} days")
    for phase in (0, 120, 240):
        initial = relay_state("dro", phase)
        arc = propagate_cr3bp(initial, period * np.arange(7) / 3)
        shifted = relay_state("dro", phase + 120)
        print(f"{phase:3d}° normalized phase error {np.max(abs(arc[1] - shifted)):.2e}, "
              f"two-period closure error {np.max(abs(arc[-1] - initial)):.2e}")

    # The stored DRO14 seed is a separate inertial example. Do not assume closure.
    try:
        _, states = propagate(
            "dro", 14 * 86400, step_s=3600, model=args.model, propagator=args.propagator
        )
    except ValueError as exc:
        print(f"DRO14 {args.propagator} propagation stopped: {exc}")
        return
    r = np.linalg.norm(states[:, :3], axis=1)
    print(f"DRO14 J2000 arc, sampled radius {r.min():.1f}–{r.max():.1f} km")


if __name__ == "__main__":
    main()
