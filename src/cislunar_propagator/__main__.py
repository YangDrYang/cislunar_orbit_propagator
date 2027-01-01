"""Run an inertial orbit and optionally save samples to CSV."""

import argparse
from pathlib import Path

import numpy as np
from spiceypy.utils.exceptions import SpiceyError

from .orbit_propagator import propagate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit", help="llr, efo, nrho, dro or an original LoadState name")
    parser.add_argument("--duration", type=float, default=3600, help="elapsed seconds (3600)")
    parser.add_argument("--step", type=float, default=60, help="output interval in seconds (60)")
    parser.add_argument("--model", choices=["Fast", "Ref"], default="Fast")
    parser.add_argument(
        "--propagator", choices=["cartesian", "mgeqoe"], default="cartesian",
        help="Cartesian DOP853 (default) or M-GEqOE",
    )
    parser.add_argument("--csv", type=Path, help="write ET and J2000 states to this file")
    args = parser.parse_args()
    try:
        times, states = propagate(
            args.orbit, args.duration, args.step, model=args.model,
            propagator=args.propagator,
        )
    except (ValueError, RuntimeError, FileNotFoundError, SpiceyError) as exc:
        parser.error(str(exc))

    radius = np.linalg.norm(states[:, :3], axis=1)
    print(f"{args.orbit} ({args.model}), Moon-centered J2000, {len(times)} samples")
    print(f"ET {times[0]:.6f} to {times[-1]:.6f} s")
    print(f"Sampled radius {radius.min():.3f} to {radius.max():.3f} km")
    print("Final position (km)", states[-1, :3])
    print("Final velocity (km/s)", states[-1, 3:])
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            args.csv, np.column_stack((times, states)), delimiter=",",
            header="et_s,x_km,y_km,z_km,vx_km_s,vy_km_s,vz_km_s", comments="",
        )


if __name__ == "__main__":
    main()
