"""Reproduce scripts/testLRO.py with the 2020 start, DOP853 and static SRP."""

import argparse
from pathlib import Path

import numpy as np

from cislunar_propagator import propagate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", default=600, type=float, help="Use 86400 for the original day")
    parser.add_argument("--output", type=Path, default=Path("output/ORBdata.csv"))
    parser.add_argument("--propagator", choices=["cartesian", "mgeqoe"], default="cartesian")
    parser.add_argument("--model", choices=["Fast", "Ref"], default="Ref")
    args = parser.parse_args()
    times, states = propagate(
        "RefLRO", args.duration, 30, model=args.model, method="DOP853",
        rtol=1e-8, atol=1e-12, propagator=args.propagator,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.output, np.column_stack([times, states]), delimiter=",",
        header="t,X,Y,Z,VX,VY,VZ", comments="",
    )
    print(f"Wrote {len(times)} Moon-centered J2000 states to {args.output}")


if __name__ == "__main__":
    main()
