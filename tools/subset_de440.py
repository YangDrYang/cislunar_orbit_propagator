"""Copy original DE440 segments for the bodies and dates used by the model."""

import argparse
from pathlib import Path

import spiceypy as spice


# Earth-Moon barycenter, Jupiter barycenter, Sun, Moon and Earth.
BODIES = {3, 5, 10, 301, 399}
# Includes the full ITRF93 coverage plus a margin for frame differencing.
START_ET, END_ET = -172800.0, 808_000_000.0


def subset(source: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    handle = spice.dafopr(str(source))
    try:
        segments = []
        spice.dafbfs(handle)
        while spice.daffna():
            descriptor = spice.dafgs()[:5]
            bounds, ids = spice.dafus(descriptor, 2, 6)
            if ids[0] in BODIES and bounds[0] <= START_ET and bounds[1] >= END_ET:
                segments.append((ids[0], descriptor, spice.dafgn()))
        if {body for body, _, _ in segments} != BODIES:
            raise ValueError("Missing expected DE440 segments or time coverage")

        notes = [
            "Subset of JPL de440.bsp created with SPKSUB for cislunar propagation.",
            f"ET bounds {START_ET} to {END_ET}. Body IDs 3, 5, 10, 301, 399.",
            "Original file comments follow.",
        ]
        done = False
        while not done:
            count, lines, done = spice.dafec(handle, 1000, 1024)
            notes.extend(lines[:count])
        new = spice.spkopn(str(output), "Cislunar DE440 subset", 0)
        try:
            for _, descriptor, name in segments:
                spice.spksub(handle, descriptor, name, START_ET, END_ET, new)
            spice.dafac(new, notes)
        finally:
            spice.spkcls(new)
    finally:
        spice.dafcls(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    subset(args.source, args.output)
