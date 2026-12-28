#!/usr/bin/env python3
"""Verify the packaged SPICE kernels and print their sizes and sources."""

from pathlib import Path

KERNELS = {
    "de440_cislunar.bsp": "Subset of NAIF de440s.bsp made by tools/subset_de440.py",
    "earth_000101_250808_250512.bpc": "NAIF Earth orientation kernel, packaged subset",
    "moon_pa_de421_1900-2050.bpc": "NAIF moon_pa_de421_1900-2050.bpc",
    "pck00011.tpc": "NAIF pck00011.tpc",
    "naif0012.tls": "NAIF naif0012.tls",
    "moon_080317.tf": "NAIF moon_080317.tf",
    "moon_assoc_me.tf": "NAIF moon association frame kernel",
}


def main():
    root = Path(__file__).resolve().parents[1] / "src" / "cislunar_propagator" / "data" / "kernels"
    total = 0
    for name, source in KERNELS.items():
        path = root / name
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        size = path.stat().st_size
        total += size
        print(f"{name:32} {size / 1e6:7.3f} MB  {source}")
    print(f"{'total':32} {total / 1e6:7.3f} MB")
    print("NAIF generic kernels: https://naif.jpl.nasa.gov/pub/naif/generic_kernels/")


if __name__ == "__main__":
    main()
