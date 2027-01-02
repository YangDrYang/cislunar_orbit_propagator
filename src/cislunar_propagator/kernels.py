"""Manage the process-wide SPICE kernel pool without changing directories."""

from contextlib import contextmanager
from pathlib import Path

import spiceypy as spice
from spiceypy.utils.exceptions import SpiceFRAMEDATANOTFOUND, SpiceSPKINSUFFDATA


DATA = Path(__file__).resolve().parent / "data"
_DEFAULT_KERNELS = (
    "de440_cislunar.bsp",
    "pck00011.tpc",
    "naif0012.tls",
    "moon_pa_de421_1900-2050.bpc",
    "moon_080317.tf",
    "moon_assoc_me.tf",
    "earth_000101_250808_250512.bpc",
)


def load_default_kernels():
    """Furnish the packaged kernels and leave them loaded."""
    for name in _DEFAULT_KERNELS:
        path = DATA / "kernels" / name
        if not path.is_file():
            raise FileNotFoundError(f"Required SPICE kernel missing: {path}")
        spice.furnsh(str(path))


@contextmanager
def kernels(*additional_paths):
    """Load packaged kernels, then optional overrides, for the scope of a block.

    SPICE state is process-wide. Use one block around a batch of serial runs.
    Do not share the kernel pool across threads.
    """
    paths = [DATA / "kernels" / name for name in _DEFAULT_KERNELS]
    paths.extend(Path(p).expanduser().resolve() for p in additional_paths)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required SPICE kernel missing: {path}")

    active = {
        Path(spice.kdata(i, "ALL")[0]).resolve()
        for i in range(spice.ktotal("ALL"))
    }
    loaded = []
    try:
        for path in paths:
            if path not in active:
                spice.furnsh(str(path))
                loaded.append(path)
                active.add(path)
        yield
    except (SpiceFRAMEDATANOTFOUND, SpiceSPKINSUFFDATA) as exc:
        raise RuntimeError(
            "SPICE lacks coverage for the requested body, frame or epoch. "
            "Bundled J2000 propagation covers 2000-01-01 to 2025-08-08 00:00 UTC. "
            "Supply additional kernels covering the entire arc. "
            f"{exc}"
        ) from exc
    finally:
        for path in reversed(loaded):
            spice.unload(str(path))
