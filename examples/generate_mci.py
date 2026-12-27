"""Initialize phased relays from the rotating references and propagate in J2000."""

import numpy as np
import spiceypy as spice

from cislunar_propagator import (
    LoadModel, LunarOrbitPropagator, cr3bp_to_mci, kernels, relay_state,
)


def main():
    # Phase offsets in the three-DRO and three-NRHO navigation scenarios.
    with kernels():
        epoch = spice.str2et("2024 JAN 01 00:00:00")
        model = LoadModel("Ref")
        for family, start_deg in [("dro", 0), ("nrho", 60)]:
            for phase in range(start_deg, 360, 120):
                x0 = cr3bp_to_mci(relay_state(family, phase), epoch)
                runner = LunarOrbitPropagator(epoch, x0, {"tstep": 60})
                _, states = runner.propagate(model, tspan=3600)
                r0, r1 = np.linalg.norm(states[[0, -1], :3], axis=1)
                print(f"{family.upper()} {phase:3d}° radius {r0:.3f} to {r1:.3f} km in one hour")


if __name__ == "__main__":
    main()
