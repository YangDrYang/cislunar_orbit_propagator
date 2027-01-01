"""Propagate a phase ensemble of one DRO on the batched CR3BP integrator.

Uses JAX on a GPU when both are available, and the NumPy backend otherwise.
"""

import numpy as np

from cislunar_propagator import propagate_batch, relay_state


def main():
    phases = np.linspace(0.0, 330.0, 12)
    seeds = np.stack([relay_state("dro", phase) for phase in phases])
    times, states, info = propagate_batch(
        seeds, duration=0.25, step=0.01, dynamics="cr3bp"
    )
    radii = np.linalg.norm(states[:, -1, :3], axis=1)
    print(
        f"{info['backend']} on {info['device']}: "
        f"{states.shape[0]} orbits, {times.size} samples"
    )
    print(f"final rotating radii: min {radii.min():.6f} LU, max {radii.max():.6f} LU")


if __name__ == "__main__":
    main()
