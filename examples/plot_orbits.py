"""Plot paths from the two propagators in their respective frames."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cislunar_propagator import TU_SECONDS, propagate, propagate_cr3bp, reference_orbit
from cislunar_propagator.cr3bp import MU


def plane(orbit, duration):
    """Project J2000 positions onto the initial orbital plane in km."""
    _, states = propagate(orbit, duration, step_s=20)
    r, v = states[0, :3], states[0, 3:]
    up = r / np.linalg.norm(r)
    side = v - up * (v @ up)
    return states[:, :3] @ np.column_stack([side / np.linalg.norm(side), up])


def rotating(family, axes):
    """Integrate a loop, then center the projection on the Moon in LU."""
    times, states = reference_orbit(family)
    arc = propagate_cr3bp(states[0], times)
    arc[:, 0] -= 1 - MU
    return arc[:, axes], times[-1] * TU_SECONDS / 86400


def panel(ax, path, title, detail, scale, unit, color):
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    ax.set_title(title, fontsize=15, color="#152d46", weight="bold", pad=19)
    ax.text(0.5, 1.005, detail, fontsize=10, ha="center", color="#40576b",
            transform=ax.transAxes)
    ax.plot(*path.T, color=color, lw=2.4)
    if unit == "km":
        ax.add_patch(plt.Circle((0, 0), 1738, color="#c2ccd6", zorder=1))
    else:
        ax.scatter(0, 0, s=25, color="#60748a", zorder=3)
    ax.scatter(*path[0], s=55, color=color, edgecolors="white", zorder=4)
    # Draw a centered scale bar in the same data units as the path.
    bottom = path[:, 1].min()
    span = np.ptp(path[:, 1])
    y = bottom - 0.10 * span
    x = path[:, 0].min() + 0.5 * np.ptp(path[:, 0])
    ax.plot([x - scale / 2, x + scale / 2], [y, y], color="#40576b", lw=1.5)
    ax.text(x, y - 0.03 * span, f"{scale:,} {unit}", fontsize=10,
            ha="center", va="top", color="#40576b")
    ax.margins(x=0.08, y=0.10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("output/orbits.png"))
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.1))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.09, top=0.79, wspace=0.07)
    panel(axes[0], plane("llr", 7200), "LRO", "J2000 orbital plane  ·  2 h",
          1000, "km", "#007979")
    panel(axes[1], plane("efo", 43200), "ELFO", "J2000 orbital plane  ·  12 h",
          5000, "km", "#007979")
    for ax, family, dims, label, scale in [
        (axes[2], "nrho", [1, 2], "Y–Z", 0.05), (axes[3], "dro", [0, 1], "X–Y", 0.2)
    ]:
        path, days = rotating(family, dims)
        panel(ax, path, family.upper(), f"Rotating {label}  ·  {days:.2f} d",
              scale, "LU", "#8552b5")
    fig.text(0.5, 0.035, "Gray marks the Moon. The colored dot marks the initial state.",
             ha="center", color="#40576b", fontsize=10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
