"""Post-process saved ELFO ensembles without propagating again."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .femc import moments
from .frames import cartesian_to_mee_frame, cartesian_to_rtn
from .house import cartesian_moments

LABELS = {
    "j2000": ("x", "y", "z", "vx", "vy", "vz", "Cr"),
    "rtn": ("R", "T", "N", "vR", "vT", "vN", "Cr"),
    "mee": ("p", "f", "g", "h", "k", "L", "Cr"),
}


def _stats(samples, weights, nominal):
    if weights is None:
        return moments(samples, nominal)
    stats = cartesian_moments(samples, weights, nominal)
    stats["skew_g1"] = stats["skew"]
    stats["exkurt_g2"] = stats["exkurt"]
    return stats


def bootstrap_se(samples, weights, n_boot, seed):
    """Bootstrap standard errors of std, skewness and excess kurtosis."""
    samples = np.asarray(samples, dtype=float)
    if weights is not None or n_boot <= 1:
        nan = np.full(samples.shape[1], np.nan)
        return {"std_se": nan, "skew_se": nan, "exkurt_se": nan}
    rng = np.random.default_rng(seed)
    n = len(samples)
    std = np.empty((n_boot, samples.shape[1]))
    skew = np.empty_like(std)
    exkurt = np.empty_like(std)
    for i in range(n_boot):
        stats = moments(samples[rng.integers(0, n, n)])
        std[i] = stats["std"]
        skew[i] = stats["skew"]
        exkurt[i] = stats["exkurt"]
    return {
        "std_se": std.std(0, ddof=1),
        "skew_se": skew.std(0, ddof=1),
        "exkurt_se": exkurt.std(0, ddof=1),
    }


def frame_samples(samples, nominal, frame):
    if frame == "j2000":
        return np.asarray(samples, dtype=float)
    if frame == "rtn":
        return cartesian_to_rtn(samples, nominal)
    if frame == "mee":
        return cartesian_to_mee_frame(samples)
    raise ValueError(f"unknown frame {frame}")


def analyse_run(out_dir, *, n_boot=200, seed=1, methods=None):
    """Compute J2000, RTN and MEE moments from saved ensembles."""
    out_dir = Path(out_dir)
    nominal = np.load(out_dir / "nominal.npz")
    save_dts = nominal["save_dts"]
    perilune_dts = nominal["perilune_dts"]
    nominal_saved = _nominal_saved(nominal, save_dts)
    if methods is None:
        methods = [
            path.name.replace("_ensemble.npz", "")
            for path in sorted(out_dir.glob("*_ensemble.npz"))
        ]
    report = {"methods": {}, "perilune_dts": perilune_dts.tolist(), "save_dts": save_dts.tolist()}
    lines = ["# ELFO uncertainty post-processing", ""]
    for method in methods:
        data = np.load(out_dir / f"{method}_ensemble.npz")
        weights = data["weights"] if "weights" in data.files else None
        report["methods"][method] = {}
        for frame in ("j2000", "rtn", "mee"):
            lines += [f"## {method} / {frame}", ""]
            frame_report = {"final": {}, "perilune": []}
            final = frame_samples(data["final"], nominal_saved[-1], frame)
            final_nominal = frame_samples(nominal_saved[-1][None, :], nominal_saved[-1], frame)[0]
            stats = _stats(final, weights, final_nominal)
            noise = bootstrap_se(final, weights, n_boot, seed)
            frame_report["final"] = _json_stats(stats, noise)
            lines += _stats_table(frame, stats, noise)
            for epoch in perilune_dts:
                index = int(np.argmin(np.abs(save_dts - epoch)))
                cloud = frame_samples(data["saved"][:, index, :], nominal_saved[index], frame)
                node = frame_samples(nominal_saved[index][None, :], nominal_saved[index], frame)[0]
                stats_p = _stats(cloud, weights, node)
                noise_p = bootstrap_se(cloud, weights, n_boot, seed + index + 1)
                frame_report["perilune"].append({
                    "time_s": float(save_dts[index]),
                    **_json_stats(stats_p, noise_p),
                })
            report["methods"][method][frame] = frame_report
            lines += ["", f"### {method} {frame} perilune excess kurtosis", ""]
            header = "| Pass | Time (h) | " + " | ".join(LABELS[frame]) + " |"
            lines += [header, "| --- | ---: | " + " | ".join(["---:"] * len(LABELS[frame])) + " |"]
            for i, row in enumerate(frame_report["perilune"]):
                values = " | ".join(f"{v:.4f}" for v in row["exkurt"])
                lines.append(f"| {i} | {row['time_s'] / 3600.0:.4f} | {values} |")
            lines.append("")
        _plot_method(out_dir, method, data, nominal_saved, save_dts, perilune_dts, weights)
        data.close()
    nominal.close()
    (out_dir / "postprocess.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "postprocess.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _nominal_saved(nominal, save_dts):
    grid = nominal["detect_grid"]
    traj = nominal["nominal_traj"]
    out = np.empty((len(save_dts), 7))
    for j in range(6):
        out[:, j] = np.interp(save_dts, grid, traj[:, j])
    out[:, 6] = float(nominal["cr"]) if "cr" in nominal.files else 1.3
    return out


def _json_stats(stats, noise):
    payload = {}
    for key in ("mean", "mean_offset", "std", "skew", "exkurt", "skew_g1", "exkurt_g2"):
        if key in stats:
            payload[key] = np.asarray(stats[key], dtype=float).tolist()
    for key, value in noise.items():
        payload[key] = np.asarray(value, dtype=float).tolist()
    return payload


def _stats_table(frame, stats, noise):
    lines = [
        "| Axis | Mean offset | Std | Skew | Excess kurtosis | G1 | G2 | SE(std) | SE(skew) | SE(exkurt) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    offset = stats.get("mean_offset", np.zeros_like(stats["std"]))
    for i, axis in enumerate(LABELS[frame]):
        lines.append(
            f"| {axis} | {offset[i]:.6e} | {stats['std'][i]:.6e} | {stats['skew'][i]:.4f} | "
            f"{stats['exkurt'][i]:.4f} | {stats['skew_g1'][i]:.4f} | {stats['exkurt_g2'][i]:.4f} | "
            f"{noise['std_se'][i]:.4e} | {noise['skew_se'][i]:.4f} | {noise['exkurt_se'][i]:.4f} |"
        )
    lines.append("")
    return lines


def _plot_method(out_dir, method, data, nominal_saved, save_dts, perilune_dts, weights):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    final = data["final"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), constrained_layout=True)
    for i, ax in enumerate(axes.ravel()):
        if i >= 7:
            ax.axis("off")
            continue
        ax.hist(final[:, i], bins=30, density=True, color="0.8")
        ax.set_title(LABELS["j2000"][i])
    fig.suptitle(f"{method} final J2000")
    fig.savefig(Path(out_dir) / f"{method}_final_j2000.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10, 6), constrained_layout=True)
    hours = []
    curves = [[] for _ in range(6)]
    for epoch in perilune_dts:
        index = int(np.argmin(np.abs(save_dts - epoch)))
        cloud = cartesian_to_rtn(data["saved"][:, index, :], nominal_saved[index])
        stats = _stats(cloud, weights, np.zeros(7))
        hours.append(float(epoch) / 3600.0)
        for axis in range(6):
            curves[axis].append(stats["exkurt"][axis])
    for axis, ax in enumerate(axes.ravel()):
        ax.plot(hours, curves[axis], marker="o")
        ax.set_title(LABELS["rtn"][axis])
        ax.set_xlabel("hours")
    fig.suptitle(f"{method} RTN excess kurtosis at perilune")
    fig.savefig(Path(out_dir) / f"{method}_perilune_rtn.png", dpi=120)
    plt.close(fig)
