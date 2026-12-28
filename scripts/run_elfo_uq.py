#!/usr/bin/env python3
"""Run or post-process the ELFO uncertainty comparison."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cislunar_propagator import LoadModel, LoadState, kernels
from cislunar_propagator.femc import AREA_TO_MASS_M2_KG
from cislunar_propagator.parallel import default_workers
from cislunar_propagator.postprocess import analyse_run
from cislunar_propagator.uq import (
    CR0,
    KURT_7D,
    SIG_7D,
    SKEW_7D,
    build_initial_states,
    run_method,
    save_bootstrap_bands,
    write_manifest,
)


def _add_common(parser):
    parser.add_argument("--hours", type=float, default=72.0)
    parser.add_argument("--workers", type=int, default=None, help="default: CPU count")
    parser.add_argument("--out", type=Path, default=Path("output/elfo_uq"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", choices=["Fast", "Ref"], default="Ref")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-mc", type=int, default=20000)
    parser.add_argument("--n-femc", type=int, default=150)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--detect-step", type=float, default=60.0)
    parser.add_argument("--dense-window", type=float, default=40.0, help="minutes")
    parser.add_argument("--dense-step", type=float, default=1.0, help="minutes")
    parser.add_argument("--boot", type=int, default=200)
    parser.add_argument("--distribution", choices=["johnson", "gaussian"], default="johnson")
    parser.add_argument("--skew", type=float, default=None, help="Cartesian skewness, default from distribution")
    parser.add_argument("--kurt", type=float, default=None, help="Cartesian kurtosis, default from distribution")
    parser.add_argument("--cr", type=float, default=CR0)
    parser.add_argument("--cr-sigma", type=float, default=0.1)
    parser.add_argument("--area-to-mass", type=float, default=AREA_TO_MASS_M2_KG)
    parser.add_argument("--restart-chunk", type=float, default=3600.0)


def _distribution(args):
    sig = SIG_7D.copy()
    sig[6] = args.cr_sigma
    if args.distribution == "gaussian":
        skew = np.zeros(7)
        kurt = np.full(7, 3.0)
    else:
        skew = SKEW_7D.copy()
        kurt = KURT_7D.copy()
    if args.skew is not None:
        skew[:6] = args.skew
    if args.kurt is not None:
        kurt[:6] = args.kurt
    return sig, skew, kurt


def _prepare(args):
    seconds = args.hours * 3600.0
    workers = default_workers(args.workers)
    with kernels():
        orb = LoadState("ELFO", LoadModel(args.model))
        orb["sat"]["srp"]["A"] = args.area_to_mass * float(orb["sat"]["srp"]["m"])
        orb["sat"]["srp"]["CR"] = args.cr
        orb["sat"]["srp"]["beta"] = args.cr * args.area_to_mass
        t0 = float(orb["sat"]["t0"])
        x0 = np.asarray(orb["sat"]["X0iner"], dtype=float)
        orb["_nominal6"] = x0
        orb["_cr"] = float(args.cr)
        mean = np.concatenate([x0, [args.cr]])
        return orb, t0, mean, seconds, workers


def _run_one(args, method):
    orb, t0, mean, seconds, workers = _prepare(args)
    sig, skew, kurt = _distribution(args)
    if method == "mc":
        label = "mc"
        states, weights, clips = build_initial_states(
            "mc", mean, sig, skew, kurt, args.n_mc, args.seed,
        )
    elif method in {"femc", "element-restart"}:
        label = f"femc-{args.n_femc}" if method == "femc" else "element-restart"
        states, weights, clips = build_initial_states(
            "femc", mean, sig, skew, kurt, args.n_mc, args.seed, n_femc=args.n_femc,
        )
    else:
        label = method
        states, weights, clips = build_initial_states(
            method, mean, sig, skew, kurt, args.n_mc, args.seed,
        )
    print(f"{label}: {len(states)} nodes, Cr clips {clips}, workers {workers}", flush=True)
    with kernels():
        assembled = run_method(
            label,
            states,
            orb=orb,
            t0=t0,
            seconds=seconds,
            out_dir=args.out,
            workers=workers,
            resume=args.resume,
            shard_size=args.shard_size if method == "mc" else max(len(states), 1),
            detect_step=args.detect_step,
            dense_window_s=args.dense_window * 60.0,
            dense_step_s=args.dense_step * 60.0,
            weights=weights,
            area_to_mass=args.area_to_mass,
            restart_chunk=args.restart_chunk,
        )
    if method == "mc" and args.boot > 1:
        save_bootstrap_bands(args.out, label, assembled, args.boot, args.seed + 2)
    return label


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("mc", "femc", "house", "srhouse", "element-restart", "all"):
        command = sub.add_parser(name)
        _add_common(command)
    post = sub.add_parser("postprocess")
    post.add_argument("--out", type=Path, default=Path("output/elfo_uq"))
    post.add_argument("--boot", type=int, default=200)
    post.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "postprocess":
        analyse_run(args.out, n_boot=args.boot, seed=args.seed)
        print("Wrote", args.out / "postprocess.md")
        return
    methods = ["mc", "femc", "house", "srhouse", "element-restart"] if args.command == "all" else [args.command]
    labels = [_run_one(args, method) for method in methods]
    write_manifest(args.out, {
        "methods": labels,
        "hours": args.hours,
        "model": args.model,
        "n_mc": args.n_mc,
        "seed": args.seed,
        "workers": default_workers(args.workers),
        "cpu_count": os.cpu_count(),
    })
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
