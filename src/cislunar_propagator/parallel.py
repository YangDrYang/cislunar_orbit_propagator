"""Process-pool helpers for ensemble propagation.

Each worker loads the SPICE kernels once and pins BLAS threads to one,
so a 32-process run does not oversubscribe the machine. Samples are
batched to cut inter-process overhead. Result order matches the input
order, independent of the worker count.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def pin_worker_threads():
    """Force one BLAS/OpenMP thread in this process and in spawned workers."""
    for name in _THREAD_VARS:
        os.environ[name] = "1"


def load_kernels_once():
    """Load the packaged kernels and leave them loaded for the process lifetime."""
    import spiceypy as spice

    from .kernels import DATA, _DEFAULT_KERNELS

    active = set()
    for index in range(spice.ktotal("ALL")):
        active.add(spice.kdata(index, "ALL")[0])
    for name in _DEFAULT_KERNELS:
        path = str((DATA / "kernels" / name).resolve())
        if path not in active and not any(path.endswith(item) or item.endswith(name) for item in active):
            spice.furnsh(path)
            active.add(path)


def init_worker():
    """Process-pool initializer: one thread, kernels loaded once."""
    pin_worker_threads()
    load_kernels_once()


def default_workers(workers=None):
    """Return ``workers``, or the CPU count when ``workers`` is None."""
    if workers is None:
        return max(1, os.cpu_count() or 1)
    workers = int(workers)
    if workers < 1:
        raise ValueError("workers must be at least 1")
    return workers


def batch_size_for(n, workers, batch_size=None):
    """Choose a batch length that keeps every worker busy without one task per sample."""
    if batch_size is not None:
        return max(1, int(batch_size))
    workers = max(1, int(workers))
    if n <= workers:
        return 1
    return max(1, min(32, n // (workers * 4) or 1))


def map_batches(worker, items, *, workers=1, batch_size=None):
    """Apply ``worker`` to batches of ``items`` and return results in input order.

    ``worker`` receives a list and returns a list of the same length.
    """
    items = list(items)
    workers = default_workers(workers)
    if not items:
        return []
    size = batch_size_for(len(items), workers, batch_size)
    batches = [items[start:start + size] for start in range(0, len(items), size)]
    if workers == 1:
        init_worker()
        mapped = [worker(batch) for batch in batches]
    else:
        pin_worker_threads()
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx, initializer=init_worker,
        ) as pool:
            mapped = list(pool.map(worker, batches))
    out = []
    for batch, result in zip(batches, mapped):
        if len(result) != len(batch):
            raise RuntimeError("worker returned the wrong batch length")
        out.extend(result)
    return out
