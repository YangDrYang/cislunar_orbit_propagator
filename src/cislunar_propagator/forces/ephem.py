"""SPICE position lookups reused within one force-model evaluation."""

from contextlib import contextmanager

import spiceypy as spice

_CACHE = None


@contextmanager
def evaluation_cache():
    """Give this public evaluation a fresh position cache.

    Nested calls, including a callback that evaluates another RHS, do not
    reuse the outer cache.
    """
    global _CACHE
    previous = _CACHE
    _CACHE = {}
    try:
        yield
    finally:
        _CACHE = previous


def body_position(name, t, frame, observer):
    """Return the 3-vector from observer to name at ET t, in km.

    Inside evaluation_cache(), repeated queries reuse the first SPICE result.
    Body and observer names are matched case-insensitively, as in SPICE.
    Callers must treat the returned array as read-only.
    """
    if _CACHE is None:
        return spice.spkpos(name, t, frame, "NONE", observer)[0]
    key = (float(t), str(frame).upper(), str(observer).upper(), str(name).upper())
    pos = _CACHE.get(key)
    if pos is None:
        pos = spice.spkpos(name, t, frame, "NONE", observer)[0]
        _CACHE[key] = pos
    return pos
