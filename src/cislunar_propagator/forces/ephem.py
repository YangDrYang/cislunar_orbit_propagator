"""SPICE position lookups reused within one force-model evaluation."""

from contextlib import contextmanager

import spiceypy as spice

_CACHE = None


@contextmanager
def evaluation_cache():
    """Reuse SPICE positions for the duration of one RHS or acceleration call."""
    global _CACHE
    previous = _CACHE
    if previous is None:
        _CACHE = {}
    try:
        yield
    finally:
        _CACHE = previous


def body_position(name, t, frame, observer):
    """Return the 3-vector from observer to name at ET t, in km.

    Inside evaluation_cache(), repeated queries reuse the first SPICE result.
    Callers must treat the returned array as read-only.
    """
    if _CACHE is None:
        return spice.spkpos(name, t, frame, "NONE", observer)[0]
    key = (float(t), frame, observer, name)
    pos = _CACHE.get(key)
    if pos is None:
        pos = spice.spkpos(name, t, frame, "NONE", observer)[0]
        _CACHE[key] = pos
    return pos
