"""Exact shadow-boundary restarts for Cartesian and M-GEqOE integration."""

from __future__ import annotations

import numpy as np
import spiceypy as spice
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .forces.shadow import binary_shadow_margin_km, binary_shadowed


def _sun(t, frame):
    return spice.spkpos("SUN", t, frame, "NONE", "MOON")[0]


def integrate_with_shadow_restarts(
    rhs_fixed,
    t_eval,
    y0,
    position_of,
    model,
    *,
    method="DOP853",
    rtol=1e-10,
    atol=1e-12,
    max_step=np.inf,
):
    """Integrate while holding the native binary shadow state fixed on each segment.

    ``rhs_fixed(t, y, illumination)`` must not re-detect the shadow. Terminal
    events locate g = 0, the root is refined, and a fresh integration starts at
    the refined epoch with the post-crossing illumination.
    """
    frame = model["frame"]["integr"]
    R_moon = float(model["centralPlanet"]["RE"])
    t_eval = np.asarray(t_eval, dtype=float)
    y_out = np.empty((len(t_eval), len(y0)))
    y_out[0] = y0
    t_cur = float(t_eval[0])
    t_end = float(t_eval[-1])
    y_cur = np.asarray(y0, dtype=float).copy()

    def margin(t, y):
        return binary_shadow_margin_km(position_of(y), _sun(t, frame), R_moon)

    def illumination_at(t, y):
        return 0.0 if binary_shadowed(position_of(y), _sun(t, frame), R_moon) else 1.0

    while t_cur < t_end - 1e-12:
        illum = illumination_at(t_cur, y_cur)
        # If we sit on the boundary, look a short step ahead for the side we enter.
        if abs(margin(t_cur, y_cur)) < 1e-8:
            illum = illumination_at(min(t_end, t_cur + 1e-4), y_cur)

        def rhs(t, y, illumination=illum):
            return rhs_fixed(t, y, illumination)

        def event(t, y):
            return margin(t, y)
        event.terminal = True
        event.direction = 0.0

        mask = (t_eval > t_cur) & (t_eval <= t_end)
        idx = np.where(mask)[0]
        sol = solve_ivp(
            rhs, (t_cur, t_end), y_cur,
            method=method, t_eval=t_eval[idx] if idx.size else None,
            events=event, rtol=rtol, atol=atol, max_step=max_step,
            dense_output=True,
        )
        if not sol.success:
            raise RuntimeError(f"Shadow-restart integration failed: {sol.message}")
        if idx.size and len(sol.t):
            y_out[idx[: len(sol.t)]] = sol.y.T

        # Midpoint sanity check: the fixed illumination must match the geometry.
        if sol.t.size:
            t_mid = 0.5 * (float(sol.t[0]) + float(sol.t[-1]))
            y_mid = sol.sol(t_mid)
            if illumination_at(t_mid, y_mid) != illum and abs(margin(t_mid, y_mid)) > 1e-6:
                raise RuntimeError(
                    "Fixed shadow state disagrees with the geometry at the segment midpoint"
                )

        if sol.status == 1 and sol.t_events[0].size:
            t_hit = float(sol.t_events[0][0])
            y_hit = np.asarray(sol.y_events[0][0], dtype=float)

            def g_of_t(t):
                return margin(t, sol.sol(t))

            left = max(t_cur, t_hit - 1.0)
            right = min(t_end, t_hit + 1.0)
            try:
                if g_of_t(left) == 0.0:
                    t_star = left
                elif g_of_t(right) == 0.0:
                    t_star = right
                elif g_of_t(left) * g_of_t(right) < 0.0:
                    t_star = float(brentq(g_of_t, left, right, xtol=1e-10))
                else:
                    t_star = t_hit
            except ValueError:
                t_star = t_hit
            y_star = np.asarray(sol.sol(t_star), dtype=float)
            # Fill any output epochs that fall on the crossing.
            for b_i in np.where(np.abs(t_eval - t_star) <= 1e-9)[0]:
                y_out[b_i] = y_star
            t_cur = t_star
            y_cur = y_star
            if t_cur >= t_end - 1e-12:
                break
            # Nudge onto the post-crossing side so the next segment starts cleanly.
            t_next = min(t_end, t_cur + 1e-6)
            illum_next = illumination_at(t_next, y_cur)
            sol_tiny = solve_ivp(
                lambda t, y, illumination=illum_next: rhs_fixed(t, y, illumination),
                (t_cur, t_next), y_cur,
                method=method, rtol=rtol, atol=atol, dense_output=True,
            )
            if not sol_tiny.success:
                raise RuntimeError(f"Shadow restart step failed: {sol_tiny.message}")
            for b_i in np.where((t_eval > t_cur) & (t_eval <= t_next))[0]:
                y_out[b_i] = sol_tiny.sol(t_eval[b_i])
            t_cur = t_next
            y_cur = sol_tiny.y[:, -1].copy()
        else:
            break
    return y_out
