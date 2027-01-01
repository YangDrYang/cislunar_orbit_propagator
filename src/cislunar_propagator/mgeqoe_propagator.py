"""M-GEqOE propagator with the same Cartesian state API as LunarOrbitPropagator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .forces.ephem import body_position
from .forces.potential import total_potential_U_a_dUdt
from .mgeqoe import (
    cart_to_mgeqoe,
    mgeqoe_rhs,
    mgeqoe_to_cart,
    position_from_mgeqoe,
    required_U_offset,
)
from .orbit_propagator import LunarOrbitPropagator


def _yang_binary_margin_km(r_km, r_sun, R_moon):
    """Signed distance to the Cartesian binary lunar-shadow boundary, km."""
    r = float(np.linalg.norm(r_sun))
    rL = float(np.linalg.norm(r_km))
    d = math.sqrt(max(r * r - R_moon * R_moon, 0.0))
    dL = float(np.linalg.norm(r_km - r_sun))
    eta = math.asin(min(1.0, R_moon / r))
    cross_norm = float(np.linalg.norm(np.cross(r_sun, r_km - r_sun)))
    etaL = math.atan2(cross_norm, float(np.dot(r_sun, r_sun - r_km)))
    if dL <= d:
        return (etaL + eta) * r
    return (etaL - eta) * r


class MGeqoePropagator:
    """Propagate a Moon-centered J2000 Cartesian state with M-GEqOE dynamics.

    Inputs and outputs match ``LunarOrbitPropagator``: times are ET seconds
    past J2000, positions are km and velocities km/s. Stochastic SRP and
    state-transition matrices are not supported.
    """

    def __init__(self, t0, X0, options=None):
        options = options or {}
        self.t0 = float(t0)
        self.X0 = np.asarray(X0, dtype=float)
        self.atol = float(options.get("atol", 1e-12))
        self.rtol = float(options.get("rtol", 1e-10))
        self.method = options.get("method", "DOP853")
        self.tstep = float(options.get("tstep", 60.0))
        self.max_step = float(options.get("max_step", np.inf))
        self.sun_in_U = bool(options.get("sun_in_U", False))
        self.u_offset = options.get("u_offset")
        self.shadow_events = bool(options.get("shadow_events", True))
        self.times = self.states = self.stms = self.beta_values = None
        self._grid = LunarOrbitPropagator(t0, X0, options)
        if self.u_offset is not None and not np.isfinite(self.u_offset):
            raise ValueError("u_offset must be finite")

    def _reject_unsupported(self, orb, with_stm=False):
        if orb["sat"]["srp"].get("stochastic"):
            raise ValueError(
                "M-GEqOE propagation does not support stochastic SRP. "
                "Disable sat['srp']['stochastic'] or use the Cartesian propagator."
            )
        if with_stm:
            raise NotImplementedError(
                "M-GEqOE state-transition matrices are not implemented; "
                "use LunarOrbitPropagator.propagate_with_stm."
            )

    def _choose_U_offset(self, t, state, orb):
        if self.u_offset is not None:
            return float(self.u_offset)
        r, v = state[:3], state[3:6]
        U_raw, _, _ = total_potential_U_a_dUdt(r, t, orb, 0.0, sun_in_U=self.sun_in_U)
        needed = required_U_offset(r, v, U_raw, float(orb["centralPlanet"]["GM"]))
        return max(needed, 0.0) + 2.0

    def _cart_from_elements(self, t, x_M, orb, U_offset):
        mu = float(orb["centralPlanet"]["GM"])
        return mgeqoe_to_cart(
            x_M, mu,
            lambda r: total_potential_U_a_dUdt(
                r, t, orb, U_offset, sun_in_U=self.sun_in_U
            )[0],
        )

    def _elements_from_cart(self, t, state, orb, U_offset):
        U, _, _ = total_potential_U_a_dUdt(
            state[:3], t, orb, U_offset, sun_in_U=self.sun_in_U
        )
        return cart_to_mgeqoe(
            state[:3], state[3:6], float(orb["centralPlanet"]["GM"]), U
        )

    def _srp_active(self, orb):
        srp = orb["sat"]["srp"]
        return bool(srp["CR"] or srp.get("stochastic"))

    def _atol_vec(self, x0):
        """Absolute tolerances for mixed-unit M-GEqOE elements.

        ``p_tilde`` is a length in km and can reach 10^7 km on a DRO, so a
        Cartesian position atol of 1e-12 km is far tighter than the other
        elements and can stall DOP853. Scale that component by the initial
        ``p_tilde``.
        """
        p_scale = max(abs(float(x0[0])), 1.0)
        return np.array([
            self.atol * p_scale,
            self.atol, self.atol, self.atol, self.atol, self.atol,
        ])

    def _integrate_plain(self, orb, times, x0, U_offset):
        def rhs(t, y):
            return mgeqoe_rhs(t, y, orb, U_offset, sun_in_U=self.sun_in_U)

        sol = solve_ivp(
            rhs, (times[0], times[-1]), x0,
            method=self.method, t_eval=times,
            rtol=self.rtol, atol=self._atol_vec(x0), max_step=self.max_step,
        )
        if not sol.success or len(sol.t) != len(times):
            raise RuntimeError(f"M-GEqOE integration failed: {sol.message}")
        return sol.y.T

    def _integrate_shadow(self, orb, times, x0, U_offset):
        frame = orb["frame"]["integr"]
        R_moon = float(orb["centralPlanet"]["RE"])
        cache = {"t": None, "r_S": None}

        def r_sun(t):
            if cache["t"] != t:
                cache["t"] = t
                cache["r_S"] = body_position("SUN", t, frame, "MOON")
            return cache["r_S"]

        def margin(t, y):
            return _yang_binary_margin_km(position_from_mgeqoe(y), r_sun(t), R_moon)

        g_app, g_core = 500.0, 30.0

        def max_step_at(t, y):
            m = abs(margin(t, y))
            if np.isfinite(self.max_step):
                cruise = self.max_step
            else:
                cruise = 300.0
            if m < g_core:
                return min(cruise, 2.0)
            if m < g_app:
                return min(cruise, 15.0)
            return cruise

        events = []
        for offset in (g_app, g_core, 0.0, -g_core, -g_app):
            def make_ev(off=offset):
                def ev(t, y):
                    return margin(t, y) - off
                ev.terminal = True
                ev.direction = 0
                return ev
            events.append(make_ev())

        def rhs(t, y):
            return mgeqoe_rhs(t, y, orb, U_offset, sun_in_U=self.sun_in_U)

        y_out = np.empty((len(times), 6))
        y_out[0] = x0
        t_cur = float(times[0])
        t_end = float(times[-1])
        y_cur = np.asarray(x0, dtype=float).copy()
        eps = 1e-6

        while t_cur < t_end - 1e-12:
            mask = (times > t_cur) & (times <= t_end)
            idx = np.where(mask)[0]
            sol = solve_ivp(
                rhs, (t_cur, t_end), y_cur,
                method=self.method, t_eval=times[idx], events=events,
                rtol=self.rtol, atol=self._atol_vec(y_cur), max_step=max_step_at(t_cur, y_cur),
            )
            if not sol.success:
                raise RuntimeError(f"M-GEqOE shadow integration failed: {sol.message}")
            if len(sol.t) > 0:
                y_out[idx[: len(sol.t)]] = sol.y.T
            if sol.status == 1:
                ev_times = [t_e[0] for t_e in sol.t_events if len(t_e) > 0]
                ev_states = [y_e[0] for y_e, t_e in zip(sol.y_events, sol.t_events) if len(t_e) > 0]
                k_min = int(np.argmin(ev_times))
                t_hit = float(ev_times[k_min])
                y_hit = ev_states[k_min].copy()
                t_next = min(t_end, t_hit + eps)
                sol_tiny = solve_ivp(
                    rhs, (t_hit, t_next), y_hit,
                    method=self.method, rtol=self.rtol, atol=self._atol_vec(y_hit),
                )
                if not sol_tiny.success:
                    raise RuntimeError(
                        f"M-GEqOE shadow restart failed: {sol_tiny.message}"
                    )
                t_cur = t_next
                y_cur = sol_tiny.y[:, -1].copy()
                for b_i in np.where((times > t_hit) & (times <= t_next))[0]:
                    y_out[b_i] = y_cur
            else:
                break
        return y_out

    def _integrate(self, orb, times, state, U_offset):
        if len(times) == 1:
            return state[None].copy()
        x0 = self._elements_from_cart(times[0], state, orb, U_offset)
        if self.shadow_events and self._srp_active(orb):
            elements = self._integrate_shadow(orb, times, x0, U_offset)
        else:
            elements = self._integrate_plain(orb, times, x0, U_offset)
        states = np.empty((len(times), 6))
        for i, t in enumerate(times):
            r, v = self._cart_from_elements(t, elements[i], orb, U_offset)
            states[i, :3] = r
            states[i, 3:] = v
        return states

    def _run(self, orb, X0, tref, tspan):
        self._reject_unsupported(orb)
        seq = orb.get("seq", {})
        if tref is None:
            tref = seq.get("Time", self.t0)
        if tspan is None:
            tspan = seq.get("a", {}).get("span")
        if tspan is None or not np.isfinite(tspan) or tspan < 0:
            raise ValueError("Provide a finite, nonnegative tspan in seconds")
        times = self._grid._build_bounded_teval(tref, tref + tspan)
        state = self.X0 if X0 is None else np.asarray(X0, dtype=float)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("Initial state must be a finite six-vector")
        U_offset = self._choose_U_offset(times[0], state, orb)
        try:
            states = self._integrate(orb, times, state, U_offset)
        except ValueError as exc:
            message = str(exc)
            if "ill-conditioned" in message:
                raise
            if "U_offset" not in message and "h^2" not in message and "U_eff" not in message:
                raise
            U_offset = U_offset + 2.0
            states = self._integrate(orb, times, state, U_offset)
        srp = orb["sat"]["srp"]
        self.times = times
        self.states = states
        self.stms = None
        self.beta_values = np.full(len(times), srp["CR"] * srp["A"] / srp["m"])
        self.U_offset = U_offset
        if "a" in seq:
            seq["a"].update(t=times, XJ2000=states)

    def propagate(self, orb, X0=None, beta0=None, tref=None, tspan=None):
        """Propagate for tspan seconds and return ET and Cartesian states."""
        if beta0 is not None:
            raise ValueError(
                "M-GEqOE propagation does not support stochastic SRP beta values."
            )
        self._run(orb, X0, tref, tspan)
        return self.times, self.states

    def propagate_with_stm(self, orb, X0=None, beta0=None, tref=None, tspan=None):
        self._reject_unsupported(orb, with_stm=True)

    def propagate_one_step(
        self, orb, current_time, current_state, current_srp_beta, extra_accel=None,
        *, method=None, rtol=None, atol=None, max_step=None, return_stm=False,
    ):
        """Advance one output step. Extra accelerations and STM are unsupported."""
        self._reject_unsupported(orb, with_stm=return_stm)
        if extra_accel is not None:
            raise NotImplementedError(
                "M-GEqOE one-step propagation does not accept extra_accel."
            )
        saved = (self.method, self.rtol, self.atol, self.max_step, self.tstep)
        if method is not None:
            self.method = method
        if rtol is not None:
            self.rtol = float(rtol)
        if atol is not None:
            self.atol = float(atol)
        if max_step is not None:
            self.max_step = float(max_step)
        try:
            next_time = current_time + self.tstep
            times = np.array([current_time, next_time], dtype=float)
            state = np.asarray(current_state, dtype=float)
            U_offset = self._choose_U_offset(current_time, state, orb)
            states = self._integrate(orb, times, state, U_offset)
        finally:
            self.method, self.rtol, self.atol, self.max_step, self.tstep = saved
        return next_time, states[-1], current_srp_beta

    def get_state_at_time(self, time, tolerance=1e-6):
        """Return the stored Cartesian state nearest to the requested ET."""
        if self.times is None or self.states is None:
            raise ValueError("No trajectory data available. Run `propagate` first.")
        idx = np.argmin(np.abs(self.times - time))
        if np.abs(self.times[idx] - time) > tolerance:
            raise ValueError(f"No time within {tolerance} seconds of {time} found.")
        return self.states[idx]

    def save_results(self, output_path="output/orbit_data.json"):
        if self.states is None:
            raise ValueError("Run propagate before saving results")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            json.dump({"times": self.times.tolist(), "states": self.states.tolist()}, stream)

    def compute_gravitational_acceleration(self, pos_sat, vel_sat, teval, orb):
        return self._grid.compute_gravitational_acceleration(pos_sat, vel_sat, teval, orb)

    def compute_specific_acceleration(self, pos_sat, teval, orb):
        return self._grid.compute_specific_acceleration(pos_sat, teval, orb)
