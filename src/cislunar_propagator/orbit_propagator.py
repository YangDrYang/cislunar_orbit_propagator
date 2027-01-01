"""Lunar and cislunar numerical propagation, adapted from lunar_odts."""
# Author: Dr Yang Yang <yang.yang16@unsw.edu.au>

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from .forces.prophpop import gravity, prophpop, radiation
from .kernels import kernels
from .model import LoadModel
from .states import LoadState


def propagate(orbit, duration_s, step_s=60.0, *, model="Fast", propagator="cartesian", **options):
    """Run a named case with packaged kernels and return ET and J2000 states.

    Position is in km and velocity in km/s. step_s controls output spacing.
    ``propagator`` is ``cartesian`` (default) or ``mgeqoe``. Additional options
    go to the selected propagator.
    """
    with kernels():
        orb = LoadState(orbit, LoadModel(model))
        sat = orb["sat"]
        runner_cls = _propagator_class(propagator)
        runner = runner_cls(
            sat["t0"], sat["X0iner"], dict(options, tstep=step_s)
        )
        return runner.propagate(orb, tspan=duration_s)


def _propagator_class(name):
    key = str(name).strip().lower()
    if key in ("cartesian", "cart", "lunar"):
        return LunarOrbitPropagator
    if key in ("mgeqoe", "m-geqoe", "geqoe"):
        from .mgeqoe_propagator import MGeqoePropagator
        return MGeqoePropagator
    raise ValueError("propagator must be 'cartesian' or 'mgeqoe'")


class LunarOrbitPropagator:
    """Propagate a six-component Moon-centered J2000 state inside kernels().

    Times are ET seconds past J2000. Distances are km and velocities km/s.
    The output interval tstep and the integrator limit max_step are independent.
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
        self.shadow_restarts = bool(options.get("shadow_restarts", False))
        self.times = self.states = self.stms = self.beta_values = None
        self._rng = np.random.default_rng(options.get("sim_seed", 0))
        stm_opts = options.get("stm_options", {})
        self._stm_fd_eps_pos = float(stm_opts.get("fd_eps_pos", 1e-3))
        self._stm_fd_eps_vel = float(stm_opts.get("fd_eps_vel", 1e-6))
        self._stm_include_vel_jac = bool(stm_opts.get("include_vel_jac", False))
        if not np.isfinite(self.tstep) or self.tstep <= 0:
            raise ValueError("tstep must be positive and finite")
        if not self.max_step > 0:
            raise ValueError("max_step must be positive")
        if not all(np.isfinite(v) and v > 0 for v in (
            self.rtol, self.atol, self._stm_fd_eps_pos, self._stm_fd_eps_vel
        )):
            raise ValueError("Tolerances and finite difference steps must be positive and finite")

    def _build_bounded_teval(self, t_start, t_end):
        """Build a solve_ivp-compatible evaluation grid within [t_start, t_end]."""
        t_start = float(t_start)
        t_end = float(t_end)
        dt = float(self.tstep)

        if not np.isfinite([t_start, t_end]).all():
            raise ValueError("Propagation times must be finite")
        if t_end < t_start:
            raise ValueError("Propagation end time must be >= start time.")

        span = t_end - t_start
        tol = max(
            1e-9,
            10.0 * np.finfo(float).eps * max(abs(t_start), abs(t_end), 1.0),
        )

        if span == 0:
            return np.array([t_start], dtype=float)

        n_steps = int(np.floor(span / dt + 1e-12))
        teval = t_start + dt * np.arange(n_steps + 1, dtype=float)

        # Ensure strict solve_ivp compatibility and include final epoch exactly.
        teval = teval[(teval >= (t_start - tol)) & (teval <= (t_end + tol))]
        if teval.size == 0:
            teval = np.array([t_start], dtype=float)
        else:
            teval[0] = t_start
            if teval[-1] > t_end:
                teval[-1] = t_end

        if len(teval) == 1 or (t_end - teval[-1]) > tol:
            teval = np.append(teval, t_end)
        else:
            teval[-1] = t_end

        return teval

    def compute_gravitational_acceleration(self, pos_sat, vel_sat, teval, orb):
        """Gravitational acceleration at one epoch or a series, in km/s²."""
        states = np.concatenate((pos_sat, vel_sat), axis=-1)
        values = [
            gravity(t, state, orb)
            for t, state in zip(np.atleast_1d(teval), np.atleast_2d(states), strict=True)
        ]
        return values[0] if np.ndim(teval) == 0 else np.asarray(values)

    def compute_specific_acceleration(self, pos_sat, teval, orb):
        """Non-gravitational acceleration consistent with the propagated forces."""
        beta = None
        if orb["sat"]["srp"]["stochastic"] and self.beta_values is not None:
            def beta(t):
                return np.interp(t, self.times, self.beta_values)

        values = [
            radiation(t, pos, orb, beta)
            for t, pos in zip(np.atleast_1d(teval), np.atleast_2d(pos_sat), strict=True)
        ]
        return values[0] if np.ndim(teval) == 0 else np.asarray(values)

    def propagate_beta(self, beta_prev, dt, tau, sigma):
        """
        Propagate beta using the discrete Gauss-Markov process.

        Parameters
        ----------
        beta_prev : float
            Previous beta value.
        dt : float
            Time step (seconds).
        tau : float
            Correlation time (seconds).
        sigma : float
            Process noise standard deviation.

        Returns
        -------
        float
            Updated beta value.
        """
        if tau <= 0 or sigma < 0:
            raise ValueError("SRP requires positive correlation time and nonnegative beta_std")
        phi = np.exp(-dt / tau)  # State transition coefficient
        sigma_w = sigma * np.sqrt(
            1 - np.exp(-2 * dt / tau)
        )  # Discrete noise standard deviation
        w_k = self._rng.normal(0, sigma_w)  # Gaussian noise
        return phi * beta_prev + w_k

    def _finite_difference_acc_jacobian(
        self,
        t,
        state,
        orb,
        beta_function=None,
    ):
        """Compute Jacobians of acceleration wrt position (and optionally velocity)."""
        eps_pos = self._stm_fd_eps_pos
        jac_pos = np.zeros((3, 3))

        for idx in range(3):
            delta = np.zeros(6)
            delta[idx] = eps_pos
            a_plus = prophpop(
                t, state + delta, orb, beta_function
            )
            a_minus = prophpop(
                t, state - delta, orb, beta_function
            )
            jac_pos[:, idx] = (a_plus[3:] - a_minus[3:]) / (2.0 * eps_pos)

        jac_vel = None
        if self._stm_include_vel_jac:
            eps_vel = self._stm_fd_eps_vel
            jac_vel = np.zeros((3, 3))
            for idx in range(3):
                delta = np.zeros(6)
                delta[3 + idx] = eps_vel
                a_plus = prophpop(
                    t, state + delta, orb, beta_function
                )
                a_minus = prophpop(
                    t, state - delta, orb, beta_function
                )
                jac_vel[:, idx] = (a_plus[3:] - a_minus[3:]) / (2.0 * eps_vel)

        return jac_pos, jac_vel

    def _augmented_state_dynamics(
        self,
        t,
        y_aug,
        orb,
        beta_function=None,
        extra_accel=None,
    ):
        """Dynamics for augmented state consisting of [state, STM]."""
        state = y_aug[:6]
        phi = y_aug[6:].reshape(6, 6)

        # Acceleration including optional extra forcing (not part of Jacobian)
        acc_total = prophpop(t, state, orb, beta_function)[3:]
        if extra_accel is not None:
            acc_total += extra_accel

        # Jacobian of acceleration wrt state for STM propagation (exclude extra_accel)
        jac_pos, jac_vel = self._finite_difference_acc_jacobian(
            t, state, orb, beta_function
        )

        A = np.zeros((6, 6))
        A[:3, 3:6] = np.eye(3)
        A[3:6, :3] = jac_pos
        if jac_vel is not None:
            A[3:6, 3:6] = jac_vel

        dphi_dt = A @ phi

        dydt = np.zeros_like(y_aug)
        dydt[:3] = state[3:6]
        dydt[3:6] = acc_total
        dydt[6:] = dphi_dt.flatten()
        return dydt

    def _integrate(self, orb, times, state, beta_func, with_stm, extra_accel=None,
                   *, method=None, rtol=None, atol=None, max_step=None):
        state = np.asarray(state, dtype=float)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("Initial state must be a finite six-vector")
        if len(times) == 1:
            return state[None].copy(), np.eye(6)[None] if with_stm else None

        srp_on = bool(orb["sat"]["srp"]["CR"] or orb["sat"]["srp"].get("stochastic"))
        if self.shadow_restarts and srp_on and not with_stm and extra_accel is None:
            from .forces.prophpop import prophpop_fixed_shadow
            from .shadow_restart import integrate_with_shadow_restarts

            def rhs_fixed(t, y, illumination):
                return prophpop_fixed_shadow(t, y, orb, illumination)

            states = integrate_with_shadow_restarts(
                rhs_fixed, times, state, lambda y: y[:3], orb,
                method=self.method if method is None else method,
                rtol=self.rtol if rtol is None else rtol,
                atol=self.atol if atol is None else atol,
                max_step=self.max_step if max_step is None else max_step,
            )
            return states, None

        def rhs(t, y):
            if with_stm:
                return self._augmented_state_dynamics(t, y, orb, beta_func, extra_accel)
            deriv = prophpop(t, y, orb, beta_func)
            if extra_accel is not None:
                deriv[3:] += extra_accel
            return deriv

        y0 = np.concatenate((state, np.eye(6).ravel())) if with_stm else state
        sol = solve_ivp(
            rhs, (times[0], times[-1]), y0,
            method=self.method if method is None else method,
            t_eval=times,
            rtol=self.rtol if rtol is None else rtol,
            atol=self.atol if atol is None else atol,
            max_step=self.max_step if max_step is None else max_step,
        )
        if not sol.success or len(sol.t) != len(times):
            raise RuntimeError(f"Orbit integration failed: {sol.message}")
        states = sol.y[:6].T
        stms = sol.y[6:].T.reshape(-1, 6, 6) if with_stm else None
        return states, stms

    def _run(self, orb, X0, beta0, tref, tspan, with_stm):
        seq = orb.get("seq", {})
        if tref is None:
            tref = seq.get("Time", self.t0)
        if tspan is None:
            tspan = seq.get("a", {}).get("span")
        if tspan is None or not np.isfinite(tspan) or tspan < 0:
            raise ValueError("Provide a finite, nonnegative tspan in seconds")
        times = self._build_bounded_teval(tref, tref + tspan)
        srp = orb["sat"]["srp"]
        beta_func = None
        if srp["stochastic"]:
            values = [srp["beta"] if beta0 is None else beta0]
            for dt in np.diff(times):
                values.append(self.propagate_beta(
                    values[-1], dt, srp["correlation_time"], srp["beta_std"]
                ))
            values = np.asarray(values)

            def beta_func(t):
                return np.interp(t, times, values)
        else:
            values = np.full(len(times), srp["CR"] * srp["A"] / srp["m"])

        states, stms = self._integrate(
            orb, times, self.X0 if X0 is None else X0, beta_func, with_stm
        )
        self.times, self.states, self.stms, self.beta_values = times, states, stms, values
        if "a" in seq:
            seq["a"].update(t=times, XJ2000=states)

    def propagate(self, orb, X0=None, beta0=None, tref=None, tspan=None):
        """Propagate for tspan seconds or use the original orb['seq'] settings."""
        self._run(orb, X0, beta0, tref, tspan, False)
        return self.times, self.states

    def propagate_with_stm(self, orb, X0=None, beta0=None, tref=None, tspan=None):
        """Return times, states and 6×6 state transition matrices from the start."""
        self._run(orb, X0, beta0, tref, tspan, True)
        return self.times, self.states, self.stms

    def propagate_one_step(
        self,
        orb,
        current_time,
        current_state,
        current_srp_beta,
        extra_accel=None,
        *,
        method: str | None = None,
        rtol: float | None = None,
        atol: float | None = None,
        max_step: float | None = None,
        return_stm: bool = False,
    ):
        """
        Propagate the lunar satellite orbit forward by one time step.
        Optionally include an extra acceleration (e.g., manoeuvre).

        Parameters
        ----------
        orb : dict
            Orbital data containing initial conditions and model
            parameters.
        current_time : float
            Current time (Ephemeris Time, ET seconds past J2000).
        current_state : ndarray
            Current state vector (position and velocity, 6 elements).
        current_srp_beta : float
            SRP beta value for this step.
        extra_accel : ndarray or None
            Optional extra acceleration (km/s^2), e.g., for manoeuvre.
        return_stm : bool, optional
            When True, propagate an augmented STM and return it alongside the state.

        Returns
        -------
        next_time : float
            Time after one time step.
        next_orbital_state : ndarray
            State vector (position and velocity, 6 elements) after
            one time step.
        next_srp_beta : float
            Updated SRP beta value after one time step.
        Phi_tf : ndarray, optional
            6x6 STM for the step (returned only when ``return_stm`` is True).
        """
        next_time = current_time + self.tstep
        srp = orb["sat"]["srp"]
        next_beta = current_srp_beta
        if srp["stochastic"]:
            next_beta = self.propagate_beta(
                current_srp_beta, self.tstep, srp["correlation_time"], srp["beta_std"]
            )
        # As in the original one-step model, hold beta fixed during this step.
        states, stms = self._integrate(
            orb, [current_time, next_time], current_state,
            lambda t: current_srp_beta, return_stm, extra_accel,
            method=method, rtol=rtol, atol=atol, max_step=max_step,
        )
        result = (next_time, states[-1], next_beta)
        if return_stm:
            return (*result, stms[-1])
        return result

    def get_state_at_time(self, time, tolerance=1e-6):
        """
        Get the position and velocity of the satellite at a given time.

        Parameters
        ----------
        time : float
            The time (ET seconds past J2000) at which to retrieve the
            state.
        tolerance : float, optional
            Maximum allowable difference between the input time and the
            closest existing time (seconds). Default is 1e-6.

        Returns
        -------
        state : ndarray
            State vector (position and velocity, 6 elements) at the
            closest time to the given input time.

        Raises
        ------
        ValueError
            If no time within the specified tolerance is found.
        """
        if self.times is None or self.states is None:
            raise ValueError(
                "No trajectory data available. Run `propagate` first."
            )

        # Find the index of the closest time
        idx = np.argmin(np.abs(self.times - time))

        # Check if the closest time is within the tolerance
        if np.abs(self.times[idx] - time) > tolerance:
            raise ValueError(
                f"No time within {tolerance} seconds of {time} found."
            )

        # Return the corresponding state
        return self.states[idx]

    def save_results(self, output_path="output/orbit_data.json"):
        """Save ET and Moon-centered J2000 states as JSON."""
        if self.states is None:
            raise ValueError("Run propagate before saving results")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            json.dump({"times": self.times.tolist(), "states": self.states.tolist()}, stream)
