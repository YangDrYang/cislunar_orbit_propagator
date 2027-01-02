# Cislunar propagator

**Original developer** — Quentin Gautier developed the original [Lunar Orbit Propagator](https://github.com/Quent2G/Lunar-Orbit-Propagator) on which this Python package is based. UNSW CSE COMP9900 capstone project A-NEVER-SLEEP-TEAM has translated MATLAB into Python. Grok Bot is further used to generate this repo and tidy up the code.  

**Citation** — If you use this code in your research, please cite [the paper listed on Google Scholar](https://scholar.google.com/citations?view_op=view_citation&hl=en&user=0XZJ-c0AAAAJ&sortby=pubdate&citation_for_view=0XZJ-c0AAAAJ:rTD5ala9j4wC).

Propagate Moon-centered spacecraft states in J2000 with SPICE ephemerides, or integrate Earth–Moon relay orbits in the rotating circular restricted three-body problem (CR3BP). The package includes the gravity tables, kernels and reference trajectories needed for the examples. Propagation runs offline after installation.

## Quick start

From this directory in a Python 3.10+ environment, install the package and run a ten-minute LRO arc.

```bash
python -m pip install .
python -m cislunar_propagator llr --duration 600 --step 30 --model Ref --csv output/lro.csv
```

The equivalent console command is `cislunar-propagate`. CSV columns are ET seconds past J2000, three position components in km and three velocity components in km/s. The first and final epochs are included even when the last interval is shorter than the requested step.

```python
from cislunar_propagator import propagate

times, states = propagate("efo", duration_s=12 * 3600, step_s=60)
print(times.shape, states.shape)  # (721,) (721, 6)
print(states[-1, :3])            # Moon-centered position in km
```

## Examples

The four short names select the original Cartesian states at **2024-01-01 00:00 UTC**. The command line runs the inertial model. The source examples also demonstrate independent checks.

| Run from this directory | Inertial state | What to inspect |
| --- | --- | --- |
| `python examples/llr.py` | `RefLRO_2024` | Low lunar orbit of the Lunar Reconnaissance Orbiter (LRO). Compare two force models against a spacecraft ephemeris sample, then run 12 hours. |
| `python examples/efo.py` | `ELFO` | Elliptical lunar frozen orbit. Sample 72 hours and retrieve the midpoint state. |
| `python examples/nrho.py` | `NRHO` | Near-rectilinear halo orbit. Run seven days and compare a separate CR3BP loop to the CAPSTONE-like table. |
| `python examples/dro.py` | `DRO14` | Distant retrograde orbit. Check 120° relay spacing and two-period closure in the rotating frame, then run the stored inertial seed for 14 days. |

The repository names the first two cases LRO and ELFO. The aliases `llr` and `efo` select those cases. `llo`, `lro`, `elfo` and `dro14` also work.

## FEMC, HOUSE and SR-HOUSE uncertainty propagation

Fixed-size Ensemble Moment Closure (FEMC) propagates a 47-node ensemble that matches the initial mean and diagonal covariance, then reports the sample mean, standard deviation, skewness, raw fourth moment and excess kurtosis. `femc_fixed` is the primary method: every node is integrated through the nonlinear propagator with no restarts. States use this package's Moon-centered J2000 units (km and km/s). There is no atmospheric drag. An optional per-node solar-radiation scale `beta = CR * A / m` is available when the force model includes SRP.

HOUSE and square-root HOUSE prediction are ported from [orbDetHOUSE](https://github.com/YangDrYang/orbDetHOUSE). Sigma points match the initial mean, covariance, skewness and kurtosis. The ELFO comparison starts from a Gaussian (skewness 0, kurtosis 3). HOUSE uses `delta = 0`; SR-HOUSE uses `delta = -0.5`, the values in the owner's `testOrbDetDenseMeasMC.cpp` driver. With `delta = 0` on a 6-D state, HOUSE raises any axis whose `kurtosis - skewness²` is below 6, so the Gaussian kurtosis becomes 6 before propagation. Prediction uses 13 sigma points and no process noise.

`python examples/elfo_femc.py` starts from the ELFO state, applies a 1 km / 1 cm s⁻¹ diagonal 1-sigma, and compares 72-hour Fast-model moments from Monte Carlo (default 2000 samples), FEMC-fixed, FEMC-restart, HOUSE and SR-HOUSE. Horizon, ensemble size, Monte Carlo count and restart chunk are flags (`--hours`, `--n`, `--mc`, `--chunk`). Results, a comparison CSV/markdown table and a histogram figure are written under `output/`.

```python
from cislunar_propagator import LoadModel, LoadState, femc_fixed, house_predict, kernels
from cislunar_propagator.femc import make_lunar_propagator
import numpy as np

sig = np.array([1.0, 1.0, 1.0, 1e-5, 1e-5, 1e-5])  # km, km/s
with kernels():
    orb = LoadState("ELFO", LoadModel("Fast"))
    sat = orb["sat"]
    propagator = make_lunar_propagator(orb, sat["t0"])
    result = femc_fixed(sat["X0iner"], sig, propagator, seconds=72 * 3600)
    house = house_predict(
        sat["X0iner"], np.diag(sig**2),
        make_lunar_propagator(orb, sat["t0"]), 72 * 3600,
    )
```

### FEMC restart mechanism

`femc_restart` splits the horizon into equal chunks (default 3600 s). After every chunk except the last, the ensemble is redrawn. The earlier restart applied the forward Cornish-Fisher map `z ← z + (k/24)(z³ − 3z)` with `k` equal to the current excess kurtosis of the whitened nodes. That map turns a Gaussian into a sample with excess kurtosis `k`. Applying it to nodes that already have kurtosis `k` amplifies the tails: a whitened sample with excess kurtosis 1.57, clipped to 1, comes out near 97. That amplification is why the previous ELFO restart inflated the standard deviations and created outliers. The corrected redraw does not use that map.

1. Convert to the restart coordinates. The Cartesian restart uses the Moon-centered state, and the 7-D restart also keeps `Cr` as the last coordinate. The element restart converts to modified equinoctial elements `(p, f, g, h, k, L)`, unwraps `L` about the ensemble circular mean, and again keeps `Cr` in 7-D. Including `Cr` puts the state-`Cr` correlation into the whitening.
2. Scale each axis by its current standard deviation, form the scaled covariance, add a small ridge, and whiten with the Cholesky factor.
3. On each whitened axis, measure the current skewness and kurtosis and build equal-weight fourth-order nodes with those moments. Assign the nodes in the rank order of the current whitened sample, so the dependence structure is kept.
4. Whiten the redrawn cloud again so the covariance stays matched, then recolour with the original factor and restore the pre-restart mean. Convert element nodes back to Cartesian states. Clip `Cr` to `[1, 2]`.
5. Accept the redraw only if every node stays at or above the lunar surface (`alt_min = 0` km by default), below an optional `alt_max`, and, when perilune checking is on, on a bound osculating orbit whose perilune is also above `1738 + alt_min` km. Also reject the redraw if it increases the maximum absolute z-score. A rejected redraw keeps the propagated nodes.

`make_lunar_propagator` still advances its epoch across restart chunks. Call `propagator.reset()` before reusing the same object for an independent run. `femc_fixed`, `femc_restart` and `house_predict` reset a propagator that provides `reset`. Prefer `femc_fixed` for long arcs: restarts can accumulate mean drift.

Population skewness and kurtosis are biased for a 47-node ensemble. `moments` also returns the bias-corrected sample skewness `G1` and excess kurtosis `G2`.

### ELFO 72 h comparison

Fast model, 1 km / 1 cm s⁻¹ initial 1-sigma, 4 workers. Monte Carlo uses 2000 samples. HOUSE and SR-HOUSE use one 72 h prediction of 13 sigma points. Mean offset is relative to the nominal final state.

| Method | Propagations | Runtime (s) |
| --- | ---: | ---: |
| MC | 2000 | 1814.10 |
| FEMC-fixed | 47 | 42.12 |
| FEMC-restart | 3384 | 524.77 |
| HOUSE | 13 | 24.42 |
| SR-HOUSE | 13 | 20.35 |

| Axis | MC std | FEMC-fixed std | FEMC-restart std | HOUSE std | SR-HOUSE std | FEMC-fixed std rel. err | HOUSE std rel. err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| x (km) | 165.72 | 169.77 | 215.41 | 163.02 | 163.02 | 0.024 | −0.016 |
| y (km) | 46.71 | 45.19 | 54.07 | 47.05 | 47.05 | −0.032 | 0.007 |
| z (km) | 554.91 | 542.23 | 653.55 | 553.32 | 553.32 | −0.023 | −0.003 |
| vx (km/s) | 0.04906 | 0.04723 | 0.05699 | 0.05020 | 0.05020 | −0.037 | 0.023 |
| vy (km/s) | 0.008290 | 0.008104 | 0.009875 | 0.008292 | 0.008292 | −0.022 | 0.000 |
| vz (km/s) | 0.05717 | 0.05632 | 0.06882 | 0.05672 | 0.05672 | −0.015 | −0.008 |

Bootstrap standard errors on the 2000-sample Monte Carlo cloud are about 0.05–0.06 for skewness and 0.09–0.17 for excess kurtosis. FEMC-fixed standard deviations lie within about 4% of Monte Carlo. HOUSE matches the Monte Carlo standard deviations closely, but its raw fourth moments are about 6–7 because `delta = 0` raises the initial Gaussian kurtosis to 6; those kurtosis gaps are far larger than the Monte Carlo sampling error. The FEMC-restart row above is the earlier Cornish-Fisher run: 70 of the 71 hourly redraws were rejected, and the accepted redraw left the restart standard deviations 16–30% above Monte Carlo. That map is no longer used. The full per-axis table, including mean offset, skewness, raw fourth moment and excess kurtosis, is written to `output/elfo_comparison.md`.

### Non-Gaussian 7-D ELFO with SRP

`python examples/elfo_nongaussian7.py` keeps the Gaussian 6-D comparison above and adds a separate 72 h Ref-model case. The current `Ref` model has relativity off (`isGR = 0`). The 7-D tables below were computed before that change, when `Ref` still included the relativistic correction. The catalog ELFO state is advanced 0.001468 s to perilune, where radial velocity is zero. The state is `[x, y, z, vx, vy, vz, Cr]` with `dCr/dt = 0`, area-to-mass 0.02 m²/kg, nominal `Cr = 1.3`, and `Cr` clipped to `[1, 2]`. Each Cartesian axis starts with sigma 1 km or 1 cm/s, skewness +1 and kurtosis 30. `Cr` starts with sigma 0.1, skewness 0 and kurtosis 3. Monte Carlo draws independent Johnson SU marginals. A 2000-sample draw does not realize kurtosis 30: that law is heavy-tailed, and the initial sample kurtosis ranged from about 11 to 39.

FEMC nodes match mean, variance, skewness and kurtosis on each axis. Forty-seven equal-weight nodes cannot reach kurtosis 30 at skewness 1; the feasible maximum is 23.94, and FEMC-47 uses that value. FEMC-large uses 150 nodes and reaches kurtosis 30. HOUSE uses `delta = 0` and raises `Cr` kurtosis from 3 to 7. SR-HOUSE uses the unadjusted rule, with mean weight `w0 = 0.459770`, and keeps `Cr` kurtosis 3. Moments are recorded every 20 minutes and at each perilune. The tables, histories and figures are `output/elfo_nongaussian7.md`, `output/elfo_nongaussian7.csv`, `output/elfo_nongaussian7_history.npz`, `output/elfo_nongaussian7_skew.png` and `output/elfo_nongaussian7_exkurt.png`.

| Method | Propagations | Runtime (s) |
| --- | ---: | ---: |
| MC | 2000 | 9519.20 |
| FEMC-47 | 47 | 257.76 |
| FEMC-large | 150 | 780.61 |
| HOUSE | 15 | 67.00 |
| SR-HOUSE | 15 | 86.31 |

| Axis | MC std | FEMC-47 std | FEMC-large std | HOUSE std | FEMC-47 rel. err | FEMC-large rel. err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| x (km) | 173.49 | 151.75 | 167.90 | 157.50 | −0.125 | −0.032 |
| y (km) | 52.64 | 53.95 | 55.26 | 55.32 | 0.025 | 0.050 |
| z (km) | 576.73 | 589.18 | 589.88 | 593.47 | 0.022 | 0.023 |
| vx (km/s) | 0.06916 | 0.06454 | 0.07285 | 0.06923 | −0.067 | 0.053 |
| vy (km/s) | 0.008556 | 0.009018 | 0.009093 | 0.009167 | 0.054 | 0.063 |
| vz (km/s) | 0.05456 | 0.05721 | 0.05507 | 0.05660 | 0.049 | 0.009 |
| Cr | 0.10017 | 0.10000 | 0.09977 | 0.10000 | −0.002 | −0.004 |

SR-HOUSE Cartesian standard deviations agree with HOUSE to about `1e-7`. The Monte Carlo bootstrap standard error on the final standard deviation is about 14 km on `x`, 4.6 km on `y`, 34 km on `z` and 0.012 km/s on `vx`. Several FEMC and HOUSE standard-deviation gaps are within one or two of those errors. Final excess kurtosis stays large: Monte Carlo ends at 55, 67, 29, 244, 23 and 7.6 on the six Cartesian axes, with bootstrap errors of about 12, 24, 10, 77, 8 and 1.5. FEMC-large follows the same signs and the same order of magnitude. HOUSE and SR-HOUSE also remain strongly non-Gaussian, but their `vx` excess kurtosis, 47, is well below the Monte Carlo value and inside that large sampling error.

For `n = 47`, the raw excess kurtosis is biased low. The bias-corrected `G2` values for FEMC-47 are 44.2, 34.1, 28.5, 36.4, 27.5 and 24.3, against raw values 39.5, 30.5, 25.4, 32.5, 24.5 and 21.6. `G1` and `G2` for every axis are in `output/elfo_nongaussian7.md`.

The Monte Carlo excess-kurtosis history jumps at perilune. On `z`, the value at each perilune is far above the sample 20 minutes earlier, for example 253 against 30 at 11.57 h. On `y`, the perilune value drops sharply from the preceding spike, for example 19 against 134. `vx` also spikes at perilune. The heavy tails do not relax over 72 h: the final Monte Carlo excess kurtosis is larger than the realized initial value on `x`, `y`, `z`, `vx` and `vy`. `Cr` skewness and kurtosis stay constant, as required by `dCr/dt = 0`.

Holding `Cr` at 1.3 changes the FEMC-large Cartesian standard deviations by less than 0.004%. On this arc, `Cr` uncertainty does not measurably change the position or velocity spread. The separate Cr-fixed Monte Carlo check used 200 samples, so its standard deviations are not comparable with the 2000-sample reference.

### Seed sensitivity

`python examples/elfo_seed_sensitivity.py` repeats the 72 h Fast Gaussian ELFO case for 15 seeds. The older Gaussian 47-node ensemble has a seed-to-seed standard-deviation spread of 3.3% on `x`, 2.1% on `y`, 1.2% on `z`, 2.6% on `vx`, 1.2% on `vy` and 0.5% on `vz`. Its skewness spread is about 0.26–0.33 and its excess-kurtosis spread is about 0.41–0.81. The default fourth-order ensemble is deterministic, so its seed spread is zero. Rolling the axis pairing, which changes only the cross-moments, leaves a standard-deviation spread of 2.0%, 0.5%, 1.3%, 1.0%, 1.7% and 1.5%. The pairing skewness spread falls to 0.04–0.09 and the excess-kurtosis spread falls to 0.10–0.23. The spread is written to `output/elfo_seed_sensitivity.json`.

### Element-space restart

`python examples/elfo_restart_compare.py` compares FEMC-fixed, the corrected Cartesian restart and the element-space restart on the same 47-node 7-D ensemble, with hourly redraws and `Cr` inside the whitening. The Cartesian restart rejected 55 of 71 redraws and still inflated the final standard deviations by factors of about 6 to 18. The element restart rejected 28 of 71 redraws. Its standard deviations stayed within about 11% of Monte Carlo, and its skewness and excess kurtosis stayed close to FEMC-fixed. On this ELFO cloud the moment-matched redraw is usable in modified equinoctial elements and not in Cartesian coordinates. The table is `output/elfo_restart_compare.md`.

| Axis | MC std | FEMC-fixed std | Cartesian restart std | Element restart std |
| --- | ---: | ---: | ---: | ---: |
| x (km) | 173.49 | 151.75 | 3208.60 | 159.49 |
| y (km) | 52.64 | 53.95 | 417.66 | 56.63 |
| z (km) | 576.73 | 589.18 | 3758.46 | 617.73 |
| vx (km/s) | 0.06916 | 0.06454 | 0.61135 | 0.06789 |
| vy (km/s) | 0.008556 | 0.009018 | 0.07487 | 0.009464 |
| vz (km/s) | 0.05456 | 0.05721 | 0.64305 | 0.05989 |
| Cr | 0.10017 | 0.10000 | 0.10000 | 0.10000 |

- `python examples/lro_2020.py` runs the older `RefLRO` case at 30-second spacing and writes `output/ORBdata.csv`. Use `--duration 86400` for the original full day.
- `python examples/generate_mci.py` converts six phased relay seeds into Moon-centered inertial states and propagates each for one hour.
- `python -m pip install ".[plot]"` and `python examples/plot_orbits.py` regenerate the [four orbit projections](docs/orbits.png) in `output/orbits.png`.

## Choose the dynamics

| Model | Lunar gravity | Differential Earth gravity | Additional forces |
| --- | --- | --- | --- |
| `Fast` (default) | 8 × 8 | 2 × 2 | None with the default satellite parameters |
| `Ref` | 150 × 150 | 3 × 3 | Sun and Jupiter barycenter and direct solar radiation pressure with lunar shadow. Relativity is off. |

Both models use AIUB-GRL350B in MOON_PA and EGM2008 in ITRF93. Defaults are deterministic, with DOP853, relative tolerance `1e-10` and absolute tolerance `1e-12`. The output cadence is independent of the adaptive integration step. Set `max_step` to limit internal steps. Earth albedo is disabled by default, as in the original equations of motion.

### Optional compiled spherical harmonics

The default gravity kernel is the original NumPy/scalar implementation, so results stay bit-identical to previous releases. An optional Numba-compiled, register-only kernel in `forces/accelharmonic.py` evaluates the same normalized recurrence and matches each acceleration call to about `1e-15` relative. SPICE lookups are unchanged.

Install the extra and enable the kernel with an environment variable:

```bash
python -m pip install ".[fast]"
export CISLUNAR_NUMBA_HARMONICS=1
```

Accepted truthy values are `1`, `true`, `yes` and `on`. If Numba is missing, or the variable is unset, the original kernel is used. The first compiled call includes JIT time; later calls reuse the cached machine code. `Ref` (Moon 150×150) benefits most. Fast 8×8 still uses the compiled path when the flag is on.

**Coverage.** The packaged Earth orientation kernel limits both models to 2000-01-01 00:00 through 2025-08-08 00:00 UTC. The bundled DE440 subset covers that interval. For other dates, load additional planetary and orientation kernels covering the entire arc with `kernels(path1, path2, ...)` and use the class interface below. This also applies to the original 1994 `RefClementine` state. A current calendar date does not affect the fixed example epochs.

### Custom state and state transition matrix

```python
import numpy as np
import spiceypy as spice
from cislunar_propagator import LoadModel, LunarOrbitPropagator, kernels

with kernels():
    model = LoadModel("Fast")
    t0 = spice.str2et("2024 JAN 01 00:00:00 UTC")
    x0 = np.array([1838.0, 0, 0, 0, 0, 1.633])  # km, km/s
    runner = LunarOrbitPropagator(t0, x0, {"tstep": 30, "max_step": 60})
    times, states, phi = runner.propagate_with_stm(model, tspan=120)
    print(phi.shape)  # (5, 6, 6)
```

Use `runner.propagate(model, tspan=...)` for state only. The STM uses central differences for the acceleration Jacobian. For the velocity dependence of the relativistic correction, set `"stm_options": {"include_vel_jac": True}` in the options dictionary. For a named initial state, use `LoadState("ELFO", model)` inside the block and read `model["sat"]["t0"]` and `model["sat"]["X0iner"]`.

The original stochastic radiation model is available through `model["sat"]["srp"]["stochastic"] = True`. This evolves beta as a zero-mean Gauss–Markov process at the output cadence. Specify `sim_seed` in the runner options for a repeatable stream. SPICE uses process-wide state. Use serial calls or separate processes, and keep the kernel context open for the entire integration.

### Rotating reference orbits

```python
import numpy as np
from cislunar_propagator import reference_orbit, relay_state, propagate_cr3bp

tu, reference = reference_orbit("dro")
state0 = relay_state("dro", phase_deg=120)
arc = propagate_cr3bp(state0, np.linspace(0, tu[-1], 301))
print(np.max(np.abs(arc[-1] - state0)))
```

These six-vectors use normalized barycentric rotating coordinates in LU and LU/TU. The simulation uses 382981 seconds per TU. Phase is a fraction of elapsed time around a reference loop. Only the initial state comes from interpolation. The subsequent trajectory follows the CR3BP differential equations.

**The stored J2000 seeds and the rotating tables describe different trajectories.** For example, `DRO14` reaches a sampled radius of about 186,114 km in the 14-day Fast run. Use `reference_orbit("dro")` or `reference_orbit("nrho")` to check periodic closure. The repository's `cr3bp_to_mci` mapping uses instantaneous Earth–Moon separation and angular rate, so mapping a periodic loop to J2000 also changes its closure properties.

## Test and build

```bash
python -m pip install -e ".[test]"
python -m pytest -q
CISLUNAR_NUMBA_HARMONICS=1 python -m pytest -q
python -m pip install build
python -m build
```

The compiled-harmonics tests are skipped unless Numba is installed. Run the suite once with the flag off and once with `CISLUNAR_NUMBA_HARMONICS=1` after `python -m pip install ".[test,fast]"`.

The wheel contains the runtime code and data. The source archive also includes the examples, tests, diagram, kernel extraction tool and [repository audit](AUDIT.md). The audit records numerical comparisons, source attribution, data provenance and outstanding release checks.
