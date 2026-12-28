# Cislunar propagator

**Original developer** — Quentin Gautier developed the original [Lunar Orbit Propagator](https://github.com/Quent2G/Lunar-Orbit-Propagator) on which this Python package is based.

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

`femc_restart` splits the horizon into equal chunks (default 3600 s). After every chunk except the last, the Cartesian ensemble is redrawn and the per-node SRP scales are left unchanged.

1. Scale each axis by its current standard deviation, then form the scaled covariance, add a `1e-6` ridge on that correlation matrix, and take its Cholesky factor. The scaled cloud is whitened by solving against that factor. Scaling is required here because kilometre positions and km/s velocities otherwise leave the covariance too ill-conditioned for a stable factorisation.
2. On each whitened axis, estimate excess kurtosis, clip it to `[-0.5, 1]`, and apply the first Cornish-Fisher correction `z ← z + (k/24)(z³ − 3z)`.
3. Re-standardise each adjusted axis to mean 0 and standard deviation 1.
4. Recolour with the same Cholesky factor and restore the pre-restart mean.
5. Accept the redraw only if every node stays at or above the lunar surface (`alt_min = 0` km by default), below an optional `alt_max`, and, when perilune checking is on, on a bound osculating orbit whose perilune is also above `1738 + alt_min` km. Also reject the redraw if it increases the maximum absolute Cartesian z-score: on this ELFO cloud the hourly Cornish-Fisher step otherwise creates a single outlier and the later perilune passages amplify it. A rejected redraw keeps the propagated nodes.

The original Earth/LEO restart used the same whitening and Cornish-Fisher steps, but rejected a redraw when any node left a 300–600 km altitude window about a 6378.137 km Earth radius. The lunar version drops that tight LEO window, uses the 1738 km lunar radius, and adds the bound-orbit / perilune test. Prefer `femc_fixed` for long arcs: restarts can accumulate mean drift.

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

Bootstrap standard errors on the 2000-sample Monte Carlo cloud are about 0.05–0.06 for skewness and 0.09–0.17 for excess kurtosis. FEMC-fixed standard deviations lie within about 4% of Monte Carlo. HOUSE matches the Monte Carlo standard deviations closely, but its raw fourth moments are about 6–7 because `delta = 0` raises the initial Gaussian kurtosis to 6; those kurtosis gaps are far larger than the Monte Carlo sampling error. On this run, 70 of the 71 hourly FEMC-restart redraws were rejected, and the accepted redraw left the restart standard deviations 16–30% above Monte Carlo. The full per-axis table, including mean offset, skewness, raw fourth moment and excess kurtosis, is written to `output/elfo_comparison.md`.

- `python examples/lro_2020.py` runs the older `RefLRO` case at 30-second spacing and writes `output/ORBdata.csv`. Use `--duration 86400` for the original full day.
- `python examples/generate_mci.py` converts six phased relay seeds into Moon-centered inertial states and propagates each for one hour.
- `python -m pip install ".[plot]"` and `python examples/plot_orbits.py` regenerate the [four orbit projections](docs/orbits.png) in `output/orbits.png`.

## Choose the dynamics

| Model | Lunar gravity | Differential Earth gravity | Additional forces |
| --- | --- | --- | --- |
| `Fast` (default) | 8 × 8 | 2 × 2 | None with the default satellite parameters |
| `Ref` | 150 × 150 | 3 × 3 | Sun and Jupiter barycenter, lunar relativistic correction and direct solar radiation pressure with lunar shadow |

Both models use AIUB-GRL350B in MOON_PA and EGM2008 in ITRF93. Defaults are deterministic, with DOP853, relative tolerance `1e-10` and absolute tolerance `1e-12`. The output cadence is independent of the adaptive integration step. Set `max_step` to limit internal steps. Earth albedo is disabled by default, as in the original equations of motion.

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
python -m pip install build
python -m build
```

The wheel contains the runtime code and data. The source archive also includes the examples, tests, diagram, kernel extraction tool and [repository audit](AUDIT.md). The audit records numerical comparisons, source attribution, data provenance and outstanding release checks.
