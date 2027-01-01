# Cislunar propagator

**Original developer** — Quentin Gautier developed the original [Lunar Orbit Propagator](https://github.com/Quent2G/Lunar-Orbit-Propagator) on which this Python package is based. UNSW CSE COMP9900 capstone project A-NEVER-SLEEP-TEAM has translate the MATLAB into Python. Grok Bot is further used to generate this repo and tidy up the code.  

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

- `python examples/lro_2020.py` runs the older `RefLRO` case at 30-second spacing and writes `output/ORBdata.csv`. Use `--duration 86400` for the original full day.
- `python examples/mgeqoe_orbits.py` runs LRO, ELFO, NRHO and DRO with both propagators. Add `--short` for 600 s arcs.
- `python examples/generate_mci.py` converts six phased relay seeds into Moon-centered inertial states and propagates each for one hour.
- `python -m pip install ".[plot]"` and `python examples/plot_orbits.py` regenerate the [four orbit projections](docs/orbits.png) in `output/orbits.png`.

## Choose the dynamics

| Model | Lunar gravity | Differential Earth gravity | Additional forces |
| --- | --- | --- | --- |
| `Fast` (default) | 8 × 8 | 2 × 2 | None with the default satellite parameters |
| `Ref` | 150 × 150 | 3 × 3 | Sun and Jupiter barycenter, lunar relativistic correction and direct solar radiation pressure with lunar shadow |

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

### M-GEqOE propagator

`MGeqoePropagator` integrates the same Moon-centered J2000 force model in Modified Generalized Equinoctial Orbital Elements (Gupta & DeMars, arXiv:2603.20110). Cartesian states go in and come out. Select it with `propagate(..., propagator="mgeqoe")`, `cislunar-propagate --propagator mgeqoe`, or the class directly. Fast and Ref toggles are the same as the Cartesian propagator: lunar and Earth harmonics, Earth, Sun, Jupiter, relativity, static SRP and albedo.

The Sun stays in the non-potential acceleration `P` by default. Pass `{"sun_in_U": True}` to absorb the solar point-mass potential into `U` with Battin's gauge. Lunar and Earth harmonics, including the exact `∂U/∂t` from SPICE `sxform`, are absorbed into `U`. One fused recursion returns `U`, the gradient and the body-fixed acceleration; a Numba kernel is used when Numba is installed. SPICE still supplies the exact rotations, rates and body states on every call.

When static SRP is on, M-GEqOE holds the native binary shadow state fixed on each segment, locates the boundary with a terminal event, refines the root and restarts. The Cartesian propagator keeps its original step-through-shadow behaviour unless `shadow_restarts=True` is set. Stochastic SRP and state-transition matrices are not supported; those calls raise a clear error. General relativity is ignored: if `sat["rel"]` is nonzero, M-GEqOE emits a `RuntimeWarning` and integrates without the relativistic correction.

M-GEqOE uses the same default DOP853 tolerances as the Cartesian propagator. On multi-day arcs those defaults can leave tens to hundreds of millimetres of difference; `rtol=1e-13` and `atol=1e-15` recover sub-millimetre agreement on LRO, ELFO, NRHO and the 10-day DRO when general relativity is off and both propagators restart at the lunar-shadow boundary. The compiled RHS is typically several times faster than the earlier Python M-GEqOE path, and in Ref it is faster than the Cartesian propagator. The Moon-centered elements become ill-conditioned when `|r × v|` is small. The packaged 14-day DRO arc reaches that regime after about 10 days, and the propagator then raises a clear error.

```python
from cislunar_propagator import propagate

times, states = propagate("efo", 12 * 3600, model="Fast", propagator="mgeqoe")
```

`python examples/mgeqoe_orbits.py` compares M-GEqOE with the Cartesian propagator on LRO, ELFO, NRHO and DRO. The existing examples accept `--propagator mgeqoe`.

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
