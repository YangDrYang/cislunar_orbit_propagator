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

### Batched GPU propagation

`propagate_batch` integrates many independent states on one time grid. The dynamics are the rotating CR3BP, or a Moon-centered two-body plus J2 model in km and km/s. Those two models do not call SPICE. Full `Fast` and `Ref` ensembles use `propagate_full_batch` below: SPICE is sampled on the CPU, and the force evaluation runs on the batch.

```bash
python -m pip install ".[gpu]"   # optional JAX; CPU NumPy is the fallback
python examples/batch_propagate.py
```

```python
import numpy as np
from cislunar_propagator import propagate_batch, relay_state

seeds = np.stack([relay_state("dro", phase) for phase in (0.0, 120.0, 240.0)])
times, states, info = propagate_batch(seeds, duration=0.25, step=0.01)
print(info["backend"], info["device"], states.shape)  # (3, T, 6)
```

`backend="auto"` uses JAX when it is installed and places the scan on a GPU if JAX can see one. `backend="numpy"` forces the vectorized CPU loop. Both use the same fixed-step RK4 and float64. Set `max_step` to control the internal step (`5e-4` TU or `10` s by default).

### Full Fast and Ref ensembles

`propagate_full_batch` integrates that ensemble with SciPy DOP853, the same method and the same default tolerances as the single-spacecraft propagator (`rtol=1e-10`, `atol=1e-12`). SPICE positions and rotation matrices are sampled on the CPU and interpolated in the right-hand side, so every DOP853 stage evaluates the harmonics, third bodies and solar radiation pressure for the whole batch together. For both `Fast` and `Ref` the helper turns Earth albedo off, turns relativity off, and turns SRP on with reflection coefficient 1.3 (the Fast model otherwise stores a zero coefficient).

```python
import numpy as np
import spiceypy as spice
from cislunar_propagator import kernels, propagate_full_batch

seeds = np.array([
    [1838.0, 0.0, 0.0, 0.0, 0.0, 1.633],
    [1840.0, 1.0, -0.5, 0.0, 0.0, 1.633],
])
with kernels():
    t0 = spice.str2et("2024 JAN 01 00:00:00 UTC")
    times, states, info = propagate_full_batch(
        seeds, t0, duration_s=600.0, step_s=30.0, model="Ref"
    )
print(info["mode"], info["backend"], info["device"], states.shape)
```

`model="Fast"` uses the 8×8 lunar field. `model="Ref"` uses the 150×150 field, the 3×3 Earth field, and the Sun and Jupiter point masses.

**The stored J2000 seeds and the rotating tables describe different trajectories.** For example, `DRO14` reaches a sampled radius of about 186,114 km in the 14-day Fast run. Use `reference_orbit("dro")` or `reference_orbit("nrho")` to check periodic closure. The repository's `cr3bp_to_mci` mapping uses instantaneous Earth–Moon separation and angular rate, so mapping a periodic loop to J2000 also changes its closure properties.

## Test and build

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m pip install build
python -m build
```

The wheel contains the runtime code and data. The source archive also includes the examples, tests, diagram, kernel extraction tool and [repository audit](AUDIT.md). The audit records numerical comparisons, source attribution, data provenance and outstanding release checks.
