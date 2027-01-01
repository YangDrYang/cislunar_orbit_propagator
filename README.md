# Cislunar propagator — M-GEqOE branch

This is the `mgeqoe-propagator` branch. `main` is the Cartesian propagator, including the optional compiled spherical-harmonic kernel. This branch keeps that Cartesian code and adds `MGeqoePropagator`, a Moon-centered Modified Generalized Equinoctial Orbital Element integrator. Cartesian states still go in and come out.

**Original developer** — Quentin Gautier developed the original [Lunar Orbit Propagator](https://github.com/Quent2G/Lunar-Orbit-Propagator) on which this Python package is based. UNSW CSE COMP9900 capstone project A-NEVER-SLEEP-TEAM has translate the MATLAB into Python. Grok Bot is further used to generate this repo and tidy up the code.

**Citation** — If you use this code in your research, please cite [the paper listed on Google Scholar](https://scholar.google.com/citations?view_op=view_citation&hl=en&user=0XZJ-c0AAAAJ&sortby=pubdate&citation_for_view=0XZJ-c0AAAAJ:rTD5ala9j4wC). The M-GEqOE formulation follows Gupta & DeMars, [arXiv:2603.20110](https://arxiv.org/abs/2603.20110).

Propagate Moon-centered spacecraft states in J2000 with SPICE ephemerides, or integrate Earth–Moon relay orbits in the rotating circular restricted three-body problem (CR3BP). The package includes the gravity tables, kernels and reference trajectories needed for the examples. Propagation runs offline after installation.

## Formulation

M-GEqOE integrates the same Moon-centered J2000 dynamics as the Cartesian propagator, in the element set `[p_tilde, p1, p2, q1, q2, L]`. Two preprint corrections are applied: the transverse basis vector in Eqs. 7 and 12 is `e_f`, not `e_h`, and the third-body potential energy in Eq. 44 is `U = -U_P + U_offset`.

Lunar and Earth spherical harmonics are absorbed into the potential `U`, with the exact partial `dU/dt` from the SPICE `sxform` rotation rate. The Sun and solar radiation pressure stay in the non-potential acceleration `P`. An optional `sun_in_U` setting moves the solar point-mass potential into `U` with Battin's gauge.

## Install

Python 3.10+ is required. From this directory:

```bash
python -m pip install .
python -m pip install ".[fast]"
```

The `fast` extra installs Numba. M-GEqOE uses a compiled harmonic and right-hand-side kernel when Numba is present, and a pure-Python fallback otherwise. The Cartesian propagator uses its compiled harmonic kernel only when `CISLUNAR_NUMBA_HARMONICS` is `1`, `true`, `yes` or `on`. The first compiled call pays the JIT cost; later calls reuse the cached machine code.

## Quick start

```bash
python -m cislunar_propagator llr --duration 600 --step 30 --model Ref --csv output/lro.csv
python -m cislunar_propagator efo --duration 600 --step 60 --propagator mgeqoe
```

The equivalent console command is `cislunar-propagate`. CSV columns are ET seconds past J2000, three position components in km and three velocity components in km/s.

```python
from cislunar_propagator import propagate

times, states = propagate("efo", duration_s=12 * 3600, step_s=60)
print(times.shape, states.shape)  # (721,) (721, 6)
print(states[-1, :3])            # Moon-centered position in km
```

## Cartesian and M-GEqOE side by side

Both propagators take the same model dictionary and the same `LoadModel("Fast")` or `LoadModel("Ref")` toggles. Package defaults, `rtol=1e-10` and `atol=1e-12`, are too loose for multi-day M-GEqOE arcs. Use `rtol=1e-13` and `atol=1e-15` for those comparisons. The first M-GEqOE call in a process includes the Numba compile.

```python
from cislunar_propagator import LoadModel, LoadState, LunarOrbitPropagator, MGeqoePropagator, kernels

opts = {"tstep": 60, "rtol": 1e-13, "atol": 1e-15}
with kernels():
    model = LoadState("efo", LoadModel("Fast"))
    t0, x0 = model["sat"]["t0"], model["sat"]["X0iner"]
    _, cart = LunarOrbitPropagator(t0, x0, opts).propagate(model, tspan=600)
    _, mgeqoe = MGeqoePropagator(t0, x0, opts).propagate(model, tspan=600)
print(cart[-1, :3])
print(mgeqoe[-1, :3])
```

`propagate(..., propagator="mgeqoe")` selects the same integrator. For a Ref arc with solar radiation pressure, pass `shadow_restarts=True` to the Cartesian propagator so both sides restart at the shadow boundary.

## Model toggles

| Toggle | Cartesian | M-GEqOE |
| --- | --- | --- |
| Lunar harmonics degree and order | Yes | Yes, absorbed into `U` |
| Earth harmonics degree and order | Yes | Yes, absorbed into `U` |
| Earth, Sun, Jupiter | Yes | Yes |
| Static solar radiation pressure and lunar shadow | Yes | Yes |
| Earth albedo | Yes, off by default | Yes, off by default |
| General relativity | Yes, in `Ref` | Ignored, with a `RuntimeWarning` |
| Stochastic SRP | Yes | Raises `ValueError` |
| State transition matrix | Yes | Raises `NotImplementedError` |

`Fast` uses Moon 8×8 and Earth 2×2. `Ref` uses Moon 150×150, Earth 3×3, Sun, Jupiter, relativity and static SRP. Both use AIUB-GRL350B in MOON_PA and EGM2008 in ITRF93. Earth albedo is off by default.

## Shadow handling

The native radiation model is a binary lunar shadow. On this branch, M-GEqOE holds that shadow state fixed for each segment, finds the boundary with a terminal event, refines the root and starts a fresh integration at the crossing. No Runge–Kutta stage sees the discontinuity.

The Cartesian propagator still steps through the shadow unless `shadow_restarts=True` is set. That flag is off by default, so the Cartesian path matches `main`.

## Validation

Latest tight-tolerance run on this branch: `rtol=1e-13`, `atol=1e-15`, `isGR=0`. Cartesian restarts are on for the Ref arcs. `Δr` is the maximum position difference of M-GEqOE from that Cartesian trajectory.

| Arc | Mode | Cartesian (s) | M-GEqOE (s) | Max Δr (mm) |
| --- | --- | ---: | ---: | ---: |
| LRO 600 s | Fast | 0.030 | 0.013 | 0.00067 |
| LRO 600 s | Ref | 0.779 | 0.148 | 0.0000083 |
| LRO 12 h | Fast | 1.29 | 0.455 | 0.036 |
| LRO 12 h | Ref | 54.4 | 7.79 | 0.026 |
| ELFO 72 h | Fast | 2.07 | 1.01 | 0.078 |
| ELFO 72 h | Ref | 14.0 | 2.56 | 0.030 |
| NRHO 7 d | Fast | 0.581 | 0.620 | 0.073 |
| NRHO 7 d | Ref | 4.52 | 2.08 | 0.326 |
| DRO 10 d | Fast | 0.195 | 0.169 | 0.256 |
| DRO 10 d | Ref | 1.26 | 0.437 | 0.472 |

The first M-GEqOE call in a process includes the Numba compile. The table is from one sequential run, so later rows reuse the compiled kernel.

## Limitations

DRO14 is out of scope for this branch. The 14-day arc stops at about day 10.4, when the Moon-centered angular momentum changes sign and `|h|` drops below 2000 km²/s. Earth's tide then dominates the Moon's gravity, and the Moon-centered element set is ill-conditioned. Candidate remedies are hybrid switching to Cartesian integration, Earth-centered GEqOE, and Kustaanheimo–Stiefel regularization. The 10-day DRO arc above remains usable.

## Examples

The four short names select the original Cartesian states at **2024-01-01 00:00 UTC**.

| Run from this directory | Inertial state | What to inspect |
| --- | --- | --- |
| `python examples/llr.py` | `RefLRO_2024` | LRO. Compare Fast and Ref with a spacecraft ephemeris sample, then run 12 hours. |
| `python examples/efo.py` | `ELFO` | Elliptical lunar frozen orbit for 72 hours. |
| `python examples/nrho.py` | `NRHO` | Near-rectilinear halo orbit for seven days. |
| `python examples/dro.py` | `DRO14` | Distant retrograde orbit. The Cartesian inertial seed runs 14 days. |

Add `--propagator mgeqoe` to those examples. `python examples/dro.py --propagator mgeqoe` stops with the angular-momentum error. `python examples/mgeqoe_orbits.py --short` compares both propagators on 600 s arcs.

- `python examples/lro_2020.py` runs the older `RefLRO` case and writes `output/ORBdata.csv`.
- `python examples/generate_mci.py` converts six phased relay seeds into Moon-centered inertial states and propagates each for one hour.
- `python -m pip install ".[plot]"` and `python examples/plot_orbits.py` regenerate `output/orbits.png`.

The packaged kernels cover 2000-01-01 through 2025-08-08 00:00 UTC. For other dates, load additional kernels with `kernels(path1, path2, ...)`.

### Custom Cartesian state and state transition matrix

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

The original stochastic radiation model is Cartesian-only: set `model["sat"]["srp"]["stochastic"] = True` and pass `sim_seed` in the runner options. SPICE uses process-wide state. Use serial calls or separate processes, and keep the kernel context open for the entire integration.

### Rotating reference orbits

```python
import numpy as np
from cislunar_propagator import reference_orbit, relay_state, propagate_cr3bp

tu, reference = reference_orbit("dro")
state0 = relay_state("dro", phase_deg=120)
arc = propagate_cr3bp(state0, np.linspace(0, tu[-1], 301))
print(np.max(np.abs(arc[-1] - state0)))
```

These six-vectors use normalized barycentric rotating coordinates. The stored J2000 seeds and the rotating tables describe different trajectories. Use `reference_orbit("dro")` or `reference_orbit("nrho")` to check periodic closure.

## Test and build

```bash
python -m pip install -e ".[test,fast]"
python -m pytest -q
CISLUNAR_NUMBA_HARMONICS=1 python -m pytest -q
python -m pip install build
python -m build
```

The compiled-harmonics tests are skipped unless Numba is installed. The wheel contains the runtime code and data. The source archive also includes the examples, tests and diagram.
