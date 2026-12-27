# Repository audit and extraction notes

The source snapshot is `lunar_nav_fgo` at `76bbec65ecff4bb4b007ce0c26483544ffe8094c`. The audit inventoried all 628 tracked files, scanned 165 Python files for syntax and imports, traced callers and data paths, checked the local kernels, and searched earlier revisions for removed examples. The execution checks covered propagation and its data dependencies. Navigation estimators, Monte Carlo campaigns and the large generated results tree were outside the execution checks.

## Source map

| Original source | Standalone destination and treatment |
| --- | --- |
| `lunar_odts/orbit_propagator.py` (Dr Yang Yang) | `src/cislunar_propagator/orbit_propagator.py` retains numerical integration, one-step propagation, optional extra acceleration, beta evolution, finite-difference STMs, state lookup and JSON export. |
| `prop/prophpop.py`, `prop/accel*.py`, `prop/normalizedharmonics.py` | `forces/` contains the force equations. Package-relative imports replace top-level imports. The Legendre recurrence operates over all orders of each degree together. The pole limit and degree zero are explicit. Coefficient loading checks the complete triangular table. |
| `input/LoadModel.py`, `input/LoadState.py` | `model.py` and `states.py` keep the numerical constants, named states and Keplerian templates. The original clock and accelerometer simulators have no effect on translational dynamics. |
| `lunar_odts/test/helpers/propagation_utils.py`, `lunar_odts/test/input/sim_config_{lro_,}gps_3dro_3nrho_brdc_w36_oneway.yaml` | The state names, Fast force preset, 12-hour LRO and 72-hour ELFO spans, 60-second samples and relay phase choices inform the examples. The examples use deterministic forces and tighter DOP853 integration. They do not reproduce the noisy navigation campaigns. |
| `lunar_odts/cislunar_constellation.py`, `scripts/CR3BPfitting.py`, `scripts/generate_mci_state.py` | `cr3bp.py` retains sequential RK45 integration at unique TU epochs and the instantaneous SPICE mapping. The two bundled CSVs each span one full loop. Phase sampling uses cubic interpolation in table time instead of uniformly spaced row numbers. |
| `metakernel.tm`, `lunar_odts/test/helpers/spice_kernel_loader.py` | `kernels.py` resolves package data, checks files up front, avoids changing the working directory and unloads only kernels loaded by the block. |
| `scripts/testLRO.py`, `scripts/TrajectoryErrors.py` | `examples/lro_2020.py` retains Ref, DOP853, 30-second samples, the CSV schema and original tolerances. `examples/llr.py` uses a 2024 spacecraft SPK sample to check position. |
| Historical `lunar_odts/test/tests/test_orbit_propagator.py`, `test_generate_mci.py`, `test_dro_cr3bp_constellation.py` | Recovered at `8bb83f20`, immediately before deletion in `62ebe427`. Their state lookup, phased relay conversion, DRO closure and phase-shift checks are adapted in `examples/` and `tests/`. |

The extraction excludes GNSS and crosslink measurements, EKF/FGO, clock models, optimizer-specific variational models, antenna data, outputs, obsolete scripts and manuscripts. `prop/lambert.py`, `LambertOptim.py`, `TBPOptim.py`, `input/LoadSequential.py` and `scripts/HALO.py` implement transfer design or mission sequencing. None is imported by the free-flight propagators. The navigation configurations use the CAPSTONE-like NRHO table, so the separate `statesNRHOL1.csv` experiment is excluded.

## Findings in the original tree

- No distinct `LLR` or `EFO` state was found. `llr` selects `RefLRO_2024` and `efo` selects `ELFO`. The older `RefLRO` state is from 2020.
- `gps_sim/` is a directory with a few test files in this checkout. Many scripts still import its missing modules. The liaison example also imports an absent `optical_tracking` package. `lunar_odts/test/visualization/animate_cislunar_orbits.py:717` has an unclosed import.
- `scripts/testLRO.py` calls NumPy without importing it. The helpers under `scripts/` resolve some data paths relative to that subdirectory. Both metakernels rely on the working directory. The new code uses packaged paths and explicit imports.
- The original diagnostics could silently omit Earth gravity after a SPICE failure and include albedo even when the integrated dynamics omitted it. The packaged diagnostics share the force functions with the solver. Missing kernel coverage and unsuccessful integrations raise errors.
- The original full-arc method ignored the configured `max_step`, and intermediate stochastic evaluations mutated the input beta. The new runner honors the step limit and uses a local random generator. Solver defaults and stochastic sequences differ from the estimator runs.

## Data provenance and coverage

- `data/gravity_models/` contains byte copies of the two tables under `input/gravity_models/`. Their top-level duplicates have identical hashes. The files cover lunar degree 350 and Earth degree 100. The model presets use lower truncations.
- `data/orbits/` contains byte copies of `input/statesDRO14.csv` and `input/statesNRHOCapstone.csv`. Their times and states are normalized. The CAPSTONE-like loop is a model trajectory.
- Six SPICE files are copied from `ker/` with their comments intact. These are `naif0012.tls`, `pck00011.tpc`, `moon_080317.tf`, `moon_assoc_me.tf`, `moon_pa_de421_1900-2050.bpc` and `earth_000101_250808_250512.bpc`. The last file limits ITRF93 coverage to 2000-01-01 through 2025-08-08 at 00:00 UTC.
- The local JPL DE440 file is excluded by the original Git ignore rules. `tools/subset_de440.py` uses SPICE SPKSUB to copy its original records for the Earth–Moon barycenter, Jupiter barycenter, Sun, Moon and Earth (IDs 3, 5, 10, 301, 399). ET bounds are −172800 to 808000000 seconds. The subset retains the original comments, including the DE440 reference by Park, Folkner, Williams and Boggs, DOI `10.3847/1538-3881/abd414`.
- The original `de440.bsp` has SHA-256 `a4ce9bf9b3282becc9f4b2ac3cebe03a2ae7599981aabd7265fd8482fff7c4b5`. To rebuild a separate copy, run `python tools/subset_de440.py /path/to/de440.bsp subset.bsp`. The shipped subset matched the full file component for component for Earth, Sun and Jupiter barycenter relative to the Moon at 1,025 evenly spaced epochs across the Earth orientation interval.
- The LRO reference at 600 seconds is a sample of `input/lrorg_2023349_2024075_v01.bsp`, product of the LRO spacecraft SPICE dataset `LRO-L-SPICE-6-V1.0`. It was extracted with `spkezr("LRO", str2et("2024 JAN 01") + 600, "J2000", "NONE", "MOON")`. The full spacecraft SPKs are unnecessary for the four propagation examples.

## Numerical checks

The regression values in `tests/test_propagation.py` come from the original `LoadModel`, `LoadState` and `LunarOrbitPropagator` with the full DE440 file, static radiation pressure, disabled accelerometer noise, DOP853, relative tolerance `1e-10` and absolute tolerance `1e-12`. Both implementations were run with Python 3.12, NumPy 1.26.4, SciPy 1.15.3 and SpiceyPy 6.0.0. The table shows the maximum Euclidean position difference over matched Fast output samples.

| Initial state | Span | Output interval | Samples | Maximum difference |
| --- | ---: | ---: | ---: | ---: |
| RefLRO_2024 | 12 h | 60 s | 721 | <0.001 mm |
| ELFO | 72 h | 60 s | 4321 | 1.590 mm |
| NRHO | 7 days | 1800 s | 337 | 0.344 mm |
| DRO14 | 14 days | 3600 s | 337 | 0.656 mm |

These values measure extraction fidelity. For a separate check against the LRO spacecraft ephemeris, the 2024 initial position matches to machine precision. After 600 seconds the position differences are approximately 13.271 m for Fast and 0.058 m for Ref. This single comparison gives no general mission accuracy guarantee.

The separate 2020 example was run for 86400 s with the original Ref tolerances (`rtol=1e-8`, `atol=1e-12`). Its 2,881 sampled positions were compared to `input/LRO_ES_90_202003_GRGM900C_L600.BSP` in Moon-centered J2000. The stored `RefLRO` position already differs from this kernel by 2.309 m at the start. The largest difference, 64.817 m, occurs at the last sample. The example preserves the repository seed.

The CR3BP tests compare all six integrated components against every row of each rotating reference table, check 120° phase spacing, and check two-period closure. The inertial DRO14 seed reaches about 186,114 km from the Moon in 14 days in both implementations. It should not be used as a periodic rotating reference.

## Release checks

The parent README states MIT and refers to a missing `LICENSE` file. No copyright holder, license text or data redistribution grant has been inferred for this distribution. Before public release, supply the intended code license and confirm redistribution terms and attribution for the JPL/NAIF kernels, gravity coefficients, rotating reference trajectories and LRO sample. The Python distribution name and version are local choices. No registry name reservation or upload has been performed.
