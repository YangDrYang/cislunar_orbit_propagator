# Running the ELFO uncertainty cases locally

This checkout already contains the SPICE kernels used by the propagator. They total 8.831 MB. `python scripts/check_kernels.py` prints each file, its size, and the NAIF source. The planetary ephemeris file `de440_cislunar.bsp` is a subset of NAIF `de440s.bsp` produced by `tools/subset_de440.py`. The other kernels are the packaged NAIF files `naif0012.tls`, `pck00011.tpc`, `moon_080317.tf`, `moon_assoc_me.tf`, `moon_pa_de421_1900-2050.bpc` and the Earth orientation kernel. Generic NAIF kernels are published at `https://naif.jpl.nasa.gov/pub/naif/generic_kernels/`.

## Install

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/check_kernels.py
```

The pinned versions are NumPy 2.5.5, SciPy 1.18.1, SpiceyPy 8.4.0, Matplotlib 3.11.2 and pytest 9.2.0. Both `Fast` and `Ref` leave the relativity flag `isGR` off. The 60 s detection output is unchanged. A conda alternative is:

```bash
conda env create -f environment.yml
conda activate cislunar-uq
```

## Two-minute smoke test

```bash
python scripts/run_elfo_uq.py mc --model Fast --hours 2 --n-mc 64 --workers 4 --out output/elfo_smoke
python scripts/run_elfo_uq.py postprocess --out output/elfo_smoke
```

`--workers` defaults to `os.cpu_count()`. Each worker loads the SPICE kernels once and uses one BLAS thread. Monte Carlo samples use one `SeedSequence` child per sample, so the initial ensemble does not depend on the worker count.

## Full 32-core 7-D Ref run

```bash
python scripts/run_elfo_uq.py all \
  --model Ref --hours 72 --n-mc 20000 --n-femc 150 \
  --workers 32 --out output/elfo_uq --resume
python scripts/run_elfo_uq.py postprocess --out output/elfo_uq
```

`--resume` skips Monte Carlo shards that are already complete. The default shard size is 256 samples. Dense output defaults to every 1 minute within 40 minutes of each nominal perilune. Each member's own perilune time, altitude and speed are stored in the ensemble file.

## Runtime, memory and disk

These runtimes are estimates, not new measurements of the 32-core Ref case.

- The earlier Fast 72 h Monte Carlo run took about 1814 s for 2000 samples on 4 cores, about 3.6 s of wall time per sample at that width.
- The earlier Ref 7-D run took about 22 s of CPU time per node for a 72 h arc with history output.
- On 32 cores, 20000 Ref samples are about `20000 / 32 * 22 s ≈ 3.8 h` if the measured per-node cost holds and the dense perilune output does not dominate. Treat that as an estimate.
- FEMC-150 is about `150 / 32 * 22 s`, a few minutes. HOUSE and SR-HOUSE use 15 nodes each.

Memory stays modest because each worker holds one trajectory. Disk is larger. A 20000-sample ensemble saved at about 7 perilune epochs, the final time, and the default dense windows is on the order of a few hundred megabytes. The detection grid itself is not stored.

## Long runs

```bash
mkdir -p output
nohup python scripts/run_elfo_uq.py all --model Ref --hours 72 --n-mc 20000 --workers 32 --out output/elfo_uq --resume > output/elfo_uq.log 2>&1 &
```

Or use tmux:

```bash
tmux new -s elfo-uq
python scripts/run_elfo_uq.py all --model Ref --hours 72 --n-mc 20000 --workers 32 --out output/elfo_uq --resume
```

On SLURM, submit `scripts/slurm_elfo_uq.sh` from the repository root. The script requests 32 CPUs and resumes an interrupted run.
