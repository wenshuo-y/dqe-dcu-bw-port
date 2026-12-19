# DM-QE DCU port and optimizations (V1–V50)

Patches, launch scripts and measurement tables for running the Discovered Materials
Quantum ESPRESSO GPU patch (QE 8.0dev, commit 45962378) on Hygon DCU / Z100SM-class
accelerators at Sugon, beginning with the Z100SM (`wzhdnormal`, DTK 26.10) port and
continuing with the BW partition (`hx1hdnormal`) optimization series.

The port replaces CUDA Fortran / cuBLAS / cuFFT calls in the DFPT hot paths with
HIP/rocBLAS/hipFFT equivalents (a `hip` runtime shim) and wires them into the QE
`ph.x` binary through linker `--wrap` shims.

## What is in this repository

| Path | Contents |
|---|---|
| `dcu-port/slurm/` | Z100SM era: one self-contained Slurm script per version, `qe-agli-v9.slurm` … `qe-agli-v30-888.slurm` (plus `v16a-888`) |
| `dcu-port/helpers/` | `submit888.sh`, `submit888-gcc93.sh`, `PROJECT-DCU.md` (project notes) |
| `bw-port/V31` … `bw-port/V37/` | BW partition early series: `bw31.sh` … `bw37.sh` with their `*.c/*.cpp/*.f90` helpers and measurement CSVs |
| `bw-port/V38` … `bw-port/V52/` | BW partition optimization series (same format, off/on two-arm jobs) |
| `bw-port/BW38-40.csv`, `BW41-43.csv`, `BW41-44.csv`, `BW41-45.csv`, `BW41-47.csv`, `BW41-50.csv`, `BW41-52.csv` | per-module wall-time tables for V38–V52 |
| `bw-port/V41-44-NOTES.md` | per-version notes and pitfalls for V41–V44 |
| `bw-port/V45-vs-A800.csv`, `docs/V45-vs-A800.md` | V45 vs A800 per-module timing comparison and remaining-gap analysis |
| `docs/V46-V55-PLAN.md` | V46–V55 plan: same-name small items first, then structural items |
| `bw-port/Ag888/`, `bw-port/implement-stage/` | AgLi3H3 test-case inputs (`pw.in`, `ph.in`, checksums) and V32 stage notes |
| `docs/HISTORY.md` | version-by-version history V1 → V50 and reading caveats |
| `docs/CODE-REVIEW.md` | review workflow (in-session `/review`, PR CI, CODEOWNERS) |
| `docs/token-report.md` | analysis of how tokens were spent in the driving DSH session |
| `.github/workflows/review-gates.yml` | CI: `bash -n`, Python syntax, no binaries, CSV well-formedness |

## Performance at a glance (BW partition, AgLi3H3 8×8×8 Γ, single DCU, 1 MPI rank)

| ver | change | off s | on s | saved |
|---|---|---:|---:|---:|
| V38 | smooth-grid FFTs offloaded to hipFFT | 158.44 | 141.62 | 16.82 |
| V39 | local perturbation potential cache | 157.42 | 151.32 | 6.10 |
| V40 | V38 + V39 | 147.99 | 145.91 | 2.08 |
| V41 | `ortho18`: device-side cache of `evq` (35 copies / 8785 hits) + drop unused NC `s_psi` copy | 144.38 | 141.74 | 2.63 |
| V42 | `incdrhoscf`: accumulate `drhoscf` in device memory, flush at end of `sternheimer_kernel` | 140.15 | 134.18 | 5.98 |
| V43 | V41 + V42 | 139.69 | 132.90 | 6.79 |
| **V44** | content-keyed device cache of the dvscf potential field + per-k `h_prec` cache | 131.21 | **127.41** | **3.80** |
| **V45** | sampled validation of the cached CG basis/potential (memcmp → 8 samples + full audit every 256 calls) + persistent CG arrays (no per-call allocate) | 128.25 | **120.35** | **7.90** |
| **V46** | run19 leading-dimension zero-copy (drop pre/xx/bb + x copies) + V8_CHECK cadence 32→128 + sampled batch9 hit-check | 128.36 | **113.28** | **15.08** |
| **V47** | V46 + per-(ik,iq) cache of the ortho weight matrix w + V8_CHECK cadence 128→512 | 111.82 | **110.32** | **1.50** |
| **V49** | trimmed host copies (batch9 mode0 d2h rows + V33 init_us_2 hit copy only n rows) | 113.09 | **109.79** | **3.30** |
| **V50** | fused orthogonalize inside run19 (device zgemm on the cached evq block, rocblas) | 109.82 | **106.99** | **2.83** |
| V51 | (no gain) per-(ik,iq) weight table cache | 112.17 | 109.24 | 0.00 |
| V52 | (no gain) per-(ik,iq) device w/occ cache | 121.16 | 118.06 | 0.00 |

"off/on" are two arms of the same job; wall time is the QE `PHONON` timer, `tr2_ph=1e-20`.
Numeric check for every V41–V47 arm pair: `dynmat` max abs delta ≤ 7.5e-8, phonon
frequency max delta ≤ 7e-4 cm⁻¹, CG residuals re-verified, all 7 irreps converged.
For V31–V37 (no uniform two-arm scheme yet) see `docs/HISTORY.md`.

## Running the scripts

The `bwXX.sh` scripts are the exact scripts executed on the cluster (jobs 1455120 …
1465400); they contain local absolute paths (`/public/home/acgxsgpyqn/DM-QE-DCU`,
`/public/software/compiler/rocm/dtk-26.10`) and expect the V30 link template in
`Ag888-BW321-1455648.*`. Adapt them before reuse. The Z100SM Slurm scripts target
`wzhdnormal` with `--gres=dcu:1` and load `compiler/dtk/26.10` modules.

## Not in this repository

Object files, QE source tarballs, SCF wavefunctions, force/dynmat arrays and the
large result archives stay on the cluster / local disk. The original DM-QE source is
by Discovered Materials: https://github.com/discovered-materials/dm_qe
