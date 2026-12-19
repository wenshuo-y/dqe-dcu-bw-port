# DM-QE DCU (BW-port) optimizations V38–V44

Patches, launch scripts and measurement tables for running the Discovered Materials
Quantum ESPRESSO GPU patch (QE 8.0dev, commit 45962378) on Hygon DCU / Z100SM-class
accelerators at Sugon (BW partition), ported from the earlier CUDA implementation.

The port replaces CUDA Fortran / cuBLAS / cuFFT calls in the DFPT hot paths with
HIP/rocBLAS/hipFFT equivalents (a `hip` runtime shim) and wires them into the QE
`ph.x` binary through linker `--wrap` shims. Versions V38–V44 are the DCU-side
optimizations made on top of the port; each lives in `bw-port/Vxx/`.

## Versions

| ver | change | off s | on s | saved |
|---|---|---:|---:|---:|
| V38 | smooth-grid FFTs offloaded to hipFFT | 158.44 | 141.62 | 16.82 |
| V39 | local perturbation potential cache | 157.42 | 151.32 | 6.10 |
| V40 | V38 + V39 | 147.99 | 145.91 | 2.08 |
| V41 | `ortho18`: device-side cache of `evq` (35 copies / 8785 hits) + drop unused NC `s_psi` copy | 144.38 | 141.74 | 2.63 |
| V42 | `incdrhoscf`: accumulate `drhoscf` in device memory, flush at end of `sternheimer_kernel` | 140.15 | 134.18 | 5.98 |
| V43 | V41 + V42 | 139.69 | 132.90 | 6.79 |
| **V44** | content-keyed device cache of the dvscf potential field + per-k `h_prec` cache | 131.21 | **127.41** | **3.80** |

Test system: AgLi3H3, 8x8x8 k mesh, Gamma-point phonon, tr2_ph=1e-20, single DCU,
1 MPI rank. "off/on" are two arms of the same job; wall time is the QE `PHONON`
timer. See `bw-port/BW41-44.csv`, `BW38-40.csv` for per-module timings.

Numeric check for every arm pair: local `dynmat` max abs delta <= 7.6e-8, phonon
frequency max delta <= 0.0007 cm^-1, CG residuals re-verified, all 7 irreps converged.

## Layout

```
bw-port/
  V38 ... V44/      self-contained submit+build+run script (`bwXX.sh`) and its sources
  BW38-40.csv       per-module timings, V38-V40
  BW41-44.csv       per-module timings and accuracy deltas, V41-V44
  V41-44-NOTES.md   per-version notes and pitfalls
  README.txt        original migration notes
.github/workflows/  CI: shell syntax + source sanity checks on every push/PR
```

The `bwXX.sh` scripts are the exact scripts executed on the cluster (jobs 1465002,
1464998, 1465008, 1465308, 1465279, 1465321, 1465400); they contain local absolute
paths (`/public/home/acgxsgpyqn/DM-QE-DCU`, `/public/software/compiler/rocm/dtk-26.10`).
Adapt them before reuse.

## Not in this repository

Object files, QE source tarballs, SCF wavefunctions, force/dynmat arrays and the
large result archives stay on the cluster / local disk. The original DM-QE source is
by Discovered Materials: https://github.com/discovered-materials/dm_qe
```
