# DM-QE BW-port: V41–V44

Work root (Sugon): `/public/home/acgxsgpyqn/DM-QE-DCU` (host `scnet-bw`, login `zz-login02`).
Test case: AgLi3H3, 8x8x8 k mesh, Γ-point phonon (tr2_ph=1e-20). Each version runs a
single job with two arms back-to-back: `off` (previous version's binary path) and `on`.

| ver | job | off s | on s | saved | pct | change |
|---|---:|---:|---:|---:|---:|---|
| V38 | 1465002 | 158.44 | 141.62 | 16.82 | 10.62% | smooth-grid FFT on DCU |
| V39 | 1464998 | 157.42 | 151.32 | 6.10 | 3.88% | local perturbation potential cache |
| V40 | 1465008 | 147.99 | 145.91 | 2.08 | 1.41% | V38+V39 |
| V41 | 1465308 | 144.38 | 141.74 | 2.63 | 1.83% | ortho: device copy cache of evq (35 copies / 8785 hits) + skip unused NC s_psi copy |
| V42 | 1465279 | 140.15 | 134.18 | 5.98 | 4.29% | incdrhoscf: accumulate drhoscf in device memory, flush at end of sternheimer_kernel |
| V43 | 1465321 | 139.69 | 132.90 | 6.79 | 4.86% | V41+V42 |
| V44 | 1465400 | 131.21 | 127.41 | 3.80 | 2.90% | dvscf field cache (content-keyed, 8818/9098 hits) + h_prec cache per ik (2891/2940 hits) |

V44 is the current best: 127.41 s (QE PHONON wall) / external 128.20 s, 24.7 % faster than V37 (164.25 s).
V44 on composition: sth_kernel 113.46, cgsolve 83.31, ortho 9.89, apply_dpot_b 6.45, incdrhoscf 3.91, h_prec 0.03.

## Files
- `V41/`: bw41.sh (self-contained submit+build+run script), ortho41.f90, proj41.cpp, tar.gz result, log
- `V42/`: bw42.sh, fft42.cpp, sth42.f90, tar.gz result, log
- `V43/`: bw43.sh (combined), tar.gz result, log
- `V44/`: bw44.sh, fft44.cpp, hprec44.f90, tar.gz results (1465378 first run exit 45 threshold-only, 1465400 clean PASS), logs
- `BW41-44.csv`: per-arm timings from ph.out, plus accuracy deltas.

## How each version is built
Every `bw4x.sh` is self-contained: run `bash bw4x.sh` on the login node to submit (grants 1 dcu,
30 min). The worker inherits V40's build (V38 FFT shim `libfft37/38`, `libdv37.so`, V39 `local39`),
links in the new objects, validates symbols/ldd, then runs both arms on fresh copies of the saved SCF.

## Notes / pitfalls
- `orthogonalize` wrapper: only NC (okvan rejected); skips `s_psi` because `apply41`'s consumed output
  comes from `apply18` (which never reads `d`); V18 used to compute it anyway.
- `h_prec` wrapper: caches full h_diag per `ik` (npwx*nbnd reals, MAXS=80); guarded by evq+g2kin
  samples. 2891 hits / 49 misses (sample mismatch → recomputed and re-stored).
- `dvscf` cache: pointer of the slice is not stable, so entries are matched by 8 complex samples of
  the 48^3 grid; slot owns its device copy; on miss it copies and replaces the sample.
- Validation awk thresholds in the job scripts are strict; a clean `PASS_BW4x_888` requires exit 0.
