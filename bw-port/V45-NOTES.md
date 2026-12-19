# V45 — CG cache-validation sampling + persistent wrapper arrays

Job 1466662 (pass). BW partition, AgLi3H3 8x8x8 Gamma, 1 DCU, 1 MPI rank.

| arm | PHONON wall | cgsolve | V19/V45_CACHE seconds | V8_STATS seconds |
|---|---:|---:|---:|---:|
| off | 128.25 s | 83.87 s | 5.883 | 72.649 |
| on | 120.35 s | 76.91 s | 0.191 | 64.340 |
| saved | 7.90 s (-6.16%) | 6.96 s | 5.69 s | 8.31 s |

(PHONON timer; external wall-clock incl. setup: 129.46 → 121.13 s = -8.33 s.)

Accuracy vs off: dynmat max abs delta 2.42e-8, phonon frequency max delta 1.45e-4 cm^-1,
CG residual checks 8820/8820, V30 mix checks 8881 vs 8875, all 7 irreps converged.

## What changed
1. cg45.cpp = V30 cg30.cpp with BW45_CHECK runtime switch:
   - on: basis19 cache validated by 8 complex samples per vector + full memcmp audit every 256 calls
   - on: local potential snapshot validated by 16 samples + full audit every 256 calls
   - off: original full memcmp every call (identical to V44)
   - reports V45_CACHE tag (same counters as V19_CACHE, both printed)
2. cg21-45.f90 = deployed cg21.f90 with BW45_WRAP runtime switch:
   - on: module-level SAVE arrays (d,q,pre,xx,bb,ref) resized only when n/m/r/ld change;
     finite/magnitude checks vectorised; x(1:n,:)=xx
   - off: original per-call allocate path (plus explicit deallocate at return)
3. bw45.sh = bw44.sh with cg45/cg21 build + link substitution:
   wrap21.o libcg30.so -> wrap45.o libcg45.so; env BW45_CHECK/BW45_WRAP=$mode; V44 caches stay on.

## Pitfalls hit while building V45
- Off-arm POINTER arrays do not auto-free at return (allocatable targets do) -> OOM at solve ~700.
  Added explicit deallocate(d,q,pre,xx,bb) in the off arm.
- n (number of G-vectors) varies between k points (~6931). SAVE arrays sized for the first k caused
  wrong results at solve #32 (V8_CHECK 3.13 vs 9.17e-3). Fixed by reallocating when sizes change.
- Sampling index used Z step (16 B) on a double* array -> out-of-bounds compare -> 7.8 GB extra traffic.
  Fixed to stay within grid-2.
- Earlier failed jobs: 1466574 (OOM), 1466582 (residual fail), 1466621 (pass but had the 7.8GB sampling bug),
  1466662 (clean pass, published).
