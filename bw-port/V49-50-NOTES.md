# V49/V50 notes (BW, DCU)

V49 (job 1471418, PASS): PHONON 113.09 -> 109.79 s (-3.30 s).
- fft42.cpp batch9_run mode0: d2h copy of out trimmed to n rows (hipMemcpy2D, strided by ld) — V49_TRIM copies=8840 bytes=16.06 GB.
- cache33.c init_us_2 hit copy: only the first n rows per column (loop over b columns) — V33_TRIM copies=3534 bytes=18.8 GB.
- gates: BW49_TRIM=$mode (on/off), off = V47-on config.

V50 (job 1472477, PASS): PHONON 109.82 -> 106.99 s (-2.83 s).
- ortho41.f90: when BW50_FUSE=on and after the first call, calls ortho50_set(w,occ,nbnd,m,ik,iq,n,ref,eptr,npwx) and skips apply41.
- cg45.cpp: per-iq device cache E50 (n x nbnd, pitch npwx) of the evq block; in run19, if pending, does
  P = E^H B ; P *= w ; B *= occ ; B = E*P - B   (rocblas_zgemm + scale50 kernel) -> equals apply41 output.
- first fused call compares against the exact host reference: err 3.22e-15, scale 1.28.
- V8_CHECK validation reads back B via b50_get (returns 0 -> fall back to host b).
- V41_ORTHO calls=1 (only the first, unfused, reference call); ortho 7.92 -> 4.84 s; cgsolve unchanged 69.65 s.
- link adds -lrocblas to libcg45.so; check: rocblas handle.

Pitfalls (fixed): stale BW47_* env names; nbnd=20 vs occ 18 columns; V8_CHECK used unprojected host b;
b50_get exiting at first call; sign of the fused projection (must be E*P - occ*y).

V48 (abandoned, job 1471093): RAM record cache for get_buffer/save_buffer; on 112.64 vs off 110.69 s (slower) — not kept.
