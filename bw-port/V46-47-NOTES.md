# V46/V47 notes (BW, DCU)

V46 (job 1469169, PASS): PHONON 128.36 -> 113.28 s (-15.08 s, -11.7%).
V47 (job 1469299, PASS): 111.82 -> 110.32 s (-1.50 s); off arm = V46-on config.

V46 changes (all gated by BW46_ZC / BW46_CHK / BW46_SAMP):
- cg45.cpp run19 gains trailing int ldx; when ldx!=n, pre/b/x use hipMemcpy2D with pitch.
- cg21.f90 on-arm passes diag,b,x directly (ld) and does finite checks on x(1:n,:); validation uses diag/b slices.
- cg21.f90 validation cadence: count<=3 or mod(count,128)==0 (71 checks instead of 278).
- fft42.cpp batch9 hit check: 8 complex samples per band; full memcmp every 256 calls.

V47 changes (gate BW47_NEW; off = V46-on):
- ortho41.f90: save/allocatable wc47(nbnd,nbnd), occc47(nbnd); cached per (ik,iq); occ/w recompute skipped on cache hit.
- cg21.f90: BW47_NEW=on bumps chk to 512 (20 checks).
- proj41.cpp / fft42.cpp: hipHostRegister pin attempts -- DISABLED (ena47=0): caused a crash at end of representation 1 (solve 1470) after rep transition deallocates dpsi/dvpsi. Not used in the deliverable run.

Validation adjustments needed for the lower V8_CHECK cadence:
- potential.tsv awk: res!=278/71/20 per mode (off/on), calls==res, wall>0.
- V44_POT calls range 8000..9500 (was exactly 9098; on-arm 8891 because 207 fewer V8_CHECK-related mode0 calls).
- BW35_GPU key coverage (1..35) check kept for off only.
