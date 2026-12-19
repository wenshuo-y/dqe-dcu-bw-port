BW source migration only. Do not submit historical jobs. Run bw-probe.sh separately.
src/qe-src.tgz and bridge.cpp are the original base and HIP bridge.
Use v8 sym8, v9 fft9, v11 wrappers, v24 sources for 16/17/18/21 and v30 cg27/cg30.
See reference jobs and link recipes for original object transformations.
Rebuild for local toolchain, detected arch, BLAS and paths. Never reuse Z100SM objects.
Regenerate SCF under Ag888/scf with pw.in and tmp/, then copy tmp/AgLi3H3.save to separate dp and mixed directories under Ag888 and use ph.in.
baseline tables are from Z100SM job 51848585. No BW run is included.
