# V51/V52 notes (not kept)

Both tried to reduce the remaining 4.84 s of 'ortho' after V50 fused the projection.
- V51: full weight table wtab51(nbnd,nbnd,64,64) cached per (ik,iq). Result PHONON 112.17 -> 109.24 (off/on), ortho 4.84 s unchanged -> no gain, node noise.
- V52: device copies of w/occ cached per (ik,iq) (WT52[65*65]) to avoid two blocking hipMemcpy per call. PHONON 121.16 -> 118.06, ortho 4.82 s -> no gain; that node was ~8% slower overall.
Conclusion: the residual 'ortho' time is not from weight maths or w/occ uploads. Best kept version remains V50 at 106.99 s (PHONON).
