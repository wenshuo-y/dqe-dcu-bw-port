#!/bin/bash
set -eo pipefail
run=$(mktemp -d "$PWD/Ag888.XXXXXXXX")
echo "WORK=$run"
cd "$run"
cp -a "$HOME/Ag-v8/AgLi3H3-51481883.5Hktda/pseudo" .
test -s "$HOME/ag-v15-51602127.MBBjTi/ph.link"
cat >relax.in <<'END888'
&CONTROL
  prefix='AgLi3H3'
  calculation='relax'
  nstep=6
  forc_conv_thr=1.0d-4
  pseudo_dir='../pseudo/'
  outdir='./tmp' 
  tstress=.true. 
/
&SYSTEM
  ibrav= 0
  nat= 7
  ntyp= 3
  occupations = 'smearing' 
  smearing = 'gauss'
  degauss = 0.02
  ecutwfc = 100
  ecutrho = 400
/
&ELECTRONS
  conv_thr = 1.0d-12
  mixing_beta = 0.3
/
&IONS
 ion_dynamics='bfgs'
/
ATOMIC_SPECIES
  H 1.00794    H_ONCV_PBE_sr.upf
 Ag 107.8682  Ag_ONCV_PBE_sr.upf
 Li 6.941     Li_ONCV_PBE_sr.upf
CELL_PARAMETERS (angstrom)
   3.931720736   0.000000000   0.000000000
   0.000000000   3.931720736   0.000000000
   0.000000000   0.000000000   3.931720736
ATOMIC_POSITIONS (crystal)
  Ag  0.0000000000  0.0000000000  0.0000000000
  Li  0.5000000000  0.5000000000  0.0000000000
  Li  0.5000000000  0.0000000000  0.5000000000
  Li  0.0000000000  0.5000000000  0.5000000000
   H  0.5000000000  0.0000000000  0.0000000000
   H  0.0000000000  0.5000000000  0.0000000000
   H  0.0000000000  0.0000000000  0.5000000000
K_POINTS {automatic}
  8 8 8 0 0 0
END888
cat >scf.template <<'END888'
&CONTROL
  prefix='AgLi3H3'
  calculation='scf'
  pseudo_dir='../pseudo/'
  outdir='./tmp' 
  tstress=.true. 
/
&SYSTEM
  ibrav= 0
  nat= 7
  ntyp= 3
  occupations = 'smearing' 
  smearing = 'gauss'
  degauss = 0.02
  ecutwfc = 100
  ecutrho = 400
/
&ELECTRONS
  conv_thr = 1.0d-12
  mixing_beta = 0.3
/
ATOMIC_SPECIES
  H 1.00794    H_ONCV_PBE_sr.upf
 Ag 107.8682  Ag_ONCV_PBE_sr.upf
 Li 6.941     Li_ONCV_PBE_sr.upf
CELL_PARAMETERS (angstrom)
   3.931720736   0.000000000   0.000000000
   0.000000000   3.931720736   0.000000000
   0.000000000   0.000000000   3.931720736
ATOMIC_POSITIONS (crystal)
  Ag  0.0000000000  0.0000000000  0.0000000000
  Li  0.5000000000  0.5000000000  0.0000000000
  Li  0.5000000000  0.0000000000  0.5000000000
  Li  0.0000000000  0.5000000000  0.5000000000
   H  0.5000000000  0.0000000000  0.0000000000
   H  0.0000000000  0.5000000000  0.0000000000
   H  0.0000000000  0.0000000000  0.5000000000
K_POINTS {automatic}
  8 8 8 0 0 0
END888
cat >ph.in <<'END888'
AgLi3H3 G single q
&inputph
 prefix='AgLi3H3'
 outdir='./tmp'
 tr2_ph=1.0d-12
 alpha_mix(1)=0.3
 trans=.true.
 epsil=.false.
 ldisp=.false.
 fildyn='AgLi3H3.dyn'
/
0 0 0
END888
cat >coords.sh <<'END888'
awk '/Begin final coordinates/{f=1} f && /ATOMIC_POSITIONS/{print;for(i=1;i<=7;i++){getline;print};ok=1;exit} END{if(!ok)exit 1}' relax/pw.out >positions
awk '/ATOMIC_POSITIONS/{while((getline line < "positions")>0)print line;for(i=1;i<=7;i++)getline;next}1' scf.template >scf/pw.in
END888
cat >link.sh <<'END888'
objcopy --redefine-sym __real_vloc_psi_k_acc_=vloc_psi_k_acc_ "$v12/wrap11.o" "$run/bare.o"
sed -E "s|[^ ]+/wrap11.o |$run/bare.o |;s/--wrap=vloc_psi_k_acc_,//;s|[^ ]+/wrap10.o [^ ]+/libsym10.so |$v8/wrap6.o $v8/libsym6.so |;s|-o $v15/ph.x |-o $run/ph.x |" "$v15/ph.link" > "$run/ph.link"
grep -Fq "$run/bare.o " "$run/ph.link"
grep -Fq "$v8/wrap6.o " "$run/ph.link"
grep -Fq -- "-o $run/ph.x " "$run/ph.link"
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph.link")
test -x "$run/ph.x"
END888
cat >jobs <<'END888'
#!/bin/bash -l
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
run=$PWD
base="$HOME/QE-Z100SM-v1/run-51472485.zvh4lE"
v8="$HOME/Ag-v8/AgLi3H3-51481883.5Hktda"
v12="$HOME/ag-v12-51545018.d1BssC"
v15="$HOME/ag-v15-51602127.MBBjTi"
cpu="$HOME/QE-Z100SM-v1/mpi888-gcc93"
mode=$1
export LC_ALL=C OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 QE_DCU_TEST=0 QE_V6_CHECK=0
hostname
trap 'echo "Failed $mode line $LINENO in $PWD"; tail -30 "$run/$mode/out" 2>/dev/null || true' ERR
module purge
if [ "$mode" = dcu ];then
 module load apps/git/2.30.2 compiler/gcc/12.2.0 compiler/cmake/3.25.0 mathlib/lapack/gnu/3.8.0 compiler/dtk/26.10
 r=${ROCM_PATH:?}
 export LD_LIBRARY_PATH="$v8:$v15:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
 source link.sh
else
 module load compiler/gcc/9.3.0
 module load mpi/openmpi/4.1.5/gcc-9.3.0
 module load apps/git/2.30.2 compiler/cmake/3.25.0 mathlib/lapack/gnu/3.8.0
 module list
 gcc --version
 gfortran --version
 export OMPI_FC=gfortran OMPI_CC=gcc OMPI_CXX=g++
 command -v mpifort
 mpifort --showme:command
 mpirun --version
 if [ "$mode" = build ];then
  mkdir -p "$cpu"
  export CMAKE_LIBRARY_PATH="${LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}"
  cmake -S "$base/src" -B "$cpu" -DCMAKE_C_COMPILER="$(command -v mpicc)" -DCMAKE_Fortran_COMPILER="$(command -v mpifort)" -DGIT_EXECUTABLE="$(command -v git)" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DQE_ENABLE_MPI=ON -DQE_ENABLE_OPENMP=OFF -DQE_ENABLE_SCALAPACK=OFF -DQE_ENABLE_TEST=OFF -DQE_FFTW_VENDOR=Internal -DQE_ENABLE_FOX=OFF
  cmake --build "$cpu" -j 24 --target qe_pw_exe qe_phonon_ph_exe >build.log 2>&1 || { tail -60 build.log;exit 1; }
  ldd "$cpu/bin/ph.x" | grep libmpi
  touch "$cpu/ready"
  exit 0
 fi
fi
mpi=(mpirun -np 32 --bind-to core)
timed(){
 local tag=$1
 shift
 local start=$(date +%s%N) rc=0
 timeout -k 8 "$left" "$@" >out 2>&1 || rc=$?
 local end=$(date +%s%N)
 awk -v a="$start" -v b="$end" -v rc=$rc 'BEGIN{printf "%.4f\n",(b-a)/1e9}' >seconds
 echo "$tag $(cat seconds) s exit=$rc"
 if [ $rc -ne 0 ];then echo "$rc" >exitcode;tail -25 out;exit "$rc";fi
 grep -q 'JOB DONE' out
 if grep -Eiq 'convergence NOT achieved|root not converged|Error in routine' out;then exit 3;fi
 if [ "$mode" != dcu ];then grep -Ei 'running on +32 +processors|MPI processes: +32|MPI processes +32' out || { head -35 out;exit 4; };fi
}
left=600
if [ "$mode" = prep ];then
 mkdir -p relax/tmp scf/tmp
 cd relax
 timed relax "${mpi[@]}" "$cpu/bin/pw.x" -nk 4 -in ../relax.in
 grep -i 'bfgs converged' out
 cp out pw.out
 cd ..
 source coords.sh
 left=$(awk '{print int(600-$1)}' relax/seconds)
 test "$left" -gt 0
 cd scf
 timed scf "${mpi[@]}" "$cpu/bin/pw.x" -nk 4 -in pw.in
 grep 'convergence has been achieved' out
 grep -E '^!|number of k points|FFT dimensions' out
 test -s tmp/AgLi3H3.save/wfc1.dat
 exit 0
fi
mkdir "$mode"
cd "$mode"
mkdir -p tmp
cp -a ../scf/tmp/AgLi3H3.save tmp/
left=$(awk '{s+=$1}END{print int(600-s)}' ../relax/seconds ../scf/seconds)
test "$left" -gt 0
if [ "$mode" = cpu ];then
 timed cpu "${mpi[@]}" "$cpu/bin/ph.x" -nk 4 -in ../ph.in
else
 timed dcu "$run/ph.x" -in ../ph.in
 grep -E '^V8_DEVICE .*gfx906' out
 grep -E '^V15_BATCH .*used_fft=[1-9]' out
 grep -E '^V6_STATS calls=[1-9]' out
 grep -E '^V9_STATS pot=[1-9]' out
 grep 'V12_CHECK bare' out
fi
test -s AgLi3H3.dyn
awk '/freq .*THz.*cm-1/{v=$(NF-1);if(v!~/^-?[0-9]+[.][0-9]+$/)exit 1;print v;n++} END{if(n!=21)exit 1}' out >freq
touch done
cd ..
if test -f cpu/done && test -f dcu/done && mkdir comparing;then
 paste cpu/freq dcu/freq | awk 'BEGIN{print "mode\tcpu\tdcu\tdelta_cm-1"}{d=$1-$2;if(d<0)d=-d;if(d>mx)mx=d;print NR"\t"$1"\t"$2"\t"d}END{print "max delta",mx+0 >"/dev/stderr";if(mx>0.100000001)exit 7}' >frequencies.tsv
 paste relax/seconds scf/seconds cpu/seconds dcu/seconds |awk 'BEGIN{print "relax_s\tscf_s\tcpu_ph_s\tdcu_ph_s\tcpu_total_s\tmixed_total_s\tph_speedup\ttotal_speedup"}{s=$1+$2;print $0"\t"s+$3"\t"s+$4"\t"$3/$4"\t"(s+$3)/(s+$4)}' >summary.tsv
 cat summary.tsv
 echo PASS_888
fi
END888
bash -n jobs
submit(){
 local stage=$1 out id
 shift
 out=$(sbatch --parsable -N 1 -J "Ag888-$stage" -o "$stage-%j.log" "$@" jobs "$stage")
 id=${out%%;*}
 [[ $id =~ ^[0-9]+$ ]] || { echo "$out" >&2;exit 1; }
 echo "$stage $id" >>ids.txt
 echo "$stage job $id" >&2
 echo "$id"
}
cpu=(-p wzhcnormal -n 32 -c 1)
dep=()
if ! test -f "$HOME/QE-Z100SM-v1/mpi888-gcc93/ready";then
 b=$(submit build "${cpu[@]}" -t 00:40:00)
 dep=(--dependency=afterok:$b)
fi
p=$(submit prep "${cpu[@]}" -t 00:12:00 "${dep[@]}")
submit cpu "${cpu[@]}" -t 00:12:00 --dependency=afterok:$p
submit dcu -p wzhdnormal -n 1 -c 2 --gres=dcu:1 -t 00:12:00 --dependency=afterok:$p
echo "Results: $run"
