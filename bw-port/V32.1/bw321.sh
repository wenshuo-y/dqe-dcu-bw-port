#!/bin/bash -l
set -eo pipefail
part=hx1hdnormal
root="$HOME/DM-QE-DCU"
if [[ $1 != --worker ]]; then
  [[ $HOME == /public/home/acgxsgpyqn ]] || { echo "Check HOME=$HOME"; exit 2; }
  script=$(readlink -f "$0")
  cd "$(dirname "$script")"
  test -s "$root/BW31/V31.sha256"
  mkdir -p "$root"
  sinfo -p "$part" -o '%P %a %c %G'
  types=$(sinfo -h -p "$part" -o '%G' | tr ',' '\n' | awk -F: 'tolower($1)~/^(gpu|dcu|bw|gpgpu|accelerator)$/ {print ($2~/^[0-9]+(\(|$)/ || NF==2 ? $1 : $1":"$2)}' | sort -u)
  gres=${1:-$types:1}
  [[ $gres =~ ^[[:alnum:]_-]+(:[[:alnum:]_.-]+)?:1$ ]] || { echo "Ambiguous GRES. Send sinfo output or specify bash bw321.sh resource:1"; exit 2; }
  echo "Request $gres; log $root/bw321-<jobid>.log"
  exec sbatch -J BW321 -p "$part" -N1 -n1 -c2 -t 04:20:00 --gres="$gres" -o "$root/bw321-%j.log" "$script" --worker
fi
: "${SLURM_JOB_ID:?Run bash bw321.sh on login node}"
[[ $SLURM_JOB_PARTITION == "$part" ]] || exit 2
pkg="$root/BW31"
base="$root/build31-1455120.HUYAFvpL"
ref="$pkg/reference"
run=$(mktemp -d "$root/Ag888-BW321-$SLURM_JOB_ID.XXXXXXXX")
echo "WORK=$run"
cd "$run"
finish(){
 rc=$?
 trap - EXIT
 set +e
 echo "$rc" >exit-code.txt
 if ((rc));then tail -n 25 build.log */ph.out scf/pw.out 2>/dev/null;fi
 name=$(basename "$run")
 (cd "$root" && tar czf "$name.tar.gz" --exclude='*.x' --exclude='*.so' --exclude='*.o' --exclude='*.mod' --exclude='*/pseudo' --exclude='*/tmp/*.save' --exclude='*/tmp/_ph0/*.save' --exclude='*.wfc*' --exclude='*.mix*' --exclude='*.recover*' --exclude='*.bar*' --exclude='*.dwf*' "$name") || { echo "Archive failed, keep $run";exit 8; }
 echo "RESULT=$root/$name.tar.gz EXIT=$rc"
 exit "$rc"
}
trap finish EXIT
trap 'echo "FAIL line $LINENO: $BASH_COMMAND"' ERR
hostname
module purge
module load compiler/gcc/12.2.0 compiler/dtk/26.10 mathlib/openblas/0.3.7
module list
r=${ROCM_PATH:?}
export LD_LIBRARY_PATH="$run:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
export LC_ALL=C OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 QE_DCU_TEST=0 QE_V6_CHECK=0
unset V12_GROUP
rocminfo >roc.txt
grep -E 'Name:.*gfx936' roc.txt
(cd "$pkg"; sha256sum --quiet -c V31.sha256)
link="$base/build/PHonon/CMakeFiles/qe_phonon_ph_exe.dir/link.txt"
for f in "$base"/{bridge.o,libcg27.so,libcg30.so,build/bin/pw.x,build/bin/ph.x} "$link";do test -s "$f";done
(cd "$base";sha256sum -c - <<'BW31_HASH'
61ef1e5e33073760f6d0da1c267c68e170397054751d75a59258474c5a1daab3  bridge.o
279fb0f6e3b9999634a15ab24c479817a2558dcf3c4ddcb8ab361e55509b2676  libcg27.so
1dfe3f622aa67e15023a38cbf8d054677fe94ec7b964c4834c5efe6804dda5e6  libcg30.so
1595aca80dc169410323d259ff5220e8c6a7fe36b1c3d642e2fac45e7602a3b3  build/bin/pw.x
80a9c9c6772993fa0effc05e9718c995eec64db1c1ae160c919cb0e1b71a344f  build/bin/ph.x
b09e298ac3c834daba0108f5ec5ed17ff7564cd1f99ffd507606b6043b6c8372  build/PHonon/CMakeFiles/qe_phonon_ph_exe.dir/link.txt
BW31_HASH
)
cp -a "$pkg"/Ag888/{pseudo,pw.in,ph.in,CASE.sha256} .
sha256sum -c CASE.sha256
grep -Eq '^ *8 +8 +8 +0 +0 +0' pw.in
grep -Fq 'tr2_ph=1.0d-20' ph.in
cp "$ref"/v8/sym8.{cpp,f90} "$ref"/v9/fft9.{cpp,f90} "$pkg/build-notes/v12/ops11.f90" "$ref"/v24/{proj16.cpp,drhodv16.f90,nl17.f90,ortho18.f90,cg21.f90} "$ref"/v30/{compare16.sh,traffic.sh} .
# Avoid global std::beta imported by libstdc++ math.h. Patch only this run.
printf '%s  proj16.cpp\n' 5c1082c3c32f08d01fbb5a3fb138dd8e046e31dfee6a4c8b9a57f3c9ae4bd615 | sha256sum -c -
sed -i 's/\<beta\>/qe_bw_beta_buffer/g' proj16.cpp
printf '%s  proj16.cpp\n' fccb5658d9a9d5a5352e3e918d2a08004d199f283af79ef8a7d0e504a1cb3c60 | sha256sum -c -
echo PASS_BW321_PATCH
cp "$base"/libcg{27,30}.so .
mods=()
while read -r d;do mods+=("-I$d");done < <(find "$base/build" -name '*.mod' -printf '%h\n'|sort -u)
(( ${#mods[@]} > 0 ))
compile(){
 flags=(-std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx936 --hip-link -I"$r/include" -I"$r/hip/include" -L"$r/lib" -L"$r/hip/lib")
 clang++ "${flags[@]}" sym8.cpp -o libsym6.so
 clang++ "${flags[@]}" fft9.cpp -lhipfft -o libfft9.so
 clang++ "${flags[@]}" proj16.cpp -lrocblas -o libproj16.so
 for f in ops11 sym8 fft9 drhodv16 nl17 ortho18 cg21;do
   opt=-O2
   if [[ $f == nl17 || $f == ortho18 ]];then opt=-O3;fi
   gfortran "$opt" -ffree-line-length-none "${mods[@]}" -c "$f.f90" -o "$f.o"
 done
 objcopy --redefine-sym bare11_=__wrap_dvqpsi_us_ --redefine-sym refbare11_=__real_dvqpsi_us_ --redefine-sym refloc11_=vloc_psi_k_acc_ --redefine-sym loc11_=__wrap_vloc_psi_k_acc_ --redefine-sym dvqpsi_us_only_=nl17_ ops11.o bare17.o
 objcopy --redefine-sym sym6_=__wrap_symdvscf_ --redefine-sym refsym6_=__real_symdvscf_ sym8.o wrap6.o
 a=__apply_dpot_mod_MOD_apply_dpot_bands
 b=__incdrhoscf_mod_MOD_incdrhoscf
 objcopy --redefine-sym pot9_=__wrap_$a --redefine-sym rho9_=__wrap_$b --redefine-sym $a=__real_$a --redefine-sym $b=__real_$b fft9.o wrap9.o
 objcopy --redefine-sym drhodv16_=__wrap_drhodv_ drhodv16.o wrap16.o
 objcopy --redefine-sym ortho18_=__wrap_orthogonalize_ --redefine-sym ref18_=__real_orthogonalize_ ortho18.o wrap18.o
 objcopy --redefine-sym solve5_=__wrap_cgsolve_all_ cg21.o wrap21.o
}
compile >build.log 2>&1
for n in 27 30;do
 extra="$run/bare17.o $run/nl17.o $run/wrap18.o -Wl,--wrap=orthogonalize_ $run/wrap16.o $run/libproj16.so -Wl,--wrap=drhodv_,--wrap=dvqpsi_us_,--wrap=cgsolve_all_,--wrap=symdvscf_,--wrap=$a,--wrap=$b $run/wrap9.o $run/libfft9.so $run/wrap21.o $run/libcg$n.so $run/wrap6.o $run/libsym6.so"
 sed "s| -o ../bin/ph.x | $extra -o $run/v$n.x |" "$link" >v$n.link
 grep -Fq -- " -o $run/v$n.x " v$n.link
 (cd "$base/build/PHonon";cmake -E cmake_link_script "$run/v$n.link") >>build.log 2>&1
 ldd v$n.x >v$n.ldd
 if grep 'not found' v$n.ldd;then exit 4;fi
 for lib in cg$n sym6 fft9 proj16;do grep -F "$run/lib$lib.so" v$n.ldd;done
 nm v$n.x | awk '$3=="__wrap_cgsolve_all_"{ok=1}END{exit !ok}'
done
echo PASS_BW321_LINK
cp "$0" "$run/job.sh"
timed(){
 start=$(date +%s%N)
 timeout -k 10 "$1" "$2" -in "../$3.in" >"$3.out" 2>&1 || { tail -40 "$3.out";exit 3; }
 end=$(date +%s%N)
 awk -v x="$start" -v y="$end" 'BEGIN{printf "%.4f\n",(y-x)/1e9}' >seconds
 grep -Fq 'JOB DONE.' "$3.out"
 if grep -Eiq 'convergence NOT achieved|root not converged|Error in routine|out of memory|DCU_FATAL|fall(ing)? back to CPU' "$3.out";then exit 4;fi
}
mkdir -p scf/tmp
(cd scf; timed 1200 "$base/build/bin/pw.x" pw
 grep -i 'convergence has been achieved' pw.out
 grep -Eq 'number of k points= +35' pw.out
 grep -Eq 'FFT (dimensions|grid): *[(] *48, *48, *48[)]' pw.out
 grep '^!' pw.out
 for j in {1..35};do test -s "tmp/AgLi3H3.save/wfc$j.dat";done
 sha256sum tmp/AgLi3H3.save/* >../scf.sha256)
echo "SCF seconds $(cat scf/seconds)"
check_ph(){
 local mode=$1 log=$1/ph.out
 grep -Fq 'JOB DONE.' "$log"
 test "$(grep -ic 'Convergence has been achieved' "$log")" -eq 7
 grep -Eq 'convergence threshold += +1[.]0E-20' "$log"
 grep -Eq 'number of k points= +35' "$log"
 test -s "$mode/AgLi3H3.dyn"
 if [[ $mode == cpu ]];then
   if grep -Eq 'DCU_DEVICE|DCU_ZGEMM_COMPLETED|V8_STATS|V30_MIX' "$log";then exit 5;fi
 else
   for tag in V6 V8 V16;do grep -E "^$tag""_DEVICE BW gfx936" "$log";done
   for tag in V8_CHECK V12_CHECK V16_CHECK V17_CHECK V18_CHECK V8_STATS V9_STATS;do grep -q "$tag " "$log";done
   grep -E '^V15_BATCH .*used_fft=[1-9]' "$log"
   if [[ $mode == v27 ]] && grep -q 'V30_MIX' "$log";then exit 5;fi
 fi
 awk '/freq .*THz.*cm-1/{if($(NF-1)!~/^-?[0-9]+[.][0-9]+$/)exit 1;print $(NF-1);n++} END{if(n!=21)exit 1}' "$log" >"$mode/freq"
 awk -v m="$mode" -v t="$(cat "$mode/seconds")" '
 $1=="cgsolve" && $2==":" && /WALL/ {
   x=$0;sub(/^.*CPU +/,"",x);sub(/ +WALL.*$/,"",x);gsub(/ /,"",x)
   if(x!~/^([0-9]+h)?([0-9]+m)?[0-9]+([.][0-9]+)?s$/)exit 2
   if(split(x,y,"h")==2){h=y[1];x=y[2]}
   if(split(x,z,"m")==2){mm=z[1];x=z[2]}
   cg=h*3600+mm*60+x;calls=$(NF-1)+0
 }
 END{if(cg<=0||t<=0||calls<=0)exit 2;printf "%s\t%.4f\t%.2f\t%d\t%.4f\n",m,t,cg,calls,1000*cg/calls}' "$log" |tee -a summary.tsv
}
check_pair(){
 bash compare16.sh |tee matrix-check.tsv
 paste v27/freq v30/freq |awk 'BEGIN{print "mode\tv27\tv30\tabs_delta_cm-1"}{d=$1-$2;if(d<0)d=-d;if(d>max)max=d;print NR"\t"$1"\t"$2"\t"d} END{if(NR!=21||max>0.100000001)exit 6}' >pair.tsv
 bash traffic.sh
 awk -F"[ =]+" '/^V30_MIX /{verified=$9;mix=$11} /^V8_STATS /{n=$3}END{if(n<1||mix!=n||verified!=n)exit 6}' v30/ph.out
 awk 'NR==2{a=$2;b=$3}NR==3{printf "V27/V30 PH %.4fx CG %.4fx\n",a/$2,b/$3}' summary.tsv
 echo PASS_BW321_PAIR
}
check_all(){
 paste cpu/freq v27/freq v30/freq |awk 'BEGIN{OFS="\t";print "mode","cpu","v27","v30","cpu_v27_abs","cpu_v30_abs"}
 {d=$1-$2;e=$1-$3;if(d<0)d=-d;if(e<0)e=-e;if(d>mx)mx=d;if(e>my)my=e;print NR,$1,$2,$3,d,e}
 END{print "Max frequency errors vs CPU",mx+0,my+0 >"/dev/stderr";if(NR!=21||mx>0.100000001||my>0.100000001)exit 7}' >frequencies.tsv
 for m in v27 v30;do
   sed "s|\"v27/|\"cpu/|g;s|\"v30/|\"$m/|g;s/if(mx>1e-6)/if(0)/" compare16.sh >"compare-$m.sh"
   grep -Fq "\"cpu/\$path\"" "compare-$m.sh"
   grep -Fq "\"$m/\$path\"" "compare-$m.sh"
   grep -Fq 'if(0)' "compare-$m.sh"
   bash "compare-$m.sh" >"cpu-$m-matrix.tsv"
 done
 awk 'NR==2{a=$2}NR==3{b=$2}NR==4{printf "CPU/V27 %.4fx CPU/V30 %.4fx\n",$2/a,$2/b}' summary.tsv
}
printf 'version\tph_wall_s\tcg_s\tcg_calls\tcg_ms_per_call\n' >summary.tsv
for mode in v27 v30 cpu;do
 bin="$run/$mode.x";limit=1500
 if [[ $mode == cpu ]];then bin="$base/build/bin/ph.x";limit=9600;fi
 echo "Starting $mode $(date)"
 mkdir -p "$mode/tmp"
 cp -a scf/tmp/AgLi3H3.save "$mode/tmp/"
 (cd "$mode";sha256sum --quiet -c ../scf.sha256;timed "$limit" "$bin" ph)
 check_ph "$mode"
 if [[ $mode == v30 ]];then check_pair;fi
done
check_all
cat summary.tsv
echo PASS_BW321_888
