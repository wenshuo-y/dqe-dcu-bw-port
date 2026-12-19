#!/bin/bash -l
set -eo pipefail
part=hx1hdnormal
root="$HOME/DM-QE-DCU"
if [[ $1 != --worker ]]; then
  [[ $HOME == /public/home/acgxsgpyqn ]] || { echo "Check HOME=$HOME"; exit 2; }
  script=$(readlink -f "$0")
  cd "$(dirname "$script")"
  test -s "$root/BW31/V31.sha256"
  test -s "$root/Ag888-BW321-1455648.Dy6ceHew/scf/tmp/AgLi3H3.save/wfc35.dat" || { echo "Missing BW321 SCF"; exit 2; }
  mkdir -p "$root"
  sinfo -p "$part" -o '%P %a %c %G'
  types=$(sinfo -h -p "$part" -o '%G' | tr ',' '\n' | awk -F: 'tolower($1)~/^(gpu|dcu|bw|gpgpu|accelerator)$/ {print ($2~/^[0-9]+(\(|$)/ || NF==2 ? $1 : $1":"$2)}' | sort -u)
  gres=${1:-$types:1}
  [[ $gres =~ ^[[:alnum:]_-]+(:[[:alnum:]_.-]+)?:1$ ]] || { echo "Ambiguous GRES. Send sinfo output or specify bash bw36.sh resource:1"; exit 2; }
  echo "Request $gres; log $root/bw36-<jobid>.log"
  exec sbatch -J BW36 -p "$part" -N1 -n1 -c2 -t 00:30:00 --gres="$gres" -o "$root/bw36-%j.log" "$script" --worker
fi
: "${SLURM_JOB_ID:?Run bash bw36.sh on login node}"
[[ $SLURM_JOB_PARTITION == "$part" ]] || exit 2
prev="$root/Ag888-BW321-1455648.Dy6ceHew"
pkg="$root/BW31"
base="$root/build31-1455120.HUYAFvpL"
ref="$pkg/reference"
run=$(mktemp -d "$root/Ag888-BW36-$SLURM_JOB_ID.XXXXXXXX")
echo "WORK=$run"
cd "$run"
scratch=''
choose_local(){
 local dir kind free dev shared
 shared=$(stat -Lc %d "$run")
 for dir in "${SLURM_TMPDIR:-}" "${TMPDIR:-}" /tmp /dev/shm;do
  [[ $dir == /* && -d $dir && -w $dir && -x $dir ]] || continue
  dir=$(readlink -f "$dir") || continue
  kind=$(stat -f -c %T "$dir") || continue
  dev=$(stat -Lc %d "$dir") || continue
  free=$(df -Pk "$dir" | awk 'END{print $4}') || continue
  echo "candidate=$dir fs=$kind free_KiB=$free device=$dev shared=$shared"
  [[ $dev != "$shared" && $free =~ ^[0-9]+$ ]] || continue
  (( free >= 4194304 )) || continue
  case "$kind" in
    tmpfs)
      budget=${SLURM_MEM_PER_NODE:-0}
      if [[ ${SLURM_MEM_PER_CPU:-} =~ ^[1-9][0-9]*$ ]];then budget=$((SLURM_MEM_PER_CPU * SLURM_CPUS_PER_TASK));fi
      if [[ $budget =~ ^[0-9]+$ ]] && ((budget>0 && budget<6144));then echo "Skipping tmpfs at ${budget} MiB";continue;fi
      awk '/^MemAvailable:/{ok=($2>=4194304)}END{exit !ok}' /proc/meminfo || continue ;;
    xfs|ext2/ext3|btrfs) ;;
    *) continue ;;
  esac
  scratch=$(mktemp -d "$dir/qebw36-$SLURM_JOB_ID.XXXXXXXX") || continue
  echo "LOCAL=$scratch FS=$kind" |tee storage.txt
  df -PT "$run" "$scratch" |tee -a storage.txt
  return 0
 done
 echo 'No eligible local scratch with 4 GiB free. No PH launched.' >&2;return 5
}
clean_local(){
 if [[ -n $scratch && -d $scratch && ! -L $scratch && -O $scratch && ${scratch##*/} == qebw36-"$SLURM_JOB_ID".???????? ]];then
   for tag in off on;do
   if [[ -L $run/"$tag"/tmp && $(readlink "$run/"$tag"/tmp") == "$scratch/$tag" ]];then unlink "$run/"$tag"/tmp";fi
   done
   rm -rf --one-file-system -- "$scratch"
 fi
}
finish(){
 rc=$?
 trap - EXIT TERM INT HUP
 set +e
 clean_local
 echo "$rc" >exit-code.txt
 if ((rc));then tail -n 25 build.log */ph.out scf/pw.out 2>/dev/null;fi
 name=$(basename "$run")
 (cd "$root" && tar czf "$name.tar.gz" --exclude='*.x' --exclude='*.so' --exclude='*.o' --exclude='*.mod' --exclude='*/pseudo' --exclude='*/tmp/*.save' --exclude='*/tmp/_ph0/*.save' --exclude='*.wfc*' --exclude='*.mix*' --exclude='*.recover*' --exclude='*.bar*' --exclude='*.dwf*' "$name") || { echo "Archive failed, keep $run";exit 8; }
 echo "RESULT=$root/$name.tar.gz EXIT=$rc"
 exit "$rc"
}
trap finish EXIT
trap "exit 143" TERM INT HUP
trap 'echo "FAIL line $LINENO: $BASH_COMMAND"' ERR
hostname
choose_local
module purge
module load compiler/gcc/12.2.0 compiler/dtk/26.10 mathlib/openblas/0.3.7
module list
r=${ROCM_PATH:?}
export LD_LIBRARY_PATH="$prev:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
export LC_ALL=C OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 QE_DCU_TEST=0 QE_V6_CHECK=0
unset V12_GROUP
rocminfo >roc.txt
grep -E 'Name:.*gfx936' roc.txt
(cd "$pkg"; sha256sum --quiet -c V31.sha256)
(cd "$base";sha256sum -c - <<'BW31_HASH'
61ef1e5e33073760f6d0da1c267c68e170397054751d75a59258474c5a1daab3  bridge.o
279fb0f6e3b9999634a15ab24c479817a2558dcf3c4ddcb8ab361e55509b2676  libcg27.so
1dfe3f622aa67e15023a38cbf8d054677fe94ec7b964c4834c5efe6804dda5e6  libcg30.so
1595aca80dc169410323d259ff5220e8c6a7fe36b1c3d642e2fac45e7602a3b3  build/bin/pw.x
80a9c9c6772993fa0effc05e9718c995eec64db1c1ae160c919cb0e1b71a344f  build/bin/ph.x
b09e298ac3c834daba0108f5ec5ed17ff7564cd1f99ffd507606b6043b6c8372  build/PHonon/CMakeFiles/qe_phonon_ph_exe.dir/link.txt
BW31_HASH
)
(cd "$base/build/PHonon";sha256sum --quiet -c - <<'STATIC33'
007cb3db5501ef0158bcba6d13c02af9ad02e1481cfb9f80aa34f2b46a8e8649  ../lib/libmbd.a
2611e4f92f7e46b8a3a450cfc9765ac3a201e2dc5568733761d72a7b98dcbd78  ../lib/libqe_device_lapack.a
664c9832390b589fecae95f907e08c99d923e6af85ff1f631eb472eabccb659d  ../lib/libqe_devxlib.a
7e5d846fffd107f1d16f183cb41fb9d5a180da04128a246d4d8b146f4b9b2f2d  ../lib/libqe_dftd3.a
b10cd723f183cacd2ce137a4592df3b01f41e84a4e13f8c44cd4426f8a9f021a  ../lib/libqe_fftx.a
616e12088e8c184eeff5e43a3bf9a66864a4e9d80f6372844c2af541d0c860f2  ../lib/libqe_fftx_c.a
e581d7c5c9743f4bb140861bef3689f9c1d1949457ab7c07b28ae1123ac3337d  ../lib/libqe_kssolver_cg.a
96c7267fb84b5fceb24b5cbe06e3a8858114bec656c3500c3bd1fdf9f4e24778  ../lib/libqe_kssolver_davidson.a
bc06650f7e69982c1d01db74128ebceddc87d5d472021ff3f86f9503c5784787  ../lib/libqe_kssolver_dense.a
058a30e3e47888c3ed7b34eb82e621e36a5fe7e545d495669cbb22c7e44a060f  ../lib/libqe_kssolver_direct.a
d30830b59a61649ca0b0f2923478e6cdb47b5c8c3a588751ae5734fd49e23d49  ../lib/libqe_kssolver_paro.a
ee79532b1957469166cfe115728bc2c9e4bc2353f408bc6e59167c1d0407f940  ../lib/libqe_kssolver_rmmdiis.a
782e3930c680c89d213b3874d5979e4891c3669b875c339289113dcaad5532fe  ../lib/libqe_lax.a
250b33a1a670a6c4a76c22923c198fbb030227c18ea5fea867cbd1723bb0f6d0  ../lib/libqe_libbeef.a
b34418ddc0cd6103f94a2d5819ebc38bf2b17695621a9bfdc1caa8dc8990ac9e  ../lib/libqe_lr_modules.a
28bf6cdfc7deba353a41f32cda1c87ff216195ce968db6755091d23d85093b45  ../lib/libqe_modules.a
c86c2af969b75cef0d83459322cba7be18e16f636a2632229dfe025025388a81  ../lib/libqe_modules_c.a
402d4942ad19388071b4759f0a090ee8014b1ed593171ef4ee0ab560a2a2f1ba  ../lib/libqe_phonon_ph.a
5f450cecbf89aed8abdebe91cc7e9592cfb254fb428292cc1148299b5b2ec750  ../lib/libqe_pw.a
d2296507bd86fea2b077542420e82d0e38e7b0f18cd11d2fdda66bda24ccee06  ../lib/libqe_upflib.a
15cdc487c9f0ef1e390ff5bac4d4826b76efec2a5eb6dce51bbe9aaf21f1f4dd  ../lib/libqe_utilx.a
003d47d387222975c935767db4086107bf58f2c6eb22c6b4b0bc3cee4ca36e6f  ../lib/libqe_utilx_c.a
d05acbffd9c137df7f89aa402fc6a5bcb4499e8254960cc0a5418ed8a79e394f  ../lib/libqe_xclib.a
0049b427f8a3aef157d23d3d1cdcdd6dedce7dceda02fbd384979d2d605ce562  ../lib/libqe_xml.a
aa20a5ba612fd971ae81db18b7da734ee5d4541f58af9568df8be95504cd72d5  CMakeFiles/qe_phonon_ph_exe.dir/PH/phonon.f90.o
STATIC33
)
(cd "$prev";sha256sum --quiet -c - <<'PIN33'
dcd43654e412e34f1956c58c89e539f97a29515cb620ac4720416be186d14a24  scf.sha256
a10b3216f906b210465badafcd2f0857d83d4aea9342f5350b38447ea9886a83  pw.in
857647e1d6766fc119b2867ff62e7e459a36a5fb0648350f53a420f49bb30fd7  ph.in
853818031aa97cae60c0fd70040e92dd9ec9a105f4a43e38709faecc87d54771  v30.link
52ca68665c97f4244f8747209469c6bf061c5d2f10bbbabb4a152267d81a3326  compare16.sh
1dfe3f622aa67e15023a38cbf8d054677fe94ec7b964c4834c5efe6804dda5e6  libcg30.so
c91deb3e236daeb93eeef77505f7562761b07d5e3547b0a5ecdeeb50a68ebe1f  libfft9.so
0e5f4bde8b1371543fd320770ffede75ec6f82638aaf1b464c7b42366150f15c  libsym6.so
68838321f3b7bbb4a65102903778823221836e65483081b0433e4b40fee04921  libproj16.so
b2f6fd64bee567952b690e579c17988e1b227c0e99d6b0ea1f555d11054ce527  wrap6.o
2453ded5d84c20f8a044421fc3836426d45ae49a0fdcc1f9b0a859936bb9e34c  wrap9.o
2608ac6f6e2b9e4cbfa3d7f3902bab0bc5bb91c51164f91ed7a7e69879988572  wrap16.o
262dac1b23750f150a1a1bca0256e52f80bb2cd00da371a8a3a35897cef3a1af  wrap18.o
0a51ce7013a98d03bec61ebdb61423b757cc246c91966156957f6c2bcf4dcbbe  wrap21.o
bdd6023edc4f1bc09037fb87a547073e7cdd3fe615d0ee9067daaa39052a5aaf  bare17.o
729a98d819127b31a5c72320174ad5d59dc7783fe3c8428216063e7ec8ce08b0  nl17.o
1b6b978e6db03276b66a98e763654bc5e3c0c6f52012c787dff1492c71273987  ops11.mod
PIN33
)
cp "$prev"/{pw.in,ph.in,scf.sha256} .
cp -a "$pkg/Ag888/pseudo" .
sha256sum -c "$pkg/Ag888/CASE.sha256"
sed 's|v27/|off/|g;s|v30/|on/|g' "$prev/compare16.sh" >compare36.sh
cp "$0" job.sh
cat >cache33.c <<'C33'
// GNU Fortran, serial, fixed cell/atoms, one q=Gamma per process.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
extern int __wvfct_MOD_npwx, __uspp_MOD_nkb;
extern void __real___uspp_init_MOD_init_us_2(int*,int*,double*,void*,int*);
typedef struct {int n,ld,b,flag,checked; double q[3]; int *ig; void *v;} Slot;
static Slot table[64];
static int count,enabled,calls,hits,checks,misses;
static size_t used;
static double elapsed;
static double now(void){
 struct timespec t;
 if(clock_gettime(CLOCK_MONOTONIC,&t)) abort();
 return t.tv_sec+1e-9*t.tv_nsec;
}
static void report(void){
 fprintf(stderr,"V33_CACHE enabled=%d calls=%d hits=%d misses=%d checks=%d slots=%d bytes=%zu seconds=%.8f\n",
 enabled,calls,hits,misses,checks,count,used,elapsed);
}
void __wrap___uspp_init_MOD_init_us_2(int *np,int *ig,double *q,void *out,int *gpu){
 if(!calls){
  const char *s=getenv("BW33_CACHE");
  if(!s || (strcmp(s,"0") && strcmp(s,"1")))exit(81);
  enabled=(*s=='1');
  if(atexit(report))exit(81);
 }
 ++calls;
 double t=now();
 int n=*np,ld=__wvfct_MOD_npwx,b=__uspp_MOD_nkb;
 if(n<=0||n>ld||ld>16384||b<1||b>128){
  fprintf(stderr,"Unexpected init_us_2 inputs n=%d ld=%d nkb=%d\n",n,ld,b);exit(82);
 }
 size_t bytes=(size_t)ld*b*16,indices=(size_t)n*sizeof(int);
 for(int j=0;j<count;j++){
  Slot *s=&table[j];
  if(s->flag!=(gpu?*gpu:-1)||s->n!=n||s->ld!=ld||s->b!=b||memcmp(s->q,q,sizeof(s->q))||memcmp(s->ig,ig,indices))continue;
  if(s->checked++%64==0){
   __real___uspp_init_MOD_init_us_2(np,ig,q,out,gpu);
   if(memcmp(out,s->v,bytes)){fprintf(stderr,"V33_MISMATCH call=%d slot=%d\n",calls,j);exit(83);}
   ++checks;
  }else{
   memcpy(out,s->v,bytes); ++hits;
  }
  elapsed+=now()-t;return;
 }
 ++misses;
 __real___uspp_init_MOD_init_us_2(np,ig,q,out,gpu);
 if(enabled && count<64 && used+bytes+indices<=512u*1024*1024){
  Slot *s=&table[count++];
  s->flag=gpu?*gpu:-1;s->n=n;s->ld=ld;s->b=b;
  s->v=malloc(bytes);s->ig=malloc(indices);
  if(!s->v||!s->ig)exit(84);
  memcpy(s->v,out,bytes);memcpy(s->ig,ig,indices);memcpy(s->q,q,sizeof(s->q));
  used+=bytes+indices;
 }
 elapsed+=now()-t;
}
C33
cat >io36.c <<'IO36'
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <sys/resource.h>
// GNU Fortran serial QE. Nested buffer and davcio timers are not additive.
typedef struct {long long calls, bytes; double sec;} Stat;
static Stat rows[4][257];
static const char *labels[]={"get","save","read","write"};
static double stamp(void){
 struct timespec t;
 if(clock_gettime(CLOCK_MONOTONIC,&t)) abort();
 return t.tv_sec+1e-9*t.tv_nsec;
}
static void report36(void){
 struct rusage r;
 if(getrusage(RUSAGE_SELF,&r))abort();
 fprintf(stderr,"BW36_RSS_KiB %ld\n",r.ru_maxrss);
 for(int op=0;op<4;op++)for(int u=0;u<=256;u++){
  Stat *s=&rows[op][u];
  if(s->calls)fprintf(stderr,"BW36_IO %s %d %lld %lld %.9f\n",labels[op],u,s->calls,s->bytes,s->sec);
 }
}
static void record36(int op,int u,int n,double t){
 static int ready;
 if(!ready){if(atexit(report36))abort();ready=1;}
 Stat *s=&rows[op][u>=0&&u<256?u:256];
 s->sec+=stamp()-t;s->calls++;s->bytes+=(long long)n*(op<2?16:8);
}
#define PARAMS void *v,int *n,int *u,int *i
extern void __real___buffers_MOD_get_buffer(PARAMS);
extern void __real___buffers_MOD_save_buffer(PARAMS);
extern void __real_davcio_(PARAMS,int *io);
void __wrap___buffers_MOD_get_buffer(PARAMS){
 double t=stamp();__real___buffers_MOD_get_buffer(v,n,u,i);record36(0,*u,*n,t);
}
void __wrap___buffers_MOD_save_buffer(PARAMS){
 double t=stamp();__real___buffers_MOD_save_buffer(v,n,u,i);record36(1,*u,*n,t);
}
void __wrap_davcio_(PARAMS,int *io){
 double t=stamp();__real_davcio_(v,n,u,i,io);record36(*io<0?2:3,*u,*n,t);
}
IO36
gcc -O3 -std=gnu11 -Wall -Wextra -Werror -c io36.c -o io36.o
gcc -O3 -std=gnu11 -Wall -Wextra -Werror -c cache33.c -o cache33.o
cat >loc35.f90 <<'F35'
! BW35: fixed Ag888, one process, Gamma, norm conserving.
subroutine loc35(ld,n,m,x,v,y)
 use ops11, only: product11,dffts,ngk
 use wvfct, only: current_k
 use ieee_arithmetic
 implicit none
 integer ld,n,m
 complex(8) x(ld,m),y(ld,m)
 real(8) v(dffts%nnr)
 complex(8),allocatable :: ref(:,:),z(:,:),vc(:)
 integer,save :: calls=0,seen(35)=0
 character(8),save :: mode
 integer k
 real(8) err,scale
 logical audit
 if(calls==0) call get_environment_variable('BW35_LOC',mode)
 calls=calls+1
 if(mode=='off')then
   call orig35(ld,n,m,x,v,y)
   write(0,'(a,i0)') 'BW35_CPU ',calls
   return
 endif
 if(mode/='on') error stop 'BW35 missing mode'
 k=current_k
 if(k<1.or.k>35)error stop 'BW35 k'
 if(n/=ngk(k).or.m<1.or.m>32.or.ld<n)error stop 'BW35 dimensions'
 audit=(mod(seen(k),16)==0)
 seen(k)=seen(k)+1
 if(audit)then
   allocate(ref(ld,m))
   ref=y
   call orig35(ld,n,m,x,v,ref)
 endif
 call start_clock('vloc_psi')
 allocate(z(ld,m),vc(dffts%nnr))
 vc=v
 call product11(k,k,ld,m,x,vc,z)
 y(1:n,:)=y(1:n,:)+z(1:n,:)
 call stop_clock('vloc_psi')
 if(.not.all(ieee_is_finite(abs(y(:n,:)))))error stop 'BW35 nonfinite output'
 if(audit)then
   if(.not.all(ieee_is_finite(abs(ref(:n,:)))))error stop 'BW35 bad reference'
   err=maxval(abs(y(:n,:)-ref(:n,:)))
   scale=max(1d0,maxval(abs(ref(:n,:))))
   write(0,'(a,i0,1x,es22.12)') 'BW35_CHECK ',k,err/scale
   if(err>1d-10*scale)error stop 'BW35 local potential mismatch'
 endif
 write(0,'(a,i0,1x,i0)') 'BW35_GPU ',calls,k
end subroutine
F35
mods=()
while read -r d;do mods+=("-I$d");done < <(find "$base/build" -name '*.mod' -printf '%h\n' |sort -u)
gfortran -O2 -ffree-line-length-none -I"$prev" "${mods[@]}" -c loc35.f90 -o loc35.o
objcopy --redefine-sym __wrap_vloc_psi_k_acc_=unused_loc12_ "$prev/bare17.o" bare35.o
objcopy --redefine-sym loc35_=__wrap_vloc_psi_k_acc_ --redefine-sym orig35_=__real_vloc_psi_k_acc_ loc35.o wrap35.o

grep -Fq " -o $prev/v30.x " "$prev/v30.link"
sed "s|$prev/bare17.o |$run/bare35.o $run/wrap35.o -Wl,--wrap=vloc_psi_k_acc_ |;s| -o $prev/v30.x | $run/io36.o $run/cache33.o -Wl,--wrap=__buffers_MOD_get_buffer,--wrap=__buffers_MOD_save_buffer,--wrap=davcio_,--wrap=__uspp_init_MOD_init_us_2 -o $run/bw36.x |" "$prev/v30.link" >bw36.link
grep -Fq " -o $run/bw36.x " bw36.link
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/bw36.link") >build.log 2>&1
nm bw36.x | awk '$3=="__wrap___uspp_init_MOD_init_us_2"{ok=1}END{exit !ok}'
nm bw36.x | awk '$3=="__wrap_vloc_psi_k_acc_"{ok=1}END{exit !ok}'
ldd bw36.x >bw36.ldd
if grep 'not found' bw36.ldd;then exit 4;fi
for lib in cg30 sym6 fft9 proj16;do grep -F "$prev/lib$lib.so" bw36.ldd;done
echo PASS_BW36_LINK
timed(){
 start=$(date +%s%N)
 timeout -k 10 "$1" "$2" -in "$3.in" >"$3.out" 2>&1 || { tail -40 "$3.out";exit 3; }
 end=$(date +%s%N)
 awk -v x="$start" -v y="$end" 'BEGIN{printf "%.4f\n",(y-x)/1e9}' >seconds
 grep -Fq 'JOB DONE.' "$3.out"
 if grep -Eiq 'convergence NOT achieved|root not converged|Error in routine|out of memory|DCU_FATAL|fall(ing)? back to CPU' "$3.out";then exit 4;fi
}
check_ph(){
 local mode=$1 log=$1/ph.out
 grep -Fq 'JOB DONE.' "$log"
 test "$(grep -ic 'Convergence has been achieved' "$log")" -eq 7
 grep -Eq 'convergence threshold += +1[.]0E-20' "$log"
 grep -Eq 'number of k points= +35' "$log"
 test -s "$mode/AgLi3H3.dyn"
   for tag in V6 V8 V16;do grep -E "^$tag""_DEVICE BW gfx936" "$log";done
   for tag in V8_CHECK V12_CHECK V16_CHECK V17_CHECK V18_CHECK V8_STATS V9_STATS;do grep -q "$tag " "$log";done
   grep -E '^V15_BATCH .*used_fft=[1-9]' "$log"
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
printf 'mode\tcpu_calls\tgpu_calls\tcross_checks\tresidual_checks\tmax_scaled_error\thpsi_pot_s\n' >potential.tsv
export BW33_CACHE=1
printf 'mode\tph_wall_s\tcg_s\tcg_calls\tcg_ms_per_call\n' >summary.tsv
printf 'mode\tstage_s\tph_s\tfinish_s\ttotal_s\tdavcio_s\twrite_rec_s\tcache_s\n' >io.tsv
printf 'mode\top\tunit\tcalls\tlogical_bytes\twall_s\n' >units.tsv
printf 'mode\tget_save_calls\tget_save_GB\tget_save_s\tdavcio_calls\tdavcio_GB\tdavcio_s\tpeak_RSS_MiB\n' >buffers.tsv
for mode in off on;do
 export BW35_LOC=on
 echo "Starting $mode $(date)"
 mkdir "$mode"
 if [[ $mode == off ]];then
   cp ph.in "$mode/ph.in"
 else
   sed '/^[[:space:]]*&inputph/a\ reduce_io=.true.' ph.in >"$mode/ph.in"
   grep -Fq 'reduce_io=.true.' "$mode/ph.in"
   sed '/reduce_io=/d' "$mode/ph.in" |cmp - ph.in
 fi
 mkdir "$scratch/$mode"
 ln -s "$scratch/$mode" "$mode/tmp"
 begin=$(date +%s%N)
 cp -a "$prev/scf/tmp/AgLi3H3.save" "$mode/tmp/"
 (cd "$mode";sha256sum --quiet -c ../scf.sha256)
 before=$(date +%s%N)
 (cd "$mode";timed 750 "$run/bw36.x" ph)
 test -L "$mode/tmp"
 test "$(readlink "$mode/tmp")" = "$scratch/$mode"
 mkdir -p "$mode/staged/_ph0"
 cp -a "$scratch/$mode/_ph0/AgLi3H3.phsave" "$mode/staged/_ph0/"
 unlink "$mode/tmp"
 mv "$mode/staged" "$mode/tmp"
 end35=$(date +%s%N)
 check_ph "$mode"
 awk -v m="$mode" 'BEGIN{OFS="\t"}$1=="BW36_IO"{print m,$2,$3,$4,$5,$6}' "$mode/ph.out" >>units.tsv
 awk -v m="$mode" '
 $1=="BW36_RSS_KiB"{rss=$2}
 $1=="BW36_IO" && ($2=="get"||$2=="save"){b+=$4;bb+=$5;bt+=$6}
 $1=="BW36_IO" && ($2=="read"||$2=="write"){d+=$4;db+=$5;dt+=$6}
 END{if(rss<=0||b<=0||bb<=0||(m=="off"&&d<=0))exit 40
 printf "%s\t%d\t%.5f\t%.5f\t%d\t%.5f\t%.5f\t%.2f\n",m,b,bb/1e9,bt,d,db/1e9,dt,rss/1024
 }' "$mode/ph.out" |tee -a buffers.tsv
 awk -v mode="$mode" '
 $1=="BW35_CPU"{cpu++}
 $1=="BW35_GPU"{gpu++;keys[$3]=1}
 $1=="BW35_CHECK"{ch++;verified[$2]=1;if($3+0>mx)mx=$3+0}
 $1=="V8_CHECK"{res++}
 $1=="h_psi:pot" && /WALL/ {
   x=$0;sub(/^.*CPU +/,"",x);sub(/ +WALL.*$/,"",x);gsub(/ /,"",x)
   if(x!~/^([0-9]+m)?[0-9]+([.][0-9]+)?s$/)exit 39
   parts=split(x,fields,"m");wall=(parts==2?60*fields[1]:0)+fields[parts];calls=$(NF-1)+0
 }
 END{
 if(res!=278||calls!=res||wall<=0)exit 35
 {
   if(gpu!=calls||cpu||ch<1||mx>1e-10)exit 37
   for(k=1;k<=35;k++)if(!keys[k]||!verified[k])exit 38
 }
 printf "%s\t%d\t%d\t%d\t%d\t%.4e\t%.3f\n",mode,cpu,gpu,ch,res,mx,wall
 }' "$mode/ph.out" |tee -a potential.tsv
 grep -E "^V33_CACHE enabled=1 " "$mode/ph.out"
 awk -v m="$mode" -v a="$begin" -v b="$before" -v c="$end35" -v ph="$(cat "$mode/seconds")" '
 $1=="davcio" || $1=="write_rec" {
  x=$0;sub(/^.*CPU +/,"",x);sub(/ +WALL.*$/,"",x);gsub(/ /,"",x)
  if(x!~/^([0-9]+m)?[0-9]+([.][0-9]+)?s$/)exit 2
  n=split(x,z,"m");t[$1]=(n==2?60*z[1]:0)+z[n]
 }
 /^V33_CACHE /{
  ncache++;split($0,y,/[ =]+/);cache=y[17]
  if(y[3]!=1||y[7]<1||y[11]<1||y[5]!=y[7]+y[9]+y[11])bad=1
 }
 END{
  if(ncache!=1||bad||cache<=0||(m=="off" && t["davcio"]<=0)||!("write_rec" in t)||c<=a)exit 5
  printf "%s\t%.4f\t%.4f\t%.4f\t%.4f\t%s\t%.2f\t%.4f\n",m,(b-a)/1e9,ph,(c-b)/1e9-ph,(c-a)/1e9,(("davcio" in t)?t["davcio"]:"NA"),t["write_rec"],cache
 }' "$mode/ph.out" |tee -a io.tsv
 awk -F'[ =]+' '
 /^V30_MIX /{mix++;sp=$3;ck=$5;corr=$7;v=$9;m=$11}
 /^V8_STATS /{stats++;n=$3;ops=$5}
 /^V30_RESIDUAL /{res++;if($3!~/^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$/||$3+0>=1||$5!=0||$7!="1e-5")bad=1}
 END{if(bad||mix!=1||res!=1||stats!=1||n<=0||m!=n||v!=n||ck!=corr+n||sp<=0||ops!=sp+ck+n)exit 6}' "$mode/ph.out"
done
 paste off/freq on/freq |awk 'BEGIN{print "mode\toff\ton\tabs_delta_cm-1"}{d=$1-$2;if(d<0)d=-d;if(d>max)max=d;print NR"\t"$1"\t"$2"\t"d}END{print "Max delta",max+0 >"/dev/stderr";if(NR!=21||max>0.100000001)exit 6}' >pair.tsv
 bash compare36.sh |tee matrix-check.tsv
awk 'NR==2{p=$3;t=$5}NR==3{printf "PH saved %.4fs speedup %.4fx, staged saved %.4fs speedup %.4fx\n",p-$3,p/$3,t-$5,t/$5}' io.tsv
awk 'NR==2{a=$5;d=$7}NR==3{printf "davcio calls %d -> %d, saved %.4fs\n",a,$5,d-$7;if($5>=a)print "NOTICE: no reduction in davcio calls"}' buffers.tsv
echo PASS_BW36_888
