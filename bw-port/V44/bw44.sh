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
  [[ $gres =~ ^[[:alnum:]_-]+(:[[:alnum:]_.-]+)?:1$ ]] || { echo "Ambiguous GRES. Send sinfo output or specify bash bw44.sh resource:1"; exit 2; }
  echo "Request $gres; log $root/bw44-<jobid>.log"
  exec sbatch -J BW44 -p "$part" -N1 -n1 -c2 -t 00:30:00 --gres="$gres" -o "$root/bw44-%j.log" "$script" --worker
fi
: "${SLURM_JOB_ID:?Run bash bw44.sh on login node}"
[[ $SLURM_JOB_PARTITION == "$part" ]] || exit 2
prev="$root/Ag888-BW321-1455648.Dy6ceHew"
pkg="$root/BW31"
base="$root/build31-1455120.HUYAFvpL"
ref="$pkg/reference"
run=$(mktemp -d "$root/Ag888-BW44-$SLURM_JOB_ID.XXXXXXXX")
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
  scratch=$(mktemp -d "$dir/qebw44-$SLURM_JOB_ID.XXXXXXXX") || continue
  echo "LOCAL=$scratch FS=$kind" |tee storage.txt
  df -PT "$run" "$scratch" |tee -a storage.txt
  return 0
 done
 echo 'No eligible local scratch with 4 GiB free. No PH launched.' >&2;return 5
}
clean_local(){
 if [[ -n $scratch && -d $scratch && ! -L $scratch && -O $scratch && ${scratch##*/} == qebw44-"$SLURM_JOB_ID".???????? ]];then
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
export LD_LIBRARY_PATH="$run:$prev:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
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
sed 's|v27/|off/|g;s|v30/|on/|g' "$prev/compare16.sh" >compare37.sh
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
 fprintf(stderr,"BW37_RSS_KiB %ld\n",r.ru_maxrss);
 for(int op=0;op<4;op++)for(int u=0;u<=256;u++){
  Stat *s=&rows[op][u];
  if(s->calls)fprintf(stderr,"BW37_IO %s %d %lld %lld %.9f\n",labels[op],u,s->calls,s->bytes,s->sec);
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
cat >dv37.cpp <<'DV37CPP'
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <cstdint>

#ifdef MOCK
#include <vector>
#define DEV_ALLOC_OK 1
#else
#include <hip/hip_runtime.h>
#if __has_include(<hipfft/hipfft.h>)
#include <hipfft/hipfft.h>
#else
#include <hipfft.h>
#endif
#define OK(expr) do{int bw44_rc=int(expr);if(bw44_rc){fprintf(stderr,"BW37_FATAL %s rc=%d\n",#expr,bw44_rc);std::exit(73);}}while(0)
#endif

#ifdef MOCK
struct Z { double x,y; };
#else
using Z=hipfftDoubleComplex;
#endif
static_assert(sizeof(Z)==16,"BW37 requires 16-byte complex values");

template<class T> static void reserve_dev(T*&p,size_t&cap,size_t need){
 if(need<=cap)return;
#ifdef MOCK
 T*q=static_cast<T*>(std::realloc(p,need*sizeof(T)));
 if(!q){fprintf(stderr,"BW37_OOM bytes=%zu\n",need*sizeof(T));std::exit(73);}
 p=q;
#else
 if(p)OK(hipFree(p));
 OK(hipMalloc(reinterpret_cast<void**>(&p),need*sizeof(T)));
#endif
 cap=need;
}
template<class T> static void put_dev(T*dst,const T*src,size_t count){
 if(!count)return;
#ifdef MOCK
 std::memcpy(dst,src,count*sizeof(T));
#else
 OK(hipMemcpy(dst,src,count*sizeof(T),hipMemcpyHostToDevice));
#endif
}
static void get_dev(void*dst,const void*src,size_t bytes){
 if(!bytes)return;
#ifdef MOCK
 std::memcpy(dst,src,bytes);
#else
 OK(hipMemcpy(dst,src,bytes,hipMemcpyDeviceToHost));
#endif
}
static void copy_dev(void*dst,const void*src,size_t bytes){
 if(!bytes)return;
#ifdef MOCK
 std::memcpy(dst,src,bytes);
#else
 OK(hipMemcpy(dst,src,bytes,hipMemcpyDeviceToDevice));
#endif
}
static void zero_dev(void*dst,size_t bytes){
 if(!bytes)return;
#ifdef MOCK
 std::memset(dst,0,bytes);
#else
 OK(hipMemset(dst,0,bytes));
#endif
}

#ifdef MOCK
#define GLOBAL
#define DEVICE_FN static
#else
#define GLOBAL __global__
#define DEVICE_FN
#endif

// Prepare tot = drho + core, the local XC term, and the first FFT input.
GLOBAL DEVICE_FN void prep37(int p,int nnr,int have_core,const Z*a,const Z*core,
                              const double*dmu,Z*tot,Z*aux,Z*w){
#ifdef MOCK
 for(int ip=0;ip<p;ip++)for(int ir=0;ir<nnr;ir++){
#else
 int ip=blockIdx.y,ir=blockIdx.x*blockDim.x+threadIdx.x;
 if(ip>=p||ir>=nnr)return;
 {
#endif
  int o=ip*nnr+ir;
  double re=a[o].x,im=a[o].y;
  if(have_core){re+=core[o].x;im+=core[o].y;}
  tot[o]=Z{re,im};w[o]=Z{re,im};
  double mu=dmu[ir];
  aux[o]=Z{mu*re,mu*im};
 }
}

// Multiply the reciprocal density by i q and the 1/N scaling used by QE.
GLOBAL DEVICE_FN void gradg37(int p,int nnr,int ngm,const int*nlp,
                               const double*qg,double factor,
                               const Z*totg,Z*gq){
#ifdef MOCK
 for(int ip=0;ip<p;ip++)for(int ig=0;ig<ngm;ig++){
#else
 int ip=blockIdx.y,ig=blockIdx.x*blockDim.x+threadIdx.x;
 if(ip>=p||ig>=ngm)return;
 {
#endif
  int idx=nlp[ig]-1;
  Z z=totg[ip*nnr+idx];
  for(int c=0;c<3;c++){
   double q=qg[ig*3+c]*factor;
   gq[(ip*3+c)*nnr+idx]=Z{-q*z.y,q*z.x};
  }
 }
}

// Local GGA linear response. grho is packed as [ir*3 + component].
GLOBAL DEVICE_FN void localgga37(int p,int nnr,const double*rho1,
                                  const double*grho,const double*vrr,
                                  const double*vsr,const double*vss,
                                  const double*vs,const Z*tot,Z*aux,Z*gq){
#ifdef MOCK
 for(int ip=0;ip<p;ip++)for(int ir=0;ir<nnr;ir++){
#else
 int ip=blockIdx.y,ir=blockIdx.x*blockDim.x+threadIdx.x;
 if(ip>=p||ir>=nnr)return;
 {
#endif
  const double epsr=1.0e-6,epsg=1.0e-10;
  double g0=grho[3*ir],g1=grho[3*ir+1],g2=grho[3*ir+2];
  double grho2=g0*g0+g1*g1+g2*g2;
  int o=ip*nnr+ir;
  Z a=aux[o];
  Z d0=gq[(ip*3)*nnr+ir],d1=gq[(ip*3+1)*nnr+ir],d2=gq[(ip*3+2)*nnr+ir];
  if((rho1[ir]>epsr || rho1[ir]<-epsr) && grho2>epsg){
   double s1x=g0*d0.x+g1*d1.x+g2*d2.x;
   double s1y=g0*d0.y+g1*d1.y+g2*d2.y;
   Z t=tot[o];
   aux[o]=Z{a.x+vrr[ir]*t.x+vsr[ir]*s1x,
             a.y+vrr[ir]*t.y+vsr[ir]*s1y};
   double tx=vsr[ir]*t.x+vss[ir]*s1x;
   double ty=vsr[ir]*t.y+vss[ir]*s1y;
   gq[(ip*3)*nnr+ir]=Z{tx*g0+vs[ir]*d0.x,ty*g0+vs[ir]*d0.y};
   gq[(ip*3+1)*nnr+ir]=Z{tx*g1+vs[ir]*d1.x,ty*g1+vs[ir]*d1.y};
   gq[(ip*3+2)*nnr+ir]=Z{tx*g2+vs[ir]*d2.x,ty*g2+vs[ir]*d2.y};
  }else{
   aux[o]=a;
   gq[(ip*3)*nnr+ir]=Z{0.,0.};
   gq[(ip*3+1)*nnr+ir]=Z{0.,0.};
   gq[(ip*3+2)*nnr+ir]=Z{0.,0.};
  }
 }
}

// Reciprocal divergence of the GGA gradient vector.
GLOBAL DEVICE_FN void divg37(int p,int nnr,int ngm,const int*nlp,
                              const double*qg,double factor,
                              const Z*gqg,Z*w){
#ifdef MOCK
 for(int ip=0;ip<p;ip++)for(int ig=0;ig<ngm;ig++){
#else
 int ip=blockIdx.y,ig=blockIdx.x*blockDim.x+threadIdx.x;
 if(ip>=p||ig>=ngm)return;
 {
#endif
  int idx=nlp[ig]-1;
  double re=0.,im=0.;
  for(int c=0;c<3;c++){
   double q=qg[ig*3+c];
   Z z=gqg[(ip*3+c)*nnr+idx];
   re+=q*z.x;im+=q*z.y;
  }
  w[ip*nnr+idx]=Z{-factor*im,factor*re};
 }
}

GLOBAL DEVICE_FN void sub37(int count,const Z*w,Z*aux){
#ifdef MOCK
 for(int i=0;i<count;i++){
#else
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=count)return;
 {
#endif
  aux[i].x-=w[i].x;aux[i].y-=w[i].y;
 }
}

// Convert both real-space fields to reciprocal values with 1/N scaling and
// add the Hartree kernel to the XC field before the final inverse transform.
GLOBAL DEVICE_FN void hartreeg37(int p,int nnr,int ngm,const int*nlp,
                                  const double*hfac,double scal,
                                  const Z*drhog,Z*aux,Z*auxg){
#ifdef MOCK
 for(int ip=0;ip<p;ip++)for(int ig=0;ig<ngm;ig++){
#else
 int ip=blockIdx.y,ig=blockIdx.x*blockDim.x+threadIdx.x;
 if(ip>=p||ig>=ngm)return;
 {
#endif
  int idx=nlp[ig]-1;
  double f=hfac[ig]*scal;
  int o=ip*nnr+idx;
  auxg[o].x+=f*drhog[o].x;
  auxg[o].y+=f*drhog[o].y;
 }
}

GLOBAL DEVICE_FN void scale37(int count,double f,Z*aux){
#ifdef MOCK
 for(int i=0;i<count;i++){
#else
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=count)return;
 {
#endif
  aux[i].x*=f;aux[i].y*=f;
 }
}

#ifdef MOCK
static void mock_fft3(Z*data,int batch,int n,int sign){
 const double pi=3.141592653589793238462643383279502884;
 const int nnr=n*n*n;
 std::vector<Z> src(nnr);
 for(int b=0;b<batch;b++){
  std::memcpy(src.data(),data+b*nnr,nnr*sizeof(Z));
  for(int kz=0;kz<n;kz++)for(int ky=0;ky<n;ky++)for(int kx=0;kx<n;kx++){
   double re=0.,im=0.;
   for(int z=0;z<n;z++)for(int y=0;y<n;y++)for(int x=0;x<n;x++){
    double ang=sign*2.0*pi*(double(kx*x+ky*y+kz*z)/n);
    double c=std::cos(ang),s=std::sin(ang);
    const Z v=src[x+n*(y+n*z)];
    re+=v.x*c-v.y*s;im+=v.x*s+v.y*c;
   }
   data[b*nnr+kx+n*(ky+n*kz)]=Z{re,im};
  }
 }
}
#endif

struct Stats37{
 long long calls=0,ffts=0;
 double seconds=0.0;
};
static Stats37 stats37;
static void report37(){
 fprintf(stderr,"BW37_DV calls=%lld ffts=%lld seconds=%.6f\n",
         stats37.calls,stats37.ffts,stats37.seconds);
}

struct Work37{
 int nr=0,nnr=0,ngm=0,p=0;
 Z *a=nullptr,*core=nullptr,*tot=nullptr,*aux=nullptr,*w=nullptr,*gq=nullptr;
 double *dmu=nullptr,*grho=nullptr,*vrr=nullptr,*vsr=nullptr,*vss=nullptr,
        *vs=nullptr,*rho1=nullptr,*qg=nullptr,*hfac=nullptr;
 int *nlp=nullptr;
#ifndef MOCK
 hipfftHandle plan1=nullptr,plan2=nullptr;
#endif
};
static Work37 work37;

static void free_work37(){
#ifndef MOCK
 if(work37.plan1)OK(hipfftDestroy(work37.plan1));
 if(work37.plan2)OK(hipfftDestroy(work37.plan2));
 if(work37.a)OK(hipFree(work37.a));
 if(work37.core)OK(hipFree(work37.core));
 if(work37.tot)OK(hipFree(work37.tot));
 if(work37.aux)OK(hipFree(work37.aux));
 if(work37.w)OK(hipFree(work37.w));
 if(work37.gq)OK(hipFree(work37.gq));
 if(work37.dmu)OK(hipFree(work37.dmu));
 if(work37.grho)OK(hipFree(work37.grho));
 if(work37.vrr)OK(hipFree(work37.vrr));
 if(work37.vsr)OK(hipFree(work37.vsr));
 if(work37.vss)OK(hipFree(work37.vss));
 if(work37.vs)OK(hipFree(work37.vs));
 if(work37.rho1)OK(hipFree(work37.rho1));
 if(work37.qg)OK(hipFree(work37.qg));
 if(work37.hfac)OK(hipFree(work37.hfac));
 if(work37.nlp)OK(hipFree(work37.nlp));
#endif
 work37=Work37{};
}

extern "C" int dv37_run(int p,int nr,int ngm,int have_core,double tpiba,
                        const Z*drho,Z*dv,const Z*drhoc,
                        const double*dmu,const double*grho,
                        const double*vrr,const double*vsr,
                        const double*vss,const double*vs,
                        const double*rho1,const double*qg,
                        const double*hfac,const int*nlp){
 using Clock=std::chrono::steady_clock;
 auto start=Clock::now();
#ifdef MOCK
 if(p<1||p>16||nr<2||nr>8||ngm<1||ngm>nr*nr*nr||have_core<0||have_core>1)
#else
 if(p<1||p>16||nr!=48||ngm<1||ngm>nr*nr*nr||have_core<0||have_core>1)
#endif
  return 81;
 if(!std::isfinite(tpiba)||!(tpiba>0.0))return 82;
 const int nnr=nr*nr*nr;
 if(!stats37.calls)std::atexit(report37);
 if(work37.nr && (work37.nr!=nr||work37.ngm!=ngm||work37.p!=p)){
  free_work37();
 }
 if(!work37.nr){
  size_t cap=0,field=(size_t)p*nnr;
  work37.nr=nr;work37.nnr=nnr;work37.ngm=ngm;work37.p=p;
  reserve_dev(work37.dmu,cap,(size_t)nnr);cap=0;
  reserve_dev(work37.grho,cap,(size_t)3*nnr);cap=0;
  reserve_dev(work37.vrr,cap,(size_t)nnr);cap=0;
  reserve_dev(work37.vsr,cap,(size_t)nnr);cap=0;
  reserve_dev(work37.vss,cap,(size_t)nnr);cap=0;
  reserve_dev(work37.vs,cap,(size_t)nnr);cap=0;
  reserve_dev(work37.rho1,cap,(size_t)nnr);cap=0;
  reserve_dev(work37.qg,cap,(size_t)3*ngm);cap=0;
  reserve_dev(work37.hfac,cap,(size_t)ngm);cap=0;
  reserve_dev(work37.nlp,cap,(size_t)ngm);cap=0;
  reserve_dev(work37.a,cap,field);cap=0;
  reserve_dev(work37.core,cap,field);cap=0;
  reserve_dev(work37.tot,cap,field);cap=0;
  reserve_dev(work37.aux,cap,field);cap=0;
  reserve_dev(work37.w,cap,field);cap=0;
  reserve_dev(work37.gq,cap,(size_t)3*field);
#ifndef MOCK
  int dim[3]={nr,nr,nr};
  OK(hipfftPlanMany(&work37.plan1,3,dim,dim,1,nnr,dim,1,nnr,HIPFFT_Z2Z,p));
  OK(hipfftPlanMany(&work37.plan2,3,dim,dim,1,nnr,dim,1,nnr,HIPFFT_Z2Z,3*p));
#endif
 }
 size_t field=(size_t)p*nnr;
 put_dev(work37.a,drho,field);
 if(have_core)put_dev(work37.core,drhoc,field);
 put_dev(work37.dmu,dmu,(size_t)nnr);
 put_dev(work37.grho,grho,(size_t)3*nnr);
 put_dev(work37.vrr,vrr,(size_t)nnr);
 put_dev(work37.vsr,vsr,(size_t)nnr);
 put_dev(work37.vss,vss,(size_t)nnr);
 put_dev(work37.vs,vs,(size_t)nnr);
 put_dev(work37.rho1,rho1,(size_t)nnr);
 put_dev(work37.qg,qg,(size_t)3*ngm);
 put_dev(work37.hfac,hfac,(size_t)ngm);
 put_dev(work37.nlp,nlp,(size_t)ngm);

#ifdef MOCK
 prep37(p,nnr,have_core,work37.a,work37.core,work37.dmu,
        work37.tot,work37.aux,work37.w);
#else
 prep37<<<dim3((nnr+255)/256,p),256>>>(p,nnr,have_core,work37.a,work37.core,
        work37.dmu,work37.tot,work37.aux,work37.w);
 OK(hipGetLastError());
#endif
#ifdef MOCK
 mock_fft3(work37.w,p,nr,-1);
#else
 OK(hipfftExecZ2Z(work37.plan1,work37.w,work37.w,HIPFFT_FORWARD));
#endif
 stats37.ffts++;
 zero_dev(work37.gq,(size_t)3*field*sizeof(Z));
 const double scal=1.0/(double)nnr;
 const double grad=tpiba*scal;
#ifdef MOCK
 gradg37(p,nnr,ngm,nlp,qg,grad,work37.w,work37.gq);
 mock_fft3(work37.gq,3*p,nr,+1);
#else
 gradg37<<<dim3((ngm+255)/256,p),256>>>(p,nnr,ngm,work37.nlp,work37.qg,
         grad,work37.w,work37.gq);
 OK(hipGetLastError());
 OK(hipfftExecZ2Z(work37.plan2,work37.gq,work37.gq,HIPFFT_BACKWARD));
#endif
 stats37.ffts++;
#ifdef MOCK
 localgga37(p,nnr,rho1,grho,vrr,vsr,vss,vs,work37.tot,work37.aux,work37.gq);
 mock_fft3(work37.gq,3*p,nr,-1);
#else
 localgga37<<<dim3((nnr+255)/256,p),256>>>(p,nnr,work37.rho1,work37.grho,
         work37.vrr,work37.vsr,work37.vss,work37.vs,work37.tot,work37.aux,work37.gq);
 OK(hipGetLastError());
 OK(hipfftExecZ2Z(work37.plan2,work37.gq,work37.gq,HIPFFT_FORWARD));
#endif
 stats37.ffts++;
 zero_dev(work37.w,field*sizeof(Z));
#ifdef MOCK
 divg37(p,nnr,ngm,nlp,qg,grad,work37.gq,work37.w);
 mock_fft3(work37.w,p,nr,+1);
#else
 divg37<<<dim3((ngm+255)/256,p),256>>>(p,nnr,ngm,work37.nlp,work37.qg,
         grad,work37.gq,work37.w);
 OK(hipGetLastError());
 OK(hipfftExecZ2Z(work37.plan1,work37.w,work37.w,HIPFFT_BACKWARD));
#endif
 stats37.ffts++;
#ifdef MOCK
 sub37((int)field,work37.w,work37.aux);
#else
 sub37<<<((int)field+255)/256,256>>>((int)field,work37.w,work37.aux);
 OK(hipGetLastError());
#endif
 copy_dev(work37.w,work37.a,field*sizeof(Z));
#ifdef MOCK
 mock_fft3(work37.w,p,nr,-1);
 mock_fft3(work37.aux,p,nr,-1);
#else
 OK(hipfftExecZ2Z(work37.plan1,work37.w,work37.w,HIPFFT_FORWARD));
 OK(hipfftExecZ2Z(work37.plan1,work37.aux,work37.aux,HIPFFT_FORWARD));
#endif
 stats37.ffts+=2;
#ifdef MOCK
 scale37((int)field,scal,work37.aux);
 hartreeg37(p,nnr,ngm,nlp,hfac,scal,work37.w,work37.aux,work37.aux);
 mock_fft3(work37.aux,p,nr,+1);
#else
 scale37<<<((int)field+255)/256,256>>>((int)field,scal,work37.aux);
 OK(hipGetLastError());
 hartreeg37<<<dim3((ngm+255)/256,p),256>>>(p,nnr,ngm,work37.nlp,work37.hfac,
         scal,work37.w,work37.aux,work37.aux);
 OK(hipGetLastError());
 OK(hipfftExecZ2Z(work37.plan1,work37.aux,work37.aux,HIPFFT_BACKWARD));
#endif
 stats37.ffts++;
 get_dev(dv,work37.aux,field*sizeof(Z));
 stats37.calls++;
 stats37.seconds+=std::chrono::duration<double>(Clock::now()-start).count();
 return 0;
}
__global__ void normalize38(Z*data,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){data[i].x/=n;data[i].y/=n;}
}
struct Stats38{
 int fw=0,bw=0;
 ~Stats38(){fprintf(stderr,"FFT38_COUNTS %d %d\n",fw,bw);}
};
static Stats38 s38;
extern "C" void hip38_(Z*host,int*x,int*y,int*z,int*sign){
 static hipfftHandle plan=nullptr;
 static Z *d=nullptr;
 static int xx=0,yy=0,zz=0;
 int n=*x**y**z;
 if(!plan){
   xx=*x;yy=*y;zz=*z;
   OK(hipMalloc((void**)&d,n*sizeof(Z)));
   int dim[]={zz,yy,xx};
   OK(hipfftPlanMany(&plan,3,dim,dim,1,n,dim,1,n,HIPFFT_Z2Z,1));
 }
 if(xx!=*x||yy!=*y||zz!=*z)std::exit(74);
 OK(hipMemcpy(d,host,n*sizeof(Z),hipMemcpyHostToDevice));
 OK(hipfftExecZ2Z(plan,d,d,*sign==-1?HIPFFT_FORWARD:HIPFFT_BACKWARD));
 if(*sign==-1){ normalize38<<<(n+255)/256,256>>>(d,n);OK(hipGetLastError());s38.fw++;}else s38.bw++;
 OK(hipMemcpy(host,d,n*sizeof(Z),hipMemcpyDeviceToHost));
}

DV37CPP
cat >dv37.f90 <<'DV37F90'
! BW37: DCU implementation of the dense-grid response potential used by
! single-spin GGA phonon calculations. Unsupported layouts return done=false
! and leave QE's existing CPU path in control.
subroutine dv37(npert,drho,dv,done,drhoc,xc_only)
  use kinds,            only : DP
  use iso_c_binding,    only : c_int,c_double,c_double_complex
  use ieee_arithmetic,  only : ieee_is_finite
  use fft_base,         only : dfftp
  use constants,        only : e2,fpi
  use cell_base,        only : tpiba,tpiba2
  use gvect,            only : ngm,g
  use noncollin_module, only : nspin_lsda,nspin_mag,noncolin
  use funct,            only : dft_is_nonlocc
  use xc_lib,           only : xclib_dft_is
  use control_flags,    only : gamma_only
  use martyna_tuckerman,only : do_comp_mt
  use Coul_cut_2D,      only : do_cutoff_2D
  use control_lr,       only : lrpa,lnolr
  use qpoint,           only : xq
  use scf,              only : rho,rho_core
  use uspp,             only : nlcc_any
  use gc_lr,            only : grho,dvxc_rr,dvxc_sr,dvxc_ss,dvxc_s
  use eqv,              only : dmuxc
  use dv_of_drho_lr,    only : dv_of_drho
  implicit none
  integer, intent(in) :: npert
  complex(DP), intent(in) :: drho(dfftp%nnr,nspin_mag,npert)
  complex(DP), intent(inout) :: dv(dfftp%nnr,nspin_mag,npert)
  logical, intent(out) :: done
  complex(DP), intent(in), optional :: drhoc(dfftp%nnr,npert)
  logical, intent(in), optional :: xc_only

  interface
    function dv37_run(p,nr,ng,core_flag,tpiba_c,drho_c,dv_c,core_c, &
                      dmu_c,grho_c,vrr_c,vsr_c,vss_c,vs_c,rho1_c, &
                      qg_c,hfac_c,nlp_c) result(rc) bind(C,name='dv37_run')
      import :: c_int,c_double,c_double_complex
      integer(c_int), value :: p,nr,ng,core_flag
      real(c_double), value :: tpiba_c
      complex(c_double_complex), intent(in) :: drho_c(*)
      complex(c_double_complex), intent(out) :: dv_c(*)
      complex(c_double_complex), intent(in) :: core_c(*)
      real(c_double), intent(in) :: dmu_c(*),grho_c(*),vrr_c(*),vsr_c(*)
      real(c_double), intent(in) :: vss_c(*),vs_c(*),rho1_c(*),qg_c(*),hfac_c(*)
      integer(c_int), intent(in) :: nlp_c(*)
      integer(c_int) :: rc
    end function dv37_run
  end interface

  character(16) :: mode
  integer :: ig,nnr,rc,calls=0
  complex(8) :: zero_core(1)
  complex(8), allocatable :: ref_grid(:,:,:)
  real(8) :: qg2,g2,scale,errabs,refmax
  real(8), allocatable :: qg(:,:),hfac(:),rho1(:)
  integer(c_int), allocatable :: nlp(:)
  logical :: verify

  done=.false.
  call get_environment_variable('BW37_DV',mode)
  if(trim(mode)/='on') return
  if(present(xc_only)) return
  if(noncolin) return
  if(lrpa .or. gamma_only .or. do_comp_mt .or. do_cutoff_2D) return
  if(dft_is_nonlocc()) return
  if(nspin_mag/=1 .or. nspin_lsda/=1) return
  if(.not.xclib_dft_is('gradient')) return
  if(npert<1 .or. npert>16) return
  nnr=dfftp%nnr
  if(nnr/=110592 .or. dfftp%nr1/=48 .or. dfftp%nr2/=48 .or. dfftp%nr3/=48) return
  if(dfftp%nr1x/=48 .or. dfftp%nr2x/=48 .or. dfftp%nr3x/=48) return
  if(ngm<1 .or. ngm>nnr) return

  allocate(qg(3,ngm),hfac(ngm),rho1(nnr),nlp(ngm))
  rho1(:)=rho%of_r(1:nnr,1)
  if(nlcc_any) rho1(:)=rho1(:)+rho_core(1:nnr)
  do ig=1,ngm
    qg(:,ig)=xq(:)+g(:,ig)
    qg2=qg(1,ig)**2+qg(2,ig)**2+qg(3,ig)**2
    g2=g(1,ig)**2+g(2,ig)**2+g(3,ig)**2
    hfac(ig)=0d0
    if(qg2>1d-8) then
      hfac(ig)=e2*fpi/(tpiba2*qg2)
      if(lnolr .and. .not.(g2>1d-8)) hfac(ig)=0d0
    endif
  enddo
  nlp(:)=dfftp%nl(1:ngm)

  call start_clock('dv_of_drho')
  if(present(drhoc)) then
    rc=dv37_run(int(npert,c_int),48,int(ngm,c_int),1,tpiba,drho,dv,drhoc, &
                dmuxc(1,1,1),grho(1,1,1),dvxc_rr(1,1,1),dvxc_sr(1,1,1), &
                dvxc_ss(1,1,1),dvxc_s(1,1,1),rho1,qg,hfac,nlp)
  else
    rc=dv37_run(int(npert,c_int),48,int(ngm,c_int),0,tpiba,drho,dv,zero_core, &
                dmuxc(1,1,1),grho(1,1,1),dvxc_rr(1,1,1),dvxc_sr(1,1,1), &
                dvxc_ss(1,1,1),dvxc_s(1,1,1),rho1,qg,hfac,nlp)
  endif
  if(rc/=0) then
    write(0,'(a,i0)') 'BW37_DEVICE_ERROR rc=',rc
    error stop 'BW37 device call failed'
  endif
  done=.true.
  call stop_clock('dv_of_drho')

  calls=calls+1
  verify=(calls==1 .or. mod(calls,32)==0)
  if(verify) then
    allocate(ref_grid(nnr,1,npert))
    do ig=1,npert
      ref_grid(:,1,ig)=drho(:,1,ig)
      if(present(drhoc)) then
        call dv_of_drho(ref_grid(:,1,ig),drhoc=drhoc(:,ig))
      else
        call dv_of_drho(ref_grid(:,1,ig))
      endif
    enddo
    scale=max(1d0,maxval(abs(ref_grid)))
    errabs=maxval(abs(dv-ref_grid))
    refmax=errabs/scale
    write(0,'(a,2(1x,i0),4(1x,es24.16))') 'BW37_DV_CHECK',calls,npert, &
          errabs,refmax,maxval(abs(ref_grid)),maxval(abs(dv))
    if(.not.ieee_is_finite(errabs) .or. .not.ieee_is_finite(refmax) .or. &
       refmax>1d-9) error stop 'BW37 device/CPU mismatch'
    deallocate(ref_grid)
  endif
end subroutine dv37
DV37F90
cat >smooth38.f90 <<'F38'
subroutine smooth38(kind,f,d,h,sign)
 use fft_types,only: fft_type_descriptor
 use ieee_arithmetic
 implicit none
 character(*) kind
 complex(8) f(:)
 type(fft_type_descriptor) d
 integer,optional::h
 integer sign
 integer,save::counts(-1:1)=0
 character(8),save::mode=''
 integer n,m
 logical sample
 complex(8),allocatable::ref(:)
 real(8) err
 interface
 subroutine oldfw38(k,a,g,b)
 use fft_types
 character(*) k
 complex(8) a(:)
 type(fft_type_descriptor) g
 integer,optional::b
 end subroutine
 subroutine oldinv38(k,a,g,b)
 use fft_types
 character(*) k
 complex(8) a(:)
 type(fft_type_descriptor) g
 integer,optional::b
 end subroutine
 end interface
 m=1
 if(present(h))m=h
 n=d%nr1*d%nr2*d%nr3
 if(kind=='Rho'.and.d%rho_clock_label=='ffts'.and.m==1.and..not.d%lpara.and.d%nr1x==d%nr1.and.d%nr2x==d%nr2.and.d%nr3x==d%nr3.and.size(f)>=n)then
   if(mode=='')call get_environment_variable('BW38_FFT',mode)
   counts(sign)=counts(sign)+1
   if(mode=='on')then
     sample=mod(counts(sign)-1,256)==0
     if(sample)then
       allocate(ref(n))
       ref=f(:n)
     endif
     call start_clock('ffts')
     call hip38(f(1:n),d%nr1,d%nr2,d%nr3,sign)
     call stop_clock('ffts')
     if(sample)then
       if(sign==-1)then
         call oldfw38(kind,ref,d,h)
       else
         call oldinv38(kind,ref,d,h)
       endif
       if(.not.all(ieee_is_finite(abs(f(:n)-ref))))error stop 'nonfinite fft'
       err=maxval(abs(f(:n)-ref))/max(1d-20,maxval(abs(ref)))
       write(0,*) 'FFT38_CHECK',sign,counts(sign),err
       if(err>1d-10)error stop 'fft mismatch'
     endif
     return
   endif
 endif
 if(sign==-1)then
   call oldfw38(kind,f,d,h)
 else
   call oldinv38(kind,f,d,h)
 endif
end subroutine
F38
cat >shim38.c <<'C38'

#include <stddef.h>
extern void smooth38_(void*,void*,void*,void*,int*,size_t);
void __wrap_fwfft_y_(void*k,void*f,void*d,void*h,size_t l){int s=-1;smooth38_(k,f,d,h,&s,l);}
void __wrap_invfft_y_(void*k,void*f,void*d,void*h,size_t l){int s=1;smooth38_(k,f,d,h,&s,l);}
C38
gcc -O2 -c shim38.c
mods=()
while read -r d;do mods+=("-I$d");done < <(find "$base/build" -name '*.mod' -printf '%h\n' |sort -u)
gfortran -O2 -ffree-line-length-none "${mods[@]}" -c smooth38.f90
objcopy --redefine-sym oldfw38_=__real_fwfft_y_ --redefine-sym oldinv38_=__real_invfft_y_ smooth38.o wrap38.o
gfortran -O2 -ffree-line-length-none -I"$prev" "${mods[@]}" -c loc35.f90 -o loc35.o
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx936 --hip-link \
  -I"$r/include" -I"$r/hip/include" -L"$r/lib" -L"$r/hip/lib" \
  dv37.cpp -lhipfft -o libdv37.so
gfortran -O2 -ffree-line-length-none -I"$prev" "${mods[@]}" -c dv37.f90 -o dv37.o
objcopy --redefine-sym dv37_=__wrap___dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho dv37.o wrap37.o
nm wrap37.o | awk '$3=="__wrap___dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho"{ok=1}END{exit !ok}'
cat >ortho41.f90 <<'O41'
! V41: orthogonalize (V18 ortho18 path) with a device-resident cache of evq.
! Adapted from QE LR_Modules/orthogonalize.f90 (GPL) via DM-QE V18 ortho18.f90.
subroutine ortho41(y,e,ik,iq,d,n,computed)
 use iso_c_binding
 use ieee_arithmetic
 use klist,only:lgauss,ltetra,degauss,ngauss
 use wvfct,only:npwx,nbnd,et
 use ener,only:ef
 use control_lr,only:alpha_pv,nbnd_occ,lgamma
 use control_flags,only:gamma_only
 use noncollin_module,only:noncolin,npol
 use two_chem,only:twochem
 use mp_world,only:nproc
 use uspp,only:okvan
 use lsda_mod,only:nspin
 implicit none
 integer,intent(in)::ik,iq,n
 logical,intent(in)::computed
 complex(8),intent(inout)::y(npwx,nbnd),d(npwx,nbnd)
 complex(8),intent(in)::e(npwx,nbnd)
 complex(8),allocatable::ref(:,:),tmp(:,:)
 real(8),external::wgauss,w0gauss
 real(8)::w(nbnd,nbnd),occ(nbnd),der,delta,theta,other,err,scale
 integer::i,j,m
 logical,save::first=.true.
 integer,save::enabled=-1
 character(16),save::mode
 interface
   subroutine apply41(n,ld,b,m,e,y,w,occ,ik,iq,en) bind(C,name="apply41")
    import c_int,c_double,c_double_complex
    integer(c_int),value::n,ld,b,m,ik,iq,en
    complex(c_double_complex),intent(in)::e(*)
    complex(c_double_complex),intent(inout)::y(*)
    real(c_double),intent(in)::w(*),occ(*)
   end subroutine
 end interface
 if(nproc/=1.or.noncolin.or.npol/=1.or.nspin/=1.or.okvan.or.twochem.or.gamma_only.or..not.lgamma.or. &
   .not.lgauss.or.ltetra.or.computed.or.degauss<=0)error stop 'unsupported ortho41'
 m=nbnd_occ(ik)
 if(m<1.or.m>nbnd.or.n<1.or.n>npwx)error stop 'ortho41 dimensions'
 if(enabled<0)then
   call get_environment_variable('BW44_ORTHO',mode)
   if(trim(mode)=='on')then
     enabled=1
   elseif(trim(mode)=='off')then
     enabled=0
   else
     error stop 'BW44_ORTHO missing'
   endif
 endif
 if(first)then
   allocate(ref(npwx,nbnd),tmp(npwx,nbnd))
   ref=y
   call ref41(ref,e,ik,iq,tmp,n,computed)
 endif
 call start_clock('ortho')
 do i=1,m
   occ(i)=wgauss((ef-et(i,ik))/degauss,ngauss)
   der=w0gauss((ef-et(i,ik))/degauss,ngauss)/degauss
   do j=1,nbnd
     other=wgauss((ef-et(j,iq))/degauss,ngauss)
     delta=et(j,iq)-et(i,ik)
     theta=wgauss(delta/degauss,0)
     w(j,i)=occ(i)*(1.d0-theta)+other*theta
     if(j<=nbnd_occ(iq))then
       if(abs(delta)>1.d-5)then
         w(j,i)=w(j,i)+alpha_pv*theta*(other-occ(i))/delta
       else
         w(j,i)=w(j,i)-alpha_pv*theta*der
       endif
     endif
   enddo
 enddo
 ! NC only (okvan is rejected above): s_psi is a plain copy psi->Spsi and its
! result d is not read by apply41, so the copy is skipped (V41).
! call s_psi(npwx,n,nbnd,e,d)
 call apply41(n,npwx,nbnd,m,e,y,w,occ,ik,iq,enabled)
 call stop_clock('ortho')
 if(first)then
   err=maxval(abs(ref(:n,:m)-y(:n,:m)))
   scale=max(1.d0,maxval(abs(ref(:n,:m))))
   if(.not.all(ieee_is_finite(abs(y(:n,:m)))).or..not.all(ieee_is_finite(abs(ref(:n,:m)))).or.err>1.d-10*scale)error stop 'ortho mismatch'
   write(0,'(a,2i6,2es20.10)') 'V18_CHECK ',n,m,err,scale
   deallocate(ref,tmp)
   first=.false.
 endif
end subroutine
O41
cat >proj41.cpp <<'P41'
// V41: keep device-resident copies of the unperturbed wavefunction block e (evq)
// for the orthogonalize (V18 ortho18/apply18) path.  The original apply18 re-uploads
// e (npwx*nbnd complex) on every call; e only changes when (ik,iq) changes.
// Everything else is the V18 algorithm (rocBLAS zgemm + scale18).
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

struct ComplexPair { double re, im; };

#ifndef MOCK
#include <hip/hip_runtime.h>
#if __has_include(<rocblas/rocblas.h>)
#include <rocblas/rocblas.h>
#else
#include <rocblas.h>
#endif
static_assert(sizeof(ComplexPair)==sizeof(rocblas_double_complex), "Complex ABI");
#define CHECK(expr) do { \
  int rc=int(expr); \
  if(rc){std::fprintf(stderr,"V41_FATAL %s code=%d\n",#expr,rc);std::exit(76);} \
} while(0)
#else
#define CHECK(expr) do { int rc=int(expr); if(rc){std::fprintf(stderr,"V41_FATAL %s code=%d\n",#expr,rc); std::exit(76);} } while(0)
#endif

template<class T> struct DeviceBuffer {
  T* ptr=nullptr;
  size_t count=0;
  void reserve(size_t need) {
    if(need<=count) return;
#ifndef MOCK
    if(ptr) CHECK(hipFree(ptr));
    CHECK(hipMalloc(reinterpret_cast<void**>(&ptr),need*sizeof(T)));
#else
    T* q=(T*)std::realloc(ptr,need*sizeof(T));
    if(!q) std::exit(76);
    ptr=q;
#endif
    count=need;
  }
};
static DeviceBuffer<ComplexPair> beta41, response, projections;
static DeviceBuffer<double> vectors;
#ifndef MOCK
static rocblas_handle handle=nullptr;
#endif

// ---- device copy table for e, one entry per (ik,iq,shape) ----
static const int MAXENT41=80;
struct Ent41 { int ik=-1, iq=-1, n=0, ld=0, b=0; ComplexPair* d=nullptr; ComplexPair sample[4]; };
static Ent41 ent41[MAXENT41];
static int nent41=0;

static long long calls41=0, copies41=0, hits41=0;
static void report41(){
  std::fprintf(stderr,"V41_ORTHO calls=%lld copies=%lld hits=%lld entries=%d\n",
               calls41,copies41,hits41,nent41);
}

static void init41(){
#ifndef MOCK
  if(!handle){
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props,0));
    std::fprintf(stderr,"V41_DEVICE %s %s\n",props.name,props.gcnArchName);
    CHECK(rocblas_create_handle(&handle));
  }
#endif
}

static inline void sample41(int n,int ld,int b,size_t ix[4]){
  ix[0]=0; ix[1]=size_t(n-1);
  ix[2]=size_t(ld)*(size_t(b/2))+size_t(n/2);
  ix[3]=size_t(ld)*(size_t(b-1))+size_t(n-1);
}

#ifndef MOCK
__global__ void scale41(int n,int b,int m,ComplexPair* y,ComplexPair* p,const double* w){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<b*m){double a=w[i];p[i].re*=a;p[i].im*=a;}
  if(i<n*m){double a=w[b*m+i/n];y[i].re*=a;y[i].im*=a;}
}
#endif

extern "C" void apply41(int n,int ld,int b,int m,const ComplexPair* e,ComplexPair* y,
                        const double* w,const double* occ,int ik,int iq,int en){
  ++calls41;
  if(calls41==1){ if(std::atexit(report41)) std::exit(76); }
  init41();
  ComplexPair* Edev=nullptr;
  if(en){
    Ent41* ent=nullptr;
    for(int i=0;i<nent41;i++){
      Ent41 &q=ent41[i];
      if(q.ik==ik && q.iq==iq && q.n==n && q.ld==ld && q.b==b){
        ent=&q;
        size_t ix[4]; sample41(n,ld,b,ix);
        bool hit=true;
        for(int t=0;t<4;t++){
          if(e[ix[t]].re!=q.sample[t].re || e[ix[t]].im!=q.sample[t].im){ hit=false; break; }
        }
        if(hit){ ++hits41; Edev=q.d; }
        break;
      }
    }
    if(!Edev){
      if(!ent){
        if(nent41>=MAXENT41){
          std::fprintf(stderr,"V41_ENTRY_OVERFLOW %d\n",nent41);
          std::exit(77);
        }
        ent=&ent41[nent41++];
        ent->ik=ik; ent->iq=iq; ent->n=n; ent->ld=ld; ent->b=b;
#ifndef MOCK
        CHECK(hipMalloc(reinterpret_cast<void**>(&ent->d),size_t(n)*size_t(b)*sizeof(ComplexPair)));
#else
        ent->d=(ComplexPair*)std::malloc(size_t(n)*size_t(b)*sizeof(ComplexPair));
        if(!ent->d) std::exit(78);
#endif
      }
      size_t ix[4]; sample41(n,ld,b,ix);
      for(int t=0;t<4;t++) ent->sample[t]=e[ix[t]];
#ifndef MOCK
      CHECK(hipMemcpy2D(ent->d,size_t(n)*sizeof(ComplexPair),e,size_t(ld)*sizeof(ComplexPair),
                        size_t(n)*sizeof(ComplexPair),b,hipMemcpyHostToDevice));
#else
      for(int j=0;j<b;j++) std::memcpy(ent->d+size_t(j)*n,e+size_t(j)*ld,size_t(n)*sizeof(ComplexPair));
#endif
      ++copies41; Edev=ent->d;
    }
  }else{
    beta41.reserve(size_t(n)*b);
#ifndef MOCK
    CHECK(hipMemcpy2D(beta41.ptr,size_t(n)*sizeof(ComplexPair),e,size_t(ld)*sizeof(ComplexPair),
                      size_t(n)*sizeof(ComplexPair),b,hipMemcpyHostToDevice));
#else
    for(int j=0;j<b;j++) std::memcpy(beta41.ptr+size_t(j)*n,e+size_t(j)*ld,size_t(n)*sizeof(ComplexPair));
#endif
    ++copies41; Edev=beta41.ptr;
  }

  size_t pitch=size_t(ld)*sizeof(ComplexPair), width=size_t(n)*sizeof(ComplexPair);
  response.reserve(size_t(n)*m); projections.reserve(size_t(b)*m); vectors.reserve(size_t(b+1)*m);
#ifndef MOCK
  CHECK(hipMemcpy2D(response.ptr,width,y,pitch,width,m,hipMemcpyHostToDevice));
#else
  for(int j=0;j<m;j++) std::memcpy(response.ptr+size_t(j)*n,y+size_t(j)*ld,width);
#endif
#ifndef MOCK
  CHECK(hipMemcpy(vectors.ptr,w,size_t(b)*m*sizeof(double),hipMemcpyHostToDevice));
  CHECK(hipMemcpy(vectors.ptr+size_t(b)*m,occ,size_t(m)*sizeof(double),hipMemcpyHostToDevice));
#else
  std::memcpy(vectors.ptr,w,size_t(b)*m*sizeof(double));
  std::memcpy(vectors.ptr+size_t(b)*m,occ,size_t(m)*sizeof(double));
#endif
#ifndef MOCK
  {
    using Z=rocblas_double_complex;
    const Z one{1.,0.},zero{0.,0.},minus{-1.,0.};
    auto E=reinterpret_cast<Z*>(Edev), Y=reinterpret_cast<Z*>(response.ptr), P=reinterpret_cast<Z*>(projections.ptr);
    CHECK(rocblas_zgemm(handle,rocblas_operation_conjugate_transpose,rocblas_operation_none,b,m,n,&one,E,n,Y,n,&zero,P,b));
    scale41<<<(((n>b?n:b)*m+255)/256),256>>>(n,b,m,response.ptr,projections.ptr,vectors.ptr);
    CHECK(hipGetLastError());
    CHECK(rocblas_zgemm(handle,rocblas_operation_none,rocblas_operation_none,n,m,b,&one,E,n,P,b,&minus,Y,n));
  }
#else
  {
    // same arithmetic as proj16 apply18 (mock path), using the cached e
    for(int j=0;j<m;j++){
      ComplexPair* p=new ComplexPair[b];
      for(int k=0;k<b;k++){
        ComplexPair z{};
        for(int i=0;i<n;i++){
          auto a=Edev[size_t(k)*n+i], v=response.ptr[size_t(j)*n+i];
          z.re+=a.re*v.re+a.im*v.im; z.im+=a.re*v.im-a.im*v.re;
        }
        p[k]={z.re*w[j*b+k],z.im*w[j*b+k]};
      }
      for(int i=0;i<n;i++){
        ComplexPair z{};
        for(int k=0;k<b;k++){
          auto a=Edev[size_t(k)*n+i], v=p[k];
          z.re+=a.re*v.re-a.im*v.im; z.im+=a.re*v.im+a.im*v.re;
        }
        auto v=response.ptr[size_t(j)*n+i]; response.ptr[size_t(j)*n+i]={z.re-occ[j]*v.re,z.im-occ[j]*v.im};
      }
      delete[] p;
    }
  }
#endif
#ifndef MOCK
  CHECK(hipMemcpy2D(y,pitch,response.ptr,width,width,m,hipMemcpyDeviceToHost));
#else
  for(int j=0;j<m;j++) std::memcpy(y+size_t(j)*ld,response.ptr+size_t(j)*n,width);
#endif
}

// test hook: reset the table (not used by QE)
extern "C" void reset41(){ nent41=0; }
P41
gfortran -O2 -ffree-line-length-none -I"$prev" "${mods[@]}" -c ortho41.f90 -o ortho41.o
objcopy --redefine-sym ortho41_=__wrap_orthogonalize_ --redefine-sym ref41_=__real_orthogonalize_ ortho41.o wrap41.o
nm wrap41.o | awk '$3=="__wrap_orthogonalize_"{ok=1}END{exit !ok}'
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx936 --hip-link \
  -I"$r/include" -I"$r/hip/include" -L"$r/lib" -L"$r/hip/lib" \
  proj41.cpp -lhipfft -o libproj41.so
cat >fft42.cpp <<'F42'
// V42: response-density (incdrhoscf, V9 batch9 path) with a device-resident
// accumulator for drhoscf.  The V9 code copies the whole 48^3 grid out and back
// on every one of its 8820 calls.  Here the grid is accumulated on the device
// for each drhoout slice and only copied back when the Sternheimer kernel ends.
// mode 0 (apply_dpot_bands) and the disabled mode 1 path are the original V9 code.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <string>
#ifdef MOCK
#include "mockfft.h"
#else
#include <hip/hip_runtime.h>
#if __has_include(<hipfft/hipfft.h>)
#include <hipfft/hipfft.h>
#else
#include <hipfft.h>
#endif
#define LOOP(N) int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
#define RUN(fn,N,...) fn<<<((N)+255)/256,256>>>(__VA_ARGS__); OK(hipGetLastError())
#endif
#define OK(expr) do{int rc=int(expr);if(rc){fprintf(stderr,"V9_FATAL %s %d\n",#expr,rc);std::exit(73);}}while(0)
using Z=hipfftDoubleComplex;
static_assert(sizeof(Z)==16,"complex ABI");
namespace {
constexpr int G=48*48*48;
__global__ void expand9(int count,int n,int ld,const int*a,const Z*x,Z*y){
 LOOP(count){y[i/n*G+a[i%n]]=x[i/n*ld+i%n];}
}
__global__ void multiply9(int count,const Z*p,const Z*v,Z*y){
 LOOP(count){Z a=p[i],b=v[i%G];y[i]={a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}
}
__global__ void reduce9(int count,int m,const Z*p,const Z*x,Z*y,double w){
 LOOP(count){
  Z z=y[i];
  for(int j=0;j<m;j++){
   Z a=p[j*G+i],b=x[j*G+i];
   z.x+=(w*a.x)*b.x+(w*a.y)*b.y;
   z.y+=(w*a.x)*b.y-(w*a.y)*b.x;
  }
  y[i]=z;
 }
}
__global__ void pack9(int count,int h,int ld,const int*b,const Z*x,Z*y){
 LOOP(count){Z z=x[i/h*G+b[i%h]];y[i/h*ld+i%h]={z.x/G,z.y/G};}
}
template<class T> void reserve9(T*&p,size_t n){if(!p)OK(hipMalloc((void**)&p,n*sizeof(T)));}
struct Entry{
 int n=0,m=0,ld=0,age=0;
 Z*wave=nullptr;
 std::vector<Z> coeff;
 std::vector<int> map;
};
int calls[2],hits,plans;
void report9(){fprintf(stderr,"V9_STATS pot=%d rho=%d hits=%d misses=%d plans=%d\n",calls[0],calls[1],hits,calls[0]+calls[1]-hits,plans);}
// ---- V42 device accumulation of drhoscf ----
struct Acc42{ void* host=nullptr; Z* dev=nullptr; int fresh=0; };
Acc42 acc42[16];
int nacc42=0;
long long acc_calls42=0, acc_flush42=0, acc_reload42=0, acc_hits42=0;
int ena42=-1;
void report42(){
 fprintf(stderr,"V42_ACC calls=%lld flushed=%lld reloads=%lld fresh_hits=%lld slots=%d\n",
         acc_calls42,acc_flush42,acc_reload42,acc_hits42,nacc42);
}
// ---- V44: device cache of the perturbation potential (dvscf) field for mode 0 ----
// The host pointer of the slice is not stable, so entries are matched by content
// (8 complex samples of the 48^3 grid).  Each slot owns its device copy.
const int MAXF44=8;
struct FEnt44{ Z samp[8]; };
FEnt44 fent44[MAXF44];
Z* fdev44[MAXF44]={nullptr};
int nfent44=0, rr44=0;
long long fhits44=0,fmisses44=0;
int ena44=-1;
const int fsidx44[8]={0,1,G/8,G/4,G/2,G*5/8,G*3/4,G-1};
void report44(){
 fprintf(stderr,"V44_POT calls=%lld hits=%lld misses=%lld entries=%d\n",fhits44+fmisses44,fhits44,fmisses44,nfent44);
}
}
extern "C" void flush42(){
 for(int i=0;i<nacc42;i++){
  if(acc42[i].fresh){
   OK(hipMemcpy(acc42[i].host,acc42[i].dev,(size_t)G*sizeof(Z),hipMemcpyDeviceToHost));
   acc42[i].fresh=0; acc_flush42++;
  }
 }
}
extern "C" void batch9_run(int mode,int ld,int m,int n,int h,int*a,int*b,Z*psi,Z*f,Z*out,double w){
 static Entry cache[12];
 static Z *buf,*work,*field;
 static int *idx;
 static hipfftHandle plan[33];
 static bool built[33];
 if(!buf){
  std::atexit(report9);
  reserve9(buf,16384*32);reserve9(idx,16384);reserve9(work,G*32);reserve9(field,G);
 }
 for(int i=0;i<n;i++)if(unsigned(a[i])>=G)std::exit(81);
 for(int i=0;i<h;i++)if(unsigned(b[i])>=G)std::exit(82);
 if(!built[m]){
  int d[]={48,48,48};
  OK(hipfftPlanMany(&plan[m],3,d,d,1,G,d,1,G,HIPFFT_Z2Z,m));
  built[m]=true;plans++;
 }
 calls[mode]++;
 if(ena42<0){
  const char* e=getenv("BW42_ACC");
  ena42=(e && !strcmp(e,"on"))?1:0;
  if(ena42)std::atexit(report42);
 }
 if(ena44<0){
  const char* e=getenv("BW44_CACHE");
  ena44=(e && !strcmp(e,"on"))?1:0;
  if(ena44)std::atexit(report44);
 }
 Entry *e=cache;
 bool hit=false;
 for(auto &c:cache){
  if(c.age<e->age)e=&c;
  if(c.n!=n||c.m!=m||c.ld!=ld||memcmp(a,c.map.data(),n*sizeof(int)))continue;
  int j=0;
  while(j<m&&!memcmp(psi+j*ld,c.coeff.data()+j*n,n*sizeof(Z)))j++;
  if(j==m){e=&c;hit=true;hits++;break;}
 }
 e->age=calls[0]+calls[1];
 size_t bytes=ld*m*sizeof(Z),grid=G*sizeof(Z);
 if(!hit){
  reserve9(e->wave,G*32);
  e->n=n;e->m=m;e->ld=ld;e->map.assign(a,a+n);e->coeff.resize(n*m);
  for(int j=0;j<m;j++)memcpy(e->coeff.data()+j*n,psi+j*ld,n*sizeof(Z));
  OK(hipMemcpy(idx,a,n*sizeof(int),hipMemcpyHostToDevice));
  OK(hipMemcpy(buf,psi,bytes,hipMemcpyHostToDevice));
  OK(hipMemset(e->wave,0,m*grid));
  RUN(expand9,n*m,n*m,n,ld,idx,buf,e->wave);
  OK(hipfftExecZ2Z(plan[m],e->wave,e->wave,HIPFFT_BACKWARD));
 }
 OK(hipMemcpy(idx,b,h*sizeof(int),hipMemcpyHostToDevice));
 if(!mode){
  if(ena44){
   Z cur[8]; for(int t=0;t<8;t++) cur[t]=((const Z*)f)[fsidx44[t]];
   int fslot=-1;
   for(int i=0;i<nfent44;i++){
    bool eq=true;
    for(int t=0;t<8;t++) if(memcmp(&cur[t],&fent44[i].samp[t],sizeof(Z))){eq=false;break;}
    if(eq){fslot=i;break;}
   }
   if(fslot>=0) fhits44++;
   else{
    if(nfent44<MAXF44) fslot=nfent44++;
    else { fslot=rr44; rr44=(rr44+1)%MAXF44; }
    if(!fdev44[fslot]) OK(hipMalloc((void**)&fdev44[fslot],grid));
    for(int t=0;t<8;t++) fent44[fslot].samp[t]=cur[t];
    OK(hipMemcpy(fdev44[fslot],f,grid,hipMemcpyHostToDevice));
    fmisses44++;
   }
   RUN(multiply9,G*m,G*m,e->wave,fdev44[fslot],work);
  }else{
   OK(hipMemcpy(field,f,grid,hipMemcpyHostToDevice));
   RUN(multiply9,G*m,G*m,e->wave,field,work);
  }
  OK(hipfftExecZ2Z(plan[m],work,work,HIPFFT_FORWARD));
  OK(hipMemset(buf,0,bytes));
  RUN(pack9,h*m,h*m,h,ld,idx,work,buf);
  OK(hipMemcpy(out,buf,bytes,hipMemcpyDeviceToHost));
 }else if(ena42){
  Acc42* a42=nullptr;
  for(int i=0;i<nacc42;i++) if(acc42[i].host==(void*)out){a42=&acc42[i];break;}
  if(!a42){
   if(nacc42>=16){fprintf(stderr,"V42_SLOT_OVERFLOW %d\n",nacc42);std::exit(79);}
   a42=&acc42[nacc42++];
   a42->host=(void*)out; a42->fresh=0;
   OK(hipMalloc((void**)&a42->dev,(size_t)G*sizeof(Z)));
  }
  if(!a42->fresh){
   OK(hipMemcpy(a42->dev,out,grid,hipMemcpyHostToDevice));
   a42->fresh=1; acc_reload42++;
  }else acc_hits42++;
  acc_calls42++;
  OK(hipMemcpy(buf,f,bytes,hipMemcpyHostToDevice));
  OK(hipMemset(work,0,(size_t)m*grid));
  RUN(expand9,h*m,h*m,h,ld,idx,buf,work);
  OK(hipfftExecZ2Z(plan[m],work,work,HIPFFT_BACKWARD));
  RUN(reduce9,G,G,m,e->wave,work,a42->dev,w);
  // rho9's very first call immediately compares the host array with a reference
  // (V9_CHECK); sync the accumulator back once so that comparison sees the result.
  if(acc_calls42==1){ OK(hipMemcpy(a42->host,a42->dev,grid,hipMemcpyDeviceToHost)); a42->fresh=0; }
 }else{
  OK(hipMemcpy(buf,f,bytes,hipMemcpyHostToDevice));
  OK(hipMemcpy(field,out,grid,hipMemcpyHostToDevice));
  OK(hipMemset(work,0,m*grid));
  RUN(expand9,h*m,h*m,h,ld,idx,buf,work);
  OK(hipfftExecZ2Z(plan[m],work,work,HIPFFT_BACKWARD));
  RUN(reduce9,G,G,m,e->wave,work,field,w);
  OK(hipMemcpy(out,field,grid,hipMemcpyDeviceToHost));
 }
}
F42
cat >sth42.f90 <<'S42'
! V42: wrap the Sternheimer kernel so that the device-side drhoscf accumulator
! (filled by batch9_run mode 1) is flushed back to the host after the loop.
subroutine sth42(first_iter, time_reversed, npert, lrdvpsi, iudvpsi, &
         thresh, dvscfins, all_conv, avg_iter, drhoout, dbecsum, dbecsum_nc, &
         exclude_hubbard)
  use kinds, only: DP
  use fft_base, only: dffts
  use noncollin_module, only: nspin_mag
  use uspp_param, only: nhm
  use ions_base, only: nat
  use lsda_mod, only: nspin
  use response_kernels, only: sternheimer_kernel
  implicit none
  logical, intent(in) :: first_iter, time_reversed
  logical, intent(in), optional :: exclude_hubbard
  integer, intent(in) :: npert, lrdvpsi, iudvpsi
  real(DP), intent(in) :: thresh
  logical, intent(out) :: all_conv
  real(DP), intent(out) :: avg_iter
  complex(DP), intent(inout) :: dvscfins(dffts%nnr, nspin_mag, npert)
  complex(DP), intent(inout) :: drhoout(dffts%nnr, nspin_mag, npert)
  complex(DP), intent(inout) :: dbecsum(nhm*(nhm+1)/2, nat, nspin_mag, npert)
  complex(DP), intent(inout), optional :: dbecsum_nc(nhm, nhm, nat, nspin, npert)
  interface
    subroutine flush42() bind(C,name='flush42')
    end subroutine
  end interface
  call sternheimer_kernel(first_iter, time_reversed, npert, lrdvpsi, iudvpsi, &
        thresh, dvscfins, all_conv, avg_iter, drhoout, dbecsum, dbecsum_nc, exclude_hubbard)
  call flush42()
end subroutine
S42
gfortran -O2 -ffree-line-length-none -I"$prev" "${mods[@]}" -c sth42.f90 -o sth42.o
objcopy --redefine-sym sth42_=__wrap___response_kernels_MOD_sternheimer_kernel --redefine-sym __response_kernels_MOD_sternheimer_kernel=__real___response_kernels_MOD_sternheimer_kernel sth42.o wrap42.o
nm wrap42.o | awk '$2=="T" && $3=="__wrap___response_kernels_MOD_sternheimer_kernel"{ok=1}END{exit !ok}'
nm wrap42.o | awk '$1=="U" && $2=="__real___response_kernels_MOD_sternheimer_kernel"{ok=1}END{exit !ok}'
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx936 --hip-link \
  -I"$r/include" -I"$r/hip/include" -L"$r/lib" -L"$r/hip/lib" \
  fft42.cpp -lhipfft -o libfft42.so
cat >hprec44.f90 <<'H44'
! V44: cache the preconditioning vector h_diag per k-point.
! h_prec depends only on the unperturbed evq and g2kin (fixed for a given ik),
! but sternheimer_kernel recomputes it once per (ik, Sternheimer call):
! 35 x 84 = 2940 calls in the AgLi3H3 8x8x8 Gamma run.
subroutine hprec44(ik, evq, h_diag)
  use kinds, only: DP
  use wvfct, only: npwx, nbnd, g2kin
  use noncollin_module, only: noncolin, npol
  implicit none
  integer, intent(in) :: ik
  complex(DP), intent(in) :: evq(npwx*npol, nbnd)
  real(DP), intent(out) :: h_diag(npwx*npol, nbnd)
  integer, parameter :: MAXS=80
  integer :: N, s
  real(DP), allocatable, save :: hc(:,:)
  integer, save :: slot(MAXS)=0
  complex(DP), save :: es(4,MAXS)
  real(DP), save :: gs(4,MAXS)
  integer, save :: cnt(3)=0
  integer, save :: enabled=-1
  integer, save :: nslots=0
  character(16), save :: mode
  logical :: hit

  N = npwx*npol*nbnd

  if(enabled<0) then
    call get_environment_variable('BW44_CACHE',mode)
    if(trim(mode)=='on') then
      enabled=1
    else if(trim(mode)=='off') then
      enabled=0
    else
      error stop 'BW44_CACHE missing'
    endif
    if(enabled==1) allocate(hc(N,MAXS))
  endif

  if(enabled/=1) then
    call realhprec44(ik,evq,h_diag)
    return
  endif

  if(noncolin .or. npol/=1) error stop 'hprec44 NC only'
  if(ik<1 .or. ik>MAXS) error stop 'hprec44 ik'
  s=slot(ik)
  hit=.false.
  if(s>0) then
    hit = (evq(1,1)==es(1,s) .and. evq(npwx,1)==es(2,s) .and. &
           evq(npwx/2,nbnd/2)==es(3,s) .and. evq(npwx,nbnd)==es(4,s) .and. &
           g2kin(1)==gs(1,s) .and. g2kin(npwx/2)==gs(2,s) .and. &
           g2kin(npwx)==gs(3,s) .and. g2kin(2)==gs(4,s))
  endif
  cnt(1)=cnt(1)+1
  if(hit) then
    cnt(2)=cnt(2)+1
    h_diag = reshape(hc(:,s), shape(h_diag))
  else
    cnt(3)=cnt(3)+1
    call realhprec44(ik,evq,h_diag)
    if(s==0) then
      nslots=nslots+1
      if(nslots>MAXS) error stop 'hprec44 slots'
      s=nslots
      slot(ik)=s
    endif
    hc(:,s)=reshape(h_diag, (/N/))
    es(1,s)=evq(1,1)
    es(2,s)=evq(npwx,1)
    es(3,s)=evq(npwx/2,nbnd/2)
    es(4,s)=evq(npwx,nbnd)
    gs(1,s)=g2kin(1)
    gs(2,s)=g2kin(npwx/2)
    gs(3,s)=g2kin(npwx)
    gs(4,s)=g2kin(2)
  endif
  if(mod(cnt(1),500)==0 .or. cnt(1)==2940) then
    write(0,'(a,i0,a,i0,a,i0,a,i0)') 'V44_HP calls=',cnt(1),' hits=',cnt(2),' misses=',cnt(3),' slots=',nslots
  endif
end subroutine
H44
gfortran -O2 -ffree-line-length-none -I"$prev" "${mods[@]}" -c hprec44.f90 -o hprec44.o
objcopy --redefine-sym hprec44_=__wrap_h_prec_ --redefine-sym realhprec44_=__real_h_prec_ hprec44.o wrap44.o
nm wrap44.o | awk '$2=="T" && $3=="__wrap_h_prec_"{ok=1}END{exit !ok}'

objcopy --redefine-sym __wrap_vloc_psi_k_acc_=unused_loc12_ "$prev/bare17.o" bare35.o
objcopy --redefine-sym loc35_=__wrap_vloc_psi_k_acc_ --redefine-sym orig35_=__real_vloc_psi_k_acc_ loc35.o wrap35.o

grep -Fq " -o $prev/v30.x " "$prev/v30.link"
cat >local39.f90 <<'END39'
subroutine local39(u,cc,v)
 use fft_base, only:dffts
 use modes, only:nmodes
 use qpoint, only:xq
 use control_ph, only:lmultipole
 use ieee_arithmetic
 implicit none
 complex(8) u(nmodes),v(dffts%nnr)
 logical cc
 complex(8),allocatable,save::keys(:,:),values(:,:)
 logical,save::flags(64),tested(64)=.false.
 integer,save::n=0,hits=0,checks=0,calls=0
 integer j
 character(12) mode
 real(8) err
 real(8),save::mx=0d0
 calls=calls+1
 if(nmodes/=21.or.any(xq/=0d0).or.lmultipole) error stop '39 scope'
 call get_environment_variable('LOCAL39',mode)
 if(mode=='on')then
 if(.not.allocated(keys))allocate(keys(nmodes,64),values(dffts%nnr,64))
 do j=1,n
 if((cc.eqv.flags(j)).and.all(keys(:,j)==u))then
 hits=hits+1
 if(.not.tested(j).or.mod(hits,128)==0)then
 call real39(u,cc,v)
 err=maxval(abs(v-values(:,j)))
 if(.not.all(ieee_is_finite(abs(v))).or.err>1d-12)error stop '39 mismatch'
 mx=max(mx,err)
 tested(j)=.true.
 checks=checks+1
 endif
 v=values(:,j)
 goto 90
 endif
 enddo
 call real39(u,cc,v)
 if(.not.all(ieee_is_finite(abs(v))))error stop '39 invalid'
 if(n<64)then
 n=n+1
 keys(:,n)=u
 values(:,n)=v
 flags(n)=cc
 endif
 else
 call real39(u,cc,v)
 endif
90 if(mod(calls,100)==0.or.calls==883)write(0,*) 'LOCAL39',calls,hits,n,checks,mx
end subroutine
END39
gfortran -O3 -ffree-line-length-none "${mods[@]}" -c local39.f90
objcopy --redefine-sym local39_=__wrap_compute_dvloc_ --redefine-sym real39_=__real_compute_dvloc_ local39.o wrap39.o
sed "s|$prev/nl17.o |$prev/nl17.o $run/wrap44.o -Wl,--wrap=h_prec_ |;s|$prev/wrap9.o $prev/libfft9.so|$run/wrap42.o -Wl,--wrap=__response_kernels_MOD_sternheimer_kernel $prev/wrap9.o $run/libfft42.so $prev/libfft9.so|;s|$prev/wrap18.o -Wl,--wrap=orthogonalize_ |$run/wrap41.o -Wl,--wrap=orthogonalize_ |;s|$prev/bare17.o |$run/bare35.o $run/wrap35.o -Wl,--wrap=vloc_psi_k_acc_ |;s| -o $prev/v30.x | $run/wrap39.o -Wl,--wrap=compute_dvloc_ $run/io36.o $run/cache33.o -Wl,--wrap=__buffers_MOD_get_buffer,--wrap=__buffers_MOD_save_buffer,--wrap=davcio_,--wrap=__uspp_init_MOD_init_us_2 $run/shim38.o $run/wrap38.o -Wl,--wrap=fwfft_y_,--wrap=invfft_y_ $run/wrap37.o $run/libdv37.so -Wl,--wrap=__dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho $run/libproj41.so -o $run/bw44.x |" "$prev/v30.link" >bw44.link
grep -Fq " -o $run/bw44.x " bw44.link
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/bw44.link") >build.log 2>&1
nm bw44.x | awk '$3=="__wrap___uspp_init_MOD_init_us_2"{ok=1}END{exit !ok}'
nm bw44.x | awk '$3=="__wrap_vloc_psi_k_acc_"{ok=1}END{exit !ok}'
nm bw44.x | awk '$3=="__wrap___dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho"{ok=1}END{exit !ok}'
ldd bw44.x >bw44.ldd
if grep 'not found' bw44.ldd;then exit 4;fi
for lib in cg30 sym6 fft9 proj16;do grep -F "$prev/lib$lib.so" bw44.ldd;done
grep -F "$run/libdv37.so" bw44.ldd
grep -F "$run/libproj41.so" bw44.ldd
grep -F "$run/libfft42.so" bw44.ldd
echo PASS_BW44_LINK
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
printf 'mode\tdevice_calls\tbatched_ffts\tdevice_s\tchecks\tmax_abs\tmax_rel\n' >dv37.tsv
for mode in off on;do
 export BW35_LOC=on
 export BW37_DV=on
 export BW38_FFT=on LOCAL39=on BW44_ORTHO=on BW42_ACC=on BW44_CACHE=$mode
 echo "Starting $mode $(date)"
 mkdir "$mode"
 sed '/^[[:space:]]*&inputph/a\ reduce_io=.true.' ph.in >"$mode/ph.in"
 grep -Fq 'reduce_io=.true.' "$mode/ph.in"
 sed '/reduce_io=/d' "$mode/ph.in" |cmp - ph.in
 mkdir "$scratch/$mode"
 ln -s "$scratch/$mode" "$mode/tmp"
 begin=$(date +%s%N)
 cp -a "$prev/scf/tmp/AgLi3H3.save" "$mode/tmp/"
 (cd "$mode";sha256sum --quiet -c ../scf.sha256)
 before=$(date +%s%N)
 (cd "$mode";timed 750 "$run/bw44.x" ph)
 test -L "$mode/tmp"
 test "$(readlink "$mode/tmp")" = "$scratch/$mode"
 mkdir -p "$mode/staged/_ph0"
 cp -a "$scratch/$mode/_ph0/AgLi3H3.phsave" "$mode/staged/_ph0/"
 unlink "$mode/tmp"
 mv "$mode/staged" "$mode/tmp"
 end35=$(date +%s%N)
 check_ph "$mode"
 awk -v m="$mode" '$1=="LOCAL39"{c=$2;h=$3;n=$4;t=$5;e=$6}END{print m,c,h,n,t,e;if(c!=883||h<600||t<1||e>1e-12)exit 39}' "$mode/ph.out" |tee -a local39.tsv
 awk -v m="$mode" '$1=="V41_ORTHO"{for(i=2;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]}seen=1}END{if(!seen||v["calls"]+0!=8820||v["copies"]+0>200||v["hits"]+0<8600)exit 41;print m,v["calls"],v["copies"],v["hits"],v["entries"]}' "$mode/ph.out" |tee -a ortho41.tsv
awk -v m="$mode" '$1=="V42_ACC"{for(i=2;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]}seen=1}END{if(!seen||v["calls"]+0!=8820||v["flushed"]+0<250||v["slots"]+0<3||v["slots"]+0>16||v["fresh_hits"]+0<8400)exit 42;print m,v["calls"],v["flushed"],v["reloads"],v["fresh_hits"],v["slots"]}' "$mode/ph.out" |tee -a acc42.tsv
awk -v m="$mode" '$1=="V44_POT"{for(i=2;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]}seen=1}END{if(m=="off"){if(seen)exit 44;print m,"off-no-potcache"}else{if(!seen||v["calls"]+0!=9098||v["misses"]+0<1||v["misses"]+0>1000||v["hits"]+0<8000)exit 44;print m,v["calls"],v["hits"],v["misses"],v["entries"]}}' "$mode/ph.out" |tee -a pot44.tsv
awk -v m="$mode" '$1=="V44_HP"{for(i=2;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]}seen=1}END{if(m=="off"){if(seen)exit 45;print m,"off-no-hpcache"}else{if(!seen||v["calls"]+0!=2940||v["hits"]+0<2700||v["misses"]+0<1||v["misses"]+0>100)exit 45;print m,v["calls"],v["hits"],v["misses"],v["slots"]}}' "$mode/ph.out" |tee -a hp44.tsv
awk -v mode="$mode" -v saved="$(tail -1 local39.tsv |awk '{print $3-$5}')" '$1=="FFT38_COUNTS"{fw=$2;bw=$3;seen++} $1=="FFT38_CHECK"{n++;if($4+0>e)e=$4+0} $1=="ffts"&&/WALL/{print} END{print mode,fw,bw,n+0,e+0;if(seen!=1 || fw+bw+saved!=4817 || n<2 || e>1e-10)exit 38}' "$mode/ph.out" | tee -a fft38.tsv
 awk -v m="$mode" 'BEGIN{OFS="\t"}$1=="BW37_IO"{print m,$2,$3,$4,$5,$6}' "$mode/ph.out" >>units.tsv
 awk -v m="$mode" '
 $1=="BW37_RSS_KiB"{rss=$2}
 $1=="BW37_IO" && ($2=="get"||$2=="save"){b+=$4;bb+=$5;bt+=$6}
 $1=="BW37_IO" && ($2=="read"||$2=="write"){d+=$4;db+=$5;dt+=$6}
 END{if(rss<=0||b<=0||bb<=0)exit 40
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
  if(ncache!=1||bad||cache<=0||!("write_rec" in t)||c<=a)exit 5
  printf "%s\t%.4f\t%.4f\t%.4f\t%.4f\t%s\t%.2f\t%.4f\n",m,(b-a)/1e9,ph,(c-b)/1e9-ph,(c-a)/1e9,(("davcio" in t)?t["davcio"]:"NA"),t["write_rec"],cache
 }' "$mode/ph.out" |tee -a io.tsv
 awk -F'[ =]+' '
 /^V30_MIX /{mix++;sp=$3;ck=$5;corr=$7;v=$9;m=$11}
 /^V8_STATS /{stats++;n=$3;ops=$5}
 /^V30_RESIDUAL /{res++;if($3!~/^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$/||$3+0>=1||$5!=0||$7!="1e-5")bad=1}
 END{if(bad||mix!=1||res!=1||stats!=1||n<=0||m!=n||v!=n||ck!=corr+n||sp<=0||ops!=sp+ck+n)exit 6}' "$mode/ph.out"
 awk -v m="$mode" '
 /^BW37_DV /{
  for(i=1;i<=NF;i++){p=index($i,"=");if(p){k=substr($i,1,p-1);v[k]=substr($i,p+1)}}
  calls=v["calls"]+0;ffts=v["ffts"]+0;sec=v["seconds"]+0;seen=1
 }
 /^BW37_DV_CHECK /{
  if(NF!=7)exit 14
  checks++;if($4+0>abs)abs=$4+0;if($5+0>rel)rel=$5+0
 }
 END{
  if(!seen||calls!=84||ffts!=calls*7||sec<=0||checks<3||rel>1e-9)exit 14
  printf "%s\t%d\t%d\t%.6f\t%d\t%.6e\t%.6e\n",m,calls,ffts,sec,checks,abs,rel
 }' "$mode/ph.out" |tee -a dv37.tsv
done
printf 'mode\tdv_cpu_s\tdv_wall_s\tcalls\n' >dv_timers.tsv
for mode in off on;do awk -v m="$mode" '
 $1=="dv_of_drho"{
  for(i=1;i<=NF;i++){
   if($i=="CPU"){cpu=$(i-1);gsub(/s$/,"",cpu)}
   if($i=="WALL"){wall=$(i-1);gsub(/s$/,"",wall)}
   if($i=="("){calls=$(i+1);gsub(/[^0-9]/,"",calls)}
  }
 }
 END{if(calls<=0)exit 15;printf "%s\t%.4f\t%.4f\t%d\n",m,cpu+0,wall+0,calls}
 ' "$mode/ph.out" |tee -a dv_timers.tsv;done
paste off/freq on/freq |awk 'BEGIN{print "mode\toff\ton\tabs_delta_cm-1"}{d=$1-$2;if(d<0)d=-d;if(d>max)max=d;print NR"\t"$1"\t"$2"\t"d}END{print "Max delta",max+0 >"/dev/stderr";if(NR!=21||max>0.100000001)exit 6}' >pair.tsv
 bash compare37.sh |tee matrix-check.tsv
awk 'NR==2{p=$3;t=$5}NR==3{printf "PH saved %.4fs speedup %.4fx, staged saved %.4fs speedup %.4fx\n",p-$3,p/$3,t-$5,t/$5}' io.tsv
awk 'NR==3{printf "DV calls %d, batched FFTs %d, device %.3fs, checks %d, max rel %.3e\n",$2,$3,$4,$5,$7}' dv37.tsv
echo PASS_BW44_888
