#!/bin/bash -l
#SBATCH -J AgLi3H3-V10
#SBATCH -p wzhdnormal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --gres=dcu:1
#SBATCH -t 04:00:00
#SBATCH -o AgLi3H3-v10-%j.log
set -eo pipefail
module purge
module load apps/git/2.30.2 compiler/gcc/12.2.0 compiler/cmake/3.25.0 mathlib/lapack/gnu/3.8.0 compiler/dtk/26.10
base="$HOME/QE-Z100SM-v1/run-51472485.zvh4lE"
test -x "$base/build/bin/ph.x" || { echo "Missing $base/build";exit 1; }
cd "$SLURM_SUBMIT_DIR"
v8="${V8_DIR:-$HOME/Ag-v8/AgLi3H3-51481883.5Hktda}"
for file in ph.x wrap8.o libcg8.so wrap6.o libsym6.so X.in scf.in X-cpu/freq.txt; do
 test -s "$v8/$file" || { echo "Missing $v8/$file"; exit 1; }
done
run=$(mktemp -d "$PWD/ag-v10-$SLURM_JOB_ID.XXXXXX")
echo "WORK=$run"
hostname
v9="${V9_DIR:-$HOME/ag-v9-51501520.qUTlzx}"
test -x "$v9/ph.x" || { echo "Missing $v9/ph.x";exit 1; }
cp "$v9"/{wrap9.o,libfft9.so} "$run/"
cp -a "$v8"/{pseudo,scf.in,X.in} "$run/"
cd "$run"
trap 'echo "Stopped at line $LINENO in $PWD"' ERR
export LC_ALL=C FC=$(command -v gfortran)
export QE_DCU_TEST=0 QE_V6_CHECK=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
r=${ROCM_PATH:?}
export LD_LIBRARY_PATH="$run:$v9:$v8:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
cat >sym10.cpp <<'CPP'
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#ifdef MOCK
#include "mockfft.h"
#else
#include <hip/hip_runtime.h>
#define LOOP(N) int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=N)return;
#define RUN(fn,N,...) fn<<<((N)+255)/256,256>>>(__VA_ARGS__); OK(hipGetLastError())
#endif
#define OK(x) do{int z6=int(x);if(z6){fprintf(stderr,"V10_FATAL %s code=%d\n",#x,z6);std::exit(76);}}while(0)
struct Z6{double x,y;};
struct Ops6{int r[9*48],f[3*48];};
struct Weights6{Z6 u[9*48];int rev[48];Z6 um[9];};
__global__ void maps6(int count,int l,int g,const Ops6*ops,int*map){
 LOOP(count){
   int j=i%g,h=i/g,x=j%l,y=(j/l)%l,z=j/(l*l),idx=0;
   for(int d=2;d>=0;--d){
    const int*r=ops->r+9*h+3*d;
    int c=(r[0]*x+r[1]*y+r[2]*z-ops->f[3*h+d])%l;
    idx=idx*l+(c<0?c+l:c);
   }
   map[i]=idx;
 }
}
__global__ void symkernel6(int g,int p,int ns,const Z6*phase,const int*map,const Weights6*w,const Z6*a,Z6*b){
 LOOP(g){
  double ax[3]={},ay[3]={};
  for(int h=0;h<ns;h++){
   int j=map[h*g+i];
   double bx[3]={},by[3]={};
   for(int q=0;q<p;q++){
    Z6 v=a[q*g+j];Z6 t=phase[h*g+i];v=Z6{v.x*t.x-v.y*t.y,v.x*t.y+v.y*t.x};
    for(int k=0;k<p;k++){
     Z6 u=w->u[(h*p+k)*p+q];
     bx[k]+=u.x*v.x-u.y*v.y;by[k]+=u.x*v.y+u.y*v.x;
    }
   }
   for(int k=0;k<p;k++){ax[k]+=bx[k];ay[k]+=w->rev[h]?-by[k]:by[k];}
  }
  for(int k=0;k<p;k++)b[k*g+i]=Z6{ax[k]/ns,ay[k]/ns};
 }
}
__global__ void minus10(int g,int p,const int*map,const Weights6*w,const Z6*a,Z6*b,const Z6*phase){
 LOOP(g){
  Z6 t=phase[i];
  for(int k=0;k<p;k++){
   double x=0,y=0;
   for(int q=0;q<p;q++){
    Z6 u=w->um[3*k+q],v=a[q*g+map[i]];
    double r=u.x*v.x-u.y*v.y,s=u.x*v.y+u.y*v.x;
    x+=r*t.x-s*t.y;y+=r*t.y+s*t.x;
   }
   Z6 v=a[k*g+i];b[k*g+i]=Z6{(v.x+x)*0.5,(v.y-y)*0.5};
  }
 }
}
template<class T>void mem6(T*&ptr,size_t n){OK(hipMalloc((void**)&ptr,sizeof(T)*n));}
struct Cache6{int *map;Ops6 key;int ns;};
static long long calls6,bytes6,builds6;
static double seconds6;
static void report6(){fprintf(stderr,"V10_STATS calls=%lld map_builds=%lld bytes=%lld seconds=%.6f\n",calls6,builds6,bytes6,seconds6);}
extern "C" void gpu6(Z6*x,int l,int p,int ns,const int*r,const int*f,const int*t,const Z6*u,int mq,const Z6*hostphase,const Z6*um){
 using Clock=std::chrono::steady_clock;auto start=Clock::now();
 static Cache6 caches[2]={};static Z6 *a,*b;static Weights6 *w;static Ops6 *ops;
 if(!a){
   hipDeviceProp_t prop{};OK(hipGetDeviceProperties(&prop,0));
   fprintf(stderr,"V10_DEVICE %s %s\n",prop.name,prop.gcnArchName);
   mem6(a,110592*3);mem6(b,110592*3);mem6(w,1);mem6(ops,1);std::atexit(report6);
 }
 int g=l*l*l;Cache6& cache=caches[l==36];
 Ops6 key{};memcpy(key.r,r,9*ns*sizeof(int));memcpy(key.f,f,3*ns*sizeof(int));
 if(!cache.map)mem6(cache.map,48*g);
 if(ns!=cache.ns||memcmp(&cache.key,&key,sizeof(key))){
   OK(hipMemcpy(ops,&key,sizeof(key),hipMemcpyHostToDevice));
   RUN(maps6,g*ns,g*ns,l,g,ops,cache.map);
   cache.key=key;cache.ns=ns;builds6++;bytes6+=sizeof(key);
 }
 static Z6*phase;
 if(!phase){
  mem6(phase,g*(ns+1));
  OK(hipMemcpy(phase,hostphase,g*(ns+1)*sizeof(Z6),hipMemcpyHostToDevice));
  bytes6+=g*(ns+1)*sizeof(Z6);
 }
 Weights6 weights{};memcpy(weights.um,um,sizeof(weights.um));memcpy(weights.u,u,ns*p*p*sizeof(Z6));memcpy(weights.rev,t,ns*sizeof(int));
 OK(hipMemcpy(w,&weights,sizeof(weights),hipMemcpyHostToDevice));
 OK(hipMemcpy(a,x,g*p*sizeof(Z6),hipMemcpyHostToDevice));
 if(mq){
  RUN(minus10,g,g,p,cache.map+(mq-1)*g,w,a,b,phase+ns*g);
  Z6*tmp=a;a=b;b=tmp;
 }
 RUN(symkernel6,g,g,p,ns,phase,cache.map,w,a,b);
 OK(hipMemcpy(x,b,g*p*sizeof(Z6),hipMemcpyDeviceToHost));
 bytes6+=sizeof(weights)+2*g*p*sizeof(Z6);calls6++;
 seconds6+=std::chrono::duration<double>(Clock::now()-start).count();
}
CPP
cat >sym10.f90 <<'F90'
subroutine sym6(a,dfft)
 use iso_c_binding
 use ieee_arithmetic
 use fft_base,only:fft_type_descriptor
 use symm_base,only:s,ft,t_rev
 use lr_symm_base,only:minus_q,nsymq,gi,lr_npert,upert,irotmq,gimq,upert_mq
 use cell_base,only:at
 use constants,only:tpi
 use control_lr,only:lgamma
 use noncollin_module,only:nspin_mag,nspin_lsda
 implicit none
 type(fft_type_descriptor),intent(in)::dfft
 complex(8),intent(inout)::a(dfft%nnr,lr_npert)
 integer :: ss(3,3,nsymq),tau(3,nsymq),g,l,p
 complex(8),allocatable::ref(:,:),u(:,:,:)
 logical,save::seen(3)=.false.
 complex(8),allocatable,save::ph(:,:)
 complex(8) term(3),z
 real(8) gf(3)
 real(8),save::key(3,49)
 integer h,i,j,k,idx,mq
 complex(8) um(3,3)
 real(8)::err,den
 interface
 subroutine gpu6(x,l,p,ns,r,f,t,u,mq,phase,umq) bind(C,name='gpu6')
 import
 integer(c_int),value::l,p,ns,mq
 integer(c_int)::r(*),f(*),t(*)
 complex(c_double_complex)::x(*),u(*),phase(*),umq(*)
 end subroutine
 end interface
 l=dfft%nr1;g=dfft%nnr;p=lr_npert
 if(lgamma)error stop 'V10 X only'
 if(nspin_mag/=1.or.nspin_lsda/=1.or.nsymq<2.or.nsymq>48.or.p<1.or.p>3)error stop 'V10 unsupported symmetry'
 if(l/=48.or.dfft%nr2/=l.or.dfft%nr3/=l.or.g/=l**3.or.dfft%nr1x/=l.or.dfft%nr2x/=l.or.dfft%nr3x/=l)error stop 'V10 unsupported grid'
 mq=0
 um=0
 if(minus_q)then
  mq=irotmq
  if(mq<1.or.mq>nsymq)error stop 'V10 rotation'
  um(1:p,1:p)=upert_mq(1:p,1:p)
 endif
 if(.not.seen(p))then
  seen(p)=.true.
  allocate(ref(g,p));ref=a
  call refsym6(ref,dfft)
 endif
 call start_clock('symdvscf')
 call scale_sym_ops(nsymq,s,ft,l,l,l,ss,tau)
 allocate(u(p,p,nsymq));u=upert(1:p,1:p,1:nsymq)
 if(.not.allocated(ph))then
  allocate(ph(g,nsymq+1))
  key(:,1:nsymq)=gi(:,1:nsymq)
  key(:,nsymq+1)=0
  if(minus_q)key(:,nsymq+1)=gimq
  do h=1,nsymq+1
   gf=matmul(key(:,h),at)*(tpi/l)
   term=cmplx(cos(gf),sin(gf),8)
   idx=0;z=1
   do k=1,l
    do j=1,l
     do i=1,l
      idx=idx+1;ph(idx,h)=z;z=z*term(1)
     enddo
     z=z*term(2)
    enddo
    z=z*term(3)
   enddo
  enddo
 endif
 if(size(ph,2)/=nsymq+1)error stop 'V10 nsym'
 if(any(key(:,1:nsymq)/=gi(:,1:nsymq)))error stop 'V10 changed q'
 if(minus_q)then
  if(any(key(:,nsymq+1)/=gimq))error stop 'V10 changed mq'
 endif
 call gpu6(a,l,p,nsymq,ss,tau,t_rev,u,mq,ph,um)
 if(.not.all(ieee_is_finite(abs(a))))error stop 'V10 nonfinite grid'
 call stop_clock('symdvscf')
 if(allocated(ref))then
  err=maxval(abs(a-ref));den=max(1d0,maxval(abs(ref)))
  write(0,*) 'V10_CHECK',l,p,nsymq,err,err/den
  if(.not.ieee_is_finite(err).or.err>1d-11*den)error stop 'V10 symmetry mismatch'
 endif
end subroutine
F90
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" sym10.cpp -L"$r/lib" -L"$r/hip/lib" -o libsym10.so
mods=()
while IFS= read -r d;do mods+=("-I$d");done < <(find "$base/build" -name '*.mod' -printf '%h\n'|sort -u)
"$FC" -O2 -ffree-line-length-none "${mods[@]}" -c sym10.f90 -o sym10.o
objcopy --redefine-sym sym6_=__wrap_symdvscf_ --redefine-sym refsym6_=__real_symdvscf_ sym10.o wrap10.o
a=__apply_dpot_mod_MOD_apply_dpot_bands
b=__incdrhoscf_mod_MOD_incdrhoscf
f="$base/build/PHonon/CMakeFiles/qe_phonon_ph_exe.dir/link.txt"
sed "s|-o ../bin/ph.x |-Wl,--wrap=cgsolve_all_,--wrap=symdvscf_,--wrap=$a,--wrap=$b $run/wrap9.o $run/libfft9.so $v8/wrap8.o $v8/libcg8.so $run/wrap10.o $run/libsym10.so -o $run/ph.x |g" "$f" > "$run/ph.link"
grep -Fq -- "-o $run/ph.x " "$run/ph.link"
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph.link")
test -x "$run/ph.x"
mkdir -p scf/tmp
cd scf
timeout 1200 "$base/build/bin/pw.x" -in ../scf.in >pw.out 2>&1 || { tail -50 pw.out;exit 1; }
grep -q 'JOB DONE' pw.out && grep -q 'convergence has been achieved' pw.out || { tail -40 pw.out;exit 2; }
grep -Ei '^!|PWSCF +:|FFT dimensions|number of k points' pw.out
cd "$run"
printf 'q\tmode\tph_seconds\tsym_wall_s\tcg_wall_s\n' >summary.tsv
for q in X;do
 for mode in v9 v10; do
  bin="$v9"
  if [ "$mode" = v10 ];then bin=$run;fi
  mkdir "$q-$mode"
  cd "$q-$mode"
  cp -a "$run/scf/tmp" .
  echo "Running $q $mode at $(date)"
  t=$(date +%s%N)
  timeout 3000 "$bin/ph.x" -in "$run/$q.in" >ph.out 2>&1 || { tail -60 ph.out;exit 3; }
  dt=$(($(date +%s%N)-t))
  grep -q 'JOB DONE' ph.out && test -s AgLi3H3.dyn || { tail -50 ph.out;exit 4; }
  if grep -Eiq 'convergence NOT achieved|root not converged|Error in routine' ph.out; then echo "Convergence failure";exit 5;fi
  grep -q '^V8_DEVICE .*gfx906' ph.out && grep -Eq '^V8_STATS solves=[1-9]' ph.out && grep -q V8_CHECK ph.out || { tail -40 ph.out;exit 6; }
  grep -Eq '^V9_STATS pot=[1-9][0-9]* rho=[1-9]' ph.out || exit 7
  if [ "$mode" = v10 ];then
   grep -Eq '^V10_STATS calls=[1-9]' ph.out && grep -q V10_CHECK ph.out || exit 8
  fi
  grep -E 'V10_CHECK|^V(8|9|10)_(DEVICE|STATS)|PHONON +:|^ +(cgsolve|symdvscf|dvqpsi_us|dv_of_drho|fftw) +:' ph.out
  awk -v q=$q -v m=$mode -v t=$dt '$1~/^(symdvscf|cgsolve)$/ && $2==":" && $5~/^[0-9]+[.][0-9]+s$/ && $6=="WALL"{a[$1]=$5+0}END{if(!("symdvscf" in a)||!("cgsolve" in a))exit 10;printf "%s\t%s\t%.4f\t%.2f\t%.2f\n",q,m,t/1e9,a["symdvscf"],a["cgsolve"]}' ph.out >>../summary.tsv
  awk '/freq .*THz.*cm-1/{v=$(NF-1);if(v!~/^-?[0-9]+[.][0-9]+$/)exit 1;print v;n++} END{if(n!=21)exit 1}' ph.out >freq.txt || { echo 'Missing 21 frequencies';exit 8; }
  cd "$run"
 done
 paste "$v8/$q-cpu/freq.txt" "$q-v9/freq.txt" "$q-v10/freq.txt" | awk -v q="$q" '
 BEGIN{print "mode\tcpu_cm-1\tv9_cm-1\tv10_cm-1\td_cpu10\td_9_10"}
 function abs(x){return x<0?-x:x}
 {if(NF!=3 || $1!~/^-?[0-9]+[.][0-9]+$/)bad=1
  a=abs($1-$3);b=abs($2-$3);if(a>ma)ma=a;if(b>mb)mb=b
  printf "%d\t%s\t%s\t%s\t%.7f\t%.7f\n",NR,$1,$2,$3,a,b}
 END{print q,"max abs cm^-1 vs CPU",ma+0,"vs V9",mb+0 >"/dev/stderr"
 if(NR!=21 || bad || ma>0.100000001 || mb>0.100000001)exit 9}' >"$q-frequencies.tsv" || { echo "FAIL $q frequencies";exit 9; }
done
cat summary.tsv
awk 'NR>1{if($2=="v9")c[$1]=$3;else d[$1]=$3}END{for(q in c){printf "%s V9/V10 %.4fx\n",q,c[q]/d[q];a+=c[q];b+=d[q]}printf "Combined PH V9/V10 %.4fx\n",a/b}' summary.tsv
echo "PASS_V10_AGLI3H3 $run"
