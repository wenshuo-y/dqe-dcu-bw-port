#!/bin/bash -l
#SBATCH -J AgLi3H3-V9
#SBATCH -p wzhdnormal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --gres=dcu:1
#SBATCH -t 04:00:00
#SBATCH -o AgLi3H3-v9-%j.log
set -eo pipefail
module purge
module load apps/git/2.30.2 compiler/gcc/12.2.0 compiler/cmake/3.25.0 mathlib/lapack/gnu/3.8.0 compiler/dtk/26.10
base="$HOME/QE-Z100SM-v1/run-51472485.zvh4lE"
test -x "$base/build/bin/ph.x" || { echo "Missing $base/build";exit 1; }
cd "$SLURM_SUBMIT_DIR"
v8="${V8_DIR:-$HOME/Ag-v8/AgLi3H3-51481883.5Hktda}"
for file in ph.x wrap8.o libcg8.so wrap6.o libsym6.so G.in X.in scf.in G-cpu/freq.txt X-cpu/freq.txt; do
 test -s "$v8/$file" || { echo "Missing $v8/$file"; exit 1; }
done
run=$(mktemp -d "$PWD/ag-v9-$SLURM_JOB_ID.XXXXXX")
echo "WORK=$run"
hostname
cp -a "$v8"/{pseudo,scf.in,G.in,X.in} "$run/"
cd "$run"
trap 'echo "Stopped at line $LINENO in $PWD"' ERR
export LC_ALL=C FC=$(command -v gfortran)
export QE_DCU_TEST=0 QE_V6_CHECK=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
r=${ROCM_PATH:?}
export LD_LIBRARY_PATH="$run:$v8:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
cat >fft9.cpp <<'CPP'
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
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
  OK(hipMemcpy(field,f,grid,hipMemcpyHostToDevice));
  RUN(multiply9,G*m,G*m,e->wave,field,work);
  OK(hipfftExecZ2Z(plan[m],work,work,HIPFFT_FORWARD));
  OK(hipMemset(buf,0,bytes));
  RUN(pack9,h*m,h*m,h,ld,idx,work,buf);
  OK(hipMemcpy(out,buf,bytes,hipMemcpyDeviceToHost));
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
CPP
cat >fft9.f90 <<'F90'
module batch9
 use iso_c_binding
 use ieee_arithmetic
 use fft_base, only:dffts
 use wvfct, only:npwx,nbnd
 use klist, only:ngk,igk_k
 use qpoint, only:ikks,ikqs
 use control_flags,only:gamma_only
 use noncollin_module,only:npol
 use lsda_mod,only:nspin
 use uspp,only:okvan
 implicit none
 interface
 subroutine batch(mode,ld,m,n,h,a,b,psi,f,out,w) bind(C,name="batch9_run")
 import
 integer(c_int),value::mode,ld,m,n,h
 integer(c_int)::a(*),b(*)
 complex(c_double_complex)::psi(*),f(*),out(*)
 real(c_double),value::w
 end subroutine
 end interface
contains
 subroutine go(mode,ik,m,psi,f,out,w)
 integer mode,ik,m,k,l,n,h
 complex(8) psi(*),f(*),out(*)
 real(8) w
 if(gamma_only.or.nspin/=1.or.npol/=1.or.okvan.or.dffts%has_task_groups)error stop 'V9 serial NC only'
 if(dffts%nnr/=110592.or.dffts%nr1/=48.or.dffts%nr2/=48.or.dffts%nr3/=48.or.dffts%nr1x/=48.or.dffts%nr2x/=48)error stop 'V9 grid'
 k=ikks(ik);l=ikqs(ik);n=ngk(k);h=ngk(l)
 if(min(n,h,m)<1.or.max(n,h)>npwx.or.npwx>16384.or.m>min(32,nbnd))error stop 'V9 dimensions'
 call batch(mode,npwx,m,n,h,dffts%nl(igk_k(1:n,k))-1,dffts%nl(igk_k(1:h,l))-1,psi,f,out,w)
 end subroutine
 subroutine check9(tag,x,y)
 character(*) tag
 complex(8) x(:),y(:)
 real(8) e,s
 e=maxval(abs(x-y));s=maxval(abs(y))
 write(0,*) 'V9_CHECK ',tag,e,s
 if(.not.all(ieee_is_finite(abs(x))).or..not.all(ieee_is_finite(abs(y))).or.e>1d-12+1d-10*s)error stop 'V9 mismatch'
 end subroutine
end module
subroutine pot9(ik,m,v,p,y)
 use batch9
 use apply_dpot_mod,only:apply_dpot_bands
 implicit none
 integer ik,m
 complex(8) v(dffts%nnr,1),p(npwx,m),y(npwx,m)
 complex(8),allocatable::ref(:,:)
 logical,save::first=.true.
 call start_clock('apply_dpot_b')
 call go(0,ik,m,p,v,y,0d0)
 call stop_clock('apply_dpot_b')
 if(first)then
  allocate(ref(npwx,m));ref=0
  call apply_dpot_bands(ik,m,v,p,ref)
  call check9('pot',reshape(y,[npwx*m]),reshape(ref,[npwx*m]))
  first=.false.
 endif
end subroutine
subroutine rho9(y,weight,ik,db,x,firstband)
 use batch9
 use cell_base,only:omega
 use wavefunctions,only:evc
 use control_lr,only:nbnd_occ
 use incdrhoscf_mod,only:incdrhoscf
 use uspp_param,only:nhm
 use ions_base,only:nat
 implicit none
 integer ik,m
 integer,optional::firstband
 real(8) weight
 complex(8) y(dffts%nnr),db(nhm*(nhm+1)/2,nat),x(npwx,nbnd)
 complex(8),allocatable::ref(:),tmp(:,:)
 logical,save::first=.true.
 if(present(firstband))then
  if(firstband/=1)error stop 'V9 band range'
 endif
 if(first)then
  allocate(ref(size(y)),tmp(size(db,1),nat));ref=y;tmp=db
  call incdrhoscf(ref,weight,ik,tmp,x)
 endif
 call start_clock('incdrhoscf')
 m=nbnd_occ(ikks(ik))
 call go(1,ik,m,evc,x,y,2d0*weight/omega)
 call addusdbec(ik,weight,x,db)
 call stop_clock('incdrhoscf')
 if(first)then
  call check9('rho',y,ref)
  first=.false.
 endif
end subroutine
F90
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" fft9.cpp -L"$r/lib" -L"$r/hip/lib" -lhipfft -o libfft9.so
mods=()
while IFS= read -r d;do mods+=("-I$d");done < <(find "$base/build" -name '*.mod' -printf '%h\n'|sort -u)
"$FC" -O2 -ffree-line-length-none "${mods[@]}" -c fft9.f90 -o fft9.o
a=__apply_dpot_mod_MOD_apply_dpot_bands
b=__incdrhoscf_mod_MOD_incdrhoscf
objcopy --redefine-sym pot9_=__wrap_$a --redefine-sym rho9_=__wrap_$b --redefine-sym $a=__real_$a --redefine-sym $b=__real_$b fft9.o wrap9.o
f="$base/build/PHonon/CMakeFiles/qe_phonon_ph_exe.dir/link.txt"
sed "s|-o ../bin/ph.x |-Wl,--wrap=cgsolve_all_,--wrap=symdvscf_,--wrap=$a,--wrap=$b $run/wrap9.o $run/libfft9.so $v8/wrap8.o $v8/libcg8.so $v8/wrap6.o $v8/libsym6.so -o $run/ph.x |g" "$f" > "$run/ph.link"
grep -Fq -- "-o $run/ph.x " "$run/ph.link"
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph.link")
mkdir -p scf/tmp
cd scf
timeout 1200 "$base/build/bin/pw.x" -in ../scf.in >pw.out 2>&1 || { tail -50 pw.out;exit 1; }
grep -q 'JOB DONE' pw.out && grep -q 'convergence has been achieved' pw.out || { tail -40 pw.out;exit 2; }
grep -Ei '^!|PWSCF +:|FFT dimensions|number of k points' pw.out
cd "$run"
printf 'q\tmode\tph_seconds\tpot_wall_s\trho_wall_s\tqe_fftw_wall_s\n' >summary.tsv
for q in G X;do
 order='v8 v9'
 if [ "$q" = X ];then order='v9 v8';fi
 for mode in $order; do
  bin="$v8"
  if [ "$mode" = v9 ];then bin=$run;fi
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
  if [ "$q" = G ];then grep -Eq '^V6_STATS calls=[1-9]' ph.out || exit 7;fi
  if [ "$mode" = v9 ];then
   grep -Eq '^V9_STATS pot=[1-9][0-9]* rho=[1-9]' ph.out && grep -q 'V9_CHECK pot' ph.out && grep -q 'V9_CHECK rho' ph.out || { echo 'V9 verification missing'; exit 8; }
  fi
  grep -E 'V8_DIM|V9_CHECK|^V[689]_(DEVICE|STATS)|PHONON +:|^ +(apply_dpot_b|incdrhoscf|fftw|cgsolve|symdvscf) +:' ph.out
  awk -v q=$q -v m=$mode -v t=$dt '$1~/^(apply_dpot_b|incdrhoscf|fftw)$/ && $2==":"{if($5~/^[0-9]+[.][0-9]+s$/ && $6=="WALL")a[$1]=$5+0}END{if(!("apply_dpot_b" in a)||!("incdrhoscf" in a)||!("fftw" in a))exit 10;printf "%s\t%s\t%.4f\t%.2f\t%.2f\t%.2f\n",q,m,t/1e9,a["apply_dpot_b"],a["incdrhoscf"],a["fftw"]}' ph.out >>../summary.tsv
  awk '/freq .*THz.*cm-1/{v=$(NF-1);if(v!~/^-?[0-9]+[.][0-9]+$/)exit 1;print v;n++} END{if(n!=21)exit 1}' ph.out >freq.txt || { echo 'Missing 21 frequencies';exit 8; }
  cd "$run"
 done
 paste "$v8/$q-cpu/freq.txt" "$q-v8/freq.txt" "$q-v9/freq.txt" | awk -v q="$q" '
 BEGIN{print "mode\tcpu_cm-1\tv8_cm-1\tv9_cm-1\td_cpu9\td_89"}
 function abs(x){return x<0?-x:x}
 {if(NF!=3 || $1!~/^-?[0-9]+[.][0-9]+$/)bad=1
  a=abs($1-$3);b=abs($2-$3);if(a>ma)ma=a;if(b>mb)mb=b
  printf "%d\t%s\t%s\t%s\t%.7f\t%.7f\n",NR,$1,$2,$3,a,b}
 END{print q,"max abs cm^-1 vs CPU",ma+0,"vs V8",mb+0 >"/dev/stderr"
 if(NR!=21 || bad || ma>0.100000001 || mb>0.100000001)exit 9}' >"$q-frequencies.tsv" || { echo "FAIL $q frequencies";exit 9; }
done
cat summary.tsv
awk 'NR>1{if($2=="v8")c[$1]=$3;else d[$1]=$3}END{for(q in c){printf "%s V8/V9 %.4fx\n",q,c[q]/d[q];a+=c[q];b+=d[q]}printf "Combined PH V8/V9 %.4fx\n",a/b}' summary.tsv
echo "PASS_V9_AGLI3H3 $run"
