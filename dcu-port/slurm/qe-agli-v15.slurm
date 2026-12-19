#!/bin/bash -l
#SBATCH -J AgLi3H3-V15
#SBATCH -p wzhdnormal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --gres=dcu:1
#SBATCH -t 04:00:00
#SBATCH -o AgLi3H3-v15-%j.log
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
run=$(mktemp -d "$PWD/ag-v15-$SLURM_JOB_ID.XXXXXX")
echo "WORK=$run"
hostname
v10="$HOME/ag-v10-51504172.eI3bog"
test -x "$v10/ph.x" && test -s "$v10/ph.link" || { echo "Missing $v10";exit 1; }
v12="$HOME/ag-v12-51545018.d1BssC"
test -x "$v12/ph.x" && test -s "$v12/ph.link" || { echo "Missing $v12";exit 1; }
export V12_GROUP=even
cp -a "$v8"/{pseudo,scf.in,X.in} "$run/"
cd "$run"
trap 'echo "Stopped at line $LINENO in $PWD"' ERR
export LC_ALL=C FC=$(command -v gfortran)
export QE_DCU_TEST=0 QE_V6_CHECK=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
r=${ROCM_PATH:?}
export LD_LIBRARY_PATH="$run:$v12:$v10:$v8:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
cat >cg15.cpp <<'CPP'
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
#define OK(expr) do{int rc=int(expr);if(rc){fprintf(stderr,"V8_FATAL %s %d\n",#expr,rc);std::exit(73);}}while(0)
using Z=hipfftDoubleComplex;
static_assert(sizeof(Z)==16,"complex ABI");
struct Bands15{int id[32];};
__global__ void scatter(int count,int n,int g,const int* map,const Z*p,Z*w,Bands15 bands){
 LOOP(count) {w[(i/n)*g+map[i%n]]=p[bands.id[i/n]*n+i%n];}
}
__global__ void product(int count,int g,Z*w,const double*v){
 LOOP(count) {double f=v[i%g];w[i].x*=f;w[i].y*=f;}
}
__global__ void gather(int count,int n,int g,const int*map,const Z*w,Z*p,Bands15 bands){
 LOOP(count) {Z a=w[(i/n)*g+map[i%n]];int s=bands.id[i/n]*n+i%n;p[s].x=a.x/g;p[s].y=a.y/g;}
}
template<class T> void alloc(T*&p,size_t n){OK(hipMalloc((void**)&p,n*sizeof(T)));}
#include <cmath>
#ifdef MOCK
#define DEV inline
#define BATCH(fn,N,...) for(int ib=0;ib<(N);++ib)fn(ib,__VA_ARGS__)
#define BLOCK int ib,
#define START int lane=0,stride=1;
DEV Z reduce5(Z a){return a;}
#else
#define DEV __device__ inline
#define BATCH(fn,N,...) fn<<<N,128>>>(__VA_ARGS__); OK(hipGetLastError())
#define BLOCK
#define START int ib=blockIdx.x,lane=threadIdx.x,stride=128;
DEV Z reduce5(Z a){
 __shared__ Z v5[128];
 int t=threadIdx.x;v5[t]=a;__syncthreads();
 for(int s=64;s;s/=2){if(t<s){v5[t].x+=v5[t+s].x;v5[t].y+=v5[t+s].y;}__syncthreads();}
 return v5[0];
}
#endif
DEV Z plus5(Z a,Z b){return Z{a.x+b.x,a.y+b.y};}
DEV Z scale5(Z a,double b){return Z{a.x*b,a.y*b};}
DEV Z times5(Z a,Z b){return Z{a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}
DEV double dot5(Z a,Z b){return a.x*b.x+a.y*b.y;}
__global__ void proj5(BLOCK int n,int p,Z*u,Z*x,Z*c,Bands15 bands){
 START
 Z a={0,0};
 for(int i=lane;i<n;i+=stride){
  Z b=u[(ib%p)*n+i];b.y=-b.y;
  a=plus5(a,times5(b,x[bands.id[ib/p]*n+i]));
 }
 a=reduce5(a);if(!lane)c[ib]=a;
}
__global__ void coeff5(int count,int p,int r,Z*c,Z*f,double*d,double*q,double*e,double alpha,Bands15 bands){
 LOOP(count){
  int j=i%p,b=i/p;
  Z a={0,0};
  if(j<r){for(int l=0;l<r;l++)a=plus5(a,scale5(c[b*p+l],d[j+l*r]-e[bands.id[b]]*q[j+l*r]));}
  else a=scale5(c[i],alpha);
  f[i]=a;
 }
}
__global__ void finish5(int count,int n,int p,Z*u,Z*x,Z*y,Z*f,double*t,double*e,Z*rhs,Bands15 bands){
 LOOP(count){
  int j=i%n,b=i/n,s=bands.id[b]*n+j;
  Z a=plus5(y[s],scale5(x[s],t[j]-e[bands.id[b]]));
  for(int l=0;l<p;l++)a=plus5(a,times5(u[j+l*n],f[b*p+l]));
  y[s]=rhs?plus5(a,scale5(rhs[s],-1)):a;
 }
}
__global__ void dir5(BLOCK int n,Z*g,Z*h,double*pre,double*rho,double tol,int iter){
 START
 int off=ib*n;
 if(iter && rho[ib]<=0)return;
 Z a={0,0};
 for(int i=off+lane;i<off+n;i+=stride)a.x+=dot5(g[i],g[i])*pre[i];
 double r=reduce5(a).x;
 double b=iter?r/rho[ib]:0;
#ifndef MOCK
 __syncthreads();
#endif
 if(!lane)rho[ib]=r<0?NAN:(r<tol*tol?-r:r);
 for(int i=off+lane;i<off+n;i+=stride){
  Z z=scale5(g[i],-pre[i]);
  if(iter)z=plus5(z,scale5(h[i],b));
  h[i]=r<tol*tol?Z{0,0}:z;
 }
}
__global__ void step5(BLOCK int n,Z*h,Z*y,Z*x,Z*g,double*rho){
 START
 if(rho[ib]<=0)return;
 int off=ib*n;
 Z a={0,0};
 for(int i=off+lane;i<off+n;i+=stride){a.x+=dot5(h[i],g[i]);a.y+=dot5(h[i],y[i]);}
 a=reduce5(a);
 double lambda=-a.x/a.y;
 for(int i=off+lane;i<off+n;i+=stride){
  x[i]=plus5(x[i],scale5(h[i],lambda));g[i]=plus5(g[i],scale5(y[i],lambda));
 }
}
static int solves5,ops5;
static long long traffic5;
static double wall5;
static long long full15,used15;
static void report5(){fprintf(stderr,"V15_BATCH full_fft=%lld used_fft=%lld saved_fft=%lld\n",full15,used15,full15-used15);fprintf(stderr,"V8_STATS solves=%d operator_calls=%d bytes=%lld seconds=%.6f\n",solves5,ops5,traffic5,wall5);}
template<class T>void send5(T*to,const T*from,int count){
 OK(hipMemcpy(to,from,count*sizeof(T),hipMemcpyHostToDevice));traffic5+=count*sizeof(T);
}
extern "C" void run5(int n,int m,int r,int k,int grid,const int*map,const double*v,const double*t,const double*pre,const double*e,const Z*b,Z*x,const Z*u,const double*d,const double*q,double alpha,double tol,int*it,double*err){
 using Clock=std::chrono::steady_clock;
 auto start=Clock::now();
 static Z *U,*X,*B,*G,*H,*Y,*W,*C,*F;
 static double *T,*E,*P,*V,*D,*Q,*R;
 static int *I;
 static hipfftHandle plan5[33]; static bool built[33]={};
 static std::vector<double> cached;
 if(!X){
  hipDeviceProp_t dev{};OK(hipGetDeviceProperties(&dev,0));
  fprintf(stderr,"V8_DEVICE %s %s\n",dev.name,dev.gcnArchName);
  alloc(X,16384*32);alloc(B,16384*32);alloc(G,16384*32);alloc(H,16384*32);alloc(Y,16384*32);
  alloc(W,grid*32);alloc(U,16384*160);alloc(C,160*32);alloc(F,160*32);
  alloc(I,16384);alloc(P,16384*32);alloc(T,16384);alloc(V,grid);alloc(E,32);alloc(R,32);alloc(D,128*128);alloc(Q,128*128);
  std::atexit(report5);
 }
 int nm=n*m,p=r+k;
 if(cached.empty()||memcmp(cached.data(),v,grid*8)){send5(V,v,grid);cached.assign(v,v+grid);}
 send5(I,map,n);send5(T,t,n);send5(P,pre,nm);send5(E,e,m);send5(X,x,nm);send5(B,b,nm);
 send5(U,u,n*p);send5(D,d,r*r);send5(Q,q,r*r);
 Bands15 bands{};
 for(int j=0;j<m;j++)bands.id[j]=j;
 int active=m,total=0;
 for(int iter=0;iter<400;iter++){
 if(!built[active]){
  int dim[]={48,48,48};
  OK(hipfftPlanMany(&plan5[active],3,dim,dim,1,grid,dim,1,grid,HIPFFT_Z2Z,active));built[active]=true;
 }
  full15+=2*m;used15+=2*active;
  int na=n*active;
  Z*src=iter?H:X;Z*dst=iter?Y:G;
  OK(hipMemset(W,0,grid*active*16));
  RUN(scatter,na,na,n,grid,I,src,W,bands);
  OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_BACKWARD));
  RUN(product,grid*active,grid*active,grid,W,V);
  OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_FORWARD));
  RUN(gather,na,na,n,grid,I,W,dst,bands);
  BATCH(proj5,p*active,n,p,U,src,C,bands);
  RUN(coeff5,p*active,p*active,p,r,C,F,D,Q,E,alpha,bands);
  RUN(finish5,na,na,n,p,U,src,dst,F,T,E,iter?nullptr:B,bands);
  if(iter){BATCH(step5,m,n,H,Y,X,G,R);}
  BATCH(dir5,m,n,G,H,P,R,tol,iter);
  ++ops5;total+=active;active=0;
  double rho[32];OK(hipMemcpy(rho,R,m*8,hipMemcpyDeviceToHost));traffic5+=m*8;
  for(int j=0;j<m;j++){
   if(!std::isfinite(rho[j]))std::abort();
   if(rho[j]>0)bands.id[active++]=j;
  }
  if(!active){
   OK(hipMemcpy(x,X,nm*16,hipMemcpyDeviceToHost));traffic5+=nm*16;
   *it=total/m;*err=0;for(int j=0;j<m;j++)*err=std::fmax(*err,std::sqrt(-rho[j]));++solves5;wall5+=std::chrono::duration<double>(Clock::now()-start).count();return;
  }
 }
 fprintf(stderr,"V8_CG_NOT_CONVERGED\n");std::exit(74);
}
CPP
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" cg15.cpp -L"$r/lib" -L"$r/hip/lib" -lhipfft -o libcg15.so
sed -E "s|[^ ]+/libcg8.so |$run/libcg15.so |;s|-o $v12/ph.x |-o $run/ph.x |" "$v12/ph.link" >"$run/ph.link"
grep -Fq -- "-o $run/ph.x " "$run/ph.link"
grep -Fq "$run/libcg15.so " "$run/ph.link"
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph.link")
test -x "$run/ph.x"
mkdir -p scf/tmp
cd scf
timeout 1200 "$base/build/bin/pw.x" -in ../scf.in >pw.out 2>&1 || { tail -50 pw.out;exit 1; }
grep -q 'JOB DONE' pw.out && grep -q 'convergence has been achieved' pw.out || { tail -40 pw.out;exit 2; }
grep -Ei '^!|PWSCF +:|FFT dimensions|number of k points' pw.out
cd "$run"
printf 'q\tmode\tph_seconds\tvloc_s\tfftw_s\tcg_s\n' >summary.tsv
printf 'mode\tsolves\toperators\tcg_bytes\tcg_internal_s\n' >traffic.tsv
for q in X;do
 for mode in v12 v15; do
  bin="$v12"
  if [ "$mode" = v15 ];then bin=$run;fi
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
  grep -Eq '^V10_STATS calls=[1-9]' ph.out && grep -q V10_CHECK ph.out || exit 8
  if [ "$mode" = v15 ];then
   awk '/^V15_BATCH /{print;gsub(/[a-z_]+=/,"");if($2!=$3+$4||$3<=0||$4<=0)exit 1;printf "FFT reduction %.3f%%\n",100*$4/$2;n++}END{if(n!=1)exit 1}' ph.out | tee ../batch.txt || exit 14
   grep -q 'V12_CHECK bare' ph.out && grep -q 'V12_CHECK loc' ph.out || exit 11
   awk '$1=="V12_DCU_K"{if($2%2 || $2<2 || $2>12)exit 1;seen[$2]=1}END{for(i=2;i<=12;i+=2)if(!seen[i])exit 1}' ph.out || exit 12
  fi
  grep -E 'V12_CHECK|V12_DCU_K|V10_CHECK|^V(8|9|10)_(DEVICE|STATS)|PHONON +:|^ +(cgsolve|symdvscf|vloc_psi|dvqpsi_us|dv_of_drho|fftw) +:' ph.out
  awk -v m=$mode '/^V8_STATS /{gsub(/[a-z_]+=/,"");print m"\t"$2"\t"$3"\t"$4"\t"$5;n++}END{if(n!=1)exit 1}' ph.out >>../traffic.tsv
  awk -v q=$q -v m=$mode -v t=$dt '$1~/^(vloc_psi|fftw|cgsolve)$/ && $2==":" && $5~/^[0-9]+[.][0-9]+s$/ && $6=="WALL"{a[$1]=$5+0}END{if(!("vloc_psi" in a)||!("fftw" in a)||!("cgsolve" in a))exit 10;printf "%s\t%s\t%.4f\t%.2f\t%.2f\t%.2f\n",q,m,t/1e9,a["vloc_psi"],a["fftw"],a["cgsolve"]}' ph.out >>../summary.tsv
  awk '/freq .*THz.*cm-1/{v=$(NF-1);if(v!~/^-?[0-9]+[.][0-9]+$/)exit 1;print v;n++} END{if(n!=21)exit 1}' ph.out >freq.txt || { echo 'Missing 21 frequencies';exit 8; }
  cd "$run"
 done
 paste "$v8/$q-cpu/freq.txt" "$q-v12/freq.txt" "$q-v15/freq.txt" | awk -v q="$q" '
 BEGIN{print "mode\tcpu_cm-1\tv12_cm-1\tv15_cm-1\td_cpu15\td_12_15"}
 function abs(x){return x<0?-x:x}
 {if(NF!=3 || $1!~/^-?[0-9]+[.][0-9]+$/)bad=1
  a=abs($1-$3);b=abs($2-$3);if(a>ma)ma=a;if(b>mb)mb=b
  printf "%d\t%s\t%s\t%s\t%.7f\t%.7f\n",NR,$1,$2,$3,a,b}
 END{print q,"max abs cm^-1 vs CPU",ma+0,"vs V12",mb+0 >"/dev/stderr"
 if(NR!=21 || bad || ma>0.100000001 || mb>0.100000001)exit 9}' >"$q-frequencies.tsv" || { echo "FAIL $q frequencies";exit 9; }
done
for m in v12 v15;do
 awk '/<PARTIAL_DYN>/{p=1;next}/<\/PARTIAL_DYN>/{p=0;exit}p{for(i=1;i<=NF;i++){
 if($i!~/^[+-]?[0-9]+[.][0-9]+([Ee][+-]?[0-9]+)?$/)exit 1; print $i;n++}}
 END{if(n!=882 || p)exit 1}' "X-$m/tmp/_ph0/AgLi3H3.phsave/dynmat.1.1.xml" >"$m.dat"
done
paste v12.dat v15.dat | awk 'NR%2{r=$1-$2;next}{i=$1-$2;e=sqrt(i*i+r*r);if(e>mx)mx=e}
END{print "V15_MATRIX_MAX",mx+0;if(NR!=882||mx>=1e-7)exit 13}' | tee matrix-check.txt
cat summary.tsv traffic.tsv
awk 'NR>1{if($2=="v12")c[$1]=$3;else d[$1]=$3}END{for(q in c){printf "%s V12/V15 %.4fx\n",q,c[q]/d[q];a+=c[q];b+=d[q]}printf "Combined PH V12/V15 %.4fx\n",a/b}' summary.tsv
echo "PASS_V15_AGLI3H3 $run"
