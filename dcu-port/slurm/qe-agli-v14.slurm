#!/bin/bash -l
#SBATCH -J AgLi3H3-V14
#SBATCH -p wzhdnormal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --gres=dcu:1
#SBATCH -t 04:00:00
#SBATCH -o AgLi3H3-v14-%j.log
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
run=$(mktemp -d "$PWD/ag-v14-$SLURM_JOB_ID.XXXXXX")
echo "WORK=$run"
hostname
v10="$HOME/ag-v10-51504172.eI3bog"
test -x "$v10/ph.x" && test -s "$v10/ph.link" || { echo "Missing $v10";exit 1; }
v12="$HOME/ag-v12-51545018.d1BssC"
test -x "$v12/ph.x" && test -s "$v12/ph.link" || { echo "Missing $v12";exit 1; }
v13="$HOME/ag-v13-51558040.oVH0ex"
test -x "$v13/ph.x" || { echo "Missing $v13/ph.x";exit 1; }
export V12_GROUP=even
cp -a "$v8"/{pseudo,scf.in,X.in} "$run/"
cd "$run"
trap 'echo "Stopped at line $LINENO in $PWD"' ERR
export LC_ALL=C FC=$(command -v gfortran)
export QE_DCU_TEST=0 QE_V6_CHECK=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
r=${ROCM_PATH:?}
export LD_LIBRARY_PATH="$run:$v12:$v10:$v8:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
cat >cg14.cpp <<'CPP'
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
__global__ void scatter(int count,int n,int g,const int* map,const Z*p,Z*w){
 LOOP(count) {w[(i/n)*g+map[i%n]]=p[i];}
}
__global__ void product(int count,int g,Z*w,const double*v){
 LOOP(count) {double f=v[i%g];w[i].x*=f;w[i].y*=f;}
}
__global__ void gather(int count,int n,int g,const int*map,const Z*w,Z*p){
 LOOP(count) {Z a=w[(i/n)*g+map[i%n]];p[i].x=a.x/g;p[i].y=a.y/g;}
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
__global__ void proj5(BLOCK int n,int p,Z*u,Z*x,Z*c){
 START
 Z a={0,0};
 for(int i=lane;i<n;i+=stride){
  Z b=u[(ib%p)*n+i];b.y=-b.y;
  a=plus5(a,times5(b,x[(ib/p)*n+i]));
 }
 a=reduce5(a);if(!lane)c[ib]=a;
}
__global__ void coeff5(int count,int p,int r,Z*c,Z*f,double*d,double*q,double*e,double alpha){
 LOOP(count){
  int j=i%p,b=i/p;
  Z a={0,0};
  if(j<r){for(int l=0;l<r;l++)a=plus5(a,scale5(c[b*p+l],d[j+l*r]-e[b]*q[j+l*r]));}
  else a=scale5(c[i],alpha);
  f[i]=a;
 }
}
__global__ void finish5(int count,int n,int p,Z*u,Z*x,Z*y,Z*f,double*t,double*e,Z*rhs){
 LOOP(count){
  int j=i%n,b=i/n;
  Z a=plus5(y[i],scale5(x[i],t[j]-e[b]));
  for(int l=0;l<p;l++)a=plus5(a,times5(u[j+l*n],f[b*p+l]));
  y[i]=rhs?plus5(a,scale5(rhs[i],-1)):a;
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
static int hits13; static long long saved13;
static int solves5,ops5;
static long long traffic5;
static double wall5;
using Wall14=std::chrono::steady_clock;
static double sec14[13];
static int cnt14[13];
static const char*name14[]={"clear_scatter","inverse_fft","local_product","forward_fft","gather","projection","coefficients","backproject_kinetic","step_update","direction_residual","basis_lookup","rho_blocking","solution_copy"};
#ifdef MOCK
static Wall14::time_point ev14[11];
static void init14(){}
static void mark14(int i){ev14[i]=Wall14::now();}
#else
static hipEvent_t ev14[11];
static void init14(){for(auto &e:ev14)OK(hipEventCreate(&e));}
static void mark14(int i){OK(hipEventRecord(ev14[i],0));}
#endif
static void host14(int i,Wall14::time_point t){
 sec14[i]+=std::chrono::duration<double>(Wall14::now()-t).count();++cnt14[i];
}
static void collect14(int iter){
#ifndef MOCK
 OK(hipEventSynchronize(ev14[10]));
#endif
 for(int j=0;j<10;++j){
  if(j==8&&!iter)continue;
#ifdef MOCK
  sec14[j]+=std::chrono::duration<double>(ev14[j+1]-ev14[j]).count();
#else
  float ms=0;OK(hipEventElapsedTime(&ms,ev14[j],ev14[j+1]));sec14[j]+=ms*.001;
#endif
  ++cnt14[j];
 }
}
static void dump14(){
#ifdef MOCK
 FILE*f=fopen("profile_smoke.tsv","w");
 const char*device="MOCK";
#else
 FILE*f=fopen("profile.tsv","w");
 const char*device="HIP";
#endif
 if(!f)std::abort();
 fprintf(f,"domain\tstage\tseconds\tcalls\n");
 for(int i=0;i<13;i++)fprintf(f,"%s\t%s\t%.9f\t%d\n",i<10?device:"HOST",name14[i],sec14[i],cnt14[i]);
 if(fclose(f))std::abort();
}
static void report5(){dump14();fprintf(stderr,"V13_CACHE hits=%d misses=%d saved_bytes=%lld\n",hits13,solves5-hits13,saved13);fprintf(stderr,"V8_STATS solves=%d operator_calls=%d bytes=%lld seconds=%.6f\n",solves5,ops5,traffic5,wall5);}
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
  alloc(W,grid*32);alloc(C,160*32);alloc(F,160*32);
  alloc(I,16384);alloc(P,16384*32);alloc(T,16384);alloc(V,grid);alloc(E,32);alloc(R,32);alloc(D,128*128);alloc(Q,128*128);
  init14();std::atexit(report5);
 }
 if(!built[m]){
  int dim[]={48,48,48};
  OK(hipfftPlanMany(&plan5[m],3,dim,dim,1,grid,dim,1,grid,HIPFFT_Z2Z,m));built[m]=true;
 }
 int nm=n*m,p=r+k;
 if(cached.empty()||memcmp(cached.data(),v,grid*8)){send5(V,v,grid);cached.assign(v,v+grid);}
 send5(I,map,n);send5(T,t,n);send5(P,pre,nm);send5(E,e,m);send5(X,x,nm);send5(B,b,nm);
 // U is read-only during the solve. Reuse only bit-identical packed data.
 static std::vector<Z> host[6];
 static Z* devU[6]={};
 static int next=0;
 auto tm14=Clock::now();int slot=0;
 for(;slot<6;++slot)
  if(host[slot].size()==size_t(n*p)&&!memcmp(host[slot].data(),u,n*p*sizeof(Z)))break;
 host14(10,tm14);
 if(slot==6){
  slot=next;next=(next+1)%6;
  if(!devU[slot])alloc(devU[slot],16384*160);
  host[slot].assign(u,u+n*p);
  send5(devU[slot],u,n*p);
 }else{++hits13;saved13+=n*p*sizeof(Z);}
 U=devU[slot];send5(D,d,r*r);send5(Q,q,r*r);
 int active=m,total=0;
 for(int iter=0;iter<400;iter++){
  Z*src=iter?H:X;Z*dst=iter?Y:G;
  mark14(0);
  OK(hipMemset(W,0,grid*m*16));
  RUN(scatter,nm,nm,n,grid,I,src,W);
  mark14(1);
  OK(hipfftExecZ2Z(plan5[m],W,W,HIPFFT_BACKWARD));
  mark14(2);
  RUN(product,grid*m,grid*m,grid,W,V);
  mark14(3);
  OK(hipfftExecZ2Z(plan5[m],W,W,HIPFFT_FORWARD));
  mark14(4);
  RUN(gather,nm,nm,n,grid,I,W,dst);
  mark14(5);
  BATCH(proj5,p*m,n,p,U,src,C);
  mark14(6);
  RUN(coeff5,p*m,p*m,p,r,C,F,D,Q,E,alpha);
  mark14(7);
  RUN(finish5,nm,nm,n,p,U,src,dst,F,T,E,iter?nullptr:B);
  mark14(8);
  if(iter){BATCH(step5,m,n,H,Y,X,G,R);}
  mark14(9);
  BATCH(dir5,m,n,G,H,P,R,tol,iter);
  mark14(10);
  ++ops5;total+=active;active=0;
  tm14=Clock::now();double rho[32];OK(hipMemcpy(rho,R,m*8,hipMemcpyDeviceToHost));traffic5+=m*8;host14(11,tm14);collect14(iter);
  for(int j=0;j<m;j++){
   if(!std::isfinite(rho[j]))std::abort();
   if(rho[j]>0)++active;
  }
  if(!active){
   tm14=Clock::now();OK(hipMemcpy(x,X,nm*16,hipMemcpyDeviceToHost));traffic5+=nm*16;host14(12,tm14);
   *it=total/m;*err=0;for(int j=0;j<m;j++)*err=std::fmax(*err,std::sqrt(-rho[j]));++solves5;wall5+=std::chrono::duration<double>(Clock::now()-start).count();return;
  }
 }
 fprintf(stderr,"V8_CG_NOT_CONVERGED\n");std::exit(74);
}
CPP
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" cg14.cpp -L"$r/lib" -L"$r/hip/lib" -lhipfft -o libcg14.so
sed -E "s|[^ ]+/libcg8.so |$run/libcg14.so |;s|-o $v12/ph.x |-o $run/ph.x |" "$v12/ph.link" >"$run/ph.link"
grep -Fq -- "-o $run/ph.x " "$run/ph.link"
grep -Fq "$run/libcg14.so " "$run/ph.link"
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
 for mode in v12 v13 v14; do
  bin="$v12"
  if [ "$mode" = v13 ];then bin=$v13;fi
  if [ "$mode" = v14 ];then bin=$run;fi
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
  if [ "$mode" != v12 ];then
   grep -E '^V13_CACHE hits=[1-9]' ph.out || exit 14
   grep -q 'V12_CHECK bare' ph.out && grep -q 'V12_CHECK loc' ph.out || exit 11
   awk '$1=="V12_DCU_K"{if($2%2 || $2<2 || $2>12)exit 1;seen[$2]=1}END{for(i=2;i<=12;i+=2)if(!seen[i])exit 1}' ph.out || exit 12
  fi
  grep -E 'V12_CHECK|V12_DCU_K|V10_CHECK|^V(8|9|10)_(DEVICE|STATS)|PHONON +:|^ +(cgsolve|symdvscf|vloc_psi|dvqpsi_us|dv_of_drho|fftw) +:' ph.out
  awk -v m=$mode '/^V8_STATS /{gsub(/[a-z_]+=/,"");print m"\t"$2"\t"$3"\t"$4"\t"$5;n++}END{if(n!=1)exit 1}' ph.out >>../traffic.tsv
  awk -v q=$q -v m=$mode -v t=$dt '$1~/^(vloc_psi|fftw|cgsolve)$/ && $2==":" && $5~/^[0-9]+[.][0-9]+s$/ && $6=="WALL"{a[$1]=$5+0}END{if(!("vloc_psi" in a)||!("fftw" in a)||!("cgsolve" in a))exit 10;printf "%s\t%s\t%.4f\t%.2f\t%.2f\t%.2f\n",q,m,t/1e9,a["vloc_psi"],a["fftw"],a["cgsolve"]}' ph.out >>../summary.tsv
  awk '/freq .*THz.*cm-1/{v=$(NF-1);if(v!~/^-?[0-9]+[.][0-9]+$/)exit 1;print v;n++} END{if(n!=21)exit 1}' ph.out >freq.txt || { echo 'Missing 21 frequencies';exit 8; }
  cd "$run"
 done
 for ver in 13 14;do
 paste "$v8/$q-cpu/freq.txt" "$q-v12/freq.txt" "$q-v$ver/freq.txt" | awk -v q="$q" -v ver="$ver" '
 BEGIN{print "mode\tcpu_cm-1\tv12_cm-1\tv"ver"_cm-1\td_cpu"ver"\td_12_"ver""}
 function abs(x){return x<0?-x:x}
 {if(NF!=3 || $1!~/^-?[0-9]+[.][0-9]+$/)bad=1
  a=abs($1-$3);b=abs($2-$3);if(a>ma)ma=a;if(b>mb)mb=b
  printf "%d\t%s\t%s\t%s\t%.7f\t%.7f\n",NR,$1,$2,$3,a,b}
 END{print q,"max abs cm^-1 vs CPU",ma+0,"vs V12",mb+0 >"/dev/stderr"
 if(NR!=21 || bad || ma>0.100000001 || mb>0.100000001)exit 9}' >"$q-v$ver-frequencies.tsv" || { echo "FAIL $q frequencies";exit 9; }
done
done
for m in v12 v13 v14;do
 awk '/<PARTIAL_DYN>/{p=1;next}/<\/PARTIAL_DYN>/{p=0;exit}p{for(i=1;i<=NF;i++){
 if($i!~/^[+-]?[0-9]+[.][0-9]+([Ee][+-]?[0-9]+)?$/)exit 1; print $i;n++}}
 END{if(n!=882 || p)exit 1}' "X-$m/tmp/_ph0/AgLi3H3.phsave/dynmat.1.1.xml" >"$m.dat"
done
for ver in 13 14;do
paste v12.dat v$ver.dat | awk -v ver=$ver 'NR%2{r=$1-$2;next}{i=$1-$2;e=sqrt(i*i+r*r);if(e>mx)mx=e}
END{print "V"ver"_MATRIX_MAX",mx+0;if(NR!=882||mx>=1e-7)exit 13}' | tee matrix-$ver.txt
done
cat summary.tsv traffic.tsv

cp X-v14/profile.tsv .
awk 'NR==FNR{if($1=="v14"){s=$2;o=$3}next}
 FNR>1{n++;if($1!=(n<=10?"HIP":"HOST") || $3!~/^[0-9]+[.][0-9]+$/ || $4!=(n==9?o-s:(n==11||n==13?s:o)))exit 15}
 END{if(n!=13||s<1||o<=s)exit 15}' traffic.tsv profile.tsv
cat profile.tsv
awk 'NR>1{a[$2]=$3}END{print "V12/V13",a["v12"]/a["v13"],"V14/V13 profiling wall ratio",a["v14"]/a["v13"]}' summary.tsv
echo "PASS_V14_AGLI3H3 $run"
