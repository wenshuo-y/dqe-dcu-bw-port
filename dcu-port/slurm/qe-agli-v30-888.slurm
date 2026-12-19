#!/bin/bash -l
#SBATCH -J Ag888-V30
#SBATCH -p wzhdnormal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --gres=dcu:1
#SBATCH -t 00:24:00
#SBATCH -o /work/home/ac3zi3gllm/DM-QE-DCU/Ag888-v30-%j.log
set -eo pipefail
root=/work/home/ac3zi3gllm/DM-QE-DCU
cd "$root"
original="$root/Ag888.6G4B6Psb"
prev="$root/Ag888-v24-51730871.VBPlMC"
base="$root/QE-Z100SM-v1/run-51472485.zvh4lE"
v8="$root/Ag-v8/AgLi3H3-51481883.5Hktda"
v10="$root/ag-v10-51504172.eI3bog"
for file in "$prev"/{ph24.link,bare17.o,nl17.o,wrap18.o,wrap16.o,libproj16.so,wrap21.o,ph.in} "$base/bridge.o" "$v8"/{wrap6.o,libsym6.so} "$v10"/{wrap9.o,libfft9.so} "$original"/scf/tmp/AgLi3H3.save/wfc{1..35}.dat;do
 test -s "$file" || { echo "Missing $file";exit 2; }
done
for f in ph.in scf/pw.in scf/out scf/tmp/AgLi3H3.save/data-file-schema.xml scf/tmp/AgLi3H3.save/wfc35.dat; do
  test -s "$original/$f" || { echo "Missing $original/$f"; exit 1; }
done
cmp "$prev/ph.in" "$original/ph.in"
grep -Eq '^[[:space:]]*8 +8 +8 +0 +0 +0' "$original/scf/pw.in"
grep -q 'convergence has been achieved' "$original/scf/out"
run=$(mktemp -d "$PWD/Ag888-v30-$SLURM_JOB_ID.XXXXXX")
echo "WORK=$run"
archive30(){
 local rc=$? name
 trap - EXIT
 name=$(basename "$run")
 printf '%d\n' "$rc" >"$run/exit-code.txt"
 (cd "$root" && tar -czf "$name.tar.gz" --exclude='*.x' --exclude='*.so' --exclude='*/tmp/*.save' --exclude='*/tmp/_ph0/*.save' --exclude='*/pseudo' --exclude='*.wfc*' --exclude='*.mix*' --exclude='*.recover*' "$name") || { echo "Archive failed. Keep $run";exit 9; }
 echo "RESULT=$root/$name.tar.gz"
 exit "$rc"
}
trap archive30 EXIT
hostname
cd "$run"
trap 'echo "Failed line $LINENO ($BASH_COMMAND) in $PWD"' ERR
module purge
module load apps/git/2.30.2 compiler/gcc/12.2.0 compiler/cmake/3.25.0 mathlib/lapack/gnu/3.8.0 compiler/dtk/26.10
r=${ROCM_PATH:?DTK root missing}
export LD_LIBRARY_PATH="$run:$prev:$v8:$v10:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
export LC_ALL=C FC=$(command -v gfortran)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 QE_DCU_TEST=0 QE_V6_CHECK=0
command -v awk
cp -a "$original/pseudo" "$original/ph.in" .
sed -i -E 's/tr2_ph[[:space:]]*=[[:space:]]*1[.]0d-12/tr2_ph=1.0d-20/' ph.in
grep -Fq 'tr2_ph=1.0d-20' ph.in
echo "AgLi3H3 Gamma 8x8x8 V27 FP64 and V30 mixed tr2_ph=1e-20 LOWG=off"
cat >cg27.cpp <<'END_V30'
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
__global__ void fill25(int active,int n,int grid,const int* reverse,const Z* src,Z* w,Bands15 bands){
#ifdef MOCK
 for(int band=0;band<active;band++)for(int row=0;row<grid;row++){
#else
 int band=blockIdx.y,row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=grid||band>=active)return;
 {
#endif
   int i=reverse[row];
   w[band*grid+row]=i<0?Z{0.,0.}:src[bands.id[band]*n+i];
 }
}
__global__ void product(int count,int g,Z*w,const double*v){
 LOOP(count) {double f=v[i%g];w[i].x*=f;w[i].y*=f;}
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
__global__ void proj24(BLOCK int n,int p,int active,Z*u,Z*x,Z*c,Bands15 bands){
 START
 const int j=ib%p,b=2*(ib/p);
 const bool paired=b+1<active;
 const Z *left=x+bands.id[b]*n,*right=paired?x+bands.id[b+1]*n:left;
 Z a={0,0},d={0,0};
 for(int i=lane;i<n;i+=stride){
   Z v=u[j*n+i];v.y=-v.y;
   a=plus5(a,times5(v,left[i]));
   if(paired)d=plus5(d,times5(v,right[i]));
 }
#ifndef MOCK
 __shared__ Z lo[128],hi[128];
 lo[lane]=a;hi[lane]=d;__syncthreads();
 for(int step=64;step;step/=2){
   if(lane<step){
     lo[lane]=plus5(lo[lane],lo[lane+step]);
     hi[lane]=plus5(hi[lane],hi[lane+step]);
   }
   __syncthreads();
 }
 a=lo[0];d=hi[0];
#endif
 if(!lane){c[j+b*p]=a;if(paired)c[j+(b+1)*p]=d;}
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
__global__ void finish5(int count,int n,int p,Z*u,Z*x,Z*y,Z*f,double*t,double*e,Z*rhs,Bands15 bands,int grid,const int*map,const Z*w){
 LOOP(count){
  int j=i%n,b=i/n,s=bands.id[b]*n+j;
  Z z=w[b*grid+map[j]];
  Z a=plus5(Z{z.x/grid,z.y/grid},scale5(x[s],t[j]-e[bands.id[b]]));
  for(int l=0;l<p;l++)a=plus5(a,times5(u[j+l*n],f[b*p+l]));
  y[s]=rhs?plus5(a,scale5(rhs[s],-1)):a;
 }
}
constexpr int WIDTH22=512;
#ifdef MOCK
#define DIR22 BATCH
#define LIMIT22
static Z tree22(Z* a){
 for(int s=WIDTH22/2;s;s/=2)for(int t=0;t<s;t++)a[t]=plus5(a[t],a[t+s]);
 return a[0];
}
#else
#define DIR22(fn,N,...) fn<<<N,WIDTH22>>>(__VA_ARGS__); OK(hipGetLastError())
#define LIMIT22 __launch_bounds__(512)
DEV Z tree22(Z a){
 __shared__ Z buf[WIDTH22];
 int t=threadIdx.x;buf[t]=a;__syncthreads();
 for(int s=WIDTH22/2;s;s/=2){if(t<s)buf[t]=plus5(buf[t],buf[t+s]);__syncthreads();}
 return buf[0];
}
#endif
__global__ void LIMIT22 dir5(BLOCK int n,Z*g,Z*h,double*pre,double*rho,double tol,int iter,Z*y,Z*x){
#ifdef MOCK
 START
#else
 int ib=blockIdx.x,lane=threadIdx.x,stride=WIDTH22;
#endif
 int off=ib*n;
 if(iter && rho[ib]<=0)return;
 if(iter){
#ifdef MOCK
 Z parts[WIDTH22]{};
 for(int i=off;i<off+n;i++){auto& a=parts[(i-off)%WIDTH22];a.x+=dot5(h[i],g[i]);a.y+=dot5(h[i],y[i]);}
 Z a=tree22(parts);
#else
 Z a={0,0};
 for(int i=off+lane;i<off+n;i+=stride){a.x+=dot5(h[i],g[i]);a.y+=dot5(h[i],y[i]);}
 a=tree22(a);
#endif
 double lambda=-a.x/a.y;
 for(int i=off+lane;i<off+n;i+=stride){
  x[i]=plus5(x[i],scale5(h[i],lambda));g[i]=plus5(g[i],scale5(y[i],lambda));
 }

#ifndef MOCK
  // Complete all reads of the first shared reduction before reusing scratch.
  __syncthreads();
#endif
 }

#ifdef MOCK
 Z partial[WIDTH22]{};
 for(int i=off;i<off+n;i++)partial[(i-off)%WIDTH22].x+=dot5(g[i],g[i])*pre[i];
 double r=tree22(partial).x;
#else
 Z a={0,0};
 for(int i=off+lane;i<off+n;i+=stride)a.x+=dot5(g[i],g[i])*pre[i];
 double r=tree22(a).x;
#endif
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
static int solves5,ops5;
static long long traffic5;
static double wall5;
static long long full15,used15;
static long long hits19,miss19,saved19,allocated19;
static double lookup19;
using Timer21=std::chrono::steady_clock;
static double sums21[7],wait21;
static int samples21;
#ifdef MOCK
static Timer21::time_point events21[8];
#else
static hipEvent_t events21[8];
#endif
static void tick21(int i){
#ifdef MOCK
 events21[i]=Timer21::now();
#else
 OK(hipEventRecord(events21[i],0));
#endif
}
static void end21(){
#ifndef MOCK
 OK(hipEventSynchronize(events21[7]));
#endif
 for(int j=0;j<7;j++){
#ifdef MOCK
 sums21[j]+=std::chrono::duration<double,std::micro>(events21[j+1]-events21[j]).count();
#else
 float ms=0;
 OK(hipEventElapsedTime(&ms,events21[j],events21[j+1]));
 if(!std::isfinite(ms)||ms<0)std::abort();
 sums21[j]+=1000.*ms;
#endif
 }
 ++samples21;
}
static long long before24,after24;
static int hits25,builds25;
static double side27;
static int joins27;
#ifndef MOCK
static hipStream_t stream27;
static hipEvent_t ready27,done27,start27,stop27;
#endif
static void report5(){
 fprintf(stderr,"V27_STREAM joins=%d samples=%d projection_us=%.6f\n",joins27,samples21,side27/(samples21?samples21:1));
 fprintf(stderr,"V25_MAP hits=%d builds=%d fills=%d\n",hits25,builds25,ops5);
 fprintf(stderr,"V24_PAIR logical_before=%lld logical_after=%lld\n",before24,after24);
 fprintf(stderr,"V21_PROFILE %d %.8f",samples21,wait21);
 for(double v:sums21)fprintf(stderr," %.6f",v/(samples21?samples21:1));
 fprintf(stderr,"\n");
 fprintf(stderr,"V20_FUSED gather=%d step=%d eliminated=%d\n",ops5,ops5-solves5,2*ops5-solves5);
 fprintf(stderr,"V19_CACHE hits=%lld misses=%lld saved=%lld allocated=%lld seconds=%.6f\n",hits19,miss19,saved19,allocated19,lookup19);
fprintf(stderr,"V15_BATCH full_fft=%lld used_fft=%lld saved_fft=%lld\n",full15,used15,full15-used15);fprintf(stderr,"V8_STATS solves=%d operator_calls=%d bytes=%lld seconds=%.6f\n",solves5,ops5,traffic5,wall5);}
template<class T>void send5(T*to,const T*from,int count){
 OK(hipMemcpy(to,from,count*sizeof(T),hipMemcpyHostToDevice));traffic5+=count*sizeof(T);
}
// One immutable snapshot per k, revalidated before every reuse.
struct Entry19 {
 std::vector<Z> host;
 Z* dev=nullptr;
 int n=0,r=0,k=0;
};
static Z* basis19(int slot,int n,int r,int k,const Z* u,int ldu,const Z* ev,int ldev){
 static Entry19 slots[35];
 if(slot<1||slot>35||ldu<n||ldev<n||n<1||n>16384||r<1||r>128||k<1||k>32){
   fprintf(stderr,"V19 invalid slot or dimensions %d %d %d %d\n",slot,n,r,k);std::exit(78);
 }
 auto& t=slots[slot-1];
 const int count=n*(r+k);
 const size_t len=n*sizeof(Z);
 if(!t.dev){
   t.n=n;t.r=r;t.k=k;t.host.resize(count);alloc(t.dev,count);
   allocated19+=count*sizeof(Z);
 }else if(t.n!=n||t.r!=r||t.k!=k){
   fprintf(stderr,"V19 changed dimensions k=%d\n",slot);std::exit(79);
 }else{
   bool same=true;
   for(int j=0;j<r+k;j++){
     auto src=j<r?u+j*ldu:ev+(j-r)*ldev;
     if(std::memcmp(t.host.data()+j*n,src,len)){same=false;break;}
   }
   if(same){++hits19;saved19+=count*sizeof(Z);return t.dev;}
 }
 for(int j=0;j<r+k;j++){
   auto src=j<r?u+j*ldu:ev+(j-r)*ldev;
   std::memcpy(t.host.data()+j*n,src,len);
 }
 send5(t.dev,t.host.data(),count);++miss19;
 return t.dev;
}
struct Maps25{
 std::vector<int> host;
 int *forward=nullptr,*reverse=nullptr;
};
static Maps25& maps25(int slot,int n,int grid,const int* map){
 static Maps25 slots[35];
 if(slot<1||slot>35||grid!=110592||n<1||n>16384)std::exit(80);
 auto& m=slots[slot-1];
 if(m.forward){
   if(m.host.size()!=size_t(n)||std::memcmp(m.host.data(),map,n*sizeof(int))){
     fprintf(stderr,"V25 changed map for k=%d\n",slot);std::exit(81);
   }
   ++hits25;return m;
 }
 std::vector<int> rev(grid,-1);
 for(int j=0;j<n;j++){
   if(map[j]<0||map[j]>=grid||rev[map[j]]!=-1){
     fprintf(stderr,"V25 invalid FFT mapping k=%d\n",slot);std::exit(82);
   }
   rev[map[j]]=j;
 }
 m.host.assign(map,map+n);
 alloc(m.forward,n);alloc(m.reverse,grid);
 send5(m.forward,map,n);send5(m.reverse,rev.data(),grid);
 ++builds25;return m;
}
extern "C" void run19(int n,int m,int r,int k,int grid,const int*map,const double*v,const double*t,const double*pre,const double*e,const Z*b,Z*x,const Z*u,const Z*ev,int slot,int ldu,int ldev,const double*d,const double*q,double alpha,double tol,int*it,double*err){
 if(grid!=110592||m<1||m>32||n<1||n>16384||r<1||r>128||k<1||k>32)std::exit(80);
 using Clock=std::chrono::steady_clock;
 auto start=Clock::now();
 static Z *U,*X,*B,*G,*H,*Y,*W,*C,*F;
 static double *T,*E,*P,*V,*D,*Q,*R;

 static hipfftHandle plan5[33]; static bool built[33]={};
 static std::vector<double> cached;
 if(!X){
  hipDeviceProp_t dev{};OK(hipGetDeviceProperties(&dev,0));
  fprintf(stderr,"V8_DEVICE %s %s\n",dev.name,dev.gcnArchName);
  alloc(X,16384*32);alloc(B,16384*32);alloc(G,16384*32);alloc(H,16384*32);alloc(Y,16384*32);
  alloc(W,grid*32);alloc(C,160*32);alloc(F,160*32);
  alloc(P,16384*32);alloc(T,16384);alloc(V,grid);alloc(E,32);alloc(R,32);alloc(D,128*128);alloc(Q,128*128);
#ifndef MOCK
  OK(hipStreamCreateWithFlags(&stream27,hipStreamNonBlocking));
  OK(hipEventCreateWithFlags(&ready27,hipEventDisableTiming));
  OK(hipEventCreateWithFlags(&done27,hipEventDisableTiming));
  OK(hipEventCreate(&start27));OK(hipEventCreate(&stop27));
  for(auto& ev:events21)OK(hipEventCreate(&ev));
#endif
  fprintf(stderr,"V22_DIRECTION width=%d\n",WIDTH22);
  std::atexit(report5);
 }
 int nm=n*m,p=r+k;
 if(cached.empty()||memcmp(cached.data(),v,grid*8)){send5(V,v,grid);cached.assign(v,v+grid);}
 auto& M=maps25(slot,n,grid,map);int* I=M.forward;
 send5(T,t,n);send5(P,pre,nm);send5(E,e,m);send5(X,x,nm);send5(B,b,nm);
 auto mark19=Clock::now();
 U=basis19(slot,n,r,k,u,ldu,ev,ldev);
 lookup19+=std::chrono::duration<double>(Clock::now()-mark19).count();
 send5(D,d,r*r);send5(Q,q,r*r);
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
  bool sample21=ops5%97==0;
  if(sample21)tick21(0);
#ifndef MOCK
  OK(hipEventRecord(ready27,0));
#endif
#ifdef MOCK
  fill25(active,n,grid,M.reverse,src,W,bands);
#else
  fill25<<<dim3((grid+255)/256,active),256>>>(active,n,grid,M.reverse,src,W,bands);
  OK(hipGetLastError());
#endif
  if(sample21)tick21(1);
#ifdef MOCK
  auto t27=Clock::now();
  BATCH(proj24,p*((active+1)/2),n,p,active,U,src,C,bands);
  before24+=1LL*n*p*active;after24+=1LL*n*p*((active+1)/2);
  RUN(coeff5,p*active,p*active,p,r,C,F,D,Q,E,alpha,bands);
  if(sample21)side27+=std::chrono::duration<double,std::micro>(Clock::now()-t27).count();
#else
  OK(hipStreamWaitEvent(stream27,ready27,0));
  if(sample21)OK(hipEventRecord(start27,stream27));
  proj24<<<p*((active+1)/2),128,0,stream27>>>(n,p,active,U,src,C,bands);
  OK(hipGetLastError());
  coeff5<<<(p*active+255)/256,256,0,stream27>>>(p*active,p,r,C,F,D,Q,E,alpha,bands);
  OK(hipGetLastError());
  if(sample21)OK(hipEventRecord(stop27,stream27));
  OK(hipEventRecord(done27,stream27));
  before24+=1LL*n*p*active;after24+=1LL*n*p*((active+1)/2);
#endif
  OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_BACKWARD));
  if(sample21)tick21(2);
  RUN(product,grid*active,grid*active,grid,W,V);
  if(sample21)tick21(3);
  OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_FORWARD));
  if(sample21)tick21(4);
#ifndef MOCK
  OK(hipStreamWaitEvent(0,done27,0));
#endif
  ++joins27;
  if(sample21)tick21(5);
  RUN(finish5,na,na,n,p,U,src,dst,F,T,E,iter?nullptr:B,bands,grid,I,W);
  if(sample21)tick21(6);
  DIR22(dir5,m,n,G,H,P,R,tol,iter,Y,X);
  if(sample21)tick21(7);
  ++ops5;total+=active;active=0;
  auto waitStart=Clock::now();
  double rho[32];OK(hipMemcpy(rho,R,m*8,hipMemcpyDeviceToHost));traffic5+=m*8;
  wait21+=std::chrono::duration<double>(Clock::now()-waitStart).count();
  if(sample21){
   end21();
#ifndef MOCK
   float ms27=0;OK(hipEventElapsedTime(&ms27,start27,stop27));
   if(!std::isfinite(ms27)||ms27<0)std::abort();
   side27+=1000.*ms27;
#endif
  }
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
END_V30
cat >cg30.cpp <<'END_V30'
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
#ifdef MOCK
struct hipfftComplex{float x,y;};
#define HIPFFT_C2C 1
extern "C" void* fftwf_plan_many_dft(int,int*,int,void*,int*,int,int,void*,int*,int,int,int,unsigned);
extern "C" void fftwf_execute(void*);
int hipfftExecC2C(hipfftHandle& a,void*w,void*,int sign){
 int d[]={a.z,a.y,a.x},g=a.x*a.y*a.z;auto &p=a.f[sign==1];
 if(!p)p=fftwf_plan_many_dft(3,d,a.m,w,d,1,g,w,d,1,g,sign,64);
 if(!p)return 1;
 fftwf_execute(p);return 0;
}
#endif
using S=hipfftComplex;
static_assert(sizeof(S)==8,"C2C float ABI");
struct Bands15{int id[32];};
__global__ void fill25(int active,int n,int grid,const int* reverse,const Z* src,Z* w,Bands15 bands){
#ifdef MOCK
 for(int band=0;band<active;band++)for(int row=0;row<grid;row++){
#else
 int band=blockIdx.y,row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=grid||band>=active)return;
 {
#endif
   int i=reverse[row];
   w[band*grid+row]=i<0?Z{0.,0.}:src[bands.id[band]*n+i];
 }
}
__global__ void fill29(int active,int n,int grid,const int* reverse,const S* src,S* w,Bands15 bands){
#ifdef MOCK
 for(int band=0;band<active;band++)for(int row=0;row<grid;row++){
#else
 int band=blockIdx.y,row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=grid||band>=active)return;
 {
#endif
   int i=reverse[row];
   w[band*grid+row]=i<0?S{0.f,0.f}:src[bands.id[band]*n+i];
 }
}
__global__ void product23(int count,int g,S*w,const double*v){
 LOOP(count){float f=float(v[i%g]);w[i].x*=f;w[i].y*=f;}
}
__global__ void product(int count,int g,Z*w,const double*v){
 LOOP(count) {double f=v[i%g];w[i].x*=f;w[i].y*=f;}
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
__global__ void proj24(BLOCK int n,int p,int active,Z*u,Z*x,Z*c,Bands15 bands){
 START
 const int j=ib%p,b=2*(ib/p);
 const bool paired=b+1<active;
 const Z *left=x+bands.id[b]*n,*right=paired?x+bands.id[b+1]*n:left;
 Z a={0,0},d={0,0};
 for(int i=lane;i<n;i+=stride){
   Z v=u[j*n+i];v.y=-v.y;
   a=plus5(a,times5(v,left[i]));
   if(paired)d=plus5(d,times5(v,right[i]));
 }
#ifndef MOCK
 __shared__ Z lo[128],hi[128];
 lo[lane]=a;hi[lane]=d;__syncthreads();
 for(int step=64;step;step/=2){
   if(lane<step){
     lo[lane]=plus5(lo[lane],lo[lane+step]);
     hi[lane]=plus5(hi[lane],hi[lane+step]);
   }
   __syncthreads();
 }
 a=lo[0];d=hi[0];
#endif
 if(!lane){c[j+b*p]=a;if(paired)c[j+(b+1)*p]=d;}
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
__global__ void finish5(int count,int n,int p,Z*u,Z*x,Z*y,Z*f,double*t,double*e,Z*rhs,Bands15 bands,int grid,const int*map,const Z*w){
 LOOP(count){
  int j=i%n,b=i/n,s=bands.id[b]*n+j;
  int idx=b*grid+map[j];Z z=w[idx];
  Z a=plus5(Z{z.x/grid,z.y/grid},scale5(x[s],t[j]-e[bands.id[b]]));
  for(int l=0;l<p;l++)a=plus5(a,times5(u[j+l*n],f[b*p+l]));
  y[s]=rhs?plus5(a,scale5(rhs[s],-1)):a;
 }
}
DEV S add29(S a,S b){return S{a.x+b.x,a.y+b.y};}
DEV S scale29(S a,float b){return S{a.x*b,a.y*b};}
DEV S mul29(S a,S b){return S{a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}
DEV double dot29(S a,S b){return double(a.x)*b.x+double(a.y)*b.y;}
__global__ void project29(BLOCK int n,int p,int active,S*u,S*x,S*c,Bands15 bands){
 START
 const int j=ib%p,b=2*(ib/p);
 const bool paired=b+1<active;
 const S *left=x+bands.id[b]*n,*right=paired?x+bands.id[b+1]*n:left;
 S a={0,0},d={0,0};
 for(int i=lane;i<n;i+=stride){
   S v=u[j*n+i];v.y=-v.y;
   a=add29(a,mul29(v,left[i]));
   if(paired)d=add29(d,mul29(v,right[i]));
 }
#ifndef MOCK
 __shared__ S lo[128],hi[128];
 lo[lane]=a;hi[lane]=d;__syncthreads();
 for(int step=64;step;step/=2){
   if(lane<step){
     lo[lane]=add29(lo[lane],lo[lane+step]);
     hi[lane]=add29(hi[lane],hi[lane+step]);
   }
   __syncthreads();
 }
 a=lo[0];d=hi[0];
#endif
 if(!lane){c[j+b*p]=a;if(paired)c[j+(b+1)*p]=d;}
}
__global__ void coeff29(int count,int p,int r,S*c,S*f,double*d,double*q,double*e,float alpha,Bands15 bands){
 LOOP(count){
  int j=i%p,b=i/p;
  S a={0,0};
  if(j<r){for(int l=0;l<r;l++)a=add29(a,scale29(c[b*p+l],d[j+l*r]-e[bands.id[b]]*q[j+l*r]));}
  else a=scale29(c[i],alpha);
  f[i]=a;
 }
}
__global__ void finish29(int count,int n,int p,S*u,S*x,S*y,S*f,double*t,double*e,Bands15 bands,int grid,const int*map,const S*w){
 LOOP(count){
  int j=i%n,b=i/n,s=bands.id[b]*n+j;
  int idx=b*grid+map[j];S z=w[idx];
  S a=add29(S{z.x/grid,z.y/grid},scale29(x[s],t[j]-e[bands.id[b]]));
  for(int l=0;l<p;l++)a=add29(a,mul29(u[j+l*n],f[b*p+l]));
  y[s]=a;
 }
}

// Keep one FP32 projection basis per cached k. Rebuild on every FP64 cache miss.
__global__ void convert29(int count,const Z*src,S*dst){
 LOOP(count){dst[i]=S{float(src[i].x),float(src[i].y)};}
}
// A new epoch starts from the true residual. Thresholds use squared norms.
__global__ void seed29(int count,int n,Z*g,Z*h,S*gs,S*hs,double*rho,double*goal,double tol){
 LOOP(count){
  gs[i]=S{float(g[i].x),float(g[i].y)};
  hs[i]=S{float(h[i].x),float(h[i].y)};
  if(i%n==0){
   int j=i/n;
   double red=rho[j]*1.e-10;
   goal[j]=red>tol*tol?red:tol*tol;
  }
 }
}
constexpr int WIDTH22=512;
#ifdef MOCK
#define DIR22 BATCH
#define LIMIT22
static Z tree22(Z* a){
 for(int s=WIDTH22/2;s;s/=2)for(int t=0;t<s;t++)a[t]=plus5(a[t],a[t+s]);
 return a[0];
}
#else
#define DIR22(fn,N,...) fn<<<N,WIDTH22>>>(__VA_ARGS__); OK(hipGetLastError())
#define LIMIT22 __launch_bounds__(512)
DEV Z tree22(Z a){
 __shared__ Z buf[WIDTH22];
 int t=threadIdx.x;buf[t]=a;__syncthreads();
 for(int s=WIDTH22/2;s;s/=2){if(t<s)buf[t]=plus5(buf[t],buf[t+s]);__syncthreads();}
 return buf[0];
}
#endif
__global__ void LIMIT22 dir5(BLOCK int n,Z*g,Z*h,double*pre,double*rho,double tol,int iter,Z*y,Z*x){
#ifdef MOCK
 START
#else
 int ib=blockIdx.x,lane=threadIdx.x,stride=WIDTH22;
#endif
 int off=ib*n;
 if(iter && rho[ib]<=0)return;
 if(iter){
#ifdef MOCK
 Z parts[WIDTH22]{};
 for(int i=off;i<off+n;i++){auto& a=parts[(i-off)%WIDTH22];a.x+=dot5(h[i],g[i]);a.y+=dot5(h[i],y[i]);}
 Z a=tree22(parts);
#else
 Z a={0,0};
 for(int i=off+lane;i<off+n;i+=stride){a.x+=dot5(h[i],g[i]);a.y+=dot5(h[i],y[i]);}
 a=tree22(a);
#endif
 double lambda=-a.x/a.y;
 for(int i=off+lane;i<off+n;i+=stride){
  x[i]=plus5(x[i],scale5(h[i],lambda));g[i]=plus5(g[i],scale5(y[i],lambda));
 }

#ifndef MOCK
  // Complete all reads of the first shared reduction before reusing scratch.
  __syncthreads();
#endif
 }

#ifdef MOCK
 Z partial[WIDTH22]{};
 for(int i=off;i<off+n;i++)partial[(i-off)%WIDTH22].x+=dot5(g[i],g[i])*pre[i];
 double r=tree22(partial).x;
#else
 Z a={0,0};
 for(int i=off+lane;i<off+n;i+=stride)a.x+=dot5(g[i],g[i])*pre[i];
 double r=tree22(a).x;
#endif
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
__global__ void LIMIT22 inner29(BLOCK int n,S*g,S*h,double*pre,double*rho,const double*goal,S*y,Z*x){
#ifdef MOCK
 START
#else
 int ib=blockIdx.x,lane=threadIdx.x,stride=WIDTH22;
#endif
 int off=ib*n;
 if(rho[ib]<=0)return;
 {
#ifdef MOCK
 Z parts[WIDTH22]{};
 for(int i=off;i<off+n;i++){auto& a=parts[(i-off)%WIDTH22];a.x+=dot29(h[i],g[i]);a.y+=dot29(h[i],y[i]);}
 Z a=tree22(parts);
#else
 Z a={0,0};
 for(int i=off+lane;i<off+n;i+=stride){a.x+=dot29(h[i],g[i]);a.y+=dot29(h[i],y[i]);}
 a=tree22(a);
#endif
 double lambda=(a.y!=0.)?-a.x/a.y:NAN;
 for(int i=off+lane;i<off+n;i+=stride){
  x[i].x+=lambda*double(h[i].x);x[i].y+=lambda*double(h[i].y);
    g[i]=add29(g[i],scale29(y[i],float(lambda)));
 }

#ifndef MOCK
  // Complete all reads of the first shared reduction before reusing scratch.
  __syncthreads();
#endif
 }

#ifdef MOCK
 Z partial[WIDTH22]{};
 for(int i=off;i<off+n;i++)partial[(i-off)%WIDTH22].x+=dot29(g[i],g[i])*pre[i];
 double r=tree22(partial).x;
#else
 Z a={0,0};
 for(int i=off+lane;i<off+n;i+=stride)a.x+=dot29(g[i],g[i])*pre[i];
 double r=tree22(a).x;
#endif
 float b=float(r/rho[ib]);
#ifndef MOCK
 __syncthreads();
#endif
 if(!lane)rho[ib]=r<0?NAN:(r<goal[ib]?-r:r);
 for(int i=off+lane;i<off+n;i+=stride){
  S z=scale29(g[i],-float(pre[i]));
  z=add29(z,scale29(h[i],b));
  h[i]=r<goal[ib]?S{0,0}:z;
 }
}
static int solves5,ops5;
static long long traffic5;
static double wall5;
static long long full15,used15;
static long long hits19,miss19,saved19,allocated19;
static double lookup19;
using Timer21=std::chrono::steady_clock;
static double sums21[7],wait21;
static int samples21;
#ifdef MOCK
static Timer21::time_point events21[8];
#else
static hipEvent_t events21[8];
#endif
static void tick21(int i){
#ifdef MOCK
 events21[i]=Timer21::now();
#else
 OK(hipEventRecord(events21[i],0));
#endif
}
static void end21(){
#ifndef MOCK
 OK(hipEventSynchronize(events21[7]));
#endif
 for(int j=0;j<7;j++){
#ifdef MOCK
 sums21[j]+=std::chrono::duration<double,std::micro>(events21[j+1]-events21[j]).count();
#else
 float ms=0;
 OK(hipEventElapsedTime(&ms,events21[j],events21[j+1]));
 if(!std::isfinite(ms)||ms<0)std::abort();
 sums21[j]+=1000.*ms;
#endif
 }
 ++samples21;
}
static long long before24,after24;
static int hits25,builds25;
static double side27;
static int joins27;
#ifndef MOCK
static hipStream_t stream27;
static hipEvent_t ready27,done27,start27,stop27;
#endif
static double peak29;
static int fp29,verify29,correct29,accepted29,mixed29;
static void report5(){
 fprintf(stderr,"V30_RESIDUAL max_ratio=%.17g lowg=0 reduction=1e-5\n",peak29);
 fprintf(stderr,"V30_MIX fp32=%d checks=%d corrections=%d verified=%d mixed=%d\n",fp29,verify29,correct29,accepted29,mixed29);
 fprintf(stderr,"V27_STREAM joins=%d samples=%d projection_us=%.6f\n",joins27,samples21,side27/(samples21?samples21:1));
 fprintf(stderr,"V25_MAP hits=%d builds=%d fills=%d\n",hits25,builds25,ops5);
 fprintf(stderr,"V24_PAIR logical_before=%lld logical_after=%lld\n",before24,after24);
 fprintf(stderr,"V21_PROFILE %d %.8f",samples21,wait21);
 for(double v:sums21)fprintf(stderr," %.6f",v/(samples21?samples21:1));
 fprintf(stderr,"\n");
 fprintf(stderr,"V20_FUSED gather=%d step=%d eliminated=%d\n",ops5,ops5-solves5-verify29,2*ops5-solves5-verify29);
 fprintf(stderr,"V19_CACHE hits=%lld misses=%lld saved=%lld allocated=%lld seconds=%.6f\n",hits19,miss19,saved19,allocated19,lookup19);
fprintf(stderr,"V15_BATCH full_fft=%lld used_fft=%lld saved_fft=%lld\n",full15,used15,full15-used15);fprintf(stderr,"V8_STATS solves=%d operator_calls=%d bytes=%lld seconds=%.6f\n",solves5,ops5,traffic5,wall5);}
template<class T>void send5(T*to,const T*from,int count){
 OK(hipMemcpy(to,from,count*sizeof(T),hipMemcpyHostToDevice));traffic5+=count*sizeof(T);
}
// One immutable snapshot per k, revalidated before every reuse.
struct Entry19 {
 std::vector<Z> host;
 Z* dev=nullptr;
 int n=0,r=0,k=0;
};
static Z* basis19(int slot,int n,int r,int k,const Z* u,int ldu,const Z* ev,int ldev){
 static Entry19 slots[35];
 if(slot<1||slot>35||ldu<n||ldev<n||n<1||n>16384||r<1||r>128||k<1||k>32){
   fprintf(stderr,"V19 invalid slot or dimensions %d %d %d %d\n",slot,n,r,k);std::exit(78);
 }
 auto& t=slots[slot-1];
 const int count=n*(r+k);
 const size_t len=n*sizeof(Z);
 if(!t.dev){
   t.n=n;t.r=r;t.k=k;t.host.resize(count);alloc(t.dev,count);
   allocated19+=count*sizeof(Z);
 }else if(t.n!=n||t.r!=r||t.k!=k){
   fprintf(stderr,"V19 changed dimensions k=%d\n",slot);std::exit(79);
 }else{
   bool same=true;
   for(int j=0;j<r+k;j++){
     auto src=j<r?u+j*ldu:ev+(j-r)*ldev;
     if(std::memcmp(t.host.data()+j*n,src,len)){same=false;break;}
   }
   if(same){++hits19;saved19+=count*sizeof(Z);return t.dev;}
 }
 for(int j=0;j<r+k;j++){
   auto src=j<r?u+j*ldu:ev+(j-r)*ldev;
   std::memcpy(t.host.data()+j*n,src,len);
 }
 send5(t.dev,t.host.data(),count);++miss19;
 return t.dev;
}
struct Maps25{
 std::vector<int> host;
 int *forward=nullptr,*reverse=nullptr;
};
static Maps25& maps25(int slot,int n,int grid,const int* map){
 static Maps25 slots[35];
 if(slot<1||slot>35||grid!=110592||n<1||n>16384)std::exit(80);
 auto& m=slots[slot-1];
 if(m.forward){
   if(m.host.size()!=size_t(n)||std::memcmp(m.host.data(),map,n*sizeof(int))){
     fprintf(stderr,"V25 changed map for k=%d\n",slot);std::exit(81);
   }
   ++hits25;return m;
 }
 std::vector<int> rev(grid,-1);
 for(int j=0;j<n;j++){
   if(map[j]<0||map[j]>=grid||rev[map[j]]!=-1){
     fprintf(stderr,"V25 invalid FFT mapping k=%d\n",slot);std::exit(82);
   }
   rev[map[j]]=j;
 }
 m.host.assign(map,map+n);
 alloc(m.forward,n);alloc(m.reverse,grid);
 send5(m.forward,map,n);send5(m.reverse,rev.data(),grid);
 ++builds25;return m;
}
extern "C" void run19(int n,int m,int r,int k,int grid,const int*map,const double*v,const double*t,const double*pre,const double*e,const Z*b,Z*x,const Z*u,const Z*ev,int slot,int ldu,int ldev,const double*d,const double*q,double alpha,double tol,int*it,double*err){
 if(grid!=110592||!(tol>0)||!std::isfinite(tol)||m<1||m>32||n<1||n>16384||r<1||r>128||k<1||k>32)std::exit(80);
 using Clock=std::chrono::steady_clock;
 auto start=Clock::now();
 static Z *U,*X,*B,*G,*H,*W,*C,*F;
 static S *US[35]={},*GS,*HS,*YS,*CS,*FS;
 static double *goal;
 static double *T,*E,*P,*V,*D,*Q,*R;

 static S *WS;static hipfftHandle plans[33];static bool made[33]={};
 static hipfftHandle plan5[33]; static bool built[33]={};
 static std::vector<double> cached;
 if(!X){
  hipDeviceProp_t dev{};OK(hipGetDeviceProperties(&dev,0));
  fprintf(stderr,"V8_DEVICE %s %s\n",dev.name,dev.gcnArchName);
  alloc(X,16384*32);alloc(B,16384*32);alloc(G,16384*32);alloc(H,16384*32);alloc(GS,16384*32);alloc(HS,16384*32);alloc(YS,16384*32);
  alloc(CS,160*32);alloc(FS,160*32);alloc(goal,32);
  alloc(W,grid*32);alloc(WS,grid*32);alloc(C,160*32);alloc(F,160*32);
  alloc(P,16384*32);alloc(T,16384);alloc(V,grid);alloc(E,32);alloc(R,32);alloc(D,128*128);alloc(Q,128*128);
#ifndef MOCK
  OK(hipStreamCreateWithFlags(&stream27,hipStreamNonBlocking));
  OK(hipEventCreateWithFlags(&ready27,hipEventDisableTiming));
  OK(hipEventCreateWithFlags(&done27,hipEventDisableTiming));
  OK(hipEventCreate(&start27));OK(hipEventCreate(&stop27));
  for(auto& ev:events21)OK(hipEventCreate(&ev));
#endif
  fprintf(stderr,"V22_DIRECTION width=%d\n",WIDTH22);
  std::atexit(report5);
 }
 int nm=n*m,p=r+k;
 if(cached.empty()||memcmp(cached.data(),v,grid*8)){send5(V,v,grid);cached.assign(v,v+grid);}
 auto& M=maps25(slot,n,grid,map);int* I=M.forward;
 send5(T,t,n);send5(P,pre,nm);send5(E,e,m);send5(X,x,nm);send5(B,b,nm);
 auto mark19=Clock::now();
 auto prior=miss19;
 U=basis19(slot,n,r,k,u,ldu,ev,ldev);
 S*& us=US[slot-1];
 if(!us)alloc(us,n*p);
 if(prior!=miss19){RUN(convert29,n*p,n*p,U,us);}
 lookup19+=std::chrono::duration<double>(Clock::now()-mark19).count();
 send5(D,d,r*r);send5(Q,q,r*r);
 Bands15 bands{};
 for(int j=0;j<m;j++)bands.id[j]=j;
 int active=m,total=0;
 bool checking=false,used=false;
 int iter=0;
 for(int pass=0;pass<400;pass++,iter++){
 bool sp=iter>0;
 if(sp){++fp29;if(!used)++mixed29;used=true;}
 if(checking&&!iter)++verify29;
 if(sp&&!made[active]){
  int dim[]={48,48,48};
  OK(hipfftPlanMany(&plans[active],3,dim,dim,1,grid,dim,1,grid,HIPFFT_C2C,active));made[active]=true;
 }
 if(!sp&&!built[active]){
  int dim[]={48,48,48};
  OK(hipfftPlanMany(&plan5[active],3,dim,dim,1,grid,dim,1,grid,HIPFFT_Z2Z,active));built[active]=true;
 }
  full15+=2*m;used15+=2*active;
  int na=n*active;
  Z*src=X;
  bool sample21=ops5%97==0;
  if(sample21)tick21(0);
#ifndef MOCK
  OK(hipEventRecord(ready27,0));
#endif
  if(sp){
#ifdef MOCK
  fill29(active,n,grid,M.reverse,HS,WS,bands);
#else
  fill29<<<dim3((grid+255)/256,active),256>>>(active,n,grid,M.reverse,HS,WS,bands);
  OK(hipGetLastError());
#endif
  }else{
#ifdef MOCK
  fill25(active,n,grid,M.reverse,src,W,bands);
#else
  fill25<<<dim3((grid+255)/256,active),256>>>(active,n,grid,M.reverse,src,W,bands);
  OK(hipGetLastError());
#endif
  }
  if(sample21)tick21(1);
#ifdef MOCK
  auto t27=Clock::now();
  if(sp){
  BATCH(project29,p*((active+1)/2),n,p,active,us,HS,CS,bands);
  }else{
  BATCH(proj24,p*((active+1)/2),n,p,active,U,src,C,bands);
  }
  before24+=1LL*n*p*active;after24+=1LL*n*p*((active+1)/2);
  if(sp){
  RUN(coeff29,p*active,p*active,p,r,CS,FS,D,Q,E,alpha,bands);
  }else{
  RUN(coeff5,p*active,p*active,p,r,C,F,D,Q,E,alpha,bands);
  }
  if(sample21)side27+=std::chrono::duration<double,std::micro>(Clock::now()-t27).count();
#else
  OK(hipStreamWaitEvent(stream27,ready27,0));
  if(sample21)OK(hipEventRecord(start27,stream27));
  if(sp){
  project29<<<p*((active+1)/2),128,0,stream27>>>(n,p,active,us,HS,CS,bands);
  }else{
  proj24<<<p*((active+1)/2),128,0,stream27>>>(n,p,active,U,src,C,bands);
  }
  OK(hipGetLastError());
  if(sp){
  coeff29<<<(p*active+255)/256,256,0,stream27>>>(p*active,p,r,CS,FS,D,Q,E,alpha,bands);
  }else{
  coeff5<<<(p*active+255)/256,256,0,stream27>>>(p*active,p,r,C,F,D,Q,E,alpha,bands);
  }
  OK(hipGetLastError());
  if(sample21)OK(hipEventRecord(stop27,stream27));
  OK(hipEventRecord(done27,stream27));
  before24+=1LL*n*p*active;after24+=1LL*n*p*((active+1)/2);
#endif
  if(sp){OK(hipfftExecC2C(plans[active],WS,WS,HIPFFT_BACKWARD));}else{OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_BACKWARD));}
  if(sample21)tick21(2);
  if(sp){RUN(product23,grid*active,grid*active,grid,WS,V);}else{RUN(product,grid*active,grid*active,grid,W,V);}
  if(sample21)tick21(3);
  if(sp){OK(hipfftExecC2C(plans[active],WS,WS,HIPFFT_FORWARD));}else{OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_FORWARD));}
  if(sample21)tick21(4);
#ifndef MOCK
  OK(hipStreamWaitEvent(0,done27,0));
#endif
  ++joins27;
  if(sample21)tick21(5);
  if(sp){RUN(finish29,na,na,n,p,us,HS,YS,FS,T,E,bands,grid,I,WS);}
  else{RUN(finish5,na,na,n,p,U,X,G,F,T,E,B,bands,grid,I,W);}
  if(sample21)tick21(6);
  if(sp){DIR22(inner29,m,n,GS,HS,P,R,goal,YS,X);}
  else{DIR22(dir5,m,n,G,H,P,R,tol,0,nullptr,X);}
  if(sample21)tick21(7);
  ++ops5;total+=active;active=0;
  auto waitStart=Clock::now();
  double rho[32];OK(hipMemcpy(rho,R,m*8,hipMemcpyDeviceToHost));traffic5+=m*8;
  wait21+=std::chrono::duration<double>(Clock::now()-waitStart).count();
  if(sample21){
   end21();
#ifndef MOCK
   float ms27=0;OK(hipEventElapsedTime(&ms27,start27,stop27));
   if(!std::isfinite(ms27)||ms27<0)std::abort();
   side27+=1000.*ms27;
#endif
  }
  for(int j=0;j<m;j++){
   if(!std::isfinite(rho[j]))std::abort();
   if(rho[j]>0)bands.id[active++]=j;
  }
  if(!sp && active){
    if(checking)++correct29;
    RUN(seed29,nm,nm,n,G,H,GS,HS,R,goal,tol);
  }
  if(!active && sp){
   checking=true;iter=-1;active=m;
   for(int j=0;j<m;j++)bands.id[j]=j;
   continue;
  }
  if(!active){
   if(sp)std::abort();
   if(used){if(!checking)std::abort();++accepted29;}
   for(int j=0;j<m;j++){
     double ratio=std::sqrt(-rho[j])/tol;
     if(!std::isfinite(ratio)||ratio>=1.)std::abort();
     if(ratio>peak29)peak29=ratio;
   }
   OK(hipMemcpy(x,X,nm*16,hipMemcpyDeviceToHost));traffic5+=nm*16;
   *it=total/m;*err=0;for(int j=0;j<m;j++)*err=std::fmax(*err,std::sqrt(-rho[j]));++solves5;wall5+=std::chrono::duration<double>(Clock::now()-start).count();return;
  }
 }
 fprintf(stderr,"V8_CG_NOT_CONVERGED\n");std::exit(74);
}
END_V30
cat >relocate.sh <<'END_V30'
# Rewrite project paths only in private copies. MKL remains in apprepo.
for mode in v27 v30;do
 lib="$run/libcg27.so"
 if [ "$mode" = v30 ];then lib="$run/libcg30.so";fi
 awk -v old="/work/home/ac3zi3gllm/" -v root="$root/" -v dest="$run/$mode.x" -v lib="$lib" '
 {
   for(i=1;i<=NF;i++){
     if($(i-1)=="-o"){ $i=dest;outs++;continue }
     if($i~/\/libcg24[.]so$/){$i=lib;libs++;continue}
     q=substr($i,1,1)=="\""?"\"":""
     if(index($i,q old)==1){
       rest=substr($i,length(q old)+1)
       if(rest~/^(QE-Z100SM-v1|Ag888-v24-51730871[.]VBPlMC|ag-v10-51504172[.]eI3bog|Ag-v8)\//)$i=q root rest
     }
   }
   print
 }
 END{if(outs!=1||libs!=1||NR!=1)exit 9}' "$prev/ph24.link" >"$run/$mode.link"
 grep -Fq -- "-o $run/$mode.x " "$run/$mode.link"
 grep -Fq "$base/bridge.o" "$run/$mode.link"
 grep -Fq "$prev/wrap21.o" "$run/$mode.link"
done
END_V30
cat >traffic.sh <<'END_V30'
set -eo pipefail
for mode in v27 v30;do
 test "$(grep -c '^V22_DIRECTION ' "$mode/ph.out")" -eq 1
 grep '^V22_DIRECTION width=512$' "$mode/ph.out"
done
awk -F'[ =]+' '/^V24_PAIR /{n++;a=$3;b=$5}
 END{if(n!=1||a!~/^[0-9]+$/||b!~/^[0-9]+$/||b+0>=a+0||2*b<a+0)exit 8
 printf "logical_before\tlogical_after\treduction_pct\n%.0f\t%.0f\t%.4f\n",a,b,100*(1-b/a)}' v30/ph.out |tee projection.tsv
grep '^V20_FUSED ' v30/ph.out
awk -F'[ =]+' '
 {i=(FILENAME=="v27/ph.out"?1:2)}
 /^V8_STATS /{if(NF!=9||$2!="solves"||$4!="operator_calls"||$6!="bytes"||$8!="seconds"||$3!~/^[0-9]+$/||$5!~/^[0-9]+$/||$7!~/^[0-9]+$/||$9!~/^[0-9]+[.][0-9]+$/)bad=1;cnt[i]++;s[i]=$3;op[i]=$5;bytes[i]=$7;t[i]=$9}
 /^V19_CACHE /{if($2!="hits"||$4!="misses"||$3!~/^[0-9]+$/||$5!~/^[0-9]+$/)bad=1;cache[i]++;hit[i]=$3;miss[i]=$5}
 /^V30_MIX /{
  if(i!=2||NF!=11||$2!="fp32"||$4!="checks"||$6!="corrections"||$8!="verified"||$10!="mixed")bad=1
  for(j=3;j<=11;j+=2)if($j!~/^[0-9]+$/)bad=1
  rows++;sp=$3;checks=$5;corr=$7;verified=$9;mix=$11
 }
 /^V20_FUSED / && i==2 {if(i!=2||NF!=7||$2!="gather"||$4!="step"||$6!="eliminated"||$3!~/^[0-9]+$/||$5!~/^[0-9]+$/||$7!~/^[0-9]+$/)bad=1;f++;a=$3;b=$5;c=$7}
 END{
  if(rows!=1||mix<=0||mix>s[2]||verified!=mix||checks!=mix+corr||sp<mix||sp+checks+s[2]!=op[2]||sp<checks)exit 15
  if(bad||f!=1||a!=op[2]||b!=a-s[2]-checks||c!=a+b||b<=0)exit 8
  print "version\tsolves\toperators\tbytes\tinner_s\tcache_hits\tfused_launches_vs_v19"
  for(i=1;i<=2;i++){
    if(cnt[i]!=1||cache[i]!=1||hit[i]<=0||miss[i]<1||hit[i]+miss[i]!=s[i]||bytes[i]<=0||t[i]<=0||op[i]<s[i])exit 8
    printf "v%d\t%d\t%d\t%.0f\t%.6f\t%d\t%d\n",(i==1?27:30),s[i],op[i],bytes[i],t[i],hit[i],(2*op[i]-s[i]-(i==2?checks:0))
  }
 }' v27/ph.out v30/ph.out |tee traffic.tsv

for mode in v27 v30;do
awk '
 /^V8_STATS /{split($3,z,"=");ops=z[2]}
 /^V21_PROFILE /{
   if(NF!=10||$2!~/^[1-9][0-9]*$/)exit 9
   rows++;n=$2;wait=$3
   for(j=3;j<=10;j++)if($j!~/^[0-9]+[.][0-9]+$/)exit 9
   for(j=4;j<=10;j++){x[j]=$j;sum+=$j}
 }
 END{
   if(rows!=1||n!=int((ops+96)/97)||sum<=0)exit 9
   split("zero_scatter fft_inverse potential fft_forward projection_or_join finish direction",a)
   print "stage\tmean_us\tpercent_of_sample"
   for(j=4;j<=10;j++)printf "%s\t%.6f\t%.4f\n",a[j-3],x[j],100*x[j]/sum
   printf "samples=%d rho_host_wait_s=%.8f (overlaps device work)\n",n,wait >"/dev/stderr"
  }' "$mode/ph.out" >"$mode/profile.tsv"
done
paste v27/profile.tsv v30/profile.tsv | awk '
 BEGIN{print "stage\tv27_us\tv30_us\tv27_pct\tv30_pct"}
 NR>1{if($1!=$4)exit 10;print $1 "\t" $2 "\t" $5 "\t" $3 "\t" $6}
 END{if(NR!=8)exit 10}' |tee cg-profile.tsv

for mode in v27 v30;do
awk -F'[ =]+' '
 /^V25_MAP /{if(NF!=7||$2!="hits"||$4!="builds"||$6!="fills"||$3!~/^[0-9]+$/||$5!~/^[0-9]+$/||$7!~/^[0-9]+$/)bad=1;k++;h=$3;m=$5;f=$7}
 /^V8_STATS /{s=$3;o=$5}
 END{if(bad||k!=1||m!=35||h+m!=s||f!=o)exit 12
 print "hits\tbuilds\tfused_fills";print h "\t" m "\t" f}' "$mode/ph.out" >"$mode/maps.tsv"
done

cat v30/maps.tsv |tee maps.tsv

awk -F'[ =]+' '
 /^V27_STREAM /{
  if(NF!=7||$2!="joins"||$4!="samples"||$6!="projection_us"||$3!~/^[0-9]+$/||$5!~/^[0-9]+$/||$7!~/^[0-9]+[.][0-9]+$/)bad=1
  rows++;joins=$3;samples=$5;side=$7
 }
 /^V8_STATS /{ops=$5}
 /^V21_PROFILE /{n=$2}
 END{if(bad||rows!=1||joins!=ops||samples!=n||side<=0)exit 13
 print "joins\tsamples\tprojection_us"
 print joins "\t" samples "\t" side}' v27/ph.out |tee v27/stream.tsv
awk -F'[ =]+' '
 /^V27_STREAM /{
  if(NF!=7||$2!="joins"||$4!="samples"||$6!="projection_us"||$3!~/^[0-9]+$/||$5!~/^[0-9]+$/||$7!~/^[0-9]+[.][0-9]+$/)bad=1
  rows++;joins=$3;samples=$5;side=$7
 }
 /^V8_STATS /{ops=$5}
 /^V21_PROFILE /{n=$2}
 END{if(bad||rows!=1||joins!=ops||samples!=n||side<=0)exit 13
 print "joins\tsamples\tprojection_us"
 print joins "\t" samples "\t" side}' v30/ph.out |tee stream.tsv
awk 'NR==1{next} NR<=6{v27+=$2;v30+=$3} NR==6{serial=$2;wait=$3}
 END{if(NR!=8||v30<=0)exit 14
 print "v27_join_us\tv30_join_us\tv27_path_us\tv30_path_us"
 printf "%.6f\t%.6f\t%.6f\t%.6f\n",serial,wait,v27,v30}' cg-profile.tsv |tee path.tsv

grep '^V30_MIX ' v30/ph.out |tee mixed.tsv

awk -F'[ =]+' '
 /^V8_STATS /{s=$3;o=$5}
 /^V20_FUSED /{f++;a=$3;b=$5;c=$7}
 /^V24_PAIR /{p++;u=$3;v=$5}
 END{if(f!=1||p!=1||a!=o||b!=o-s||c!=a+b||v<=0||v>=u||2*v<u)exit 16}' v27/ph.out

awk -F'[ =]+' '
 /^V30_RESIDUAL /{
   if(NF!=7 || $2!="max_ratio" || $3!~/^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$/ || $3+0>=1 || $4!="lowg" || $5!="0" || $6!="reduction" || $7!="1e-5")bad=1
   rows++;z=$3
 }
 END{if(bad||rows!=1)exit 17;print "max_true_residual_over_tol\tLOWG";print z "\t0"}' v30/ph.out |tee residual.tsv
awk 'NR==2{dp=$5} NR==3{printf "CG inner speedup %.4fx\n",dp/$5}' traffic.tsv

awk 'BEGIN{OFS="\t";print "version","solves","operators_per_solve","inner_ms_per_solve"}
 NR>1{print $1,$2,$3/$2,1000*$5/$2}
 NR==2{base=$5/$2;cnt=$2}
 NR==3{if(cnt!=$2)print "Different solve counts. Compare per-solve and total times separately." >"/dev/stderr"
        printf "Inner per-solve speedup %.4fx\n",base/($5/$2) >"/dev/stderr"}' traffic.tsv |tee per-solve.tsv
END_V30
cat >compare16.sh <<'END_V16'
set -eo pipefail
printf 'matrix\tmax_abs_delta\trel_Frobenius\n'
badmatrix=0
for i in 1 2 3 4 5 6 7; do
  name="dynmat.1.$i.xml"
  path="tmp/_ph0/AgLi3H3.phsave/$name"
  awk -v name="$name" '
    BEGIN{RS="<";FS=">"}
    FNR==1{f++}
    $1=="DONE_IRR" && tolower($2)~/^[[:space:]]*(true|t|1)[[:space:]]*$/ {done[f]++}
    $1=="PARTIAL_DYN" {
      block[f]++
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2)
      n=split($2,x,/[[:space:]]+/)
      if(n!=882)exit 5
      for(j=1;j<=n;j++){
        if(x[j]!~/^[+-]?[0-9]+([.][0-9]*)?([Ee][+-]?[0-9]+)?$/ || x[j]+0>1e100 || x[j]+0< -1e100)exit 5
        if(f==1){a[j]=x[j]+0;ref+=a[j]*a[j]}
        else if(j%2) re=x[j]-a[j]
        else {
          im=x[j]-a[j]
          sq+=re*re+im*im;d=sqrt(re*re+im*im)
          if(d>mx)mx=d
        }
      }
      valid[f]++
    }
    $1=="/PARTIAL_DYN"{closed[f]++}
    END{
      for(k=1;k<=2;k++)if(done[k]!=1||block[k]!=1||valid[k]!=1||closed[k]!=1){
        print "Invalid matrix",name,"file",k >"/dev/stderr";exit 5
      }
      printf "%s\t%.12e\t%s\n",name,mx+0,(ref>0?sprintf("%.12e",sqrt(sq/ref)):"NA")
      if(mx>1e-6){print "Matrix delta exceeds 1e-6",name >"/dev/stderr";exit 6}
    }' "v27/$path" "v30/$path" || badmatrix=1
done
exit "$badmatrix"
END_V16
cat >report.sh <<'END_V16'
set -eo pipefail
awk '
  $1=="V16_TIMING" {
    if(NF!=10 || $4!=35 || $3<1 || seen[$2]++) exit 2
    modes+=$3; count++
    for(i=5;i<=10;i++){if($i!~/^[0-9]+[.][0-9]+$/)exit 2;tot[i]+=$i}
  }
  END{
    if(count!=7 || modes!=21)exit 2
    split("prepare_and_upload read_response project assemble local check",name)
    print "stage\tseconds"
    for(i=5;i<=10;i++)printf "%s\t%.6f\n",name[i-4],tot[i]
  }' v30/ph.out >drhodv-profile.tsv

for mode in v27 v30; do
  awk '/freq .*THz.*cm-1/ {
    f=$(NF-1)
    if(f!~/^-?[0-9]+[.][0-9]+$/)exit 3
    print f; n++
  } END{if(n!=21)exit 3}' "$mode/ph.out" >"$mode/freq"
done

paste v27/freq v30/freq | awk '
 BEGIN{print "mode\tv27_cm-1\tv30_cm-1\tabs_delta_cm-1"}
 {d=$1-$2;if(d<0)d=-d;if(d>mx)mx=d;printf "%d\t%s\t%s\t%.8f\n",NR,$1,$2,d}
 END{print "Maximum frequency difference",mx+0 >"/dev/stderr";if(NR!=21||mx>0.100000001)exit 3}
' >frequencies.tsv || touch frequency.failed

printf 'version\tph_wall_s\tdrhodv_wall_s\tdvqpsi_us_on_s\tdvqpsi_us_s\tortho_s\tcg_s\n' >summary.tsv
for mode in v27 v30; do
  awk -v m="$mode" -v t="$(cat "$mode/seconds")" '
    $1=="drhodv" && $2==":" && $6=="WALL" && $5~/^[0-9]+[.][0-9]+s$/ {wall=$5+0}
    $1=="dvqpsi_us_on" && $6=="WALL" {nl=$5+0}
    $1=="dvqpsi_us" && $6=="WALL" {dv=$5+0}
    $1=="cgsolve" || $1=="ortho" {
      tstr=$0
      sub(/^.*CPU +/,"",tstr); sub(/ +WALL.*$/,"",tstr);gsub(/ /,"",tstr)
      if(tstr~/^([0-9]+m)?[0-9]+([.][0-9]+)?s$/){
         parts=split(tstr,z,"m");sec=(parts==2?60*z[1]:0)+z[parts];if($1=="ortho")o=sec;else cg=sec
      }
    }
    END{if(o<=0||cg<=0||wall<=0||t<=0||nl<=0||dv<=0)exit 4; printf "%s\t%.4f\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\n",m,t,wall,nl,dv,o,cg}
  ' "$mode/ph.out" >>summary.tsv
done
END_V16
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" cg27.cpp -L"$r/lib" -L"$r/hip/lib" -lhipfft -o libcg27.so
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" cg30.cpp -L"$r/lib" -L"$r/hip/lib" -lhipfft -o libcg30.so
source relocate.sh
for mode in v27 v30; do
 (cd "$base/build/PHonon";cmake -E cmake_link_script "$run/$mode.link")
 test -x "$run/$mode.x"
 ldd "$run/$mode.x" >"$mode.ldd"
 if grep -F 'not found' "$mode.ldd";then exit 3;fi
done
grep -Fq "$run/libcg27.so" v27.ldd
grep -Fq "$run/libcg30.so" v30.ldd
for mode in v27 v30; do
  mkdir -p "$mode/tmp"
  cp -a "$original/scf/tmp/AgLi3H3.save" "$mode/tmp/"
  bin="$run/$mode.x"
  (
    cd "$mode"
    echo "Running $mode"
    start=$(date +%s%N)
    timeout -k 8 650 "$bin" -in ../ph.in >ph.out 2>&1 || { tail -35 ph.out;exit 3; }
    end=$(date +%s%N)
    awk -v a="$start" -v b="$end" 'BEGIN{printf "%.4f\n",(b-a)/1e9}' >seconds
    grep -q 'JOB DONE' ph.out
    if grep -Eiq 'convergence NOT achieved|root not converged|Error in routine' ph.out;then exit 4;fi
    test "$(grep -ic 'Convergence has been achieved' ph.out)" -eq 7
    grep -Eq 'convergence threshold += +1[.]0E-20' ph.out
    grep -q 'V8_CHECK' ph.out
    test -s AgLi3H3.dyn
    grep -Eq 'number of k points= +35' ph.out
    grep -Eq '^V15_BATCH .*used_fft=[1-9]' ph.out
  )
done
grep -E '^V16_DEVICE .*gfx906' v30/ph.out
grep '^V16_CHECK ' v30/ph.out
grep -E '^V17_CHECK active=[1-9]' v30/ph.out
grep '^V18_CHECK ' v30/ph.out
grep -E '^V17_CHECK active=[1-9]' v27/ph.out
grep '^V18_CHECK ' v27/ph.out
matrix_rc=0
bash compare16.sh | tee matrix-check.tsv || matrix_rc=$?
bash report.sh
cat summary.tsv drhodv-profile.tsv
printf 'version\tfirst_prepare_s\tremaining_mean_s\n' >prepare.tsv
for mode in v27 v30; do
  grep -Eq '^V16_DEVICE .*gfx906' "$mode/ph.out"
  grep -q '^V16_CHECK ' "$mode/ph.out"
  awk -v m="$mode" '$1=="V16_TIMING"{if(++n==1)first=$5;else sum+=$5}END{if(n!=7)exit 5;printf "%s\t%.6f\t%.6f\n",m,first,sum/6}' "$mode/ph.out" >>prepare.tsv
done
cat prepare.tsv
awk 'NR==2{p=$2;d=$7}NR==3{printf "Gamma speedup ph %.4fx CG %.4fx\n",p/$2,d/$7}' summary.tsv
awk 'NR==2{a=$3+$6}NR==3{printf "ortho + drhodv V27 %.2fs V30 %.2fs\n",a,$3+$6}' summary.tsv
bash traffic.sh
awk -F'[ =]+' '
 /^V30_MIX /{sp=$3;ck=$5;re=$7}
 /^V8_STATS /{n=$3;ops=$5}
 END{if(n<1||ops<1)exit 18
 print "fp32_pct\tdp_calls\tchecks_per_solve\trestarts_per_solve"
 printf "%.4f\t%d\t%.6f\t%.6f\n",100*sp/ops,ops-sp,ck/n,re/n}' v30/ph.out |tee refinement.tsv
if ((matrix_rc));then echo "Matrix comparison failed";exit 6;fi
if test -e frequency.failed;then echo "Frequency comparison failed";exit 7;fi
echo "PASS_V30_888 $run"
