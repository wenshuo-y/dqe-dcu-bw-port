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
#define OK(expr) do{int bw37_rc=int(expr);if(bw37_rc){fprintf(stderr,"BW37_FATAL %s rc=%d\n",#expr,bw37_rc);std::exit(73);}}while(0)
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
