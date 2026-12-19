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
  static int ena47=-1; static void* pin47[16]; static int pin47n=0;
  if(ena47<0){const char* e47=getenv("BW47_NEW"); ena47=(e47 && !strcmp(e47,"on"))?1:0;}
  if(ena47){
   int seen=0; for(int q=0;q<pin47n;q++) if(pin47[q]==(void*)y){seen=1;break;}
   if(!seen && pin47n<16 && hipHostRegister((void*)y,(size_t)ld*(size_t)b*sizeof(ComplexPair),0)==0) pin47[pin47n++]=(void*)y;
  }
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
