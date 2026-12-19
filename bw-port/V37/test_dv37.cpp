#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Z { double x,y; };
extern "C" int dv37_run(int p,int nr,int ngm,int have_core,double tpiba,
                        const Z*drho,Z*dv,const Z*drhoc,
                        const double*dmu,const double*grho,
                        const double*vrr,const double*vsr,
                        const double*vss,const double*vs,
                        const double*rho1,const double*qg,
                        const double*hfac,const int*nlp);
using C=std::complex<double>;
static constexpr double pi=3.141592653589793238462643383279502884;

static void fft(std::vector<C>&a,int batch,int n,int sign){
 const int nnr=n*n*n;
 for(int b=0;b<batch;b++){
  std::vector<C> old(a.begin()+b*nnr,a.begin()+(b+1)*nnr);
  for(int kz=0;kz<n;kz++)for(int ky=0;ky<n;ky++)for(int kx=0;kx<n;kx++){
   C sum=0.;
   for(int z=0;z<n;z++)for(int y=0;y<n;y++)for(int x=0;x<n;x++){
    double ang=sign*2*pi*(double(kx*x+ky*y+kz*z)/n);
    sum+=old[x+n*(y+n*z)]*C(std::cos(ang),std::sin(ang));
   }
   a[b*nnr+kx+n*(ky+n*kz)]=sum;
  }
 }
}

static std::vector<C> reference(int p,int nr,int ngm,bool have_core,double tpiba,
 const std::vector<C>&a,const std::vector<C>&core,const std::vector<double>&dmu,
 const std::vector<double>&grho,const std::vector<double>&vrr,
 const std::vector<double>&vsr,const std::vector<double>&vss,
 const std::vector<double>&vs,const std::vector<double>&rho1,
 const std::vector<double>&qg,const std::vector<double>&hfac,
 const std::vector<int>&nlp){
 int nnr=nr*nr*nr;size_t field=(size_t)p*nnr;double scal=1.0/nnr,fac=tpiba*scal;
 std::vector<C> tot(field),aux(field),w(field),gq((size_t)3*field);
 for(size_t i=0;i<field;i++){
  tot[i]=a[i]+(have_core?core[i]:C(0,0));aux[i]=dmu[i%nnr]*tot[i];
 }
 w=tot;fft(w,p,nr,-1);
 for(int ip=0;ip<p;ip++)for(int ig=0;ig<ngm;ig++){
  int idx=nlp[ig]-1;C z=w[ip*nnr+idx];
  for(int c=0;c<3;c++)gq[(ip*3+c)*nnr+idx]=C(0,fac*qg[ig*3+c])*z;
 }
 fft(gq,3*p,nr,+1);
 for(int ip=0;ip<p;ip++)for(int ir=0;ir<nnr;ir++){
  double g0=grho[3*ir],g1=grho[3*ir+1],g2=grho[3*ir+2],g2s=g0*g0+g1*g1+g2*g2;
  C d[3]={gq[(ip*3)*nnr+ir],gq[(ip*3+1)*nnr+ir],gq[(ip*3+2)*nnr+ir]};
  if(std::abs(rho1[ir])>1e-6&&g2s>1e-10){
   C s1=g0*d[0]+g1*d[1]+g2*d[2];
   aux[ip*nnr+ir]+=vrr[ir]*tot[ip*nnr+ir]+vsr[ir]*s1;
   C t=vsr[ir]*tot[ip*nnr+ir]+vss[ir]*s1;
   gq[(ip*3)*nnr+ir]=t*g0+vs[ir]*d[0];
   gq[(ip*3+1)*nnr+ir]=t*g1+vs[ir]*d[1];
   gq[(ip*3+2)*nnr+ir]=t*g2+vs[ir]*d[2];
  }else for(int c=0;c<3;c++)gq[(ip*3+c)*nnr+ir]=0.;
 }
 fft(gq,3*p,nr,-1);
 std::fill(w.begin(),w.end(),C(0,0));
 for(int ip=0;ip<p;ip++)for(int ig=0;ig<ngm;ig++){
  int idx=nlp[ig]-1;C d=0;
  for(int c=0;c<3;c++)d+=qg[ig*3+c]*gq[(ip*3+c)*nnr+idx];
  w[ip*nnr+idx]=C(0,fac)*d;
 }
 fft(w,p,nr,+1);
 for(size_t i=0;i<field;i++)aux[i]-=w[i];
 w=a;fft(w,p,nr,-1);fft(aux,p,nr,-1);
 for(auto&z:aux)z*=scal;
 for(int ip=0;ip<p;ip++)for(int ig=0;ig<ngm;ig++){
  int idx=nlp[ig]-1;aux[ip*nnr+idx]+=hfac[ig]*scal*w[ip*nnr+idx];
 }
 fft(aux,p,nr,+1);
 return aux;
}
static double maxabs(const std::vector<C>&v){double r=0;for(auto&z:v)r=std::max(r,std::abs(z));return r;}
static int run_case(int p,int nr,int ngm,bool have_core,unsigned seed){
 std::mt19937_64 rng(seed);std::uniform_real_distribution<double> u(-1,1);
 int nnr=nr*nr*nr;size_t field=(size_t)p*nnr;
 std::vector<C> a(field),core(field),dv(field);
 auto rnd=[&]{return u(rng);};
 for(auto&z:a)z=C(rnd(),rnd());for(auto&z:core)z=have_core?C(rnd(),rnd()):C(0,0);
 std::vector<double>dmu(nnr),grho(3*nnr),vrr(nnr),vsr(nnr),vss(nnr),vs(nnr),rho1(nnr);
 for(int i=0;i<nnr;i++){dmu[i]=rnd();vrr[i]=rnd();vsr[i]=rnd();vss[i]=rnd();vs[i]=rnd();rho1[i]=rnd();}
 for(auto&x:grho)x=rnd();
 std::vector<double>qg(3*ngm),hfac(ngm);std::vector<int>nlp(ngm);
 for(int ig=0;ig<ngm;ig++){
  for(int c=0;c<3;c++)qg[3*ig+c]=rnd()+.2;
  hfac[ig]=rnd();nlp[ig]=(int)((ig*17+3)%nnr)+1;
  if(std::find(nlp.begin(),nlp.begin()+ig,nlp[ig])!=nlp.begin()+ig)return 3;
 }
 double tpiba=1.37;
 int rc=dv37_run(p,nr,ngm,have_core?1:0,tpiba,
                 reinterpret_cast<const Z*>(a.data()),reinterpret_cast<Z*>(dv.data()),
                 reinterpret_cast<const Z*>(core.data()),dmu.data(),grho.data(),
                 vrr.data(),vsr.data(),vss.data(),vs.data(),rho1.data(),
                 qg.data(),hfac.data(),nlp.data());
 if(rc)return 10+rc;
 auto ref=reference(p,nr,ngm,have_core,tpiba,a,core,dmu,grho,vrr,vsr,vss,vs,
                    rho1,qg,hfac,nlp);
 double err=0.;for(size_t i=0;i<field;i++)err=std::max(err,std::abs(ref[i]-dv[i]));
 double rel=err/std::max(1.0,maxabs(ref));
 printf("case p=%d nr=%d core=%d max_ref=%.6e err=%.3e rel=%.3e\n",
        p,nr,(int)have_core,maxabs(ref),err,rel);
 return rel<1e-12?0:4;
}
int main(){
 int rc=0;
 rc|=run_case(2,4,9,false,17);if(rc)return rc;
 rc|=run_case(3,4,11,true,29);if(rc)return rc;
 rc|=run_case(1,3,7,true,41);if(rc)return rc;
 printf("PASS_DV37_MOCK\n");return rc;
}
