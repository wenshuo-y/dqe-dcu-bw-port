#!/bin/bash -l
#SBATCH -J Ag888-V23
#SBATCH -p wzhdnormal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --gres=dcu:1
#SBATCH -t 00:12:00
#SBATCH -o Ag888-v23-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
original="$HOME/Ag888.6G4B6Psb"
base="$HOME/QE-Z100SM-v1/run-51472485.zvh4lE"
v8="$HOME/Ag-v8/AgLi3H3-51481883.5Hktda"
v15="$HOME/ag-v15-51602127.MBBjTi"
for f in ph.in ph.link scf/pw.in scf/out scf/tmp/AgLi3H3.save/data-file-schema.xml scf/tmp/AgLi3H3.save/wfc35.dat; do
  test -s "$original/$f" || { echo "Missing $original/$f"; exit 1; }
done
test -x "$original/ph.x"
grep -Eq '^[[:space:]]*8 +8 +8 +0 +0 +0' "$original/scf/pw.in"
grep -q 'convergence has been achieved' "$original/scf/out"
run=$(mktemp -d "$PWD/Ag888-v23-$SLURM_JOB_ID.XXXXXX")
echo "WORK=$run"
hostname
cd "$run"
trap 'echo "Failed line $LINENO ($BASH_COMMAND) in $PWD"' ERR
module purge
module load apps/git/2.30.2 compiler/gcc/12.2.0 compiler/cmake/3.25.0 mathlib/lapack/gnu/3.8.0 compiler/dtk/26.10
r=${ROCM_PATH:?DTK root missing}
export LD_LIBRARY_PATH="$run:$v8:$v15:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
export LC_ALL=C FC=$(command -v gfortran)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 QE_DCU_TEST=0 QE_V6_CHECK=0
command -v awk
cp -a "$original/pseudo" "$original/ph.in" .
cat >proj16.cpp <<'END_V16'
#include <cstdio>
#include <cstdlib>
#include <cstdint>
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
  if(rc){std::fprintf(stderr,"V16_FATAL %s code=%d\n",#expr,rc);std::exit(76);} \
} while(0)

template<class T> struct DeviceBuffer {
  T* ptr=nullptr;
  size_t count=0;
  void reserve(size_t need) {
    if(need<=count) return;
    if(ptr) CHECK(hipFree(ptr));
    CHECK(hipMalloc(reinterpret_cast<void**>(&ptr),need*sizeof(T)));
    count=need;
  }
};
static DeviceBuffer<ComplexPair> beta, response, weighted, projections;
static DeviceBuffer<double> vectors;
static rocblas_handle handle=nullptr;

static void init18(){
  if(!handle) {
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props,0));
    std::fprintf(stderr,"V16_DEVICE %s %s\n",props.name,props.gcnArchName);
    CHECK(rocblas_create_handle(&handle));
  }
}
__global__ void expand(int n,int bands,const ComplexPair* psi,const double* xyz,ComplexPair* rhs) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n*bands*4) return;
  int row=i%n, col=i/n, axis=col/bands;
  ComplexPair v=psi[(col%bands)*n+row];
  double factor=axis==0 ? 1.0 : xyz[3*row+axis-1];
  rhs[i]={v.re*factor,v.im*factor};
}
#else
static const ComplexPair* beta;
static const double* vectors;
static int stride;
#endif

extern "C" void v16_prepare(int n,int ld,int projectors,const ComplexPair* vkb,const double* xyz) {
#ifdef MOCK
  beta=vkb;
  vectors=xyz;
  stride=ld;
#else
  init18();
  beta.reserve(size_t(n)*projectors);
  vectors.reserve(3*size_t(n));
  CHECK(hipMemcpy2D(beta.ptr,n*sizeof(ComplexPair),vkb,ld*sizeof(ComplexPair),
                    n*sizeof(ComplexPair),projectors,hipMemcpyHostToDevice));
  CHECK(hipMemcpy(vectors.ptr,xyz,3*n*sizeof(double),hipMemcpyHostToDevice));
#endif
}

extern "C" void v16_project(int n,int ld,int projectors,int bands,const ComplexPair* psi,ComplexPair* out) {
#ifdef MOCK
  for(int j=0;j<4*bands;j++) {
    int band=j%bands, axis=j/bands;
    for(int p=0;p<projectors;p++) {
      ComplexPair acc{};
      for(int i=0;i<n;i++){
        auto v=psi[band*ld+i], u=beta[p*stride+i];
        double f=axis==0 ? 1.0 : vectors[3*i+axis-1];
        double re=v.re*f, im=v.im*f;
        acc.re+=u.re*re+u.im*im;
        acc.im+=u.re*im-u.im*re;
      }
      out[j*projectors+p]=acc;
    }
  }
#else
  int cols=4*bands, elements=n*cols;
  response.reserve(size_t(n)*bands);
  weighted.reserve(elements);
  projections.reserve(size_t(projectors)*cols);
  CHECK(hipMemcpy2D(response.ptr,n*sizeof(ComplexPair),psi,ld*sizeof(ComplexPair),
                    n*sizeof(ComplexPair),bands,hipMemcpyHostToDevice));
  expand<<<(elements+255)/256,256>>>(n,bands,response.ptr,vectors.ptr,weighted.ptr);
  CHECK(hipGetLastError());
  const rocblas_double_complex one{1.0,0.0},zero{0.0,0.0};
  CHECK(rocblas_zgemm(handle,rocblas_operation_conjugate_transpose,rocblas_operation_none,
                      projectors,cols,n,&one,
                      reinterpret_cast<const rocblas_double_complex*>(beta.ptr),n,
                      reinterpret_cast<const rocblas_double_complex*>(weighted.ptr),n,&zero,
                      reinterpret_cast<rocblas_double_complex*>(projections.ptr),projectors));
  CHECK(hipMemcpy(out,projections.ptr,size_t(projectors)*cols*sizeof(ComplexPair),hipMemcpyDeviceToHost));
#endif
}

#ifndef MOCK
__global__
#endif
void nl_kernel17(int n,int ld,int k,int b,const ComplexPair* v,const double* xyz,
                 const ComplexPair* p1,const ComplexPair* p2,ComplexPair* y){
#ifdef MOCK
  for(int i=0;i<n*b;i++){
#else
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n*b)return;
  {
#endif
    int row=i%n,band=i/n;
    auto acc=y[row+ld*band];
    for(int axis=0;axis<4;axis++){
      double w=axis?xyz[3*row+axis-1]:1.;
      auto coeff=axis?p2+(axis-1)*b*k:p1;
      for(int j=0;j<k;j++){
        auto c=coeff[band*k+j];
        if(c.re==0 && c.im==0)continue;
        auto u=v[row+ld*j];
        double re=u.re*w,im=u.im*w;
        acc.re+=re*c.re-im*c.im;
        acc.im+=re*c.im+im*c.re;
      }
    }
    y[row+ld*band]=acc;
  }
}
extern "C" void apply17(int n,int ld,int k,int b,const ComplexPair* v,const double* xyz,
                       const ComplexPair* p1,const ComplexPair* p2,ComplexPair* y){
#ifdef MOCK
  nl_kernel17(n,ld,k,b,v,xyz,p1,p2,y);
#else
  static DeviceBuffer<ComplexPair> coeff17;
  size_t width=n*sizeof(ComplexPair),pitch=ld*sizeof(ComplexPair),kb=size_t(k)*b;
  beta.reserve(size_t(n)*k);
  vectors.reserve(size_t(n)*3);
  response.reserve(size_t(n)*b);
  coeff17.reserve(kb*4);
  CHECK(hipMemcpy2D(beta.ptr,width,v,pitch,width,k,hipMemcpyHostToDevice));
  CHECK(hipMemcpy(vectors.ptr,xyz,3*n*sizeof(double),hipMemcpyHostToDevice));
  CHECK(hipMemcpy(coeff17.ptr,p1,kb*sizeof(ComplexPair),hipMemcpyHostToDevice));
  CHECK(hipMemcpy(coeff17.ptr+kb,p2,3*kb*sizeof(ComplexPair),hipMemcpyHostToDevice));
  CHECK(hipMemcpy2D(response.ptr,width,y,pitch,width,b,hipMemcpyHostToDevice));
  nl_kernel17<<<(n*b+255)/256,256>>>(n,n,k,b,beta.ptr,vectors.ptr,coeff17.ptr,coeff17.ptr+kb,response.ptr);
  CHECK(hipGetLastError());
  CHECK(hipMemcpy2D(y,pitch,response.ptr,width,width,b,hipMemcpyDeviceToHost));
#endif
}

#ifndef MOCK
__global__ void scale18(int n,int b,int m,ComplexPair* y,ComplexPair* p,const double* w){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<b*m){double a=w[i];p[i].re*=a;p[i].im*=a;}
  if(i<n*m){double a=w[b*m+i/n];y[i].re*=a;y[i].im*=a;}
}
#endif
extern "C" void apply18(int n,int ld,int b,int m,const ComplexPair* e,ComplexPair* y,const double* w,const double* occ){
#ifdef MOCK
  auto p=new ComplexPair[b];
  for(int j=0;j<m;j++){
    for(int k=0;k<b;k++){
      ComplexPair z{};
      for(int i=0;i<n;i++){
        auto a=e[k*ld+i],v=y[j*ld+i];
        z.re+=a.re*v.re+a.im*v.im;z.im+=a.re*v.im-a.im*v.re;
      }
      p[k]={z.re*w[j*b+k],z.im*w[j*b+k]};
    }
    for(int i=0;i<n;i++){
      ComplexPair z{};
      for(int k=0;k<b;k++){
        auto a=e[k*ld+i],v=p[k];
        z.re+=a.re*v.re-a.im*v.im;z.im+=a.re*v.im+a.im*v.re;
      }
      auto v=y[j*ld+i];y[j*ld+i]={z.re-occ[j]*v.re,z.im-occ[j]*v.im};
    }
  }
  delete[] p;
#else
  init18();
  size_t pitch=ld*sizeof(ComplexPair),width=n*sizeof(ComplexPair);
  beta.reserve(size_t(n)*b);response.reserve(size_t(n)*m);
  projections.reserve(size_t(b)*m);vectors.reserve(size_t(b+1)*m);
  CHECK(hipMemcpy2D(beta.ptr,width,e,pitch,width,b,hipMemcpyHostToDevice));
  CHECK(hipMemcpy2D(response.ptr,width,y,pitch,width,m,hipMemcpyHostToDevice));
  CHECK(hipMemcpy(vectors.ptr,w,b*m*sizeof(double),hipMemcpyHostToDevice));
  CHECK(hipMemcpy(vectors.ptr+b*m,occ,m*sizeof(double),hipMemcpyHostToDevice));
  using Z=rocblas_double_complex;
  const Z one{1.,0.},zero{0.,0.},minus{-1.,0.};
  auto E=reinterpret_cast<Z*>(beta.ptr),Y=reinterpret_cast<Z*>(response.ptr),P=reinterpret_cast<Z*>(projections.ptr);
  CHECK(rocblas_zgemm(handle,rocblas_operation_conjugate_transpose,rocblas_operation_none,b,m,n,&one,E,n,Y,n,&zero,P,b));
  scale18<<<(((n>b?n:b)*m+255)/256),256>>>(n,b,m,response.ptr,projections.ptr,vectors.ptr);
  CHECK(hipGetLastError());
  CHECK(rocblas_zgemm(handle,rocblas_operation_none,rocblas_operation_none,n,m,b,&one,E,n,P,b,&minus,Y,n));
  CHECK(hipMemcpy2D(y,pitch,response.ptr,width,width,m,hipMemcpyDeviceToHost));
#endif
}
END_V16
cat >drhodv16.f90 <<'END_V16'
! NC nonmagnetic specialization of QE PHonon/PH/drhodv.f90
! QE is distributed under GPL; see License in the Quantum ESPRESSO source.
subroutine drhodv16(nu0,nper,drhos)
  use iso_c_binding, only: c_int,c_int64_t,c_double,c_double_complex
  use ieee_arithmetic, only: ieee_is_finite
  use kinds, only: dp
  use ions_base, only: nat
  use klist, only: xk,ngk,igk_k
  use gvect, only: g
  use cell_base, only: tpiba
  use lsda_mod, only: nspin
  use wvfct, only: npwx,nbnd
  use uspp, only: nkb,vkb,okvan
  use becmod, only: bec_type,allocate_bec_type,deallocate_bec_type
  use fft_base, only: dffts
  use buffers, only: get_buffer
  use noncollin_module, only: noncolin,npol,nspin_mag
  use dynmat, only: dyn,dyn_rec
  use modes, only: u
  use units_lr, only: lrdwf,iudwf
  use eqv, only: dpsi
  use qpoint, only: nksq,ikks,ikqs
  use lrus, only: becp1
  use phus, only: alphap
  use uspp_init, only: init_us_2
  use control_flags, only: gamma_only
  use control_ph, only: lmultipole
  use control_lr, only: lgamma
  use mp_world, only: nproc
  implicit none
  integer, intent(in) :: nu0,nper
  complex(dp), intent(in) :: drhos(dffts%nnr,nspin_mag,nper)
  type(bec_type) :: dbec(nper),dalp(3,nper)
  complex(dp) :: work(3*nat,3*nat),rotated(3*nat,3*nat)
  complex(dp), allocatable :: block(:,:),ref(:,:)
  real(dp), allocatable :: xyz(:,:)
  real(dp) :: timer(6),error, scale
  integer :: ik,ikq,n,mu,axis,j,ig,rec,first,last
  integer(c_int64_t) :: start
  logical, save :: checked=.false.
  interface
    subroutine prepare(n,ld,nkb,vkb,xyz) bind(C,name="v16_prepare")
      import c_int,c_double,c_double_complex
      integer(c_int), value :: n,ld,nkb
      complex(c_double_complex), intent(in) :: vkb(*)
      real(c_double), intent(in) :: xyz(*)
    end subroutine
    subroutine project(n,ld,nkb,nbnd,dpsi,out) bind(C,name="v16_project")
      import c_int,c_double_complex
      integer(c_int), value :: n,ld,nkb,nbnd
      complex(c_double_complex), intent(in) :: dpsi(*)
      complex(c_double_complex), intent(out) :: out(*)
    end subroutine
  end interface
  if(nproc/=1.or.nspin/=1.or.nspin_mag/=1.or.npol/=1.or.noncolin.or.gamma_only.or. &
     okvan.or.lmultipole.or..not.lgamma.or.nat/=7.or.nkb<=0.or.nper<1) error stop 'V16 unsupported drhodv case'
  call start_clock('drhodv')
  timer=0
  allocate(block(nkb,4*nbnd),xyz(3,npwx))
  do mu=1,nper
    call allocate_bec_type(nkb,nbnd,dbec(mu))
    do axis=1,3
      call allocate_bec_type(nkb,nbnd,dalp(axis,mu))
    enddo
  enddo
  work=0
  do ik=1,nksq
    ikq=ikqs(ik)
    n=ngk(ikq)
    call system_clock(start)
    call init_us_2(n,igk_k(1,ikq),xk(1,ikq),vkb,.true.)
    do ig=1,n
      xyz(:,ig)=xk(:,ikq)+g(:,igk_k(ig,ikq))
    enddo
    call prepare(n,npwx,nkb,vkb,xyz)
    timer(1)=timer(1)+seconds_since(start)
    do mu=1,nper
      call system_clock(start)
      rec=(mu-1)*nksq+ik
      if(nksq>1.or.nper>1) call get_buffer(dpsi,lrdwf,iudwf,rec)
      timer(2)=timer(2)+seconds_since(start)
      call system_clock(start)
      call project(n,npwx,nkb,nbnd,dpsi,block)
      timer(3)=timer(3)+seconds_since(start)
      if(.not.checked) then
        call system_clock(start)
        allocate(ref(nkb,nbnd))
        error=0
        scale=1
        do axis=0,3
          if(axis==0) then
            ref=matmul(conjg(transpose(vkb(:n,:nkb))),dpsi(:n,:nbnd))
          else
            ref=matmul(conjg(transpose(vkb(:n,:nkb))),dpsi(:n,:nbnd)*spread(xyz(axis,:n),2,nbnd))
          endif
          first=axis*nbnd+1
          last=first+nbnd-1
          error=max(error,maxval(abs(ref-block(:,first:last))))
          scale=max(scale,maxval(abs(ref)))
        enddo
        if(.not.all(ieee_is_finite(abs(block))).or..not.ieee_is_finite(error).or. &
           error>1.0e-10_dp*scale) error stop 'V16 projection check failed'
        write(0,'(a,2(1x,es16.8))') 'V16_CHECK',error,scale
        deallocate(ref)
        timer(6)=timer(6)+seconds_since(start)
        checked=.true.
      endif
      call system_clock(start)
      dbec(mu)%k=block(:,:nbnd)
      do axis=1,3
        first=axis*nbnd+1
        last=first+nbnd-1
        dalp(axis,mu)%k=cmplx(0.0_dp,tpiba,dp)*block(:,first:last)
      enddo
      timer(4)=timer(4)+seconds_since(start)
    enddo
    call system_clock(start)
    call drhodvnl(ik,ikks(ik),nper,nu0,work,becp1,alphap,dbec,dalp)
    timer(4)=timer(4)+seconds_since(start)
  enddo
  call system_clock(start)
  rotated=0
  do j=1,3*nat
    do mu=nu0+1,nu0+nper
      rotated(mu,j)=sum(work(mu,:)*u(:,j))
    enddo
  enddo
  timer(4)=timer(4)+seconds_since(start)
  call system_clock(start)
  call drhodvloc(nu0,nper,drhos,rotated)
  timer(5)=timer(5)+seconds_since(start)
  dyn=dyn+rotated
  dyn_rec=dyn_rec+rotated
  do mu=1,nper
    call deallocate_bec_type(dbec(mu))
    do axis=1,3
      call deallocate_bec_type(dalp(axis,mu))
    enddo
  enddo
  call stop_clock('drhodv')
  write(0,'(a,3(1x,i0),6(1x,f13.6))') 'V16_TIMING',nu0,nper,nksq,timer
contains
  real(dp) function seconds_since(t)
    integer(c_int64_t), intent(in) :: t
    integer(c_int64_t) :: now,rate
    call system_clock(now,rate)
    seconds_since=real(now-t,dp)/real(rate,dp)
  end function
end subroutine
END_V16
cat >link.sh <<'END_V16'
mods=()
while IFS= read -r dir;do mods+=("-I$dir");done < <(find "$base/build" -name '*.mod' -printf '%h\n' | sort -u)
"$FC" -O2 -ffree-line-length-none "${mods[@]}" -c drhodv16.f90 -o drhodv16.o
objcopy --redefine-sym drhodv16_=__wrap_drhodv_ drhodv16.o wrap16.o
sed "s|-Wl,--wrap=dvqpsi_us_|$run/wrap16.o $run/libproj16.so -Wl,--wrap=drhodv_,--wrap=dvqpsi_us_|;s|-o $original/ph.x |-o $run/ph.x |" "$original/ph.link" > "$run/ph.link"
grep -Fq -- "--wrap=drhodv_" "$run/ph.link"
grep -Fq -- "-o $run/ph.x " "$run/ph.link"
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph.link")
nm "$run/ph.x" | awk '$3=="__wrap_drhodv_"{found=1}END{exit !found}'
END_V16
cat >nl17.f90 <<'END_V17'
!
! Copyright (C) 2001-2008 Quantum ESPRESSO group
! This file is distributed under the terms of the
! GNU General Public License. See the file `License'
! in the root directory of the present distribution,
! or http://www.gnu.org/copyleft/gpl.txt .
!
!
!----------------------------------------------------------------------
SUBROUTINE nl17 (ik, uact, becp1, alphap)
   !----------------------------------------------------------------------
   !! This routine calculates \(\text{dV_bare}/\text{dtau}\cdot\text{psi}\)
   !! for one perturbation with a given q.  
   !! The displacements are described by a vector uact.  
   !! The result is stored in \(\text{dvpsi}\). The routine is called for
   !! each k-point and for each pattern u. It computes simultaneously all
   !! the bands.  
   !! This routine implements Eq. (B29) of PRB 64, 235118 (2001).
   !! Only the contribution of the nonlocal potential is calculated here;
   !! both norm-conserving term and ultrasoft correction are calculated here.
   !
   !
   USE kinds, only : DP
   USE cell_base, ONLY : tpiba
   USE gvect,     ONLY : g
   USE klist,     ONLY : xk, ngk, igk_k
   USE ions_base, ONLY : nat, ityp, ntyp => nsp
   USE lsda_mod,  ONLY : lsda, current_spin, isk, nspin
   USE wvfct,     ONLY : nbnd, npwx, et
   USE noncollin_module, ONLY : noncolin, npol, lspinorb
   USE uspp, ONLY: okvan, nkb, vkb, ofsbeta
   USE uspp_param, ONLY: nh, nhm
   USE phus,      ONLY : int1, int1_nc, int2, int2_so

   USE qpoint,     ONLY : nksq, ikks, ikqs
   USE becmod,     ONLY : bec_type
   USE eqv,        ONLY : dvpsi
   USE control_lr, ONLY : lgamma

   use iso_c_binding
   use ieee_arithmetic
   use mp_world, only: nproc
   IMPLICIT NONE
   logical,save::first17=.true.
   real(dp),allocatable::xyz(:,:)
   complex(dp),allocatable::saved(:,:),answer(:,:)
   real(dp)::err17,scale17
   integer::active17
   interface
     subroutine apply17(n,ld,k,b,v,xyz,p1,p2,y) bind(C,name="apply17")
       import c_int,c_double,c_double_complex
       integer(c_int),value::n,ld,k,b
       complex(c_double_complex),intent(in)::v(*),p1(*),p2(*)
       real(c_double),intent(in)::xyz(*)
       complex(c_double_complex),intent(inout)::y(*)
     end subroutine
   end interface
   !
   integer :: ik
   !! input: the k point
   complex(DP) :: uact(3*nat)
   !! input: the pattern of displacements
   TYPE(bec_type) :: becp1(nksq), alphap(3,nksq)
   !
   !   ... local variables
   !

   integer :: na, nb, mu, nu, ikk, ikq, ig, igg, nt, ibnd, ijkb0, &
        ikb, jkb, ih, jh, ipol, is, js, ijs, npwq
   ! counter on atoms
   ! counter on modes
   ! the point k
   ! the point k+q
   ! counter on G vectors
   ! auxiliary counter on G vectors
   ! counter on atomic types
   ! counter on bands
   ! auxiliary variable for counting
   ! counter on becp functions
   ! counter on becp functions
   ! counter on n index
   ! counter on m index
   ! counter on polarizations

   real(DP), parameter :: eps = 1.d-12

   complex(DP), allocatable :: ps1 (:,:), ps2 (:,:,:), aux (:), deff_nc(:,:,:,:)
   real(DP), allocatable :: deff(:,:,:)
   complex(DP), allocatable :: ps1_nc (:,:,:), ps2_nc (:,:,:,:)
   ! work space
   complex(DP), allocatable :: temp_ps1 (:), temp_ps2 (:,:)
   complex(DP), allocatable :: temp_ps1_nc (:,:), temp_ps2_nc (:,:,:)
   ! temporary buffers
   complex(DP), allocatable :: temp_alphap_nc (:,:), temp_becp1_nc (:,:)
   complex(DP), allocatable :: temp_alphap_k (:), temp_becp1_k (:)
   ! temporary buffers for alphap and becp1
   real(DP), allocatable :: temp_reduction (:)
   ! temporary buffer for reduction operations
   complex(DP), allocatable :: temp_ps2_values (:), temp_ps2_nc_values (:,:)
   complex(DP), allocatable :: temp_dvpsi (:)
   ! temporary buffers for ps2 values and dvpsi

   logical :: ok

   if(nproc/=1.or.noncolin.or.nspin/=1.or.npol/=1.or.okvan.or.nat/=7.or..not.lgamma.or.nkb<=0) error stop 'Unsupported V17'
   call start_clock ('dvqpsi_us_on')
   IF (noncolin) THEN
      allocate (ps1_nc(nkb , npol, nbnd))
      allocate (ps2_nc(nkb , npol, nbnd , 3))
      allocate (deff_nc(nhm, nhm, nat, nspin))
      allocate (temp_ps1_nc(nkb, npol))
      allocate (temp_ps2_nc(nkb, npol, 3))
      allocate (temp_alphap_nc(nkb, npol))
      allocate (temp_becp1_nc(nkb, npol))
   ELSE
      allocate (ps1 ( nkb , nbnd))
      allocate (ps2 ( nkb , nbnd , 3))
      allocate (deff(nhm, nhm, nat))
      allocate (temp_ps1(nkb))
      allocate (temp_ps2(nkb, 3))
      allocate (temp_alphap_k(nkb))
      allocate (temp_becp1_k(nkb))
   END IF
   allocate (aux ( npwx))
   allocate (temp_reduction(nbnd))
   IF (noncolin) THEN
      allocate (temp_ps2_nc_values(nbnd, npol))
   ELSE
      allocate (temp_ps2_values(nbnd))
   END IF
   allocate (temp_dvpsi(npwx))
   ikk = ikks(ik)
   ikq = ikqs(ik)
   IF (lsda) current_spin = isk (ikk)
   !
   !   we first compute the coefficients of the vectors
   !
   IF (noncolin) THEN
      ps1_nc(:,:,:)   = (0.d0, 0.d0)
      ps2_nc(:,:,:,:) = (0.d0, 0.d0)
   ELSE
      ps1(:,:)   = (0.d0, 0.d0)
      ps2(:,:,:) = (0.d0, 0.d0)
   END IF
   DO ibnd = 1, nbnd
      ! Initialize temporary buffers
      IF (noncolin) THEN
         temp_ps1_nc(:,:) = (0.d0, 0.d0)
         temp_ps2_nc(:,:,:) = (0.d0, 0.d0)
         temp_becp1_nc(:,:) = becp1(ik)%nc(:,:,ibnd)
      ELSE
         temp_ps1(:) = (0.d0, 0.d0)
         temp_ps2(:,:) = (0.d0, 0.d0)
         temp_becp1_k(:) = becp1(ik)%k(:,ibnd)
      END IF
      
      IF (noncolin) THEN
         CALL compute_deff_nc(deff_nc,et(ibnd,ikk))
      ELSE
         CALL compute_deff(deff,et(ibnd,ikk))
      ENDIF
      DO na = 1, nat
         ijkb0 = ofsbeta(na) 
         nt = ityp(na) 
         mu = 3 * (na - 1)
         ! First loop: deff calculation
         IF ( abs (uact (mu + 1) ) + &
              abs (uact (mu + 2) ) + &
              abs (uact (mu + 3) ) > eps) THEN
            DO ih = 1, nh (nt)
               ikb = ijkb0 + ih
               DO jh = 1, nh (nt)
                  jkb = ijkb0 + jh
                  DO ipol = 1, 3
                     ! Copy alphap for current ipol and ibnd
                     IF (noncolin) THEN
                        temp_alphap_nc(:,:) = alphap(ipol, ik)%nc(:,:,ibnd)
                     ELSE
                        temp_alphap_k(:) = alphap(ipol, ik)%k(:,ibnd)
                     END IF
                     
                     IF (noncolin) THEN
                        ijs=0
                        DO is=1,npol
                           DO js=1,npol
                              ijs=ijs+1
                              temp_ps1_nc(ikb,is)=temp_ps1_nc(ikb,is) +  &
                                 deff_nc(ih,jh,na,ijs) * &
                                 temp_alphap_nc(jkb,js)* &
                                  uact(mu + ipol)
                              temp_ps2_nc(ikb,is,ipol)=               &
                                     temp_ps2_nc(ikb,is,ipol)+        &
                                     deff_nc(ih,jh,na,ijs) *          &
                                     temp_becp1_nc(jkb,js) *      &
                                     (0.d0,-1.d0) * uact(mu+ipol) * tpiba
                           END DO
                        END DO
                     ELSE
                        temp_ps1 (ikb) = temp_ps1 (ikb) +      &
                                   deff(ih, jh, na) *            &
                           temp_alphap_k(jkb) * uact (mu + ipol)
                        temp_ps2 (ikb, ipol) = temp_ps2 (ikb, ipol) +&
                             deff(ih,jh,na)*temp_becp1_k(jkb) *  &
                             (0.0_DP,-1.0_DP) * uact (mu + ipol) * tpiba
                     ENDIF
                     IF (okvan) THEN
                        IF (noncolin) THEN
                           ijs=0
                           DO is=1,npol
                              DO js=1,npol
                                 ijs=ijs+1
                                 temp_ps1_nc(ikb,is)=temp_ps1_nc(ikb,is)+ &
                                    int1_nc(ih,jh,ipol,na,ijs) *     &
                                    temp_becp1_nc(jkb,js)*uact(mu+ipol)
                              END DO
                           END DO
                        ELSE
                           temp_ps1 (ikb) = temp_ps1 (ikb) + &
                             (int1 (ih, jh, ipol,na, current_spin) * &
                             temp_becp1_k(jkb) ) * uact (mu +ipol)
                        END IF
                     END IF
                  ENDDO ! ipol
               ENDDO ! jh
            ENDDO ! ih
         END IF  ! uact>0
      enddo  ! na
      ! Second loop: okvan nb loop
      IF (okvan) THEN
         DO nb = 1, nat
            nu = 3 * (nb - 1)
            IF ( abs (uact (nu + 1) ) + &
                 abs (uact (nu + 2) ) + &
                 abs (uact (nu + 3) ) > eps) THEN
               DO na = 1, nat
                  ijkb0 = ofsbeta(na) 
                  nt = ityp(na) 
                  DO ih = 1, nh (nt)
                     ikb = ijkb0 + ih
                     DO jh = 1, nh (nt)
                        jkb = ijkb0 + jh
                        DO ipol = 1, 3
                           IF (noncolin) THEN
                              IF (lspinorb) THEN
                                 ijs=0
                                 DO is=1,npol
                                    DO js=1,npol
                                       ijs=ijs+1
                                       temp_ps1_nc(ikb,is)= &
                                                 temp_ps1_nc(ikb,is)+ &
                                       int2_so(ih,jh,ipol,nb,na,ijs)* &
                                        temp_becp1_nc(jkb,js)*uact(nu+ipol)
                                    END DO
                                 END DO
                              ELSE
                                 DO is=1,npol
                                    temp_ps1_nc(ikb,is)=temp_ps1_nc(ikb,is)+ &
                                       int2(ih,jh,ipol,nb,na) * &
                                       temp_becp1_nc(jkb,is)*uact(nu+ipol)
                                 END DO
                              END IF
                           ELSE
                              temp_ps1 (ikb) = temp_ps1 (ikb) + &
                                  (int2 (ih, jh, ipol, nb, na) * &
                                   temp_becp1_k(jkb) ) * uact (nu + ipol)
                           END IF
                        ENDDO ! ipol
                     ENDDO ! jh
                  ENDDO ! ih
               ENDDO  ! na
            END IF  ! uact>0
         ENDDO  ! nb
      ENDIF  ! okvan
      
      ! Assign temporary buffers to original arrays
      IF (noncolin) THEN
         ps1_nc(:,:,ibnd) = temp_ps1_nc(:,:)
         ps2_nc(:,:,ibnd,:) = temp_ps2_nc(:,:,:)
      ELSE
         ps1(:,ibnd) = temp_ps1(:)
         ps2(:,ibnd,:) = temp_ps2(:,:)
      END IF
   ENDDO ! nbnd
   !
   !      This term is proportional to beta(k+q+G)
   ! 
   npwq = ngk(ikq)
   allocate(xyz(3,npwq))
   do ig=1,npwq
      xyz(:,ig)=xk(:,ikq)+g(:,igk_k(ig,ikq))
   enddo
   active17=0
   do ipol=1,3
     do ikb=1,nkb
       if(any(abs(ps2(ikb,:,ipol))>eps))then
         active17=active17+1
       else
         ps2(ikb,:,ipol)=0
       endif
     enddo
   enddo
   if(first17.and.active17>0)then
     allocate(saved(npwx,nbnd),answer(npwx,nbnd))
     saved=dvpsi(:,1:nbnd)
   endif
   call apply17(npwq,npwx,nkb,nbnd,vkb,xyz,ps1,ps2,dvpsi)
   deallocate(xyz)
   if(allocated(saved))then
     answer=dvpsi(:,1:nbnd)
     dvpsi(:,1:nbnd)=saved

   IF (nkb.gt.0) THEN
      IF (noncolin) THEN
         call zgemm ('N', 'N', npwq, nbnd*npol, nkb, &
          (1.d0, 0.d0), vkb, npwx, ps1_nc, nkb, (1.d0, 0.d0) , dvpsi, npwx)
      ELSE
         call zgemm ('N', 'N', npwq, nbnd, nkb, &
          (1.d0, 0.d0) , vkb, npwx, ps1, nkb, (1.d0, 0.d0) , dvpsi, npwx)
      END IF
   END IF
   !
   !      This term is proportional to (k+q+G)_\alpha*beta(k+q+G)
   !
   DO ipol = 1, 3
      DO ikb = 1, nkb
         ok = .false.
         IF (noncolin) THEN
            ! Copy data to contiguous buffer for reduction
            temp_reduction(1:nbnd) = abs(ps2_nc(ikb, 1, 1:nbnd, ipol))
            ok = any(temp_reduction(1:nbnd) .gt. eps)
            if (.not. ok) then
               temp_reduction(1:nbnd) = abs(ps2_nc(ikb, 2, 1:nbnd, ipol))
               ok = any(temp_reduction(1:nbnd) .gt. eps)
            ENDIF
         ELSE
            ! Copy data to contiguous buffer for reduction
            temp_reduction(1:nbnd) = abs(ps2(ikb, 1:nbnd, ipol))
            ok = any(temp_reduction(1:nbnd) .gt. eps)
         ENDIF
         IF (ok) THEN
            DO ig = 1, npwq
               igg = igk_k (ig,ikq)
               aux (ig) =  vkb(ig, ikb) * (xk(ipol, ikq) + g(ipol, igg) )
            ENDDO
            
            ! Copy ps2 values to contiguous buffer
            IF (noncolin) THEN
               temp_ps2_nc_values(1:nbnd, 1) = ps2_nc(ikb, 1, 1:nbnd, ipol)
               temp_ps2_nc_values(1:nbnd, 2) = ps2_nc(ikb, 2, 1:nbnd, ipol)
            ELSE
               temp_ps2_values(1:nbnd) = ps2(ikb, 1:nbnd, ipol)
            END IF
            
            DO ibnd = 1, nbnd
               ! Initialize temp_dvpsi to zero for each band
               temp_dvpsi(1:npwq) = (0.0_DP, 0.0_DP)
               
               IF (noncolin) THEN
                  call zaxpy(npwq, temp_ps2_nc_values(ibnd,1), aux, 1, temp_dvpsi, 1)
                  ! Copy temp_dvpsi to dvpsi for first spin component
                  dvpsi(1:npwq, ibnd) = dvpsi(1:npwq, ibnd) + temp_dvpsi(1:npwq)
                  
                  ! Reset temp_dvpsi for second spin component
                  temp_dvpsi(1:npwq) = (0.0_DP, 0.0_DP)
                  call zaxpy(npwq, temp_ps2_nc_values(ibnd,2), aux, 1, temp_dvpsi, 1)
                  ! Copy temp_dvpsi to dvpsi for second spin component
                  dvpsi(1+npwx:npwx+npwq, ibnd) = dvpsi(1+npwx:npwx+npwq, ibnd) + temp_dvpsi(1:npwq)
               ELSE
                  call zaxpy(npwq, temp_ps2_values(ibnd), aux, 1, temp_dvpsi, 1)
                  ! Copy temp_dvpsi to dvpsi
                  dvpsi(1:npwq, ibnd) = dvpsi(1:npwq, ibnd) + temp_dvpsi(1:npwq)
               END IF
            ENDDO
         ENDIF
      ENDDO
   ENDDO
     err17=maxval(abs(answer(:npwq,:)-dvpsi(:npwq,1:nbnd)))
     scale17=max(1.d0,maxval(abs(dvpsi(:npwq,1:nbnd))))
     if(.not.all(ieee_is_finite(abs(answer(:npwq,:)))).or..not.all(ieee_is_finite(abs(dvpsi(:npwq,1:nbnd)))).or. &
        err17>1.d-10*scale17)error stop 'V17 mismatch'
     write(0,'(a,i0,2(1x,es16.8))') 'V17_CHECK active=',active17,err17,scale17
     dvpsi(:,1:nbnd)=answer
     deallocate(saved,answer)
     first17=.false.
   endif
   deallocate (aux)
   deallocate (temp_reduction)
   if (noncolin) then
      deallocate (temp_ps2_nc_values)
   else
      deallocate (temp_ps2_values)
   end if
   deallocate (temp_dvpsi)
   IF (noncolin) THEN
      deallocate (ps2_nc)
      deallocate (ps1_nc)
      deallocate (deff_nc)
      deallocate (temp_ps1_nc)
      deallocate (temp_ps2_nc)
      deallocate (temp_alphap_nc)
      deallocate (temp_becp1_nc)
   ELSE
      deallocate (ps2)
      deallocate (ps1)
      deallocate (deff)
      deallocate (temp_ps1)
      deallocate (temp_ps2)
      deallocate (temp_alphap_k)
      deallocate (temp_becp1_k)
   END IF

   call stop_clock ('dvqpsi_us_on')
   RETURN
END SUBROUTINE nl17
END_V17
cat >link17.sh <<'END_V17'
mv ph.x v16.x
"$FC" -O3 -ffree-line-length-none "${mods[@]}" -c nl17.f90 -o nl17.o
objcopy --redefine-sym dvqpsi_us_only_=nl17_ "$original/bare.o" bare17.o
nm bare17.o | awk '$2=="nl17_"{found=1}END{exit !found}'
sed "s|$original/bare.o |$run/bare17.o $run/nl17.o |" ph.link >ph17.link
grep -Fq "$run/nl17.o " ph17.link
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph17.link")
test -x ph.x
END_V17
cat >ortho18.f90 <<'END_V18'
! Adapted from QE LR_Modules/orthogonalize.f90 (GPL)
subroutine ortho18(y,e,ik,iq,d,n,computed)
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
 interface
   subroutine apply(n,ld,b,m,e,y,w,occ) bind(C,name="apply18")
    import c_int,c_double,c_double_complex
    integer(c_int),value::n,ld,b,m
    complex(c_double_complex),intent(in)::e(*)
    complex(c_double_complex),intent(inout)::y(*)
    real(c_double),intent(in)::w(*),occ(*)
   end subroutine
 end interface
 if(nproc/=1.or.noncolin.or.npol/=1.or.nspin/=1.or.okvan.or.twochem.or.gamma_only.or..not.lgamma.or. &
   .not.lgauss.or.ltetra.or.computed.or.degauss<=0)error stop 'unsupported ortho18'
 m=nbnd_occ(ik)
 if(m<1.or.m>nbnd.or.n<1.or.n>npwx)error stop 'ortho18 dimensions'
 if(first)then
   allocate(ref(npwx,nbnd),tmp(npwx,nbnd))
   ref=y
   call ref18(ref,e,ik,iq,tmp,n,computed)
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
 call s_psi(npwx,n,nbnd,e,d)
 call apply(n,npwx,nbnd,m,e,y,w,occ)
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
END_V18
cat >link18.sh <<'END_V18'
mv ph.x v17.x
"$FC" -O3 -ffree-line-length-none "${mods[@]}" -c ortho18.f90 -o ortho18.o
objcopy --redefine-sym ortho18_=__wrap_orthogonalize_ --redefine-sym ref18_=__real_orthogonalize_ ortho18.o wrap18.o
sed "s|$run/nl17.o |$run/nl17.o $run/wrap18.o -Wl,--wrap=orthogonalize_ |" ph17.link >ph18.link
grep -Fq "$run/wrap18.o " ph18.link
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph18.link")
nm ph.x | awk '$3=="__wrap_orthogonalize_"{ok=1}END{exit !ok}'
END_V18
cat >cg19.cpp <<'END_V19'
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
static long long hits19,miss19,saved19,allocated19;
static double lookup19;
static void report5(){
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
extern "C" void run19(int n,int m,int r,int k,int grid,const int*map,const double*v,const double*t,const double*pre,const double*e,const Z*b,Z*x,const Z*u,const Z*ev,int slot,int ldu,int ldev,const double*d,const double*q,double alpha,double tol,int*it,double*err){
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
  std::atexit(report5);
 }
 int nm=n*m,p=r+k;
 if(cached.empty()||memcmp(cached.data(),v,grid*8)){send5(V,v,grid);cached.assign(v,v+grid);}
 send5(I,map,n);send5(T,t,n);send5(P,pre,nm);send5(E,e,m);send5(X,x,nm);send5(B,b,nm);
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
END_V19
cat >cg19.f90 <<'END_V19'
subroutine solve5(ch,cg,e,b,x,diag,ld,n,tol,ik,kter,conv,anorm,m,pol)
 use iso_c_binding
 use ieee_arithmetic
 use wvfct, only:current_k,npwx,g2kin
 use klist, only:igk_k
 use fft_base,only:dffts
 use scf,only:vrs
 use lsda_mod,only:current_spin,nspin
 use control_lr,only:alpha_pv,nbnd_occ,lgamma
 use control_flags,only:gamma_only
 use uspp,only:deeq,qq_at,ofsbeta,vkb,nkb,okvan
 use uspp_param,only:nh
 use ions_base,only:nat,ityp
 use eqv,only:evq
 use qpoint,only:ikqs
 implicit none
 external ch,cg
 integer ld,n,ik,kter,m,pol
 logical conv
 real(8) e(m),diag(ld,m),tol,anorm
 complex(8) b(ld,m),x(ld,m)
 integer map(n),i,j,l,k,g,r
 integer,save:: count=0
 complex(8),allocatable::tmp(:,:),ref(:,:),xx(:,:),bb(:,:)
 real(8),allocatable::d(:,:),q(:,:),pre(:,:)
 real(8) er
 interface
 subroutine run(n,m,r,k,g,map,v,t,pre,e,b,x,u,ev,slot,ldu,ldev,d,q,a,tol,it,err) bind(C,name="run19")
 import
 integer(c_int),value::n,m,r,k,g,slot,ldu,ldev
 integer(c_int)::map(*),it
 real(c_double)::v(*),t(*),pre(*),e(*),d(*),q(*),err
 real(c_double),value::a,tol
 complex(c_double_complex)::b(*),x(*),u(*),ev(*)
 end subroutine
 end interface
 current_k=ikqs(ik)
 k=nbnd_occ(current_k)
 r=nkb
 g=dffts%nnr
 if(.not.lgamma.or.gamma_only.or.nspin/=1.or.pol/=1.or.nat/=7.or.okvan) error stop 'V8: AgLi3H3 NC only'
 if(ld/=npwx.or.n>ld.or.n>16384.or.n<1.or.m<1.or.m>32.or.k<1.or.k>32.or.r<1.or.r>128)error stop 'V8 dimensions'
 if(g/=110592.or.dffts%nr1x/=48.or.dffts%nr2x/=48.or.dffts%nr3/=48.or.dffts%has_task_groups)error stop 'V8 grid'
 if(count==0)write(0,*) 'V8_DIM',lgamma,n,m,k,r,g
 call start_clock('cgsolve')
 allocate(d(r,r),q(r,r),pre(n,m),xx(n,m),bb(n,m))
 d=0;q=0
 do i=1,nat
   j=ofsbeta(i);l=nh(ityp(i))
   d(j+1:j+l,j+1:j+l)=deeq(1:l,1:l,i,current_spin)

 enddo
 do i=1,n
   map(i)=dffts%nl(igk_k(i,current_k))-1
 enddo
 if(minval(map)<0.or.maxval(map)>=g)error stop 'V8 index'




 pre=diag(:n,:);xx=x(:n,:);bb=b(:n,:)
 call run(n,m,r,k,g,map,vrs(1,current_spin),g2kin,pre,e,bb,xx,vkb,evq,current_k,size(vkb,1),size(evq,1),d,q,alpha_pv,tol,kter,anorm)
 x=0;x(:n,:)=xx
 if(.not.all(ieee_is_finite(abs(xx))).or..not.ieee_is_finite(anorm).or.anorm>=tol)error stop 'CG failure'
 conv=.true.;count=count+1
 if(count<=3.or.mod(count,32)==0)then
   allocate(ref(ld,m))
   call ch(n,x,ref,e,ik,m)
   er=maxval(sqrt(sum(abs(ref(:n,:)-bb)**2*pre,dim=1)))
   write(0,*) 'V8_CHECK',count,kter,er,tol
   if(.not.ieee_is_finite(er).or.er>max(1.1d0*tol,1d-11))error stop 'V8 true residual'
 endif
 call stop_clock('cgsolve')
end subroutine
END_V19
cat >link19.sh <<'END_V19'
mv ph.x v18.x
"$FC" -O2 -ffree-line-length-none "${mods[@]}" -c cg19.f90 -o cg19.o
objcopy --redefine-sym solve5_=__wrap_cgsolve_all_ cg19.o wrap19.o
sed -E "s|[^ ]+/wrap8.o [^ ]+/libcg15.so |$run/wrap19.o $run/libcg19.so |" ph18.link >ph19.link
grep -Fq "$run/wrap19.o $run/libcg19.so " ph19.link
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph19.link")
nm ph.x | awk '$2=="run19"{ok=1}END{exit !ok}'
END_V19
cat >cg20.cpp <<'END_V20'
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
__global__ void finish5(int count,int n,int p,Z*u,Z*x,Z*y,Z*f,double*t,double*e,Z*rhs,Bands15 bands,int grid,const int*map,const Z*w){
 LOOP(count){
  int j=i%n,b=i/n,s=bands.id[b]*n+j;
  Z z=w[b*grid+map[j]];
  Z a=plus5(Z{z.x/grid,z.y/grid},scale5(x[s],t[j]-e[bands.id[b]]));
  for(int l=0;l<p;l++)a=plus5(a,times5(u[j+l*n],f[b*p+l]));
  y[s]=rhs?plus5(a,scale5(rhs[s],-1)):a;
 }
}
__global__ void dir5(BLOCK int n,Z*g,Z*h,double*pre,double*rho,double tol,int iter,Z*y,Z*x){
 START
 int off=ib*n;
 if(iter && rho[ib]<=0)return;
 if(iter){
 Z a={0,0};
 for(int i=off+lane;i<off+n;i+=stride){a.x+=dot5(h[i],g[i]);a.y+=dot5(h[i],y[i]);}
 a=reduce5(a);
 double lambda=-a.x/a.y;
 for(int i=off+lane;i<off+n;i+=stride){
  x[i]=plus5(x[i],scale5(h[i],lambda));g[i]=plus5(g[i],scale5(y[i],lambda));
 }

#ifndef MOCK
  // Complete all reads of the first shared reduction before reusing scratch.
  __syncthreads();
#endif
 }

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
static int solves5,ops5;
static long long traffic5;
static double wall5;
static long long full15,used15;
static long long hits19,miss19,saved19,allocated19;
static double lookup19;
static void report5(){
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
extern "C" void run19(int n,int m,int r,int k,int grid,const int*map,const double*v,const double*t,const double*pre,const double*e,const Z*b,Z*x,const Z*u,const Z*ev,int slot,int ldu,int ldev,const double*d,const double*q,double alpha,double tol,int*it,double*err){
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
  std::atexit(report5);
 }
 int nm=n*m,p=r+k;
 if(cached.empty()||memcmp(cached.data(),v,grid*8)){send5(V,v,grid);cached.assign(v,v+grid);}
 send5(I,map,n);send5(T,t,n);send5(P,pre,nm);send5(E,e,m);send5(X,x,nm);send5(B,b,nm);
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
  OK(hipMemset(W,0,grid*active*16));
  RUN(scatter,na,na,n,grid,I,src,W,bands);
  OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_BACKWARD));
  RUN(product,grid*active,grid*active,grid,W,V);
  OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_FORWARD));
  BATCH(proj5,p*active,n,p,U,src,C,bands);
  RUN(coeff5,p*active,p*active,p,r,C,F,D,Q,E,alpha,bands);
  RUN(finish5,na,na,n,p,U,src,dst,F,T,E,iter?nullptr:B,bands,grid,I,W);
  BATCH(dir5,m,n,G,H,P,R,tol,iter,Y,X);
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
END_V20
cat >link20.sh <<'END_V20'
mv ph.x v19.x
sed "s|$run/libcg19.so |$run/libcg20.so |" ph19.link >ph20.link
grep -Fq "$run/libcg20.so " ph20.link
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph20.link")
test -x ph.x
END_V20
cat >cg21.f90 <<'END_V21'
subroutine solve5(ch,cg,e,b,x,diag,ld,n,tol,ik,kter,conv,anorm,m,pol)
 use iso_c_binding
 use ieee_arithmetic
 use wvfct, only:current_k,npwx,g2kin
 use klist, only:igk_k
 use fft_base,only:dffts
 use scf,only:vrs
 use lsda_mod,only:current_spin,nspin
 use control_lr,only:alpha_pv,nbnd_occ,lgamma
 use control_flags,only:gamma_only
 use uspp,only:deeq,qq_at,ofsbeta,vkb,nkb,okvan
 use uspp_param,only:nh
 use ions_base,only:nat,ityp
 use eqv,only:evq
 use qpoint,only:ikqs
 implicit none
 external ch,cg
 integer ld,n,ik,kter,m,pol
 logical conv
 real(8) e(m),diag(ld,m),tol,anorm
 complex(8) b(ld,m),x(ld,m)
 integer map(n),i,j,l,k,g,r
 integer,save:: count=0
 complex(8),allocatable::tmp(:,:),ref(:,:),xx(:,:),bb(:,:)
 real(8),allocatable::d(:,:),q(:,:),pre(:,:)
 real(8) er
 interface
 subroutine run(n,m,r,k,g,map,v,t,pre,e,b,x,u,ev,slot,ldu,ldev,d,q,a,tol,it,err) bind(C,name="run19")
 import
 integer(c_int),value::n,m,r,k,g,slot,ldu,ldev
 integer(c_int)::map(*),it
 real(c_double)::v(*),t(*),pre(*),e(*),d(*),q(*),err
 real(c_double),value::a,tol
 complex(c_double_complex)::b(*),x(*),u(*),ev(*)
 end subroutine
 end interface
 current_k=ikqs(ik)
 k=nbnd_occ(current_k)
 r=nkb
 g=dffts%nnr
 if(.not.lgamma.or.gamma_only.or.nspin/=1.or.pol/=1.or.nat/=7.or.okvan) error stop 'V8: AgLi3H3 NC only'
 if(ld/=npwx.or.n>ld.or.n>16384.or.n<1.or.m<1.or.m>32.or.k<1.or.k>32.or.r<1.or.r>128)error stop 'V8 dimensions'
 if(g/=110592.or.dffts%nr1x/=48.or.dffts%nr2x/=48.or.dffts%nr3/=48.or.dffts%has_task_groups)error stop 'V8 grid'
 if(count==0)write(0,*) 'V8_DIM',lgamma,n,m,k,r,g
 call start_clock('cgsolve')
 allocate(d(r,r),q(r,r),pre(n,m),xx(n,m),bb(n,m))
 d=0;q=0
 do i=1,nat
   j=ofsbeta(i);l=nh(ityp(i))
   d(j+1:j+l,j+1:j+l)=deeq(1:l,1:l,i,current_spin)

 enddo
 do i=1,n
   map(i)=dffts%nl(igk_k(i,current_k))-1
 enddo
 if(minval(map)<0.or.maxval(map)>=g)error stop 'V8 index'




 pre=diag(:n,:);xx=x(:n,:);bb=b(:n,:)
 call run(n,m,r,k,g,map,vrs(1,current_spin),g2kin,pre,e,bb,xx,vkb,evq,current_k,size(vkb,1),size(evq,1),d,q,alpha_pv,tol,kter,anorm)
 x(n+1:ld,:)=0
 do j=1,m
   do i=1,n
     if(.not.ieee_is_finite(real(xx(i,j))).or..not.ieee_is_finite(aimag(xx(i,j))))error stop 'CG nonfinite'
     if(max(abs(real(xx(i,j))),abs(aimag(xx(i,j))))>huge(1.d0)*0.5d0)then
       if(.not.ieee_is_finite(abs(xx(i,j))))error stop 'CG magnitude overflow'
     endif
     x(i,j)=xx(i,j)
   enddo
 enddo
 if(.not.ieee_is_finite(anorm).or.anorm>=tol)error stop 'CG failure'
 conv=.true.;count=count+1
 if(count<=3.or.mod(count,32)==0)then
   allocate(ref(ld,m))
   call ch(n,x,ref,e,ik,m)
   er=maxval(sqrt(sum(abs(ref(:n,:)-bb)**2*pre,dim=1)))
   write(0,*) 'V8_CHECK',count,kter,er,tol
   if(.not.ieee_is_finite(er).or.er>max(1.1d0*tol,1d-11))error stop 'V8 true residual'
 endif
 call stop_clock('cgsolve')
end subroutine
END_V21
cat >cg21.cpp <<'END_V21'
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
__global__ void finish5(int count,int n,int p,Z*u,Z*x,Z*y,Z*f,double*t,double*e,Z*rhs,Bands15 bands,int grid,const int*map,const Z*w){
 LOOP(count){
  int j=i%n,b=i/n,s=bands.id[b]*n+j;
  Z z=w[b*grid+map[j]];
  Z a=plus5(Z{z.x/grid,z.y/grid},scale5(x[s],t[j]-e[bands.id[b]]));
  for(int l=0;l<p;l++)a=plus5(a,times5(u[j+l*n],f[b*p+l]));
  y[s]=rhs?plus5(a,scale5(rhs[s],-1)):a;
 }
}
__global__ void dir5(BLOCK int n,Z*g,Z*h,double*pre,double*rho,double tol,int iter,Z*y,Z*x){
 START
 int off=ib*n;
 if(iter && rho[ib]<=0)return;
 if(iter){
 Z a={0,0};
 for(int i=off+lane;i<off+n;i+=stride){a.x+=dot5(h[i],g[i]);a.y+=dot5(h[i],y[i]);}
 a=reduce5(a);
 double lambda=-a.x/a.y;
 for(int i=off+lane;i<off+n;i+=stride){
  x[i]=plus5(x[i],scale5(h[i],lambda));g[i]=plus5(g[i],scale5(y[i],lambda));
 }

#ifndef MOCK
  // Complete all reads of the first shared reduction before reusing scratch.
  __syncthreads();
#endif
 }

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
static void report5(){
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
extern "C" void run19(int n,int m,int r,int k,int grid,const int*map,const double*v,const double*t,const double*pre,const double*e,const Z*b,Z*x,const Z*u,const Z*ev,int slot,int ldu,int ldev,const double*d,const double*q,double alpha,double tol,int*it,double*err){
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
#ifndef MOCK
  for(auto& ev:events21)OK(hipEventCreate(&ev));
#endif
  std::atexit(report5);
 }
 int nm=n*m,p=r+k;
 if(cached.empty()||memcmp(cached.data(),v,grid*8)){send5(V,v,grid);cached.assign(v,v+grid);}
 send5(I,map,n);send5(T,t,n);send5(P,pre,nm);send5(E,e,m);send5(X,x,nm);send5(B,b,nm);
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
  OK(hipMemset(W,0,grid*active*16));
  RUN(scatter,na,na,n,grid,I,src,W,bands);
  if(sample21)tick21(1);
  OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_BACKWARD));
  if(sample21)tick21(2);
  RUN(product,grid*active,grid*active,grid,W,V);
  if(sample21)tick21(3);
  OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_FORWARD));
  if(sample21)tick21(4);
  BATCH(proj5,p*active,n,p,U,src,C,bands);
  RUN(coeff5,p*active,p*active,p,r,C,F,D,Q,E,alpha,bands);
  if(sample21)tick21(5);
  RUN(finish5,na,na,n,p,U,src,dst,F,T,E,iter?nullptr:B,bands,grid,I,W);
  if(sample21)tick21(6);
  BATCH(dir5,m,n,G,H,P,R,tol,iter,Y,X);
  if(sample21)tick21(7);
  ++ops5;total+=active;active=0;
  auto waitStart=Clock::now();
  double rho[32];OK(hipMemcpy(rho,R,m*8,hipMemcpyDeviceToHost));traffic5+=m*8;
  wait21+=std::chrono::duration<double>(Clock::now()-waitStart).count();
  if(sample21)end21();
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
END_V21
cat >link21.sh <<'END_V21'
mv ph.x v20.x
"$FC" -O2 -ffree-line-length-none "${mods[@]}" -c cg21.f90 -o cg21.o
objcopy --redefine-sym solve5_=__wrap_cgsolve_all_ cg21.o wrap21.o
sed "s|$run/wrap19.o $run/libcg20.so |$run/wrap21.o $run/libcg21.so |" ph20.link >ph21.link
grep -Fq "$run/wrap21.o $run/libcg21.so " ph21.link
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph21.link")
test -x ph.x
END_V21
cat >cg22.cpp <<'END_V22'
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
static void report5(){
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
extern "C" void run19(int n,int m,int r,int k,int grid,const int*map,const double*v,const double*t,const double*pre,const double*e,const Z*b,Z*x,const Z*u,const Z*ev,int slot,int ldu,int ldev,const double*d,const double*q,double alpha,double tol,int*it,double*err){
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
#ifndef MOCK
  for(auto& ev:events21)OK(hipEventCreate(&ev));
#endif
  fprintf(stderr,"V22_DIRECTION width=%d\n",WIDTH22);
  std::atexit(report5);
 }
 int nm=n*m,p=r+k;
 if(cached.empty()||memcmp(cached.data(),v,grid*8)){send5(V,v,grid);cached.assign(v,v+grid);}
 send5(I,map,n);send5(T,t,n);send5(P,pre,nm);send5(E,e,m);send5(X,x,nm);send5(B,b,nm);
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
  OK(hipMemset(W,0,grid*active*16));
  RUN(scatter,na,na,n,grid,I,src,W,bands);
  if(sample21)tick21(1);
  OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_BACKWARD));
  if(sample21)tick21(2);
  RUN(product,grid*active,grid*active,grid,W,V);
  if(sample21)tick21(3);
  OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_FORWARD));
  if(sample21)tick21(4);
  BATCH(proj5,p*active,n,p,U,src,C,bands);
  RUN(coeff5,p*active,p*active,p,r,C,F,D,Q,E,alpha,bands);
  if(sample21)tick21(5);
  RUN(finish5,na,na,n,p,U,src,dst,F,T,E,iter?nullptr:B,bands,grid,I,W);
  if(sample21)tick21(6);
  DIR22(dir5,m,n,G,H,P,R,tol,iter,Y,X);
  if(sample21)tick21(7);
  ++ops5;total+=active;active=0;
  auto waitStart=Clock::now();
  double rho[32];OK(hipMemcpy(rho,R,m*8,hipMemcpyDeviceToHost));traffic5+=m*8;
  wait21+=std::chrono::duration<double>(Clock::now()-waitStart).count();
  if(sample21)end21();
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
END_V22
cat >link22.sh <<'END_V22'
mv ph.x v21.x
sed "s|$run/libcg21.so |$run/libcg22.so |" ph21.link >ph22.link
grep -Fq "$run/libcg22.so " ph22.link
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph22.link")
test -x ph.x
END_V22
cat >cg23.cpp <<'END_V23'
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
__global__ void scatter(int count,int n,int g,const int* map,const Z*p,Z*w,Bands15 bands){
 LOOP(count) {w[(i/n)*g+map[i%n]]=p[bands.id[i/n]*n+i%n];}
}
__global__ void product(int count,int g,Z*w,const double*v){
 LOOP(count) {double f=v[i%g];w[i].x*=f;w[i].y*=f;}
}
__global__ void scatter23(int count,int n,int g,const int* map,const Z*p,S*w,Bands15 bands){
 LOOP(count){auto a=p[bands.id[i/n]*n+i%n];int j=(i/n)*g+map[i%n];w[j].x=float(a.x);w[j].y=float(a.y);}
}
__global__ void product23(int count,int g,S*w,const double*v){
 LOOP(count){float f=float(v[i%g]);w[i].x*=f;w[i].y*=f;}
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
__global__ void finish5(int count,int n,int p,Z*u,Z*x,Z*y,Z*f,double*t,double*e,Z*rhs,Bands15 bands,int grid,const int*map,const Z*w,const S*ws){
 LOOP(count){
  int j=i%n,b=i/n,s=bands.id[b]*n+j;
  int idx=b*grid+map[j];Z z=ws?Z{double(ws[idx].x),double(ws[idx].y)}:w[idx];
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
static int fp23,verify23,correct23,accepted23;
static void report5(){
 fprintf(stderr,"V23_MIX fp32=%d checks=%d corrections=%d verified=%d\n",fp23,verify23,correct23,accepted23);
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
extern "C" void run19(int n,int m,int r,int k,int grid,const int*map,const double*v,const double*t,const double*pre,const double*e,const Z*b,Z*x,const Z*u,const Z*ev,int slot,int ldu,int ldev,const double*d,const double*q,double alpha,double tol,int*it,double*err){
 using Clock=std::chrono::steady_clock;
 auto start=Clock::now();
 static Z *U,*X,*B,*G,*H,*Y,*W,*C,*F;
 static double *T,*E,*P,*V,*D,*Q,*R;
 static int *I;
 static S *WS;static hipfftHandle plans[33];static bool made[33]={};
 static hipfftHandle plan5[33]; static bool built[33]={};
 static std::vector<double> cached;
 if(!X){
  hipDeviceProp_t dev{};OK(hipGetDeviceProperties(&dev,0));
  fprintf(stderr,"V8_DEVICE %s %s\n",dev.name,dev.gcnArchName);
  alloc(X,16384*32);alloc(B,16384*32);alloc(G,16384*32);alloc(H,16384*32);alloc(Y,16384*32);
  alloc(W,grid*32);alloc(WS,grid*32);alloc(C,160*32);alloc(F,160*32);
  alloc(I,16384);alloc(P,16384*32);alloc(T,16384);alloc(V,grid);alloc(E,32);alloc(R,32);alloc(D,128*128);alloc(Q,128*128);
#ifndef MOCK
  for(auto& ev:events21)OK(hipEventCreate(&ev));
#endif
  fprintf(stderr,"V22_DIRECTION width=%d\n",WIDTH22);
  std::atexit(report5);
 }
 int nm=n*m,p=r+k;
 if(cached.empty()||memcmp(cached.data(),v,grid*8)){send5(V,v,grid);cached.assign(v,v+grid);}
 send5(I,map,n);send5(T,t,n);send5(P,pre,nm);send5(E,e,m);send5(X,x,nm);send5(B,b,nm);
 auto mark19=Clock::now();
 U=basis19(slot,n,r,k,u,ldu,ev,ldev);
 lookup19+=std::chrono::duration<double>(Clock::now()-mark19).count();
 send5(D,d,r*r);send5(Q,q,r*r);
 Bands15 bands{};
 for(int j=0;j<m;j++)bands.id[j]=j;
 int active=m,total=0;
 bool checking=false,used=false,correcting=false;
 int iter=0;
 for(int pass=0;pass<400;pass++,iter++){
 bool sp=tol>=1.e-4 && iter>0&&!checking;
 if(sp){++fp23;used=true;}
 if(checking&&!iter)++verify23;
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
  Z*src=iter?H:X;Z*dst=iter?Y:G;
  bool sample21=ops5%97==0;
  if(sample21)tick21(0);
  if(sp){OK(hipMemset(WS,0,grid*active*sizeof(S)));RUN(scatter23,na,na,n,grid,I,src,WS,bands);}else{
  OK(hipMemset(W,0,grid*active*16));
  RUN(scatter,na,na,n,grid,I,src,W,bands);}
  if(sample21)tick21(1);
  if(sp){OK(hipfftExecC2C(plans[active],WS,WS,HIPFFT_BACKWARD));}else{OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_BACKWARD));}
  if(sample21)tick21(2);
  if(sp){RUN(product23,grid*active,grid*active,grid,WS,V);}else{RUN(product,grid*active,grid*active,grid,W,V);}
  if(sample21)tick21(3);
  if(sp){OK(hipfftExecC2C(plans[active],WS,WS,HIPFFT_FORWARD));}else{OK(hipfftExecZ2Z(plan5[active],W,W,HIPFFT_FORWARD));}
  if(sample21)tick21(4);
  BATCH(proj5,p*active,n,p,U,src,C,bands);
  RUN(coeff5,p*active,p*active,p,r,C,F,D,Q,E,alpha,bands);
  if(sample21)tick21(5);
  RUN(finish5,na,na,n,p,U,src,dst,F,T,E,iter?nullptr:B,bands,grid,I,W,sp?WS:nullptr);
  if(sample21)tick21(6);
  DIR22(dir5,m,n,G,H,P,R,tol,iter,Y,X);
  if(sample21)tick21(7);
  ++ops5;total+=active;active=0;
  auto waitStart=Clock::now();
  double rho[32];OK(hipMemcpy(rho,R,m*8,hipMemcpyDeviceToHost));traffic5+=m*8;
  wait21+=std::chrono::duration<double>(Clock::now()-waitStart).count();
  if(sample21)end21();
  for(int j=0;j<m;j++){
   if(!std::isfinite(rho[j]))std::abort();
   if(rho[j]>0)bands.id[active++]=j;
  }
  if(checking&&!iter&&active&&!correcting){correcting=true;++correct23;}
  if(!active && used && iter>0){
   checking=true;iter=-1;active=m;
   for(int j=0;j<m;j++)bands.id[j]=j;
   continue;
  }
  if(!active){
   if(used){if(!checking||iter)std::abort();++accepted23;}
   OK(hipMemcpy(x,X,nm*16,hipMemcpyDeviceToHost));traffic5+=nm*16;
   *it=total/m;*err=0;for(int j=0;j<m;j++)*err=std::fmax(*err,std::sqrt(-rho[j]));++solves5;wall5+=std::chrono::duration<double>(Clock::now()-start).count();return;
  }
 }
 fprintf(stderr,"V8_CG_NOT_CONVERGED\n");std::exit(74);
}
END_V23
cat >link23.sh <<'END_V23'
mv ph.x v22.x
sed "s|$run/libcg22.so |$run/libcg23.so |" ph22.link >ph23.link
grep -Fq "$run/libcg23.so " ph23.link
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph23.link")
test -x ph.x
END_V23
cat >traffic.sh <<'END_V23'
set -eo pipefail
for mode in v22 v23;do
 test "$(grep -c '^V22_DIRECTION ' "$mode/ph.out")" -eq 1
 grep '^V22_DIRECTION width=512$' "$mode/ph.out"
done
awk -F'[ =]+' '
 /^V8_STATS /{solves=$3;ops=$5}
 /^V23_MIX /{
   n++;if(NF!=9||$2!="fp32"||$4!="checks"||$6!="corrections"||$8!="verified")bad=1
   for(j=3;j<=9;j+=2)if($j!~/^[0-9]+$/)bad=1
   fp=$3;checks=$5;corr=$7;done=$9
 }
 END{
  if(n!=1||bad||fp<=0||fp<done||fp+checks+solves>ops||done<=0||done>solves||checks<done+corr||corr>done)exit 11
  print "fp32_operators\tfp64_checks\tcorrected_solves\tverified_solves"
  printf "%d\t%d\t%d\t%d\n",fp,checks,corr,done
 }' v23/ph.out |tee mixed.tsv
grep '^V20_FUSED ' v23/ph.out
awk -F'[ =]+' '
 {i=(FILENAME=="v22/ph.out"?1:2)}
 /^V8_STATS /{if(NF!=9||$2!="solves"||$4!="operator_calls"||$6!="bytes"||$8!="seconds"||$3!~/^[0-9]+$/||$5!~/^[0-9]+$/||$7!~/^[0-9]+$/||$9!~/^[0-9]+[.][0-9]+$/)bad=1;cnt[i]++;s[i]=$3;op[i]=$5;bytes[i]=$7;t[i]=$9}
 /^V19_CACHE /{if($2!="hits"||$4!="misses"||$3!~/^[0-9]+$/||$5!~/^[0-9]+$/)bad=1;cache[i]++;hit[i]=$3;miss[i]=$5}
 /^V20_FUSED / && i==2 {if(i!=2||NF!=7||$2!="gather"||$4!="step"||$6!="eliminated"||$3!~/^[0-9]+$/||$5!~/^[0-9]+$/||$7!~/^[0-9]+$/)bad=1;f++;a=$3;b=$5;c=$7}
 END{
  if(bad||f!=1||a!=op[2]||b!=a-s[2]||c!=a+b||b<=0)exit 8
  print "version\tsolves\toperators\tbytes\tinner_s\tcache_hits\tnominal_fusions_2ops_minus_solves"
  for(i=1;i<=2;i++){
    if(cnt[i]!=1||cache[i]!=1||hit[i]<=0||miss[i]<1||hit[i]+miss[i]!=s[i]||bytes[i]<=0||t[i]<=0||op[i]<s[i])exit 8
    printf "v%d\t%d\t%d\t%.0f\t%.6f\t%d\t%d\n",21+i,s[i],op[i],bytes[i],t[i],hit[i],(2*op[i]-s[i])
  }
 }' v22/ph.out v23/ph.out |tee traffic.tsv

for mode in v22 v23;do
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
   split("zero_scatter fft_inverse potential fft_forward projection_coeff finish direction",a)
   print "stage\tmean_us\tpercent_of_sample"
   for(j=4;j<=10;j++)printf "%s\t%.6f\t%.4f\n",a[j-3],x[j],100*x[j]/sum
   printf "samples=%d rho_host_wait_s=%.8f (overlaps device work)\n",n,wait >"/dev/stderr"
  }' "$mode/ph.out" >"$mode/profile.tsv"
done
paste v22/profile.tsv v23/profile.tsv | awk '
 BEGIN{print "stage\tv22_us\tv23_us\tv22_pct\tv23_pct"}
 NR>1{if($1!=$4)exit 10;print $1 "\t" $2 "\t" $5 "\t" $3 "\t" $6}
 END{if(NR!=8)exit 10}' |tee cg-profile.tsv
END_V23
cat >compare16.sh <<'END_V16'
set -eo pipefail
printf 'matrix\tmax_abs_delta\n'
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
        if(f==1) a[j]=x[j]+0
        else if(j%2) re=x[j]-a[j]
        else {
          im=x[j]-a[j]
          d=sqrt(re*re+im*im)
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
      printf "%s\t%.12e\n",name,mx+0
      if(mx>1e-6){print "Matrix delta exceeds 1e-6",name >"/dev/stderr";exit 6}
    }' "v22/$path" "v23/$path"
done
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
  }' v23/ph.out >drhodv-profile.tsv

for mode in v22 v23; do
  awk '/freq .*THz.*cm-1/ {
    f=$(NF-1)
    if(f!~/^-?[0-9]+[.][0-9]+$/)exit 3
    print f; n++
  } END{if(n!=21)exit 3}' "$mode/ph.out" >"$mode/freq"
done

paste v22/freq v23/freq | awk '
 BEGIN{print "mode\tv22_cm-1\tv23_cm-1\tabs_delta_cm-1"}
 {d=$1-$2;if(d<0)d=-d;if(d>mx)mx=d;printf "%d\t%s\t%s\t%.8f\n",NR,$1,$2,d}
 END{print "Maximum frequency difference",mx+0 >"/dev/stderr";if(NR!=21||mx>0.100000001)exit 3}
' >frequencies.tsv

printf 'version\tph_wall_s\tdrhodv_wall_s\tdvqpsi_us_on_s\tdvqpsi_us_s\tortho_s\tcg_s\n' >summary.tsv
for mode in v22 v23; do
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
clang++ -std=c++17 -O3 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link \
  -I"$r/include" -I"$r/hip/include" proj16.cpp -L"$r/lib" -L"$r/hip/lib" -lrocblas -o libproj16.so
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" cg19.cpp -L"$r/lib" -L"$r/hip/lib" -lhipfft -o libcg19.so
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" cg20.cpp -L"$r/lib" -L"$r/hip/lib" -lhipfft -o libcg20.so
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" cg21.cpp -L"$r/lib" -L"$r/hip/lib" -lhipfft -o libcg21.so
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" cg22.cpp -L"$r/lib" -L"$r/hip/lib" -lhipfft -o libcg22.so
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link -I"$r/include" -I"$r/hip/include" cg23.cpp -L"$r/lib" -L"$r/hip/lib" -lhipfft -o libcg23.so
source link.sh
source link17.sh
source link18.sh
source link19.sh
source link20.sh
source link21.sh
source link22.sh
source link23.sh
for mode in v22 v23; do
  mkdir -p "$mode/tmp"
  cp -a "$original/scf/tmp/AgLi3H3.save" "$mode/tmp/"
  bin="$run/ph.x"
  if [ "$mode" = v22 ];then bin="$run/v22.x";fi
  (
    cd "$mode"
    echo "Running $mode"
    start=$(date +%s%N)
    timeout -k 8 290 "$bin" -in ../ph.in >ph.out 2>&1 || { tail -35 ph.out;exit 3; }
    end=$(date +%s%N)
    awk -v a="$start" -v b="$end" 'BEGIN{printf "%.4f\n",(b-a)/1e9}' >seconds
    grep -q 'JOB DONE' ph.out
    if grep -Eiq 'convergence NOT achieved|root not converged|Error in routine' ph.out;then exit 4;fi
    test "$(grep -ic 'Convergence has been achieved' ph.out)" -eq 7
    test -s AgLi3H3.dyn
    grep -Eq 'number of k points= +35' ph.out
    grep -Eq '^V15_BATCH .*used_fft=[1-9]' ph.out
  )
done
grep -E '^V16_DEVICE .*gfx906' v23/ph.out
grep '^V16_CHECK ' v23/ph.out
grep -E '^V17_CHECK active=[1-9]' v23/ph.out
grep '^V18_CHECK ' v23/ph.out
grep -E '^V17_CHECK active=[1-9]' v22/ph.out
grep '^V18_CHECK ' v22/ph.out
bash compare16.sh | tee matrix-check.tsv
bash report.sh
cat summary.tsv drhodv-profile.tsv
printf 'version\tfirst_prepare_s\tremaining_mean_s\n' >prepare.tsv
for mode in v22 v23; do
  grep -Eq '^V16_DEVICE .*gfx906' "$mode/ph.out"
  grep -q '^V16_CHECK ' "$mode/ph.out"
  awk -v m="$mode" '$1=="V16_TIMING"{if(++n==1)first=$5;else sum+=$5}END{if(n!=7)exit 5;printf "%s\t%.6f\t%.6f\n",m,first,sum/6}' "$mode/ph.out" >>prepare.tsv
done
cat prepare.tsv
awk 'NR==2{p=$2;d=$7}NR==3{printf "Gamma speedup ph %.4fx CG %.4fx\n",p/$2,d/$7}' summary.tsv
awk 'NR==2{a=$3+$6}NR==3{printf "ortho + drhodv V22 %.2fs V23 %.2fs\n",a,$3+$6}' summary.tsv
bash traffic.sh
echo "PASS_V23_888 $run"
