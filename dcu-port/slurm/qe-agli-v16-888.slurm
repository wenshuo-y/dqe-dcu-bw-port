#!/bin/bash -l
#SBATCH -J Ag888-V16
#SBATCH -p wzhdnormal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --gres=dcu:1
#SBATCH -t 00:12:00
#SBATCH -o Ag888-v16-%j.log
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
run=$(mktemp -d "$PWD/Ag888-v16-$SLURM_JOB_ID.XXXXXX")
echo "WORK=$run"
hostname
cd "$run"
trap 'echo "Failed line $LINENO in $PWD"' ERR
module purge
module load apps/git/2.30.2 compiler/gcc/12.2.0 compiler/cmake/3.25.0 mathlib/lapack/gnu/3.8.0 compiler/dtk/26.10
r=${ROCM_PATH:?DTK root missing}
export LD_LIBRARY_PATH="$run:$v8:$v15:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
export LC_ALL=C FC=$(command -v gfortran)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 QE_DCU_TEST=0 QE_V6_CHECK=0
command -v python3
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
  if(!handle) {
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props,0));
    std::fprintf(stderr,"V16_DEVICE %s %s\n",props.name,props.gcnArchName);
    CHECK(rocblas_create_handle(&handle));
  }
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
cat >compare.py <<'END_V16'
from pathlib import Path
import xml.etree.ElementTree as ET
import math
import sys

def read_matrices(root):
    saved = Path(root) / "tmp/_ph0/AgLi3H3.phsave"
    matrices = {}
    for path in sorted(saved.glob("dynmat.1.*.xml")):
        if path.name == "dynmat.1.0.xml":
            continue
        document = ET.parse(path)
        if document.findtext(".//DONE_IRR", "").strip().lower() not in ("true", "t", "1"):
            continue
        numbers = list(map(float, document.find(".//PARTIAL_DYN").text.split()))
        if len(numbers) != 882 or not all(map(math.isfinite,numbers)):
            raise ValueError(f"Invalid partial matrix {path}")
        matrices[path.name] = [complex(x,y) for x,y in zip(numbers[::2],numbers[1::2])]
    return matrices

a,b = map(read_matrices,sys.argv[1:3])
tol,expected = float(sys.argv[3]),int(sys.argv[4])
if set(a)!=set(b) or len(a)!=expected:
    raise SystemExit(f"Expected {expected} matching matrices, got {sorted(a)} and {sorted(b)}")
print("matrix\tmax_abs_delta")
deltas = []
for name in a:
    delta=max(abs(x-y) for x,y in zip(a[name],b[name]))
    deltas.append(delta)
    print(f"{name}\t{delta:.12e}")
if max(deltas)>tol:
    raise SystemExit(f"Partial matrix tolerance exceeded ({tol:g})")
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
  }' v16/ph.out >drhodv-profile.tsv

for mode in v15 v16; do
  awk '/freq .*THz.*cm-1/ {
    f=$(NF-1)
    if(f!~/^-?[0-9]+[.][0-9]+$/)exit 3
    print f; n++
  } END{if(n!=21)exit 3}' "$mode/ph.out" >"$mode/freq"
done

paste v15/freq v16/freq | awk '
 BEGIN{print "mode\tv15_cm-1\tv16_cm-1\tabs_delta_cm-1"}
 {d=$1-$2;if(d<0)d=-d;if(d>mx)mx=d;printf "%d\t%s\t%s\t%.8f\n",NR,$1,$2,d}
 END{print "Maximum frequency difference",mx+0 >"/dev/stderr";if(NR!=21||mx>0.100000001)exit 3}
' >frequencies.tsv

printf 'version\tph_wall_s\tdrhodv_wall_s\n' >summary.tsv
for mode in v15 v16; do
  awk -v m="$mode" -v t="$(cat "$mode/seconds")" '
    $1=="drhodv" && $2==":" && $6=="WALL" && $5~/^[0-9]+[.][0-9]+s$/ {wall=$5+0}
    END{if(wall<=0||t<=0)exit 4; printf "%s\t%.4f\t%.2f\n",m,t,wall}
  ' "$mode/ph.out" >>summary.tsv
done
END_V16
clang++ -std=c++17 -O3 -fPIC -shared -x hip --offload-arch=gfx906 --hip-link \
  -I"$r/include" -I"$r/hip/include" proj16.cpp -L"$r/lib" -L"$r/hip/lib" -lrocblas -o libproj16.so
source link.sh
for mode in v15 v16; do
  mkdir -p "$mode/tmp"
  cp -a "$original/scf/tmp/AgLi3H3.save" "$mode/tmp/"
  bin="$run/ph.x"
  if [ "$mode" = v15 ];then bin="$original/ph.x";fi
  (
    cd "$mode"
    echo "Running $mode"
    start=$(date +%s%N)
    timeout -k 8 290 "$bin" -in ../ph.in >ph.out 2>&1 || { tail -35 ph.out;exit 3; }
    end=$(date +%s%N)
    awk -v a="$start" -v b="$end" 'BEGIN{printf "%.4f\n",(b-a)/1e9}' >seconds
    grep -q 'JOB DONE' ph.out
    if grep -Eiq 'convergence NOT achieved|root not converged|Error in routine' ph.out;then exit 4;fi
    test -s AgLi3H3.dyn
    grep -Eq 'number of k points= +35' ph.out
    grep -Eq '^V15_BATCH .*used_fft=[1-9]' ph.out
  )
done
grep -E '^V16_DEVICE .*gfx906' v16/ph.out
grep '^V16_CHECK ' v16/ph.out
python3 compare.py v15 v16 1e-6 7 | tee matrix-check.tsv
bash report.sh
cat summary.tsv drhodv-profile.tsv
awk 'NR==2{p=$2;d=$3}NR==3{printf "Gamma speedup ph %.4fx drhodv %.4fx\n",p/$2,d/$3}' summary.tsv
echo "PASS_V16_888 $run"
