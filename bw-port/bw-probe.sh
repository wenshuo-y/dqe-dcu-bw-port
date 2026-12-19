#!/bin/bash -l
set -eo pipefail
part=hx1hdnormal
root="$HOME/DM-QE-DCU"
if [[ $1 != --worker ]]; then
  [[ $HOME == /public/home/acgxsgpyqn ]] || { echo "Check HOME=$HOME"; exit 2; }
  mkdir -p "$root"
  sinfo -p "$part" -o '%P %a %c %G'
  types=$(sinfo -h -p "$part" -o '%G' | tr ',' '\n' | awk -F: 'tolower($1)~/^(gpu|dcu|bw|gpgpu|accelerator)$/ {print ($2~/^[0-9]+(\(|$)/ || NF==2 ? $1 : $1":"$2)}' | sort -u)
  gres=${1:-$types:1}
  [[ $gres =~ ^[[:alnum:]_-]+(:[[:alnum:]_.-]+)?:1$ ]] || { echo "Ambiguous GRES. Send sinfo output or specify bash bw-probe.sh resource:1"; exit 2; }
  echo "Request $gres; log $root/bw-probe-<jobid>.log"
  exec sbatch -J BW-test -p "$part" -N1 -n1 -c2 -t 00:15:00 --gres="$gres" -o "$root/bw-probe-%j.log" "$(readlink -f "$0")" --worker
fi
: "${SLURM_JOB_ID:?Run bash bw-probe.sh on login node}"
[[ $SLURM_JOB_PARTITION == "$part" ]] || exit 2
cd "$(mktemp -d "$root/probe-$SLURM_JOB_ID.XXXXXXXX")"
echo "WORK=$PWD"
trap 'echo "EXIT=$?"' EXIT
set +e
hostname; uname -rm; lscpu | head -20; df -h .
env | grep -E '^(SLURM_JOB_(GPUS|GRES|PARTITION)|CUDA_VISIBLE_DEVICES|HIP_VISIBLE_DEVICES|ROCR_VISIBLE_DEVICES|GPU_DEVICE_ORDINAL)='
ls -l /dev/kfd /dev/dri/render* /dev/nvidia[0-9]* 2>/dev/null
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/{modules,lmod}.sh; do [[ ! -r $f ]] || source "$f"; done
fi
module -t avail >modules.txt 2>&1
grep -Ei 'dtk|rocm|hip|cuda|bw|dcu|compiler/|cmake|mpi/|fftw|lapack|blas|git/' modules.txt | head -120
for t in hy-smi rocm-smi nvidia-smi mthreads-gmi ixsmi cnmon; do
  if command -v "$t"; then timeout 12 "$t" 2>&1 | head -30; fi
done
cat >probe.cpp <<'CPP'
#include <hip/hip_runtime.h>
#ifdef BLAS
#if __has_include(<rocblas/rocblas.h>)
#include <rocblas/rocblas.h>
#else
#include <rocblas.h>
#endif
#endif
#include <cstdio>
#include <cmath>
#include <vector>
#ifdef FFT
#if __has_include(<hipfft/hipfft.h>)
#include <hipfft/hipfft.h>
#else
#include <hipfft.h>
#endif
#endif
#define CHECK(x) do{int rc=(int)(x); if(rc){printf("FAIL %s rc=%d\n",#x,rc);return 2;}}while(0)
__global__ void fill(double *p){int i=blockIdx.x*blockDim.x+threadIdx.x;p[i]=i*0.5;}
#ifdef FFT
template<class T> int test(bool dp){
 const int n=48,N=n*n*n;
 std::vector<T> a(N);
 a[17].x=1; a[39].y=-2;
 T *p=nullptr; hipfftHandle h;
 CHECK(hipMalloc((void**)&p,N*sizeof(T)));
 CHECK(hipMemcpy(p,a.data(),N*sizeof(T),hipMemcpyHostToDevice));
 CHECK(hipfftPlan3d(&h,n,n,n,dp?HIPFFT_Z2Z:HIPFFT_C2C));
 for(int d:{HIPFFT_FORWARD,HIPFFT_BACKWARD}){
  if(dp){CHECK(hipfftExecZ2Z(h,(hipfftDoubleComplex*)p,(hipfftDoubleComplex*)p,d));}
  else {CHECK(hipfftExecC2C(h,(hipfftComplex*)p,(hipfftComplex*)p,d));}
 }
 CHECK(hipMemcpy(a.data(),p,N*sizeof(T),hipMemcpyDeviceToHost));
 double e=0;
 for(int i=0;i<N;i++){
  double v=hypot(double(a[i].x)/N-(i==17),double(a[i].y)/N+2*(i==39));
  if(!std::isfinite(v))return 3;
  if(v>e)e=v;
 }
 CHECK(hipfftDestroy(h)); CHECK(hipFree(p));
 printf("FFT%d 48^3 max_error=%g\n",dp?64:32,e);
 return e>(dp?1e-10:1e-4);
}
#endif
int main(){
 int n=0; CHECK(hipGetDeviceCount(&n));printf("visible=%d\n",n);
 if(n!=1)return 4;
 hipDeviceProp_t info{}; CHECK(hipGetDeviceProperties(&info,0));
 printf("device=%s arch=%s VRAM=%.2f GiB\n",info.name,info.gcnArchName,info.totalGlobalMem/1073741824.);
 double a[256],*p=nullptr;CHECK(hipMalloc((void**)&p,sizeof(a)));
 fill<<<1,256>>>(p);CHECK(hipGetLastError());CHECK(hipDeviceSynchronize());
 CHECK(hipMemcpy(a,p,sizeof(a),hipMemcpyDeviceToHost)); CHECK(hipFree(p));
 for(int i=0;i<256;i++)if(a[i]!=0.5*i)return 5;
 puts("PASS HIP FP64");
#ifdef BLAS
 rocblas_handle h;
 CHECK(rocblas_create_handle(&h));
 CHECK(hipMalloc((void**)&p,sizeof(a)));
 CHECK(hipMemcpy(p,a,sizeof(a),hipMemcpyHostToDevice));
 double dot=0;
 CHECK(rocblas_ddot(h,256,p,1,p,1,&dot));
 CHECK(rocblas_destroy_handle(h));CHECK(hipFree(p));
 if(dot!=256.*255.*511./24.)return 7;
 puts("PASS rocBLAS FP64");
#endif
#ifdef FFT
 CHECK(test<hipfftComplex>(false)); CHECK(test<hipfftDoubleComplex>(true));
 puts("PASS hipFFT");
#endif
}
CPP
cat >check.f90 <<'F'
program probe
implicit none
real(8) :: a(2,2),b(2,2)
a=1d0
b=0d0
call dgemm('N','N',2,2,2,1d0,a,2,a,2,0d0,b,2)
if(any(b/=2d0)) stop 1
print *, 'PASS Fortran BLAS'
end program
F
avail(){ sed -E 's/\(.*//;s/[[:space:]]+$//' modules.txt | grep -E "$1" | sort -Vr; }
try_stack(){
  if [[ $1 != default ]]; then
    for m in apps/git/2.30.2 compiler/cmake/3.25.0 mathlib/lapack/gnu/3.8.0; do
      if grep -Fq "$m" modules.txt; then module load "$m";fi
    done
    if grep -q '^compiler/gcc/12.2.0' modules.txt;then module load compiler/gcc/12.2.0
    elif grep -q '^compiler/devtoolset/7.3.1' modules.txt; then module load compiler/devtoolset/7.3.1; fi
    module load "$1" || return 2
  fi
  module list
  for c in gcc gfortran cmake git hipcc flang mpif90 nvcc; do if command -v "$c";then "$c" --version 2>&1 |head -3;fi;done
  gfortran check.f90 -llapack -lblas -o fc && ./fc || echo 'BLAS/link not ready in current modules'
  command -v hipcc || command -v clang++ || return 3
  for t in hy-smi rocm-smi; do if command -v "$t";then timeout 12 "$t" | head -25;fi;done
  timeout 15 rocminfo >roc.txt 2>&1
  grep -E 'Marketing Name|Name:.*gfx' roc.txt |head -16
  arch=$(grep -Eo 'gfx[[:xdigit:]]+' roc.txt |sort -u)
  flags=()
  if [[ $arch =~ ^gfx[[:xdigit:]]+$ ]]; then flags+=("--offload-arch=$arch");fi
  sdk=${ROCM_PATH:-${ROCM_HOME:-/opt/rocm}}
  echo "SDK=$sdk target=$arch"
  find "$sdk/" -maxdepth 5 \( -name 'lib*blas.so*' -o -name 'lib*fft.so*' -o -name 'hipfft.h' \) | head -40
  export LD_LIBRARY_PATH="$sdk/lib:$sdk/hip/lib:$sdk/hipfft/lib:${LD_LIBRARY_PATH:-}"
  for cc in clang++ hipcc;do
    command -v "$cc" || continue
    opts=(-std=c++17 -O2 "${flags[@]}" -I"$sdk/include" -I"$sdk/hip/include" -I"$sdk/hipfft/include" -I"$sdk/include/hipfft")
    if [[ $cc == clang++ ]];then opts+=(-x hip --hip-link);fi
    timeout 55 "$cc" "${opts[@]}" probe.cpp -o kernel && timeout 15 ./kernel || continue
    timeout 55 "$cc" "${opts[@]}" -DFFT probe.cpp -L"$sdk/lib" -L"$sdk/hip/lib" -L"$sdk/hipfft/lib" -lhipfft -o fft && timeout 30 ./fft || continue
    echo "PASS_HIP_FFT stack=$1 compiler=$cc (inspect device model and BLAS separately)"
    timeout 50 "$cc" "${opts[@]}" -DBLAS -I"$sdk/rocblas/include" probe.cpp -L"$sdk/lib" -L"$sdk/rocblas/lib" -lrocblas -o blas && timeout 30 ./blas || { echo 'rocBLAS not verified';continue; }
    echo "PASS_HIP_FFT_ROCBLAS $1 $cc"
    return 0
  done
  return 5
}
for stack in default $(avail '^(compiler/)?(dtk|rocm|hip)/' | head -3);do
  echo "=== $stack ==="
  (try_stack "$stack") && exit 0
  echo "stack failed status=$?"
done
echo 'NO VERIFIED HIP + hipFFT + rocBLAS PATH. Review modules and hardware above.'
exit 1
