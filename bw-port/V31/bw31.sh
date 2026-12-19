#!/bin/bash -l
set -eo pipefail
part=hx1hdnormal
root="$HOME/DM-QE-DCU"
if [[ $1 != --worker ]]; then
  [[ $HOME == /public/home/acgxsgpyqn ]] || { echo "Check HOME=$HOME"; exit 2; }
  script=$(readlink -f "$0")
  cd "$(dirname "$script")"
  test -s V31.sha256
  mkdir -p "$root"
  sinfo -p "$part" -o '%P %a %c %G'
  types=$(sinfo -h -p "$part" -o '%G' | tr ',' '\n' | awk -F: 'tolower($1)~/^(gpu|dcu|bw|gpgpu|accelerator)$/ {print ($2~/^[0-9]+(\(|$)/ || NF==2 ? $1 : $1":"$2)}' | sort -u)
  gres=${1:-$types:1}
  [[ $gres =~ ^[[:alnum:]_-]+(:[[:alnum:]_.-]+)?:1$ ]] || { echo "Ambiguous GRES. Send sinfo output or specify bash bw31.sh resource:1"; exit 2; }
  echo "Request $gres; log $root/bw31-<jobid>.log"
  exec sbatch -J BW31 -p "$part" -N1 -n1 -c4 -t 01:30:00 --gres="$gres" -o "$root/bw31-%j.log" "$script" --worker
fi
: "${SLURM_JOB_ID:?Run bash bw31.sh on login node}"
[[ $SLURM_JOB_PARTITION == "$part" ]] || exit 2
package="$SLURM_SUBMIT_DIR"
cd "$package"
sha256sum -c V31.sha256 --quiet
work=$(mktemp -d "$root/build31-$SLURM_JOB_ID.XXXXXXXX")
echo "WORK=$work"
cd "$work"
finish(){
 rc=$?
 trap - EXIT
 set +e
 if ((rc));then tail -n 45 config.log build.log cg.log 2>/dev/null;fi
 echo "EXIT=$rc"
 exit "$rc"
}
trap finish EXIT
hostname
module purge
module load compiler/gcc/12.2.0 compiler/dtk/26.10
module list
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C
export FC=$(command -v gfortran) CC=$(command -v gcc) CXX=$(command -v g++)
git --version;cmake --version; "$FC" --version
r=${ROCM_PATH:?}
export LD_LIBRARY_PATH="$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
rocminfo >roc.txt
grep -E 'Name:.*gfx936' roc.txt
cat >math.f90 <<'EOF'
program check
implicit none
integer i,ip(2)
real(8) a(2,2),b(2,2),c(2,2)
a=0d0
a(1,1)=2d0
a(2,2)=4d0
b=3d0
c=0d0
call dgemm('N','N',2,2,2,1d0,a,2,b,2,0d0,c,2)
if(any(c(1,:)/=6d0).or.any(c(2,:)/=12d0))stop 1
call dgesv(2,2,a,2,ip,c,2,i)
if(i/=0.or.any(c/=3d0))stop 2
print *, 'PASS_HOST_DGEMM_DGESV'
end program
EOF
findlib(){
 local dir name
 for dir in ${dirs//:/ };do
  [[ -d "$dir" ]] || continue
  for name in "$dir/lib$1.so" "$dir/lib$1.a" "$dir/lib$1.so."*;do
   if [[ -f $name ]];then echo "$name";return 0;fi
  done
 done
 return 1
}
math=''
for m in mathlib/openblas/0.3.7 mathlib/lapack/3.8.0-gcc-7.3.1;do
 module show "$m" 2>&1 || true
 module load "$m" || continue
 dirs="${LD_LIBRARY_PATH:-}:${LIBRARY_PATH:-}:${OPENBLAS_ROOT:-/nonexistent}/lib:/usr/lib64"
 ob=$(findlib openblas || true);la=$(findlib lapack || true);bl=$(findlib blas || true)
 for pair in "$ob" "$la;$ob" "$la;$bl";do
  [[ -n $pair && $pair != ';'* && $pair != *';' ]] || continue
  echo "Testing $pair"
  IFS=';' read -ra libs <<<"$pair"
  if "$FC" math.f90 "${libs[@]}" -lpthread -lm -o math && ./math;then math=$pair;break 2;fi
 done
done
[[ -n $math ]] || { echo 'No usable host BLAS/LAPACK pair';exit 2; }
echo "HOST_LIBS=$math"
module list
test "$FC" = "$(command -v gfortran)"
hip=""
for f in "$r"/{hip/lib,lib}/lib{galaxyhip,amdhip64}.so{,.*};do
 if [[ -f $f ]];then hip=$f;break;fi
done
test -f "$hip";test -f "$r/lib/librocblas.so"
flags=(-std=c++17 -O2 -fPIC -x hip --offload-arch=gfx936 -I"$r/include" -I"$r/hip/include")
clang++ "${flags[@]}" -c "$package/src/bridge.cpp" -o bridge.o
mkdir src
tar xzf "$package/src/qe-src.tgz" -C src
mkdir verified-lapack
cat >verified-lapack/LAPACKConfig.cmake <<'CM'
add_library(LAPACK::LAPACK INTERFACE IMPORTED GLOBAL)
set_target_properties(LAPACK::LAPACK PROPERTIES INTERFACE_LINK_LIBRARIES "${BW_MATH};pthread;m")
set(LAPACK_LIBRARIES "${BW_MATH}")
set(LAPACK_FOUND TRUE)
CM
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
 -DBW_MATH="$math" -DCMAKE_FIND_PACKAGE_PREFER_CONFIG=ON -DLAPACK_DIR="$work/verified-lapack" -DBLA_VENDOR=Generic \
 -DQE_ENABLE_MPI=OFF -DQE_ENABLE_OPENMP=OFF -DQE_ENABLE_SCALAPACK=OFF \
 -DQE_ENABLE_TEST=OFF -DQE_FFTW_VENDOR=Internal -DQE_ENABLE_FOX=OFF \
 -DDCU_OBJECT="$work/bridge.o" -DDCU_BLAS="$r/lib/librocblas.so" -DDCU_HIP="$hip" 2>&1 | tee config.log
cmake --build build -j "$SLURM_CPUS_PER_TASK" --target qe_pw_exe qe_phonon_ph_exe >build.log 2>&1
tail -5 build.log
cp "$package"/Si*.UPF .
bash "$package/si31.sh"
for exe in pw ph;do grep -E 'DCU_DEVICE=BW gfx936' dcu/$exe.out;done
for v in 27 30;do
 clang++ "${flags[@]}" -shared --hip-link "$package/reference/v30/cg$v.cpp" -L"$r/lib" -L"$r/hip/lib" -lhipfft -o "libcg$v.so" >>cg.log 2>&1
 ldd "libcg$v.so" >"cg$v.ldd"
 if grep 'not found' "cg$v.ldd";then exit 4;fi
 echo "PASS_COMPILE_CG$v"
done
echo PASS_BW31_BASE
