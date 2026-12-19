#!/bin/bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=$PWD
for mode in cpu dcu; do
  mkdir -p "$mode/out" "$mode/pseudo"
  cp "$root"/Si*.UPF "$mode/pseudo/"
  cd "$root/$mode"
  export QE_DCU_TEST=0
  if [ "$mode" = dcu ]; then export QE_DCU_TEST=1; fi
  for exe in pw ph; do
    input=pw.in
    if [ "$exe" = ph ]; then input=ph-gamma.in; fi
    echo "Running $mode $exe"
    timeout 900 "$root/build/bin/$exe.x" -in "$root/src/gpu-quickstart/example/si/$input" >"$exe.out" 2>&1 || { tail -40 "$exe.out"; exit 1; }
    grep -q 'JOB DONE' "$exe.out" || { tail -40 "$exe.out"; exit 1; }
    grep -qi 'convergence has been achieved' "$exe.out" || { tail -30 "$exe.out";exit 1; }
    if [[ $exe == pw ]];then
      test "$(grep -c '^!.*total energy' pw.out)" = 1
    else
      test "$(grep -c 'freq .*THz.*cm-1' ph.out)" = 6
    fi
    if grep -Eiq 'convergence (NOT|not) achieved|DCU_FATAL|out of memory' "$exe.out";then exit 2;fi
    grep -E 'DCU_|^!|freq .*cm-1|WALL$|JOB DONE' "$exe.out" | tail -15
    if [ "$mode" = dcu ]; then
      grep -Eq 'DCU_ZGEMM_COMPLETED=[1-9]' "$exe.out" || { echo "NO COMPLETED DCU ZGEMM in $exe"; exit 3; }
    elif grep -Eq "DCU_DEVICE=|DCU_ZGEMM_COMPLETED=[1-9]" "$exe.out";then echo "Unexpected CPU arm offload";exit 4
    fi
  done
  cd "$root"
done
awk '/^!.*total energy/ {if($5 !~ /^-22[.]66[0-9]+$/)exit 1;e[++n]=$5} END {d=e[1]-e[2];print "Delta energy (Ry)",d; if(n!=2 || d>1e-6 || d< -1e-6)exit 1}' cpu/pw.out dcu/pw.out
awk '/freq .*THz.*cm-1/ {if($(NF-1) !~ /^-?[0-9]+[.][0-9]+$/)exit 1;x[++n]=$(NF-1)} END {if(n!=12)exit 1;for(i=1;i<=6;i++){d=x[i]-x[i+6];print "Mode",i,"delta cm^-1",d;if(d>0.1||d< -0.1)bad=1}exit bad}' cpu/ph.out dcu/ph.out
echo PASS_SI_COMPARISON
