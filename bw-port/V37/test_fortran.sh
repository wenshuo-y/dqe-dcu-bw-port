#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base="$(realpath ../build31-1455120.HUYAFvpL)"
fc="$HOME/qe-kit.Sta5i1/tools/usr/bin/gfortran-11"
mods=()
while IFS= read -r d; do mods+=("-I$d"); done < <(find "$base/build" -name '*.mod' -printf '%h\n' | sort -u)
"$fc" -O2 -ffree-line-length-none ""${mods[@]}"" -c dv37.f90 -o dv37.check.o
objcopy --redefine-sym dv37_=__wrap___dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho dv37.check.o wrap37.check.o
nm wrap37.check.o | grep -q ' T __wrap___dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho$'
nm -u wrap37.check.o | grep -q 'dv37_run'
nm -u wrap37.check.o | grep -q '__dv_of_drho_lr_MOD_dv_of_drho'
ar x "$base/build/lib/libqe_lr_modules.a" dfpt_kernels.f90.o dfpt_dev_grid.f90.o
ld -r --wrap=__dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho dfpt_kernels.f90.o dfpt_dev_grid.f90.o wrap37.check.o -o partial37.o
nm partial37.o | grep -q '__wrap___dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho$'
echo PASS_DV37_FORTRAN
