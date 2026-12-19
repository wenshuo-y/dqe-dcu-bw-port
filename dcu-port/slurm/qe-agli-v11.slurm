#!/bin/bash -l
#SBATCH -J AgLi3H3-V11
#SBATCH -p wzhdnormal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --gres=dcu:1
#SBATCH -t 04:00:00
#SBATCH -o AgLi3H3-v11-%j.log
set -eo pipefail
module purge
module load apps/git/2.30.2 compiler/gcc/12.2.0 compiler/cmake/3.25.0 mathlib/lapack/gnu/3.8.0 compiler/dtk/26.10
base="$HOME/QE-Z100SM-v1/run-51472485.zvh4lE"
test -x "$base/build/bin/ph.x" || { echo "Missing $base/build";exit 1; }
cd "$SLURM_SUBMIT_DIR"
v8="${V8_DIR:-$HOME/Ag-v8/AgLi3H3-51481883.5Hktda}"
for file in ph.x wrap8.o libcg8.so wrap6.o libsym6.so X.in scf.in X-cpu/freq.txt; do
 test -s "$v8/$file" || { echo "Missing $v8/$file"; exit 1; }
done
run=$(mktemp -d "$PWD/ag-v11-$SLURM_JOB_ID.XXXXXX")
echo "WORK=$run"
hostname
v10="$HOME/ag-v10-51504172.eI3bog"
test -x "$v10/ph.x" && test -s "$v10/ph.link" || { echo "Missing $v10";exit 1; }
cp -a "$v8"/{pseudo,scf.in,X.in} "$run/"
cd "$run"
trap 'echo "Stopped at line $LINENO in $PWD"' ERR
export LC_ALL=C FC=$(command -v gfortran)
export QE_DCU_TEST=0 QE_V6_CHECK=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
r=${ROCM_PATH:?}
export LD_LIBRARY_PATH="$run:$v10:$v8:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"
cat >ops11.f90 <<'F90'
module ops11
 use iso_c_binding
 use ieee_arithmetic
 use fft_base, only:dffts
 use wvfct, only:npwx,nbnd
 use klist, only:ngk,igk_k
 use qpoint, only:ikks,ikqs
 use control_flags,only:gamma_only
 use noncollin_module,only:npol
 use lsda_mod,only:nspin
 use uspp,only:okvan
 implicit none
 interface
 subroutine batch(mode,ld,m,n,h,a,b,psi,f,out,w) bind(C,name="batch9_run")
 import
 integer(c_int),value::mode,ld,m,n,h
 integer(c_int)::a(*),b(*)
 complex(c_double_complex)::psi(*),f(*),out(*)
 real(c_double),value::w
 end subroutine
 end interface
contains
 subroutine product11(k,l,ld,m,x,v,y)
 integer k,l,ld,m,n,h,j,b
 complex(8) x(ld,m),v(*),y(ld,m)
 integer,allocatable::a(:),c(:)
 if(gamma_only.or.nspin/=1.or.npol/=1.or.okvan.or.dffts%has_task_groups)error stop 'V11 serial NC'
 if(dffts%nnr/=110592.or.dffts%nr1/=48.or.dffts%nr2/=48.or.dffts%nr3/=48.or.dffts%nr1x/=48.or.dffts%nr2x/=48)error stop 'V11 grid'
 n=ngk(k);h=ngk(l)
 if(min(n,h,m)<1.or.max(n,h)>ld.or.ld>16384)error stop 'V11 size'
 a=dffts%nl(igk_k(1:n,k))-1
 c=dffts%nl(igk_k(1:h,l))-1
 do j=1,m,20
  b=min(20,m-j+1)
  call batch(0,ld,b,n,h,a,c,x(1,j),v,y(1,j),0d0)
 enddo
 end subroutine
 subroutine verify11(tag,x,y)
 character(*) tag
 complex(8) x(:,:),y(:,:)
 real(8) e
 if(.not.all(ieee_is_finite(abs(x))).or..not.all(ieee_is_finite(abs(y))))error stop 'V11 nonfinite'
 e=maxval(abs(x-y))
 write(0,*) 'V11_CHECK ',tag,e,maxval(abs(y))
 if(e>1d-10*max(1d0,maxval(abs(y))))error stop 'V11 mismatch'
 end subroutine
end module
subroutine bare11(ik,uact,addnlcc,becp1,alphap)
 use ops11
 use ions_base,only:nat
 use qpoint,only:nksq
 use becmod,only:bec_type
 use wavefunctions,only:evc
 use eqv,only:dvpsi
 use control_ph,only:lmultipole
 use ldaU,only:lda_plus_u
 implicit none
 integer ik
 complex(8) uact(3*nat)
 logical addnlcc
 type(bec_type) becp1(nksq),alphap(3,nksq)
 complex(8),allocatable::v(:),ref(:,:)
 logical,save::first=.true.
 if(lmultipole.or.lda_plus_u)error stop 'V11 unsupported'
 if(first)then
  call refbare11(ik,uact,addnlcc,becp1,alphap)
  allocate(ref(npwx,nbnd));ref=dvpsi(:,1:nbnd)
 endif
 call start_clock('dvqpsi_us')
 allocate(v(dffts%nnr));v=0;dvpsi=0
 call compute_dvloc(uact,.false.,v)
 if(addnlcc)call compute_dvloc_cc(uact,v)
 call product11(ikks(ik),ikqs(ik),npwx,nbnd,evc,v,dvpsi)
 call dvqpsi_us_only(ik,uact,becp1,alphap)
 call stop_clock('dvqpsi_us')
 if(first)then
  call verify11('bare',dvpsi(:,1:nbnd),ref)
  first=.false.
 endif
end subroutine
F90
mods=()
while IFS= read -r d;do mods+=("-I$d");done < <(find "$base/build" -name '*.mod' -printf '%h\n'|sort -u)
"$FC" -O2 -ffree-line-length-none "${mods[@]}" -c ops11.f90 -o ops11.o
objcopy --redefine-sym bare11_=__wrap_dvqpsi_us_ --redefine-sym refbare11_=__real_dvqpsi_us_ ops11.o wrap11.o
sed "s|-Wl,--wrap=cgsolve_all_|$run/wrap11.o -Wl,--wrap=dvqpsi_us_,--wrap=cgsolve_all_|;s|-o $v10/ph.x |-o $run/ph.x |" "$v10/ph.link" >"$run/ph.link"
grep -Fq -- "-o $run/ph.x " "$run/ph.link"
grep -Fq "$run/wrap11.o" "$run/ph.link"
(cd "$base/build/PHonon";cmake -E cmake_link_script "$run/ph.link")
test -x "$run/ph.x"
mkdir -p scf/tmp
cd scf
timeout 1200 "$base/build/bin/pw.x" -in ../scf.in >pw.out 2>&1 || { tail -50 pw.out;exit 1; }
grep -q 'JOB DONE' pw.out && grep -q 'convergence has been achieved' pw.out || { tail -40 pw.out;exit 2; }
grep -Ei '^!|PWSCF +:|FFT dimensions|number of k points' pw.out
cd "$run"
printf 'q\tmode\tph_seconds\tdvqpsi_s\tfftw_s\tcg_s\n' >summary.tsv
for q in X;do
 for mode in v10 v11; do
  bin="$v10"
  if [ "$mode" = v11 ];then bin=$run;fi
  mkdir "$q-$mode"
  cd "$q-$mode"
  cp -a "$run/scf/tmp" .
  echo "Running $q $mode at $(date)"
  t=$(date +%s%N)
  timeout 3000 "$bin/ph.x" -in "$run/$q.in" >ph.out 2>&1 || { tail -60 ph.out;exit 3; }
  dt=$(($(date +%s%N)-t))
  grep -q 'JOB DONE' ph.out && test -s AgLi3H3.dyn || { tail -50 ph.out;exit 4; }
  if grep -Eiq 'convergence NOT achieved|root not converged|Error in routine' ph.out; then echo "Convergence failure";exit 5;fi
  grep -q '^V8_DEVICE .*gfx906' ph.out && grep -Eq '^V8_STATS solves=[1-9]' ph.out && grep -q V8_CHECK ph.out || { tail -40 ph.out;exit 6; }
  grep -Eq '^V9_STATS pot=[1-9][0-9]* rho=[1-9]' ph.out || exit 7
  grep -Eq '^V10_STATS calls=[1-9]' ph.out && grep -q V10_CHECK ph.out || exit 8
  if [ "$mode" = v11 ];then grep -q 'V11_CHECK bare' ph.out || exit 11;fi
  grep -E 'V11_CHECK|V10_CHECK|^V(8|9|10)_(DEVICE|STATS)|PHONON +:|^ +(cgsolve|symdvscf|dvqpsi_us|dv_of_drho|fftw) +:' ph.out
  awk -v q=$q -v m=$mode -v t=$dt '$1~/^(dvqpsi_us|fftw|cgsolve)$/ && $2==":" && $5~/^[0-9]+[.][0-9]+s$/ && $6=="WALL"{a[$1]=$5+0}END{if(!("dvqpsi_us" in a)||!("fftw" in a)||!("cgsolve" in a))exit 10;printf "%s\t%s\t%.4f\t%.2f\t%.2f\t%.2f\n",q,m,t/1e9,a["dvqpsi_us"],a["fftw"],a["cgsolve"]}' ph.out >>../summary.tsv
  awk '/freq .*THz.*cm-1/{v=$(NF-1);if(v!~/^-?[0-9]+[.][0-9]+$/)exit 1;print v;n++} END{if(n!=21)exit 1}' ph.out >freq.txt || { echo 'Missing 21 frequencies';exit 8; }
  cd "$run"
 done
 paste "$v8/$q-cpu/freq.txt" "$q-v10/freq.txt" "$q-v11/freq.txt" | awk -v q="$q" '
 BEGIN{print "mode\tcpu_cm-1\tv10_cm-1\tv11_cm-1\td_cpu11\td_10_11"}
 function abs(x){return x<0?-x:x}
 {if(NF!=3 || $1!~/^-?[0-9]+[.][0-9]+$/)bad=1
  a=abs($1-$3);b=abs($2-$3);if(a>ma)ma=a;if(b>mb)mb=b
  printf "%d\t%s\t%s\t%s\t%.7f\t%.7f\n",NR,$1,$2,$3,a,b}
 END{print q,"max abs cm^-1 vs CPU",ma+0,"vs V10",mb+0 >"/dev/stderr"
 if(NR!=21 || bad || ma>0.100000001 || mb>0.100000001)exit 9}' >"$q-frequencies.tsv" || { echo "FAIL $q frequencies";exit 9; }
done
cat summary.tsv
awk 'NR>1{if($2=="v10")c[$1]=$3;else d[$1]=$3}END{for(q in c){printf "%s V10/V11 %.4fx\n",q,c[q]/d[q];a+=c[q];b+=d[q]}printf "Combined PH V10/V11 %.4fx\n",a/b}' summary.tsv
echo "PASS_V11_AGLI3H3 $run"
