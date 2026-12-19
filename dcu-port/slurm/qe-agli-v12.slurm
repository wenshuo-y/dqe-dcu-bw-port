#!/bin/bash -l
#SBATCH -J AgLi3H3-V12
#SBATCH -p wzhdnormal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --gres=dcu:1
#SBATCH -t 04:00:00
#SBATCH -o AgLi3H3-v12-%j.log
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
run=$(mktemp -d "$PWD/ag-v12-$SLURM_JOB_ID.XXXXXX")
echo "WORK=$run"
hostname
v10="$HOME/ag-v10-51504172.eI3bog"
test -x "$v10/ph.x" && test -s "$v10/ph.link" || { echo "Missing $v10";exit 1; }
v11="$HOME/ag-v11-51530976.Q2zSAJ"
test -x "$v11/ph.x" || { echo "Missing $v11/ph.x";exit 1; }
export V12_GROUP=even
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
 write(0,*) 'V12_CHECK ',tag,e,maxval(abs(y))
 if(e>1d-10*max(1d0,maxval(abs(y))))error stop 'V11 mismatch'
 end subroutine
end module
subroutine loc11(ld,n,m,x,v,y)
 use ops11
 use wvfct,only:current_k
 implicit none
 integer ld,n,m
 complex(8) x(ld,m),y(ld,m)
 real(8) v(dffts%nnr)
 complex(8),allocatable::z(:,:),ref(:,:),vc(:)
 logical,save::first=.true.
 character(16) choice
 integer,save::cnt(12)=0
 if(current_k<1.or.current_k>12)error stop 'V12 k range'
 call get_environment_variable('V12_GROUP',choice)
 if(choice=='')choice='even'
 if(choice/='even'.and.choice/='odd')error stop 'V12 group'
 cnt(current_k)=cnt(current_k)+1
 if(mod(current_k,2)/=merge(0,1,choice=='even'))then
  call refloc11(ld,n,m,x,v,y)
  return
 endif
 if(cnt(current_k)==1)write(0,*) 'V12_DCU_K',current_k
 if(n/=ngk(current_k))error stop 'V11 current_k'
 if(first)then
  allocate(ref(ld,m));ref=y
  call refloc11(ld,n,m,x,v,ref)
 endif
 call start_clock('vloc_psi')
 allocate(z(ld,m),vc(dffts%nnr));vc=v
 call product11(current_k,current_k,ld,m,x,vc,z)
 y(1:n,:)=y(1:n,:)+z(1:n,:)
 call stop_clock('vloc_psi')
 if(first)then
  call verify11('loc',y(1:n,:),ref(1:n,:))
  first=.false.
 endif
end subroutine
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
objcopy --redefine-sym loc11_=__wrap_vloc_psi_k_acc_ --redefine-sym refloc11_=__real_vloc_psi_k_acc_ --redefine-sym bare11_=__wrap_dvqpsi_us_ --redefine-sym refbare11_=__real_dvqpsi_us_ ops11.o wrap11.o
sed "s|-Wl,--wrap=cgsolve_all_|$run/wrap11.o -Wl,--wrap=vloc_psi_k_acc_,--wrap=dvqpsi_us_,--wrap=cgsolve_all_|;s|-o $v10/ph.x |-o $run/ph.x |" "$v10/ph.link" >"$run/ph.link"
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
printf 'q\tmode\tph_seconds\tvloc_s\tfftw_s\tcg_s\n' >summary.tsv
for q in X;do
 for mode in v11 v12; do
  bin="$v11"
  if [ "$mode" = v12 ];then bin=$run;fi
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
  if [ "$mode" = v12 ];then
   grep -q 'V12_CHECK bare' ph.out && grep -q 'V12_CHECK loc' ph.out || exit 11
   awk '$1=="V12_DCU_K"{if($2%2 || $2<2 || $2>12)exit 1;seen[$2]=1}END{for(i=2;i<=12;i+=2)if(!seen[i])exit 1}' ph.out || exit 12
  fi
  grep -E 'V12_CHECK|V12_DCU_K|V10_CHECK|^V(8|9|10)_(DEVICE|STATS)|PHONON +:|^ +(cgsolve|symdvscf|vloc_psi|dvqpsi_us|dv_of_drho|fftw) +:' ph.out
  awk -v q=$q -v m=$mode -v t=$dt '$1~/^(vloc_psi|fftw|cgsolve)$/ && $2==":" && $5~/^[0-9]+[.][0-9]+s$/ && $6=="WALL"{a[$1]=$5+0}END{if(!("vloc_psi" in a)||!("fftw" in a)||!("cgsolve" in a))exit 10;printf "%s\t%s\t%.4f\t%.2f\t%.2f\t%.2f\n",q,m,t/1e9,a["vloc_psi"],a["fftw"],a["cgsolve"]}' ph.out >>../summary.tsv
  awk '/freq .*THz.*cm-1/{v=$(NF-1);if(v!~/^-?[0-9]+[.][0-9]+$/)exit 1;print v;n++} END{if(n!=21)exit 1}' ph.out >freq.txt || { echo 'Missing 21 frequencies';exit 8; }
  cd "$run"
 done
 paste "$v8/$q-cpu/freq.txt" "$q-v11/freq.txt" "$q-v12/freq.txt" | awk -v q="$q" '
 BEGIN{print "mode\tcpu_cm-1\tv11_cm-1\tv12_cm-1\td_cpu12\td_11_12"}
 function abs(x){return x<0?-x:x}
 {if(NF!=3 || $1!~/^-?[0-9]+[.][0-9]+$/)bad=1
  a=abs($1-$3);b=abs($2-$3);if(a>ma)ma=a;if(b>mb)mb=b
  printf "%d\t%s\t%s\t%s\t%.7f\t%.7f\n",NR,$1,$2,$3,a,b}
 END{print q,"max abs cm^-1 vs CPU",ma+0,"vs V11",mb+0 >"/dev/stderr"
 if(NR!=21 || bad || ma>0.100000001 || mb>0.100000001)exit 9}' >"$q-frequencies.tsv" || { echo "FAIL $q frequencies";exit 9; }
done
for m in v11 v12;do
 awk '/<PARTIAL_DYN>/{p=1;next}/<\/PARTIAL_DYN>/{p=0;exit}p{for(i=1;i<=NF;i++){
 if($i!~/^[+-]?[0-9]+[.][0-9]+([Ee][+-]?[0-9]+)?$/)exit 1; print $i;n++}}
 END{if(n!=882 || p)exit 1}' "X-$m/tmp/_ph0/AgLi3H3.phsave/dynmat.1.1.xml" >"$m.dat"
done
paste v11.dat v12.dat | awk 'NR%2{r=$1-$2;next}{i=$1-$2;e=sqrt(i*i+r*r);if(e>mx)mx=e}
END{print "V12_MATRIX_MAX",mx+0;if(NR!=882||mx>=1e-7)exit 13}' | tee matrix-check.txt
cat summary.tsv
awk 'NR>1{if($2=="v11")c[$1]=$3;else d[$1]=$3}END{for(q in c){printf "%s V11/V12 %.4fx\n",q,c[q]/d[q];a+=c[q];b+=d[q]}printf "Combined PH V11/V12 %.4fx\n",a/b}' summary.tsv
echo "PASS_V12_AGLI3H3 $run"
