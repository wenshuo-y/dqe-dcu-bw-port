! BW37: DCU implementation of the dense-grid response potential used by
! single-spin GGA phonon calculations. Unsupported layouts return done=false
! and leave QE's existing CPU path in control.
subroutine dv37(npert,drho,dv,done,drhoc,xc_only)
  use kinds,            only : DP
  use iso_c_binding,    only : c_int,c_double,c_double_complex
  use ieee_arithmetic,  only : ieee_is_finite
  use fft_base,         only : dfftp
  use constants,        only : e2,fpi
  use cell_base,        only : tpiba,tpiba2
  use gvect,            only : ngm,g
  use noncollin_module, only : nspin_lsda,nspin_mag,noncolin
  use funct,            only : dft_is_nonlocc
  use xc_lib,           only : xclib_dft_is
  use control_flags,    only : gamma_only
  use martyna_tuckerman,only : do_comp_mt
  use Coul_cut_2D,      only : do_cutoff_2D
  use control_lr,       only : lrpa,lnolr
  use qpoint,           only : xq
  use scf,              only : rho,rho_core
  use uspp,             only : nlcc_any
  use gc_lr,            only : grho,dvxc_rr,dvxc_sr,dvxc_ss,dvxc_s
  use eqv,              only : dmuxc
  use dv_of_drho_lr,    only : dv_of_drho
  implicit none
  integer, intent(in) :: npert
  complex(DP), intent(in) :: drho(dfftp%nnr,nspin_mag,npert)
  complex(DP), intent(inout) :: dv(dfftp%nnr,nspin_mag,npert)
  logical, intent(out) :: done
  complex(DP), intent(in), optional :: drhoc(dfftp%nnr,npert)
  logical, intent(in), optional :: xc_only

  interface
    function dv37_run(p,nr,ng,core_flag,tpiba_c,drho_c,dv_c,core_c, &
                      dmu_c,grho_c,vrr_c,vsr_c,vss_c,vs_c,rho1_c, &
                      qg_c,hfac_c,nlp_c) result(rc) bind(C,name='dv37_run')
      import :: c_int,c_double,c_double_complex
      integer(c_int), value :: p,nr,ng,core_flag
      real(c_double), value :: tpiba_c
      complex(c_double_complex), intent(in) :: drho_c(*)
      complex(c_double_complex), intent(out) :: dv_c(*)
      complex(c_double_complex), intent(in) :: core_c(*)
      real(c_double), intent(in) :: dmu_c(*),grho_c(*),vrr_c(*),vsr_c(*)
      real(c_double), intent(in) :: vss_c(*),vs_c(*),rho1_c(*),qg_c(*),hfac_c(*)
      integer(c_int), intent(in) :: nlp_c(*)
      integer(c_int) :: rc
    end function dv37_run
  end interface

  character(16) :: mode
  integer :: ig,nnr,rc,calls=0
  complex(8) :: zero_core(1)
  complex(8), allocatable :: ref_grid(:,:,:)
  real(8) :: qg2,g2,scale,errabs,refmax
  real(8), allocatable :: qg(:,:),hfac(:),rho1(:)
  integer(c_int), allocatable :: nlp(:)
  logical :: verify

  done=.false.
  call get_environment_variable('BW37_DV',mode)
  if(trim(mode)/='on') return
  if(present(xc_only)) return
  if(noncolin) return
  if(lrpa .or. gamma_only .or. do_comp_mt .or. do_cutoff_2D) return
  if(dft_is_nonlocc()) return
  if(nspin_mag/=1 .or. nspin_lsda/=1) return
  if(.not.xclib_dft_is('gradient')) return
  if(npert<1 .or. npert>16) return
  nnr=dfftp%nnr
  if(nnr/=110592 .or. dfftp%nr1/=48 .or. dfftp%nr2/=48 .or. dfftp%nr3/=48) return
  if(dfftp%nr1x/=48 .or. dfftp%nr2x/=48 .or. dfftp%nr3x/=48) return
  if(ngm<1 .or. ngm>nnr) return

  allocate(qg(3,ngm),hfac(ngm),rho1(nnr),nlp(ngm))
  rho1(:)=rho%of_r(1:nnr,1)
  if(nlcc_any) rho1(:)=rho1(:)+rho_core(1:nnr)
  do ig=1,ngm
    qg(:,ig)=xq(:)+g(:,ig)
    qg2=qg(1,ig)**2+qg(2,ig)**2+qg(3,ig)**2
    g2=g(1,ig)**2+g(2,ig)**2+g(3,ig)**2
    hfac(ig)=0d0
    if(qg2>1d-8) then
      hfac(ig)=e2*fpi/(tpiba2*qg2)
      if(lnolr .and. .not.(g2>1d-8)) hfac(ig)=0d0
    endif
  enddo
  nlp(:)=dfftp%nl(1:ngm)

  call start_clock('dv_of_drho')
  if(present(drhoc)) then
    rc=dv37_run(int(npert,c_int),48,int(ngm,c_int),1,tpiba,drho,dv,drhoc, &
                dmuxc(1,1,1),grho(1,1,1),dvxc_rr(1,1,1),dvxc_sr(1,1,1), &
                dvxc_ss(1,1,1),dvxc_s(1,1,1),rho1,qg,hfac,nlp)
  else
    rc=dv37_run(int(npert,c_int),48,int(ngm,c_int),0,tpiba,drho,dv,zero_core, &
                dmuxc(1,1,1),grho(1,1,1),dvxc_rr(1,1,1),dvxc_sr(1,1,1), &
                dvxc_ss(1,1,1),dvxc_s(1,1,1),rho1,qg,hfac,nlp)
  endif
  if(rc/=0) then
    write(0,'(a,i0)') 'BW37_DEVICE_ERROR rc=',rc
    error stop 'BW37 device call failed'
  endif
  done=.true.
  call stop_clock('dv_of_drho')

  calls=calls+1
  verify=(calls==1 .or. mod(calls,32)==0)
  if(verify) then
    allocate(ref_grid(nnr,1,npert))
    do ig=1,npert
      ref_grid(:,1,ig)=drho(:,1,ig)
      if(present(drhoc)) then
        call dv_of_drho(ref_grid(:,1,ig),drhoc=drhoc(:,ig))
      else
        call dv_of_drho(ref_grid(:,1,ig))
      endif
    enddo
    scale=max(1d0,maxval(abs(ref_grid)))
    errabs=maxval(abs(dv-ref_grid))
    refmax=errabs/scale
    write(0,'(a,2(1x,i0),4(1x,es24.16))') 'BW37_DV_CHECK',calls,npert, &
          errabs,refmax,maxval(abs(ref_grid)),maxval(abs(dv))
    if(.not.ieee_is_finite(errabs) .or. .not.ieee_is_finite(refmax) .or. &
       refmax>1d-9) error stop 'BW37 device/CPU mismatch'
    deallocate(ref_grid)
  endif
end subroutine dv37
