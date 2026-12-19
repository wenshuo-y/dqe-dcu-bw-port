! V44: cache the preconditioning vector h_diag per k-point.
! h_prec depends only on the unperturbed evq and g2kin (fixed for a given ik),
! but sternheimer_kernel recomputes it once per (ik, Sternheimer call):
! 35 x 84 = 2940 calls in the AgLi3H3 8x8x8 Gamma run.
subroutine hprec44(ik, evq, h_diag)
  use kinds, only: DP
  use wvfct, only: npwx, nbnd, g2kin
  use noncollin_module, only: noncolin, npol
  implicit none
  integer, intent(in) :: ik
  complex(DP), intent(in) :: evq(npwx*npol, nbnd)
  real(DP), intent(out) :: h_diag(npwx*npol, nbnd)
  integer, parameter :: MAXS=80
  integer :: N, s
  real(DP), allocatable, save :: hc(:,:)
  integer, save :: slot(MAXS)=0
  complex(DP), save :: es(4,MAXS)
  real(DP), save :: gs(4,MAXS)
  integer, save :: cnt(3)=0
  integer, save :: enabled=-1
  integer, save :: nslots=0
  character(16), save :: mode
  logical :: hit

  N = npwx*npol*nbnd

  if(enabled<0) then
    call get_environment_variable('BW44_CACHE',mode)
    if(trim(mode)=='on') then
      enabled=1
    else if(trim(mode)=='off') then
      enabled=0
    else
      error stop 'BW44_CACHE missing'
    endif
    if(enabled==1) allocate(hc(N,MAXS))
  endif

  if(enabled/=1) then
    call realhprec44(ik,evq,h_diag)
    return
  endif

  if(noncolin .or. npol/=1) error stop 'hprec44 NC only'
  if(ik<1 .or. ik>MAXS) error stop 'hprec44 ik'
  s=slot(ik)
  hit=.false.
  if(s>0) then
    hit = (evq(1,1)==es(1,s) .and. evq(npwx,1)==es(2,s) .and. &
           evq(npwx/2,nbnd/2)==es(3,s) .and. evq(npwx,nbnd)==es(4,s) .and. &
           g2kin(1)==gs(1,s) .and. g2kin(npwx/2)==gs(2,s) .and. &
           g2kin(npwx)==gs(3,s) .and. g2kin(2)==gs(4,s))
  endif
  cnt(1)=cnt(1)+1
  if(hit) then
    cnt(2)=cnt(2)+1
    h_diag = reshape(hc(:,s), shape(h_diag))
  else
    cnt(3)=cnt(3)+1
    call realhprec44(ik,evq,h_diag)
    if(s==0) then
      nslots=nslots+1
      if(nslots>MAXS) error stop 'hprec44 slots'
      s=nslots
      slot(ik)=s
    endif
    hc(:,s)=reshape(h_diag, (/N/))
    es(1,s)=evq(1,1)
    es(2,s)=evq(npwx,1)
    es(3,s)=evq(npwx/2,nbnd/2)
    es(4,s)=evq(npwx,nbnd)
    gs(1,s)=g2kin(1)
    gs(2,s)=g2kin(npwx/2)
    gs(3,s)=g2kin(npwx)
    gs(4,s)=g2kin(2)
  endif
  if(mod(cnt(1),500)==0 .or. cnt(1)==2940) then
    write(0,'(a,i0,a,i0,a,i0,a,i0)') 'V44_HP calls=',cnt(1),' hits=',cnt(2),' misses=',cnt(3),' slots=',nslots
  endif
end subroutine
