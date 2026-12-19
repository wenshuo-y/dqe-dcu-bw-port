! V41: orthogonalize (V18 ortho18 path) with a device-resident cache of evq.
! Adapted from QE LR_Modules/orthogonalize.f90 (GPL) via DM-QE V18 ortho18.f90.
subroutine ortho41(y,e,ik,iq,d,n,computed)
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
 complex(8),intent(in),target::e(npwx,nbnd)
 complex(8),allocatable::ref(:,:),tmp(:,:)
 real(8),external::wgauss,w0gauss
 real(8)::w(nbnd,nbnd),occ(nbnd),der,delta,theta,other,err,scale
 real(8),allocatable,save:: wc47(:,:), occc47(:)
 integer,save:: wcik47=-1, wciq47=-1
 logical,save:: new47=.false., new47set=.false.
 character(16),save:: n47m
 logical,save:: fuse50=.false., fuse50set=.false., fuse50done=.false.
 interface
   subroutine ortho50_set(w,occ,b,m,ik,iq,n,ref,ep,lde) bind(C,name="ortho50_set")
    import c_int,c_double,c_ptr
    integer(c_int),value::b,m,ik,iq,n,lde
    real(c_double),intent(in)::w(*),occ(*)
    type(c_ptr),value::ref
    type(c_ptr),value::ep
   end subroutine
 end interface
 integer::i,j,m
 logical,save::first=.true.
 integer,save::enabled=-1
 character(16),save::mode
 interface
   subroutine apply41(n,ld,b,m,e,y,w,occ,ik,iq,en) bind(C,name="apply41")
    import c_int,c_double,c_double_complex
    integer(c_int),value::n,ld,b,m,ik,iq,en
    complex(c_double_complex),intent(in)::e(*)
    complex(c_double_complex),intent(inout)::y(*)
    real(c_double),intent(in)::w(*),occ(*)
   end subroutine
 end interface
 if(nproc/=1.or.noncolin.or.npol/=1.or.nspin/=1.or.okvan.or.twochem.or.gamma_only.or..not.lgamma.or. &
   .not.lgauss.or.ltetra.or.computed.or.degauss<=0)error stop 'unsupported ortho41'
 m=nbnd_occ(ik)
 if(m<1.or.m>nbnd.or.n<1.or.n>npwx)error stop 'ortho41 dimensions'
 if(enabled<0)then
   call get_environment_variable('BW50_ORTHO',mode)
   if(trim(mode)=='on')then
     enabled=1
   elseif(trim(mode)=='off')then
     enabled=0
   else
     error stop 'BW50_ORTHO missing'
   endif
 endif
 if(.not.new47set)then
   call get_environment_variable('BW50_NEW',n47m)
   new47 = trim(n47m)=='on'
   new47set=.true.
 endif
 if(new47 .and. .not.allocated(wc47)) allocate(wc47(nbnd,nbnd),occc47(nbnd))
 if(.not.fuse50set)then
   call get_environment_variable('BW50_FUSE',n47m)
   fuse50 = trim(n47m)=='on'
   fuse50set=.true.
 endif
 if(first)then
   allocate(ref(npwx,nbnd),tmp(npwx,nbnd))
   ref=y
   call ref41(ref,e,ik,iq,tmp,n,computed)
 endif
 call start_clock('ortho')
 if(new47 .and. wcik47==ik .and. wciq47==iq)then
   w=wc47; occ=occc47
 else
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
   if(new47)then
     wc47=w; occc47=occ; wcik47=ik; wciq47=iq
   endif
 endif
 ! NC only (okvan is rejected above): s_psi is a plain copy psi->Spsi and its
! result d is not read by apply41, so the copy is skipped (V41).
! call s_psi(npwx,n,nbnd,e,d)
 if(fuse50 .and. fuse50done)then
   call ortho50_set(w,occ,nbnd,m,ik,iq,n,c_null_ptr,c_loc(e),npwx)
 else
   call apply41(n,npwx,nbnd,m,e,y,w,occ,ik,iq,enabled)
   if(fuse50)then
     if(.not.fuse50done)write(0,*) 'V50_FUSED ortho from call 2 on, n,m,nbnd',n,m,nbnd
     fuse50done=.true.
   endif
 endif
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
