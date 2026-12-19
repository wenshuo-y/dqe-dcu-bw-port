subroutine solve5(ch,cg,e,b,x,diag,ld,n,tol,ik,kter,conv,anorm,m,pol)
 use iso_c_binding
 use ieee_arithmetic
 use wvfct, only:current_k,npwx,g2kin
 use klist, only:igk_k
 use fft_base,only:dffts
 use scf,only:vrs
 use lsda_mod,only:current_spin,nspin
 use control_lr,only:alpha_pv,nbnd_occ,lgamma
 use control_flags,only:gamma_only
 use uspp,only:deeq,qq_at,ofsbeta,vkb,nkb,okvan
 use uspp_param,only:nh
 use ions_base,only:nat,ityp
 use eqv,only:evq
 use qpoint,only:ikqs
 implicit none
 external ch,cg
 integer ld,n,ik,kter,m,pol
 logical conv
 real(8) e(m),diag(ld,m),tol,anorm
 complex(8) b(ld,m),x(ld,m)
 integer map(n),i,j,l,k,g,r
 integer,save:: count=0
 complex(8),allocatable,target,save:: xxS(:,:),bbS(:,:),refS(:,:)
 real(8),allocatable,target,save:: dS(:,:),qS(:,:),preS(:,:)
 complex(8),pointer:: ref(:,:),xx(:,:),bb(:,:)
 real(8),pointer:: d(:,:),q(:,:),pre(:,:)
 integer,save:: mode45=-1
 character(16),save:: m45
 integer,save:: zc46=-1, chk46=32, fuse50=-1
 character(16),save:: zc46m
 real(8) er
 complex(8),allocatable:: tmpb(:,:)
 logical,save:: tmpballoc=.false.
 interface
 subroutine run(n,m,r,k,g,map,v,t,pre,e,b,x,u,ev,slot,ldu,ldev,d,q,a,tol,it,err,ldx) bind(C,name="run19")
 import
 integer(c_int),value::n,m,r,k,g,slot,ldu,ldev,ldx
 integer(c_int)::map(*),it
 real(c_double)::v(*),t(*),pre(*),e(*),d(*),q(*),err
 real(c_double),value::a,tol
 complex(c_double_complex)::b(*),x(*),u(*),ev(*)
 end subroutine
 integer(c_int) function b50_get(out,ldx,nm) bind(C,name="b50_get")
  import c_int,c_double,c_double_complex
  integer(c_int),value::ldx,nm
  complex(c_double_complex)::out(*)
 end function
 end interface
 current_k=ikqs(ik)
 k=nbnd_occ(current_k)
 r=nkb
 g=dffts%nnr
 if(.not.lgamma.or.gamma_only.or.nspin/=1.or.pol/=1.or.nat/=7.or.okvan) error stop 'V8: AgLi3H3 NC only'
 if(ld/=npwx.or.n>ld.or.n>16384.or.n<1.or.m<1.or.m>32.or.k<1.or.k>32.or.r<1.or.r>128)error stop 'V8 dimensions'
 if(g/=110592.or.dffts%nr1x/=48.or.dffts%nr2x/=48.or.dffts%nr3/=48.or.dffts%has_task_groups)error stop 'V8 grid'
 if(count==0)write(0,*) 'V8_DIM',lgamma,n,m,k,r,g
 call start_clock('cgsolve')
 if(mode45<0)then
   call get_environment_variable('BW50_WRAP',m45)
   if(trim(m45)=='on')then
     mode45=1
   elseif(trim(m45)=='off')then
     mode45=0
   else
     error stop 'BW50_WRAP missing'
   endif
   call get_environment_variable('BW50_ZC',zc46m)
   if(trim(zc46m)=='on')then
     zc46=1
   elseif(trim(zc46m)=='off')then
     zc46=0
   else
     error stop 'BW50_ZC missing'
   endif
   call get_environment_variable('BW50_CHK',zc46m)
   if(trim(zc46m)=='on')then
     chk46=128
   elseif(trim(zc46m)=='off')then
     chk46=32
   else
     error stop 'BW50_CHK missing'
   endif
   call get_environment_variable('BW50_NEW',zc46m)
   if(trim(zc46m)=='on') chk46=512
 endif
 if(fuse50<0)then
   call get_environment_variable('BW50_FUSE',zc46m)
   if(trim(zc46m)=='on')then
     fuse50=1
   else
     fuse50=0
   endif
 endif
 if(mode45==1)then
   ! n (number of plane waves) varies between k points: resize the cached arrays.
   if(.not.allocated(dS))then
     allocate(dS(r,r),qS(r,r),preS(n,m),xxS(n,m),bbS(n,m),refS(ld,m))
   elseif(size(preS,1)/=n.or.size(preS,2)/=m.or.size(xxS,1)/=n.or.size(xxS,2)/=m.or. &
          size(bbS,1)/=n.or.size(bbS,2)/=m.or.size(refS,1)/=ld.or.size(refS,2)/=m.or. &
          size(dS,1)/=r.or.size(dS,2)/=r.or.size(qS,1)/=r.or.size(qS,2)/=r)then
     deallocate(dS,qS,preS,xxS,bbS,refS)
     allocate(dS(r,r),qS(r,r),preS(n,m),xxS(n,m),bbS(n,m),refS(ld,m))
   endif
   d=>dS; q=>qS
   if(zc46==1)then
     nullify(pre);nullify(xx);nullify(bb)
   else
     pre=>preS; xx=>xxS; bb=>bbS
   endif
   ref=>refS
 else
   allocate(d(r,r),q(r,r),pre(n,m),xx(n,m),bb(n,m))
   nullify(ref)
 endif
 d=0;q=0
 do i=1,nat
   j=ofsbeta(i);l=nh(ityp(i))
   d(j+1:j+l,j+1:j+l)=deeq(1:l,1:l,i,current_spin)

 enddo
 do i=1,n
   map(i)=dffts%nl(igk_k(i,current_k))-1
 enddo
 if(minval(map)<0.or.maxval(map)>=g)error stop 'V8 index'




 if(mode45==1.and.zc46==1)then
   call run(n,m,r,k,g,map,vrs(1,current_spin),g2kin,diag,e,b,x,vkb,evq,current_k,size(vkb,1),size(evq,1),d,q,alpha_pv,tol,kter,anorm,ld)
   x(n+1:ld,:)=0
   if(.not.all(ieee_is_finite(real(x(1:n,:)))).or..not.all(ieee_is_finite(aimag(x(1:n,:)))))error stop 'CG nonfinite'
   if(any(abs(real(x(1:n,:)))>huge(1.d0)*0.5d0).or.any(abs(aimag(x(1:n,:)))>huge(1.d0)*0.5d0))error stop 'CG magnitude overflow'
 else
 pre=diag(:n,:);xx=x(:n,:);bb=b(:n,:)
 call run(n,m,r,k,g,map,vrs(1,current_spin),g2kin,pre,e,bb,xx,vkb,evq,current_k,size(vkb,1),size(evq,1),d,q,alpha_pv,tol,kter,anorm,n)
 x(n+1:ld,:)=0
 if(mode45==1)then
   if(.not.all(ieee_is_finite(real(xx))).or..not.all(ieee_is_finite(aimag(xx))))error stop 'CG nonfinite'
   if(any(abs(real(xx))>huge(1.d0)*0.5d0).or.any(abs(aimag(xx))>huge(1.d0)*0.5d0))error stop 'CG magnitude overflow'
   x(1:n,:)=xx
 else
   do j=1,m
     do i=1,n
       if(.not.ieee_is_finite(real(xx(i,j))).or..not.ieee_is_finite(aimag(xx(i,j))))error stop 'CG nonfinite'
       if(max(abs(real(xx(i,j))),abs(aimag(xx(i,j))))>huge(1.d0)*0.5d0)then
         if(.not.ieee_is_finite(abs(xx(i,j))))error stop 'CG magnitude overflow'
       endif
       x(i,j)=xx(i,j)
     enddo
   enddo
 endif
 endif
 if(.not.ieee_is_finite(anorm).or.anorm>=tol)error stop 'CG failure'
 conv=.true.;count=count+1
 if(count<=3.or.mod(count,chk46)==0)then
   if(mode45==0)allocate(ref(ld,m))
   if(mode45==1.and.zc46==1.and.fuse50==1)then
     if(.not.allocated(tmpb))allocate(tmpb(ld,m))
   endif
   call ch(n,x,ref,e,ik,m)
   if(mode45==1.and.zc46==1)then
     if(fuse50==1 .and. b50_get(tmpb,ld,n*m)==1)then
       er=maxval(sqrt(sum(abs(ref(:n,:)-tmpb(:n,:))**2*diag(:n,:),dim=1)))
     else
       er=maxval(sqrt(sum(abs(ref(:n,:)-b(:n,:))**2*diag(:n,:),dim=1)))
     endif
   else
     er=maxval(sqrt(sum(abs(ref(:n,:)-bb)**2*pre,dim=1)))
   endif
   write(0,*) 'V8_CHECK',count,kter,er,tol
   if(.not.ieee_is_finite(er).or.er>max(1.1d0*tol,1d-11))error stop 'V8 true residual'
   if(mode45==0)deallocate(ref)
 endif
 if(mode45==0)deallocate(d,q,pre,xx,bb)
 call stop_clock('cgsolve')
end subroutine

