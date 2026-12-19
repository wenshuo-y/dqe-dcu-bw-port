subroutine local39(u,cc,v)
 use fft_base, only:dffts
 use modes, only:nmodes
 use qpoint, only:xq
 use control_ph, only:lmultipole
 use ieee_arithmetic
 implicit none
 complex(8) u(nmodes),v(dffts%nnr)
 logical cc
 complex(8),allocatable,save::keys(:,:),values(:,:)
 logical,save::flags(64),tested(64)=.false.
 integer,save::n=0,hits=0,checks=0,calls=0
 integer j
 character(12) mode
 real(8) err
 real(8),save::mx=0d0
 calls=calls+1
 if(nmodes/=21.or.any(xq/=0d0).or.lmultipole) error stop '39 scope'
 call get_environment_variable('LOCAL39',mode)
 if(mode=='on')then
 if(.not.allocated(keys))allocate(keys(nmodes,64),values(dffts%nnr,64))
 do j=1,n
 if((cc.eqv.flags(j)).and.all(keys(:,j)==u))then
 hits=hits+1
 if(.not.tested(j).or.mod(hits,128)==0)then
 call real39(u,cc,v)
 err=maxval(abs(v-values(:,j)))
 if(.not.all(ieee_is_finite(abs(v))).or.err>1d-12)error stop '39 mismatch'
 mx=max(mx,err)
 tested(j)=.true.
 checks=checks+1
 endif
 v=values(:,j)
 goto 90
 endif
 enddo
 call real39(u,cc,v)
 if(.not.all(ieee_is_finite(abs(v))))error stop '39 invalid'
 if(n<64)then
 n=n+1
 keys(:,n)=u
 values(:,n)=v
 flags(n)=cc
 endif
 else
 call real39(u,cc,v)
 endif
90 if(mod(calls,100)==0.or.calls==883)write(0,*) 'LOCAL39',calls,hits,n,checks,mx
end subroutine
