! BW35: fixed Ag888, one process, Gamma, norm conserving.
subroutine loc35(ld,n,m,x,v,y)
 use ops11, only: product11,dffts,ngk
 use wvfct, only: current_k
 use ieee_arithmetic
 implicit none
 integer ld,n,m
 complex(8) x(ld,m),y(ld,m)
 real(8) v(dffts%nnr)
 complex(8),allocatable :: ref(:,:),z(:,:),vc(:)
 integer,save :: calls=0,seen(35)=0
 character(8),save :: mode
 integer k
 real(8) err,scale
 logical audit
 if(calls==0) call get_environment_variable('BW35_LOC',mode)
 calls=calls+1
 if(mode=='off')then
   call orig35(ld,n,m,x,v,y)
   write(0,'(a,i0)') 'BW35_CPU ',calls
   return
 endif
 if(mode/='on') error stop 'BW35 missing mode'
 k=current_k
 if(k<1.or.k>35)error stop 'BW35 k'
 if(n/=ngk(k).or.m<1.or.m>32.or.ld<n)error stop 'BW35 dimensions'
 audit=(mod(seen(k),16)==0)
 seen(k)=seen(k)+1
 if(audit)then
   allocate(ref(ld,m))
   ref=y
   call orig35(ld,n,m,x,v,ref)
 endif
 call start_clock('vloc_psi')
 allocate(z(ld,m),vc(dffts%nnr))
 vc=v
 call product11(k,k,ld,m,x,vc,z)
 y(1:n,:)=y(1:n,:)+z(1:n,:)
 call stop_clock('vloc_psi')
 if(.not.all(ieee_is_finite(abs(y(:n,:)))))error stop 'BW35 nonfinite output'
 if(audit)then
   if(.not.all(ieee_is_finite(abs(ref(:n,:)))))error stop 'BW35 bad reference'
   err=maxval(abs(y(:n,:)-ref(:n,:)))
   scale=max(1d0,maxval(abs(ref(:n,:))))
   write(0,'(a,i0,1x,es22.12)') 'BW35_CHECK ',k,err/scale
   if(err>1d-10*scale)error stop 'BW35 local potential mismatch'
 endif
 write(0,'(a,i0,1x,i0)') 'BW35_GPU ',calls,k
end subroutine
