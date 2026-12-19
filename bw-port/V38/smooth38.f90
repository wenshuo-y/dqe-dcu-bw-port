subroutine smooth38(kind,f,d,h,sign)
 use fft_types,only: fft_type_descriptor
 use ieee_arithmetic
 implicit none
 character(*) kind
 complex(8) f(:)
 type(fft_type_descriptor) d
 integer,optional::h
 integer sign
 integer,save::counts(-1:1)=0
 character(8),save::mode=''
 integer n,m
 logical sample
 complex(8),allocatable::ref(:)
 real(8) err
 interface
 subroutine oldfw38(k,a,g,b)
 use fft_types
 character(*) k
 complex(8) a(:)
 type(fft_type_descriptor) g
 integer,optional::b
 end subroutine
 subroutine oldinv38(k,a,g,b)
 use fft_types
 character(*) k
 complex(8) a(:)
 type(fft_type_descriptor) g
 integer,optional::b
 end subroutine
 end interface
 m=1
 if(present(h))m=h
 n=d%nr1*d%nr2*d%nr3
 if(kind=='Rho'.and.d%rho_clock_label=='ffts'.and.m==1.and..not.d%lpara.and.d%nr1x==d%nr1.and.d%nr2x==d%nr2.and.d%nr3x==d%nr3.and.size(f)>=n)then
   if(mode=='')call get_environment_variable('BW38_FFT',mode)
   counts(sign)=counts(sign)+1
   if(mode=='on')then
     sample=mod(counts(sign)-1,256)==0
     if(sample)then
       allocate(ref(n))
       ref=f(:n)
     endif
     call start_clock('ffts')
     call hip38(f(1:n),d%nr1,d%nr2,d%nr3,sign)
     call stop_clock('ffts')
     if(sample)then
       if(sign==-1)then
         call oldfw38(kind,ref,d,h)
       else
         call oldinv38(kind,ref,d,h)
       endif
       if(.not.all(ieee_is_finite(abs(f(:n)-ref))))error stop 'nonfinite fft'
       err=maxval(abs(f(:n)-ref))/max(1d-20,maxval(abs(ref)))
       write(0,*) 'FFT38_CHECK',sign,counts(sign),err
       if(err>1d-10)error stop 'fft mismatch'
     endif
     return
   endif
 endif
 if(sign==-1)then
   call oldfw38(kind,f,d,h)
 else
   call oldinv38(kind,f,d,h)
 endif
end subroutine
