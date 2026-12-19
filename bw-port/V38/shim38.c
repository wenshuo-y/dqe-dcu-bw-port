
#include <stddef.h>
extern void smooth38_(void*,void*,void*,void*,int*,size_t);
void __wrap_fwfft_y_(void*k,void*f,void*d,void*h,size_t l){int s=-1;smooth38_(k,f,d,h,&s,l);}
void __wrap_invfft_y_(void*k,void*f,void*d,void*h,size_t l){int s=1;smooth38_(k,f,d,h,&s,l);}
