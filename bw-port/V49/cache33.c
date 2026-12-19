// GNU Fortran, serial, fixed cell/atoms, one q=Gamma per process.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
extern int __wvfct_MOD_npwx, __uspp_MOD_nkb;
extern void __real___uspp_init_MOD_init_us_2(int*,int*,double*,void*,int*);
typedef struct {int n,ld,b,flag,checked; double q[3]; int *ig; void *v;} Slot;
static Slot table[64];
static int count,enabled,calls,hits,checks,misses;
static int ena49=-1;
static size_t used;
static double elapsed;
static double now(void){
 struct timespec t;
 if(clock_gettime(CLOCK_MONOTONIC,&t)) abort();
 return t.tv_sec+1e-9*t.tv_nsec;
}
static long long tr49c=0,tr49b=0;
static void report(void){
 fprintf(stderr,"V33_TRIM copies=%lld bytes=%lld\n",tr49c,tr49b);
 fprintf(stderr,"V33_CACHE enabled=%d calls=%d hits=%d misses=%d checks=%d slots=%d bytes=%zu seconds=%.8f\n",
 enabled,calls,hits,misses,checks,count,used,elapsed);
}
void __wrap___uspp_init_MOD_init_us_2(int *np,int *ig,double *q,void *out,int *gpu){
 if(!calls){
  const char *s=getenv("BW33_CACHE");
  if(!s || (strcmp(s,"0") && strcmp(s,"1")))exit(81);
  enabled=(*s=='1');
  if(atexit(report))exit(81);
 }
 ++calls;
 if(ena49<0){const char* e49=getenv("BW49_TRIM"); ena49=(e49 && !strcmp(e49,"on"))?1:0;}
 double t=now();
 int n=*np,ld=__wvfct_MOD_npwx,b=__uspp_MOD_nkb;
 if(n<=0||n>ld||ld>16384||b<1||b>128){
  fprintf(stderr,"Unexpected init_us_2 inputs n=%d ld=%d nkb=%d\n",n,ld,b);exit(82);
 }
 size_t bytes=(size_t)ld*b*16,indices=(size_t)n*sizeof(int);
 for(int j=0;j<count;j++){
  Slot *s=&table[j];
  if(s->flag!=(gpu?*gpu:-1)||s->n!=n||s->ld!=ld||s->b!=b||memcmp(s->q,q,sizeof(s->q))||memcmp(s->ig,ig,indices))continue;
  if(s->checked++%64==0){
   __real___uspp_init_MOD_init_us_2(np,ig,q,out,gpu);
   int eq=1;
   if(ena49){ for(int jj=0;jj<b;jj++) if(memcmp((char*)out+(size_t)jj*ld*16,(char*)s->v+(size_t)jj*ld*16,(size_t)n*16)){eq=0;break;} }
   else eq=!memcmp(out,s->v,bytes);
   if(!eq){fprintf(stderr,"V33_MISMATCH call=%d slot=%d\n",calls,j);exit(83);}
   ++checks;
  }else{
   if(ena49){ for(int jj=0;jj<b;jj++) memcpy((char*)out+(size_t)jj*ld*16,(char*)s->v+(size_t)jj*ld*16,(size_t)n*16); ++tr49c; tr49b+=(long long)b*n*16; }
   else memcpy(out,s->v,bytes);
   ++hits;
  }
  elapsed+=now()-t;return;
 }
 ++misses;
 __real___uspp_init_MOD_init_us_2(np,ig,q,out,gpu);
 if(enabled && count<64 && used+bytes+indices<=512u*1024*1024){
  Slot *s=&table[count++];
  s->flag=gpu?*gpu:-1;s->n=n;s->ld=ld;s->b=b;
  s->v=malloc(bytes);s->ig=malloc(indices);
  if(!s->v||!s->ig)exit(84);
  memcpy(s->v,out,bytes);memcpy(s->ig,ig,indices);memcpy(s->q,q,sizeof(s->q));
  used+=bytes+indices;
 }
 elapsed+=now()-t;
}
