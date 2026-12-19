#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <sys/resource.h>
// GNU Fortran serial QE. Nested buffer and davcio timers are not additive.
typedef struct {long long calls, bytes; double sec;} Stat;
static Stat rows[4][257];
static const char *labels[]={"get","save","read","write"};
static double stamp(void){
 struct timespec t;
 if(clock_gettime(CLOCK_MONOTONIC,&t)) abort();
 return t.tv_sec+1e-9*t.tv_nsec;
}
static void report36(void){
 struct rusage r;
 if(getrusage(RUSAGE_SELF,&r))abort();
 fprintf(stderr,"BW36_RSS_KiB %ld\n",r.ru_maxrss);
 for(int op=0;op<4;op++)for(int u=0;u<=256;u++){
  Stat *s=&rows[op][u];
  if(s->calls)fprintf(stderr,"BW36_IO %s %d %lld %lld %.9f\n",labels[op],u,s->calls,s->bytes,s->sec);
 }
}
static void record36(int op,int u,int n,double t){
 static int ready;
 if(!ready){if(atexit(report36))abort();ready=1;}
 Stat *s=&rows[op][u>=0&&u<256?u:256];
 s->sec+=stamp()-t;s->calls++;s->bytes+=(long long)n*(op<2?16:8);
}
#define PARAMS void *v,int *n,int *u,int *i
extern void __real___buffers_MOD_get_buffer(PARAMS);
extern void __real___buffers_MOD_save_buffer(PARAMS);
extern void __real_davcio_(PARAMS,int *io);
void __wrap___buffers_MOD_get_buffer(PARAMS){
 double t=stamp();__real___buffers_MOD_get_buffer(v,n,u,i);record36(0,*u,*n,t);
}
void __wrap___buffers_MOD_save_buffer(PARAMS){
 double t=stamp();__real___buffers_MOD_save_buffer(v,n,u,i);record36(1,*u,*n,t);
}
void __wrap_davcio_(PARAMS,int *io){
 double t=stamp();__real_davcio_(v,n,u,i,io);record36(*io<0?2:3,*u,*n,t);
}
