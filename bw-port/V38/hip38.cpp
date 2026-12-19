
__global__ void normalize38(Z*data,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){data[i].x/=n;data[i].y/=n;}
}
struct Stats38{
 int fw=0,bw=0;
 ~Stats38(){fprintf(stderr,"FFT38_COUNTS %d %d\n",fw,bw);}
};
static Stats38 s38;
extern "C" void hip38_(Z*host,int*x,int*y,int*z,int*sign){
 static hipfftHandle plan=nullptr;
 static Z *d=nullptr;
 static int xx=0,yy=0,zz=0;
 int n=*x**y**z;
 if(!plan){
   xx=*x;yy=*y;zz=*z;
   OK(hipMalloc((void**)&d,n*sizeof(Z)));
   int dim[]={zz,yy,xx};
   OK(hipfftPlanMany(&plan,3,dim,dim,1,n,dim,1,n,HIPFFT_Z2Z,1));
 }
 if(xx!=*x||yy!=*y||zz!=*z)std::exit(74);
 OK(hipMemcpy(d,host,n*sizeof(Z),hipMemcpyHostToDevice));
 OK(hipfftExecZ2Z(plan,d,d,*sign==-1?HIPFFT_FORWARD:HIPFFT_BACKWARD));
 if(*sign==-1){ normalize38<<<(n+255)/256,256>>>(d,n);OK(hipGetLastError());s38.fw++;}else s38.bw++;
 OK(hipMemcpy(host,d,n*sizeof(Z),hipMemcpyDeviceToHost));
}
