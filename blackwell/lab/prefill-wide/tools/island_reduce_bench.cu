// Old: three staged peer copies into the owner, 2-bank slices. New: island reduce, then one ingest.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#define CK(x) do{cudaError_t err_=(x); if(err_){printf("ERR %s line %d\n",cudaGetErrorString(err_),__LINE__);exit(1);}}while(0)
constexpr int DIM=3584;
__global__ void add4(const float*a,const float*b,const float*c,const float*d,float*o,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)o[i]=__fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(0.f,a[i]),b[i]),c[i]),d[i]);}
__global__ void add3(const float*a,const float*b,const float*c,float*o,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)o[i]=__fadd_rn(__fadd_rn(__fadd_rn(0.f,a[i]),b[i]),c[i]);}
__global__ void add2(const float*a,const float*d,float*o,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)o[i]=__fadd_rn(a[i],d[i]);}
int dev[4]; cudaStream_t st[4],out; float*part[4],*scr[4],*bank,*res,*in; float*host; cudaEvent_t ev[4][64],xe[4][4];
double now(){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();}
void oldar(int B){ int R=256; for(int f=0;f<B;f+=R){int b=(f/R)&1,n=std::min(R,B-f)*DIM;size_t s=size_t(f)*DIM;
  for(int g=0;g<3;++g){CK(cudaSetDevice(dev[g])); if(f>=2*R)CK(cudaStreamWaitEvent(st[g],ev[3][b],0));
    CK(cudaMemcpyPeerAsync(bank+(b*3+g)*size_t(R)*DIM,dev[3],part[g]+s,dev[g],n*4ull,st[g]));CK(cudaEventRecord(ev[g][b],st[g]));}
  CK(cudaSetDevice(dev[3]));for(int g=0;g<3;++g)CK(cudaStreamWaitEvent(out,ev[g][b],0));
  float*q=bank+b*3*size_t(R)*DIM;add4<<<(n+255)/256,256,0,out>>>(q,q+size_t(R)*DIM,q+2*size_t(R)*DIM,part[3]+s,res+s,n);CK(cudaEventRecord(ev[3][b],out));}
  CK(cudaStreamSynchronize(out)); }
void newar(int B,int S){ int lo[4]; for(int p=0;p<=3;++p)lo[p]=B*p/3; size_t cap=size_t((4096+2)/3+1)*DIM;
  for(int q=0;q<3;++q){CK(cudaSetDevice(dev[q]));for(int k=1;k<3;++k){int p=(q+k)%3;int slot=(q-p+3)%3-1;size_t s=size_t(lo[p])*DIM,n=size_t(lo[p+1]-lo[p])*DIM;
     if(n)CK(cudaMemcpyPeerAsync(scr[p]+slot*cap,dev[p],part[q]+s,dev[q],n*4,st[q]));CK(cudaEventRecord(xe[q][p],st[q]));}}
  for(int p=0;p<3;++p){CK(cudaSetDevice(dev[p]));const float*a[3];int n=(lo[p+1]-lo[p])*DIM;size_t s=size_t(lo[p])*DIM;
     for(int q=0;q<3;++q){if(q==p)a[q]=part[p]+s;else{a[q]=scr[p]+((q-p+3)%3-1)*cap;CK(cudaStreamWaitEvent(st[p],xe[q][p],0));}}
     if(n)add3<<<(n+255)/256,256,0,st[p]>>>(a[0],a[1],a[2],scr[p]+2*cap,n);}
  for(int k=0;k<S;++k)for(int p=0;p<3;++p){int r=lo[p+1]-lo[p],x=r*k/S,y=r*(k+1)/S;size_t s=size_t(lo[p]+x)*DIM,n=size_t(y-x)*DIM;if(!n)continue;
     CK(cudaSetDevice(dev[p]));CK(cudaMemcpyAsync(host+s,scr[p]+2*cap+size_t(x)*DIM,n*4,cudaMemcpyDeviceToHost,st[p]));CK(cudaEventRecord(ev[p][k],st[p]));
     CK(cudaSetDevice(dev[3]));CK(cudaStreamWaitEvent(out,ev[p][k],0));CK(cudaMemcpyAsync(in+s,host+s,n*4,cudaMemcpyHostToDevice,out));
     add2<<<(n+255)/256,256,0,out>>>(in+s,part[3]+s,res+s,n);}
  CK(cudaStreamSynchronize(out)); }
int main(){ int n;CK(cudaGetDeviceCount(&n));int bw=-1,k=0;for(int i=0;i<n;++i){int mj;cudaDeviceGetAttribute(&mj,cudaDevAttrComputeCapabilityMajor,i);if(mj==12)bw=i;else dev[k++]=i;}dev[3]=bw;
  for(int i=0;i<4;++i){for(int j=0;j<4;++j){int ok=0;if(i!=j)cudaDeviceCanAccessPeer(&ok,dev[i],dev[j]);printf("%d ",ok);if(ok){CK(cudaSetDevice(dev[i]));cudaError_t e=cudaDeviceEnablePeerAccess(dev[j],0);if(e)printf("(%s)",cudaGetErrorString(e));}}puts("");}
  size_t N=4096ull*DIM; std::vector<float> h(N); CK(cudaHostAlloc(&host,N*4,cudaHostAllocPortable));
  for(int g=0;g<4;++g){CK(cudaSetDevice(dev[g]));CK(cudaStreamCreate(&st[g]));for(auto&e:ev[g])CK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));for(auto&e:xe[g])CK(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    CK(cudaMalloc(&part[g],N*4));CK(cudaMalloc(&scr[g],3*size_t(1367)*DIM*4));unsigned s=g*77+1;for(auto&x:h){s=s*1664525u+1013904223u;x=(int(s)>>8)*1e-6f*(1+(s&7));}CK(cudaMemcpy(part[g],h.data(),N*4,cudaMemcpyHostToDevice));}
  CK(cudaSetDevice(dev[3]));CK(cudaStreamCreate(&out));CK(cudaMalloc(&bank,6*256ull*DIM*4));CK(cudaMalloc(&res,N*4));CK(cudaMalloc(&in,N*4));
  std::vector<float> A(N),C(N);
  for(int B:{4096,2400,1025,37,2,1}){ size_t m=size_t(B)*DIM; auto med=[&](auto f){std::vector<double>t;for(int i=0;i<21;++i){double a=now();f();t.push_back(now()-a);}std::sort(t.begin(),t.end());return t[10];};
    double o1=med([&]{oldar(B);});CK(cudaMemcpy(A.data(),res,m*4,cudaMemcpyDeviceToHost));CK(cudaMemset(res,0,N*4));
    printf("B=%d old %.2f ms",B,o1);for(int S:{1,2,4,8}){double t=med([&]{newar(B,S);});CK(cudaMemcpy(C.data(),res,m*4,cudaMemcpyDeviceToHost));CK(cudaMemset(res,0,N*4));printf(" | S%d %.2f %s",S,t,memcmp(A.data(),C.data(),m*4)?"DIFF":"same");}
    printf(" | old again %.2f\n",med([&]{oldar(B);})); }
}
