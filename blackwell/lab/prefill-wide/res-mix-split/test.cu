#include "k31_res_mix_split.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define CK(x) do{auto e_=(x); if(e_){printf("ERR %s line %d\n",cudaGetErrorString((cudaError_t)e_),__LINE__);exit(2);}}while(0)
using namespace k31_resmix;
int main(int c,char**v){ int want=atoi(v[1]),n;CK(cudaGetDeviceCount(&n));for(int i=0;i<n;++i){int mj;cudaDeviceGetAttribute(&mj,cudaDevAttrComputeCapabilityMajor,i);if(mj==want){CK(cudaSetDevice(i));break;}}
 const int N=7168; cudaStream_t s;CK(cudaStreamCreate(&s));cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b)); int fails=0,cases=0; srand(7);
 auto g=[&](float m){return (float(rand())/RAND_MAX-0.5f)*m;};
 for(int norm:{1,0})for(int K:{1,2,7,12,16})for(int W:{1,3,5,8})for(int poison:{0,1,2,3}){ if(poison&&!(K==7&&W==3))continue;
  size_t ns=size_t(N)*K*W,nc=size_t(N)*W; std::vector<float>h(ns),q(ns),cu(nc),w(N); for(auto&x:h)x=g(4);for(auto&x:q)x=g(2);for(auto&x:cu)x=g(6);for(auto&x:w)x=g(0.05f);
  if(poison==1)h[N*2+77]=NAN; if(poison==2)cu[N+5]=INFINITY; if(poison==3){cu[N+5]=1e25f;} // finite, but its square overflows
  float*S,*Q,*C,*Wt,*O1,*O2,*sc;uint32_t*E1,*E2; CK(cudaMalloc(&S,ns*4));CK(cudaMalloc(&Q,ns*4));CK(cudaMalloc(&C,nc*4));CK(cudaMalloc(&Wt,N*4));CK(cudaMalloc(&O1,nc*4));CK(cudaMalloc(&O2,nc*4));CK(cudaMalloc(&sc,kMaxTokens*kScoreStride*4));CK(cudaMalloc(&E1,32));CK(cudaMalloc(&E2,32));
  CK(cudaMemcpy(S,h.data(),ns*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(Q,q.data(),ns*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(C,cu.data(),nc*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(Wt,w.data(),N*4,cudaMemcpyHostToDevice));
  CK(cudaMemset(O1,0,nc*4));CK(cudaMemset(O2,0,nc*4));CK(cudaMemset(E1,255,32));CK(cudaMemset(E2,255,32));CK(cudaMemset(sc,255,kMaxTokens*kScoreStride*4));
  PlanF32 p{};p.src=S;p.src_norm=norm?Q:nullptr;p.cur=C;p.score_w=Wt;p.out=O1;p.error=E1;p.src_bytes=ns*4;p.src_norm_bytes=norm?ns*4:0;p.cur_bytes=nc*4;p.score_w_bytes=N*4;p.out_bytes=nc*4;p.error_bytes=32;
  p.src_s1=N;p.src_s2=size_t(N)*K;p.src_norm_s1=norm?N:0;p.src_norm_s2=norm?size_t(N)*K:0;p.cur_s1=N;p.out_s1=N;p.eps=1e-5f;p.cols=N;p.depth=K;p.width=W;
  auto p2=p;p2.out=O2;p2.error=E2; float t1=0,t2=0; auto tm=[&](auto f){std::vector<float>r;for(int i=0;i<41;++i){CK(cudaEventRecord(a,s));f();CK(cudaEventRecord(b,s));CK(cudaStreamSynchronize(s));float ms;CK(cudaEventElapsedTime(&ms,a,b));r.push_back(ms*1e3f);}std::sort(r.begin(),r.end());return r[20];};
  t1=tm([&]{CK(launch("1",p,s));}); t2=tm([&]{CK(launch_split(p2,sc,s));});
  std::vector<float>x(nc),y(nc);std::vector<uint32_t>e(8),f(8);CK(cudaMemcpy(x.data(),O1,nc*4,cudaMemcpyDeviceToHost));CK(cudaMemcpy(y.data(),O2,nc*4,cudaMemcpyDeviceToHost));CK(cudaMemcpy(e.data(),E1,32,cudaMemcpyDeviceToHost));CK(cudaMemcpy(f.data(),E2,32,cudaMemcpyDeviceToHost));
  bool ok=true;for(int t=0;t<W;++t){ok&=(e[t]!=0)==(f[t]!=0); if(!e[t])ok&=!memcmp(&x[size_t(t)*N],&y[size_t(t)*N],N*4);} if(poison)ok&=e[poison==1?0:1]==1; ++cases;fails+=!ok;
  if(!K31_RMS_MUT&&(!ok||(W==3&&K!=2)))printf("norm=%d K=%d W=%d poison=%d  one-block %.1f us  split %.1f us  %s\n",norm,K,W,poison,t1,t2,ok?"same":"DIFF");
  for(void*z:{(void*)S,(void*)Q,(void*)C,(void*)Wt,(void*)O1,(void*)O2,(void*)sc,(void*)E1,(void*)E2})cudaFree(z);}
 printf("mutant=%d cases=%d fails=%d -> %s\n",K31_RMS_MUT,cases,fails,fails?"FAIL":"PASS"); return fails!=0; }
