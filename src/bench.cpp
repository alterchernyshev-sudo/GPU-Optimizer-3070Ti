#include "gpuopt.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
void ck(cudaError_t c,const char* s){if(c!=cudaSuccess)throw std::runtime_error(std::string(s)+": "+cudaGetErrorString(c));}
struct Buf{void* p=nullptr;explicit Buf(size_t n){ck(cudaMalloc(&p,n),"allocate");}~Buf(){if(p)cudaFree(p);}Buf(const Buf&)=delete;};
std::string esc(const std::string& s){
 std::string r;for(unsigned char c:s){
  if(c=='"'||c=='\\'){r+='\\';r+=char(c);}
  else if(c<32){r+=' ';}
  else r+=char(c);
 }return r;
}
const char* name(gpuopt_precision p){
 const char* a[]={"FP32","TF32","FP16","BF16","INT8"};return a[int(p)];
}
std::vector<int8_t> data(size_t n,uint32_t seed){
 std::vector<int8_t> v(n);for(size_t i=0;i<n;++i){seed=1664525u*seed+1013904223u;v[i]=int8_t(int((seed>>16)%7)-3);}
 return v;
}
void upload(const std::vector<int8_t>& v, gpuopt_precision p,void* dst){
 if(p==GPUOPT_INT8){ck(cudaMemcpy(dst,v.data(),v.size(),cudaMemcpyHostToDevice),"copy INT8");return;}
 if(p==GPUOPT_FP32||p==GPUOPT_TF32){
  std::vector<float> f(v.begin(),v.end());ck(cudaMemcpy(dst,f.data(),4*f.size(),cudaMemcpyHostToDevice),"copy FP32");return;
 }
 // All fixed integer test inputs are exactly representable in both formats.
 static const uint16_t f16[]={0xc200,0xc000,0xbc00,0,0x3c00,0x4000,0x4200};
 static const uint16_t bf16[]={0xc040,0xc000,0xbf80,0,0x3f80,0x4000,0x4040};
 std::vector<uint16_t> f(v.size());
 for(size_t i=0;i<v.size();i++)f[i]=(p==GPUOPT_FP16?f16:bf16)[int(v[i])+3];
 ck(cudaMemcpy(dst,f.data(),2*f.size(),cudaMemcpyHostToDevice),"copy 16-bit");
}
struct Shape{uint64_t m,n,k;};
bool check_ref(Shape s,const std::vector<int8_t>& a,const std::vector<int8_t>& b,const void* d,gpuopt_precision p) {
 std::vector<uint32_t> samples(size_t(s.m*s.n));ck(cudaMemcpy(samples.data(),d,samples.size()*4,cudaMemcpyDeviceToHost),"read result");
 // Exact reference, independently calculated for a fixed spread of 32 output entries.
 for(uint64_t j=0;j<32;++j){
  uint64_t row=(j*97+11)%s.m,col=(j*193+7)%s.n;
  int64_t x=0;for(uint64_t t=0;t<s.k;t++)x+=int(a[row*s.k+t])*int(b[t*s.n+col]);
  if(p==GPUOPT_INT8){int32_t y;std::memcpy(&y,&samples[row*s.n+col],4);if(int64_t(y)!=x)return false;}
  else{float y;std::memcpy(&y,&samples[row*s.n+col],4);if(!std::isfinite(y)||y!=float(x)){std::cerr<<"mismatch "<<name(p)<<" ["<<row<<","<<col<<"] expected="<<x<<" actual="<<y<<"\n";return false;}}
 }return true;
}
int main(int argc,char** argv){
 bool full=false;std::string label="stock";unsigned candidates=6;
 for(int i=1;i<argc;i++){
  std::string a=argv[i];
  if(a=="--full")full=true;
  else if(a=="--label"&&i+1<argc){label=argv[++i];if(label!="stock"&&label!="unlocked-external"){std::cerr<<"Invalid label\n";return 2;}}
  else if(a=="--candidates"&&i+1<argc){try{size_t pos=0;auto num=std::stoul(argv[++i],&pos);if(pos!=std::string(argv[i]).size()||num<1||num>16)throw std::invalid_argument("range");candidates=unsigned(num);}catch(...){std::cerr<<"Invalid candidates\n";return 2;}}
  else{std::cerr<<"Usage: gpuopt_bench [--full] [--label stock|unlocked-external] [--candidates 1..16]\n";return 2;}
 }
 try{
  int dev=0;ck(cudaGetDevice(&dev),"get device");
  cudaDeviceProp prop;ck(cudaGetDeviceProperties(&prop,dev),"properties");
  int drv=0,rt=0;ck(cudaDriverGetVersion(&drv),"driver version");ck(cudaRuntimeGetVersion(&rt),"runtime version");
  char pci[32];ck(cudaDeviceGetPCIBusId(pci,sizeof(pci),dev),"PCI address");
  std::cout<<"{\"type\":\"metadata\",\"version\":\"0.2.0\",\"label\":\""<<label<<"\",\"gpu\":\""<<esc(prop.name)<<"\",\"pci\":\""<<pci<<"\",\"sm\":"<<prop.multiProcessorCount<<",\"cc\":\""<<prop.major<<"."<<prop.minor<<"\",\"vram\":"<<prop.totalGlobalMem<<",\"cuda_driver\":"<<drv<<",\"cuda_runtime\":"<<rt<<",\"candidates\":"<<candidates<<",\"workspace\":33554432,\"suite\":\""<<(full?"full":"quick")<<"\"}\n";
  gpuopt_context* raw=nullptr;if(gpuopt_create(32ULL*1024*1024,candidates,&raw))throw std::runtime_error(gpuopt_last_error());
  std::unique_ptr<gpuopt_context,decltype(&gpuopt_destroy)> ctx(raw,&gpuopt_destroy);
  std::vector<Shape> shapes={{1024,1024,1024},{32,4096,4096}};
  if(full){shapes.push_back({2048,2048,2048});shapes.push_back({1,4096,4096});}
  int passed=0, unsupported=0, failures=0;
  for(auto s:shapes){
   auto ha=data(size_t(s.m*s.k),17),hb=data(size_t(s.k*s.n),31);
   for(int pi=0;pi<=4;pi++){
    auto p=gpuopt_precision(pi);
    size_t elem=pi<=1?4:pi<=3?2:1;
    std::cout<<std::fixed<<std::setprecision(6);
    std::string err;
    try{
     Buf a(ha.size()*elem),b(hb.size()*elem),d(size_t(s.m*s.n)*4);
     upload(ha,p,a.p);upload(hb,p,b.p);ck(cudaDeviceSynchronize(),"input upload sync");
     gpuopt_result base{},opt{},cached{};
     // Separate baseline call with one standard heuristic and no search.
     int rc=gpuopt_matmul(ctx.get(),p,s.m,s.n,s.k,a.p,b.p,d.p,0,&base);
     if(rc==-2){
      err=gpuopt_last_error();unsupported++;
      std::cout<<"{\"type\":\"result\",\"dtype\":\""<<name(p)<<"\",\"m\":"<<s.m<<",\"n\":"<<s.n<<",\"k\":"<<s.k<<",\"status\":\"baseline_unavailable\",\"reason\":\""<<esc(err)<<"\"}\n";continue;
     }
     if(rc!=0)throw std::runtime_error(gpuopt_last_error());
     if(!check_ref(s,ha,hb,d.p,p))throw std::runtime_error("baseline CPU reference mismatch");
     if(gpuopt_matmul(ctx.get(),p,s.m,s.n,s.k,a.p,b.p,d.p,1,&opt))throw std::runtime_error(gpuopt_last_error());
     if(!check_ref(s,ha,hb,d.p,p))throw std::runtime_error("selected CPU reference mismatch");
     // Confirm cache replay on identical input.
     if(gpuopt_matmul(ctx.get(),p,s.m,s.n,s.k,a.p,b.p,d.p,1,&cached))throw std::runtime_error(gpuopt_last_error());
     if(!cached.cache_hit||!check_ref(s,ha,hb,d.p,p))throw std::runtime_error("cache validation failed");
     // A second independent input validates the cached plan beyond calibration.
     auto changed=data(ha.size(),73);
     upload(changed,p,a.p);ck(cudaDeviceSynchronize(),"changed input upload sync");
     gpuopt_result changed_base{};
     if(gpuopt_matmul(ctx.get(),p,s.m,s.n,s.k,a.p,b.p,d.p,0,&changed_base)||!check_ref(s,changed,hb,d.p,p))throw std::runtime_error("changed-input baseline validation failed");
     if(gpuopt_matmul(ctx.get(),p,s.m,s.n,s.k,a.p,b.p,d.p,1,&cached))throw std::runtime_error(gpuopt_last_error());
     if(!cached.cache_hit||!check_ref(s,changed,hb,d.p,p))throw std::runtime_error("changed-input cache validation failed");
     double ops=2.0*double(s.m)*double(s.n)*double(s.k);
     double baseline=opt.baseline_ms,selected=opt.selected_ms;
     if(!(baseline>0&&selected>0))throw std::runtime_error("invalid timing");
     std::cout<<"{\"type\":\"result\",\"dtype\":\""<<name(p)<<"\",\"m\":"<<s.m<<",\"n\":"<<s.n<<",\"k\":"<<s.k
      <<",\"status\":\"ok\",\"stock_call_ms\":"<<base.baseline_ms<<",\"baseline_ms\":"<<baseline
      <<",\"selected_ms\":"<<selected<<",\"baseline_tops\":"<<ops/(baseline*1e9)
      <<",\"selected_tops\":"<<ops/(selected*1e9)<<",\"gain_pct\":"<<(baseline/selected-1)*100
      <<",\"returned\":"<<opt.algorithms_returned<<",\"verified\":"<<opt.algorithms_verified<<",\"selected_index\":"<<opt.selected_index
      <<",\"tuning_skipped\":"<<opt.tuning_skipped<<",\"reference_ok\":true,\"cache_ok\":true,\"changed_input_ok\":true}\n";
     passed++;
    }catch(const std::exception& e){
     failures++;std::cout<<"{\"type\":\"result\",\"dtype\":\""<<name(p)<<"\",\"m\":"<<s.m<<",\"n\":"<<s.n<<",\"k\":"<<s.k<<",\"status\":\"failed\",\"reason\":\""<<esc(e.what())<<"\"}\n";
     // Fail closed if numerical or runtime failure appears. Do not continue GPU stress.
     std::cout<<"{\"type\":\"summary\",\"passed\":"<<passed<<",\"unavailable\":"<<unsupported<<",\"failed\":"<<failures<<"}\n";
     return 1;
    }
   }
  }
  std::cout<<"{\"type\":\"summary\",\"passed\":"<<passed<<",\"unavailable\":"<<unsupported<<",\"failed\":"<<failures<<"}\n";
  return passed>0?0:1;
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}



