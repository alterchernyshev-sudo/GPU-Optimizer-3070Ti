#include "gpuopt.h"
#include "selection.hpp"
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include <memory>
#include <stdexcept>

namespace {
thread_local std::string last_error;
struct Unsupported : std::runtime_error {using std::runtime_error::runtime_error;};
void cu(cudaError_t s,const char* where) {
 if(s!=cudaSuccess) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(s));
}
void lt(cublasStatus_t s,const char* where) {
 if(s!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(where)+": cublas status "+std::to_string(int(s)));
}
struct Buffer {
 void* p=nullptr;
 explicit Buffer(size_t n=0) {if(n) cu(cudaMalloc(&p,n),"cudaMalloc");}
 ~Buffer(){if(p) cudaFree(p);}
 Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
};
struct Stream {
 cudaStream_t s=nullptr;
 Stream(){cu(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"cudaStreamCreate");}
 ~Stream(){if(s) cudaStreamDestroy(s);}
};
struct Event {
 cudaEvent_t e=nullptr;
 Event(){cu(cudaEventCreate(&e),"cudaEventCreate");}
 ~Event(){if(e) cudaEventDestroy(e);}
};
struct Handle {
 cublasLtHandle_t h=nullptr;
 Handle(){lt(cublasLtCreate(&h),"cublasLtCreate");}
 ~Handle(){if(h)cublasLtDestroy(h);}
};
struct Desc {
 cublasLtMatmulDesc_t d=nullptr;
 Desc(cublasComputeType_t compute,cudaDataType_t scale){lt(cublasLtMatmulDescCreate(&d,compute,scale),"matmul descriptor");}
 ~Desc(){if(d)cublasLtMatmulDescDestroy(d);}
};
struct Layout {
 cublasLtMatrixLayout_t d=nullptr;
 Layout(cudaDataType_t t,uint64_t r,uint64_t c){
  lt(cublasLtMatrixLayoutCreate(&d,t,r,c,static_cast<int64_t>(c)),"matrix layout");
  cublasLtOrder_t order=CUBLASLT_ORDER_ROW;
  auto ret=cublasLtMatrixLayoutSetAttribute(d,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order));
  if(ret!=CUBLAS_STATUS_SUCCESS){cublasLtMatrixLayoutDestroy(d);d=nullptr;lt(ret,"row-major layout");}
 }
 ~Layout(){if(d)cublasLtMatrixLayoutDestroy(d);}
};
struct Preference {
 cublasLtMatmulPreference_t p=nullptr;
 Preference(){lt(cublasLtMatmulPreferenceCreate(&p),"preference");}
 ~Preference(){if(p)cublasLtMatmulPreferenceDestroy(p);}
 template<class T>void set(cublasLtMatmulPreferenceAttributes_t a,T v){
  lt(cublasLtMatmulPreferenceSetAttribute(p,a,&v,sizeof(v)),"preference attribute");
 }
};
struct TypeSpec{cudaDataType_t input,output,scale;cublasComputeType_t compute;size_t in_bytes;};
TypeSpec spec(gpuopt_precision p) {
 switch(p){
 case GPUOPT_FP32:return {CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUBLAS_COMPUTE_32F_PEDANTIC,4};
 case GPUOPT_TF32:return {CUDA_R_32F,CUDA_R_32F,CUDA_R_32F,CUBLAS_COMPUTE_32F_FAST_TF32,4};
 case GPUOPT_FP16:return {CUDA_R_16F,CUDA_R_32F,CUDA_R_32F,CUBLAS_COMPUTE_32F,2};
 case GPUOPT_BF16:return {CUDA_R_16BF,CUDA_R_32F,CUDA_R_32F,CUBLAS_COMPUTE_32F,2};
 case GPUOPT_INT8:return {CUDA_R_8I,CUDA_R_32I,CUDA_R_32I,CUBLAS_COMPUTE_32I,1};
 default:throw std::invalid_argument("unsupported precision");
 }
}
using Key=std::tuple<int,uint64_t,uint64_t,uint64_t,uint32_t,uint32_t,uint32_t>;
struct Plan {cublasLtMatmulAlgo_t baseline{}, selected{};gpuopt_result profile{};};
bool overlap(const void* a,size_t as,const void* b,size_t bs) {
 auto x=reinterpret_cast<uintptr_t>(a), y=reinterpret_cast<uintptr_t>(b);
 if(x<=y)return y-x<as;return x-y<bs;
}
void verify_ptr(const void* p,int dev) {
 cudaPointerAttributes a;
 cu(cudaPointerGetAttributes(&a,p),"pointer attributes");
 if(a.type!=cudaMemoryTypeDevice||a.device!=dev) throw std::invalid_argument("expected device allocation on context GPU");
}
}
struct gpuopt_context {
 int device=0;
 Handle handle; Stream stream; Buffer workspace;
 const uint64_t workspace_bytes;const uint32_t limit;
 std::map<Key,Plan> cache;
 std::mutex mu;
 gpuopt_context(uint64_t ws,uint32_t count):workspace(ws),workspace_bytes(ws),limit(count) {
  cu(cudaGetDevice(&device),"cudaGetDevice");
 }
};
extern "C" GPUOPT_API const char* gpuopt_last_error(void){return last_error.c_str();}
extern "C" GPUOPT_API int gpuopt_create(uint64_t ws,uint32_t count,gpuopt_context** out) {
 last_error.clear();
 if(!out){last_error="null context output";return -1;}
 *out=nullptr;
 try{
  if(ws>128ULL*1024*1024||count<1||count>16)throw std::invalid_argument("workspace/candidate limit");
  *out=new gpuopt_context(ws,count);return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
extern "C" GPUOPT_API void gpuopt_destroy(gpuopt_context* ctx){delete ctx;}

extern "C" GPUOPT_API int gpuopt_matmul(gpuopt_context* ctx,gpuopt_precision precision,
 uint64_t m,uint64_t n,uint64_t k,const void* a,const void* b,void* d,int tune,gpuopt_result* result){
 last_error.clear();if(result)*result={};
 try{
  if(!ctx||!a||!b||!d)throw std::invalid_argument("null context/buffer");
  if(tune!=0&&tune!=1)throw std::invalid_argument("invalid tuning mode");
  std::lock_guard<std::mutex> lock(ctx->mu);
  int device;cu(cudaGetDevice(&device),"cudaGetDevice");
  if(device!=ctx->device)throw std::invalid_argument("context GPU is not current");
  auto ts=spec(precision);
  size_t ba=gpuopt::bytes(m,k,ts.in_bytes),bb=gpuopt::bytes(k,n,ts.in_bytes),bd=gpuopt::bytes(m,n,4);
  if(m>INT32_MAX||n>INT32_MAX||k>INT32_MAX)throw std::invalid_argument("matrix dimension exceeds supported bound");
  if(overlap(a,ba,d,bd)||overlap(b,bb,d,bd))throw std::invalid_argument("output aliases input");
  verify_ptr(a,device); verify_ptr(b,device); verify_ptr(d,device);
  auto aa=gpuopt::alignment(a),ab=gpuopt::alignment(b),ad=gpuopt::alignment(d);
  Key key={int(precision),m,n,k,aa,ab,ad};
  Desc desc(ts.compute,ts.scale);
  Layout la(ts.input,m,k),lb(ts.input,k,n),ld(ts.output,m,n);
  Preference pref;
  pref.set(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,ctx->workspace_bytes);
  pref.set(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,aa);
  pref.set(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,ab);
  pref.set(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,ad);
  pref.set(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,ad);
  // Restrict reductions to full compute precision or no split-reduction.
  pref.set(CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
      uint32_t(CUBLASLT_REDUCTION_SCHEME_INPLACE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE));
  const float af=1,bf=0;const int32_t ai=1,bi=0;
  const void* alpha=precision==GPUOPT_INT8?static_cast<const void*>(&ai):static_cast<const void*>(&af);
  const void* beta=precision==GPUOPT_INT8?static_cast<const void*>(&bi):static_cast<const void*>(&bf);
  auto run=[&](const cublasLtMatmulAlgo_t& algo,void* out){
   return cublasLtMatmul(ctx->handle.h,desc.d,alpha,a,la.d,b,lb.d,beta,out,ld.d,out,ld.d,
     &algo,ctx->workspace.p,ctx->workspace_bytes,ctx->stream.s);
  };
  auto time=[&](const cublasLtMatmulAlgo_t& algo,void* out)->double{
   lt(run(algo,out),"warmup");cu(cudaStreamSynchronize(ctx->stream.s),"warmup sync");
   Event start,stop; std::vector<double> samples;
   for(int i=0;i<3;i++){
    cu(cudaEventRecord(start.e,ctx->stream.s),"event start");
    lt(run(algo,out),"matmul");
    cu(cudaEventRecord(stop.e,ctx->stream.s),"event stop");
    cu(cudaEventSynchronize(stop.e),"event synchronize");
    float ms=0;cu(cudaEventElapsedTime(&ms,start.e,stop.e),"event elapsed");
    samples.push_back(ms);
   }return gpuopt::median(samples);
  };
  auto found=ctx->cache.find(key);
  if(tune&&found!=ctx->cache.end()){
   lt(run(found->second.selected,d),"cached matmul");cu(cudaStreamSynchronize(ctx->stream.s),"cached sync");
   if(result){*result=found->second.profile;result->cache_hit=1;}
   return 0;
  }
  std::vector<cublasLtMatmulHeuristicResult_t> algos(tune?ctx->limit:1);int count=0;
  const auto hstatus=cublasLtMatmulAlgoGetHeuristic(ctx->handle.h,desc.d,la.d,lb.d,ld.d,ld.d,pref.p,
       int(algos.size()),algos.data(),&count);
  if(hstatus==CUBLAS_STATUS_NOT_SUPPORTED)throw Unsupported("unsupported layout/precision");
  lt(hstatus,"heuristics");
  int first=-1;
  for(int i=0;i<count;i++)if(algos[i].state==CUBLAS_STATUS_SUCCESS&&algos[i].workspaceSize<=ctx->workspace_bytes){first=i;break;}
  if(first<0)throw Unsupported("no supported cuBLASLt algorithm for shape/precision");
  Plan p{};p.baseline=p.selected=algos[first].algo;
  p.profile.algorithms_returned=static_cast<uint32_t>(count);
  p.profile.selected_index=static_cast<uint32_t>(first);
  // For larger outputs avoid excessive validation copies; still run standard heuristic.
  if(!tune||bd>64ULL*1024*1024||count==1){
   p.profile.baseline_ms=p.profile.selected_ms=time(p.baseline,d);
   p.profile.tuning_skipped=1;
  }else{
   // All candidates write to caller output; input buffers are untouched, beta=0.
   // Full bitwise equality to the baseline on this input is required.
   // Cache only within this context (no stale opaque CUDA algorithm across versions).
   std::vector<unsigned char> ref(bd),candidate(bd);
   p.profile.baseline_ms=time(p.baseline,d);
   cu(cudaMemcpy(ref.data(),d,bd,cudaMemcpyDeviceToHost),"reference readback");
   p.profile.algorithms_verified=1;
   std::vector<gpuopt::Candidate> choices;
   for(int i=first+1;i<count;i++){
    if(algos[i].state!=CUBLAS_STATUS_SUCCESS||algos[i].workspaceSize>ctx->workspace_bytes)continue;
    // Reject unsupported launch, but fail closed on any potentially fatal execution error.
    auto s=run(algos[i].algo,d);if(s==CUBLAS_STATUS_NOT_SUPPORTED)continue;lt(s,"candidate probe");
    cu(cudaStreamSynchronize(ctx->stream.s),"candidate probe sync");
    cu(cudaMemcpy(candidate.data(),d,bd,cudaMemcpyDeviceToHost),"candidate readback");
    if(candidate!=ref)continue;
    double ms=time(algos[i].algo,d);
    // Validate again after repeated launches (reject nondeterministic candidates on this sample).
    cu(cudaMemcpy(candidate.data(),d,bd,cudaMemcpyDeviceToHost),"candidate repeat readback");
    if(candidate!=ref)continue;
    choices.push_back({static_cast<unsigned>(i),ms,true});p.profile.algorithms_verified++;
   }
   // Re-measure baseline after candidates to reduce drift; conservative comparison uses faster baseline.
   double baseline2=time(p.baseline,d);
   p.profile.baseline_ms=std::min(p.profile.baseline_ms,baseline2);
   auto selected=gpuopt::select({static_cast<unsigned>(first),p.profile.baseline_ms,true},choices);
   p.profile.selected_index=selected.index;p.profile.selected_ms=selected.ms;p.selected=algos[selected.index].algo;
   // Final independent recheck on calibration input.
   double selected2=time(p.selected,d);
   cu(cudaMemcpy(candidate.data(),d,bd,cudaMemcpyDeviceToHost),"selected readback");
   p.profile.selected_ms=selected2;
   double baseline3=time(p.baseline,d);
   p.profile.baseline_ms=std::min(p.profile.baseline_ms,baseline3);
   if(candidate!=ref||p.profile.selected_index==static_cast<uint32_t>(first)||selected2>p.profile.baseline_ms*0.95){p.selected=p.baseline;p.profile.selected_index=static_cast<uint32_t>(first);p.profile.selected_ms=p.profile.baseline_ms;}
  }
  lt(run(p.selected,d),"final matmul");cu(cudaStreamSynchronize(ctx->stream.s),"final sync");
  if(tune){if(ctx->cache.size()>=128)ctx->cache.clear();ctx->cache.emplace(key,p);}
  if(result)*result=p.profile;
  return 0;
 }catch(const Unsupported& e){last_error=e.what();return -2;}catch(const std::exception& e){last_error=e.what();return -1;}
}
