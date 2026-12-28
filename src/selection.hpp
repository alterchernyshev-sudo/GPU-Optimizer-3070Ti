#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
namespace gpuopt {
struct Candidate { unsigned index; double ms; bool verified; };
inline double median(std::vector<double> a) {
 if(a.empty()) throw std::invalid_argument("empty timing");
 for(double x:a) if(!std::isfinite(x)||x<=0) throw std::invalid_argument("invalid timing");
 std::sort(a.begin(),a.end());
 return a.size()%2?a[a.size()/2]:(a[a.size()/2-1]+a[a.size()/2])/2;
}
inline Candidate select(const Candidate& baseline,const std::vector<Candidate>& choices,double gain=0.05) {
 if(!baseline.verified||!std::isfinite(baseline.ms)||baseline.ms<=0||gain<0||gain>=1)
  throw std::invalid_argument("invalid baseline");
 Candidate best=baseline;
 for(const auto& x:choices)
  if(x.verified && std::isfinite(x.ms)&&x.ms>0 && x.ms<best.ms) best=x;
 // Require a nontrivial gain relative to baseline, not merely fastest noisy sample.
 return (best.ms<=baseline.ms*(1.0-gain))?best:baseline;
}
inline size_t bytes(uint64_t rows,uint64_t cols,size_t elem) {
 if(!rows||!cols||!elem||rows>SIZE_MAX/cols||rows*cols>SIZE_MAX/elem)
  throw std::invalid_argument("invalid dimensions or overflow");
 return static_cast<size_t>(rows*cols)*elem;
}
inline uint32_t alignment(const void* p) {
 auto v=reinterpret_cast<uintptr_t>(p); if(!v) throw std::invalid_argument("null pointer");
 uint32_t a=1; while(a<256 && !(v & a)) a*=2; return a;
}
}
