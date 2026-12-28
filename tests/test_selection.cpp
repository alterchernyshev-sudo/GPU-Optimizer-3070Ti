#include "selection.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <iostream>
int main(){
 using namespace gpuopt;
 assert(median({3,1,2})==2);assert(median({4,2,1,3})==2.5);
 auto base=Candidate{0,10,true};
 auto win=select(base,{{1,6,false},{2,8,true},{3,7,true}});
 assert(win.index==3);assert(select(base,{{1,9.7,true}}).index==0);
 assert(select(base,{{1,-1,true},{2,NAN,true},{3,INFINITY,true}}).index==0);
 assert(bytes(1024,2048,4)==8388608);
 bool bad=false;try{bytes(UINT64_MAX,2,4);}catch(...){bad=true;}assert(bad);
 bad=false;try{bytes(0,4,4);}catch(...){bad=true;}assert(bad);
 assert(alignment(reinterpret_cast<void*>(256))==256);
 assert(alignment(reinterpret_cast<void*>(8))==8);
 assert(alignment(reinterpret_cast<void*>(3))==1);
 bad=false;try{median({0});}catch(...){bad=true;}assert(bad);
 std::cout<<"PASS: 11 selection/validation checks\n";
}

