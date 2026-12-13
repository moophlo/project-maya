#include "fixture.hpp"
#include "runtime.hpp"
#include <hip/hip_runtime_api.h>
using namespace expert_test;
void check(hipError_t e){require(e==hipSuccess,hipGetErrorString(e));}
template<class T> T* alloc(size_t count){
    void* ptr; check(hipMalloc(&ptr,count*sizeof(T)));return static_cast<T*>(ptr);
}
// Exercise two tokens with different routing orders and a CPU-lane pick.
int main(int argc,char** argv) try {
    require(argc==4,"usage: routed-vulkan-check fixtureA fixtureB output");
    std::vector<Fixture> fs; append_expert(fs,argv[1]);append_expert(fs,argv[2]);
    auto& f=fs.front(); constexpr int rows=2;
    auto* blob=alloc<uint8_t>(2*f.weights.size()); auto* plan=alloc<unsigned long long>(16);
    auto* ids=alloc<int>(16); auto* x=alloc<float>(rows*f.dim);auto* part=alloc<float>(rows*8*f.dim);
    for(int i=0;i<2;++i){
        check(hipMemcpy(blob+i*f.weights.size(),fs[i].weights.data(),f.weights.size(),hipMemcpyHostToDevice));
        check(hipMemcpy(x+i*f.dim,f.input.data(),f.dim*sizeof(float),hipMemcpyHostToDevice));
    }
    int order[16]={11,22,33,0,0,0,0,0,33,11,22}; unsigned long long ptr[16]{};
    ptr[0]=ptr[9]=reinterpret_cast<unsigned long long>(blob);
    ptr[1]=ptr[10]=reinterpret_cast<unsigned long long>(blob+f.weights.size());
    check(hipMemcpy(plan,ptr,sizeof(ptr),hipMemcpyHostToDevice)); check(hipMemcpy(ids,order,sizeof(order),hipMemcpyHostToDevice));
    size_t off[]={f.offset[0],f.offset[1],f.offset[2]};
    require(maya::ds4::routed_vk::project(0,{blob,nullptr,nullptr},plan,x,f.dim,part,rows,3,f.dim,f.ff,f.gate_type,f.down_type,off,f.limit,nullptr),"unsupported");
    for(int j:{0,1,9,10}){
        std::vector<float> result(f.dim);check(hipMemcpy(result.data(),part+j*f.dim,f.dim*4,hipMemcpyDeviceToHost));
        save(std::string(argv[3])+"."+std::to_string(j),result.data(),f.dim);
    }
    maya::ds4::routed_vk::reset();
    check(hipFree(blob));check(hipFree(plan));check(hipFree(ids));check(hipFree(x));check(hipFree(part));
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
