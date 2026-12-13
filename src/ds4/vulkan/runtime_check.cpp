#include "fixture.hpp"
#include "runtime.hpp"
#include <cstring>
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
    auto* blob=alloc<uint8_t>(2*f.weights.size()); auto* plan=alloc<unsigned long long>(16*8);
    auto* x=alloc<float>(16*f.dim);auto* part=alloc<float>(16*8*f.dim);
    for(int i=0;i<2;++i){
        check(hipMemcpy(blob+i*f.weights.size(),fs[i].weights.data(),f.weights.size(),hipMemcpyHostToDevice));
        check(hipMemcpy(x+i*f.dim,f.input.data(),f.dim*sizeof(float),hipMemcpyHostToDevice));
    }
    hipStream_t stream=nullptr;
    check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    check(hipMemsetAsync(part,0x71,rows*8*f.dim*sizeof(float),stream));
    unsigned long long ptr[16]{};
    ptr[0]=ptr[9]=reinterpret_cast<unsigned long long>(blob);
    ptr[1]=ptr[10]=reinterpret_cast<unsigned long long>(blob+f.weights.size());
    check(hipMemcpy(plan,ptr,sizeof(ptr),hipMemcpyHostToDevice));
    size_t off[]={f.offset[0],f.offset[1],f.offset[2]};
    require(maya::ds4::routed_vk::project(0,{blob,nullptr,nullptr},plan,x,f.dim,part,rows,3,f.dim,f.ff,f.gate_type,f.down_type,off,f.limit,stream),"unsupported");
    check(hipStreamSynchronize(stream));
    for(int j:{0,1,9,10}){
        std::vector<float> result(f.dim);check(hipMemcpy(result.data(),part+j*f.dim,f.dim*4,hipMemcpyDeviceToHost));
        save(std::string(argv[3])+"."+std::to_string(j),result.data(),f.dim);
    }
    // Replace both blobs at the same device addresses. A route must immediately
    // see new weights. A CPU-routed lane must keep its sentinel.
    std::array<std::vector<float>,2> first;
    for(int i=0;i<2;++i){
        first[i].resize(f.dim);
        check(hipMemcpy(first[i].data(),part+i*f.dim,f.dim*4,hipMemcpyDeviceToHost));
        check(hipMemcpyAsync(blob+i*f.weights.size(),fs[1-i].weights.data(),
                             f.weights.size(),hipMemcpyHostToDevice,stream));
    }
    require(maya::ds4::routed_vk::project(0,{blob,nullptr,nullptr},plan,x,f.dim,part,rows,3,f.dim,f.ff,
                                          f.gate_type,f.down_type,off,f.limit,stream),"unsupported swap");
    std::vector<uint32_t> result(rows*8*f.dim);
    check(hipMemcpyAsync(result.data(),part,result.size()*4,hipMemcpyDeviceToHost,stream));
    check(hipStreamSynchronize(stream));
    for(int slot: {0,1,9,10}){
        int expected=(slot==0 || slot==9) ? 1:0;
        require(std::memcmp(result.data()+slot*f.dim,first[expected].data(),f.dim*4)==0,"stale weights after slot reuse");
    }
    for(int slot: {2,3,4,5,6,7,8,11,12,13,14,15})
        for(unsigned j=0;j<f.dim;++j)require(result[slot*f.dim+j]==0x71717171u,"write into CPU or padding lane");
    // Distinct activation rows must agree with the corresponding single-row
    // calls, including a nontrivial routed lane order in the second row.
    auto second=f.input;
    for(size_t j=0;j<second.size();++j)second[j]*=(j%3==0 ? -0.375f:1.75f);
    check(hipMemcpyAsync(x+f.dim,second.data(),f.dim*sizeof(float),hipMemcpyHostToDevice,stream));
    auto compute=[&](const unsigned long long* pp,const float* xx,float* out,int n,int k=3){
        require(maya::ds4::routed_vk::project(0,{blob,nullptr,nullptr},pp,xx,f.dim,out,n,k,f.dim,f.ff,
                                              f.gate_type,f.down_type,off,f.limit,stream),"unsupported rows");
    };
    compute(plan,x,part,2);
    std::vector<uint32_t> batched(result.size());
    check(hipMemcpyAsync(batched.data(),part,result.size()*4,hipMemcpyDeviceToHost,stream));
    compute(plan,x,part,1);
    compute(plan+8,x+f.dim,part+8*f.dim,1);
    check(hipMemcpyAsync(result.data(),part,result.size()*4,hipMemcpyDeviceToHost,stream));
    check(hipStreamSynchronize(stream));
    require(result==batched,"different single-row and multi-row routed output");
    // Exercise the last wave lane and the serial path used above 32 picks.
    for (int n : {8, 9}) {
        const int picks = 4;
        std::vector<unsigned long long> addresses(n * 8);
        for (int row = 0; row < n; ++row) {
            const auto& input = row % 2 ? second : f.input;
            check(hipMemcpyAsync(x + row*f.dim, input.data(), f.dim*4, hipMemcpyHostToDevice, stream));
            addresses[row*8] = ptr[row%2];
            addresses[row*8 + 3] = ptr[(row+1)%2];
        }
        check(hipMemcpyAsync(plan, addresses.data(), addresses.size()*sizeof(addresses[0]), hipMemcpyHostToDevice, stream));
        std::vector<uint32_t> actual(n*8*f.dim), reference(actual.size());
        check(hipMemsetAsync(part, 0x71, actual.size()*4, stream));
        compute(plan, x, part, n, picks);
        check(hipMemcpyAsync(actual.data(), part, actual.size()*4, hipMemcpyDeviceToHost, stream));
        check(hipMemsetAsync(part, 0x71, actual.size()*4, stream));
        for (int row = 0; row < n; ++row)
            compute(plan + row*8, x + row*f.dim, part + row*8*f.dim, 1, picks);
        check(hipMemcpyAsync(reference.data(), part, reference.size()*4, hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
        require(actual == reference, "routing across wave boundary changed expert output");
    }
    check(hipStreamDestroy(stream));
    maya::ds4::routed_vk::reset();
    check(hipFree(blob));check(hipFree(plan));check(hipFree(x));check(hipFree(part));
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
