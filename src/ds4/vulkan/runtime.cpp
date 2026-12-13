#include "runtime.hpp"
#include "common.hpp"
#include <hip/hip_runtime_api.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace maya::ds4::routed_vk {
namespace {
using namespace expert_vk;
constexpr U32 maxPicks = 8, maxRows = 16, slots = 16, dim = 5120, ff = 2304;
constexpr U32 blocks = dim*ff/256, groups = blocks*8, slotBytes = blocks*74*3;
constexpr U32 input = maxPicks, xq = input+dim, hidden = xq+dim+dim/32,
              hq = hidden+ff, down = hq+ff+ff/32, stride = down+dim;
constexpr auto stage = vk::ShaderStageFlagBits::eCompute;
void hipCheck(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
auto& mutex() { static std::mutex m; return m; }
struct Slot { int layer=-1, id=-1; U32 gate=0, down=0; uint64_t stamp=0; };
struct Engine {
    vk::UniqueInstance instance;
    vk::PhysicalDevice gpu;
    vk::UniqueDevice dev;
    vk::Queue queue;
    std::unique_ptr<Buffer> original, resident, tables, scratch;
    vk::UniqueDescriptorSetLayout desc;
    vk::UniquePipelineLayout layout;
    vk::UniqueDescriptorPool pool;
    std::vector<vk::DescriptorSet> sets;
    vk::UniqueShaderModule shader;
    vk::UniqueCommandPool commandPool;
    vk::CommandBuffer cmd;
    vk::UniqueFence fence;
    std::map<std::tuple<U32,U32,U32>,vk::UniquePipeline> kernels;
    std::array<Slot,slots> cache{};
    uint64_t tick=0,calls=0,tokenRows=0,picks=0,misses=0;
    explicit Engine(const std::string& bus) {
        vk::ApplicationInfo app("maya-ds4-routed",1,"maya",1,VK_API_VERSION_1_1);
        instance=vk::createInstanceUnique({{},&app});
        for (auto g: instance->enumeratePhysicalDevices()) if (pci_address(g)==bus) gpu=g;
        require(bool(gpu),"same PCI device unavailable in Vulkan");
        auto families=gpu.getQueueFamilyProperties();
        U32 family=0;
        while (family<families.size() && !(families[family].queueFlags & vk::QueueFlagBits::eCompute)) ++family;
        require(family<families.size(),"missing compute queue");
        float priority=1;
        vk::DeviceQueueCreateInfo qinfo({},family,1,&priority);
        vk::PhysicalDeviceShaderIntegerDotProductFeaturesKHR dot;
        vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT size;
        dot.shaderIntegerDotProduct=true; size.subgroupSizeControl=true; size.computeFullSubgroups=true; dot.pNext=&size;
        const char* extensions[]={VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME,VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME};
        vk::DeviceCreateInfo info({},1,&qinfo,0,nullptr,2,extensions); info.pNext=&dot;
        dev=gpu.createDeviceUnique(info); queue=dev->getQueue(family,0);
        original=std::make_unique<Buffer>(*dev,gpu,maxPicks*slotBytes,true);
        resident=std::make_unique<Buffer>(*dev,gpu,slots*slotBytes);
        auto book=mixedCodebooks(*std::make_unique<QuartetTables>());
        tables=std::make_unique<Buffer>(*dev,gpu,book.size()*4);
        std::memcpy(tables->ptr,book.data(),book.size()*4);
        scratch=std::make_unique<Buffer>(*dev,gpu,maxPicks*stride*4);
        std::array<vk::DescriptorSetLayoutBinding,3> bindings;
        for (U32 i=0;i<3;++i) bindings[i]=vk::DescriptorSetLayoutBinding(i,storage,1,stage);
        desc=dev->createDescriptorSetLayoutUnique({{},bindings});
        vk::PushConstantRange range(stage,0,sizeof(Params));
        layout=dev->createPipelineLayoutUnique({{},*desc,range});
        vk::DescriptorPoolSize ps(storage,6); pool=dev->createDescriptorPoolUnique({{},2,ps});
        std::array<vk::DescriptorSetLayout,2> layouts{*desc,*desc}; sets=dev->allocateDescriptorSets({*pool,layouts});
        for (U32 set=0;set<2;++set) {
            const vk::Buffer handles[]={set?*original->buffer:*resident->buffer,*tables->buffer,set?*resident->buffer:*scratch->buffer};
            for (U32 i=0;i<3;++i) {
                vk::DescriptorBufferInfo b(handles[i],0,VK_WHOLE_SIZE);
                dev->updateDescriptorSets(vk::WriteDescriptorSet(sets[set],i,0,1,storage,nullptr,&b),{});
            }
        }
        const fs::path spv=MAYA_ROUTED_SPV;
        auto code=load<U32>(spv,fs::file_size(spv)/4);
        shader=dev->createShaderModuleUnique({{},code.size()*4,code.data()});
        commandPool=dev->createCommandPoolUnique({vk::CommandPoolCreateFlagBits::eResetCommandBuffer,family});
        cmd=dev->allocateCommandBuffers({*commandPool,vk::CommandBufferLevel::ePrimary,1}).front();
        fence=dev->createFenceUnique({});
        std::fprintf(stderr,"routed-vulkan device=%s slots=%u resident_MiB=%.1f\n",bus.c_str(),slots,slots*slotBytes/1048576.);
    }
    vk::Pipeline kernel(U32 op,U32 fmt,U32 cols) {
        auto key=std::make_tuple(op,fmt,cols);
        auto it=kernels.find(key); if(it!=kernels.end()) return *it->second;
        const bool projection=op==1 || op==3;
        const std::array<U32,20> data={op,fmt,op==0?32u:256u,projection?8u:1u,
            0,1,1,1,1,(projection && fmt==29)?162u:1u,0,cols,32,0,0,1,1,2,1,1};
        std::array<vk::SpecializationMapEntry,20> map;
        for(U32 i=0;i<map.size();++i) map[i]=vk::SpecializationMapEntry(i,i*4,4);
        vk::SpecializationInfo spec(map.size(),map.data(),sizeof(data),data.data());
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup(32);
        vk::PipelineShaderStageCreateInfo ss(vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroupsEXT,stage,*shader,"main",&spec);
        ss.pNext=&subgroup;
        auto p=dev->createComputePipelineUnique({},{{},ss,*layout}).value;
        return *kernels.emplace(key,std::move(p)).first->second;
    }
    void dispatch(U32 op,U32 fmt,U32 cols,Params p,U32 nx,U32 ny) {
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute,kernel(op,fmt,cols));
        cmd.pushConstants(*layout,stage,0,sizeof(p),&p); cmd.dispatch(nx,ny,1);
    }
    void barrier() { cmd.pipelineBarrier(compute,compute,{},vk::MemoryBarrier(writeAccess,readAccess|writeAccess),{},{}); }
    void row(int layer,const int* ids,const unsigned long long* ptrs,const float* x,float* out,U32 k,
             U32 tg,U32 td,const size_t off[3],float limit,hipStream_t stream) {
        const U32 raw[]={0,blocks*block_size(tg),blocks*block_size(tg)*2};
        const U32 packed[]={0,blocks*(tg==29?74:block_size(tg)),blocks*(tg==29?74:block_size(tg))*2};
        U32 active=0, missing=0;
        std::array<U32,maxPicks> compact{}, index{}, fill{};
        ++tick;
        // Reserve every hit first so an incoming expert cannot evict this token's operands.
        for(U32 i=0;i<k;++i) if(ptrs[i]) {
            U32 j=0; for(;j<slots;++j) if(cache[j].layer==layer && cache[j].id==ids[i] && cache[j].gate==tg && cache[j].down==td) break;
            compact[active]=i; index[active++]=j; if(j<slots) cache[j].stamp=tick;
        }
        if(!active) return;
        auto* host=static_cast<U32*>(scratch->ptr);
        hipCheck(hipMemcpyAsync(host+input,x,dim*4,hipMemcpyDeviceToHost,stream));
        for(U32 a=0;a<active;++a) {
            if(index[a]==slots) {
                const U32 j=U32(std::min_element(cache.begin(),cache.end(),[](auto& l,auto& r){return l.stamp<r.stamp;})-cache.begin());
                require(cache[j].stamp!=tick,"exhausted routed slots");
                const U32 i=compact[a]; index[a]=j; cache[j]={layer,ids[i],tg,td,tick};
                fill[missing++]=a;
                auto* dst=static_cast<uint8_t*>(original->ptr)+a*slotBytes;
                for(U32 role=0;role<3;++role) {
                    const auto* src=reinterpret_cast<const uint8_t*>(ptrs[i])+off[role];
                    hipCheck(hipMemcpyAsync(dst+raw[role],src,blocks*block_size(role==2?td:tg),hipMemcpyDeviceToHost,stream));
                }
            }
            host[a]=index[a];
        }
        hipCheck(hipStreamSynchronize(stream));
        cmd.reset(); cmd.begin(vk::CommandBufferBeginInfo{});
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eHost,compute,{},vk::MemoryBarrier(vk::AccessFlagBits::eHostWrite,readAccess),{},{});
        if(missing) {
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute,*layout,0,sets[1],{});
            for(U32 m=0;m<missing;++m) for(U32 role=0;role<3;++role) {
                const U32 a=fill[m], fmt=role==2?td:tg;
                Params p{}; p.matrix=a*slotBytes+raw[role]; p.dst=(index[a]*slotBytes+packed[role])/4; p.weightGroups=groups;
                dispatch(6,fmt,dim,p,(groups/4+255)/256,1);
            }
            barrier();
        }
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute,*layout,0,sets[0],{});
        Params q{dim,0,0,input,xq,0,0};
        dispatch(0,0,dim,q,dim/32,1); barrier();
        Params gu{dim,tg,packed[0],xq,hidden,packed[1],limit};
        gu.weightGroups=groups; gu.weightStride=slotBytes; gu.dstStride=stride;
        dispatch(3,tg,dim,gu,ff/8,active); barrier();
        Params h{ff,0,0,hidden,hq,0,0}; h.srcStride=stride; h.dstStride=stride;
        dispatch(0,0,ff,h,ff/32,active); barrier();
        Params d{ff,td,packed[2],hq,down,0,0}; d.weightGroups=groups; d.weightStride=slotBytes; d.srcStride=stride; d.dstStride=stride;
        dispatch(1,td,ff,d,dim/8,active);
        cmd.pipelineBarrier(compute,vk::PipelineStageFlagBits::eHost,{},vk::MemoryBarrier(writeAccess,vk::AccessFlagBits::eHostRead),{},{});
        cmd.end(); dev->resetFences(*fence); queue.submit(vk::SubmitInfo({}, {}, cmd),*fence);
        require(dev->waitForFences(*fence,true,UINT64_MAX)==vk::Result::eSuccess,"Vulkan projection fence failed");
        for(U32 a=0;a<active;++a)
            hipCheck(hipMemcpyAsync(out+compact[a]*dim,host+down+a*stride,dim*4,hipMemcpyHostToDevice,stream));
        hipCheck(hipStreamSynchronize(stream));
        tokenRows++; picks+=active; misses+=missing;
    }
};
std::unique_ptr<Engine>& owner(){static std::unique_ptr<Engine> e;return e;}
}
bool project(int layer,const int* ids,const unsigned long long* plan,const float* x,size_t xs,float* part,
             int rows,int k,int d,int f,int tg,int td,const size_t offsets[3],float limit,void* rawStream) {
    auto supported=[](int t){return t==16 || t==17 || t==29;};
    if(layer<0 || d!=int(dim) || f!=int(ff) || !supported(tg) || !supported(td))return false;
    require(rows>0 && rows<=int(maxRows) && k>0 && k<=int(maxPicks),"invalid decode shape");
    std::lock_guard<std::mutex> lock(mutex());
    auto& e=owner(); auto stream=static_cast<hipStream_t>(rawStream);
    if(!e) {
        int id; char bus[32]{};hipCheck(hipGetDevice(&id));hipCheck(hipDeviceGetPCIBusId(bus,sizeof(bus),id));
        e=std::make_unique<Engine>(bus);
    }
    std::array<int,maxRows*maxPicks> hostIds{};
    std::array<unsigned long long,maxRows*maxPicks> hostPlan{};
    const size_t n=(rows-1)*maxPicks+k;
    hipCheck(hipMemcpyAsync(hostIds.data(),ids,n*sizeof(int),hipMemcpyDeviceToHost,stream));
    hipCheck(hipMemcpyAsync(hostPlan.data(),plan,n*sizeof(hostPlan[0]),hipMemcpyDeviceToHost,stream));
    hipCheck(hipStreamSynchronize(stream));
    for(int t=0;t<rows;++t)
        e->row(layer,hostIds.data()+t*maxPicks,hostPlan.data()+t*maxPicks,x+t*xs,
               part+t*maxPicks*d,k,tg,td,offsets,limit,stream);
    if (++e->calls==1 || (e->calls%512)==0)
        std::fprintf(stderr,"routed-vulkan calls=%llu projected_rows=%llu gpu_picks=%llu repacked=%llu\n",
            (unsigned long long)e->calls,(unsigned long long)e->tokenRows,(unsigned long long)e->picks,(unsigned long long)e->misses);
    return true;
}
void reset(){std::lock_guard<std::mutex> lock(mutex());owner().reset();}
}
