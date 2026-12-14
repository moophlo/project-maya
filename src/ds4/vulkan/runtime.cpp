#include "runtime.hpp"
#include "common.hpp"
#include <hip/hip_runtime_api.h>
#include <hsa/hsa_ext_amd.h>
#include <unistd.h>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace maya::ds4::routed_vk {
namespace {
using namespace expert_vk;
constexpr U32 dim=5120, ff=2304, groupSlots=8, maxRows=16;
constexpr U32 xq=0, hidden=dim+dim/32, hq=hidden+ff, stride=hq+ff+ff/32;
constexpr auto stage=vk::ShaderStageFlagBits::eCompute;
constexpr auto dma=vk::ExternalMemoryHandleTypeFlagBits::eDmaBufEXT;
void hipCheck(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
struct FD {
    int value=-1;
    ~FD(){if(value>=0)close(value);}
};
struct Imported {
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer buffer;
    uint64_t base=0,bytes=0,address=0;
};
struct Region {uint64_t hip, size, vk;};
struct Push {
    Params user{};
    U32 picks=0;
    uint64_t plan=0,input=0,result=0;
    U32 index=0,totalRows=0,roleRows=8;
};
static_assert(offsetof(Push,plan)==56 && offsetof(Push,index)==80);
struct Key {
    int layer,rows,k,tg,td; size_t off[3]; float limit;
    const void *plan,*x,*out,*arenas[3];
    auto fields() const { return std::tie(layer,rows,k,tg,td,off[0],off[1],off[2],limit,plan,x,out,arenas[0],arenas[1],arenas[2]); }
    bool operator<(const Key& k) const {return fields()<k.fields();}
};
struct Engine;
struct Record {Engine* engine; vk::CommandBuffer cmd;};
struct Timeline {
    vk::UniqueSemaphore sem;
    hipExternalSemaphore_t hip=nullptr;
    uint64_t value=0;
    ~Timeline(){if(hip)(void)hipDestroyExternalSemaphore(hip);}
};
struct Engine {
    vk::UniqueInstance instance;
    vk::PhysicalDevice gpu;
    vk::UniqueDevice dev;
    U32 family=0;
    vk::Queue queue;
    vk::UniqueDescriptorSetLayout desc;
    vk::UniquePipelineLayout layout;
    vk::UniqueDescriptorPool pool;
    vk::DescriptorSet set;
    vk::UniqueShaderModule shader;
    vk::UniqueCommandPool commandPool;
    vk::UniqueFence fence;
    std::unique_ptr<Buffer> info,tables,scratch;
    std::map<uint64_t,Imported> imports;
    std::map<std::array<const void*,3>,U32> regionSets;
    std::map<std::tuple<U32,U32,U32>,vk::UniquePipeline> kernels;
    std::map<Key,Record> records;
    std::map<hipStream_t,Timeline> timelines;
    std::mutex queueMutex;
    vk::UniqueQueryPool timer;
    vk::CommandBuffer timerBegin, timerEnd;
    uint64_t callbackCount = 0, samples = 0, timerMask = 0;
    double periodNs = 0, gpuUs = 0, serviceUs = 0;
    uint64_t calls=0,rows=0;
    U32 fusionThreads = 0;
    explicit Engine(const std::string& bus){
        const char* fusion = std::getenv("MAYA_VK_FUSE_HIDDEN");
        if (fusion && std::strcmp(fusion, "1") == 0) fusionThreads = 256;
        if (fusion && std::strcmp(fusion, "wide") == 0) fusionThreads = 1024;
        vk::ApplicationInfo app("maya-routed-direct",1,"maya",1,VK_API_VERSION_1_2);
        instance=vk::createInstanceUnique({{},&app});
        for(auto g:instance->enumeratePhysicalDevices())if(pci_address(g)==bus)gpu=g;
        require(bool(gpu),"same PCI device unavailable in Vulkan");
        if (fusionThreads) {
            const auto limits = gpu.getProperties().limits;
            require(fusionThreads <= limits.maxComputeWorkGroupInvocations && fusionThreads <= limits.maxComputeWorkGroupSize[0],
                    "fused projection workgroup exceeds the device limit");
        }
        auto families=gpu.getQueueFamilyProperties();
        while(family<families.size() && !(families[family].queueFlags & vk::QueueFlagBits::eCompute))++family;
        require(family<families.size(),"missing compute queue");
        float priority=1;
        vk::DeviceQueueCreateInfo qi({},family,1,&priority);
        vk::PhysicalDeviceFeatures enabled{}; enabled.shaderInt64=true;
        vk::PhysicalDeviceBufferDeviceAddressFeatures addr(true);
        vk::PhysicalDeviceTimelineSemaphoreFeatures time(true);
        vk::PhysicalDeviceShaderIntegerDotProductFeaturesKHR dot(true);
        vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT size(true,true);
        addr.pNext=&time;time.pNext=&dot;dot.pNext=&size;
        const char* ext[]={VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
            VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME,
            VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME};
        vk::DeviceCreateInfo cfg({},1,&qi,0,nullptr,5,ext,&enabled);cfg.pNext=&addr;
        dev=gpu.createDeviceUnique(cfg);queue=dev->getQueue(family,0);
        auto book=mixedCodebooks(*std::make_unique<QuartetTables>());
        tables=std::make_unique<Buffer>(*dev,gpu,book.size()*4);
        std::memcpy(tables->ptr,book.data(),book.size()*4);
        info=std::make_unique<Buffer>(*dev,gpu,16+256*3*sizeof(Region));
        std::memset(info->ptr,0,16+256*3*sizeof(Region));
        scratch=std::make_unique<Buffer>(*dev,gpu,(maxRows*groupSlots*stride+12+5*maxRows*groupSlots)*4,false,vk::BufferUsageFlagBits::eIndirectBuffer);
        std::array<vk::DescriptorSetLayoutBinding,3> bindings;
        for(U32 i=0;i<3;++i)bindings[i]=vk::DescriptorSetLayoutBinding(i,storage,1,stage);
        desc=dev->createDescriptorSetLayoutUnique({{},bindings});
        vk::PushConstantRange range(stage,0,sizeof(Push));
        layout=dev->createPipelineLayoutUnique({{},*desc,range});
        vk::DescriptorPoolSize ps(storage,3);
        pool=dev->createDescriptorPoolUnique({{},1,ps});set=dev->allocateDescriptorSets({*pool,*desc}).front();
        std::array<vk::Buffer,3> bufs={*info->buffer,*tables->buffer,*scratch->buffer};
        for(U32 i=0;i<3;++i){
            vk::DescriptorBufferInfo b(bufs[i],0,VK_WHOLE_SIZE);
            dev->updateDescriptorSets(vk::WriteDescriptorSet(set,i,0,1,storage,nullptr,&b),{});
        }
        const fs::path spv=MAYA_ROUTED_SPV;auto code=load<U32>(spv,fs::file_size(spv)/4);
        shader=dev->createShaderModuleUnique({{},code.size()*4,code.data()});
        commandPool=dev->createCommandPoolUnique({{},family}); fence=dev->createFenceUnique({});
        const char* profile = std::getenv("MAYA_VK_PROFILE");
        if (profile && std::strcmp(profile, "1") == 0) {
            unsigned bits = families[family].timestampValidBits;
            require(bits > 0, "missing compute queue timestamp support");
            timerMask = UINT64_MAX >> (64 - bits);
            periodNs = gpu.getProperties().limits.timestampPeriod;
            timer = dev->createQueryPoolUnique({{}, vk::QueryType::eTimestamp, 2});
            auto cmds = dev->allocateCommandBuffers({*commandPool, vk::CommandBufferLevel::ePrimary, 2});
            timerBegin = cmds[0];
            timerEnd = cmds[1];
            timerBegin.begin(vk::CommandBufferBeginInfo{});
            timerBegin.resetQueryPool(*timer, 0, 2);
            timerBegin.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, *timer, 0);
            timerBegin.end();
            timerEnd.begin(vk::CommandBufferBeginInfo{});
            timerEnd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *timer, 1);
            timerEnd.end();
        }
        std::fprintf(stderr,"routed-vulkan device=%s dma_buf=1 weight_staging_bytes=0 fusion_threads=%u\n",bus.c_str(),fusionThreads);
    }
    Imported& allocation(const void* ptr){
        const auto value=reinterpret_cast<uint64_t>(ptr);
        auto it=imports.upper_bound(value);
        if(it!=imports.begin()){
            auto& prev=std::prev(it)->second;
            if(value-prev.base<prev.bytes)return prev;
        }
        hipDeviceptr_t base{};size_t bytes{};
        hipCheck(hipMemGetAddressRange(&base,&bytes,(hipDeviceptr_t)ptr));
        FD fd;uint64_t offset{};
        auto st=hsa_amd_portable_export_dmabuf((void*)base,bytes,&fd.value,&offset);
        require(st==HSA_STATUS_SUCCESS,"HSA could not export expert or activation allocation");
        const auto len=lseek(fd.value,0,SEEK_END);
        require(len>0 && offset+bytes<=uint64_t(len),"invalid dma-buf extent");
        Imported b; b.base=(uint64_t)base;b.bytes=bytes;
        vk::ExternalMemoryBufferCreateInfo external(dma);
        vk::BufferCreateInfo bc({},len,vk::BufferUsageFlagBits::eStorageBuffer|vk::BufferUsageFlagBits::eShaderDeviceAddress);bc.pNext=&external;
        b.buffer=dev->createBufferUnique(bc);
        auto req=dev->getBufferMemoryRequirements(*b.buffer);
        auto getFd=(PFN_vkGetMemoryFdPropertiesKHR)dev->getProcAddr("vkGetMemoryFdPropertiesKHR");
        VkMemoryFdPropertiesKHR props{};props.sType=VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
        require(getFd && getFd(*dev,VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,fd.value,&props)==VK_SUCCESS,"DMA-BUF memory type");
        U32 types=props.memoryTypeBits & req.memoryTypeBits;
        require(types && req.size<=uint64_t(len),"incompatible dma-buf");
        vk::MemoryAllocateFlagsInfo flags(vk::MemoryAllocateFlagBits::eDeviceAddress);
        vk::ImportMemoryFdInfoKHR imp(dma,fd.value);imp.pNext=&flags;
        vk::MemoryAllocateInfo ai(len,__builtin_ctz(types));ai.pNext=&imp;
        b.memory=dev->allocateMemoryUnique(ai);fd.value=-1;
        dev->bindBufferMemory(*b.buffer,*b.memory,0);
        b.address=dev->getBufferAddress({*b.buffer})+offset;
        return imports.emplace(b.base,std::move(b)).first->second;
    }
    vk::Pipeline kernel(U32 op,U32 fmt,U32 cols){
        auto key=std::make_tuple(op,fmt,cols);auto it=kernels.find(key);
        if(it!=kernels.end())return *it->second;
        const bool projection=op==1 || op==3;
        const std::array<U32,20> data={op,fmt,op==4?fusionThreads:(op==0?32u:256u),op==4?32u:(projection?8u:1u),
            0,1,0,1,1,1,0,cols,32,0,0,1,1,1,1,0};
        std::array<vk::SpecializationMapEntry,20> map;
        for(U32 i=0;i<map.size();++i)map[i]=vk::SpecializationMapEntry(i,i*4,4);
        vk::SpecializationInfo spec(map.size(),map.data(),sizeof(data),data.data());
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroup(32);
        vk::PipelineShaderStageCreateInfo ss(vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroupsEXT,stage,*shader,"main",&spec);
        ss.pNext=&subgroup;
        auto pipe=dev->createComputePipelineUnique({},{{},ss,*layout}).value;
        return *kernels.emplace(key,std::move(pipe)).first->second;
    }
    Record& record(const Key& k){
        auto it=records.find(k);if(it!=records.end())return it->second;
        std::vector<vk::Buffer> bufs;
        auto track=[&](const void* ptr)->Imported& {
            auto& a=allocation(ptr);
            if(std::find(bufs.begin(),bufs.end(),*a.buffer)==bufs.end())bufs.push_back(*a.buffer);
            return a;
        };
        auto address=[&](const void* ptr){auto& a=track(ptr);return a.address+(uint64_t(ptr)-a.base);};
        Push p{};p.plan=address(k.plan);p.input=address(k.x);p.result=address(k.out);
        std::array<const void*,3> regionKey{k.arenas[0],k.arenas[1],k.arenas[2]};
        auto idx=regionSets.emplace(regionKey,regionSets.size());
        require(idx.first->second<256,"too many routed arenas");p.index=idx.first->second*3;p.totalRows=k.rows;
        auto* list=reinterpret_cast<Region*>(static_cast<char*>(info->ptr)+16)+p.index;
        for(int i=0;i<3;++i)if(k.arenas[i]){
            auto& a=track(k.arenas[i]);
            if(idx.second)list[i]={a.base,a.bytes,a.address};
        }
        auto cmd=dev->allocateCommandBuffers({*commandPool,vk::CommandBufferLevel::ePrimary,1}).front();
        cmd.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eSimultaneousUse));
        auto ownership=[&](bool take){
            std::vector<vk::BufferMemoryBarrier> barriers;
            for(auto b:bufs) barriers.emplace_back(take?vk::AccessFlags{}:readAccess|writeAccess,
                take?readAccess|writeAccess:vk::AccessFlags{},take?VK_QUEUE_FAMILY_EXTERNAL:family,
                take?family:VK_QUEUE_FAMILY_EXTERNAL,b,0,VK_WHOLE_SIZE);
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,vk::PipelineStageFlagBits::eAllCommands,
                                {},vk::MemoryBarrier(writeAccess,readAccess|writeAccess),barriers,{});
        };
        ownership(true);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute,*layout,0,set,{});
        auto run=[&](U32 op,U32 type,U32 cols,U32 nx,U32 ny){
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute,kernel(op,type,cols));
            cmd.pushConstants(*layout,stage,0,sizeof(p),&p);
            if(op==0 && p.user.hiddenWidth==0)cmd.dispatch(nx,ny,1);
            else {auto i=(op==3 || op==4)?0u:(op==0?3u:6u);cmd.dispatchIndirect(*scratch->buffer,(maxRows*groupSlots*stride+i)*4);}
        };
        auto barrier=[&](){cmd.pipelineBarrier(compute,compute,{},vk::MemoryBarrier(writeAccess,readAccess|writeAccess),{},{});};
        p.roleRows = fusionThreads ? 32 : 8;
        p.picks=k.k;p.user={dim,0,0,0,xq,0,0};p.user.dstStride=stride;
        run(0,0,dim,dim/32,k.rows);
        cmd.pipelineBarrier(compute,compute|vk::PipelineStageFlagBits::eDrawIndirect,{},
                            vk::MemoryBarrier(writeAccess,readAccess|vk::AccessFlagBits::eIndirectCommandRead),{},{});
        p.picks=k.k;p.user={dim,U32(k.tg),U32(k.off[0]),xq,hidden,U32(k.off[1]),k.limit};
        p.user.srcStride=groupSlots*stride;p.user.dstStride=stride;
        if (fusionThreads) {
            // Each workgroup produces a complete Q8 block for each selected row.
            // Quantize both rows before discarding their floating-point activations.
            p.user.hiddenWidth = ff;
            p.user.quantDst = hq;
            run(4,k.tg,dim,ff/32,k.rows*k.k);
        } else {
            run(3,k.tg,dim,ff/8,k.rows*k.k);barrier();
            p.user={ff,0,0,hidden,hq,0,0};p.user.hiddenWidth=ff;p.user.srcStride=stride;p.user.dstStride=stride;
            run(0,0,ff,ff/32,k.rows*k.k);
        }
        barrier();
        p.user={ff,U32(k.td),U32(k.off[2]),hq,0,0,0};p.user.srcStride=stride;
        run(1,k.td,ff,dim/8,k.rows*k.k);ownership(false);
        cmd.end();
        return records.emplace(k,Record{this,cmd}).first->second;
    }
    void submitCallback(vk::CommandBuffer cmd) {
        std::lock_guard<std::mutex> lock(queueMutex);
        const bool sample = timer && (callbackCount % 61 == 0);
        ++callbackCount;
        std::array<vk::CommandBuffer,3> batch{timerBegin, cmd, timerEnd};
        vk::SubmitInfo work({}, {}, cmd);
        if (sample) work.setCommandBuffers(batch);
        std::chrono::steady_clock::time_point start;
        if (sample) start = std::chrono::steady_clock::now();
        dev->resetFences(*fence);
        queue.submit(work, *fence);
        if (dev->waitForFences(*fence, true, UINT64_MAX) != vk::Result::eSuccess) std::abort();
        if (sample) {
            const auto elapsed = std::chrono::steady_clock::now() - start;
            uint64_t ticks[2]{};
            auto status = vkGetQueryPoolResults(*dev, *timer, 0, 2, sizeof(ticks), ticks,
                                                sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
            if (status != VK_SUCCESS) std::abort();
            gpuUs += double((ticks[1] - ticks[0]) & timerMask) * periodNs / 1000;
            serviceUs += std::chrono::duration<double, std::micro>(elapsed).count();
            ++samples;
        }
    }
    void submit(hipStream_t stream,Record& rec){
        auto [it,first]=timelines.try_emplace(stream);
        Timeline& t=it->second;
        if(first){
            vk::ExportSemaphoreCreateInfo exp(vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueFd);
            vk::SemaphoreTypeCreateInfo type(vk::SemaphoreType::eTimeline,0);type.pNext=&exp;
            vk::SemaphoreCreateInfo ci;ci.pNext=&type;t.sem=dev->createSemaphoreUnique(ci);
            auto getFd=(PFN_vkGetSemaphoreFdKHR)dev->getProcAddr("vkGetSemaphoreFdKHR");
            VkSemaphoreGetFdInfoKHR fi{};fi.sType=VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
            fi.semaphore=*t.sem;fi.handleType=VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
            FD fd;
            if(getFd && getFd(*dev,&fi,&fd.value)==VK_SUCCESS){
                hipExternalSemaphoreHandleDesc h{};h.type=hipExternalSemaphoreHandleTypeTimelineSemaphoreFd;h.handle.fd=fd.value;
                if(hipImportExternalSemaphore(&t.hip,&h)==hipSuccess)fd.value=-1;
                else (void)hipGetLastError();
            }
            std::fprintf(stderr,"routed-vulkan synchronization=%s\n",t.hip?"external-timeline":"stream-callback");
        }
        if(!t.hip){
            hipCheck(hipLaunchHostFunc(stream,[](void* arg){
                auto& r = *static_cast<Record*>(arg);
                r.engine->submitCallback(r.cmd);
            },&rec));
            return;
        }
        uint64_t ready=++t.value,done=++t.value;
        hipExternalSemaphoreSignalParams signal{};signal.params.fence.value=ready;
        hipCheck(hipSignalExternalSemaphoresAsync(&t.hip,&signal,1,stream));
        vk::TimelineSemaphoreSubmitInfo timeline(1,&ready,1,&done);
        vk::PipelineStageFlags stages=vk::PipelineStageFlagBits::eAllCommands;
        vk::SubmitInfo submit(*t.sem,stages,rec.cmd,*t.sem);submit.pNext=&timeline;
        {std::lock_guard<std::mutex> lock(queueMutex);queue.submit(submit);}
        hipExternalSemaphoreWaitParams wait{};wait.params.fence.value=done;
        hipCheck(hipWaitExternalSemaphoresAsync(&t.hip,&wait,1,stream));
    }
    void report(){
        std::lock_guard<std::mutex> lock(queueMutex);
        if (timer) std::fprintf(stderr, "routed-vulkan-profile callbacks=%llu samples=%llu gpu_us=%.1f service_us=%.1f\n",
            (unsigned long long)callbackCount, (unsigned long long)samples, gpuUs, serviceUs);
        auto* counter=static_cast<U32*>(info->ptr);
        std::fprintf(stderr,"routed-vulkan calls=%llu projected_rows=%llu gpu_picks=%u unmapped=%u weight_jobs=%u imports=%zu repacked=0 weight_staging_bytes=0\n",
            (unsigned long long)calls,(unsigned long long)rows,counter[0],counter[1],counter[2],imports.size());
        require(counter[1]==0,"unmapped GPU expert in Maya routing plan");
    }
};
auto& mutex(){static std::mutex m;return m;}
auto& owner(){static std::unique_ptr<Engine> e;return e;}
}
bool project(int layer,const Arenas& a,const unsigned long long* plan,const float* x,size_t xs,
             float* part,int rows,int k,int d,int f,int tg,int td,const size_t off[3],float limit,void* rawStream){
    auto supported=[](int t){return t==16||t==17||t==29;};
    if(layer<0 || d!=int(dim)||f!=int(ff)||xs!=dim||!supported(tg)||!supported(td))return false;
    require(rows>0 && rows<=int(maxRows) && k>0 && k<=int(groupSlots),"invalid routed shape");
    std::lock_guard<std::mutex> lock(mutex());auto& e=owner();auto stream=static_cast<hipStream_t>(rawStream);
    if(!e){int id;char bus[32]{};hipCheck(hipGetDevice(&id));hipCheck(hipDeviceGetPCIBusId(bus,sizeof(bus),id));e=std::make_unique<Engine>(bus);}
    Key key{layer,rows,k,tg,td,{off[0],off[1],off[2]},limit,plan,x,part,{a.main,a.tail,a.stream}};
    e->submit(stream,e->record(key));e->rows+=rows;
    if(++e->calls==1 || e->calls%512==0){hipCheck(hipStreamSynchronize(stream));e->report();}
    return true;
}
void reset(){
    std::lock_guard<std::mutex> lock(mutex());
    if(owner()){hipCheck(hipDeviceSynchronize());owner()->report();owner().reset();}
}
}
