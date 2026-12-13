#include "iq_planes.hpp"
#include "iq_quartets.hpp"
#include "ik2_iq_tables.h"
#include <vulkan/vulkan.hpp>
#include <cstring>
#include <iomanip>
#include <sstream>
#ifdef __linux__
#include <time.h>
#endif

using namespace expert_test;
namespace {
constexpr auto compute = vk::PipelineStageFlagBits::eComputeShader;
constexpr auto readAccess = vk::AccessFlagBits::eShaderRead;
constexpr auto writeAccess = vk::AccessFlagBits::eShaderWrite;
constexpr auto storage = vk::DescriptorType::eStorageBuffer;
using U32 = uint32_t;
struct Params { U32 cols, format, matrix, src, dst, up; float limit; U32 quantDst = 0, hiddenWidth = 0, weightGroups = 0, weightStride = 0, srcStride = 0, dstStride = 0; };
static_assert(sizeof(Params) == 52);

std::string pci_address(vk::PhysicalDevice gpu) {
    for (const auto& ext : gpu.enumerateDeviceExtensionProperties()) {
        if (std::strcmp(ext.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)) continue;
        auto props = gpu.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDevicePCIBusInfoPropertiesEXT>();
        const auto& pci = props.get<vk::PhysicalDevicePCIBusInfoPropertiesEXT>();
        std::ostringstream s;
        s << std::hex << std::setfill('0') << std::setw(4) << pci.pciDomain << ':' << std::setw(2) << pci.pciBus
          << ':' << std::setw(2) << pci.pciDevice << '.' << pci.pciFunction;
        return s.str();
    }
    return {};
}

struct Buffer {
    vk::UniqueDeviceMemory memory;
    vk::UniqueBuffer buffer;
    vk::Device device;
    void* ptr;
    Buffer(vk::Device dev, vk::PhysicalDevice gpu, size_t size, bool hostCache = false) : device(dev) {
        require(size <= gpu.getProperties().limits.maxStorageBufferRange, "descriptor range too large");
        buffer = dev.createBufferUnique({{}, size, vk::BufferUsageFlagBits::eStorageBuffer |
                                           vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst});
        const auto req = dev.getBufferMemoryRequirements(*buffer);
        const auto mem = gpu.getMemoryProperties();
        const auto flags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent |
                           (hostCache ? vk::MemoryPropertyFlagBits::eHostCached : vk::MemoryPropertyFlagBits::eDeviceLocal);
        U32 i = 0;
        for (; i < mem.memoryTypeCount; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & flags) == flags) break;
        require(i < mem.memoryTypeCount, "requested coherent Vulkan memory type unavailable");
        if (hostCache) std::cout << "pinned_heap_device_local "
            << bool(mem.memoryHeaps[mem.memoryTypes[i].heapIndex].flags & vk::MemoryHeapFlagBits::eDeviceLocal) << '\n';
        memory = dev.allocateMemoryUnique({req.size, i});
        dev.bindBufferMemory(*buffer, *memory, 0);
        ptr = dev.mapMemory(*memory, 0, size);
    }
    ~Buffer() { device.unmapMemory(*memory); }
    Buffer(const Buffer&) = delete;
};

// The shader indexes IQ2 grids by a seven-bit sign pattern. The eighth sign
// restores even parity. IQ1 grids use the two possible signed offsets.
std::vector<uint64_t> signedCodebooks() {
    using namespace ik2_iq::host;
    std::vector<uint64_t> table;
    table.reserve((std::size(iq2xxs_grid) + std::size(iq2xs_grid)) * 128 + std::size(iq1s_grid) * 2);
    auto append = [&](const auto& grids, bool iq1) {
        for (auto grid : grids) {
            for (unsigned pattern = 0; pattern < (iq1 ? 2u : 128u); ++pattern) {
                unsigned signs = pattern;
                for (unsigned bit = 0; bit < 7; ++bit) signs ^= ((pattern >> bit) & 1u) << 7;
                uint64_t packed = 0;
                for (unsigned j = 0; j < 8; ++j) {
                    int value = (grid >> (8 * j)) & 255;
                    if (iq1) value = 8 * (value < 128 ? value : value - 256) + (pattern ? -1 : 1);
                    else if ((signs >> j) & 1u) value = -value;
                    packed |= uint64_t(uint8_t(value)) << (8 * j);
                }
                table.push_back(packed);
            }
        }
    };
    append(iq2xxs_grid, false);
    append(iq2xs_grid, false);
    append(iq1s_grid, true);
    return table;
}

// Keep IQ2 magnitude grids and pack its 128 sign masks separately. Expand
// only the two possible IQ1 deltas. The combined table is 39 KiB.
std::vector<uint64_t> compactCodebooks() {
    using namespace ik2_iq::host;
    std::vector<uint64_t> table(std::begin(iq2xxs_grid), std::end(iq2xxs_grid));
    table.insert(table.end(), std::begin(iq2xs_grid), std::end(iq2xs_grid));
    for (auto grid : iq1s_grid) {
        for (auto delta : {1, -1}) {
            uint64_t codes = 0;
            for (unsigned j = 0; j < 8; ++j) {
                unsigned byte = (grid >> (8*j)) & 255;
                int v = 8 * (byte < 128 ? int(byte) : int(byte)-256) + delta;
                codes |= uint64_t(uint8_t(v)) << (8*j);
            }
            table.push_back(codes);
        }
    }
    for (unsigned pattern = 0; pattern < 128; ++pattern) {
        unsigned signs = pattern;
        for (unsigned j = 0; j < 7; ++j) signs ^= ((pattern >> j)&1) << 7;
        uint64_t mask = 0;
        for (unsigned j = 0; j < 8; ++j)
            if ((signs >> j)&1) mask |= uint64_t(255) << (8*j);
        table.push_back(mask);
    }
    return table;
}

// A single 8 KiB table maps an IQ1 octet to signed quartet IDs for
// either delta. Its 162 signed quartets occupy another 648 bytes.
std::vector<U32> mixedCodebooks(const QuartetTables& q) {
    using namespace ik2_iq::host;
    std::vector<U32> table(1536 + 2048 + 162 + 256);
    std::memcpy(table.data(), iq2xxs_grid, sizeof(iq2xxs_grid));
    std::memcpy(table.data()+512, iq2xs_grid, sizeof(iq2xs_grid));
    for (U32 grid = 0; grid < 2048; ++grid) {
        for (U32 delta = 0; delta < 2; ++delta) {
            U32 ids = q.iq1[grid*2+delta];
            U32 pair = (ids&255) | ((ids>>8)&0xff00);
            table[1536+grid] |= pair << (16*delta);
        }
    }
    std::copy(q.gpu.begin()+1296, q.gpu.end(), table.begin()+3584);
    for (U32 pattern = 0; pattern < 128; ++pattern) {
        U32 signs = pattern;
        for (U32 j = 0; j < 7; ++j) signs ^= ((pattern>>j)&1)<<7;
        for (U32 j = 0; j < 8; ++j)
            if ((signs>>j)&1) table[3746+2*pattern+j/4] |= 255u << (8*(j%4));
    }
    return table;
}

struct Admission {
    int runs = 0;
    U32 admitted = 0, waves = 8;
    bool fixed = false, quartetLds = false;
    bool pinnedSource = false, dmaCache = false;
    bool gpuPack = false, verify = false, hostStage = false, waveQ8 = false, fuseQ8 = false;
};

void run(const std::vector<Fixture>& fixtures, const fs::path& output, const std::string& selector, int iterations, const std::string& variant, bool gpuTime, int pollUs, bool stageTime, bool computeOnly, bool serial, bool scoped, bool streamRead, U32 bankCount, const Admission& options) {
    const auto& f = fixtures.front();
    const U32 expertCount = U32(fixtures.size());
    const U32 admitted = options.admitted ? options.admitted : expertCount;
    require(admitted <= expertCount, "admitted expert count exceeds routed group");
    const bool grid = expertCount > 1 && !serial;
    require(bankCount == 1 || (!serial && !stageTime), "rotating weights use one group per submission");
    require(!serial || (expertCount > 1 && !gpuTime), "serial control needs multiple experts and host timing");
    vk::ApplicationInfo app("maya-ds4-vulkan-expert", 1, "Maya", 1, VK_API_VERSION_1_1);
    auto instance = vk::createInstanceUnique({{}, &app});
    vk::PhysicalDevice gpu;
    for (auto candidate : instance->enumeratePhysicalDevices()) {
        if (selector == "software" ? candidate.getProperties().deviceType == vk::PhysicalDeviceType::eCpu :
                                     pci_address(candidate) == selector && !selector.empty()) {
            require(!gpu, "ambiguous Vulkan device");
            gpu = candidate;
        }
    }
    require(bool(gpu), "requested Vulkan device unavailable: " + selector);
    auto props = gpu.getProperties();
    std::cout << "device " << props.deviceName << " pci " << pci_address(gpu) << '\n';
    const auto families = gpu.getQueueFamilyProperties();
    U32 family = 0;
    for (; family < families.size(); ++family)
        if ((families[family].queueFlags & vk::QueueFlagBits::eCompute) &&
            (!computeOnly || !(families[family].queueFlags & vk::QueueFlagBits::eGraphics))) break;
    require(family < families.size(), "compute queue unavailable");
    std::cout << "queue_family " << family << '\n';
    float priority = 1.f;
    vk::DeviceQueueCreateInfo qinfo({}, family, 1, &priority);
    const bool trits = variant == "iq-format-trits";
    const bool hybrid = variant == "iq-format-hybrid" || trits;
    const bool direct = variant == "iq-format-raw";
    require(hybrid || !(options.gpuPack || options.hostStage || options.waveQ8 || options.fuseQ8 || options.fixed || options.quartetLds || options.waves != 8),
            "layout tuning flags require iq-format-hybrid");
    require(!options.verify || options.gpuPack, "--verify-pack requires --gpu-pack");
    require(!(options.hostStage && options.gpuPack), "choose one pack implementation");
    require(!options.pinnedSource || options.gpuPack || direct, "pinned GGUF source requires GPU pack or raw compute");
    require(!options.dmaCache || (hybrid && !options.gpuPack && !options.pinnedSource && !options.hostStage),
            "DMA cache requires a host-prepared resident layout");
    const bool fuseQuant = variant == "subgroup-q8" || options.fuseQ8;
    const bool localTable = variant == "iq-planes-lds8" || variant == "iq-planes-lds32";
    const bool tile32 = variant == "iq-planes-rows32" || variant == "iq-planes-lds32";
    const U32 rowTile = variant == "iq-row2" ? 2 : (variant == "iq-row4" ? 4 : (variant == "iq-row8" ? 8 : 1));
    const U32 mixed = (direct || variant == "iq-format-table") ? 1 : (trits ? 3 : (hybrid ? 2 : 0));
    const bool compact = mixed || variant == "iq-planes-mask";
    const bool signedPlanes = variant == "iq-planes-direct";
    const bool affine = variant == "iq-affine";
    const bool vectors = variant == "iq-planes-vectors" || affine;
    const bool quartets = affine || variant == "iq-quartets" || variant == "iq-quartets-shape";
    const bool fixedShape = options.fixed || rowTile > 1 || vectors || variant == "iq-planes-shape" || variant == "iq-quartets-shape";
    const bool planar = (compact && !direct) || signedPlanes || quartets || fixedShape || localTable || tile32 || variant == "iq-planes" || variant == "iq-planes-split2";
    const bool split = variant == "iq-words-split2" || variant == "iq-planes-split2";
    const bool wordLoads = direct || planar || split || variant == "subgroup8-words" || variant == "subgroup8-words-lut";
    const bool lookup = signedPlanes || variant == "packed-lut" || variant == "subgroup8-lut" || variant == "subgroup8-words-lut";
    const bool tile = wordLoads || fuseQuant || variant == "subgroup8" || variant == "subgroup8-lut";
    const bool subgroup = tile || variant == "subgroup";
    const bool packedDot = lookup || subgroup || variant == "packed";
    require(expertCount == 1 || subgroup, "multi-expert probe needs a subgroup variant");
    require(!streamRead || (tile && !serial && !stageTime), "stream diagnostic requires a tiled, non-serial kernel");
    vk::PhysicalDeviceShaderIntegerDotProductFeaturesKHR dotFeatures;
    vk::DeviceCreateInfo deviceInfo({}, 1, &qinfo);
    const char* extensionNames[] = {VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME};
    vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT sizeFeatures;
    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfoEXT subgroupInfo;
    U32 width = 32;
    if (packedDot) {
        const auto extensions = gpu.enumerateDeviceExtensionProperties();
        require(std::any_of(extensions.begin(), extensions.end(), [&](const auto& extension) {
            return std::strcmp(extension.extensionName, extensionNames[0]) == 0;
        }), "packed mode needs VK_KHR_shader_integer_dot_product");
        auto available = gpu.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceShaderIntegerDotProductFeaturesKHR>();
        require(available.get<vk::PhysicalDeviceShaderIntegerDotProductFeaturesKHR>().shaderIntegerDotProduct,
                "shaderIntegerDotProduct unavailable");
        dotFeatures.shaderIntegerDotProduct = true;
        deviceInfo.pNext = &dotFeatures;
        deviceInfo.enabledExtensionCount = 1;
        deviceInfo.ppEnabledExtensionNames = extensionNames;
        if (subgroup) {
            require(std::any_of(extensions.begin(), extensions.end(), [&](const auto& extension) {
                return std::strcmp(extension.extensionName, extensionNames[1]) == 0;
            }), "subgroup path needs VK_EXT_subgroup_size_control");
            auto features = gpu.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT>();
            auto supported = features.get<vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT>();
            require(supported.subgroupSizeControl && supported.computeFullSubgroups, "full subgroups unavailable");
            auto properties = gpu.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT,
                                                 vk::PhysicalDeviceSubgroupProperties>();
            auto sizes = properties.get<vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT>();
            auto sg = properties.get<vk::PhysicalDeviceSubgroupProperties>();
            if (rowTile > 1) require(bool(sg.supportedOperations & vk::SubgroupFeatureFlagBits::eShuffle),
                                     "interleaved rows require subgroup shuffle");
            width = std::clamp(32u, sizes.minSubgroupSize, sizes.maxSubgroupSize);
            const auto operations = vk::SubgroupFeatureFlagBits::eBasic | vk::SubgroupFeatureFlagBits::eArithmetic;
            require(width >= 8 && (sg.supportedOperations & operations) == operations &&
                    bool(sizes.requiredSubgroupSizeStages & vk::ShaderStageFlagBits::eCompute),
                    "unsupported compute subgroup size or operations");
            U32 waves = tile ? 8 : 1;
            require(waves <= sizes.maxComputeWorkgroupSubgroups && waves * width <= props.limits.maxComputeWorkGroupInvocations &&
                    waves * width <= props.limits.maxComputeWorkGroupSize[0], "workgroup too large for device");
            sizeFeatures.subgroupSizeControl = sizeFeatures.computeFullSubgroups = true;
            dotFeatures.pNext = &sizeFeatures;
            deviceInfo.enabledExtensionCount = 2;
            subgroupInfo.requiredSubgroupSize = width;
            std::cout << "subgroup_width " << width << '\n';
        }
    }
    auto dev = gpu.createDeviceUnique(deviceInfo);
    auto queue = dev->getQueue(family, 0);

    auto offsets = f.offset;
    const size_t blocks = size_t(f.dim) * f.ff / 256;
    size_t residentSize = f.weights.size();
    std::unique_ptr<QuartetTables> quartet;
    if (quartets || mixed) {
        quartet = std::make_unique<QuartetTables>();
        residentSize = 0;
        for (size_t role = 0; role < offsets.size(); ++role) {
            offsets[role] = U32(residentSize);
            const U32 type = role == 2 ? f.down_type : f.gate_type;
            residentSize += blocks * ((quartets || (mixed >= 2 && type == 29)) ?
                                       (trits ? 82 : quartet_block(type, affine)) : block_size(type));
        }
    }
    std::cout << "resident_weight_bytes " << expertCount * residentSize << '\n'
              << "source_weight_bytes " << expertCount * f.weights.size() << '\n';
    Buffer weights(*dev, gpu, expertCount * residentSize, direct && options.pinnedSource);
    auto prepareCpu = [&](U32 i, uint8_t* dest) {
        const auto& expert = fixtures[i];
        if (planar) {
            if (quartets || mixed >= 2) {
                const auto planes = mixed >= 2 && (f.gate_type != 29 || f.down_type != 29) ?
                                    make_iq_planes(expert) : std::vector<uint8_t>{};
                for (size_t role = 0; role < offsets.size(); ++role) {
                    const U32 type = role == 2 ? f.down_type : f.gate_type;
                    if (trits && type == 29)
                        pack_iq1_trits(expert.weights.data()+f.offset[role], dest+offsets[role], blocks);
                    else if (quartets || type == 29)
                        repack_quartet_matrix(expert.weights.data() + f.offset[role], dest + offsets[role], blocks,
                                              type, *quartet, affine);
                    else
                        std::memcpy(dest + offsets[role], planes.data() + f.offset[role], blocks * block_size(type));
                }
            } else {
                const auto planes = make_iq_planes(expert, rowTile);
                std::memcpy(dest, planes.data(), planes.size());
            }
        } else {
            std::memcpy(dest, expert.weights.data(), expert.weights.size());
        }
    };
    // Separate device allocations, same mathematical operands. Each measured
    // iteration chooses one bank. No copies, eviction commands or extra fences
    // are inserted in the interval.
    std::vector<std::unique_ptr<Buffer>> otherBanks;
    for (U32 bank = 1; bank < bankCount; ++bank) {
        otherBanks.emplace_back(std::make_unique<Buffer>(*dev, gpu, expertCount * residentSize));
    }
    std::cout << "weight_banks " << bankCount << '\n';
    using namespace ik2_iq::host;
    const auto mixedTable = mixed ? mixedCodebooks(*quartet) : std::vector<U32>{};
    const auto expanded = compact && !mixed ? compactCodebooks() : lookup ? signedCodebooks() : std::vector<uint64_t>{};
    const size_t tableBytes = mixed ? mixedTable.size() * sizeof(U32) : quartets ? sizeof(quartet->gpu) : (lookup || compact) ? expanded.size() * sizeof(uint64_t) :
                                     sizeof(iq2xxs_grid) + sizeof(iq2xs_grid) + sizeof(iq1s_grid);
    Buffer tables(*dev, gpu, tableBytes);
    if (mixed) {
        std::memcpy(tables.ptr, mixedTable.data(), tableBytes);
    } else if (quartets) {
        std::memcpy(tables.ptr, quartet->gpu.data(), tableBytes);
    } else if (lookup || compact) {
        std::memcpy(tables.ptr, expanded.data(), tableBytes);
    } else {
        auto* dest = static_cast<uint8_t*>(tables.ptr);
        std::memcpy(dest, iq2xxs_grid, sizeof(iq2xxs_grid));
        dest += sizeof(iq2xxs_grid);
        std::memcpy(dest, iq2xs_grid, sizeof(iq2xs_grid));
        std::memcpy(dest + sizeof(iq2xs_grid), iq1s_grid, sizeof(iq1s_grid));
    }

    const U32 x = 0, xq = f.dim, gate = xq + f.dim + f.dim / 32, up = gate + f.ff;
    const U32 hidden = up + f.ff, hq = hidden + f.ff, out = hq + f.ff + f.ff / 32;
    const U32 scratchStride = out + f.dim;
    const U32 weightWords = U32(expertCount * residentSize / sizeof(U32));
    const U32 wordsPerWorkgroup = width * 8 * 16;
    const U32 readGroups = (weightWords + wordsPerWorkgroup - 1) / wordsPerWorkgroup;
    const U32 scratchWords = std::max(expertCount * scratchStride, streamRead ? readGroups * 8 : 0u);
    Buffer scratch(*dev, gpu, size_t(scratchWords) * sizeof(float));
    std::memcpy(scratch.ptr, f.input.data(), f.dim * sizeof(float));
    const auto stage = vk::ShaderStageFlagBits::eCompute;
    std::array<vk::DescriptorSetLayoutBinding,3> bindings;
    for (U32 i = 0; i < bindings.size(); ++i) bindings[i] = vk::DescriptorSetLayoutBinding(i, storage, 1, stage);
    auto descLayout = dev->createDescriptorSetLayoutUnique({{}, bindings});
    vk::PushConstantRange constants(stage, 0, sizeof(Params));
    auto layout = dev->createPipelineLayoutUnique({{}, *descLayout, constants});
    fs::path shader = MAYA_EXPERT_SPV;
    if (rowTile > 1) shader.replace_filename("expert-rows.spv");
    else if (packedDot) shader.replace_filename(subgroup ? "expert-subgroup.spv" : "expert-packed.spv");
    const auto code = load<U32>(shader, fs::file_size(shader) / 4);
    auto module = dev->createShaderModuleUnique({{}, code.size() * 4, code.data()});
    auto pipeline = [&](U32 operation, U32 format, U32 rows = 1) {
        const bool projection = operation == 1 || operation == 3 || operation == 4;
        const U32 waves = projection ? options.waves : 8;
        const U32 threads = width * ((tile && operation != 0) ? waves : 1u);
        require(threads <= props.limits.maxComputeWorkGroupInvocations && threads <= props.limits.maxComputeWorkGroupSize[0],
                "workgroup too large for this device");
        U32 tableWords = options.quartetLds && !trits && projection && format == 29 ? 162u : 1u;
        if (localTable && operation != 0) {
            tableWords = format == 29 ? 4096u : (format == 16 ? 512u : 1024u);
            require(tableWords * sizeof(U32) + 1024 <= props.limits.maxComputeSharedMemorySize,
                    "insufficient shared memory for the IQ table");
        }
        const std::array<U32, 19> data = {operation, format, threads, rows, U32(lookup), U32(wordLoads),
                                          U32(planar), split ? 2u : 1u, U32(grid), tableWords, U32(quartets),
                                          fixedShape ? (operation == 1 ? f.ff : f.dim) : 0u, fixedShape ? width : 0u,
                                          U32(affine), U32(vectors), rowTile, U32(compact), mixed, U32(options.waveQ8)};
        std::vector<vk::SpecializationMapEntry> entries;
        auto map = [&](U32 id) { entries.emplace_back(id, U32(id * sizeof(U32)), sizeof(U32)); };
        map(0);
        map(1);
        if (subgroup) { map(2); map(3); map(6); map(7); map(8); map(9); map(10); map(11); map(12); map(13); map(14); map(15); map(16); map(17); map(18); }
        if (packedDot) { map(4); map(5); }
        vk::SpecializationInfo spec(U32(entries.size()), entries.data(), sizeof(data), data.data());
        vk::PipelineShaderStageCreateInfo shaderStage({}, stage, *module, "main", &spec);
        if (subgroup) {
            shaderStage.pNext = &subgroupInfo;
            shaderStage.flags = vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroupsEXT;
        }
        return dev->createComputePipelineUnique({}, {{}, shaderStage, *layout}).value;
    };
    const bool fused = packedDot || variant == "fused";
    const bool specialize = fused || variant == "specialized";
    require(specialize || variant == "baseline", "unknown expert variant: " + variant);
    auto readKernel = streamRead ? pipeline(5, 0) : vk::UniquePipeline{};
    auto quant = pipeline(0, 0);
    const U32 downRows = tile32 ? 32 : (tile ? options.waves * rowTile : 1);
    const U32 gateRows = fuseQuant ? 32 : downRows;
    auto gateUp = pipeline(fuseQuant ? 4 : (fused ? 3 : 1), specialize ? f.gate_type : 0, gateRows);
    auto down = pipeline(1, specialize ? f.down_type : 0, downRows);
    auto activation = fused ? vk::UniquePipeline{} : pipeline(2, 0);
    const U32 setCount = bankCount + U32(options.gpuPack);
    vk::DescriptorPoolSize poolSize(storage, 3 * setCount);
    auto pool = dev->createDescriptorPoolUnique({{}, setCount, poolSize});
    std::vector<vk::DescriptorSetLayout> bankLayouts(setCount, *descLayout);
    auto sets = dev->allocateDescriptorSets({*pool, bankLayouts});
    for (U32 bank = 0; bank < bankCount; ++bank) {
        const auto& weightBuffer = bank == 0 ? weights : *otherBanks[bank - 1];
        const vk::Buffer handles[] = {*weightBuffer.buffer, *tables.buffer, *scratch.buffer};
        for (U32 i = 0; i < 3; ++i) {
            vk::DescriptorBufferInfo info(handles[i], 0, VK_WHOLE_SIZE);
            dev->updateDescriptorSets(vk::WriteDescriptorSet(sets[bank], i, 0, 1, storage, nullptr, &info), {});
        }
    }
    auto cmdPool = dev->createCommandPoolUnique({{}, family});
    auto commands = dev->allocateCommandBuffers({*cmdPool, vk::CommandBufferLevel::ePrimary, serial ? expertCount : bankCount});
    auto fence = dev->createFenceUnique({});
    vk::UniqueQueryPool timestamps;
    const auto bits = families[family].timestampValidBits;
    const U32 queryCapacity = stageTime ? 8u : 2u;  // start, at most six dispatches, end
    U32 usedQueries = 1;
    std::vector<std::string> stageNames;
    if (gpuTime) {
        require(bits > 0, "queue does not support timestamps");
        timestamps = dev->createQueryPoolUnique({{}, vk::QueryType::eTimestamp, queryCapacity});
    }
    auto record = [&](vk::CommandBuffer cmd, U32 first, vk::DescriptorSet set) {
        cmd.begin(vk::CommandBufferBeginInfo{});
        if (gpuTime) {
            usedQueries = 1;
            cmd.resetQueryPool(*timestamps, 0, queryCapacity);
            cmd.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, *timestamps, 0);
        }
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set, {});
        auto barrier = [&](auto srcStage, auto dstStage, auto srcAccess, auto dstAccess) {
            cmd.pipelineBarrier(srcStage, dstStage, {}, vk::MemoryBarrier(srcAccess, dstAccess), {}, {});
        };
        auto dispatch = [&](const char* name, vk::Pipeline kernel, U32 groups, Params p, bool sharedInput = false, bool sharedOutput = false) {
            p.weightStride = U32(residentSize);
            p.srcStride = sharedInput ? 0u : scratchStride;
            p.dstStride = sharedOutput ? 0u : scratchStride;
            p.src += first * p.srcStride;
            p.dst += first * p.dstStride;
            p.quantDst += first * p.dstStride;
            p.matrix += first * p.weightStride;
            p.up += first * p.weightStride;
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, kernel);
            p.weightGroups = (f.dim / 32) * f.ff;
            cmd.pushConstants(*layout, stage, 0, sizeof(p), &p);
            cmd.dispatch(groups, grid && !sharedOutput ? expertCount : 1u, 1);
            if (scoped && (kernel != *down)) {
                vk::BufferMemoryBarrier dependency(writeAccess, readAccess, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                                   *scratch.buffer, 0, VK_WHOLE_SIZE);
                cmd.pipelineBarrier(compute, compute, {}, {}, dependency, {});
            } else if (!scoped) {
                barrier(compute, compute, writeAccess, readAccess | writeAccess);
            }
            if (stageTime) {
                stageNames.emplace_back(name);
                cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *timestamps, usedQueries++);
            }
        };
        barrier(vk::PipelineStageFlagBits::eHost, compute, vk::AccessFlagBits::eHostWrite, readAccess);
        if (streamRead) {
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *readKernel);
            const Params params{weightWords, 0, 0, 0, 0, 0, 0};
            cmd.pushConstants(*layout, stage, 0, sizeof(params), &params);
            cmd.dispatch(readGroups, 1, 1);
        } else {
            dispatch("input_q8", *quant, f.dim / 32, {f.dim, 0, 0, x, xq, 0, 0}, true, true);
            if (fused) {
                dispatch("gate_up", *gateUp, f.ff / gateRows,
                         {f.dim, f.gate_type, offsets[0], xq, hidden, offsets[1], f.limit, hq, f.ff}, true);
            } else {
                dispatch("gate", *gateUp, f.ff, {f.dim, f.gate_type, offsets[0], xq, gate, 0, 0});
                dispatch("up", *gateUp, f.ff, {f.dim, f.gate_type, offsets[1], xq, up, 0, 0});
                dispatch("activation", *activation, f.ff / 32, {f.ff, 0, 0, gate, hidden, up, f.limit});
            }
            if (!fuseQuant) dispatch("hidden_q8", *quant, f.ff / 32, {f.ff, 0, 0, hidden, hq, 0, 0});
            dispatch("down", *down, f.dim / downRows, {f.ff, f.down_type, offsets[2], hq, out, 0, 0});
        }
        barrier(compute, vk::PipelineStageFlagBits::eHost, writeAccess, vk::AccessFlagBits::eHostRead);
        if (gpuTime) {
            if (stageTime) stageNames.emplace_back("completion");
            cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *timestamps, usedQueries++);
        }
        cmd.end();
    };
    for (U32 i = 0; i < commands.size(); ++i) record(commands[i], serial ? i : 0, sets[serial ? 0 : i]);
    auto submitOne = [&](vk::CommandBuffer cmd) {
        vk::SubmitInfo submit({}, {}, cmd);
        dev->resetFences(*fence);
        queue.submit(submit, *fence);
        if (pollUs > 0) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(pollUs);
            do {
                if (dev->getFenceStatus(*fence) == vk::Result::eSuccess) return;
            } while (std::chrono::steady_clock::now() < until);
        }
        require(dev->waitForFences(*fence, true, UINT64_MAX) == vk::Result::eSuccess, "GPU fence failed");
    };
    std::unique_ptr<Buffer> original;
    std::array<vk::UniquePipeline,3> packPipelines;
    vk::CommandBuffer packCommand;
    if (admitted < expertCount) {
        for (U32 i = admitted; i < expertCount; ++i)
            prepareCpu(i, static_cast<uint8_t*>(weights.ptr) + i*residentSize);
    }
    std::cout << "admitted_experts " << admitted << " routed_experts " << expertCount << '\n';
    if (options.gpuPack) {
        original = std::make_unique<Buffer>(*dev, gpu, admitted * f.weights.size(), options.pinnedSource);
        const vk::Buffer handles[] = {*original->buffer, *tables.buffer, *weights.buffer};
        for (U32 i = 0; i < 3; ++i) {
            vk::DescriptorBufferInfo info(handles[i], 0, VK_WHOLE_SIZE);
            dev->updateDescriptorSets(vk::WriteDescriptorSet(sets.back(), i, 0, 1, storage, nullptr, &info), {});
        }
        packCommand = dev->allocateCommandBuffers({*cmdPool, vk::CommandBufferLevel::ePrimary, 1}).front();
        packCommand.begin(vk::CommandBufferBeginInfo{});
        packCommand.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, sets.back(), {});
        packCommand.pipelineBarrier(vk::PipelineStageFlagBits::eHost, compute, {},
            vk::MemoryBarrier(vk::AccessFlagBits::eHostWrite, readAccess), {}, {});
        for (U32 role = 0; role < offsets.size(); ++role) {
            const U32 type = role == 2 ? f.down_type : f.gate_type;
            packPipelines[role] = pipeline(6, type);
            Params p{};
            p.matrix = f.offset[role];
            p.dst = offsets[role]/4;
            p.weightGroups = U32(blocks * 8);
            p.weightStride = U32(f.weights.size());
            p.dstStride = U32(residentSize/4);
            packCommand.bindPipeline(vk::PipelineBindPoint::eCompute, *packPipelines[role]);
            packCommand.pushConstants(*layout, stage, 0, sizeof(p), &p);
            const U32 threads = width*8;
            packCommand.dispatch((p.weightGroups/4+threads-1)/threads, admitted, 1);
        }
        packCommand.pipelineBarrier(compute, compute | vk::PipelineStageFlagBits::eHost, {},
            vk::MemoryBarrier(writeAccess, readAccess | vk::AccessFlagBits::eHostRead), {}, {});
        packCommand.end();
    }
    if (options.dmaCache) {
        original = std::make_unique<Buffer>(*dev, gpu, admitted * residentSize, true);
        packCommand = dev->allocateCommandBuffers({*cmdPool, vk::CommandBufferLevel::ePrimary, 1}).front();
        packCommand.begin(vk::CommandBufferBeginInfo{});
        packCommand.copyBuffer(*original->buffer, *weights.buffer, vk::BufferCopy(0, 0, admitted*residentSize));
        packCommand.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, compute, {},
            vk::MemoryBarrier(vk::AccessFlagBits::eTransferWrite, readAccess), {}, {});
        packCommand.end();
    }
    std::vector<uint8_t> hostStage(options.hostStage || options.verify ? residentSize : 0);
    using Clock = std::chrono::steady_clock;
    auto elapsedUs = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b-a).count(); };
    if (options.pinnedSource || options.dmaCache) {
        const auto start = Clock::now();
        for (U32 i = 0; i < admitted; ++i) {
            if (options.dmaCache) {
                prepareCpu(i, static_cast<uint8_t*>(original->ptr) + i*residentSize);
            } else {
                auto* host = static_cast<uint8_t*>(direct ? weights.ptr : original->ptr);
                std::memcpy(host+i*f.weights.size(), fixtures[i].weights.data(), f.weights.size());
            }
        }
        std::cout << "host_cache_fill_us " << elapsedUs(start, Clock::now()) << '\n';
    }
    for (int attempt = 0; attempt < std::max(1, options.runs); ++attempt) {
        const auto start = Clock::now();
        if (!options.pinnedSource && !options.dmaCache) for (U32 i = 0; i < admitted; ++i) {
            auto* dest = static_cast<uint8_t*>(weights.ptr) + i * residentSize;
            if (original) {
                std::memcpy(static_cast<uint8_t*>(original->ptr) + i*f.weights.size(),
                            fixtures[i].weights.data(), f.weights.size());
            } else if (options.hostStage) {
                prepareCpu(i, hostStage.data());
                std::memcpy(dest, hostStage.data(), residentSize);
            } else if (options.runs || !planar) prepareCpu(i, dest);
            else {
                const auto before = Clock::now();
                prepareCpu(i, dest);
                std::cout << "repack_us " << elapsedUs(before, Clock::now()) << '\n';
            }
        }
        if (original) submitOne(packCommand);
        const auto ready = Clock::now();
        if (options.runs) {
            // Complete the first projection before stopping the cold-path timer.
            if (serial) { for (auto cmd : commands) submitOne(cmd); }
            else submitOne(commands.front());
            auto done = Clock::now();
            std::cout << "admission_us " << elapsedUs(start, ready) << " first_forward_us "
                      << elapsedUs(start, done) << '\n';
        }
    }
    if (options.verify) {
        for (U32 i = 0; i < expertCount; ++i) {
            prepareCpu(i, hostStage.data());
            auto* deviceBytes = static_cast<const uint8_t*>(weights.ptr) + i*residentSize;
            require(std::memcmp(deviceBytes, hostStage.data(), residentSize) == 0, "GPU packed bytes differ");
        }
        std::cout << "verified_pack_bytes " << expertCount*residentSize << '\n';
    }
    // The staging allocation is only needed until the prepared weights are visible.
    original.reset();
    for (auto& bank : otherBanks) std::memcpy(bank->ptr, weights.ptr, expertCount * residentSize);
    U32 nextBank = 0;
    auto submitAndWait = [&] {
        if (serial) {
            for (auto cmd : commands) submitOne(cmd);
        } else {
            submitOne(commands[nextBank]);
            if (++nextBank == bankCount) nextBank = 0;
        }
    };
    if (gpuTime) {
        const uint64_t mask = UINT64_MAX >> (64 - bits);
        for (int i = -3; i < iterations; ++i) {
            submitAndWait();
            if (i < 0) continue;
            std::array<uint64_t,8> ticks{};
            auto status = dev->getQueryPoolResults(*timestamps, 0, usedQueries, sizeof(ticks), ticks.data(), sizeof(uint64_t),
                                                   vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
            require(status == vk::Result::eSuccess, "GPU timestamps unavailable");
            if (stageTime) {
                for (U32 j = 1; j < usedQueries; ++j) {
                    const auto delta = (ticks[j] - ticks[j-1]) & mask;
                    std::cout << "stage_us " << stageNames[j-1] << ' ' << double(delta) * props.limits.timestampPeriod / 1000.0 << '\n';
                }
            }
            const auto elapsed = (ticks[usedQueries-1] - ticks[0]) & mask;
            std::cout << "gpu_us " << double(elapsed) * props.limits.timestampPeriod / 1000.0 << '\n';
        }
    } else {
#ifdef __linux__
        timespec before{}, after{};
        const bool timed = clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before) == 0;
#endif
        measure(iterations, submitAndWait);
#ifdef __linux__
        if (timed && clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after) == 0) {
            const double us = (after.tv_sec - before.tv_sec) * 1e6 + (after.tv_nsec - before.tv_nsec) / 1e3;
            std::cout << "thread_cpu_us_per_call " << us / (iterations + 3) << '\n';
        }
#endif
    }
    if (streamRead) {
        U32 expected = 0, actual = 0;
        // The modeled bandwidth test also checks every byte it reads.
        for (size_t i = 0; i < size_t(weightWords) * 4; i += 4) {
            U32 word;
            std::memcpy(&word, static_cast<const uint8_t*>(weights.ptr) + i, sizeof(word));
            expected ^= word;
        }
        auto partials = static_cast<const U32*>(scratch.ptr);
        for (size_t i = 0; i < readGroups * 8; ++i) actual ^= partials[i];
        require(actual == expected, "stream read checksum mismatch");
        std::cout << "verified_read_bytes " << size_t(weightWords) * 4 << '\n';
        return;
    }
    // Outside the timed interval, check the exact shared Q8 input as well
    // as the projections checked by the external scalar and HIP references.
    auto* qwords = static_cast<const U32*>(scratch.ptr) + xq;
    for (U32 block = 0; block < f.dim/32; ++block) {
        float peak = 0;
        for (U32 j = 0; j < 32; ++j) peak = std::max(peak, std::abs(f.input[32*block+j]));
        const float scale = peak/127.f;
        float actualScale;
        std::memcpy(&actualScale, qwords+f.dim+block, sizeof(float));
        require(actualScale == scale, "Q8 input scale mismatch at block " + std::to_string(block));
        for (U32 j = 0; j < 32; ++j) {
            U32 i = 32*block+j;
            U32 expected = U32(scale == 0 ? 0 : int(std::nearbyint(f.input[i]/scale))) & 255u;
            U32 actual = packedDot ? (qwords[options.waveQ8 ? (j/4)*(f.dim/32)+block : i/4] >> (8*(i%4))) : qwords[i];
            require((actual&255u) == expected, "Q8 input code mismatch at element " + std::to_string(i));
        }
    }
    auto* words = static_cast<float*>(scratch.ptr);
    for (U32 i = 0; i < expertCount; ++i) {
        const auto dest = expert_output(output, i);
        save(dest + ".hidden", words + i * scratchStride + hidden, f.ff);
        save(dest, words + i * scratchStride + out, f.dim);
    }
}
}
int main(int argc, char** argv) try {
    require(argc >= 5,
            "usage: maya-ds4-vulkan-expert FIXTURE OUTPUT PCI-ADDRESS|software ITERATIONS "
            "[baseline|specialized|fused|packed|packed-lut|subgroup|subgroup8|subgroup8-lut|subgroup8-words|subgroup8-words-lut|subgroup-q8|iq-planes|iq-words-split2|iq-planes-split2|iq-planes-rows32|iq-planes-lds8|iq-planes-lds32|iq-planes-shape|iq-quartets|iq-quartets-shape|iq-affine|iq-planes-vectors|iq-row2|iq-row4|iq-row8|iq-planes-direct|iq-planes-mask|iq-format-table|iq-format-hybrid|iq-format-raw|iq-format-trits] [--gpu-pack] [--pinned-source] [--dma-cache] [--verify-pack] [--host-stage] [--workgroup-waves N] [--fixed-shape] [--quartet-lds] [--wave-q8] [--fuse-q8] [--admission-runs N] [--admit-experts N] [--gpu-time|--stage-time] [--poll-us N] [--compute-queue] [--expert FIXTURE]... [--serial-experts] [--scoped-barriers] [--stream-read] [--weight-banks 1..3]");
    const int iterations = std::stoi(argv[4]);
    require(iterations >= 1 && iterations <= 1000, "iterations must be in [1,1000]");
    bool gpuTime = false, stageTime = false, computeOnly = false, serial = false, scoped = false, streamRead = false;
    std::vector<Fixture> fixtures;
    append_expert(fixtures, argv[1]);
    int pollUs = 0, banks = 1;
    Admission options;
    for (int i = 6; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--fixed-shape") options.fixed = true;
        else if (option == "--quartet-lds") options.quartetLds = true;
        else if (option == "--workgroup-waves" && i+1 < argc) {
            const int waves = std::stoi(argv[++i]);
            require(waves == 1 || waves == 2 || waves == 4 || waves == 8 || waves == 16,
                    "workgroup waves must be 1, 2, 4, 8 or 16");
            options.waves = U32(waves);
        }
        else if (option == "--admit-experts" && i+1 < argc) {
            const int count = std::stoi(argv[++i]);
            require(count >= 1 && count <= 64, "admission count must be in [1,64]");
            options.admitted = U32(count);
        }
        else if (option == "--pinned-source") options.pinnedSource = true;
        else if (option == "--dma-cache") options.dmaCache = true;
        else if (option == "--gpu-pack") options.gpuPack = true;
        else if (option == "--verify-pack") options.verify = true;
        else if (option == "--host-stage") options.hostStage = true;
        else if (option == "--wave-q8") options.waveQ8 = true;
        else if (option == "--fuse-q8") options.fuseQ8 = true;
        else if (option == "--admission-runs" && i+1 < argc) {
            options.runs = std::stoi(argv[++i]);
            require(options.runs >= 1 && options.runs <= 100, "admission runs must be in [1,100]");
        }
        else if (option == "--gpu-time") gpuTime = true;
        else if (option == "--stage-time") stageTime = gpuTime = true;
        else if (option == "--compute-queue") computeOnly = true;
        else if (option == "--expert" && i + 1 < argc) append_expert(fixtures, argv[++i]);
        else if (option == "--scoped-barriers") scoped = true;
        else if (option == "--stream-read") streamRead = true;
        else if (option == "--weight-banks" && i + 1 < argc) {
            banks = std::stoi(argv[++i]);
            require(banks >= 1 && banks <= 3, "weight banks must be in [1,3]");
        }
        else if (option == "--serial-experts") serial = true;
        else if (option == "--poll-us" && i + 1 < argc) {
            pollUs = std::stoi(argv[++i]);
            require(pollUs >= 0 && pollUs <= 1000, "poll limit must be in [0,1000] us");
        } else throw std::runtime_error("unknown or incomplete option: " + option);
    }
    run(fixtures, argv[2], argv[3], iterations, argc >= 6 ? argv[5] : "baseline", gpuTime, pollUs, stageTime, computeOnly, serial, scoped, streamRead, U32(banks), options);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
