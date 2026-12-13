#pragma once
#include "iq_quartets.hpp"
#include <vulkan/vulkan.hpp>
#include <iomanip>
#include <sstream>
namespace expert_vk {
using namespace expert_test;
constexpr auto compute = vk::PipelineStageFlagBits::eComputeShader;
constexpr auto readAccess = vk::AccessFlagBits::eShaderRead;
constexpr auto writeAccess = vk::AccessFlagBits::eShaderWrite;
constexpr auto storage = vk::DescriptorType::eStorageBuffer;
using U32 = uint32_t;
struct Params { U32 cols, format, matrix, src, dst, up; float limit; U32 quantDst = 0, hiddenWidth = 0, weightGroups = 0, weightStride = 0, srcStride = 0, dstStride = 0; };
static_assert(sizeof(Params) == 52);

inline std::string pci_address(vk::PhysicalDevice gpu) {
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
    Buffer(vk::Device dev, vk::PhysicalDevice gpu, size_t size, bool hostCache = false, vk::BufferUsageFlags usage = {}) : device(dev) {
        require(size <= gpu.getProperties().limits.maxStorageBufferRange, "descriptor range too large");
        buffer = dev.createBufferUnique({{}, size, vk::BufferUsageFlagBits::eStorageBuffer |
                                           vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst | usage});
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
// A single 8 KiB table maps an IQ1 octet to signed quartet IDs for
// either delta. Its 162 signed quartets occupy another 648 bytes.
inline std::vector<U32> mixedCodebooks(const QuartetTables& q) {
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

}
