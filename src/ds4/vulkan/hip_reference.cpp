#include "fixture.hpp"
#include "../ds4_gguf.cuh"
#include "../ds4_iq.cuh"
#include <hip/hip_runtime.h>
#include <cctype>

using namespace expert_test;
namespace gg = maya::ds4::gguf;
static void check(hipError_t result) {
    require(result == hipSuccess, hipGetErrorString(result));
}
template<typename T> struct DeviceBuffer {
    T* ptr = nullptr;
    explicit DeviceBuffer(size_t n) { check(hipMalloc(&ptr, n * sizeof(T))); }
    ~DeviceBuffer() { hipFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
};
int main(int argc, char** argv) try {
    require(argc == 5, "usage: maya-ds4-hip-expert FIXTURE OUTPUT PCI-ADDRESS ITERATIONS");
    const Fixture f(argv[1]);
    int id;
    check(hipDeviceGetByPCIBusId(&id, argv[3]));
    check(hipSetDevice(id));
    char bus[32]{};
    check(hipDeviceGetPCIBusId(bus, sizeof(bus), id));
    std::cout << "hip_pci " << bus << '\n';
    DeviceBuffer<uint8_t> weights(f.weights.size());
    DeviceBuffer<unsigned long long> plan(1);
    DeviceBuffer<float> x(f.dim), hidden(f.ff), out(f.dim), xd(f.dim / 32), hd(f.ff / 32);
    DeviceBuffer<int8_t> xq(f.dim), hq(f.ff);
    const auto address = reinterpret_cast<unsigned long long>(weights.ptr);
    check(hipMemcpy(weights.ptr, f.weights.data(), f.weights.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(plan.ptr, &address, sizeof(address), hipMemcpyHostToDevice));
    check(hipMemcpy(x.ptr, f.input.data(), f.dim * sizeof(float), hipMemcpyHostToDevice));
    gg::iq::Args a{};
    a.plan_ptr = plan.ptr;
    std::copy(f.offset.begin(), f.offset.end(), a.tr);
    a.n_embd = f.dim; a.n_ff = f.ff; a.limit = f.limit;
    a.tg = f.gate_type; a.td = f.down_type;
    a.xq = xq.ptr; a.xd = xd.ptr; a.hq = hq.ptr; a.hd = hd.ptr;
    a.h = hidden.ptr; a.part = out.ptr;
    measure(std::stoi(argv[4]), [&] {
        gg::q8_round(x.ptr, f.dim, xq.ptr, xd.ptr, nullptr);
        require(gg::iq::gate_up(a, 1, 1, nullptr), "HIP rejected gate/up");
        gg::q8_round(hidden.ptr, f.ff, hq.ptr, hd.ptr, nullptr);
        require(gg::iq::down(a, 1, 1, nullptr), "HIP rejected down");
        check(hipGetLastError());
        check(hipDeviceSynchronize());
    });
    std::vector<float> result(std::max(f.ff, f.dim));
    check(hipMemcpy(result.data(), hidden.ptr, f.ff * sizeof(float), hipMemcpyDeviceToHost));
    save(std::string(argv[2]) + ".hidden", result.data(), f.ff);
    check(hipMemcpy(result.data(), out.ptr, f.dim * sizeof(float), hipMemcpyDeviceToHost));
    save(argv[2], result.data(), f.dim);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }

