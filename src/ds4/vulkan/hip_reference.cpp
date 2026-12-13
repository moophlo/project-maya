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
    require(argc >= 5, "usage: maya-ds4-hip-expert FIXTURE OUTPUT PCI-ADDRESS ITERATIONS [--expert FIXTURE]...");
    std::vector<Fixture> fixtures;
    append_expert(fixtures, argv[1]);
    for (int i = 5; i < argc; i += 2) {
        require(std::string(argv[i]) == "--expert" && i + 1 < argc, "expected --expert FIXTURE");
        append_expert(fixtures, argv[i+1]);
    }
    const auto& f = fixtures.front();
    const int count = int(fixtures.size());
    int id;
    check(hipDeviceGetByPCIBusId(&id, argv[3]));
    check(hipSetDevice(id));
    char bus[32]{};
    check(hipDeviceGetPCIBusId(bus, sizeof(bus), id));
    std::cout << "hip_pci " << bus << '\n';
    DeviceBuffer<uint8_t> weights(count * f.weights.size());
    DeviceBuffer<unsigned long long> plan(count);
    DeviceBuffer<float> x(f.dim), hidden(count * f.ff), out(count * f.dim), xd(f.dim / 32), hd(count * f.ff / 32);
    DeviceBuffer<int8_t> xq(f.dim), hq(count * f.ff);
    std::vector<unsigned long long> addresses(count);
    for (int i = 0; i < count; ++i) {
        auto* blob = weights.ptr + i * f.weights.size();
        addresses[i] = reinterpret_cast<unsigned long long>(blob);
        check(hipMemcpy(blob, fixtures[i].weights.data(), f.weights.size(), hipMemcpyHostToDevice));
    }
    check(hipMemcpy(plan.ptr, addresses.data(), count * sizeof(addresses[0]), hipMemcpyHostToDevice));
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
        require(gg::iq::gate_up(a, count, 1, nullptr), "HIP rejected gate/up");
        gg::q8_round(hidden.ptr, count * f.ff, hq.ptr, hd.ptr, nullptr);
        require(gg::iq::down(a, count, 1, nullptr), "HIP rejected down");
        check(hipGetLastError());
        check(hipDeviceSynchronize());
    });
    std::vector<float> result(std::max(f.ff, f.dim));
    for (int i = 0; i < count; ++i) {
        const auto dest = expert_output(argv[2], i);
        check(hipMemcpy(result.data(), hidden.ptr + i * f.ff, f.ff * sizeof(float), hipMemcpyDeviceToHost));
        save(dest + ".hidden", result.data(), f.ff);
        check(hipMemcpy(result.data(), out.ptr + i * f.dim, f.dim * sizeof(float), hipMemcpyDeviceToHost));
        save(dest, result.data(), f.dim);
    }
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }

