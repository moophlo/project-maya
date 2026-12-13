#include "fixture.hpp"
#include "ik2_exact.h"
using namespace expert_test;
namespace {
std::vector<float> rounded(std::vector<float> x) {
    for (size_t i = 0; i < x.size(); i += 32) {
        float amax = 0;
        for (size_t j = i; j < i + 32; ++j) amax = std::max(amax, std::abs(x[j]));
        float d = amax / 127.f;
        for (size_t j = i; j < i + 32; ++j) x[j] = d == 0 ? 0 : d * std::nearbyint(x[j] / d);
    }
    return x;
}
std::vector<float> project(const std::vector<float>& x, int rows, int type, const uint8_t* weights) {
    const auto stride = ik2::x::row_bytes(type, x.size());
    std::vector<float> result(rows);
    for (int r = 0; r < rows; ++r) {
        double dot = 0;
        for (size_t i = 0; i < x.size(); i += 16) {
            float decoded[16];
            ik2::x::iq_sub_weights(type, weights + r * stride, i / 16, decoded);
            for (int j = 0; j < 16; ++j) dot += double(decoded[j]) * x[i+j];
        }
        result[r] = float(dot);
    }
    return result;
}
}
int main(int argc, char** argv) try {
    require(argc == 3, "usage: maya-ds4-expert-reference FIXTURE OUTPUT");
    const Fixture f(argv[1]);
    const auto x = rounded(f.input);
    auto h = project(x, f.ff, f.gate_type, f.weights.data());
    auto u = project(x, f.ff, f.gate_type, f.weights.data() + f.offset[1]);
    for (unsigned i = 0; i < h.size(); ++i) {
        float gate = h[i], up = u[i];
        if (f.limit > 0) { gate = std::min(gate, f.limit); up = std::clamp(up, -f.limit, f.limit); }
        h[i] = gate / (1.f + std::exp(-gate)) * up;
    }
    save(std::string(argv[2]) + ".hidden", h.data(), f.ff);
    auto out = project(rounded(h), f.dim, f.down_type, f.weights.data() + f.offset[2]);
    save(argv[2], out.data(), f.dim);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }

