#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace expert_test {
namespace fs = std::filesystem;
inline void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<typename T>
std::vector<T> load(const fs::path& path, size_t count) {
    require(fs::file_size(path) == count * sizeof(T), "incorrect length: " + path.string());
    std::vector<T> out(count);
    std::ifstream in(path, std::ios::binary);
    require(bool(in.read(reinterpret_cast<char*>(out.data()), count * sizeof(T))), "read: " + path.string());
    return out;
}
inline unsigned block_size(unsigned type) {
    if (type == 16) return 66;
    if (type == 17) return 74;
    if (type == 29) return 56;
    throw std::runtime_error("expected IQ2_XXS, IQ2_XS or IQ1_M");
}
struct Fixture {
    unsigned dim{}, ff{}, gate_type{}, down_type{};
    float limit{};
    std::array<unsigned,3> offset{};
    std::vector<uint8_t> weights;
    std::vector<float> input;
    explicit Fixture(const fs::path& dir) {
        std::ifstream meta(dir / "expert.txt");
        require(bool(meta >> dim >> ff >> gate_type >> down_type >> limit), "invalid expert.txt");
        for (unsigned n : {dim, ff})
            require(n >= 256 && n <= 8192 && n % 256 == 0, "unsupported matrix dimension");
        require(std::isfinite(limit) && limit >= 0, "invalid SwiGLU clamp");
        const char* names[] = {"gate.bin","up.bin","down.bin"};
        for (unsigned role = 0; role < 3; ++role) {
            offset[role] = weights.size();
            auto segment = load<uint8_t>(dir / names[role], size_t(dim) * ff / 256 *
                                         block_size(role == 2 ? down_type : gate_type));
            weights.insert(weights.end(), segment.begin(), segment.end());
        }
        input = load<float>(dir / "input.f32", dim);
        for (float v : input) require(std::isfinite(v), "nonfinite input");
    }
};
inline void append_expert(std::vector<Fixture>& fixtures, const fs::path& dir) {
    require(fixtures.size() < 8, "at most eight resident experts");
    fixtures.emplace_back(dir);
    const auto& first = fixtures.front();
    const auto& f = fixtures.back();
    require(f.dim == first.dim && f.ff == first.ff && f.gate_type == first.gate_type &&
            f.down_type == first.down_type && f.limit == first.limit && f.input == first.input,
            "routed experts must share shape, formats, clamp and token input");
}
inline std::string expert_output(const fs::path& path, size_t i) {
    return i ? path.string() + "." + std::to_string(i) : path.string();
}
inline void save(const fs::path& path, const float* data, unsigned n) {
    std::ofstream out(path, std::ios::binary);
    require(bool(out.write(reinterpret_cast<const char*>(data), n * sizeof(float))), "write: " + path.string());
}
// Identical boundary for both backends: warmed host submit through completion,
// excluding setup, model upload and readback. Emit raw samples for aggregation.
template<typename F>
void measure(int runs, F submit_and_wait) {
    require(runs >= 1 && runs <= 1000, "iterations must be in [1,1000]");
    for (int i = 0; i < 3; ++i) submit_and_wait();
    for (int i = 0; i < runs; ++i) {
        const auto start = std::chrono::steady_clock::now();
        submit_and_wait();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "sample_us " << std::chrono::duration<double, std::micro>(elapsed).count() << '\n';
    }
}
} // namespace expert_test

