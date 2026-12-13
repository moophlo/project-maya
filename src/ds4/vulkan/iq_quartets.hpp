#pragma once
#include "fixture.hpp"
#include "ik2_iq_tables.h"
#include <cstring>

namespace expert_test {
// An IQ2 quartet consists of four ternary magnitudes and four sign bits.
// IQ1 uses four ternary values and one common delta. Both signed dictionaries
// together occupy 5,832 bytes, independent of the number of resident experts.
struct QuartetTables {
    std::array<uint32_t, 81 * 16 + 81 * 2> gpu{};
    std::array<std::array<uint32_t, 3>, 81 * 16 + 81 * 2> planes{};
    std::array<uint32_t, 256 * 128> xxs{};
    std::array<uint32_t, 512 * 128> xs{};
    std::array<uint32_t, 2048 * 2> iq1{};
    static constexpr int magnitude[3] = {8, 25, 43};
    QuartetTables() {
        for (unsigned base = 0; base < 81; ++base) {
            for (unsigned pattern = 0; pattern < 16; ++pattern) {
                unsigned digits = base;
                for (unsigned j = 0; j < 4; ++j, digits /= 3) {
                    const int trit = digits % 3;
                    const int value = magnitude[trit] * ((pattern >> j & 1) ? -1 : 1);
                    gpu[base * 16 + pattern] |= uint32_t(uint8_t(value)) << (8 * j);
                    if (pattern < 2) {
                        const int deltaValue = (trit - 1) * 8 + (pattern ? -1 : 1);
                        gpu[1296 + base * 2 + pattern] |= uint32_t(uint8_t(deltaValue)) << (8 * j);
                    }
                }
            }
        }
        // A signed IQ2 value is exactly -76 + 33a + 51b + 68c.
        // IQ1, including its delta, is exactly -17 + 8a + 10b + 16c.
        // Keep the three one-bit selectors for four adjacent bytes in parallel.
        for (size_t id = 0; id < gpu.size(); ++id) {
            const bool iq1 = id >= 1296;
            for (unsigned j = 0; j < 4; ++j) {
                unsigned byte = (gpu[id] >> (8*j)) & 255;
                int value = byte < 128 ? int(byte) : int(byte)-256;
                unsigned code = 0;
                for (; code < 8; ++code) {
                    int a = code&1, b = (code>>1)&1, c = code>>2;
                    if ((iq1 ? -17+8*a+10*b+16*c : -76+33*a+51*b+68*c) == value) break;
                }
                require(code != 8, "IQ coefficient has no exact bitplane encoding");
                for (unsigned bit = 0; bit < 3; ++bit)
                    planes[id][bit] |= ((code>>bit)&1) << (8*j);
            }
        }
        auto encode = [&](const auto& grids, auto& ids, bool ternary) {
            const unsigned patterns = ternary ? 2 : 128;
            for (size_t grid = 0; grid < std::size(grids); ++grid) {
                unsigned base[2]{};
                for (int j = 7; j >= 0; --j) {
                    const auto byte = uint8_t(grids[grid] >> (8 * j));
                    unsigned trit = ternary ? unsigned((byte < 128 ? int(byte) : int(byte)-256) + 1)
                                            : (byte == 8 ? 0u : (byte == 25 ? 1u : 2u));
                    require(trit < 3 && (ternary || magnitude[trit] == byte), "unexpected IQ grid magnitude");
                    base[j/4] = base[j/4] * 3 + trit;
                }
                for (unsigned p = 0; p < patterns; ++p) {
                    unsigned signs = p;
                    for (unsigned j = 0; j < 7; ++j) signs ^= ((p >> j) & 1u) << 7;
                    const unsigned low = ternary ? base[0]*2+p : base[0]*16+(signs&15);
                    const unsigned high = ternary ? base[1]*2+p : base[1]*16+(signs>>4);
                    ids[grid*patterns+p] = low | (high<<16);
                }
            }
        };
        encode(ik2_iq::host::iq2xxs_grid, xxs, false);
        encode(ik2_iq::host::iq2xs_grid, xs, false);
        encode(ik2_iq::host::iq1s_grid, iq1, true);
    }
};
inline uint16_t iq_half(const uint8_t* src) {
    return uint16_t(src[0]) | uint16_t(src[1]) << 8;
}
inline uint32_t iq_word(const uint8_t* src) {
    return uint32_t(iq_half(src)) | uint32_t(iq_half(src+2)) << 16;
}
// Four quartets share a word. Each byte holds four unsigned ternary digits
// at the same activation lane. Scale and delta fields share one halfword.
inline void pack_iq1_trits(const uint8_t* src, uint8_t* dst, size_t blocks) {
    const size_t groups = 8*blocks;
    for (size_t block = 0; block < blocks; ++block, src += 56) {
        uint16_t scale = 0;
        for (unsigned j = 0; j < 4; ++j) scale |= (iq_half(src+48+2*j)>>12) << (4*j);
        std::memcpy(dst+10*groups+2*block, &scale, 2);
        for (unsigned g = 0; g < 8; ++g) {
            uint32_t packed[2]{};
            unsigned scalePair = iq_half(src+48+2*(g/2)) >> (6*(g%2));
            uint16_t meta = scalePair & 63;
            for (unsigned octet = 0; octet < 4; ++octet) {
                unsigned h = (iq_half(src+32+2*g)>>(4*octet))&15;
                uint64_t grid = ik2_iq::host::iq1s_grid[src[4*g+octet]+256*(h&7)];
                meta |= (h>>3) << (6+octet);
                for (unsigned j = 0; j < 8; ++j) {
                    unsigned raw = (grid>>(8*j))&255;
                    unsigned trit = (raw+1)&255;
                    packed[octet/2] |= trit << (8*(j%4)+2*(2*(octet%2)+j/4));
                }
            }
            const size_t group = block*8+g;
            std::memcpy(dst+4*group, &packed[0], 4);
            std::memcpy(dst+4*(groups+group), &packed[1], 4);
            std::memcpy(dst+8*groups+2*group, &meta, 2);
        }
    }
}
inline unsigned quartet_block(unsigned type, bool affine) { return affine ? 106 : (type == 29 ? 74 : 98); }
inline void repack_quartet_matrix(const uint8_t* src, uint8_t* dst, size_t blocks,
                                  unsigned type, const QuartetTables& tables, bool affine) {
    const size_t groups = 8 * blocks;
    const bool ternary = type == 29;
    auto* metadata = dst + groups * (affine ? 12 : 8);
    auto* scales = metadata + groups * ((ternary || affine) ? 1 : 4);
    for (size_t block = 0; block < blocks; ++block, src += block_size(type)) {
        uint16_t global = iq_half(src);
        if (ternary) {
            global = 0;
            for (unsigned i = 0; i < 4; ++i) global |= (iq_half(src+48+2*i) >> 12) << (4*i);
        }
        std::memcpy(scales + 2*block, &global, 2);
        for (unsigned g = 0; g < 8; ++g) {
            const size_t group = block * 8 + g;
            uint32_t low[2]{}, upper = 0;
            std::array<uint32_t, 3> planes{};
            const uint32_t raw = type == 16 ? iq_word(src+6+g*8) : 0;
            for (unsigned octet = 0; octet < 4; ++octet) {
                uint32_t ids;
                if (ternary) {
                    const unsigned h = (iq_half(src+32+g*2) >> (4*octet)) & 15;
                    ids = tables.iq1[2 * (src[g*4+octet] + (h&7)*256) + (h>>3)];
                } else if (type == 16) {
                    ids = tables.xxs[128 * src[2+8*g+octet] + ((raw>>(7*octet))&127)];
                } else {
                    unsigned code = iq_half(src+2+8*g+2*octet);
                    ids = tables.xs[128*(code&511) + (code>>9)];
                }
                for (unsigned half = 0; half < 2; ++half) {
                    const unsigned j = 2*octet+half, id = (ids>>(16*half))&0xffff;
                    if (affine) {
                        auto& pattern = tables.planes[(ternary ? 1296 : 0) + id];
                        for (unsigned bit = 0; bit < 3; ++bit) planes[bit] |= pattern[bit] << j;
                        continue;
                    }
                    low[j/4] |= (id&255) << (8*(j%4));
                    upper |= (id>>8) << (3*j);
                }
            }
            if (affine) {
                for (unsigned bit = 0; bit < 3; ++bit)
                    std::memcpy(dst+(bit*groups+group)*4, &planes[bit], 4);
            } else {
                std::memcpy(dst+group*4, &low[0], 4);
                std::memcpy(dst+(groups+group)*4, &low[1], 4);
            }
            if (ternary) {
                unsigned pair = iq_half(src+48+2*(g/2)) >> (6*(g%2));
                metadata[group] = (pair&7) | (((pair>>3)&7)<<4);
            } else {
                const unsigned scale = type == 16 ? 17*(raw>>28) : src[66+g];
                if (affine) metadata[group] = scale;
                else {
                    upper |= scale << 24;
                    std::memcpy(metadata+group*4, &upper, 4);
                }
            }
        }
    }
}
}
