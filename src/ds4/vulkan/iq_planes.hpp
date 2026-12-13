#pragma once
#include "fixture.hpp"
#include <cstring>

namespace expert_test {
// Separate sub-block indices, signs and scales so successive shader lanes
// read contiguous words. Each matrix occupies exactly its original byte range.
inline std::vector<uint8_t> make_iq_planes(const Fixture& f, unsigned rowTile = 1) {
    std::vector<uint8_t> layout(f.weights.size());
    const size_t blocks = size_t(f.dim) * f.ff / 256, groups = 8 * blocks;
    for (unsigned role = 0; role < f.offset.size(); ++role) {
        const auto type = role == 2 ? f.down_type : f.gate_type;
        const auto bytes = block_size(type);
        const auto* src = f.weights.data() + f.offset[role];
        auto* dst = layout.data() + f.offset[role];
        // A tile of output rows shares each activation. Adjacent wave lanes
        // read adjacent rows of that tile at the same projection column.
        if (rowTile > 1) {
            const size_t blocksPerRow = (role == 2 ? f.ff : f.dim) / 256;
            for (size_t block = 0; block < blocks; ++block, src += bytes) {
                size_t row = block / blocksPerRow;
                size_t tileBase = (row / rowTile * blocksPerRow + block % blocksPerRow) * rowTile;
                size_t outBlock = tileBase + row % rowTile;
                for (unsigned g = 0; g < 8; ++g) {
                    const size_t j = tileBase * 8 + row % rowTile + g * rowTile;
                    if (type == 29) {
                        std::memcpy(dst+j*4, src+g*4, 4);
                        std::memcpy(dst+groups*4+j*2, src+32+g*2, 2);
                    } else {
                        std::memcpy(dst+j*4, src+2+g*8, 4);
                        std::memcpy(dst+(groups+j)*4, src+6+g*8, 4);
                        if (type == 17) dst[groups*8+blocks*2+j] = src[66+g];
                    }
                }
                if (type == 29) std::memcpy(dst+groups*6+outBlock*8, src+48, 8);
                else std::memcpy(dst+groups*8+outBlock*2, src, 2);
            }
            continue;
        }
        for (size_t block = 0; block < blocks; ++block, src += bytes) {
            const size_t group = 8 * block;
            if (type == 29) { // IQ1_M: 8 index words, 8 high halfwords, 4 scale halfwords
                std::memcpy(dst + group * 4, src, 32);
                std::memcpy(dst + groups * 4 + group * 2, src + 32, 16);
                std::memcpy(dst + groups * 6 + block * 8, src + 48, 8);
                continue;
            }
            // IQ2_XXS and IQ2_XS both store two words per 32 weights.
            for (size_t i = 0; i < 8; ++i) {
                std::memcpy(dst + (group + i) * 4, src + 2 + i * 8, 4);
                std::memcpy(dst + (groups + group + i) * 4, src + 6 + i * 8, 4);
            }
            std::memcpy(dst + groups * 8 + block * 2, src, 2);
            if (type == 17) std::memcpy(dst + groups * 8 + blocks * 2 + group, src + 66, 8);
        }
    }
    return layout;
}
}
