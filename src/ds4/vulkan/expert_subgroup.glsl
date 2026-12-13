// One subgroup computes one matrix row. The launch fixes the subgroup width and
// assigns one or several rows to each workgroup. Decode GGUF weights in place.
layout(constant_id = 3) const uint rowsPerGroup = 1;
shared float hiddenTile[32];

void quantize32(vec4 v, uint dst, uint width, uint block) {
    uint lane = gl_SubgroupInvocationID;
    vec4 a = abs(v);
    float scale = subgroupMax(max(max(a.x, a.y), max(a.z, a.w))) / 127.0;
    if (lane < 8) {
        uvec4 q = scale == 0.0 ? uvec4(0) : uvec4(ivec4(roundEven(v / scale))) & 255u;
        data[dst + block * 8 + lane] = q.x | (q.y << 8) | (q.z << 16) | (q.w << 24);
    }
    if (lane == 0) data[dst + width + block] = floatBitsToUint(scale);
}

void main() {
    uint group = gl_WorkGroupID.x;
    uint lane = gl_SubgroupInvocationID;
    if (operation == 0) {
        vec4 v = vec4(0);
        if (lane < 8) {
            uint j = inputBase() + group * 32 + lane * 4;
            v = uintBitsToFloat(uvec4(data[j], data[j+1], data[j+2], data[j+3]));
        }
        quantize32(v, outputBase(), p.cols, group);
        return;
    }

    prepareGrid();
    uint bytes = weightFormat() == 29 ? 56 : (weightFormat() == 16 ? 66 : 74);
    for (uint slot = gl_SubgroupID; slot < rowsPerGroup; slot += gl_NumSubgroups) {
        uint row = group * rowsPerGroup + slot;
        uint base = row * (p.cols / 256) * bytes;
        precise float gate = 0.0, up = 0.0;
        for (uint work = lane; work < (p.cols / 32) * laneParts; work += gl_SubgroupSize) {
            uint g = work / laneParts, part = work % laneParts;
            uint matrixGroup = row * (p.cols / 32) + g;
            uint offset = base + (g / 8) * bytes;
            gate += dot32(gateBase() + offset, g % 8, g * 32, gateBase(), matrixGroup, part);
            if (operation != 1) up += dot32(upBase() + offset, g % 8, g * 32, upBase(), matrixGroup, part);
        }
        float result = subgroupAdd(gate);
        if (operation != 1) result = swiglu(result, subgroupAdd(up));
        if (lane == 0) {
            data[outputBase() + row] = floatBitsToUint(result);
            if (operation == 4) hiddenTile[slot] = result;
        }
    }
    // The complete group of 32 hidden values is now available to derive the
    // same scale as the standalone Q8 pass, before the next dispatch.
    if (operation == 4) {
        barrier();
        if (gl_SubgroupID == 0) {
            vec4 v = vec4(0);
            if (lane < 8) {
                uint j = lane * 4;
                v = vec4(hiddenTile[j], hiddenTile[j+1], hiddenTile[j+2], hiddenTile[j+3]);
            }
            quantize32(v, hiddenQuantBase(), p.hiddenWidth, group);
        }
    }
}
