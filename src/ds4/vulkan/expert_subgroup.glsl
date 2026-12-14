// One subgroup computes one matrix row. The launch fixes the subgroup width and
// assigns one or several rows to each workgroup. Decode GGUF weights in place.
layout(constant_id = 3) const uint rowsPerGroup = 1;
shared float hiddenTile[32];
#ifdef MAYA_DIRECT
shared float partnerHiddenTile[32];
#endif
// Same storage binding, with aligned vector loads for the bandwidth diagnostic.
#ifndef MAYA_DIRECT
layout(set=0, binding=0, std430) readonly buffer WeightVectors { uvec4 weight4[]; };
#endif

void quantize32(vec4 v, uint dst, uint width, uint block) {
    uint lane = gl_SubgroupInvocationID;
    vec4 a = abs(v);
    float scale = q8Scale(subgroupMax(max(max(a.x, a.y), max(a.z, a.w))));
    if (lane < 8) {
        uvec4 q = uvec4(q8Integer(v.x, scale), q8Integer(v.y, scale),
                        q8Integer(v.z, scale), q8Integer(v.w, scale)) & 255u;
        data[dst + (waveQ8 ? lane * (width / 32) + block : block * 8 + lane)] = q.x | (q.y << 8) | (q.z << 16) | (q.w << 24);
    }
    if (lane == 0) data[dst + width + block] = floatBitsToUint(scale);
}

// Four consecutive groups per invocation give each metadata word one writer.
// All addressing is relative to the original GGUF and resident matrix offsets.
uint blockScale(uint src) {
    if (staticFormat != 29) return halfEven(src);
    uint bits = 0;
    for (uint j = 0; j < 4; ++j) bits |= (halfEven(src + 48 + 2*j) >> 12) << (4*j);
    return bits;
}

void prepareHybrid() {
    uint count = p.weightGroups;
    uint first = 4 * gl_GlobalInvocationID.x;
    if (first >= count) return;
    uint expert = gl_WorkGroupID.y;
    uint block = first / 8;
    uint bytes = staticFormat == 29 ? 56 : (staticFormat == 16 ? 66 : 74);
    uint src = p.matrix + expert * p.weightStride + block * bytes;
    uint dst = p.dst + expert * p.dstStride;
    uint metadata = 0;
    uint halfMeta[2] = uint[2](0,0);
    for (uint j = 0; j < 4; ++j) {
        uint g = (first & 7) + j;
        uint a, b;
        if (staticFormat == 29) {
            uint low = wordEven(src + 4*g);
            uint high = halfEven(src + 32 + 2*g);
            uint pair = halfEven(src+48+2*(g/2)) >> (6*(g%2));
            uint meta = pair & 63;
            uint planes[2] = uint[2](0,0);
            for (uint k = 0; k < 4; ++k) {
                uint h = (high >> (4*k)) & 15;
                uint grid = ((low >> (8*k)) & 255) + (h & 7)*256;
                uint ids = grids[1536+grid];
                if (mixedTable == 3) {
                    meta |= (h>>3) << (6+k);
                    for (uint q = 0; q < 2; ++q) {
                        uint positive = grids[3584+((ids>>(8*q))&255)];
                        uint trits = (((positive^0x80808080u)-0x79797979u)>>3)&0x03030303u;
                        planes[k/2] |= trits << (2*(2*(k%2)+q));
                    }
                } else {
                    uint signedPair = (ids >> ((h>>3)*16)) & 65535;
                    planes[k/2] |= signedPair << ((k%2)*16);
                }
            }
            a = planes[0]; b = planes[1];
            halfMeta[j/2] |= meta << (16*(j%2));
            metadata |= ((pair&7) | (((pair>>3)&7)<<4)) << (8*j);
        } else {
            a = wordEven(src+2+8*g);
            b = wordEven(src+6+8*g);
        }
        data[dst+first+j] = a;
        data[dst+count+first+j] = b;
    }
    uint tail = dst+2*count;
    if (staticFormat == 29) {
        if (mixedTable == 3) {
            data[tail+first/2] = halfMeta[0];
            data[tail+first/2+1] = halfMeta[1];
        } else data[tail+first/4] = metadata;
    }
    if (staticFormat == 17) data[tail+count/16+first/4] = wordEven(src+66+(first&7));
    if ((first & 15) == 0) {
        uint scaleBase = tail + (staticFormat == 29 ? (mixedTable == 3 ? count/2 : count/4) : 0);
        data[scaleBase+block/2] = blockScale(src) | (blockScale(src+bytes)<<16);
    }
}

#ifdef MAYA_DIRECT
uint64_t mappedAddress(uint64_t h) {
    for (uint i = 0; i < 3; ++i) {
        Mapping m = regions[p.regionIndex + i];
        if (h >= m.hip && h - m.hip < m.size) return m.vk + (h - m.hip);
    }
    return 0;
}

// A decode or short speculative window fits in one wave32. Read each route
// once and group equal physical experts in registers before the projections.
void routeWave(out uint numActive, out uint jobs, out uint invalid) {
    uint lane = gl_SubgroupInvocationID;
    uint slot = (lane / p.picks) * 8 + lane % p.picks;
    uint64_t h = 0;
    if (lane < p.totalRows * p.picks) h = p.plan.address[slot];
    uint64_t address = h == 0 ? 0 : mappedAddress(h);
    uint pending = subgroupBallot(address != 0).x;
    numActive = bitCount(pending);
    invalid = bitCount(subgroupBallot(h != 0 && address == 0).x);
    uint base = routeMeta + 12;
    if (address != 0)
        data[base + 4 * 128 + bitCount(pending & gl_SubgroupLtMask.x)] = slot;

    jobs = 0;
    while (pending != 0) {
        uint leader = uint(findLSB(pending));
        uvec2 key = subgroupShuffle(unpackUint2x32(address), leader);
        uint matching = pending & subgroupBallot(all(equal(unpackUint2x32(address), key))).x;
        pending &= ~matching;
        while (matching != 0) {
            uint first = uint(findLSB(matching));
            matching &= matching - 1;
            uint partner = 0xffffffffu;
            if (matching != 0) {
                uint second = uint(findLSB(matching));
                partner = (second / p.picks) * 8 + second % p.picks;
                matching &= matching - 1;
            }
            if (lane == first) {
                uint pos = base + 4 * jobs;
                data[pos] = slot;
                data[pos + 1] = partner;
                data[pos + 2] = key.x;
                data[pos + 3] = key.y;
            }
            ++jobs;
        }
    }
}

void routeLongWindow(out uint numActive, out uint jobs, out uint invalid) {
    numActive=0; jobs=0; invalid=0;
    for(uint row=0; row<p.totalRows; ++row) for(uint pick=0; pick<p.picks; ++pick){
        uint slot=row*8+pick;
        uint64_t h=p.plan.address[slot];
        if(h==0)continue;
        uint64_t a = mappedAddress(h);
        if(a==0){++invalid;continue;}
        uint pbase=routeMeta+12;
        data[pbase+4*128+numActive++]=slot;
        uint j=0;
        for(;j<jobs;++j){
            uint pos=pbase+4*j;
            if(data[pos+1]==0xffffffffu && data[pos+2]==uint(a) && data[pos+3]==uint(a>>32)){
                data[pos+1]=slot;break;
            }
        }
        if(j==jobs){
            uint pos=pbase+4*jobs++;
            data[pos]=slot;data[pos+1]=0xffffffffu;data[pos+2]=uint(a);data[pos+3]=uint(a>>32);
        }
    }
}

void prepareRoutes() {
    uint numActive, jobs, invalid;
    if (p.totalRows * p.picks <= 32)
        routeWave(numActive, jobs, invalid);
    else if (gl_LocalInvocationIndex == 0)
        routeLongWindow(numActive, jobs, invalid);
    if (gl_LocalInvocationIndex == 0) {
        atomicAdd(picks,numActive);
        atomicAdd(weightJobs,jobs);
        if(invalid!=0)atomicAdd(unmapped,invalid);
        data[routeMeta]=2304/p.roleRows; data[routeMeta+1]=jobs;data[routeMeta+2]=1;
        data[routeMeta+3]=72; data[routeMeta+4]=numActive;data[routeMeta+5]=1;
        data[routeMeta+6]=5120/8;data[routeMeta+7]=jobs;data[routeMeta+8]=1;
    }
}
#endif

void main() {
    uint group = gl_WorkGroupID.x;
    uint lane = gl_SubgroupInvocationID;
    #ifdef MAYA_DIRECT
    if (operation == 0 && p.hiddenWidth == 0 && group == 0 && gl_WorkGroupID.y == 0)
        prepareRoutes();
    if(operation!=0){
        uint i=mapSlot();
        routeSlot=data[i];partnerSlot=data[i+1];
        currentExpert=Words((uint64_t(data[i+3])<<32)|data[i+2]);
    } else if (p.hiddenWidth!=0) routeSlot=data[routeMeta+12+4*128+gl_WorkGroupID.y];
#else
    if (operation == 6) { prepareHybrid(); return; }
    if (operation == 5) {
        uint vectors = p.cols / 4;
        uvec4 acc = uvec4(0);
        uint first = group * gl_WorkGroupSize.x * 4 + gl_LocalInvocationIndex;
        for (uint j = 0; j < 4; ++j) {
            uint at = first + j * gl_WorkGroupSize.x;
            if (at < vectors) acc ^= weight4[at];
        }
        uint digest = subgroupXor(acc.x ^ acc.y ^ acc.z ^ acc.w);
        if (lane == 0) data[group * gl_NumSubgroups + gl_SubgroupID] = digest;
        return;
    }
#endif
    if (operation == 0) {
        vec4 v = vec4(0);
        if (lane < 8) {
            uint j = inputBase() + group * 32 + lane * 4;
            #ifdef MAYA_DIRECT
            if (p.hiddenWidth == 0) {
                j = gl_WorkGroupID.y * p.cols + group * 32 + lane * 4;
                v = uintBitsToFloat(uvec4(p.inputX.word[j],p.inputX.word[j+1],p.inputX.word[j+2],p.inputX.word[j+3]));
            } else
#endif
            v = uintBitsToFloat(uvec4(data[j], data[j+1], data[j+2], data[j+3]));
        }
        quantize32(v, outputBase(), p.cols, group);
        return;
    }

    prepareGrid();
    uint bytes = weightFormat() == 29 ? 56 : (weightFormat() == 16 ? 66 : 74);
#ifdef MAYA_ROWS
    if (rowTile > 1) {
        uint row = group * rowsPerGroup + gl_SubgroupID * rowTile + lane % rowTile;
        uint groupsPerRow = matrixCols()/32;
        precise float gate = 0.0, up = 0.0;
        for (uint g = lane/rowTile; g < groupsPerRow; g += fixedWidth/rowTile) {
            uint j = row*groupsPerRow + g;
            gate += dot32(0, g%8, g*32, gateBase(), j, 0);
            if (operation != 1) up += dot32(0, g%8, g*32, upBase(), j, 0);
        }
        for (uint step = fixedWidth/2; step >= rowTile; step /= 2) {
            gate += subgroupShuffleXor(gate, step);
            if (operation != 1) up += subgroupShuffleXor(up, step);
        }
        if (lane < rowTile) data[outputBase()+row] = floatBitsToUint(operation == 1 ? gate : swiglu(gate,up));
        return;
    }
#endif
    for (uint slot = gl_SubgroupID; slot < rowsPerGroup; slot += gl_NumSubgroups) {
        uint row = group * rowsPerGroup + slot;
        uint base = row * (matrixCols() / 256) * bytes;
        precise float gate = 0.0, up = 0.0;
#ifdef MAYA_DIRECT
        precise float gate2 = 0.0, up2 = 0.0;
        uint firstSlot=routeSlot;
#endif
        for (uint work = lane; work < (matrixCols() / 32) * laneParts; work += (fixedWidth != 0 ? fixedWidth : gl_SubgroupSize)) {
            uint g = work / laneParts, part = work % laneParts;
            uint matrixGroup = row * (matrixCols() / 32) + g;
            uint offset = base + (g / 8) * bytes;
            gate += dot32(gateBase() + offset, g % 8, g * 32, gateBase(), matrixGroup, part);
            if (operation != 1) up += dot32(upBase() + offset, g % 8, g * 32, upBase(), matrixGroup, part);
#ifdef MAYA_DIRECT
            if(partnerSlot!=0xffffffffu){
                routeSlot=partnerSlot;
                gate2 += dot32(gateBase()+offset,g%8,g*32,gateBase(),matrixGroup,part);
                if(operation!=1)up2 += dot32(upBase()+offset,g%8,g*32,upBase(),matrixGroup,part);
                routeSlot=firstSlot;
            }
#endif
        }
        float result = subgroupAdd(gate);
        if (operation != 1) result = swiglu(result, subgroupAdd(up));
#ifdef MAYA_DIRECT
        if(partnerSlot!=0xffffffffu){
            float result2=subgroupAdd(gate2);
            if(operation!=1)result2=swiglu(result2,subgroupAdd(up2));
            if(lane==0){
                routeSlot=partnerSlot;
                if(operation==1)p.result.word[routeSlot*5120+row]=floatBitsToUint(result2);
                else if (operation == 4) partnerHiddenTile[slot] = result2;
                else data[outputBase()+row]=floatBitsToUint(result2);
                routeSlot=firstSlot;
            }
        }
#endif
        if (lane == 0) {
#ifdef MAYA_DIRECT
            if (operation==1) p.result.word[expertIndex()*5120 + row] = floatBitsToUint(result);
            else if (operation != 4)
#endif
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
#ifdef MAYA_DIRECT
            if (partnerSlot != 0xffffffffu) {
                vec4 partner = vec4(0);
                if (lane < 8) {
                    uint j = lane * 4;
                    partner = vec4(partnerHiddenTile[j], partnerHiddenTile[j+1],
                                   partnerHiddenTile[j+2], partnerHiddenTile[j+3]);
                }
                quantize32(partner, p.quantDst + partnerSlot * p.dstStride, p.hiddenWidth, group);
            }
#endif
        }
    }
}
