#pragma once
#include <cstddef>
namespace maya::ds4::routed_vk {
// Returns false before touching the plan when this launch belongs to HIP.
// The host engine still owns expert routing, CPU contributions and combination.
bool project(int layer, const int* ids, const unsigned long long* plan, const float* x,
             size_t xstride, float* part, int rows, int picks, int dim, int ff,
             int gateType, int downType, const size_t offsets[3], float limit, void* stream);
void reset();
}
