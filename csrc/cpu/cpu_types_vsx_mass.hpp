/*
 * IBM MASS Library Integration for vLLM POWER8
 * Added by Scott (Scottcjn) - 2025
 *
 * Replaces scalar exp/tanh/erf with vectorized MASS functions
 * for 4-8x speedup on transcendental operations.
 *
 * Requires: IBM MASS library (/opt/ibm/mass/lib)
 * Link with: -lmassvp8 -lmass
 */

#ifndef CPU_TYPES_VSX_MASS_HPP
#define CPU_TYPES_VSX_MASS_HPP

#ifdef GGML_USE_MASS

#include <massv.h>  // IBM MASS vector functions

namespace vec_op {
namespace mass {

/*
 * vsexp4 - Vectorized exp() for 4 floats
 * 4-8x faster than scalar std::exp loop
 */
static inline __vector float vsexp4(__vector float v) {
    float input[4] __attribute__((aligned(16)));
    float output[4] __attribute__((aligned(16)));
    vec_xst(v, 0, input);
    vsexp(output, input, 4);  // IBM MASS
    return vec_xl(0, output);
}

/*
 * vstanh4 - Vectorized tanh() for 4 floats
 */
static inline __vector float vstanh4(__vector float v) {
    float input[4] __attribute__((aligned(16)));
    float output[4] __attribute__((aligned(16)));
    vec_xst(v, 0, input);
    vstanh(output, input, 4);  // IBM MASS
    return vec_xl(0, output);
}

/*
 * vserf4 - Vectorized erf() for 4 floats
 */
static inline __vector float vserf4(__vector float v) {
    float input[4] __attribute__((aligned(16)));
    float output[4] __attribute__((aligned(16)));
    vec_xst(v, 0, input);
    vserf(output, input, 4);  // IBM MASS
    return vec_xl(0, output);
}

/*
 * vslog4 - Vectorized log() for 4 floats (for softmax)
 */
static inline __vector float vslog4(__vector float v) {
    float input[4] __attribute__((aligned(16)));
    float output[4] __attribute__((aligned(16)));
    vec_xst(v, 0, input);
    vslog(output, input, 4);  // IBM MASS
    return vec_xl(0, output);
}

/*
 * vsrsqrt4 - Vectorized 1/sqrt() for 4 floats (for RMSNorm)
 */
static inline __vector float vsrsqrt4(__vector float v) {
    float input[4] __attribute__((aligned(16)));
    float output[4] __attribute__((aligned(16)));
    vec_xst(v, 0, input);
    vsrsqrt(output, input, 4);  // IBM MASS
    return vec_xl(0, output);
}

}  // namespace mass
}  // namespace vec_op

/*
 * Replace scalar implementations with MASS versions in FP32Vec8
 */
#define VLLM_USE_MASS_EXP(v) \
    FP32Vec8(f32x4x2_t({ \
        vec_op::mass::vsexp4((v).reg.val[0]), \
        vec_op::mass::vsexp4((v).reg.val[1]) \
    }))

#define VLLM_USE_MASS_TANH(v) \
    FP32Vec8(f32x4x2_t({ \
        vec_op::mass::vstanh4((v).reg.val[0]), \
        vec_op::mass::vstanh4((v).reg.val[1]) \
    }))

#define VLLM_USE_MASS_ERF(v) \
    FP32Vec8(f32x4x2_t({ \
        vec_op::mass::vserf4((v).reg.val[0]), \
        vec_op::mass::vserf4((v).reg.val[1]) \
    }))

#endif  // GGML_USE_MASS

/*
 * NUMA-Aware Prefetch Hints for POWER8
 * Uses dcbt with TH=0x10 for L2/L3 resident hints
 */
#define DCBT_RESIDENT(addr) \
    __asm__ __volatile__("dcbt 16, %0, 0" : : "b"(addr) : "memory")

#define DCBT_STREAM(addr) \
    __asm__ __volatile__("dcbt 0, %0, 8" : : "b"(addr) : "memory")

/*
 * Prefetch weight tensor with resident hint
 * Keeps weights HOT in L2/L3 cache
 */
static inline void prefetch_weights_resident(const void* base, size_t bytes) {
    const size_t CACHE_LINE = 128;
    const char* p = (const char*)base;
    const char* end = p + bytes;
    while (p < end) {
        DCBT_RESIDENT(p);
        p += CACHE_LINE;
    }
}

/*
 * NUMA node binding for weight loading
 * Should be called before loading model weights
 */
#ifdef __linux__
#include <numaif.h>
#include <numa.h>

static inline int bind_to_numa_node(int node) {
    if (numa_available() < 0) return -1;
    struct bitmask* mask = numa_allocate_nodemask();
    numa_bitmask_setbit(mask, node);
    int ret = set_mempolicy(MPOL_BIND, mask->maskp, mask->size + 1);
    numa_free_nodemask(mask);
    return ret;
}

static inline int interleave_numa_nodes(int node1, int node2) {
    if (numa_available() < 0) return -1;
    struct bitmask* mask = numa_allocate_nodemask();
    numa_bitmask_setbit(mask, node1);
    numa_bitmask_setbit(mask, node2);
    int ret = set_mempolicy(MPOL_INTERLEAVE, mask->maskp, mask->size + 1);
    numa_free_nodemask(mask);
    return ret;
}
#endif  // __linux__

#endif  // CPU_TYPES_VSX_MASS_HPP
