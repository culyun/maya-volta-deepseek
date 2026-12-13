#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::ds4 {
// A GGUF gate may store widened BF16 as F32. The caller can use the packed
// buffer only when widening every value reconstructs the original word.
// Operate on bits throughout. In particular, signed zero and NaN payloads
// round-trip, and a single nonzero low bit rejects the entire matrix.
inline bool pack_router_exact(const uint32_t* words, uint16_t* packed, size_t count) {
    uint32_t used = 0;
    for (size_t i = 0; i < count; ++i) {
        used |= words[i];
        packed[i] = (uint16_t) (words[i] >> 16);
    }
    return (used & 0xffffu) == 0;
}
}  // namespace strata::ds4
