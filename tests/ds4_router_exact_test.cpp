#include "../src/ds4/ds4_router_exact.hpp"

#include <cstdio>
#include <vector>

int main() {
    using strata::ds4::pack_router_exact;
    std::vector<uint32_t> src(65536);
    std::vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint32_t) i << 16;
    if (!pack_router_exact(src.data(), dst.data(), src.size())) return 1;
    for (size_t i = 0; i < src.size(); ++i)
        if (((uint32_t) dst[i] << 16) != src[i]) return 2;
    for (size_t i : {size_t{0}, src.size() / 2, src.size() - 1}) {
        for (unsigned bit = 0; bit < 16; ++bit) {
            src[i] ^= 1u << bit;
            if (pack_router_exact(src.data(), dst.data(), src.size())) return 3;
            src[i] ^= 1u << bit;
        }
    }
    std::puts("all 65536 upper words round-trip, all single-bit counterexamples rejected");
    return 0;
}
