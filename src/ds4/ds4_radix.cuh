// Exact selection for K=512. One warp owns U contiguous 32-key stripes.
// Stage 0 reads the full row, 1 emits stable segments, 2 merges P*512 candidates.
__device__ __forceinline__ unsigned ix_warp_inclusive(unsigned x) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const unsigned y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += y;
    }
    return x;
}
template<int U, int Parts, bool Match, int Stage>
__global__ void __launch_bounds__(1024) ix_pick_kernel(const float* vals, long long stride, Rows r, int P,
        float* sv, int* si, const int* cand, int cs, int blk, int* out, int os) {
    pdl_wait();
    pdl_trigger();
    constexpr int K = 512;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t = blockIdx.y, p = blockIdx.x;
    int len, limit;
    rows_at(r,t,len,limit);
    const int chunk = (len + P - 1) / P;
    const int off = Stage == 1 ? p * chunk : 0;
    const int n = Stage == 2 ? P * K : Stage == 1 ? min(chunk, len - off) : len;
    const float* in = Stage == 2 ? sv + t * (P * K) : vals + t * stride + off;
    const int first = warp * (U * 32) + lane;
    uint32_t key[U];
#pragma unroll
    for (int i = 0; i < U; ++i) {
        const int at = first + i * 32;
        key[i] = at < n ? ord_key(in[at]) : 0;
    }
    __shared__ unsigned hist[Parts * 256], total[32], prefix, remaining;
    if (tid == 0) { prefix = 0; remaining = K; }
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < Parts * 256; i += 1024) hist[i] = 0;
        __syncthreads();
        const unsigned mask = ~(0xffffffffu >> (24 - shift));
        const unsigned prev = prefix, target = remaining;
        unsigned* bins = hist + (warp % Parts) * 256;
#pragma unroll
        for (int i = 0; i < U; ++i) {
            const unsigned value = key[i];
            const bool live = first + i * 32 < n && (value & mask) == prev;
            const unsigned digit = (value >> shift) & 255;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if constexpr (Match) {
                const unsigned same = __match_any_sync(0xffffffffu, live ? digit : 256u);
                if (live && __ffs(same) == lane + 1) atomicAdd(&bins[digit], __popc(same));
            } else
#endif
            if (live) atomicAdd(&bins[digit], 1u);
        }
        __syncthreads();
        unsigned count = 0, scan = 0;
        if (tid < 256) {
#pragma unroll
            for (int j = 0; j < Parts; ++j) count += hist[256 * j + (255 - tid)];
            scan = ix_warp_inclusive(count);
            if (lane == 31) total[warp] = scan;
        }
        __syncthreads();
        if (tid < 256) {
            unsigned before = 0;
#pragma unroll
            for (int j = 0; j < 7; ++j) if (j < warp) before += total[j];
            before += scan - count;
            if (before < target && before + count >= target) {
                prefix = prev | ((unsigned)(255 - tid) << shift);
                remaining = target - before;
            }
        }
        __syncthreads();
    }
    const uint32_t kth = prefix;
    const int take = (int) remaining;
    // At most 16,384 keys per block. The two 16-bit inclusive counts never
    // overlap. Split the final row into strictly larger scores and stable ties.
    unsigned counts = 0;
#pragma unroll
    for (int i = 0; i < U; ++i) {
        counts += (key[i] > kth) + ((unsigned)(key[i] == kth && first + i * 32 < n) << 16);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) counts += __shfl_xor_sync(0xffffffffu,counts,d);
    if (lane == 0) total[warp] = counts;
    __syncthreads();
    if (warp == 0) {
        const unsigned c = total[lane];
        const unsigned rank = ix_warp_inclusive(c) - c;
        __syncwarp();
        total[lane] = rank;
    }
    __syncthreads();
    int above = total[warp] & 65535u, equal = total[warp] >> 16;
    const unsigned below = (1u << lane) - 1u;
#pragma unroll
    for (int i = 0; i < U; ++i) {
        const int j = first + i * 32;
        const bool gt = j < n && key[i] > kth;
        const bool eq = j < n && key[i] == kth;
        const unsigned g = __ballot_sync(0xffffffffu,gt), e = __ballot_sync(0xffffffffu,eq);
        const int rg = above + __popc(g & below), re = equal + __popc(e & below);
        if (gt || (eq && re < take)) {
            if constexpr (Stage == 1) {
                // Keep the source order within each segment so merging it in
                // segment order is identical to a single stable row selection.
                const int slot = (t * P + p) * K + rg + min(re, take);
                sv[slot] = in[j];
                si[slot] = j + off;
            } else {
                const int slot = gt ? rg : K - take + re;
                const int ix = Stage == 2 ? si[t * P * K + j] : j;
                out[t * os + slot] = cand ? cand[t * cs + ix / blk] * blk + ix % blk : ix;
            }
        }
        above += __popc(g);
        equal += __popc(e);
    }
}

// Caller supplies the original TopkScratch, never a second set of buffers.
// With a missing scratch descriptor the caller can still run the unmodified
// one-block reference for DS4_TOPK_CHECK.
bool try_radix(const float* vals, long long stride, int T, const Rows& r, const int* cand, int cs, int blk,
               int* out, int os, cudaStream_t s, const TopkScratch& sc, int nmax) {
    if (T <= 0 || T > 6 || r.gen || nmax <= 512 || nmax > 262144 || stride < nmax ||
        sc.K != 512 || os < 512 || (cand && (blk <= 0 || cs < 1 + (nmax - 1) / blk)))
        return false;
    const int span = nmax > 16384 && nmax <= 131072 && (nmax + 8191) / 8192 <= sc.P ? 8192 : 16384;
    const int P = (nmax + span - 1) / span;
    if (P > sc.P || P > 16 || !sc.val || !sc.idx) return false;
    for (int t = 0; t < T; ++t) {
        const int n = r.n[t];
        if (r.k[t] != 512 || n <= 512 || n - (P - 1) * ((n + P - 1) / P) <= 512) return false;
    }
    auto submit = [&](auto kernel, int grid) {
        pdl_launch(kernel, dim3(grid, T), 1024, 0, s, vals, stride, r, P, sc.val, sc.idx, cand, cs, blk, out, os);
    };
    if (P == 1) {
        if (nmax <= 2048) submit(ix_pick_kernel<2, 4, false, 0>, 1);
        else if (nmax <= 4096) submit(ix_pick_kernel<4, 4, false, 0>, 1);
        else if (nmax <= 8192) submit(ix_pick_kernel<8, 4, false, 0>, 1);
        else submit(ix_pick_kernel<16, 4, false, 0>, 1);
    } else {
        if (span == 8192) submit(ix_pick_kernel<8, 8, true, 1>, P);
        else submit(ix_pick_kernel<16, 8, true, 1>, P);
        if (P <= 4) submit(ix_pick_kernel<2, 8, true, 2>, 1);
        else if (P <= 8) submit(ix_pick_kernel<4, 8, true, 2>, 1);
        else submit(ix_pick_kernel<8, 8, true, 2>, 1);
    }
    return true;
}
