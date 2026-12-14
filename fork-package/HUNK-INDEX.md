# Changed source hunk index

Generated 2026-12-14 from the patch `8b0a449c..156434c8`.

## `CMakeLists.txt`

- `@@ -260,6 +260,15 @@ if(STRATA_BUILD_TESTS)`
- `@@ -819,6 +828,13 @@ if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)`
- `@@ -1335,6 +1351,10 @@ endif()`

## `include/strata/spec/draft_policy.hpp`

- `@@ -49,6 +49,14 @@ public:`
- `@@ -98,6 +106,7 @@ private:`

## `include/strata/spec/suffix_drafter.hpp`

- `@@ -23,6 +23,8 @@ public:`
- `@@ -46,6 +48,8 @@ private:`

## `serve/loop_guard.py`

- `@@ -27,6 +27,9 @@ and runs it again (GLM-5.3 ran two commands in turn 25 times over opencode, unti`
- `@@ -42,6 +45,7 @@ it on for that request when the server has it off).`
- `@@ -301,14 +305,26 @@ TOOL_WINDOW = 12        # the last this many tool calls since the user's last me`
- `@@ -376,6 +392,84 @@ def _tool_calls(messages: list[dict]) -> list[tuple]:`
- `@@ -397,13 +491,29 @@ def tool_repeat(messages: list[dict]) -> ToolRepeat | None:`
- `@@ -414,8 +524,17 @@ def tool_blocked(messages: list[dict]) -> dict[tuple[str, str], ToolRepeat]:`
- `@@ -486,9 +605,31 @@ NOTES = (    # tool_note's wording, one after another: the same words each time`

## `serve/server.py`

- `@@ -877,6 +877,24 @@ def narrate_start(log_path: str, offset: int, args: list, done: threading.Event,`
- `@@ -1216,13 +1234,22 @@ class StrataEngine:`
- `@@ -1242,6 +1269,9 @@ class StrataEngine:`
- `@@ -3327,7 +3357,18 @@ class Service:`
- `@@ -4038,8 +4079,8 @@ class Service:`
- `@@ -4236,6 +4277,10 @@ class Service:`
- `@@ -6206,6 +6251,9 @@ def make_handler(svc: Service):`
- `@@ -6522,6 +6570,68 @@ def make_handler(svc: Service):`

## `serve/test_loop_guard.py`

- `@@ -707,6 +707,38 @@ class ToolRepeat(unittest.TestCase):`

## `serve/test_server.py`

- `@@ -666,6 +666,14 @@ class SamplingKeys(unittest.TestCase):`

## `serve/web/monitor.js`

- `@@ -207,6 +207,31 @@ function ContextCard({m}) {`
- `@@ -616,6 +641,7 @@ export function MonitorPage() {`

## `src/ds4/ds4_gguf.cu`

- `@@ -6,6 +6,7 @@`
- `@@ -473,9 +474,34 @@ __device__ __forceinline__ float q8_words_g(const uint8_t* __restrict__ p, int*`
- `@@ -484,12 +510,13 @@ __global__ void __launch_bounds__(kThreads) q8_mv_kernel(const BfJobs J) {`
- `@@ -501,8 +528,8 @@ __global__ void __launch_bounds__(kThreads) q8_mv_kernel(const BfJobs J) {`
- `@@ -517,12 +544,83 @@ __global__ void __launch_bounds__(kThreads) q8_mv_kernel(const BfJobs J) {`
- `@@ -912,6 +1010,41 @@ __global__ void __launch_bounds__(kThreads) mx_down_kernel(const MxArgs a) {`
- `@@ -930,10 +1063,10 @@ struct CombArgs {`
- `@@ -957,14 +1090,44 @@ __global__ void __launch_bounds__(128) mx_combine_kernel(const CombArgs a) {`
- `@@ -1727,8 +1890,90 @@ void mv_launch(int f, const BfJobs& J, int nj, int max_n, bool vec, cudaStream_t`
- `@@ -1957,6 +2202,11 @@ void moe_down(const x3::MoeArgs& a, const float* h, const float* sh_out, float*`
- `@@ -1965,7 +2215,7 @@ void moe_down(const x3::MoeArgs& a, const float* h, const float* sh_out, float*`
- `@@ -2015,6 +2265,10 @@ bool win_experts(const x3::WinArgs& a, cudaStream_t s) {`
- `@@ -2023,6 +2277,11 @@ bool win_experts(const x3::WinArgs& a, cudaStream_t s) {`
- `@@ -2031,7 +2290,7 @@ bool win_experts(const x3::WinArgs& a, cudaStream_t s) {`

## `src/ds4/ds4_group.cuh`

- `@@ -0,0 +1,61 @@`

## `src/ds4/ds4_iq.cu`

- `@@ -2,6 +2,8 @@`
- `@@ -238,7 +240,38 @@ __device__ __forceinline__ void iq1_decode(const Raw1& r, int kb, const uint32_t`
- `@@ -261,10 +294,7 @@ __device__ __forceinline__ void decode(const uint8_t* __restrict__ row, int kb,`
- `@@ -274,10 +304,7 @@ __device__ __forceinline__ void decode(const uint8_t* __restrict__ row, int kb,`
- `@@ -287,10 +314,7 @@ __device__ __forceinline__ void decode(const uint8_t* __restrict__ row, int kb,`
- `@@ -473,6 +497,36 @@ __device__ __forceinline__ float fma_no_contract(float a, float b, float c) {`
- `@@ -761,7 +815,7 @@ constexpr int kGuRW = 1, kDnRW = 2;   // rows a warp: gate / up (n_embd 5120: 10`
- `@@ -770,7 +824,7 @@ struct Ahead {`
- `@@ -796,10 +850,16 @@ constexpr bool kPersist = DS4_IQ_PERSIST_BUILD && Ty<T>::TAB * 4 >= 8192 && EPI`
- `@@ -819,7 +879,7 @@ __device__ __forceinline__ int live_groups(const Args& a, int groups) {`
- `@@ -830,7 +890,7 @@ __global__ void __launch_bounds__(kThreads) gate_up_kernel(const Args a, int gro`
- `@@ -844,7 +904,7 @@ __global__ void __launch_bounds__(kThreads) gate_up_kernel(const Args a, int gro`
- `@@ -864,13 +924,13 @@ __global__ void __launch_bounds__(kThreads) gate_up_kernel(const Args a, int gro`
- `@@ -909,7 +969,11 @@ __global__ void __launch_bounds__(kThreads) gate_up_kernel(const Args a, int gro`
- `@@ -919,7 +983,8 @@ __global__ void __launch_bounds__(kThreads) down_kernel(const Args a, int groups`
- `@@ -933,7 +998,7 @@ __global__ void __launch_bounds__(kThreads) down_kernel(const Args a, int groups`
- `@@ -945,13 +1010,14 @@ __global__ void __launch_bounds__(kThreads) down_kernel(const Args a, int groups`
- `@@ -961,8 +1027,18 @@ __global__ void __launch_bounds__(kThreads) down_kernel(const Args a, int groups`
- `@@ -1210,6 +1286,31 @@ __global__ void __launch_bounds__(kThreads) mv_kernel(const Jobs J) {`
- `@@ -1217,7 +1318,10 @@ __global__ void __launch_bounds__(kThreads) mv_kernel(const Jobs J) {`
- `@@ -1228,6 +1332,74 @@ __global__ void __launch_bounds__(kThreads) mv_kernel(const Jobs J) {`
- `@@ -1521,6 +1693,19 @@ unsigned persist_blocks(long long items) {`
- `@@ -1541,8 +1726,18 @@ void launch_gu(const Args& a, dim3 grid, cudaStream_t s) {`
- `@@ -1562,19 +1757,62 @@ void launch_dn(const Args& a, dim3 grid, cudaStream_t s) {`
- `@@ -1693,9 +1931,58 @@ bool light_set(const SetArgs& a, bool gu, cudaStream_t s) {`

## `src/ds4/ds4_iq.cuh`

- `@@ -35,6 +35,9 @@ constexpr float kOaiAlpha = 1.702f;`

## `src/ds4/ds4_iq2_packed.hpp`

- `@@ -0,0 +1,243 @@`

## `src/ds4/ds4_iq_cpu.cpp`

- `@@ -1102,12 +1102,17 @@ void iq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, cons`

## `src/ds4/ds4_iq_dn_pair.hpp`

- `@@ -0,0 +1,24 @@`

## `src/ds4/ds4_kernels.cu`

- `@@ -5,6 +5,7 @@`
- `@@ -278,7 +279,7 @@ __device__ __forceinline__ void finish_vec(float* v, int len, const Finish& f, i`
- `@@ -340,8 +341,20 @@ template <bool kPack>`
- `@@ -618,6 +631,184 @@ __global__ void __launch_bounds__(1024) hc_split_pre_norm_kernel(const HcFuse a)`
- `@@ -747,12 +938,24 @@ __global__ void __launch_bounds__(kThreads) gemv_f32_kernel(const TW* __restrict`
- `@@ -763,6 +966,30 @@ __global__ void __launch_bounds__(kThreads) gemv_f32_pair_kernel(const TW* __res`
- `@@ -882,6 +1109,7 @@ __global__ void __launch_bounds__(512) route_kernel(const float* __restrict__ lo`
- `@@ -899,6 +1127,7 @@ __global__ void __launch_bounds__(512) route_kernel(const float* __restrict__ lo`
- `@@ -906,10 +1135,10 @@ __global__ void __launch_bounds__(512) route_kernel(const float* __restrict__ lo`
- `@@ -957,18 +1186,38 @@ __global__ void copy_regions_kernel(const CopyRegions r) {`
- `@@ -1259,6 +1508,230 @@ void index_tc_launch(int gx, int gy, cudaStream_t s, const float* q, const float`
- `@@ -1331,6 +1804,10 @@ __device__ __forceinline__ uint32_t ord_key(float f) {`
- `@@ -1676,16 +2153,22 @@ __global__ void block_max_kernel(const float* __restrict__ score, long long stri`
- `@@ -1703,10 +2186,19 @@ __global__ void __launch_bounds__(kThreads) sparse_attn_kernel(const float* __re`
- `@@ -1743,9 +2235,9 @@ __global__ void __launch_bounds__(kThreads) sparse_attn_kernel(const float* __re`
- `@@ -1812,6 +2304,12 @@ __global__ void __launch_bounds__(kThreads) sparse_attn_kernel(const float* __re`
- `@@ -1825,7 +2323,7 @@ constexpr int kStage = 16;   // rows a pass stages (a thread: 32 values of one)`
- `@@ -1860,7 +2358,8 @@ __global__ void __launch_bounds__(kThreads) unpack_sel_kernel(const uint8_t* __r`
- `@@ -2446,8 +2945,9 @@ __device__ __forceinline__ void ring_row_to_ext(const uint8_t* __restrict__ ring`
- `@@ -2466,14 +2966,18 @@ __global__ void ring_to_ext_runs_kernel(const RingRuns rr, uint16_t* __restrict_`
- `@@ -2486,12 +2990,38 @@ __device__ __forceinline__ void ext_row_to_ring(const uint16_t* __restrict__ src`
- `@@ -2500,18 +3030,21 @@ __global__ void __launch_bounds__(kThreads) ext_to_ring_runs_kernel(const RingRu`
- `@@ -2520,7 +3053,8 @@ __global__ void ring_restore_batch_kernel(const RingBatch b, long long p0, int n`
- `@@ -2817,6 +3351,28 @@ __global__ void gather_cols_kernel(const uint8_t* __restrict__ src, size_t pitch`
- `@@ -2855,16 +3411,56 @@ __device__ __forceinline__ unsigned route_keep(const float* sc, const int* pick,`
- `@@ -2876,38 +3472,79 @@ __global__ void __launch_bounds__(512) route_publish_kernel(const float* __restr`
- `@@ -2977,6 +3614,24 @@ __global__ void __launch_bounds__(512) route_ahead_kernel(const float* __restric`
- `@@ -2996,11 +3651,40 @@ __global__ void __launch_bounds__(512) route_pair_kernel(const RoutePair a) {`
- `@@ -3013,6 +3697,7 @@ __global__ void __launch_bounds__(512) route_pair_kernel(const RoutePair a) {`
- `@@ -3020,10 +3705,10 @@ __global__ void __launch_bounds__(512) route_pair_kernel(const RoutePair a) {`
- `@@ -3039,8 +3724,9 @@ __global__ void __launch_bounds__(512) route_pair_kernel(const RoutePair a) {`
- `@@ -3057,6 +3743,27 @@ __global__ void __launch_bounds__(512) route_pair_kernel(const RoutePair a) {`
- `@@ -3079,6 +3786,7 @@ __global__ void __launch_bounds__(512) route_pair_kernel(const RoutePair a) {`
- `@@ -3313,6 +4021,12 @@ __device__ __forceinline__ float4 sat4(float4 v) {   // (FP16's range: a partial`
- `@@ -3330,11 +4044,25 @@ __global__ void __launch_bounds__(kThreads) ar_rs16_kernel(float* x, int n4, flo`
- `@@ -3362,6 +4090,115 @@ __global__ void __launch_bounds__(kThreads) ar_rs16_kernel(float* x, int n4, flo`
- `@@ -3788,17 +4625,32 @@ bool pdl_on() {`
- `@@ -3812,8 +4664,26 @@ void route_publish(const float* logits, const float* bias, int n, int k, int T,`
- `@@ -3826,9 +4696,24 @@ bool route_pair(const RoutePair& a, cudaStream_t s) {`
- `@@ -3908,6 +4793,9 @@ void hc_mix_scale(const float* h, int hcdim, int n_mix, int T, float eps, float*`
- `@@ -3997,13 +4885,34 @@ void gemv_f16_rows(const uint16_t* W, const float* x, size_t ldx, int n, int k,`
- `@@ -4011,28 +4920,40 @@ static bool gemv_f32_pair_t(const TW* W0, int n0, float* y0, const TW* W1, int n`
- `@@ -4068,9 +4989,18 @@ bool copy_regions(const CopyRegions& r, cudaStream_t s) {`
- `@@ -4102,9 +5032,17 @@ void index_score(const float* q, const float* w, const void* k, int heads, int h`
- `@@ -4117,6 +5055,27 @@ void index_score(const float* q, const float* w, const void* k, int heads, int h`
- `@@ -4152,6 +5111,24 @@ void index_score(const float* q, const float* w, const void* k, int heads, int h`
- `@@ -4181,6 +5158,15 @@ void topk(const float* vals, long long stride, int T, const Rows& r, const int*`
- `@@ -4558,14 +5544,15 @@ bool attn_few(int T, int sel_stride, const AttnScratch* scr) {`
- `@@ -4591,18 +5578,54 @@ void sparse_attn(const float* q, const uint16_t* win, const void* ckv, const int`
- `@@ -4641,18 +5664,18 @@ bool sparse_attn_rows(const float* q, const uint16_t* win, const AttnCkv& c, con`
- `@@ -4666,24 +5689,166 @@ void ext_to_ring_runs(const RingRuns& r, const uint16_t* ext, int n, int d, cuda`
- `@@ -4742,6 +5907,14 @@ void gather_cols(const uint8_t* src, size_t pitch, size_t col0, size_t width, in`
- `@@ -4784,7 +5957,59 @@ void set_flag(unsigned* flag, unsigned v, cudaStream_t s) {`
- `@@ -4793,7 +6018,7 @@ void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned`
- `@@ -4801,12 +6026,59 @@ void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned`
- `@@ -4817,6 +6089,7 @@ void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned`

## `src/ds4/ds4_kernels.cuh`

- `@@ -49,6 +49,18 @@ void embed(const uint16_t* rows_bf16, int T, float* h, int dim, int hc, cudaStre`
- `@@ -110,6 +122,19 @@ struct HcFuse {`
- `@@ -144,10 +169,14 @@ void gemv_f32(GateW W, const float* x, int n, int k, int T, float* y, int ldy, c`
- `@@ -174,12 +203,16 @@ struct CopyRegions {`
- `@@ -248,10 +281,14 @@ struct AttnRows {`
- `@@ -270,9 +307,16 @@ bool sparse_attn_rows(const float* q, const uint16_t* win, const AttnCkv& c, con`
- `@@ -281,6 +325,8 @@ void ext_to_ring(const uint16_t* ext, uint8_t* ring, int64_t p0, int n, int T, i`
- `@@ -302,7 +348,7 @@ struct IotaRows {`
- `@@ -310,7 +356,7 @@ struct RingBatch {`
- `@@ -323,7 +369,42 @@ struct CompBatch {`
- `@@ -344,6 +425,10 @@ struct Gather {`
- `@@ -416,6 +501,11 @@ struct RoutePair {`
- `@@ -514,8 +604,18 @@ constexpr int kAr2Blocks = 64;`

## `src/ds4/ds4_lane_parity.cpp`

- `@@ -16,6 +16,7 @@`
- `@@ -500,11 +501,13 @@ void pick_form() {`

## `src/ds4/ds4_linear.cuh`

- `@@ -0,0 +1,117 @@`

## `src/ds4/ds4_main.cpp`

- `@@ -26,6 +26,7 @@`
- `@@ -36,6 +37,33 @@`
- `@@ -80,6 +108,7 @@`
- `@@ -274,6 +303,22 @@ std::string per_position(const strata::ds4::Stats& s0, const strata::ds4::Stats&`
- `@@ -291,15 +336,27 @@ float dspark_cum_default() {`
- `@@ -390,14 +447,44 @@ bool round(strata::ds4::Model& m, int tok, int room, bool spec, float conf_min,`
- `@@ -417,6 +504,7 @@ bool round(strata::ds4::Model& m, int tok, int room, bool spec, float conf_min,`
- `@@ -492,8 +580,14 @@ struct Req {`
- `@@ -653,9 +747,12 @@ bool parse_gen(const std::string& line, Req& r, bool geni) {`
- `@@ -668,6 +765,7 @@ bool parse_gen(const std::string& line, Req& r, bool geni) {`
- `@@ -836,6 +934,12 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -999,6 +1103,15 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -1079,11 +1192,13 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -1098,6 +1213,13 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -1155,6 +1277,24 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -1422,6 +1562,12 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -1490,10 +1636,30 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -1501,24 +1667,38 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -1836,6 +2016,10 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -1859,14 +2043,17 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -1978,12 +2165,56 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2062,6 +2293,7 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2073,7 +2305,8 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2129,6 +2362,7 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2152,6 +2386,13 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2238,6 +2479,7 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2262,9 +2504,15 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2327,6 +2575,7 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2469,6 +2718,10 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2483,6 +2736,12 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2494,6 +2753,10 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2520,6 +2783,12 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`
- `@@ -2537,8 +2806,12 @@ int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float c`

## `src/ds4/ds4_model.cu`

- `@@ -10,6 +10,13 @@`
- `@@ -19,9 +26,6 @@`
- `@@ -42,6 +46,9 @@`
- `@@ -86,6 +93,24 @@`
- `@@ -570,6 +595,23 @@ struct Geo {`
- `@@ -605,6 +647,11 @@ struct Dev {`
- `@@ -625,6 +672,10 @@ struct Dev {`
- `@@ -680,6 +731,9 @@ struct Dev {`
- `@@ -954,6 +1008,12 @@ struct Layer {`
- `@@ -997,10 +1057,31 @@ struct Worker {`
- `@@ -1012,6 +1093,8 @@ struct Worker {`
- `@@ -1022,10 +1105,12 @@ struct Worker {`
- `@@ -1108,6 +1193,18 @@ struct Model::Impl {`
- `@@ -1310,6 +1407,12 @@ struct Model::Impl {`
- `@@ -1400,6 +1503,7 @@ struct Model::Impl {`
- `@@ -1407,6 +1511,12 @@ struct Model::Impl {`
- `@@ -1521,6 +1631,12 @@ struct Model::Impl {`
- `@@ -1545,12 +1661,15 @@ struct Model::Impl {`
- `@@ -1686,6 +1805,13 @@ struct Model::Impl {`
- `@@ -1770,6 +1896,17 @@ struct Model::Impl {`
- `@@ -2367,6 +2504,7 @@ struct Model::Impl {`
- `@@ -3057,6 +3195,39 @@ struct Model::Impl {`
- `@@ -3566,6 +3737,13 @@ struct Model::Impl {`
- `@@ -3685,6 +3863,49 @@ struct Model::Impl {`
- `@@ -3749,6 +3970,10 @@ struct Model::Impl {`
- `@@ -4135,7 +4360,7 @@ struct Model::Impl {`
- `@@ -4345,8 +4570,10 @@ struct Model::Impl {`
- `@@ -4355,6 +4582,7 @@ struct Model::Impl {`
- `@@ -4947,6 +5175,8 @@ struct Model::Impl {`
- `@@ -5065,17 +5295,17 @@ struct Model::Impl {`
- `@@ -5086,9 +5316,16 @@ struct Model::Impl {`
- `@@ -5869,6 +6106,7 @@ struct Model::Impl {`
- `@@ -5917,7 +6155,7 @@ struct Model::Impl {`
- `@@ -5968,6 +6206,36 @@ struct Model::Impl {`
- `@@ -5979,7 +6247,7 @@ struct Model::Impl {`
- `@@ -6000,8 +6268,16 @@ struct Model::Impl {`
- `@@ -6847,6 +7123,22 @@ struct Model::Impl {`
- `@@ -7065,8 +7357,11 @@ struct Model::Impl {`
- `@@ -7138,6 +7433,15 @@ struct Model::Impl {`
- `@@ -7527,7 +7831,25 @@ struct Model::Impl {`
- `@@ -7676,6 +7998,14 @@ struct Model::Impl {`
- `@@ -8996,6 +9326,30 @@ struct Model::Impl {`
- `@@ -9003,7 +9357,8 @@ struct Model::Impl {`
- `@@ -9626,6 +9981,9 @@ struct Model::Impl {`
- `@@ -9636,6 +9994,9 @@ struct Model::Impl {`
- `@@ -9643,6 +10004,17 @@ struct Model::Impl {`
- `@@ -9684,6 +10056,7 @@ struct Model::Impl {`
- `@@ -9696,6 +10069,8 @@ struct Model::Impl {`
- `@@ -9716,6 +10091,9 @@ struct Model::Impl {`
- `@@ -9729,7 +10107,7 @@ struct Model::Impl {`
- `@@ -9741,6 +10119,8 @@ struct Model::Impl {`
- `@@ -9794,6 +10174,35 @@ struct Model::Impl {`
- `@@ -9831,6 +10240,10 @@ struct Model::Impl {`
- `@@ -9865,7 +10278,183 @@ struct Model::Impl {`
- `@@ -9886,6 +10475,10 @@ struct Model::Impl {`
- `@@ -10270,6 +10863,8 @@ struct Model::Impl {`
- `@@ -13019,6 +13614,141 @@ struct Model::Impl {`
- `@@ -15245,7 +15975,7 @@ struct Model::Impl {`
- `@@ -16650,7 +17380,105 @@ struct Model::Impl {`
- `@@ -16670,8 +17498,9 @@ struct Model::Impl {`
- `@@ -16705,7 +17534,7 @@ struct Model::Impl {`
- `@@ -16723,7 +17552,11 @@ struct Model::Impl {`
- `@@ -16733,6 +17566,100 @@ struct Model::Impl {`
- `@@ -16751,6 +17678,7 @@ struct Model::Impl {`
- `@@ -16772,7 +17700,38 @@ struct Model::Impl {`
- `@@ -17019,6 +17978,8 @@ struct Model::Impl {`
- `@@ -17037,6 +17998,7 @@ struct Model::Impl {`
- `@@ -17076,9 +18038,40 @@ struct Model::Impl {`
- `@@ -17273,6 +18266,50 @@ struct Model::Impl {`
- `@@ -17403,13 +18440,18 @@ struct Model::Impl {`
- `@@ -17456,6 +18498,11 @@ struct Model::Impl {`
- `@@ -17466,8 +18513,16 @@ struct Model::Impl {`
- `@@ -17481,6 +18536,7 @@ struct Model::Impl {`
- `@@ -17490,6 +18546,7 @@ struct Model::Impl {`
- `@@ -17499,8 +18556,8 @@ struct Model::Impl {`
- `@@ -17512,6 +18569,7 @@ struct Model::Impl {`
- `@@ -17529,8 +18587,8 @@ struct Model::Impl {`
- `@@ -17540,6 +18598,25 @@ struct Model::Impl {`
- `@@ -17878,7 +18955,7 @@ struct Model::Impl {`
- `@@ -17908,7 +18985,8 @@ struct Model::Impl {`
- `@@ -18217,10 +19295,15 @@ struct Model::Impl {`
- `@@ -18684,6 +19767,17 @@ struct Model::Impl {`
- `@@ -20942,6 +22036,7 @@ struct Model::Impl {`
- `@@ -20952,23 +22047,34 @@ struct Model::Impl {`
- `@@ -21046,15 +22152,24 @@ struct Model::Impl {`
- `@@ -21082,9 +22197,19 @@ struct Model::Impl {`
- `@@ -21102,7 +22227,26 @@ struct Model::Impl {`
- `@@ -21135,7 +22279,20 @@ struct Model::Impl {`
- `@@ -21147,13 +22304,17 @@ struct Model::Impl {`
- `@@ -21173,6 +22334,8 @@ struct Model::Impl {`
- `@@ -21181,6 +22344,9 @@ struct Model::Impl {`
- `@@ -21193,6 +22359,9 @@ struct Model::Impl {`
- `@@ -21201,6 +22370,7 @@ struct Model::Impl {`
- `@@ -21216,6 +22386,14 @@ struct Model::Impl {`
- `@@ -21265,7 +22443,10 @@ struct Model::Impl {`
- `@@ -21277,8 +22458,34 @@ struct Model::Impl {`
- `@@ -21287,17 +22494,25 @@ struct Model::Impl {`
- `@@ -21313,7 +22528,12 @@ struct Model::Impl {`
- `@@ -21367,31 +22587,44 @@ struct Model::Impl {`
- `@@ -21409,6 +22642,7 @@ struct Model::Impl {`
- `@@ -21418,7 +22652,6 @@ struct Model::Impl {`
- `@@ -21428,8 +22661,20 @@ struct Model::Impl {`
- `@@ -21446,14 +22691,19 @@ struct Model::Impl {`
- `@@ -21461,7 +22711,10 @@ struct Model::Impl {`
- `@@ -21479,10 +22732,14 @@ struct Model::Impl {`
- `@@ -21535,7 +22792,7 @@ struct Model::Impl {`
- `@@ -21554,7 +22811,7 @@ struct Model::Impl {`
- `@@ -21679,6 +22936,8 @@ struct Model::Impl {`
- `@@ -21699,14 +22958,24 @@ struct Model::Impl {`
- `@@ -21747,8 +23016,14 @@ struct Model::Impl {`
- `@@ -21784,10 +23059,19 @@ struct Model::Impl {`
- `@@ -21797,12 +23081,22 @@ struct Model::Impl {`
- `@@ -21850,11 +23144,16 @@ struct Model::Impl {`
- `@@ -21925,7 +23224,14 @@ struct Model::Impl {`
- `@@ -21946,7 +23252,20 @@ struct Model::Impl {`
- `@@ -21985,10 +23304,7 @@ struct Model::Impl {`
- `@@ -22047,7 +23363,7 @@ struct Model::Impl {`
- `@@ -22160,6 +23476,128 @@ struct Model::Impl {`
- `@@ -22185,6 +23623,7 @@ struct Model::Impl {`
- `@@ -22237,6 +23676,7 @@ struct Model::Impl {`
- `@@ -22262,6 +23702,7 @@ struct Model::Impl {`
- `@@ -22305,11 +23746,11 @@ struct Model::Impl {`
- `@@ -22386,6 +23827,7 @@ struct Model::Impl {`
- `@@ -22403,12 +23845,20 @@ struct Model::Impl {`
- `@@ -22423,9 +23873,38 @@ struct Model::Impl {`
- `@@ -22838,6 +24317,8 @@ void Model::set_penalties(int last_n, float repeat, float freq, float present) {`
- `@@ -22908,7 +24389,7 @@ bool Model::verify_multi(int i, const std::vector<int>& d, float t, float tp, in`

## `src/ds4/ds4_model.hpp`

- `@@ -148,6 +148,11 @@ struct Stats {`
- `@@ -212,6 +217,12 @@ public:`
- `@@ -324,7 +335,8 @@ public:`

## `src/ds4/ds4_os.hpp`

- `@@ -501,7 +501,11 @@ inline void* anon_alloc(size_t bytes, int node, int nodes) {`

## `src/ds4/ds4_radix.cuh`

- `@@ -0,0 +1,154 @@`

## `src/ds4/ds4_router_exact.hpp`

- `@@ -0,0 +1,18 @@`

## `src/ds4/ds4_undo_log.hpp`

- `@@ -0,0 +1,91 @@`

## `src/kernels/cpu/iq_avx2.cpp`

- `@@ -475,6 +475,9 @@ inline void row_dot_iq1m(const uint8_t* row, int nblocks, const block_q8_K* cons`

## `src/spec/draft_policy.cpp`

- `@@ -110,6 +110,7 @@ void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double ro`
- `@@ -117,6 +118,13 @@ void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double ro`

## `src/spec/draft_policy_test.cpp`

- `@@ -58,6 +58,18 @@ int main() {`

## `src/spec/suffix_drafter.cpp`

- `@@ -24,7 +24,12 @@ SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_token`
- `@@ -51,10 +56,12 @@ SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {`
- `@@ -77,6 +84,26 @@ int SuffixDrafter::propose(int max_k, int32_t* out) {`

## `src/spec/suffix_drafter_test.cpp`

- `@@ -61,6 +61,38 @@ Sim simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& ta`

## `tests/ds4_iq_dn_pair_test.cpp`

- `@@ -0,0 +1,174 @@`

## `tests/ds4_router_exact_test.cpp`

- `@@ -0,0 +1,23 @@`

## `tests/ds4_undo_log_test.cpp`

- `@@ -0,0 +1,207 @@`

## `tools/ds4/gen_iq2_packed.py`

- `@@ -0,0 +1,40 @@`

## `tools/ds4/slot_keep_test.py`

- `@@ -10,7 +10,7 @@ settings (DS4_* and the MAYA_DS4_* names, under the names the engine reads):`
- `@@ -18,6 +18,9 @@ Six runs of the engine's --serve protocol (greedy, spec=0 so the state's posit`
- `@@ -168,15 +171,25 @@ class Engine:`
- `@@ -251,9 +264,11 @@ def engine_env(settings: dict, keep: bool, slots: str, slot_gb: float | None) ->`
- `@@ -264,9 +279,10 @@ def run(exe: str, gpus: list[int], pack: str, ctx: int, slots: str, keep: bool,`
- `@@ -390,6 +406,29 @@ def main() -> int:`
