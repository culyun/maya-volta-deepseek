# maya-volta-deepseek fork on waihola: cause of the garbage, fix, retest (2026-12-18)

Follows `docs/MAYA_1214_RESULTS_2026-12-18.md` (fork garbage, upstream v1.2.21 correct). Same GGUF (Unsloth 1214 UD-IQ2_XXS), same fork pack, 4x V100-SXM2-32GB TP4, 8K context, single runs.
Fix: `patches/maya-volta-deepseek-host-positions.patch` (applies to fork HEAD 3acc56b; 14+/19- lines in `src/ds4/ds4_model.cu`). Fixed engine: `results/maya-1214/build-bis-H12/maya-ds4` (tree `results/maya-1214/bis-H12`).

## Cause
The fork's "8BQ/8CC graph port" moved the decode window's position (`p0`, and from it `g_first`/`ng`) from kernel arguments into a device buffer (`pos_dev`, uploaded once per window in `run_dev`) for CUDA-graph capture. The fork never captures graphs (no `cudaStreamBeginCapture`/`cudaGraphLaunch` in `src/ds4`).
On this machine the device-position path produces wrong results. Two parts, each tested alone on HEAD:
- **H1**: `compress_win`, `ring_to_ext`, `ext_to_ring` reading `pd` -> garbage after the first tokens. Passing `nullptr` (= the host `p0`, "as before" per `ds4_kernels.cuh`) fixes the garbage.
- **H2**: the compressed-KV / index-key `finish` with `p0_dev`, padded masked launches and `rep_gather` from the device `g_first` -> with H1 alone, a new prompt after a repeated one was answered with the previous answer (2/2 runs). Host offsets, `ng`-sized launches and direct hand-off sources (v1.1.60's form) fix it.
- At the fork's first commit 8d61dbf the same code also had a host race (`static int stable[2]`, written by the four per-GPU threads); the author fixed that in af3b0b8, which stayed bad because of the above.
- WHY the device path is wrong here and not on the author's V100S PCIe box is not established (it is not an async race: `DS4_SYNC=1` did not help). Not investigated further: the fix restores v1.1.60's tested path.

## How it was found (each line one engine build, one server start; probe = same prompt A,A,W,A,W,A at temperature 0)
| engine | result |
|---|---|
| fork HEAD + `MAYA_IQ_NE_EXACT=0 MAYA_IQ_Q6_ROWS=0` | 4/12, garbage |
| fork HEAD + `MAYA_DS4_AR_ONE=0` | garbage |
| upstream v1.1.60 (fork base 8b0a449), fork pack | 12/12, correct |
| fork 8d61dbf (first commit), af3b0b8 | garbage (8d61dbf also with `DS4_SYNC=1`) |
| 8d61dbf + race fix only / + flag staging / + attention and mv reverts | garbage |
| 8d61dbf + full 8BQ/8CC revert (with or without the other reverts) | 12/12 |
| HEAD + H1 | 12/12 but previous-answer leak; HEAD + H2: garbage |
| **HEAD + H1 + H2** | **12/12, probe clean** |
Ruled out on the way: pack (fork and upstream packs identical by diff/cmp), saved slots (empty), `native_rows_exact_test` (last-digit CPU sums), `cuda_device_selftest` (sm_75+ tool), all-reduce over P2P (off by default).

## Retest of the fixed engine (`docs/maya-1214-bench/fixed-*.json`)
| config | sanity | needle 1K/3K/6K | prefill tok/s (902 / 3578 / 6629 tok) | decode tok/s |
|---|---|---|---|---|
| DSpark on, default settings | 12/12 | 9/9 | 338 / 573 / 877 | 24.4 / 26.4 / 28.5 |
| production: 63 settings + `--mmap-experts off --ssd-cache off --dspark-conf 0.5 --prefill-chunk 1024 --parallel 1` | 12/12 | 9/9 | 411 / 846 / 943 | 62.5 / 69.0 / 72.3 |
| (upstream v1.2.21, last night, DSpark on, untuned) | 12/12 | (9/9 plain) | 423 / 597 / 896 | 25.2 / 31.8 / 27.9 |
- Production start: ready in 90 s, 69 GB host RAM in use. Last night's silent exit with all 63 settings: the settings without their arguments (`DS4_REQUIRE_ALL_RAM` goes with `--mmap-experts off`); with the arguments it starts.
- Author's claim 88 tok/s (two conversations, 512K, temperature 1, coding prompts): not comparable; ours is single stream, 8K, greedy, real-text prompts, 3 requests a size (medians; production decode ranged 56-80 tok/s), one server start each; no prefix-cache hits (`cache_n` 2-5).

## Production shape: 512K context, `--parallel 2` (same engine and settings, `CTX=524288`, 2026-12-18)
- Starts in 91 s; host RAM 73 GB used, 52 GB available; GPUs full. Probe clean, sanity 12/12.
- Two conversations at once, unique (salted) prompts, 512 tokens each, 2 runs per size (`docs/maya-1214-bench/fixed-prod512k-2s-salt-speed-*.json`):

  | prompt | prefill tok/s (median per request) | TTFT median | decode tok/s per stream (median) | both decoding (sum) |
  |---|---|---|---|---|
  | 915 tok | 303 | 3.4 s | 44.0 | 99.2 |
  | 7,176 tok | 471 | 15.3 s | 39.8 | 96.0 |
  | 28,619 tok | 458 | 62.4 s | 46.1 | 94.6 |
  "Both decoding" counts tokens only while both streams decode (`tools/maya_bench.py`, `overlap_decode_tps`). The two prompts are read one after the other,
  so the second request's TTFT includes the first one's read. All 12 answers coherent. Author's figure: 115-119 tok/s (temperature 1, own prompts; not comparable).
- Long context, one stream, salted prompts (`docs/maya-1214-bench/fixed-prod512k-long-*.json`, `fixed-prod512k-480k-*.json`):

  | prompt (real tokens) | needle | prefill tok/s | TTFT | decode tok/s |
  |---|---|---|---|---|
  | 28,620 | 3/3 (depths 10/50/90) | 954 | 30.0 s | 72.0 |
  | 114,317 | 3/3 (depths 10/50/90) | 837 | 136.6 s | 72.6 |
  | 428,188 | 1/1 (depth 50 only) | ~675 (635 s read) | 635.7 s | - |
  Decode does not fall with context up to 114K. The 428K case is one needle, not a sample.
- Benchmark trap found on the way: `MAYA_DS4_SLOT_KEEP=1` keeps conversations across restarts, so repeated seeded prompts hit the cache and give
  nonsense TTFT/decode figures; `--salt` makes every prompt unique.

## Not done
Temperature 1, thinking on, vision, repeated runs for variance, the stray-token rate (README's flat-row guard), a report upstream to the fork author (owner posts).
