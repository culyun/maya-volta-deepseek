# Source differences from Maya v1.1.60

The exact diff of commit `156434c8` against the official Maya v1.1.60 commit
`8b0a449c599fbb370a1dcc0979ae7c84d4310529`: [`production-v1.1.60.patch`](production-v1.1.60.patch), its hunks indexed in
[`HUNK-INDEX.md`](HUNK-INDEX.md). Settings are in [`FEATURE-FLAGS.md`](FEATURE-FLAGS.md).

## Added 7-14 December 2026

| Changed file | Source change |
|---|---|
| `src/ds4/ds4_model.cu` | Every decode step waits for the cuBLAS warm-up after a load (the startup stall); sum and residual step fused; short windows grouped by ballots; F32 routers packed when exact; drafter windows in the undo log; `DS4_DOWN_ZC`; `DS4_TEST_LAYERS`. |
| `src/ds4/ds4_kernels.cu` | Indexer scores on FP16 tensor cores; one-exchange sums for 1-6 rows; ranked router picks; attention with the query in registers. |
| `src/ds4/ds4_linear.cuh`, `ds4_radix.cuh`, `ds4_group.cuh` | New: full-window decode attention, ordered top-512 selection, expert grouping. |
| `src/ds4/ds4_iq.cu`, `ds4_iq2_packed.hpp`, `ds4_iq_dn_pair.hpp` | Packed IQ2 codebooks; paired down-projection; expert kernels for 2, 3 and 6 entries; Q6_K without per-column checks. |
| `src/ds4/ds4_gguf.cu` | Q8_0 products for uniform jobs, with 16-byte loads, and two short rows a warp. |
| `src/ds4/ds4_main.cpp` | Kept conversations found again after a stopped read (upstream #906, #1272); trusted lookup rounds without a draft; background requests. |
| `src/ds4/ds4_lane_parity.cpp` | Upstream 70cca1d7: a dangling list in the self-test. |
| `src/spec/`, `include/strata/spec/` | Trusted lookup and an optional deeper search. |
| `serve/loop_guard.py`, `serve/server.py` | Notes for near-identical repeated tool calls; per-request `bundle`, `bg` and `lookup_trust`. |
| `tests/`, `tools/ds4/` | Tests for the undo log, exact routers and paired down-projection; a generator and checker for the packed codebooks. |

## Earlier changes

| Changed file | Source change |
|---|---|
| `CMakeLists.txt` | Registers the undo-log contract test when project tests are enabled. |
| `serve/loop_guard.py` | Adds whole-conversation repeated-tool detection with configurable warning and block thresholds. |
| `serve/server.py` | Adds undo/slot-reuse metrics and a non-streaming `/v1/sweep` endpoint for multiple tails sharing a prefix. |
| `serve/web/monitor.js` | Adds a prefill reuse card distinguishing slot/shared-prefix reuse, undo rewinds, and misses. |
| `src/ds4/ds4_gguf.cu` | Adds combine metadata staging and configurable combine launch size. The current call path does not establish use of the staged mask pointer. |
| `src/ds4/ds4_iq.cu` | Adds an NC=16 full-width quantized GEMV branch and Q6_K read-only loads. |
| `src/ds4/ds4_iq_cpu.cpp` | Reuses per-thread gate/up layout until row count or worker count changes. |
| `src/ds4/ds4_kernels.cu` | (2026-11-25) The undo commit copies in 16-byte units when every pointer is aligned (`MAYA_DS4_UNDO_VEC`, default on): with the log in host-mapped memory the byte loop cost 130–300 µs a round. Adds undo recording/commit/rewind kernels, configurable all-reduce blocks, FP4 unpack read-only loads, resident-expert selection controls, optional attention/indexing paths, device-position and gather groundwork, and profiling instrumentation. |
| `src/ds4/ds4_kernels.cuh` | Extends kernel data structures and declarations for device positions, gathers, undo buffers, batched rewind, and commit. |
| `src/ds4/ds4_main.cpp` | Adds bounded decode/NVTX capture, undo metrics, and optional undo-first conversation restore. |
| `src/ds4/ds4_model.cu` | (2026-11-25) `MAYA_DS4_DRAFT_TP=1`: the DSpark blocks tensor parallel over the drafter's group (split at load like trunk layers, every drafter expert in VRAM as member parts, each member's ring seeded, the blocks run on the members' worker threads with the group's all-reduce; batched drafting falls back to per-conversation drafting). Manages undo state and restore lifecycle; adds indexer shortcuts and optional scored-cache, P2P, packed-attention, device-position, and resident-routing paths. |
| `src/ds4/ds4_os.hpp` | (2026-11-22) `MAYA_DS4_THP`: anonymous RAM-tier mappings get `MADV_NOHUGEPAGE` unless `MAYA_DS4_THP=1`, so loading the expert RAM tier no longer storms kcompactd/khugepaged under `defrag=madvise`. |
| `src/ds4/ds4_model.hpp` | Exposes undo counters in model statistics. |
| `src/ds4/ds4_undo_log.hpp` | Defines host-side circular overwrite/rewind index math and the shared undo contract. |
| `src/kernels/cpu/iq_avx2.cpp` | Adds a compiler unroll hint to the IQ1_M row-dot loop. |
| `tests/ds4_undo_log_test.cpp` | Tests the undo-log overwrite and restore index contract. |

Resident routing can change which experts are selected, so output equality with upstream is not established.

## Not in the production commit

`bae1086` on branch `maya-volta-deepseek-1.1.60-pmask` (opt-in `MAYA_DS4_COMB_PMASK=1`) finishes the 8BM
combine staging for the CPU lane's pick mask. It is a no-op on this deployment: the mask buffer exists only
with `MAYA_DS4_LANE_PARITY=1`, which production does not set, so the combine never reads it. It is kept out of
the production patch.
