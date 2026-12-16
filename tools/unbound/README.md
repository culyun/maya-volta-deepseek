# The Unbound runtime adapter

This applies nokeep labs' DeepSeek-V4.1-Flash-1214 Unbound v2 overlay
(`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`, `deepseek_v41_1214_unbound_v2.safetensors`, 23 MB)
to the unedited Unsloth GGUF quants while the engine runs. The quantized weights are not rewritten.

> DeepSeek-V4.1-Flash-1214 Unbound by nokeep labs (https://nokeep.ai). The overlay is under the
> nokeep Unbound Attribution License 1.0: a derivative keeps "Unbound" in its name and carries this credit.

## Why at run time

The overlay edits, in layers 7 to 38, the matrices that write into the residual stream:

- the attention output `wo_b`;
- the shared expert's down projection;
- 64 listed routed experts' down projections a layer.

Each is changed as `W' = normpreserve(W - Bᵀ diag(s) B W) + U V`. B is 3 orthonormal directions; U V is a
rank-32 delta for some layers' `wo_b` and shared expert. The overlay also adds a delta to the router's selection bias.

Baking this into the quants works for the Q8_0 and IQ3_XXS tensors. It does not work for IQ2_S experts (layers 10 to 19
and 35 to 39). Requantized with the edit, they land 1.4 to 2.7 times farther from the edited weights than the
unedited expert is.

At run time the edit is applied to each writer's output instead:

    W' x = P (W (D ∘ x)) + U (V x),    P = I - Bᵀ diag(s) B,    D = |W col| / |P W col|

Every term is linear in the writer's output. A tensor-parallel member's partial sum therefore takes it exactly,
before the group's all-reduce.

## Building the adapter file

1. `fetch.py` downloads the overlay's original weights by byte range from `deepseek-ai/DeepSeek-V4.1-Flash-1214`:
   the touched `w2` / `wo_b` tensors and their scales, 13 GB. The norm-preserve scales D need the original weights.
2. `make_adapter.py` writes `unbound-1214-adapter.gguf` (64 MB, F32). Each layer gets B, the strengths, the
   expert list, the D scales, the U / V deltas and the bias delta.
3. `check_adapter.py L` checks layer L. It emulates the engine's 4-way split on the CPU and compares the result with
   the overlay's applier (`ub.target`).

Set `UNBOUND_ROOT` to the work folder: `dl/` holds the overlay, `src/` the fetched weights. On 15 December
`check_adapter.py` gave a relative error of about 4e-8 for layers 12, 21 and 37, on every writer. The edit itself
is 1 to 5% of the output.

## In the engine

`--unbound FILE` (or `MAYA_DS4_UNBOUND=FILE`) loads it for every conversation. The start-up log gives the layer
counts and the credit line.

| Path | Hook |
|---|---|
| Decode and verify windows (`layer()`) | `wo_b` and the shared expert's `s2` on each member's partial output. For routed picks of edited experts (`gg::moe_down`, `gg::win_experts`), h is scaled before the down projection and the output projected before the combine. |
| Prompt chunks (`layer_chunk`, `run_set`) | The same on each attention slab, on the shared expert's GEMM, and on each expert set's FP16 h rows and `c.y` rows. |
| CPU lane (`cpu_experts`) | The host scales h (`c_xhd`) before the down projection and projects the outputs (`c_yd`). |
| Router | The bias delta is added to each member's copy of `exp_probs_b` at load. The vision bias is not changed. |

MTP layers are not edited. The decode shared expert does not use the int8 pre-rounded path (`DS4_DECODE_TRIM&1`)
in edited layers. DS4_LANE_PARITY's per-member CPU rows are not covered (a warning is printed once).

Saved conversation caches (`slots/`) were computed without the adapter. Use a separate slot folder when the adapter
is on.
