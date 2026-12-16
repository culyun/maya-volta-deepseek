# make_adapter.py: the nokeep Unbound v2 overlay as a maya-ds4 runtime adapter (GGUF, general.type "adapter",
# adapter.type "unbound"), every tensor F32:
#   unbound.<L>.B          [3, 5120]  orthonormal edit directions (rows)
#   unbound.<L>.s_attn / s_shared / s_routed  [3]   per-direction strengths (0: that writer not projected)
#   unbound.<L>.experts    [64]       the routed experts projected (ids, as floats)
#   unbound.<L>.d_attn     [8192]     norm-preserve scale on wo_b's input columns     (where s_attn > 0)
#   unbound.<L>.d_shared   [2304]     ... on the shared expert's down-projection input (where s_shared > 0)
#   unbound.<L>.d_routed   [64, 2304] ... on each listed expert's down-projection input, in `experts` order
#   unbound.<L>.wob_u [5120, 32], wob_v [32, 8192]; sh_u [5120, 32], sh_v [32, 2304]   Stage-2 deltas (+ U V x)
#   unbound.<L>.gate_bias  [384]      added to the router's selection bias (exp_probs_b; not the _vl one)
# Per writer: y = P (W (d * x)) + U (V x), P = I - B^T diag(s) B - the applier's target P W0 D + U V on any W.
# d = |W0 col| / |P W0 col| from the original checkpoint's tensors (src/, fetched by fetch.py).
import sys, os, struct, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ub
import numpy as np

def d_scale(W0, B, s):
    W0 = W0.astype(np.float64); Wp = W0 - B.T @ (s[:, None] * (B @ W0))
    return (np.linalg.norm(W0, axis=0) / np.maximum(np.linalg.norm(Wp, axis=0), 1e-30)).astype(np.float32)

def write_gguf(path, kv, tensors):
    """tensors: [(name, np.float32 array)] or [(name, (raw bytes, ggml type, dims innermost first))] - GGUF v3."""
    def s(x): b = x.encode(); return struct.pack('<Q', len(b)) + b
    out = bytearray(b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(kv)))
    for k, v in kv.items():
        out += s(k)
        if isinstance(v, str): out += struct.pack('<I', 8) + s(v)
        elif isinstance(v, int): out += struct.pack('<Iq', 11, v)
        else: out += struct.pack('<If', 6, float(v))
    off = 0; datas = []
    for name, a in tensors:
        if isinstance(a, tuple):   # (a replacement weight: its quantized bytes as they are)
            raw, t, dims = a
            out += s(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims)
            out += struct.pack('<IQ', t, off)
            datas.append(raw)
        else:
            a = np.ascontiguousarray(a, dtype=np.float32)
            out += s(name) + struct.pack('<I', a.ndim) + b''.join(struct.pack('<Q', d) for d in a.shape[::-1])
            out += struct.pack('<IQ', 0, off)
            datas.append(a.tobytes())
        off += (len(datas[-1]) + 31) // 32 * 32
    out += b'\0' * ((32 - len(out) % 32) % 32)
    for d in datas: out += d + b'\0' * ((32 - len(d) % 32) % 32)
    open(path + '.part', 'wb').write(out); os.replace(path + '.part', path)

# DENSE=<dir> (build_dense.py's output) and GGUF=<the model's shards, a glob>: the attention output and shared-expert
# weights the edit bakes into almost exactly (Q8_0 / Q6_K / Q5_K) carried as replacement tensors under the pack's own
# names (layers.L.attn.wo_b.weight, layers.L.ffn.shared_experts.w2.weight) - the engine loads them instead of the
# pack's and runs no edit of its own for them; their runtime pieces (d_attn / wob_*, d_shared / sh_*) are left out
DENSE = os.environ.get('DENSE', '')
G = ub.gguf_tensors(os.environ['GGUF']) if DENSE else {}
def baked(L, kind):
    g = {'attn': f'blk.{L}.attn_output_b.weight', 'shared': f'blk.{L}.ffn_down_shexp.weight'}[kind]
    p = f'{DENSE}/{g}.bin'
    if not DENSE or not os.path.exists(p): return None
    raw = open(p, 'rb').read(); t = G[g]['type']; dims = G[g]['dims']
    assert len(raw) == dims[1] * ub.row_bytes(t, dims[0]), g
    native = {'attn': f'layers.{L}.attn.wo_b.weight', 'shared': f'layers.{L}.ffn.shared_experts.w2.weight'}[kind]
    return native, (raw, t, dims)
ov = ub.overlay(); T = []; layers = []
for L in range(64):
    if not any(k.startswith(f'L{L}.') for k in ov): continue
    layers.append(L); p = f'unbound.{L}.'
    if f'L{L}.B' in ov:
        B = ov[f'L{L}.B'].astype(np.float64); T.append((p + 'B', B))
        for k in ('s_attn', 's_shared', 's_routed'): T.append((p + k, ov[f'L{L}.{k}']))
        ex = ov[f'L{L}.experts'].astype(np.int64); T.append((p + 'experts', ex.astype(np.float32)))
        ba, bs = baked(L, 'attn'), baked(L, 'shared')
        for b in (ba, bs):
            if b is not None: T.append(b)
        if ov[f'L{L}.s_attn'].max() > 0 and ba is None:
            T.append((p + 'd_attn', d_scale(ub.load_w0(f'layers.{L}.attn.wo_b'), B, ov[f'L{L}.s_attn'].astype(np.float64))))
        if ov[f'L{L}.s_shared'].max() > 0 and bs is None:
            T.append((p + 'd_shared', d_scale(ub.load_w0(f'layers.{L}.ffn.shared_experts.w2'), B, ov[f'L{L}.s_shared'].astype(np.float64))))
        if ov[f'L{L}.s_routed'].max() > 0:
            sr = ov[f'L{L}.s_routed'].astype(np.float64)
            T.append((p + 'd_routed', np.stack([d_scale(ub.load_w0(f'layers.{L}.ffn.experts.{e}.w2'), B, sr) for e in ex])))
    else:
        ba, bs = baked(L, 'attn'), baked(L, 'shared')
        for b in (ba, bs):
            if b is not None: T.append(b)
    for a, b in (('wob_U', 'wob_u'), ('wob_V', 'wob_v'), ('sh_U', 'sh_u'), ('sh_V', 'sh_v'), ('gate_bias_delta', 'gate_bias')):
        if a.startswith('wob') and ba is not None or a.startswith('sh') and bs is not None: continue
        if f'L{L}.{a}' in ov: T.append((p + b, ov[f'L{L}.{a}']))
    print(f'L{L}: ' + ', '.join(n.split('.')[-1] if n.startswith(p) else n for n, _ in T
                                if n.startswith(p) or n.startswith(f'layers.{L}.')), flush=True)
kv = {'general.architecture': 'deepseek4', 'general.type': 'adapter', 'adapter.type': 'unbound',
      'general.name': 'DeepSeek-V4.1-Flash-1214 Unbound v2 (runtime adapter)',
      'unbound.source': 'nokeepai/DeepSeek-V4.1-Flash-1214-Unbound deepseek_v41_1214_unbound_v2.safetensors sha256 9d712d5b',
      'unbound.credit': 'DeepSeek-V4.1-Flash-1214 Unbound by nokeep labs (https://nokeep.ai), nokeep Unbound Attribution License 1.0',
      'unbound.dim': 5120, 'unbound.rank': 3}
out = sys.argv[1] if len(sys.argv) > 1 else f'{ub.ROOT}/unbound-1214-adapter.gguf'
if DENSE: kv['unbound.baked'] = 'attention output and shared-expert weights replaced (DENSE build); routed experts at run time'
write_gguf(out, kv, T)
print(f'{out}: {len(T)} tensors, {len(layers)} layers, {os.path.getsize(out)/1e6:.1f} MB', flush=True)
