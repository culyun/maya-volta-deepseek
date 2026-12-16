# ub.py - DeepSeek-V4.1-Flash-1214 Unbound baked into an existing GGUF (unsloth UD-IQ2_XXS): the overlay's edits
# (nokeepai/DeepSeek-V4.1-Flash-1214-Unbound, apply_neon_overlay_v2.py / dual_rtn_v2.py) computed in float on the
# original weights and quantized to the types the GGUF already uses for those tensors, with unsloth's imatrix.
#   routed  layers.L.ffn.experts.E.w2        -> blk.L.ffn_down_exps  (expert slice E)
#   shared  layers.L.ffn.shared_experts.w2   -> blk.L.ffn_down_shexp
#   attn    layers.L.attn.wo_b               -> blk.L.attn_output_b
#   gbias   layers.L.ffn.gate.bias           -> blk.L.exp_probs_b    (+ gate_bias_delta; bias_vl untouched)
# Target (float): W = W0 - B^T diag(s) B W0 where the class's strength > 0, then each input column's norm put back
# (norm_preserve, the applier's default), then + U V where the overlay has a Stage-2 delta for the layer.
import ctypes, json, os, struct, sys
# no transparent huge pages for this process (and its forks): beside a running engine, big numpy arrays otherwise
# spend most of their time in the kernel compacting memory (PR_SET_THP_DISABLE = 41)
try:
    ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0)
except Exception:
    pass
import numpy as np

ROOT = os.environ.get('UNBOUND_ROOT', '.')   # (the work folder: dl/ the overlay, src/ the originals)
OV = f'{ROOT}/dl/deepseek_v41_1214_unbound_v2.safetensors'
IMAT = f'{ROOT}/dl/imatrix_unsloth.gguf_file'
SRC = f'{ROOT}/src'
LIB = f'{ROOT}/tools/libggml-base.so'   # (the bake's quantizer only - make_adapter does not use it)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_read

# ggml types: (name for dequantize_row_*, block elements, block bytes)
GT = {0: ('f32', 1, 4), 8: ('q8_0', 32, 34), 13: ('q5_K', 256, 176), 14: ('q6_K', 256, 210),
      16: ('iq2_xxs', 256, 66), 17: ('iq2_xs', 256, 74), 18: ('iq3_xxs', 256, 98), 22: ('iq2_s', 256, 82)}
NEED_INIT = {16, 17, 18, 22}

_lib = None
def lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(LIB)
        _lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        _lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                             ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        _lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        for t in NEED_INIT: _lib.ggml_quantize_init(t)
    return _lib

def row_bytes(t, ne0):
    return GT[t][2] * ne0 // GT[t][1]

def quantize(t, W, imat):
    """W [rows, ne0] float32 -> bytes of type t (imat: ne0 importances or None)."""
    W = np.ascontiguousarray(W, dtype=np.float32); rows, ne0 = W.shape
    dst = np.empty(rows * row_bytes(t, ne0), dtype=np.uint8)
    im = None if imat is None else np.ascontiguousarray(imat, dtype=np.float32)
    got = lib().ggml_quantize_chunk(t, W.ctypes.data, dst.ctypes.data, 0, rows, ne0,
                                    im.ctypes.data if im is not None else None)
    assert got == dst.size, (got, dst.size)
    return dst

def dequantize(t, raw, rows, ne0):
    x = np.empty(rows * ne0, dtype=np.float32); src = np.frombuffer(raw, dtype=np.uint8)
    if t == 0: return src.view(np.float32).reshape(rows, ne0).copy()
    fn = getattr(lib(), 'dequantize_row_' + GT[t][0])
    fn(ctypes.c_void_p(src.ctypes.data), ctypes.c_void_p(x.ctypes.data), ctypes.c_int64(rows * ne0))
    return x.reshape(rows, ne0)

# ---- the original weights (src/<key>.bin from fetch.py)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
def _e4m3():
    t = np.zeros(256, np.float32)
    for c in range(256):
        s = -1.0 if c & 0x80 else 1.0; e = (c >> 3) & 15; m = c & 7
        t[c] = np.nan if (e == 15 and m == 7) else (s * (m / 8) * 2.0 ** -6 if e == 0 else s * (1 + m / 8) * 2.0 ** (e - 7))
    return t
E4M3 = _e4m3()
_idx = None
def src_index():
    global _idx
    if _idx is None: _idx = json.load(open(f'{SRC}/index.json'))
    return _idx
def e8m0(b): return np.ldexp(np.float32(1.0), b.astype(np.int32) - 127).astype(np.float32)
def load_w0(base):
    """layers.L....w2 / wo_b -> float32 [out, in] exactly as the checkpoint stores it."""
    ix = src_index(); w = ix[base + '.weight']; s = ix[base + '.scale']
    wb = np.fromfile(f'{SRC}/{base}.weight.bin', dtype=np.uint8)
    sb = np.fromfile(f'{SRC}/{base}.scale.bin', dtype=np.uint8).reshape(s['shape'])
    assert s['dtype'] == 'F8_E8M0', s
    if w['dtype'] == 'I8':   # MXFP4: two codes a byte (low nibble first), one E8M0 scale per 32 inputs
        H, I2 = w['shape']; wb = wb.reshape(H, I2)
        W = np.empty((H, I2 * 2), np.float32); W[:, 0::2] = E2M1[wb & 15]; W[:, 1::2] = E2M1[wb >> 4]
        return W * np.repeat(e8m0(sb), 32, axis=1)
    assert w['dtype'] == 'F8_E4M3', w
    H, I = w['shape']; W = E4M3[wb].reshape(H, I)
    br, bc = H // sb.shape[0], I // sb.shape[1]
    return W * np.repeat(np.repeat(e8m0(sb), br, axis=0), bc, axis=1)

# ---- the overlay
_ov = None
def overlay():
    global _ov
    if _ov is None:
        f = open(OV, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); h.pop('__metadata__', None)
        dt = {'F32': np.float32, 'F16': np.float16, 'I32': np.int32}
        out = {}
        for k, v in h.items():
            f.seek(8 + n + v['data_offsets'][0])
            out[k] = np.frombuffer(f.read(v['data_offsets'][1] - v['data_offsets'][0]), dt[v['dtype']]).reshape(v['shape'])
        _ov = out
    return _ov

def target(kind, L, W0):
    """kind: routed / shared / attn -> the edited weight in float (float64 math, float32 out)."""
    ov = overlay(); W = W0.astype(np.float64)
    skey = {'routed': 's_routed', 'shared': 's_shared', 'attn': 's_attn'}[kind]
    if f'L{L}.B' in ov and ov[f'L{L}.{skey}'].max() > 0:
        B = ov[f'L{L}.B'].astype(np.float64); s = ov[f'L{L}.{skey}'].astype(np.float64)[:, None]
        Wt = W - B.T @ (s * (B @ W))
        Wt *= np.linalg.norm(W, axis=0, keepdims=True) / np.maximum(np.linalg.norm(Wt, axis=0, keepdims=True), 1e-12)
        W = Wt
    uv = {'shared': ('sh_U', 'sh_V'), 'attn': ('wob_U', 'wob_V')}.get(kind)
    if uv and f'L{L}.{uv[0]}' in ov:
        W = W + ov[f'L{L}.{uv[0]}'].astype(np.float64) @ ov[f'L{L}.{uv[1]}'].astype(np.float64)
    return W.astype(np.float32)

# ---- the importance matrix (llama.cpp's GGUF imatrix: in_sum2 / counts, per expert for _exps)
_im = None
def imatrix(name, expert=None):
    global _im
    if _im is None:
        kv, ts = gguf_read.read(IMAT); _im = {t[0]: t for t in ts}
    s = _im.get(name + '.in_sum2'); c = _im.get(name + '.counts')
    if s is None: return None
    with open(IMAT, 'rb') as f:
        def arr(t):
            n = int(np.prod(t[1])); f.seek(t[3]); return np.frombuffer(f.read(4 * n), np.float32).reshape(t[1][::-1])
        S = arr(s); C = arr(c)
    if expert is None:
        return (S.reshape(-1) / max(float(C.reshape(-1)[0]), 1.0)).astype(np.float32)
    cnt = float(C.reshape(-1)[expert]); row = S[expert]
    if cnt <= 0:   # (never routed in the calibration: llama.cpp's own fallback is no weighting)
        return None
    return (row / cnt).astype(np.float32)

# ---- the GGUF
def gguf_tensors(pattern):
    import glob
    out = {}
    for p in sorted(glob.glob(pattern)):
        kv, ts = gguf_read.read(p)
        for name, dims, t, off in ts: out[name] = dict(path=p, dims=dims, type=t, off=off)
    return out

def plan():
    """The edits: [(kind, L, expert or None, src base key, gguf name)] and the gate-bias layers."""
    ov = overlay(); jobs = []; gb = []
    for L in range(64):
        if f'L{L}.B' in ov or f'L{L}.sh_U' in ov or f'L{L}.wob_U' in ov or f'L{L}.gate_bias_delta' in ov:
            has = f'L{L}.B' in ov
            if has and ov[f'L{L}.s_routed'].max() > 0:
                for e in ov[f'L{L}.experts'].tolist():
                    jobs.append(('routed', L, e, f'layers.{L}.ffn.experts.{e}.w2', f'blk.{L}.ffn_down_exps.weight'))
            if (has and ov[f'L{L}.s_shared'].max() > 0) or f'L{L}.sh_U' in ov:
                jobs.append(('shared', L, None, f'layers.{L}.ffn.shared_experts.w2', f'blk.{L}.ffn_down_shexp.weight'))
            if (has and ov[f'L{L}.s_attn'].max() > 0) or f'L{L}.wob_U' in ov:
                jobs.append(('attn', L, None, f'layers.{L}.attn.wo_b', f'blk.{L}.attn_output_b.weight'))
            if f'L{L}.gate_bias_delta' in ov: gb.append(L)
    return jobs, gb
