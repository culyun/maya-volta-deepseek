# The runtime adapter's arithmetic on the CPU, as the engine runs it on 4 tensor-parallel members (each its slice of the
# writer's inputs: partial outputs projected, deltas from their V columns, then summed), against the overlay's applier
# (ub.target: the edited weight) - layer L's wo_b, shared w2 and some routed w2.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, ub, gguf_read as gr
L = int(sys.argv[1]) if len(sys.argv) > 1 else 21
A = os.path.join(os.environ.get('UNBOUND_ROOT', '.'), 'unbound-1214-adapter.gguf')
kv, ts = gr.read(A)
f = open(A, 'rb')
def T(name):
    for t in ts:
        if t[0] == name:
            shape = t[1][::-1]; f.seek(t[3]); n = int(np.prod(shape))
            return np.frombuffer(f.read(4 * n), np.float32).reshape(shape)
    return None
p = f'unbound.{L}.'
B = T(p + 'B').astype(np.float64)
rng = np.random.default_rng(0)
def proj(y, s): return y - B.T @ (s[:, None] * (B @ y))
def run(kind, W0, d, U, V, s, nm=4):
    I = W0.shape[1]; X = rng.standard_normal((I, 4))
    ref = ub.target(kind, L, W0).astype(np.float64) @ X
    out = np.zeros((W0.shape[0], 4)); w = I // nm
    for m in range(nm):
        sl = slice(m * w, (m + 1) * w)
        x = X[sl]
        v = V[:, sl].astype(np.float64) @ x if V is not None else None
        xs = x * d[sl, None] if d is not None else x
        y = W0[:, sl].astype(np.float64) @ xs
        if s is not None and s.max() > 0: y = proj(y, s)
        if U is not None: y = y + U.astype(np.float64) @ v
        out += y
    e = np.linalg.norm(out - ref) / np.linalg.norm(ref)
    base = np.linalg.norm(W0.astype(np.float64) @ X - ref) / np.linalg.norm(ref)
    print(f'L{L} {kind:7s}: rel err runtime {e:.2e}   (unedited weight: {base:.2e})')
sa, ss, sr = T(p + 's_attn'), T(p + 's_shared'), T(p + 's_routed')
if T(p + 'd_attn') is not None or T(p + 'wob_u') is not None:
    run('attn', ub.load_w0(f'layers.{L}.attn.wo_b'), T(p + 'd_attn'), T(p + 'wob_u'), T(p + 'wob_v'), sa.astype(np.float64))
run('shared', ub.load_w0(f'layers.{L}.ffn.shared_experts.w2'), T(p + 'd_shared'), T(p + 'sh_u'), T(p + 'sh_v'), ss.astype(np.float64))
ex = T(p + 'experts').astype(int); dr = T(p + 'd_routed')
for k in (0, len(ex) // 2, len(ex) - 1):
    run('routed', ub.load_w0(f'layers.{L}.ffn.experts.{ex[k]}.w2'), dr[k], None, None, sr.astype(np.float64))
gb = T(p + 'gate_bias'); print(f'L{L} gate_bias delta: max |d| {np.abs(gb).max():.4f}' if gb is not None else f'L{L}: no gate bias')
