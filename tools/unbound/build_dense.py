# build_dense.py: the Unbound edits that bake exactly - shared experts' w2 and attention wo_b (Q8_0 / Q6_K / Q5_K in
# the GGUF) and the router biases (F32) - into out/<gguf tensor name>.bin, the new bytes of each whole tensor.
# JOBS worker processes (default 8; taskset by the caller); resumable.
import sys, os, json, multiprocessing as mp, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ub
OUT = f'{ub.ROOT}/out'
GGUF = os.environ['GGUF']   # (the model's shards, a glob)

def one(job):
    kind, L, e, base, gname, g = job
    p = f'{OUT}/{gname}.bin'
    if os.path.exists(p): return gname, 'kept', 0.0
    t0 = time.time(); t = g['type']; ne0, rows = g['dims'][0], g['dims'][1]
    W0 = ub.load_w0(base); assert W0.shape == (rows, ne0)
    q = ub.quantize(t, ub.target(kind, L, W0), ub.imatrix(gname))
    assert q.size == rows * ub.row_bytes(t, ne0)
    q.tofile(p + '.part'); os.replace(p + '.part', p)
    return gname, ub.GT[t][0], time.time() - t0

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    G = ub.gguf_tensors(GGUF); jobs, gb = ub.plan(); ov = ub.overlay()
    dense = [j + (G[j[4]],) for j in jobs if j[0] != 'routed']
    # router biases: F32 [384] + delta (the applier adds in the bias's own dtype)
    for L in gb:
        name = f'blk.{L}.exp_probs_b.bias'; g = G[name]; assert g['type'] == 0 and g['dims'] == [384]
        with open(g['path'], 'rb') as f: f.seek(g['off']); b = np.frombuffer(f.read(384 * 4), np.float32)
        (b + ov[f'L{L}.gate_bias_delta'].astype(np.float32)).astype(np.float32).tofile(f'{OUT}/{name}.bin')
    print(f'{len(gb)} router biases written; {len(dense)} dense matrices to quantize', flush=True)
    with mp.get_context('fork').Pool(int(os.environ.get('JOBS', '8'))) as pool:
        for i, (name, how, dt) in enumerate(pool.imap_unordered(one, dense), 1):
            print(f'{i}/{len(dense)} {name} {how} {dt:.1f}s', flush=True)
    json.dump({'dense': [j[4] for j in dense], 'gbias': [f'blk.{L}.exp_probs_b.bias' for L in gb]},
              open(f'{OUT}/manifest.json', 'w'), indent=1)
    print('dense done', flush=True)
