# fetch.py: the Unbound overlay's target tensors from deepseek-ai/DeepSeek-V4.1-Flash-1214, by HTTP byte range.
# Output: src/<key>.bin (raw bytes) + src/index.json {key: {dtype, shape, shard}}.  Resumable (skips complete files).
import json, struct, re, os, sys, urllib.request, concurrent.futures as cf, time
REPO = 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/'
OV = os.environ.get('UNBOUND_ROOT', '.') + '/dl/deepseek_v41_1214_unbound_v2.safetensors'
OUT = os.environ.get('UNBOUND_ROOT', '.') + '/src'
UA = {'User-Agent': 'gguf-header'}
def get(url, a=None, b=None, tries=6):
    for t in range(tries):
        try:
            h = dict(UA)
            if a is not None: h['Range'] = f'bytes={a}-{b}'
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                d = r.read()
            if a is not None and len(d) != b - a + 1: raise IOError(f'short read {len(d)} of {b-a+1}')
            return d
        except Exception as e:
            if t == tries - 1: raise
            time.sleep(2 + 3 * t)
def ov_read():
    f = open(OV, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); h.pop('__metadata__', None)
    def val(k):
        v = h[k]; f.seek(8 + n + v['data_offsets'][0]); b = f.read(v['data_offsets'][1] - v['data_offsets'][0])
        return struct.unpack('<%d%s' % (len(b) // 4, 'i' if v['dtype'] == 'I32' else 'f'), b)
    return h, val
h, val = ov_read()
want = set()
for L in range(40):
    if f'L{L}.B' not in h: continue
    if max(val(f'L{L}.s_routed')) > 0:
        for e in val(f'L{L}.experts'): want.add(f'layers.{L}.ffn.experts.{e}.w2')
    if max(val(f'L{L}.s_attn')) > 0 or f'L{L}.wob_U' in h: want.add(f'layers.{L}.attn.wo_b')
    if max(val(f'L{L}.s_shared')) > 0 or f'L{L}.sh_U' in h: want.add(f'layers.{L}.ffn.shared_experts.w2')
wm = json.loads(get(REPO + 'model.safetensors.index.json'))['weight_map']
keys = []
for w in sorted(want):
    for suf in ('.weight', '.scale'):
        k = w + suf
        if k not in wm: sys.exit(f'missing in the index: {k}')
        keys.append(k)
shards = sorted({wm[k] for k in keys})
print(f'{len(want)} matrices, {len(keys)} tensors in {len(shards)} shards', flush=True)
hdr = {}
def head(s):
    n = struct.unpack('<Q', get(REPO + s, 0, 7))[0]
    return s, n, json.loads(get(REPO + s, 8, 8 + n - 1))
with cf.ThreadPoolExecutor(8) as ex:
    for s, n, j in ex.map(head, shards): hdr[s] = (n, j)
idx = {}; jobs = []; total = 0
for k in keys:
    s = wm[k]; n, j = hdr[s]; v = j[k]; a = 8 + n + v['data_offsets'][0]; b = 8 + n + v['data_offsets'][1] - 1
    idx[k] = dict(dtype=v['dtype'], shape=v['shape'], shard=s); jobs.append((k, s, a, b)); total += b - a + 1
json.dump(idx, open(f'{OUT}/index.json', 'w'), indent=0)
print(f'{total/1e9:.2f} GB to fetch; dtypes: {sorted({(v["dtype"]) for v in idx.values()})}', flush=True)
done = [0, 0]; t0 = time.time()
def one(job):
    k, s, a, b = job; p = f'{OUT}/{k}.bin'
    if os.path.exists(p) and os.path.getsize(p) == b - a + 1: return b - a + 1
    CH = 64 << 20; tmp = p + '.part'
    with open(tmp, 'wb') as f:
        for x in range(a, b + 1, CH): f.write(get(REPO + s, x, min(b, x + CH - 1)))
    os.replace(tmp, p); return b - a + 1
with cf.ThreadPoolExecutor(int(os.environ.get('STREAMS', '8'))) as ex:
    for nb in ex.map(one, jobs):
        done[0] += nb; done[1] += 1
        if done[1] % 200 == 0 or done[1] == len(jobs):
            print(f'{done[1]}/{len(jobs)} tensors, {done[0]/1e9:.2f} GB, {done[0]/1e6/(time.time()-t0):.0f} MB/s', flush=True)
print('fetch done', flush=True)
