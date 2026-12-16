# minimal GGUF reader: metadata kv and tensor table (name, dims, type, absolute offset)
import struct
def _rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
def _rs(f): n, = _rd(f, 'Q'); return f.read(n).decode('utf8', 'replace')
def _val(f, t):
    m = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    if t in m: return _rd(f, m[t])[0]
    if t == 8: return _rs(f)
    if t == 9:
        at, = _rd(f, 'I'); n, = _rd(f, 'Q'); return [_val(f, at) for _ in range(n)]
    raise ValueError(t)
def read(path):
    f = open(path, 'rb'); assert f.read(4) == b'GGUF'; v, = _rd(f, 'I'); nt, nkv = _rd(f, 'QQ')
    kv = {}
    for _ in range(nkv):
        k = _rs(f); t, = _rd(f, 'I'); kv[k] = _val(f, t)
    ts = []
    for _ in range(nt):
        name = _rs(f); nd, = _rd(f, 'I'); dims = list(_rd(f, 'Q' * nd)); t, = _rd(f, 'I'); off, = _rd(f, 'Q')
        ts.append([name, dims, t, off])
    align = kv.get('general.alignment', 32); base = (f.tell() + align - 1) // align * align
    for x in ts: x[3] += base
    return kv, ts
