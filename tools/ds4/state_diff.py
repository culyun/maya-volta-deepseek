#!/usr/bin/env python3
# tools/ds4/state_diff.py A.state B.state [topn]: compares two ds4 state dumps (DS4_STATE_DUMP at a flat verify row,
# DS4_STATE_DUMP_END after an --ids run of the same tokens). For each buffer kind (W window ring, K / S compressor
# state, C compressed KV, I index keys) it prints the spread of row-level relative differences and the worst rows by
# layer / source, device and position, then checks that the devices' copies of each C / I source agree.
# Two offline runs of the same tokens differ too at numerically sensitive rows, so compare against that baseline.
# (A: the serve's at a flat row, B: an offline --ids recompute of the same tokens); also A's devices against each other
import sys, struct, numpy as np
def load(p):
    b = open(p, 'rb').read(); assert b[:4] == b'DS4S'
    pos = struct.unpack_from('<q', b, 4)[0]; o = 12; R = {}
    while o < len(b):
        k, i, d = struct.unpack_from('<3i', b, o); o += 12
        rows, rb = struct.unpack_from('<2q', b, o); o += 16
        R[(chr(k), i, d)] = np.frombuffer(b, np.uint8, rows * rb, o).reshape(rows, rb); o += rows * rb
    return pos, R
def e4m3_tab():
    t = np.zeros(256, np.float32)
    for c in range(256):
        s = -1.0 if c & 0x80 else 1.0; e = (c >> 3) & 15; m = c & 7
        if e == 15 and m == 7: t[c] = np.nan
        elif e == 0: t[c] = s * (m / 8) * 2.0 ** -6
        else: t[c] = s * (1 + m / 8) * 2.0 ** (e - 7)
    return t
E4 = e4m3_tab(); E2 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
def dims(kind, rb):
    for d in (64, 128, 256, 512, 1024):
        if kind == 'W' and (d + d // 32 + 15) // 16 * 16 == rb: return d
        if kind == 'C' and (d // 2 + d // 16 + 15) // 16 * 16 == rb: return d
        if kind == 'I' and (d // 2 + d // 32 + 15) // 16 * 16 == rb: return d
    return None
def decode(kind, a):
    if kind in 'KS': return a.view(np.float32).reshape(a.shape[0], -1)
    d = dims(kind, a.shape[1])
    if kind == 'W':
        v = E4[a[:, :d]]; sc = 2.0 ** (a[:, d:d + d // 32].astype(np.float32) - 127)
        return v * np.repeat(sc, 32, 1)
    lo = a[:, :d // 2] & 15; hi = a[:, :d // 2] >> 4
    v = np.empty((a.shape[0], d), np.float32); v[:, 0::2] = E2[lo]; v[:, 1::2] = E2[hi]
    if kind == 'C': sc = E4[a[:, d // 2:d // 2 + d // 16]]; return v * np.repeat(sc, 16, 1)
    sc = 2.0 ** (a[:, d // 2:d // 2 + d // 32].astype(np.float32) - 127); return v * np.repeat(sc, 32, 1)
def rel(x, y):
    n = np.maximum(np.maximum(np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)), 1e-20)
    return np.linalg.norm(np.nan_to_num(x) - np.nan_to_num(y), axis=1) / n
def rowpos(kind, key, n, pos, win=128):
    if kind == 'W':   # slot -> the position it holds now
        return {s: p for p in range(max(0, pos - win), pos) for s in [p % win]}
    return None
pa, A = load(sys.argv[1]); pb, B = load(sys.argv[2]); top = int(sys.argv[3]) if len(sys.argv) > 3 else 12
print(f'positions: A {pa}, B {pb}'); assert pa == pb, 'dumps at different positions'
out = []
for kind in 'WKSCI':
    keys = sorted(k for k in A if k[0] == kind and k in B)
    if not keys: continue
    allr = []
    for k in keys:
        a, b = A[k], B[k]; n = min(len(a), len(b))
        r = rel(decode(kind, a[:n]), decode(kind, b[:n]))
        if kind == 'W':
            sp = rowpos(kind, k, n, pa)
            for s in range(n):
                if s in sp: allr.append((r[s], k, s, sp[s]))
        else:
            for s in range(n): allr.append((r[s], k, s, s))
    v = np.array([x[0] for x in allr])
    print(f'{kind}: {len(keys)} buffers, {len(v)} rows: median rel {np.median(v):.4f}, p99 {np.percentile(v, 99):.4f}, max {v.max():.4f}, rows > 0.3: {(v > 0.3).sum()}')
    for x in sorted(allr, key=lambda x: -x[0])[:top]:
        r, k, s, p = x
        what = f'slot {s} = position {p}' if kind == 'W' else (f'row {s}' if kind in 'KS' else f'compressed row {s}')
        print(f'    {r:.3f}  layer/src {k[1]:2d} dev {k[2]}  {what}')
# A's devices against each other (C / I copies of one source)
for kind in 'CI':
    srcs = sorted(set(k[1] for k in A if k[0] == kind))
    for j in srcs:
        ds = sorted(k[2] for k in A if k[0] == kind and k[1] == j)
        for d in ds[1:]:
            a, b = A[(kind, j, ds[0])], A[(kind, j, d)]
            if a.shape == b.shape and not np.array_equal(a, b):
                rr = (a != b).any(1); print(f'  A {kind} src {j}: dev {ds[0]} vs dev {d}: {rr.sum()} rows differ, first {np.nonzero(rr)[0][:8]}')
