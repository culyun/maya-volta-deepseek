#!/usr/bin/env python3
"""IQ2's codebooks in 4 bits a value (src/ds4/ds4_iq2_packed.hpp): made from, or checked against, ggml's grids.

    python3 tools/ds4/gen_iq2_packed.py            # check the header in the tree (every entry, every sign pattern)
    python3 tools/ds4/gen_iq2_packed.py --write    # print the header's arrays anew
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PALETTE = [8, 25, 43, 0, -8, -25, -43, 0]   # index | 4 for a negative value: the kernels' two byte tables


def grids():
    text = (ROOT / "third_party/ggml/ggml-common.h").read_text()
    for tag, n in (("iq2xxs", 256), ("iq2xs", 512), ("iq2s", 1024)):
        raw = text.split(tag + "_grid, ")[1].split("GGML_TABLE_END")[0]
        rows = [int(x, 16).to_bytes(8, "little") for x in re.findall("0x[0-9a-fA-F]+", raw)]
        assert len(rows) == n
        yield tag, rows, [sum(PALETTE.index(b) << (4 * i) for i, b in enumerate(r)) for r in rows]


def main():
    header = ROOT / "src/ds4/ds4_iq2_packed.hpp"
    for tag, rows, packed in grids():
        if "--write" in sys.argv:
            print("k%s_packed:" % tag, ", ".join("0x%08xu" % w for w in packed))
            continue
        body = header.read_text().split("k%s_packed[%d] = {" % (tag, len(rows)))[1].split("}")[0]
        assert [int(x[:-1], 16) for x in re.findall("0x[0-9a-f]+u", body)] == packed, tag
        for r, w in zip(rows, packed):
            for s in range(256):
                u = w | sum((s >> i & 1) << (4 * i + 2) for i in range(8))
                assert all(PALETTE[u >> 4 * i & 15] == (-v if s >> i & 1 else v) for i, v in enumerate(r))
        print(tag, len(rows), "entries x 256 sign patterns: ok")


if __name__ == "__main__":
    main()
