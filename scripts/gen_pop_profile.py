#!/usr/bin/env python3
"""task 3857: expert 使用回数 (exp_stats の .bin) から人気順の表を作る。

同梱の表 (crates/denno-engine/assets/pop_flash_next_48x512_v1.bin) は、この
ツリーの lab 実行が書いた exp_stats のファイルからこのスクリプトで作った。
外部のコード・データは使わない。

使い方:

    python3 scripts/gen_pop_profile.py <dnnoexps-*.bin> <out.bin> [--keep 320]

形式 (リトルエンディアン、pop_init.rs の doc と同じ):

    0   magic[8] = "DNNOPOP1"
    8   version u32 (= 1)
    12  n_layer u32
    16  n_expert u32
    20  層ごと: count u32, 続いて count 個の u16 (expert id、人気の降順)
"""

import struct
import sys

MAGIC = b"DNNOPOP1"
VERSION = 1


def read_counts(path):
    b = open(path, "rb").read()
    if b[:8] != b"DNNOEXPS":
        raise SystemExit(f"{path}: exp_stats のファイルではない")
    version, n_layer, n_expert = struct.unpack_from("<III", b, 8)
    if version not in (1, 2):
        raise SystemExit(f"{path}: 版 {version} は未対応")
    dir_len = struct.unpack_from("<I", b, 20)[0]
    body = 24 + dir_len + 8 + (8 if version >= 2 else 0)
    cells = struct.unpack_from("<%dI" % (n_layer * n_expert), b, body)
    return n_layer, n_expert, cells


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    keep = 320
    if "--keep" in argv:
        keep = int(argv[argv.index("--keep") + 1])
    n_layer, n_expert, cells = read_counts(argv[1])
    out = bytearray(MAGIC + struct.pack("<III", VERSION, n_layer, n_expert))
    for l in range(n_layer):
        row = cells[l * n_expert:(l + 1) * n_expert]
        order = [e for e in range(n_expert) if row[e] > 0]
        order.sort(key=lambda e: (-row[e], e))
        order = order[:keep]
        out += struct.pack("<I", len(order))
        out += struct.pack("<%dH" % len(order), *order)
    open(argv[2], "wb").write(out)
    print(f"wrote {argv[2]}: {n_layer}x{n_expert}, {len(out)} bytes")


if __name__ == "__main__":
    main(sys.argv)
