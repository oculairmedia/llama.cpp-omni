#!/usr/bin/env python3
"""Write a GGUF copy whose transformer stack runs a contiguous range of layers twice (SOLAR-style
self-merge / "looping" without retraining).

  gguf_repeat_layers.py IN.gguf OUT.gguf --start 14 --end 18
produces layers 0..17, then 14..17 again, then 18..N-1, renumbered contiguously; block_count grows
by (end - start). Weights are duplicated on disk (llama.cpp has no shared-block loop), so the file
and VRAM grow by (end - start) layers. Untouched layers are copied byte-for-byte.

Caveat: without post-training, duplicated layers usually cost some quality; any gain must be
measured, not assumed.
"""
import argparse, os, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("GGUF_PY", "/opt/stacks/minicpm-duplex-poc/omni/gguf-py"))))
import gguf

BLK = re.compile(r"^blk\.(\d+)\.(.+)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--start", type=int, required=True, help="first layer of the repeated range")
    ap.add_argument("--end", type=int, required=True, help="one past the last repeated layer")
    a = ap.parse_args()

    r = gguf.GGUFReader(a.input)
    arch = r.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    n = r.get_field(f"{arch}.block_count").contents()
    if not (0 < a.start < a.end <= n):
        sys.exit(f"range {a.start}..{a.end} invalid for {n} layers")
    # New layer index -> source layer index.
    order = list(range(a.end)) + list(range(a.start, a.end)) + list(range(a.end, n))
    new_n = len(order)

    by_layer, others = {}, []
    for t in r.tensors:
        m = BLK.match(t.name)
        if m:
            by_layer.setdefault(int(m.group(1)), []).append((m.group(2), t))
        else:
            others.append(t)

    plan = [(t.name, t) for t in others]
    for new_i, src in enumerate(order):
        plan += [(f"blk.{new_i}.{suffix}", t) for suffix, t in by_layer[src]]

    w = gguf.GGUFWriter(a.output, arch, endianess=r.endianess)
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        sub = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = f.contents()
        if f.name == f"{arch}.block_count":
            val = new_n
        w.add_key_value(f.name, val, vt, sub_type=sub)
    w.add_key_value("general.repeat_layers", f"{a.start}:{a.end}", gguf.GGUFValueType.STRING)

    for name, t in plan:
        w.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for _, t in plan:
        w.write_tensor_data(t.data, tensor_endianess=r.endianess)
    w.close()
    print(f"{arch}: {n} -> {new_n} layers (repeated {a.start}..{a.end - 1}); wrote {a.output}")


if __name__ == "__main__":
    main()
