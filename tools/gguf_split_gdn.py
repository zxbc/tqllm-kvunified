#!/usr/bin/env python3
"""gguf_split_gdn.py IN OUT

Split a Qwen3.5 GGUF's fused Gated-DeltaNet (GDN) projections into the separate tensors the
tqllm qwen35 engine loads (src/models/qwen/qwen35/qwen35_load.cpp).

ggml-org's Qwen3.5 GGUF fuses, per GDN layer L:
    blk.L.attn_qkv_gate.weight  [H, 2*key_dim + 2*value_dim]  = [attn_qkv | attn_gate]
    blk.L.ssm_beta_alpha.weight [H, 2*n_v_heads]              = [ssm_beta | ssm_alpha]
The engine instead loads attn_qkv / attn_gate / ssm_beta / ssm_alpha as separate tensors, and
throws "missing GGUF tensor" on the fused names.

The engine also decides tied-vs-separate head by presence of output.weight
(qwen35_types.hpp: c.tied = !tensors.count("output.weight")). Small Qwen3.5 GGUFs are tied, and
a tied raw-Q8_0 head has no multi-token (prefill) kernel: head_argmax only takes a registered
weight format (lm_head.fmt) or a Q6_K / Q5_K head, so prefill throws "multi-token path needs a
Q6_K / Q5_K LM head". The fix is an exact byte copy of token_embd.weight added as
output.weight: the loader then reads the head through weight_format(8) (Q8_0 -> I8H) and the
registered-format head path (head_mv) works on both decode and prefill. Cost: one extra
~270 MB Q8_0 tensor.

WHY THIS IS A PURE BYTE SLICE (no dequantisation):
  In a GGUF the contiguous dimension is ne[0]. A Q8_0 block (tqllm type 8 = FP16 scale + 32 int8
  = 34 bytes, src/core/gguf.hpp + gguf.cpp) spans 32 elements of ne[0]. The hidden size ne[0]
  (1024) is a multiple of 32, so every ne[1] index owns whole blocks. Both splits cut the OUTER
  dimension ne[1], which therefore lands exactly on a block-group boundary:
      attn_qkv_gate [H, 8192] -> attn_qkv [H, 6144] (first 6144*32 blocks) + attn_gate [H, 2048]
      ssm_beta_alpha [H, 32]  -> ssm_beta [H, 16]   (first 16*32 blocks) + ssm_alpha [H, 16]
  Every tensor that is not split is copied byte for byte, so the output is numerically identical
  to the source. Keeping ssm_beta / ssm_alpha as Q8_0 (rather than dequantising to BF16) preserves
  their exact source quantisation; the engine's loader g_cats all four into one Q8_0 w_mix
  (qwen35_forward.cpp g_cat) and the forward runs it as a single matvec (mix_mm: !w_ba.p path).

The fused column order is the llama.cpp Qwen3.5 layout (llama.cpp src/models/qwen35.cpp):
    wqkv_z             = {H, key_dim*2 + value_dim*2}  -> [qkv (key_dim*2 + value_dim) | gate (value_dim)]
    ssm_beta_alpha_cat = {H, n_v_heads*2}              -> [beta (n_v_heads) | alpha (n_v_heads)]
where key_dim = ssm.group_count * ssm.state_size, value_dim = ssm.time_step_rank *
(ssm.inner_size / ssm.time_step_rank), n_v_heads = ssm.time_step_rank. All read from the file's
qwen35.ssm.* metadata, so the split point is derived, not hardcoded to one model size.

GGUF v3, dependency-free (struct). Reuses the repo's GGUF read/write conventions (tools/gguf_truncate.py).
"""
import os
import re
import struct
import sys

# tqllm GgmlType (src/core/gguf.hpp) -- a sparse subset of ggml ids, NOT upstream ggml numbering:
#   F32 = 0 (4 B/elem), BF16 = 30 (2 B/elem), Q8_0 = 8 (32 elems / 34 B: FP16 scale + 32 int8).
GGML_F32, GGML_BF16, GGML_Q8_0 = 0, 30, 8
BLOCK = {GGML_F32: (1, 4), GGML_BF16: (1, 2), GGML_Q8_0: (32, 34)}  # (elems, bytes) per block

T_STRING, T_ARRAY = 8, 9
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
          6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def tensor_bytes(dims, typ):
    e, b = BLOCK[typ]
    n = 1
    for d in dims:
        n *= d
    if n % e:
        raise SystemExit("fatal: %d elements is not a multiple of the %d-element block for type %d" % (n, e, typ))
    return n // e * b


class R:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def string(self):
        return self.f.read(self.u64())

    def value(self, t):
        if t == T_STRING:
            return self.string()
        if t == T_ARRAY:
            et, n = self.u32(), self.u64()
            return (et, [self.value(et) for _ in range(n)])
        fmt = SCALAR[t]
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]


def w_string(out, b):
    out += struct.pack("<Q", len(b)) + b


def w_value(out, t, v):
    if t == T_STRING:
        w_string(out, v)
    elif t == T_ARRAY:
        et, items = v
        out += struct.pack("<IQ", et, len(items))
        for x in items:
            w_value(out, et, x)
    else:
        out += struct.pack(SCALAR[t], v)


def num(kv, key):
    for k, t, v in kv:
        if k == key:
            return v
    raise SystemExit("fatal: missing KV %r" % key)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: gguf_split_gdn.py IN OUT")
    src, dst = sys.argv[1], sys.argv[2]
    f = open(src, "rb")
    magic, version = f.read(4), struct.unpack("<I", f.read(4))[0]
    assert magic == b"GGUF" and version == 3, "GGUF v3 only"
    r = R(f)
    n_tensors, n_kv = r.u64(), r.u64()
    kv = []
    for _ in range(n_kv):
        k = r.string()
        t = r.u32()
        kv.append([k, t, r.value(t)])
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        typ = r.u32()
        off = r.u64()
        tensors.append([name, dims, typ, off])
    align = int(num(kv, b"general.alignment")) if any(k == b"general.alignment" for k, _, _ in kv) else 32
    data0 = (f.tell() + align - 1) // align * align

    # derive the GDN split widths from the file's ssm metadata (not hardcoded to one model)
    gc, ss = int(num(kv, b"qwen35.ssm.group_count")), int(num(kv, b"qwen35.ssm.state_size"))
    tsr, inner = int(num(kv, b"qwen35.ssm.time_step_rank")), int(num(kv, b"qwen35.ssm.inner_size"))
    key_dim = gc * ss
    value_dim = tsr * (inner // tsr)
    n_vh = tsr
    qkv_w, gate_w, ba_w = 2 * key_dim + value_dim, value_dim, 2 * n_vh

    re_qkv = re.compile(rb"^blk\.(\d+)\.attn_qkv_gate\.weight$")
    re_ba = re.compile(rb"^blk\.(\d+)\.ssm_beta_alpha\.weight$")

    out = []  # [name, dims, typ, (abs_start, byte_offset, byte_len)]
    n_qkv = n_ba = 0
    for name, dims, typ, off in tensors:
        if re_qkv.match(name):
            H = dims[0]
            assert dims == [H, qkv_w + gate_w] and typ == GGML_Q8_0, \
                "attn_qkv_gate %s t%d != [%d, %d] Q8_0" % (dims, typ, H, qkv_w + gate_w)
            base, qb = data0 + off, tensor_bytes([H, qkv_w], GGML_Q8_0)
            out.append([name.replace(b"attn_qkv_gate", b"attn_qkv"), [H, qkv_w], GGML_Q8_0, (base, 0, qb)])
            out.append([name.replace(b"attn_qkv_gate", b"attn_gate"), [H, gate_w], GGML_Q8_0,
                        (base, qb, tensor_bytes([H, gate_w], GGML_Q8_0))])
            n_qkv += 1
        elif re_ba.match(name):
            H = dims[0]
            assert dims == [H, ba_w] and typ == GGML_Q8_0, \
                "ssm_beta_alpha %s t%d != [%d, %d] Q8_0" % (dims, typ, H, ba_w)
            base, bb = data0 + off, tensor_bytes([H, n_vh], GGML_Q8_0)
            out.append([name.replace(b"ssm_beta_alpha", b"ssm_beta"), [H, n_vh], GGML_Q8_0, (base, 0, bb)])
            out.append([name.replace(b"ssm_beta_alpha", b"ssm_alpha"), [H, n_vh], GGML_Q8_0,
                        (base, bb, tensor_bytes([H, n_vh], GGML_Q8_0))])
            n_ba += 1
        else:
            out.append([name, dims, typ, (data0 + off, 0, tensor_bytes(dims, typ))])
    assert n_qkv == n_ba, "a layer has a fused attn_qkv_gate but no ssm_beta_alpha (or vice versa)"

    # tied-head fix: add output.weight as an exact byte copy of token_embd.weight so the loader
    # takes the registered-format head path (see the header comment).
    n_head = 0
    if not any(name == b"output.weight" for name, _, _, _ in out):
        for name, dims, typ, src in out:
            if name == b"token_embd.weight":
                out.append([b"output.weight", dims, typ, src])
                n_head = 1
                break

    offs, cur = [], 0
    for name, dims, typ, s in out:
        offs.append(cur)
        cur += (s[2] + align - 1) // align * align

    header = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(out), len(kv))
    for k, t, v in kv:
        w_string(header, k)
        header += struct.pack("<I", t)
        w_value(header, t, v)
    for (name, dims, typ, _), off in zip(out, offs):
        w_string(header, name)
        header += struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        header += struct.pack("<IQ", typ, off)
    header += b"\0" * ((-len(header)) % align)

    with open(dst, "wb") as o:
        o.write(header)
        for name, dims, typ, (start, so, ln) in out:
            f.seek(start + so)
            left = ln
            while left:
                chunk = f.read(min(left, 64 << 20))
                if not chunk:
                    raise SystemExit("fatal: short read of %r" % name)
                o.write(chunk)
                left -= len(chunk)
            o.write(b"\0" * ((-ln) % align))
    f.close()
    head_note = ", +output.weight byte copy of token_embd (tied-head fix)" if n_head else ""
    print("%s: %d tensors (%d GDN layers split: 2 -> 4 each; key_dim=%d value_dim=%d n_v_heads=%d%s), %.2f GB"
          % (dst, len(out), n_qkv, key_dim, value_dim, n_vh, head_note, os.path.getsize(dst) / 1e9))


if __name__ == "__main__":
    main()
