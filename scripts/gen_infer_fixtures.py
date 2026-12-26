#!/usr/bin/env python3
"""Generate tiny Metal-compatible GGUF fixtures under fixtures/infer/.

The fixtures are synthetic and deterministic (fixed seeds). They mirror the
tokenizer metadata of the existing tiny fixtures and use weight shapes and
quantization kinds accepted by the Metal inference engine:

- tiny_gemma_metal.gguf: 1-layer gemma-embedding, embd 64, ffn 64, 1 head,
  head_dim 64, context 64, Q8_0 matrices, F32 norms.
- tiny_bert_metal.gguf: 1-layer bert, embd 64, ffn 64, 1 head, head_dim 64,
  context 8192 (position table 1300 rows), F32 weights.
- tiny_bert_f16_metal.gguf: same bert shape with F16 weight matrices
  (kind 1), context 64. Metal registration rejects F16, so load_bert_with
  falls back to the CPU model.
- tiny_qwen3_metal.gguf: 1-layer qwen3, embd 512, ffn 2304, 4 query heads /
  2 KV heads, head_dim 128, context 4096, vocab 320 (tokenizer 268), Q8_0 token embedding,
  Q4_K attention/FFN matrices, Q6_K output and ffn_down. Output row 0 is
  huge positive and all other rows are zero, so token 0 ("<|im_end|>") is
  the greedy argmax.

Run from the repository root: python3 scripts/gen_infer_fixtures.py
"""

import os
import random
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "fixtures")
OUT = os.path.join(FIX, "infer")

GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q6_K = 14

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL = 0, 1, 2, 3, 4, 5, 6, 7
T_STR, T_ARR, T_U64, T_I64, T_F64 = 8, 9, 10, 11, 12


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def read_val(f, t):
    if t == T_U8:
        return struct.unpack("<B", f.read(1))[0]
    if t == T_I8:
        return struct.unpack("<b", f.read(1))[0]
    if t == T_U16:
        return struct.unpack("<H", f.read(2))[0]
    if t == T_I16:
        return struct.unpack("<h", f.read(2))[0]
    if t == T_U32:
        return struct.unpack("<I", f.read(4))[0]
    if t == T_I32:
        return struct.unpack("<i", f.read(4))[0]
    if t == T_F32:
        return struct.unpack("<f", f.read(4))[0]
    if t == T_BOOL:
        return struct.unpack("<?", f.read(1))[0]
    if t == T_STR:
        return read_str(f)
    if t == T_ARR:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        return [read_val(f, et) for _ in range(n)]
    if t == T_U64:
        return struct.unpack("<Q", f.read(8))[0]
    if t == T_I64:
        return struct.unpack("<q", f.read(8))[0]
    if t == T_F64:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError("unknown GGUF type %d" % t)


def read_kvs(path):
    out = []
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", path
        version = struct.unpack("<I", f.read(4))[0]
        assert version == 3, (path, version)
        nt = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]
        for _ in range(nkv):
            k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            if t == T_ARR:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                v = [read_val(f, et) for _ in range(n)]
                out.append((k, t, v, et))
            else:
                v = read_val(f, t)
                out.append((k, t, v, None))
    return out


def write_str(buf, s):
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b


def write_val(buf, t, v, et=None):
    if t == T_U8:
        buf += struct.pack("<B", v)
    elif t == T_I8:
        buf += struct.pack("<b", v)
    elif t == T_U16:
        buf += struct.pack("<H", v)
    elif t == T_I16:
        buf += struct.pack("<h", v)
    elif t == T_U32:
        buf += struct.pack("<I", v)
    elif t == T_I32:
        buf += struct.pack("<i", v)
    elif t == T_F32:
        buf += struct.pack("<f", v)
    elif t == T_BOOL:
        buf += struct.pack("<?", bool(v))
    elif t == T_STR:
        write_str(buf, v)
    elif t == T_ARR:
        buf += struct.pack("<I", et)
        buf += struct.pack("<Q", len(v))
        for x in v:
            write_val(buf, et, x)
    elif t == T_U64:
        buf += struct.pack("<Q", v)
    elif t == T_I64:
        buf += struct.pack("<q", v)
    elif t == T_F64:
        buf += struct.pack("<d", v)
    else:
        raise ValueError(t)


def write_gguf(path, kvs, tensors, alignment=32):
    """kvs: list of (key, type, value, elem_type_or_None); tensors: list of
    (name, dims, ggml_type, data_bytes)."""
    head = bytearray()
    head += b"GGUF"
    head += struct.pack("<I", 3)
    head += struct.pack("<Q", len(tensors))
    head += struct.pack("<Q", len(kvs))
    for k, t, v, et in kvs:
        write_str(head, k)
        head += struct.pack("<I", t)
        write_val(head, t, v, et)
    data = bytearray()
    infos = bytearray()
    for name, dims, tt, raw in tensors:
        while len(data) % alignment != 0:
            data += b"\x00"
        off = len(data)
        write_str(infos, name)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", tt)
        infos += struct.pack("<Q", off)
        data += raw
    header = bytearray(head)
    header += infos
    while len(header) % alignment != 0:
        header += b"\x00"
    with open(path, "wb") as f:
        f.write(header)
        f.write(data)


def f32_bytes(vals):
    return struct.pack("<%df" % len(vals), *vals)


def f16_bytes(vals):
    return struct.pack("<%de" % len(vals), *vals)


def q8_0_bytes(vals):
    assert len(vals) % 32 == 0
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i : i + 32]
        amax = max(abs(v) for v in blk)
        d = amax / 127.0 if amax > 0.0 else 1.0
        d16 = struct.unpack("<e", struct.pack("<e", d))[0]
        qs = [max(-127, min(127, int(round(v / d16)))) for v in blk]
        out += struct.pack("<e", d16)
        out += struct.pack("<32b", *qs)
    return bytes(out)


def q4k_bytes(rng, rows, cols, d=0.001):
    assert cols % 256 == 0
    nb = cols // 256
    out = bytearray()
    for _ in range(rows * nb):
        blk = bytearray(144)
        struct.pack_into("<e", blk, 0, d)
        struct.pack_into("<e", blk, 2, 0.0)
        blk[4:8] = bytes([1, 1, 1, 1])
        blk[8:12] = bytes([0, 0, 0, 0])
        blk[12:16] = bytes([1, 1, 1, 1])
        blk[16:144] = bytes(rng.randrange(256) for _ in range(128))
        out += blk
    return bytes(out)


def q6k_bytes(rng, rows, cols, d=0.001, huge_row0=False, positive=False):
    assert cols % 256 == 0
    nb = cols // 256
    out = bytearray()
    for r in range(rows):
        for _ in range(nb):
            blk = bytearray(210)
            if huge_row0 and r == 0:
                blk[0:128] = b"\xff" * 128
                blk[128:192] = b"\xff" * 64
                blk[192:208] = bytes([1] * 16)
                struct.pack_into("<e", blk, 208, 50.0)
            elif huge_row0:
                blk[192:208] = bytes([0] * 16)
                struct.pack_into("<e", blk, 208, 0.0)
            elif positive:
                blk[0:128] = b"\xff" * 128
                blk[128:192] = b"\xff" * 64
                blk[192:208] = bytes([1] * 16)
                struct.pack_into("<e", blk, 208, d)
            else:
                blk[0:128] = bytes(rng.randrange(256) for _ in range(128))
                blk[128:192] = bytes(rng.randrange(256) for _ in range(64))
                blk[192:208] = bytes([1] * 16)
                struct.pack_into("<e", blk, 208, d)
            out += blk
    return bytes(out)


def tokenizer_kvs(src, overrides=None):
    kvs = []
    for k, t, v, et in read_kvs(src):
        if not k.startswith("tokenizer.ggml."):
            continue
        if overrides and k in overrides:
            v = overrides[k]
        kvs.append((k, t, v, et))
    return kvs


def kv_u32(k, v):
    return (k, T_U32, v, None)


def kv_f32(k, v):
    return (k, T_F32, v, None)


def kv_bool(k, v):
    return (k, T_BOOL, v, None)


def kv_str(k, v):
    return (k, T_STR, v, None)


def gen_gemma():
    rng = random.Random(101)
    embd, ffn, vocab, ctx = 64, 64, 268, 64
    kvs = [
        kv_str("general.architecture", "gemma-embedding"),
        kv_str("general.name", "Tiny Metal EmbeddingGemma"),
        kv_u32("general.alignment", 32),
        kv_u32("gemma-embedding.block_count", 1),
        kv_u32("gemma-embedding.context_length", ctx),
        kv_u32("gemma-embedding.embedding_length", embd),
        kv_u32("gemma-embedding.feed_forward_length", ffn),
        kv_u32("gemma-embedding.attention.head_count", 1),
        kv_u32("gemma-embedding.attention.head_count_kv", 1),
        kv_u32("gemma-embedding.attention.key_length", 64),
        kv_u32("gemma-embedding.attention.value_length", 64),
        kv_f32("gemma-embedding.rope.freq_base", 10000.0),
        kv_f32("gemma-embedding.rope.freq_base_swa", 1000.0),
        kv_f32("gemma-embedding.attention.layer_norm_rms_epsilon", 1e-6),
        kv_u32("gemma-embedding.attention.sliding_window", 8),
        kv_u32("gemma-embedding.dense_2_feat_in", embd),
        kv_u32("gemma-embedding.dense_2_feat_out", embd),
        kv_u32("gemma-embedding.dense_3_feat_in", embd),
        kv_u32("gemma-embedding.dense_3_feat_out", embd),
        kv_u32("gemma-embedding.pooling_type", 1),
        kv_bool("gemma-embedding.attention.causal", False),
    ]
    kvs += tokenizer_kvs(os.path.join(FIX, "embed", "tiny_embed.gguf"))

    def q8(rows, cols):
        return q8_0_bytes([rng.uniform(-0.4, 0.4) for _ in range(rows * cols)])

    def norm(n):
        return f32_bytes([1.0 + rng.uniform(-0.05, 0.05) for _ in range(n)])

    tensors = [
        ("token_embd.weight", [embd, vocab], GGML_Q8_0, q8(vocab, embd)),
        ("output_norm.weight", [embd], GGML_F32, norm(embd)),
        ("dense_2.weight", [embd, embd], GGML_Q8_0, q8(embd, embd)),
        ("dense_3.weight", [embd, embd], GGML_Q8_0, q8(embd, embd)),
        ("blk.0.attn_norm.weight", [embd], GGML_F32, norm(embd)),
        ("blk.0.attn_q.weight", [embd, embd], GGML_Q8_0, q8(embd, embd)),
        ("blk.0.attn_k.weight", [embd, embd], GGML_Q8_0, q8(embd, embd)),
        ("blk.0.attn_v.weight", [embd, embd], GGML_Q8_0, q8(embd, embd)),
        ("blk.0.attn_output.weight", [embd, embd], GGML_Q8_0, q8(embd, embd)),
        ("blk.0.attn_q_norm.weight", [64], GGML_F32, norm(64)),
        ("blk.0.attn_k_norm.weight", [64], GGML_F32, norm(64)),
        ("blk.0.post_attention_norm.weight", [embd], GGML_F32, norm(embd)),
        ("blk.0.ffn_norm.weight", [embd], GGML_F32, norm(embd)),
        ("blk.0.ffn_gate.weight", [embd, ffn], GGML_Q8_0, q8(ffn, embd)),
        ("blk.0.ffn_up.weight", [embd, ffn], GGML_Q8_0, q8(ffn, embd)),
        ("blk.0.ffn_down.weight", [ffn, embd], GGML_Q8_0, q8(embd, ffn)),
        ("blk.0.post_ffw_norm.weight", [embd], GGML_F32, norm(embd)),
    ]
    write_gguf(os.path.join(OUT, "tiny_gemma_metal.gguf"), kvs, tensors)


def gen_bert(name, ctx, pos_rows, weight_kind):
    rng = random.Random(202 if weight_kind == GGML_F32 else 203)
    embd, ffn, vocab = 64, 64, 105
    kvs = [
        kv_str("general.architecture", "bert"),
        kv_str("general.name", "tiny-bert-metal-" + ("f32" if weight_kind == GGML_F32 else "f16")),
        kv_u32("general.file_type", 0 if weight_kind == GGML_F32 else 1),
        kv_u32("bert.block_count", 1),
        kv_u32("bert.context_length", ctx),
        kv_u32("bert.embedding_length", embd),
        kv_u32("bert.feed_forward_length", ffn),
        kv_u32("bert.attention.head_count", 1),
        kv_f32("bert.attention.layer_norm_epsilon", 1e-5),
        kv_bool("bert.attention.causal", False),
    ]
    kvs += tokenizer_kvs(os.path.join(FIX, "rerank", "tiny_bert.gguf"))

    def mat(rows, cols):
        vals = [rng.uniform(-0.3, 0.3) for _ in range(rows * cols)]
        if weight_kind == GGML_F16:
            return f16_bytes(vals)
        return f32_bytes(vals)

    def vec(n, scale=0.1, base=0.0):
        return f32_bytes([base + rng.uniform(-scale, scale) for _ in range(n)])

    def norm(n):
        return vec(n, 0.05, 1.0)

    tensors = [
        ("token_embd.weight", [embd, vocab], weight_kind, mat(vocab, embd)),
        ("position_embd.weight", [embd, pos_rows], GGML_F32, f32_bytes([rng.uniform(-0.3, 0.3) for _ in range(pos_rows * embd)])),
        ("token_types.weight", [embd], GGML_F32, vec(embd)),
        ("token_embd_norm.weight", [embd], GGML_F32, norm(embd)),
        ("token_embd_norm.bias", [embd], GGML_F32, vec(embd)),
        ("cls.weight", [embd, embd], weight_kind, mat(embd, embd)),
        ("cls.bias", [embd], GGML_F32, vec(embd)),
        ("cls.output.weight", [embd, 1], GGML_F32, vec(embd)),
        ("cls.output.bias", [1], GGML_F32, f32_bytes([0.1])),
        ("blk.0.attn_q.weight", [embd, embd], weight_kind, mat(embd, embd)),
        ("blk.0.attn_q.bias", [embd], GGML_F32, vec(embd)),
        ("blk.0.attn_k.weight", [embd, embd], weight_kind, mat(embd, embd)),
        ("blk.0.attn_k.bias", [embd], GGML_F32, vec(embd)),
        ("blk.0.attn_v.weight", [embd, embd], weight_kind, mat(embd, embd)),
        ("blk.0.attn_v.bias", [embd], GGML_F32, vec(embd)),
        ("blk.0.attn_output.weight", [embd, embd], weight_kind, mat(embd, embd)),
        ("blk.0.attn_output.bias", [embd], GGML_F32, vec(embd)),
        ("blk.0.attn_output_norm.weight", [embd], GGML_F32, norm(embd)),
        ("blk.0.attn_output_norm.bias", [embd], GGML_F32, vec(embd)),
        ("blk.0.ffn_up.weight", [embd, ffn], weight_kind, mat(ffn, embd)),
        ("blk.0.ffn_up.bias", [ffn], GGML_F32, vec(ffn)),
        ("blk.0.ffn_down.weight", [ffn, embd], weight_kind, mat(embd, ffn)),
        ("blk.0.ffn_down.bias", [embd], GGML_F32, vec(embd)),
        ("blk.0.layer_output_norm.weight", [embd], GGML_F32, norm(embd)),
        ("blk.0.layer_output_norm.bias", [embd], GGML_F32, vec(embd)),
    ]
    write_gguf(os.path.join(OUT, name), kvs, tensors)


def gen_qwen3():
    rng = random.Random(303)
    embd, ffn, vocab, ctx = 512, 2304, 320, 4096
    kvs = [
        kv_str("general.architecture", "qwen3"),
        kv_str("general.name", "Tiny Metal Qwen3"),
        kv_u32("qwen3.block_count", 1),
        kv_u32("qwen3.context_length", ctx),
        kv_u32("qwen3.embedding_length", embd),
        kv_u32("qwen3.feed_forward_length", ffn),
        kv_u32("qwen3.attention.head_count", 4),
        kv_u32("qwen3.attention.head_count_kv", 2),
        kv_u32("qwen3.attention.key_length", 128),
        kv_u32("qwen3.attention.value_length", 128),
        kv_f32("qwen3.rope.freq_base", 1000000.0),
        kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6),
    ]
    tok = tokenizer_kvs(os.path.join(FIX, "generate", "tiny_qwen3.gguf"))
    fixed = []
    for k, t, v, et in tok:
        if k == "tokenizer.ggml.tokens":
            v = list(v)
            v[0] = "<|im_end|>"
        elif k == "tokenizer.ggml.token_type":
            v = list(v)
            v[0] = 3
        elif k == "tokenizer.ggml.eos_token_id":
            v = 0
        fixed.append((k, t, v, et))
    kvs += fixed

    def norm(n):
        return f32_bytes([1.0 + rng.uniform(-0.05, 0.05) for _ in range(n)])

    # Token rows 1..8 have distinct directions so their logits differ by more
    # than 10%; row 0 and the rest are uniform positive so the huge positive
    # output row 0 is the strict argmax. Layer weights are zero so the final
    # hidden state is exactly the token embedding (after output_norm).
    emb_vals = []
    for r in range(vocab):
        if 1 <= r <= 8:
            for c in range(embd):
                emb_vals.append(1.0 if c < r * 32 else 0.01)
        else:
            for _ in range(embd):
                emb_vals.append(0.3)
    tensors = [
        ("token_embd.weight", [embd, vocab], GGML_Q8_0, q8_0_bytes(emb_vals)),
        ("output_norm.weight", [embd], GGML_F32, norm(embd)),
        ("output.weight", [embd, vocab], GGML_Q6_K, q6k_bytes(rng, vocab, embd, huge_row0=True)),
        ("blk.0.attn_norm.weight", [embd], GGML_F32, norm(embd)),
        ("blk.0.attn_q.weight", [embd, 512], GGML_Q4_K, q4k_bytes(rng, 512, embd, d=0.0)),
        ("blk.0.attn_k.weight", [embd, 256], GGML_Q4_K, q4k_bytes(rng, 256, embd, d=0.0)),
        ("blk.0.attn_v.weight", [embd, 256], GGML_Q4_K, q4k_bytes(rng, 256, embd, d=0.0)),
        ("blk.0.attn_output.weight", [512, embd], GGML_Q4_K, q4k_bytes(rng, embd, 512, d=0.0)),
        ("blk.0.attn_q_norm.weight", [128], GGML_F32, norm(128)),
        ("blk.0.attn_k_norm.weight", [128], GGML_F32, norm(128)),
        ("blk.0.ffn_norm.weight", [embd], GGML_F32, norm(embd)),
        ("blk.0.ffn_gate.weight", [embd, ffn], GGML_Q4_K, q4k_bytes(rng, ffn, embd, d=0.0)),
        ("blk.0.ffn_up.weight", [embd, ffn], GGML_Q4_K, q4k_bytes(rng, ffn, embd, d=0.0)),
        ("blk.0.ffn_down.weight", [ffn, embd], GGML_Q6_K, q6k_bytes(rng, embd, ffn, d=0.0)),
    ]
    write_gguf(os.path.join(OUT, "tiny_qwen3_metal.gguf"), kvs, tensors)


def main():
    os.makedirs(OUT, exist_ok=True)
    gen_gemma()
    gen_bert("tiny_bert_metal.gguf", 8192, 1300, GGML_F32)
    gen_bert("tiny_bert_f16_metal.gguf", 64, 64, GGML_F16)
    gen_qwen3()
    for name in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, name)
        print("%s %d bytes" % (name, os.path.getsize(p)))


if __name__ == "__main__":
    main()
