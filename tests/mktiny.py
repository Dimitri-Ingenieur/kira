#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes a small random deepseek41 model as two GGUFs with the same weights:
  <out>/tiny-q-0000x-of-0000y.gguf   mixed quant types (IQ2_XXS/XS/S, IQ3_XXS/S, MXFP4, Q6_K, Q8_0, BF16, Q5_K)
  <out>/tiny-f32.gguf                the same values as F32, so a reference engine computes without quantised activations
Needs: pip install gguf numpy
"""
import argparse, os, sys
import numpy as np
import gguf
from gguf import GGUFValueType as VT, GGMLQuantizationType as QT
from gguf.quants import dequantize

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--layers", type=int, default=12)
ap.add_argument("--experts", type=int, default=16)
ap.add_argument("--text", nargs="*", default=[], help="text files the toy BPE vocabulary is learned from")
ap.add_argument("--merges", type=int, default=1200)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(a.seed)

# ---------------------------------------------------------------- geometry (same structure as the real model, small)
D, NFF, NEXP, NUSED = 768, 512, a.experts, 3
NH, HD, ROT = 8, 256, 64
QL, OL, OG = 256, 128, 4
IH, IHD, ITOPK = 24, 128, 40
CANDK, CANDB = 16, 4
HC, WIN = 4, 32
NL = a.layers
RATIO = [0, 0, 2, 2, 2, 2] + [1] * (NL - 6)
KVSRC, IDXSRC, CANDSRC = [2, 4, 6], [2, 4, 6, 8, 10], 6
EL, NGRAM, EH, EDIM = [1, 5], 4, 2, 256
ORIG = 64


# ---------------------------------------------------------------- toy BPE vocabulary with the byte alphabet of GPT-2
def byte_alphabet():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def train_bpe(texts, n_merges):
    import re
    from collections import Counter
    al = byte_alphabet()
    words = Counter()
    for t in texts:
        for w in re.findall(r" ?[^\W\d_]+|\d{1,3}| ?[^\w\s]+[\r\n]*|\s+", t):
            words[tuple(al[b] for b in w.encode())] += 1
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, c in words.items():
            for p in zip(w, w[1:]):
                pairs[p] += c
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        merges.append(best)
        new = Counter()
        for w, c in words.items():
            o, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                    o.append(w[i] + w[i + 1])
                    i += 2
                else:
                    o.append(w[i])
                    i += 1
            new[tuple(o)] += c
        words = new
    return al, merges


texts = [open(f, encoding="utf-8", errors="ignore").read()[:60000] for f in a.text] or [
    "The quick brown fox jumps over the lazy dog. Der schnelle braune Fuchs springt über den faulen Hund. "
    "Быстрая коричневая лиса прыгает через ленивую собаку. 快速的棕色狐狸跳过懒狗。 for (int i = 0; i < 100; i++) { sum += i; } " * 4]
al, merges = train_bpe(texts, a.merges)
tokens = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>"]
types = [3, 3, 3]
for b in range(256):
    tokens.append(al[b]); types.append(1)
seen = set(tokens)
mlist = []
for x, y in merges:
    if x + y not in seen:
        seen.add(x + y); tokens.append(x + y); types.append(1)
    mlist.append(x + " " + y)
for s in ("<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "｜DSML｜"):
    tokens.append(s); types.append(3)
for s in ("<think>", "</think>"):
    tokens.append(s); types.append(4)
while len(tokens) % 64:
    tokens.append("<｜place▁holder▁no▁%d｜>" % len(tokens)); types.append(3)
NV = len(tokens)


# ---------------------------------------------------------------- random weights in each block format
def f16(x):
    return np.asarray(x, dtype=np.float16).view(np.uint8).reshape(*np.shape(x), 2)


def quant(shape, t, rms):
    """random valid blocks of type t whose values have about the given rms; returns (raw bytes, exact f32 values)"""
    rows, cols = int(np.prod(shape[:-1])), shape[-1]
    if t == QT.F32:
        v = (rng.standard_normal((rows, cols)) * rms).astype(np.float32)
        return v.reshape(shape), v.reshape(shape)
    if t in (QT.BF16, QT.F16):
        v = (rng.standard_normal((rows, cols)) * rms).astype(np.float32)
        if t == QT.BF16:
            raw = (v.view(np.uint32) >> 16).astype(np.uint16)
            val = (raw.astype(np.uint32) << 16).view(np.float32)
        else:
            raw = v.astype(np.float16).view(np.uint16)
            val = raw.view(np.float16).astype(np.float32)
        return raw.view(np.uint8).reshape(*shape[:-1], cols * 2), val.reshape(shape)
    bl, bs = gguf.GGML_QUANT_SIZES[t]
    assert cols % bl == 0, (shape, t)
    nb = cols // bl
    raw = rng.integers(0, 256, (rows * nb, bs), dtype=np.uint8)
    spread = rng.uniform(0.6, 1.4, rows * nb)
    if t == QT.MXFP4:
        e = 128 + np.round(np.log2(rms / 6.0)).astype(int)
        raw[:, 0] = np.clip(e + rng.integers(-1, 2, rows * nb), 3, 246)
    elif t == QT.Q8_0:
        raw[:, 2:] = rng.integers(-127, 128, (rows * nb, 32), dtype=np.int16).astype(np.int8).view(np.uint8)
        raw[:, :2] = f16(spread * rms / 73.0)
    elif t == QT.Q6_K:
        raw[:, 192:208] = rng.integers(-60, 61, (rows * nb, 16), dtype=np.int16).astype(np.int8).view(np.uint8)
        raw[:, 208:210] = f16(spread * rms / (18.5 * 35))
    elif t in (QT.Q5_K, QT.Q4_K):
        raw[:, 0:2] = f16(spread * rms / 500)
        raw[:, 2:4] = f16(spread * rms / 40)
    else:
        lvl = {QT.IQ2_XXS: 28 * 9.2 * .25, QT.IQ2_XS: 28 * 9.2 * .25, QT.IQ2_S: 28 * 9.2 * .25,
               QT.IQ3_XXS: 37 * 9.2 * .5, QT.IQ3_S: 9.2 * 18}[t]
        raw[:, :2] = f16(spread * rms / lvl)
    raw = raw.reshape(*shape[:-1], nb * bs)
    val = dequantize(raw, t).astype(np.float32).reshape(shape)
    return raw, val


Q, F = {}, {}


def put(name, shape, t, rms):
    raw, val = quant(shape, t, rms)
    Q[name] = (raw, t)
    F[name] = val


dense = [QT.Q6_K, QT.Q8_0, QT.Q6_K, QT.BF16]
exps = [QT.IQ2_XXS, QT.IQ2_XS, QT.IQ2_S, QT.IQ3_XXS, QT.IQ3_S, QT.MXFP4]
put("token_embd.weight", (NV, D), QT.Q8_0, 1.0)
put("output_norm.weight", (D,), QT.F32, 1.0)
put("output.weight", (NV, D), QT.Q6_K, D ** -0.5)


def is_prime(n):
    return n > 1 and all(n % d for d in range(2, int(n ** .5) + 1))


primes, cur = [], 200
for _ in range(len(EL) * (NGRAM - 1) * EH):
    cur += 1
    while not is_prime(cur):
        cur += 1
    primes.append(cur)
offs = [sum(primes[:i]) for i in range(len(primes))]
put("per_layer_token_embd.weight", (sum(primes), EDIM), QT.Q5_K, 0.5)

for il in range(NL):
    p = "blk.%d." % il
    dt, xt = dense[il % 4], exps[il % 6]
    xd = exps[(il + (il >= 6)) % 6]          # upper layers: another type for down than for gate/up
    xu = exps[(il + 2) % 6] if il == 7 else xt   # one layer with three different expert types
    put(p + "attn_norm.weight", (D,), QT.F32, 1.0)
    put(p + "attn_sinks.weight", (NH,), QT.F32, 1.0)
    put(p + "attn_q_a.weight", (QL, D), dt, D ** -0.5)
    put(p + "attn_q_a_norm.weight", (QL,), QT.F32, 1.0)
    put(p + "attn_q_b.weight", (NH * HD, QL), dt, 2.5 * QL ** -0.5)
    put(p + "attn_kv.weight", (HD, D), dt, D ** -0.5)
    put(p + "attn_kv_a_norm.weight", (HD,), QT.F32, 1.0)
    put(p + "attn_output_a.weight", (OG * OL, NH * HD // OG), dt, (NH * HD // OG) ** -0.5)
    put(p + "attn_output_b.weight", (D, OG * OL), QT.Q8_0 if il % 3 == 0 else dt, (OG * OL) ** -0.5)
    for s in ("attn", "ffn"):
        put(p + "hc_%s_fn.weight" % s, (24, HC * D), QT.BF16 if il % 2 else QT.F32, 0.5 * (HC * D) ** -0.5)
        put(p + "hc_%s_base.weight" % s, (24,), QT.F32, 1.0)
        put(p + "hc_%s_scale.weight" % s, (3,), QT.F32, 1.0)
    if il in KVSRC:
        put(p + "attn_compressor_kv.weight", (HD, D), dt, D ** -0.5)
        put(p + "attn_compressor_norm.weight", (HD,), QT.F32, 1.0)
        if RATIO[il] > 1:
            put(p + "attn_compressor_gate.weight", (HD, D), dt, D ** -0.5)
        put(p + "indexer.attn_k.weight", (IHD, HD), QT.BF16 if il == 4 else QT.F32, HD ** -0.5)
        put(p + "indexer.k_norm.weight", (IHD,), QT.F32, 1.0)
    if il in IDXSRC:
        put(p + "indexer.attn_q_b.weight", (IH * IHD, QL), dt, QL ** -0.5)
        put(p + "indexer.proj.weight", (IH, D), dt if il != 8 else QT.BF16, 3 * D ** -0.5)
    if il in EL:
        put(p + "engram_kv.weight", (D * (HC + 1), EH * (NGRAM - 1) * EDIM), dt, (EH * (NGRAM - 1) * EDIM) ** -0.5)
        put(p + "engram_gate.weight", (HC, D), QT.F32, 1.0)
    put(p + "ffn_gate_inp.weight", (NEXP, D), QT.F32, D ** -0.5)
    put(p + "exp_probs_b.bias", (NEXP,), QT.F32, 0.1)
    put(p + "ffn_norm.weight", (D,), QT.F32, 1.0)
    put(p + "ffn_gate_exps.weight", (NEXP, NFF, D), xt, 2 * D ** -0.5)
    put(p + "ffn_up_exps.weight", (NEXP, NFF, D), xu, 2 * D ** -0.5)
    put(p + "ffn_down_exps.weight", (NEXP, D, NFF), xd, NFF ** -0.5)
    put(p + "ffn_gate_shexp.weight", (NFF, D), dt, 2 * D ** -0.5)
    put(p + "ffn_up_shexp.weight", (NFF, D), dt, 2 * D ** -0.5)
    put(p + "ffn_down_shexp.weight", (D, NFF), QT.Q6_K, NFF ** -0.5)


# ---------------------------------------------------------------- metadata
def meta(w):
    A = "deepseek41."
    w.add_uint32(A + "block_count", NL); w.add_uint32(A + "context_length", 1 << 20)
    w.add_uint32(A + "embedding_length", D); w.add_uint32(A + "feed_forward_length", NFF)
    w.add_uint32(A + "attention.head_count", NH); w.add_uint32(A + "attention.head_count_kv", 1)
    w.add_uint32(A + "attention.key_length", HD); w.add_uint32(A + "attention.value_length", HD)
    w.add_float32(A + "attention.layer_norm_rms_epsilon", 1e-20)
    w.add_uint32(A + "attention.q_lora_rank", QL); w.add_uint32(A + "attention.sliding_window", WIN)
    w.add_uint32(A + "expert_count", NEXP); w.add_uint32(A + "expert_used_count", NUSED)
    w.add_uint32(A + "expert_feed_forward_length", NFF); w.add_uint32(A + "expert_shared_count", 1)
    w.add_float32(A + "expert_weights_scale", 1.5); w.add_bool(A + "expert_weights_norm", True)
    w.add_uint32(A + "expert_gating_func", int(gguf.ExpertGatingFuncType.SQRTSOFTPLUS)
                 if hasattr(gguf.ExpertGatingFuncType, "SQRTSOFTPLUS") else 4)
    w.add_array(A + "swiglu_clamp_exp", [10.0] * NL); w.add_array(A + "swiglu_clamp_shexp", [10.0] * NL)
    w.add_uint32(A + "attention.indexer.head_count", IH); w.add_uint32(A + "attention.indexer.key_length", IHD)
    w.add_uint32(A + "attention.indexer.top_k", ITOPK)
    w.add_uint32(A + "attention.output_group_count", OG); w.add_uint32(A + "attention.output_lora_rank", OL)
    w.add_array(A + "attention.compress_ratios", RATIO + [0])
    w.add_float32(A + "attention.compress_rope_freq_base", 160000.0)
    w.add_uint32(A + "hyper_connection.count", HC); w.add_uint32(A + "hyper_connection.sinkhorn_iterations", 20)
    w.add_float32(A + "hyper_connection.epsilon", 1e-6); w.add_uint32(A + "hash_layer_count", 0)
    u32 = lambda k, v: w.add_key_value(A + k, list(v), VT.ARRAY, VT.UINT32)
    u64 = lambda k, v: w.add_key_value(A + k, [int(x) for x in v], VT.ARRAY, VT.UINT64)
    u32("attention.kv_source_layers", KVSRC); u32("attention.indexer.source_layers", IDXSRC)
    w.add_int32(A + "attention.indexer.candidate_source_layer", CANDSRC)
    w.add_uint32(A + "attention.indexer.candidate_top_k_blocks", CANDK)
    w.add_uint32(A + "attention.indexer.candidate_block_size", CANDB)
    w.add_uint32(A + "rope.dimension_count", ROT); w.add_float32(A + "rope.freq_base", 10000.0)
    w.add_string(A + "rope.scaling.type", "yarn"); w.add_float32(A + "rope.scaling.factor", 16.0)
    w.add_uint32(A + "rope.scaling.original_context_length", ORIG)
    w.add_float32(A + "rope.scaling.yarn_beta_fast", 32.0); w.add_float32(A + "rope.scaling.yarn_beta_slow", 1.0)
    u32("ple.layers", EL); w.add_uint32(A + "ple.ngram_size", NGRAM); w.add_uint32(A + "ple.heads_per_ngram", EH)
    w.add_uint32(A + "embedding_length_per_layer_input", EDIM)
    r2 = np.random.default_rng(7)
    u64("ple.layer_multipliers", [int(x) * 2 + 1 for x in r2.integers(0, 1 << 44, len(EL) * NGRAM)])
    u64("ple.head_offsets", offs); u64("ple.head_vocab_sizes", primes)
    w.add_uint32(A + "engram.pad_token_id", 2)
    w.add_key_value(A + "engram.token_map", [int(x) for x in r2.integers(0, NV * 3 // 4, NV)], VT.ARRAY, VT.INT32)
    w.add_string("tokenizer.ggml.model", "gpt2"); w.add_string("tokenizer.ggml.pre", "deepseek-v3")
    w.add_array("tokenizer.ggml.tokens", tokens); w.add_array("tokenizer.ggml.token_type", types)
    w.add_array("tokenizer.ggml.merges", mlist)
    w.add_uint32("tokenizer.ggml.bos_token_id", 0); w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    w.add_uint32("tokenizer.ggml.padding_token_id", 2); w.add_bool("tokenizer.ggml.add_bos_token", True)


for f in os.listdir(a.out):
    if f.startswith("tiny-") and f.endswith(".gguf"):
        os.remove(os.path.join(a.out, f))
w = gguf.GGUFWriter(os.path.join(a.out, "tiny-q.gguf"), "deepseek41", split_max_tensors=110)
meta(w)
for n, (raw, t) in Q.items():
    w.add_tensor(n, raw, raw_dtype=t)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
w = gguf.GGUFWriter(os.path.join(a.out, "tiny-f32.gguf"), "deepseek41")
meta(w)
for n, v in F.items():
    w.add_tensor(n, v)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("vocab", NV, "layers", NL)
for f in sorted(os.listdir(a.out)):
    print(f, os.path.getsize(os.path.join(a.out, f)))
