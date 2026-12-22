#!/usr/bin/env python3
"""Convert Mistral 5 / NemoChonk-Nano-95B-A7B safetensors (native MXFP4 + BF16) to AmpereXceed GGUF.

Outputs:
  1. <out_dir>/NemoChonk-Nano-95B-A7B-MXFP4-Q8_0.gguf      (main model, arch=mistral5)
  2. <out_dir>/NemoChonk-Nano-95B-A7B-MTP-MXFP4-Q8_0.gguf  (MTP sidecar, arch=mistral5_mtp)
  3. Copies mistral5-nano-cvec-uncensored.ncb & tekken.json if present.

Routed experts are repacked bit-for-bit from OCP MXFP4 into GGML MXFP4 (type 39) with zero loss.
Dense linear projections & embeddings/head are quantized to Q8_0 (type 8), router/tiny mats in BF16,
norms/biases/conv1d/wide_res/A_log in F32 (with ssm_a = -exp(A_log) per AmpereXceed GGUF convention).
"""

import argparse
import base64
import json
import mmap
import os
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# GGUF constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39


def align_up(offset: int, align: int = GGUF_ALIGN) -> int:
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_bytes(key: str, vtype: int, val) -> bytes:
    out = bytearray(pack_gguf_str(key))
    out += struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        out += struct.pack("<I", int(val))
    elif vtype == GGUF_TYPE_INT32:
        out += struct.pack("<i", int(val))
    elif vtype == GGUF_TYPE_FLOAT32:
        out += struct.pack("<f", float(val))
    elif vtype == GGUF_TYPE_BOOL:
        out += struct.pack("<?", bool(val))
    elif vtype == GGUF_TYPE_STRING:
        out += pack_gguf_str(str(val))
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, elems = val
        out += struct.pack("<IQ", elem_type, len(elems))
        if elem_type == GGUF_TYPE_UINT32:
            out += np.asarray(elems, dtype="<u4").tobytes()
        elif elem_type == GGUF_TYPE_INT32:
            out += np.asarray(elems, dtype="<i4").tobytes()
        elif elem_type == GGUF_TYPE_STRING:
            for s in elems:
                out += pack_gguf_str(s)
        else:
            raise ValueError(f"Unsupported array elem_type {elem_type}")
    else:
        raise ValueError(f"Unsupported kv type {vtype}")
    return bytes(out)


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def load_tekken_vocab(tekken_path: Path):
    with open(tekken_path, "r", encoding="utf-8") as f:
        root = json.load(f)
    cfg = root["config"]
    total = int(cfg["default_vocab_size"])
    n_special = int(cfg["default_num_special_tokens"])
    tokens = [f"<SPECIAL_{i}>" for i in range(total)]
    types = [5] * total  # kTokUnused = 5

    bos_id, eos_id, unk_id, pad_id = 1, 2, 0, -1
    for sp in root.get("special_tokens", []):
        rk = int(sp["rank"])
        if 0 <= rk < total:
            s = sp["token_str"]
            is_ctrl = bool(sp.get("is_control", True))
            tokens[rk] = s
            is_placeholder = s.startswith("<SPECIAL_") and s.endswith(">")
            types[rk] = 5 if is_placeholder else (3 if is_ctrl else 4)
            if s == "<s>":
                bos_id = rk
            elif s == "</s>":
                eos_id = rk
            elif s == "<unk>":
                unk_id = rk
            elif s == "<pad>":
                pad_id = rk

    b2u = bytes_to_unicode()
    for ent in root.get("vocab", []):
        rk = int(ent["rank"])
        idx = n_special + rk
        if 0 <= idx < total:
            raw = base64.b64decode(ent["token_bytes"])
            tokens[idx] = "".join(b2u[b] for b in raw)
            types[idx] = 1  # kTokNormal = 1

    return tokens, types, bos_id, eos_id, unk_id, pad_id


class SafeTensorsReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.files = {}
        self.mmaps = {}
        self.tensors = {}  # name -> (shard_name, dtype, shape, data_start, data_end)
        for sf in sorted(model_dir.glob("consolidated-*-of-*.safetensors")):
            f = open(sf, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hlen])
            base = 8 + hlen
            self.files[sf.name] = f
            self.mmaps[sf.name] = mm
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                off0, off1 = v["data_offsets"]
                self.tensors[k] = (sf.name, v["dtype"], v["shape"], base + off0, base + off1)

    def has(self, name: str) -> bool:
        return name in self.tensors

    def raw_view(self, name: str) -> memoryview:
        sn, _, _, o0, o1 = self.tensors[name]
        return memoryview(self.mmaps[sn])[o0:o1]

    def read_f32(self, name: str) -> np.ndarray:
        sn, dt, shape, o0, o1 = self.tensors[name]
        buf = memoryview(self.mmaps[sn])[o0:o1]
        if dt == "F32":
            return np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        if dt == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2")
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            return f32.reshape(shape)
        raise ValueError(f"Unexpected dtype {dt} for {name}")

    def read_bf16_raw(self, name: str) -> np.ndarray:
        sn, dt, shape, o0, o1 = self.tensors[name]
        buf = memoryview(self.mmaps[sn])[o0:o1]
        if dt == "BF16":
            return np.frombuffer(buf, dtype="<u2").reshape(shape)
        raise ValueError(f"Expected BF16 for {name}, got {dt}")

    def read_u8(self, name: str) -> np.ndarray:
        sn, dt, shape, o0, o1 = self.tensors[name]
        assert dt == "U8", f"Expected U8 for {name}, got {dt}"
        return np.frombuffer(memoryview(self.mmaps[sn])[o0:o1], dtype=np.uint8).reshape(shape)

    def close(self):
        for mm in self.mmaps.values():
            mm.close()
        for f in self.files.values():
            f.close()


def quantize_bf16_to_q8_0(u16: np.ndarray) -> bytes:
    """Quantize BF16 [M, K] (K % 32 == 0) to GGML Q8_0 (34 bytes per 32 elems) in row chunks."""
    rows, cols = u16.shape
    assert cols % 32 == 0
    n_blk_per_row = cols // 32
    out = np.empty((rows * n_blk_per_row, 34), dtype=np.uint8)
    chunk_rows = max(1, min(rows, 4096))
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        sub_u16 = u16[r0:r1]
        f32 = (sub_u16.astype(np.uint32) << 16).view(np.float32).reshape(-1, 32)
        amax = np.max(np.abs(f32), axis=1)
        d = (amax / 127.0).astype(np.float16)
        d_f32 = d.astype(np.float32)
        inv_d = np.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)[:, None]
        qs = np.clip(np.rint(f32 * inv_d), -127, 127).astype(np.int8)
        b0 = r0 * n_blk_per_row
        b1 = r1 * n_blk_per_row
        out[b0:b1, 0:2] = d.view(np.uint8).reshape(-1, 2)
        out[b0:b1, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def repack_mxfp4_expert(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    """Bit-exact repack from OCP MXFP4 (interleaved even/odd nibbles) to GGML MXFP4 (split low-16/high-16)."""
    rows, half_k = w_u8.shape
    n_blk = s_u8.shape[1]
    assert half_k == n_blk * 16
    w = w_u8.reshape(-1, 16)
    s = s_u8.reshape(-1)
    out = np.empty((w.shape[0], 17), dtype=np.uint8)
    out[:, 0] = s
    w_lo = w[:, 0:8]
    w_hi = w[:, 8:16]
    out[:, 1:17:2] = (w_lo & 0x0F) | ((w_hi & 0x0F) << 4)
    out[:, 2:17:2] = (w_lo >> 4) | (w_hi & 0xF0)
    return out


def ggml_nbytes(gtype: int, ne: list) -> int:
    numel = 1
    for d in ne:
        numel *= d
    if gtype == GGML_TYPE_F32:
        return numel * 4
    if gtype in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return numel * 2
    if gtype == GGML_TYPE_Q8_0:
        assert numel % 32 == 0
        return (numel // 32) * 34
    if gtype == GGML_TYPE_MXFP4:
        assert numel % 32 == 0
        return (numel // 32) * 17
    raise ValueError(f"Unknown ggml type {gtype}")


class TensorSpec:
    def __init__(self, name: str, ggml_dims: list, gtype: int, producer):
        self.name = name
        self.ggml_dims = ggml_dims  # GGML order: ne[0]=cols, ne[1]=rows, ne[2]=experts
        self.gtype = gtype
        self.nbytes = ggml_nbytes(gtype, ggml_dims)
        self.producer = producer  # callable(fp) -> writes exactly self.nbytes


def write_gguf(out_path: Path, kvs: list, specs: list):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(specs), len(kvs))
    for k, vt, val in kvs:
        header += pack_kv_bytes(k, vt, val)

    # Compute tensor offsets relative to start of data section
    cur_off = 0
    for sp in specs:
        cur_off = align_up(cur_off, GGUF_ALIGN)
        sp.offset = cur_off
        header += pack_gguf_str(sp.name)
        header += struct.pack("<I", len(sp.ggml_dims))
        for d in sp.ggml_dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", sp.gtype, sp.offset)
        cur_off += sp.nbytes

    data_start = align_up(len(header), GGUF_ALIGN)
    pad_hdr = data_start - len(header)
    if pad_hdr:
        header += b"\x00" * pad_hdr

    total_bytes = data_start + cur_off
    print(f"Writing {out_path.name}: {len(specs)} tensors, {total_bytes / (1024**3):.2f} GiB ...")
    t0 = time.time()
    written_data = 0
    with open(out_path, "wb", buffering=16 * 1024 * 1024) as fp:
        fp.write(header)
        pos = 0
        for i, sp in enumerate(specs):
            if sp.offset > pos:
                fp.write(b"\x00" * (sp.offset - pos))
                pos = sp.offset
            before = fp.tell()
            sp.producer(fp)
            after = fp.tell()
            assert (after - before) == sp.nbytes, f"{sp.name}: wrote {after-before}, expected {sp.nbytes}"
            pos += sp.nbytes
            written_data += sp.nbytes
            if sp.nbytes >= 100 * 1024 * 1024 or (i + 1) == len(specs):
                dt = time.time() - t0
                gb = written_data / (1024**3)
                print(f"  [{i+1:4d}/{len(specs)}] {sp.name:42s} {gb:6.2f} GiB ({gb/max(dt,1e-3):.2f} GiB/s)", flush=True)
    print(f"Finished {out_path.name} in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source safetensors directory")
    ap.add_argument("--out", required=True, help="Output directory for GGUF files")
    ap.add_argument("--threads", type=int, default=8, help="Worker threads for MXFP4 expert repacking")
    args = ap.parse_args()

    src_dir = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    params = json.load(open(src_dir / "params.json", "r", encoding="utf-8"))
    pat = params["hybrid_layer_pattern"]

    # Parse 40 blocks from hybrid_layer_pattern and map to safetensors layer indices
    blocks = []
    i = 0
    while i < len(pat):
        ch = pat[i]
        assert ch in ("M", "*"), f"Unexpected pattern char {ch} at {i}"
        mixer_idx = i
        is_dsa = (ch == "*")
        ffn_kind = "none"
        ffn_idx = -1
        if i + 1 < len(pat) and pat[i + 1] in ("-", "E"):
            ffn_kind = "dense" if pat[i + 1] == "-" else "moe"
            # In safetensors: dense FFN '-' is at mixer_idx + 1, MoE 'E' is inside mixer_idx!
            ffn_idx = (mixer_idx + 1) if ffn_kind == "dense" else mixer_idx
            i += 2
        else:
            i += 1
        blocks.append((mixer_idx, is_dsa, ffn_kind, ffn_idx))

    assert len(blocks) == 40, f"Expected 40 blocks, got {len(blocks)}"
    print(f"Parsed {len(blocks)} blocks: {sum(1 for b in blocks if b[1])} DSA, {sum(1 for b in blocks if not b[1])} GDP, "
          f"{sum(1 for b in blocks if b[2]=='moe')} MoE, {sum(1 for b in blocks if b[2]=='dense')} Dense, "
          f"{sum(1 for b in blocks if b[2]=='none')} Mixer-only")

    reader = SafeTensorsReader(src_dir)
    pool = ThreadPoolExecutor(max_workers=args.threads)

    def make_f32(dst_name: str, src_name: str):
        _, _, sh, _, _ = reader.tensors[src_name]
        ggml_dims = list(reversed(sh))
        return TensorSpec(dst_name, ggml_dims, GGML_TYPE_F32, lambda fp, s=src_name: fp.write(reader.read_f32(s).tobytes()))

    def make_bf16(dst_name: str, src_name: str):
        _, _, sh, _, _ = reader.tensors[src_name]
        ggml_dims = list(reversed(sh))
        return TensorSpec(dst_name, ggml_dims, GGML_TYPE_BF16, lambda fp, s=src_name: fp.write(reader.read_bf16_raw(s).tobytes()))

    def make_q8_0(dst_name: str, src_name: str):
        _, _, sh, _, _ = reader.tensors[src_name]
        ggml_dims = list(reversed(sh))
        return TensorSpec(dst_name, ggml_dims, GGML_TYPE_Q8_0,
                          lambda fp, s=src_name: fp.write(quantize_bf16_to_q8_0(reader.read_bf16_raw(s))))

    def make_mxfp4_exps(dst_name: str, layer_pfx: str, proj: str, rows: int, cols: int, n_exp: int = 512):
        def prod(fp):
            # Process in batches of 32 experts in parallel for high throughput & low RAM
            batch = 32
            for e0 in range(0, n_exp, batch):
                e1 = min(n_exp, e0 + batch)
                futs = []
                for e in range(e0, e1):
                    wn = f"{layer_pfx}experts.{e}.{proj}.weight"
                    sn = f"{layer_pfx}experts.{e}.{proj}.weight_scale"
                    futs.append(pool.submit(repack_mxfp4_expert, reader.read_u8(wn), reader.read_u8(sn)))
                for fut in futs:
                    fp.write(fut.result().tobytes())
        return TensorSpec(dst_name, [cols, rows, n_exp], GGML_TYPE_MXFP4, prod)

    def make_conv1d(dst_name: str, ml: int):
        def prod(fp):
            cq = reader.read_f32(f"layers.{ml}.attention.q_conv1d.weight")
            ck = reader.read_f32(f"layers.{ml}.attention.k_conv1d.weight")
            cv = reader.read_f32(f"layers.{ml}.attention.v_conv1d.weight")
            cat = np.concatenate([cq, ck, cv], axis=0).astype("<f4", copy=False)
            assert cat.shape == (16896, 4)
            fp.write(cat.tobytes())
        return TensorSpec(dst_name, [4, 16896], GGML_TYPE_F32, prod)

    def make_ssm_a(dst_name: str, ml: int):
        def prod(fp):
            a_log = reader.read_f32(f"layers.{ml}.attention.decay.A_log")
            ssm_a = (-np.exp(a_log)).astype("<f4")
            fp.write(ssm_a.tobytes())
        return TensorSpec(dst_name, [24], GGML_TYPE_F32, prod)

    # 1. Build Main Model GGUF
    mtp_filename = "NemoChonk-Nano-95B-A7B-MTP-MXFP4-Q8_0.gguf"
    main_filename = "NemoChonk-Nano-95B-A7B-MXFP4-Q8_0.gguf"

    print("Loading tekken.json ...")
    tokens, tok_types, bos_id, eos_id, unk_id, pad_id = load_tekken_vocab(src_dir / "tekken.json")

    head_count_kv = [1 if b[1] else 0 for b in blocks]
    ff_lengths = [12288 if b[2] == "dense" else 0 for b in blocks]
    exp_ff_lengths = [4096 if b[2] == "moe" else 0 for b in blocks]

    main_kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "mistral5"),
        ("general.name", GGUF_TYPE_STRING, "NemoChonk-Nano-95B-A7B-Uncensored"),
        ("mistral5.block_count", GGUF_TYPE_UINT32, 40),
        ("mistral5.embedding_length", GGUF_TYPE_UINT32, 3072),
        ("mistral5.context_length", GGUF_TYPE_UINT32, 1048576),
        ("mistral5.vocab_size", GGUF_TYPE_UINT32, 262144),
        ("mistral5.attention.head_count", GGUF_TYPE_UINT32, 16),
        ("mistral5.attention.head_count_kv", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, head_count_kv)),
        ("mistral5.attention.key_length", GGUF_TYPE_UINT32, 256),
        ("mistral5.attention.value_length", GGUF_TYPE_UINT32, 256),
        ("mistral5.feed_forward_length", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, ff_lengths)),
        ("mistral5.expert_feed_forward_length", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, exp_ff_lengths)),
        ("mistral5.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-5),
        ("mistral5.attention.layer_norm_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("mistral5.ssm.conv_kernel", GGUF_TYPE_UINT32, 4),
        ("mistral5.ssm.inner_size", GGUF_TYPE_UINT32, 1536),
        ("mistral5.ssm.state_size", GGUF_TYPE_UINT32, 128),
        ("mistral5.ssm.time_step_rank", GGUF_TYPE_UINT32, 24),
        ("mistral5.ssm.group_count", GGUF_TYPE_UINT32, 24),
        ("mistral5.gdp.householder_count", GGUF_TYPE_UINT32, 3),
        ("mistral5.ssm.decay_min", GGUF_TYPE_FLOAT32, 0.0),
        ("mistral5.wide_residual.stream_count", GGUF_TYPE_UINT32, 3),
        ("mistral5.wide_residual.max_forget", GGUF_TYPE_FLOAT32, 0.1),
        ("mistral5.activation.relu_sqr_clamp", GGUF_TYPE_FLOAT32, 16.0),
        ("mistral5.attention.indexer.head_count", GGUF_TYPE_UINT32, 4),
        ("mistral5.attention.indexer.key_length", GGUF_TYPE_UINT32, 128),
        ("mistral5.attention.indexer.top_k", GGUF_TYPE_UINT32, 2048),
        ("mistral5.expert_count", GGUF_TYPE_UINT32, 512),
        ("mistral5.expert_used_count", GGUF_TYPE_UINT32, 10),
        ("mistral5.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, 4096),
        ("mistral5.expert_weights_scale", GGUF_TYPE_FLOAT32, 3.16),
        ("mistral5.expert_weights_norm", GGUF_TYPE_BOOL, True),
        ("mistral5.expert_latent_length", GGUF_TYPE_UINT32, 768),
        ("mistral5.expert_bias_in_logits", GGUF_TYPE_BOOL, False),
        ("mistral5.mtp.depth", GGUF_TYPE_UINT32, 3),
        ("mistral5.mtp.file", GGUF_TYPE_STRING, mtp_filename),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
        ("tokenizer.ggml.pre", GGUF_TYPE_STRING, "tekken-num3"),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
        ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, tok_types)),
        ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, bos_id),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, eos_id),
        ("tokenizer.ggml.unknown_token_id", GGUF_TYPE_UINT32, unk_id),
    ]
    if pad_id >= 0:
        main_kvs.append(("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, pad_id))

    main_specs = [
        make_q8_0("token_embd.weight", "tok_embeddings.weight"),
        make_q8_0("output.weight", "output.weight"),
        make_f32("output_norm.weight", "norm.weight"),
        make_f32("wide_res_readout.weight", "wide_residual_readout.read_logit"),
    ]

    for b, (ml, is_dsa, ffn_kind, fl) in enumerate(blocks):
        p = f"blk.{b}."
        sp = f"layers.{ml}."
        main_specs.append(make_f32(p + "attn_norm.weight", sp + "attention_norm.weight"))
        main_specs.append(make_f32(p + "attn_wide_res_read.weight", sp + "attention_connection.reader.read_logit"))
        main_specs.append(make_f32(p + "attn_wide_res_write.weight", sp + "attention_connection.writer.write_logit"))
        main_specs.append(make_f32(p + "attn_wide_res_retention.weight", sp + "attention_connection.writer.discount.retention_logit"))

        if not is_dsa:
            main_specs.append(make_q8_0(p + "attn_q.weight", sp + "attention.wq.weight"))
            main_specs.append(make_q8_0(p + "attn_k.weight", sp + "attention.wk.weight"))
            main_specs.append(make_q8_0(p + "attn_v.weight", sp + "attention.wv.weight"))
            main_specs.append(make_q8_0(p + "attn_gate.weight", sp + "attention.wo_gate.weight"))
            main_specs.append(make_q8_0(p + "ssm_out.weight", sp + "attention.wo.weight"))
            main_specs.append(make_q8_0(p + "ssm_alpha.weight", sp + "attention.w_decay.weight"))
            main_specs.append(make_q8_0(p + "ssm_beta.weight", sp + "attention.w_beta.weight"))
            main_specs.append(make_conv1d(p + "ssm_conv1d.weight", ml))
            main_specs.append(make_ssm_a(p + "ssm_a", ml))
            main_specs.append(make_f32(p + "ssm_dt.bias", sp + "attention.decay.dt_bias"))
            main_specs.append(make_f32(p + "ssm_norm.weight", sp + "attention.o_norm.weight"))
        else:
            main_specs.append(make_q8_0(p + "attn_q.weight", sp + "attention.wq.weight"))
            main_specs.append(make_q8_0(p + "attn_k.weight", sp + "attention.wk.weight"))
            main_specs.append(make_q8_0(p + "attn_v.weight", sp + "attention.wv.weight"))
            main_specs.append(make_q8_0(p + "attn_output.weight", sp + "attention.wo.weight"))
            main_specs.append(make_q8_0(p + "indexer.attn_q_b.weight", sp + "attention.indexer.wq_b.weight"))
            main_specs.append(make_q8_0(p + "indexer.attn_k.weight", sp + "attention.indexer.wk.weight"))
            main_specs.append(make_bf16(p + "indexer.proj.weight", sp + "attention.indexer.weights_proj.weight"))
            main_specs.append(make_f32(p + "indexer.q_norm.weight", sp + "attention.indexer.q_input_norm.weight"))
            main_specs.append(make_f32(p + "indexer.q_norm.bias", sp + "attention.indexer.q_input_norm.bias"))
            main_specs.append(make_f32(p + "indexer.k_norm.weight", sp + "attention.indexer.k_norm.weight"))
            main_specs.append(make_f32(p + "indexer.k_norm.bias", sp + "attention.indexer.k_norm.bias"))

        if ffn_kind == "dense":
            fp_src = f"layers.{fl}."
            main_specs.append(make_f32(p + "ffn_norm.weight", fp_src + "ffn_norm.weight"))
            main_specs.append(make_f32(p + "ffn_wide_res_read.weight", fp_src + "ffn_connection.reader.read_logit"))
            main_specs.append(make_f32(p + "ffn_wide_res_write.weight", fp_src + "ffn_connection.writer.write_logit"))
            main_specs.append(make_f32(p + "ffn_wide_res_retention.weight", fp_src + "ffn_connection.writer.discount.retention_logit"))
            main_specs.append(make_q8_0(p + "ffn_up.weight", fp_src + "ffn.ffn.w1.weight"))
            main_specs.append(make_q8_0(p + "ffn_down.weight", fp_src + "ffn.ffn.w2.weight"))
        elif ffn_kind == "moe":
            main_specs.append(make_f32(p + "ffn_norm.weight", sp + "ffn_norm.weight"))
            main_specs.append(make_f32(p + "ffn_wide_res_read.weight", sp + "ffn_connection.reader.read_logit"))
            main_specs.append(make_f32(p + "ffn_wide_res_write.weight", sp + "ffn_connection.writer.write_logit"))
            main_specs.append(make_f32(p + "ffn_wide_res_retention.weight", sp + "ffn_connection.writer.discount.retention_logit"))
            main_specs.append(make_f32(p + "ffn_shortcut_wide_res_read.weight", sp + "shortcut_moe_reader.read_logit"))
            main_specs.append(make_f32(p + "ffn_shortcut_norm.weight", sp + "shortcut_moe_pre_norm.weight"))
            main_specs.append(make_bf16(p + "ffn_gate_inp.weight", sp + "gate.weight"))
            main_specs.append(make_f32(p + "exp_probs_b.bias", sp + "router_biases"))
            main_specs.append(make_q8_0(p + "ffn_routed_down.weight", sp + "routed_expert_down_proj.weight"))
            main_specs.append(make_f32(p + "ffn_routed_norm.weight", sp + "routed_expert_norm.weight"))
            main_specs.append(make_q8_0(p + "ffn_routed_up.weight", sp + "routed_expert_up_proj.weight"))
            main_specs.append(make_q8_0(p + "ffn_up_shexp.weight", sp + "shared_experts.w1.weight"))
            main_specs.append(make_q8_0(p + "ffn_down_shexp.weight", sp + "shared_experts.w2.weight"))
            main_specs.append(make_mxfp4_exps(p + "ffn_up_exps.weight", sp, "w1", 4096, 768, 512))
            main_specs.append(make_mxfp4_exps(p + "ffn_down_exps.weight", sp, "w2", 768, 4096, 512))

    # 2. Build MTP Sidecar GGUF
    mtp_kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "mistral5_mtp"),
        ("general.name", GGUF_TYPE_STRING, "NemoChonk-Nano-95B-A7B-MTP"),
        ("mistral5_mtp.depth", GGUF_TYPE_UINT32, 3),
        ("mistral5_mtp.embedding_length", GGUF_TYPE_UINT32, 3072),
    ]
    mp = "mtp.blk.0."
    msp = "mtp_layers.0."
    mtp_specs = [
        make_f32("mtp.norm_e.weight", "mtp_norm_e.weight"),
        make_f32("mtp.norm_h.weight", "mtp_norm_h.weight"),
        make_f32("mtp.norm.weight", "mtp_norm.weight"),
        make_q8_0("mtp.proj.weight", "mtp_linear.weight"),
        make_f32(mp + "attn_norm.weight", msp + "attention_norm.weight"),
        make_q8_0(mp + "attn_q.weight", msp + "attention.wq.weight"),
        make_q8_0(mp + "attn_k.weight", msp + "attention.wk.weight"),
        make_q8_0(mp + "attn_v.weight", msp + "attention.wv.weight"),
        make_q8_0(mp + "attn_output.weight", msp + "attention.wo.weight"),
        make_q8_0(mp + "indexer.attn_q_b.weight", msp + "attention.indexer.wq_b.weight"),
        make_q8_0(mp + "indexer.attn_k.weight", msp + "attention.indexer.wk.weight"),
        make_bf16(mp + "indexer.proj.weight", msp + "attention.indexer.weights_proj.weight"),
        make_f32(mp + "indexer.q_norm.weight", msp + "attention.indexer.q_input_norm.weight"),
        make_f32(mp + "indexer.q_norm.bias", msp + "attention.indexer.q_input_norm.bias"),
        make_f32(mp + "indexer.k_norm.weight", msp + "attention.indexer.k_norm.weight"),
        make_f32(mp + "indexer.k_norm.bias", msp + "attention.indexer.k_norm.bias"),
        make_f32(mp + "ffn_norm.weight", msp + "ffn_norm.weight"),
        make_f32(mp + "ffn_shortcut_norm.weight", msp + "shortcut_moe_pre_norm.weight"),
        make_bf16(mp + "ffn_gate_inp.weight", msp + "gate.weight"),
        make_f32(mp + "exp_probs_b.bias", msp + "router_biases"),
        make_q8_0(mp + "ffn_routed_down.weight", msp + "routed_expert_down_proj.weight"),
        make_f32(mp + "ffn_routed_norm.weight", msp + "routed_expert_norm.weight"),
        make_q8_0(mp + "ffn_routed_up.weight", msp + "routed_expert_up_proj.weight"),
        make_q8_0(mp + "ffn_up_shexp.weight", msp + "shared_experts.w1.weight"),
        make_q8_0(mp + "ffn_down_shexp.weight", msp + "shared_experts.w2.weight"),
        make_mxfp4_exps(mp + "ffn_up_exps.weight", msp, "w1", 4096, 768, 512),
        make_mxfp4_exps(mp + "ffn_down_exps.weight", msp, "w2", 768, 4096, 512),
    ]

    write_gguf(out_dir / mtp_filename, mtp_kvs, mtp_specs)
    write_gguf(out_dir / main_filename, main_kvs, main_specs)

    for extra in ("mistral5-nano-cvec-uncensored.ncb", "tekken.json", "LICENSE.md"):
        src_extra = src_dir / extra
        if src_extra.exists():
            shutil.copy2(src_extra, out_dir / extra)
            print(f"Copied {extra} -> {out_dir / extra}")

    pool.shutdown(wait=True)
    reader.close()
    print("ALL DONE!")


if __name__ == "__main__":
    main()
