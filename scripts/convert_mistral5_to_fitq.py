#!/usr/bin/env python3
"""Convert Mistral 5 / NemoChonk-Nano-95B-A7B safetensors + baked NCV1 cvec into Morrowmake FITQ 1.0 (.fitq).

Uses Morrowmake's native CUDA trellis encoder on GPU (batched across experts) to produce a 100% spec-compliant
FITQ 1.0 container for AmpereXceed's native mistral5 FITQ 1.0 engine:
  - Unlocks 100% ALL-VRAM residency on 48 GB RTX A6000 (with --code t3 -> ~39.5 GB incl. MTP!)
  - Unlocks Full CUDA Graph capture (base + MTP)
  - Unlocks VX_M5_DRAFT_LM_Q4 (draft-only Q4 shortlist lm_head)
  - Unlocks VX_M5_CPU_HYBRID & VX_M5_SUPER_CHUNK when offloading
  - Bakes NCV1 control vector (--cvec / --cvec-scale) directly into residual-writing projections (0% runtime overhead!)
"""

import argparse
import hashlib
import json
import mmap
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

if sys.platform == "win32" and "fcntl" not in sys.modules:
    import types
    _fcntl = types.ModuleType("fcntl")
    _fcntl.LOCK_EX = 2
    _fcntl.LOCK_UN = 8
    _fcntl.flock = lambda *a, **kw: None
    sys.modules["fcntl"] = _fcntl


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_ncv1(path: Path, scale: float, n_blocks: int, dim: int):
    """Read NCV1 .ncb file -> dict[block_idx] = (scales [r] fp32, basis [r, dim] fp32)."""
    out = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"NCV1", f"Bad NCV1 magic: {magic!r}"
        nb, d, mr = struct.unpack("<iii", f.read(12))
        assert d == dim, f"NCV1 dim {d} != {dim}"
        for b in range(nb):
            rk = struct.unpack("<i", f.read(4))[0]
            if rk <= 0:
                continue
            vals = np.frombuffer(f.read(rk * (d + 1) * 4), dtype="<f4").copy()
            s = vals[:rk] * float(scale)
            basis = vals[rk:].reshape(rk, d)
            if b < n_blocks and scale != 0.0:
                out[b] = (torch.from_numpy(s), torch.from_numpy(basis))
    return out


def bake_cvec_matrix(W_f32: torch.Tensor, cvec_entry) -> torch.Tensor:
    """Project output rows of W [D, K] out of the refusal subspace: W' = W - B^T @ diag(s) @ (B @ W)."""
    if cvec_entry is None:
        return W_f32
    s, B = cvec_entry
    s = s.to(device=W_f32.device, dtype=torch.float32)
    B = B.to(device=W_f32.device, dtype=torch.float32)
    # B: [r, D], W_f32: [D, K]
    proj = B @ W_f32  # [r, K]
    proj = proj * s[:, None]
    return W_f32 - (B.t() @ proj)


class SafeTensorsReader:
    def __init__(self, model_dir: Path):
        self.files = {}
        self.mmaps = {}
        self.tensors = {}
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

    def read_tensor(self, name: str) -> torch.Tensor:
        sn, dt, sh, o0, o1 = self.tensors[name]
        buf = memoryview(self.mmaps[sn])[o0:o1]
        if dt == "F32":
            arr = np.frombuffer(buf, dtype="<f4").reshape(sh).copy()
            return torch.from_numpy(arr)
        if dt == "BF16":
            arr = np.frombuffer(buf, dtype="<u2").reshape(sh).copy()
            return torch.from_numpy(arr).view(torch.bfloat16)
        if dt == "U8":
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(sh).copy()
            return torch.from_numpy(arr)
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def close(self):
        for mm in self.mmaps.values():
            mm.close()
        for f in self.files.values():
            f.close()


def make_plain8(name: str, layer: int, W_f32: torch.Tensor, role: str):
    """Quantize [M, K] float32 matrix to FITQ 1.0 Plain8Tensor (u8 = round(W/s) + 128, rot_in=1, rot_out=1)."""
    from fitq.format.records import Plain8Tensor

    M, K = W_f32.shape
    amax = W_f32.abs().amax(dim=1)
    s_row = (amax / 127.0).clamp(min=6.103515625e-5).to(torch.float16)
    s_f32 = s_row.to(torch.float32)
    q = torch.round(W_f32 / s_f32[:, None]).clamp(-127, 127).to(torch.int16) + 128
    u8 = q.to(torch.uint8).cpu()
    return Plain8Tensor(
        name=name,
        layer=layer,
        shape=(int(M), int(K)),
        u8=u8,
        s_row=s_row.cpu(),
        sign_in=None,
        rot_in=1,
        out_neg=None,
        rot_out=1,
        role=role,
    )


def apply_rht_in(W: torch.Tensor, neg_mask: torch.Tensor, H_mat: torch.Tensor) -> torch.Tensor:
    """Apply input rotation W~ = W @ diag(s) @ blockdiag(Had_b) along last dim K."""
    # W: [..., M, K], neg_mask: [K] bool (True => -1), H_mat: [b, b]
    b = H_mat.shape[0]
    signs = torch.where(neg_mask, -1.0, 1.0).to(W.dtype)
    Ws = W * signs
    orig_shape = Ws.shape
    Ws = Ws.reshape(*orig_shape[:-1], orig_shape[-1] // b, b)
    Wr = torch.matmul(Ws, H_mat)
    return Wr.reshape(orig_shape)


def encode_packed_batch(
    W_batch: torch.Tensor,
    quantizer,
    code_desc: dict,
    rot_in: int,
    sign_keys: list,
    neg_masks: list,
    names: list,
    layer: int,
    role: str,
    H_mat: torch.Tensor,
):
    """Rotate and trellis-encode a batch of [B, M, K] float32 matrices on GPU -> list[PackedTensor]."""
    from fitq.format.records import PackedTensor

    B, M, K = W_batch.shape
    # Apply input RHT per matrix (or shared)
    if len(neg_masks) == 1:
        Wr = apply_rht_in(W_batch, neg_masks[0], H_mat)
    else:
        signs = torch.stack([torch.where(nm, -1.0, 1.0) for nm in neg_masks], dim=0).to(W_batch.dtype)  # [B, K]
        Ws = W_batch * signs[:, None, :]
        b = H_mat.shape[0]
        Wr = torch.matmul(Ws.reshape(B, M, K // b, b), H_mat).reshape(B, M, K)

    # Compute fp16 RMS row scales per matrix (matching FITQ TrellisQuantizer)
    # FITQ uses rms = sqrt(mean(x^2)), unit = code.unit -> s_row = fp16(rms)
    rms = Wr.pow(2).mean(dim=2).sqrt().clamp(min=6.103515625e-5)  # min normal fp16
    s_row_f16 = rms.to(torch.float16)
    s_row_f32 = s_row_f16.to(torch.float32)

    # Normalize into 16x16 tiles: [B * (M/16) * (K/16), 64, 4]
    tr, tc = 16, 16
    code = quantizer.code
    X = (
        (Wr / s_row_f32[:, :, None])
        .reshape(B, M // tr, tr, K // tc, tc)
        .permute(0, 1, 3, 2, 4)
        .reshape(B * (M // tr) * (K // tc), 64, 4)
        .contiguous()
    )
    # Chunk encode calls to stay well within VRAM
    n_tiles = X.shape[0]
    chunk_tiles = 65536
    sts_chunks = []
    for t0 in range(0, n_tiles, chunk_tiles):
        t1 = min(n_tiles, t0 + chunk_tiles)
        sts = code.encode(X[t0:t1], True)
        if sts.dtype != torch.int64:
            sts = sts.to(torch.int64)
        sts_chunks.append(sts.cpu())
    sts_all = torch.cat(sts_chunks, dim=0).reshape(B, M // tr, K // tc, 64)
    s_row_cpu = s_row_f16.cpu()

    recs = []
    for i in range(B):
        skey = sign_keys[0] if len(sign_keys) == 1 else sign_keys[i]
        recs.append(
            PackedTensor(
                name=names[i],
                layer=layer,
                shape=(int(M), int(K)),
                code=dict(code_desc),
                states=sts_all[i],
                s_row=s_row_cpu[i],
                sign_in=skey,
                rot_in=rot_in,
                out_neg=None,
                rot_out=1,
                role=role,
            )
        )
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source Mistral-5-Nano safetensors directory")
    ap.add_argument("--out", required=True, help="Output FITQ 1.0 model directory")
    ap.add_argument("--fitq-repo", required=True, help="Path to cloned Morrowmake/fitq repo")
    ap.add_argument("--cvec", default="", help="Optional NCV1 .ncb control vector to bake into weights")
    ap.add_argument("--cvec-scale", type=float, default=0.7, help="NCV1 scale when baking (default 0.7)")
    ap.add_argument("--code", default="t3", choices=["t2p5", "t3", "t3p5", "t4"], help="FITQ code for routed experts")
    ap.add_argument("--mtp-gguf", default="", help="Optional existing mistral5_mtp GGUF to copy as mtp.gguf")
    ap.add_argument("--batch-experts", type=int, default=32, help="Experts encoded per GPU batch")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.fitq_repo).resolve()))
    from fitq.format.blockfp_gpu import dequant_mxfp4_batch
    from fitq.format.codes import CodeChoice
    from fitq.format.hadamard import hadamard_matrix
    from fitq.format.header import Names
    from fitq.format.records import ExactTensor, SignVector
    from fitq.format.writer import DirectWriter, encode_record, PrepackedRecord, _parts_sha256

    src_dir = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")

    params = json.load(open(src_dir / "params.json", "r", encoding="utf-8"))
    pat = params["hybrid_layer_pattern"]
    blocks = []
    i = 0
    while i < len(pat):
        ch = pat[i]
        ml = i
        is_dsa = (ch == "*")
        ffn_kind = "none"
        fl = -1
        if i + 1 < len(pat) and pat[i + 1] in ("-", "E"):
            ffn_kind = "dense" if pat[i + 1] == "-" else "moe"
            fl = (ml + 1) if ffn_kind == "dense" else ml
            i += 2
        else:
            i += 1
        blocks.append((ml, is_dsa, ffn_kind, fl))
    assert len(blocks) == 40

    # Write AmpereXceed-compatible config.json
    cfg_json = {
        "model_type": "mistral5",
        "architectures": ["Mistral5ForCausalLM"],
        "num_hidden_layers": 40,
        "hidden_size": 3072,
        "max_position_embeddings": int(params.get("max_position_embeddings", 1048576)),
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "rms_norm_eps": float(params.get("norm_eps", 1e-5)),
        "dsa_norm_eps": float(params["dsa"]["norm_eps"]),
        "gdp_conv_kernel_size": 4,
        "gdp_n_qk_heads": 24,
        "gdp_qk_head_dim": 128,
        "gdp_v_head_dim": 64,
        "gdp_num_householder": 3,
        "gdp_decay_lower_bound": 0.0,
        "wide_residual_num_streams": 3,
        "wide_residual_max_forget": 0.1,
        "squared_relu_tanh_clamp_scale": 16.0,
        "dsa_n_heads": 4,
        "dsa_head_dim": 128,
        "dsa_topk": 2048,
        "intermediate_size": 12288,
        "moe_num_experts": 512,
        "moe_num_experts_per_tok": 10,
        "moe_intermediate_size": 4096,
        "moe_expert_latent_dim": 768,
        "moe_routed_scale": 3.16,
        "moe_router_bias_space": "score",
        "vocab_size": 262144,
        "hybrid_layer_pattern": pat,
    }
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg_json, indent=2) + "\n", encoding="utf-8")

    source_files = {}
    for fn in ("config.json",):
        p = out_dir / fn
        source_files[fn] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    for fn in ("tekken.json", "LICENSE.md"):
        sp = src_dir / fn
        if sp.exists():
            dp = out_dir / fn
            shutil.copy2(sp, dp)
            source_files[fn] = {"bytes": dp.stat().st_size, "sha256": sha256_file(dp)}
    if args.mtp_gguf and Path(args.mtp_gguf).exists():
        shutil.copy2(args.mtp_gguf, out_dir / "mtp.gguf")
        print(f"Copied MTP sidecar -> {out_dir / 'mtp.gguf'}")

    cvec = {}
    if args.cvec:
        cvec = load_ncv1(Path(args.cvec), args.cvec_scale, 40, 3072)
        print(f"Loaded NCV1 cvec '{args.cvec}' for weight baking: {len(cvec)} active blocks, scale={args.cvec_scale}")

    cc = CodeChoice(args.code, effort="1x")
    quantizer = cc.quantizer("expert")
    quantizer.code = quantizer._make_code(dev)
    code_desc = cc.describe()
    print(f"FITQ 1.0 code={args.code} desc={code_desc}", flush=True)

    # Precompute Hadamard matrices on GPU
    H256 = hadamard_matrix(256, dev, torch.float32)
    H1024 = hadamard_matrix(1024, dev, torch.float32)
    rng = torch.Generator(device="cpu").manual_seed(20260505)

    names_spec = Names(embedding="tok_embeddings.weight", head="output.weight", layers="layers.", experts="experts")
    reader = SafeTensorsReader(src_dir)
    prepacked = []

    def add_rec(rec):
        name, e, parts = encode_record(rec, names_spec)
        sha = _parts_sha256(parts)
        prepacked.append(PrepackedRecord(name=name, entry=e, parts=parts, sha256=sha))

    t0 = time.time()
    print("Encoding global tensors ...", flush=True)
    for dst_n, src_n, role, is_plain8 in [
        ("tok_embeddings.weight", "tok_embeddings.weight", "embedding", True),
        ("output.weight", "output.weight", "head", True),
        ("norm.weight", "norm.weight", "norms", False),
        ("wide_residual_readout.read_logit", "wide_residual_readout.read_logit", "exact_misc", False),
    ]:
        t = reader.read_tensor(src_n)
        if is_plain8:
            add_rec(make_plain8(dst_n, -1, t.to(device=dev, dtype=torch.float32), role))
        else:
            add_rec(ExactTensor(dst_n, t, role=role))

    for b, (ml, is_dsa, ffn_kind, fl) in enumerate(blocks):
        tb = time.time()
        p = f"layers.{b}."
        sp = f"layers.{ml}."
        cv = cvec.get(b)

        # Common attn norms & wide_res
        add_rec(ExactTensor(p + "attention_norm.weight", reader.read_tensor(sp + "attention_norm.weight"), role="norms"))
        for suf in (
            "attention_connection.reader.read_logit",
            "attention_connection.writer.write_logit",
            "attention_connection.writer.discount.retention_logit",
        ):
            add_rec(ExactTensor(p + suf, reader.read_tensor(sp + suf), role="exact_misc"))

        if not is_dsa:
            for suf in ("attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo_gate.weight"):
                w = reader.read_tensor(sp + suf).to(device=dev, dtype=torch.float32)
                add_rec(make_plain8(p + suf, b, w, "linear_attn"))
            # wo gets baked cvec on blocks 8..35!
            wo = reader.read_tensor(sp + "attention.wo.weight").to(device=dev, dtype=torch.float32)
            wo = bake_cvec_matrix(wo, cv)
            add_rec(make_plain8(p + "attention.wo.weight", b, wo, "linear_attn"))
            for suf in ("attention.w_decay.weight", "attention.w_beta.weight"):
                add_rec(ExactTensor(p + suf, reader.read_tensor(sp + suf), role="linear_gate"))
            for suf, role in [
                ("attention.q_conv1d.weight", "exact_misc"),
                ("attention.k_conv1d.weight", "exact_misc"),
                ("attention.v_conv1d.weight", "exact_misc"),
                ("attention.decay.A_log", "exact_misc"),
                ("attention.decay.dt_bias", "exact_misc"),
                ("attention.o_norm.weight", "norms"),
            ]:
                add_rec(ExactTensor(p + suf, reader.read_tensor(sp + suf), role=role))
        else:
            for suf in ("attention.wq.weight", "attention.wk.weight", "attention.wv.weight"):
                w = reader.read_tensor(sp + suf).to(device=dev, dtype=torch.float32)
                add_rec(make_plain8(p + suf, b, w, "attn"))
            wo = reader.read_tensor(sp + "attention.wo.weight").to(device=dev, dtype=torch.float32)
            wo = bake_cvec_matrix(wo, cv)
            add_rec(make_plain8(p + "attention.wo.weight", b, wo, "attn"))
            for suf in ("attention.indexer.wq_b.weight", "attention.indexer.wk.weight"):
                w = reader.read_tensor(sp + suf).to(device=dev, dtype=torch.float32)
                add_rec(make_plain8(p + suf, b, w, "indexer"))
            add_rec(ExactTensor(p + "attention.indexer.weights_proj.weight",
                                reader.read_tensor(sp + "attention.indexer.weights_proj.weight"), role="indexer"))
            for suf in (
                "attention.indexer.q_input_norm.weight",
                "attention.indexer.q_input_norm.bias",
                "attention.indexer.k_norm.weight",
                "attention.indexer.k_norm.bias",
            ):
                add_rec(ExactTensor(p + suf, reader.read_tensor(sp + suf), role="norms"))

        if ffn_kind == "dense":
            fp_src = f"layers.{fl}."
            add_rec(ExactTensor(p + "ffn_norm.weight", reader.read_tensor(fp_src + "ffn_norm.weight"), role="norms"))
            for suf in (
                "ffn_connection.reader.read_logit",
                "ffn_connection.writer.write_logit",
                "ffn_connection.writer.discount.retention_logit",
            ):
                add_rec(ExactTensor(p + suf, reader.read_tensor(fp_src + suf), role="exact_misc"))
            w1 = reader.read_tensor(fp_src + "ffn.ffn.w1.weight").to(device=dev, dtype=torch.float32)
            w2 = reader.read_tensor(fp_src + "ffn.ffn.w2.weight").to(device=dev, dtype=torch.float32)
            w2 = bake_cvec_matrix(w2, cv)
            add_rec(make_plain8(p + "ffn.ffn.w1.weight", b, w1, "mlp"))
            add_rec(make_plain8(p + "ffn.ffn.w2.weight", b, w2, "mlp"))
        elif ffn_kind == "moe":
            add_rec(ExactTensor(p + "ffn_norm.weight", reader.read_tensor(sp + "ffn_norm.weight"), role="norms"))
            add_rec(ExactTensor(p + "shortcut_moe_pre_norm.weight",
                                reader.read_tensor(sp + "shortcut_moe_pre_norm.weight"), role="norms"))
            add_rec(ExactTensor(p + "routed_expert_norm.weight",
                                reader.read_tensor(sp + "routed_expert_norm.weight"), role="norms"))
            for suf in (
                "ffn_connection.reader.read_logit",
                "ffn_connection.writer.write_logit",
                "ffn_connection.writer.discount.retention_logit",
                "shortcut_moe_reader.read_logit",
            ):
                add_rec(ExactTensor(p + suf, reader.read_tensor(sp + suf), role="exact_misc"))
            add_rec(ExactTensor(p + "gate.weight", reader.read_tensor(sp + "gate.weight"), role="router"))
            add_rec(ExactTensor(p + "router_biases", reader.read_tensor(sp + "router_biases"), role="router"))

            r_down = reader.read_tensor(sp + "routed_expert_down_proj.weight").to(device=dev, dtype=torch.float32)
            r_up = reader.read_tensor(sp + "routed_expert_up_proj.weight").to(device=dev, dtype=torch.float32)
            r_up = bake_cvec_matrix(r_up, cv)  # bakes cvec into ALL 512 routed experts' output!
            add_rec(make_plain8(p + "routed_expert_down_proj.weight", b, r_down, "mlp"))
            add_rec(make_plain8(p + "routed_expert_up_proj.weight", b, r_up, "mlp"))

            sh_w1 = reader.read_tensor(sp + "shared_experts.w1.weight").to(device=dev, dtype=torch.float32)
            sh_w2 = reader.read_tensor(sp + "shared_experts.w2.weight").to(device=dev, dtype=torch.float32)
            sh_w2 = bake_cvec_matrix(sh_w2, cv)
            add_rec(make_plain8(p + "shared_experts.w1.weight", b, sh_w1, "shared"))
            add_rec(make_plain8(p + "shared_experts.w2.weight", b, sh_w2, "shared"))

            # Shared input sign vector for all 512 gate_up experts (dim=768, rot_in=256)
            up_skey = f"L{b}.in.experts"
            up_neg = torch.randint(0, 2, (768,), generator=rng, dtype=torch.uint8).bool()
            add_rec(SignVector(up_skey, up_neg, 256))
            up_neg_gpu = up_neg.to(dev)

            # Encode 512 experts in GPU batches
            be = args.batch_experts
            for e0 in range(0, 512, be):
                e1 = min(512, e0 + be)
                w1_d, w1_s, w2_d, w2_s = [], [], [], []
                for e in range(e0, e1):
                    w1_d.append(reader.read_tensor(f"{sp}experts.{e}.w1.weight").numpy())
                    w1_s.append(reader.read_tensor(f"{sp}experts.{e}.w1.weight_scale").numpy())
                    w2_d.append(reader.read_tensor(f"{sp}experts.{e}.w2.weight").numpy())
                    w2_s.append(reader.read_tensor(f"{sp}experts.{e}.w2.weight_scale").numpy())

                # GPU MXFP4 dequant -> FP32 [be, 4096, 768] and [be, 768, 4096]
                w1_f32 = dequant_mxfp4_batch(w1_d, w1_s, device=dev, dtype=torch.float32)
                w2_f32 = dequant_mxfp4_batch(w2_d, w2_s, device=dev, dtype=torch.float32)

                up_names = [f"{p}experts.{e}.gate_up" for e in range(e0, e1)]
                up_recs = encode_packed_batch(
                    w1_f32, quantizer, code_desc, 256, [up_skey], [up_neg_gpu], up_names, b, "experts", H256
                )
                for r in up_recs:
                    add_rec(r)

                dn_skeys = [f"L{b}.in.experts.{e}.down" for e in range(e0, e1)]
                dn_negs_cpu = [torch.randint(0, 2, (4096,), generator=rng, dtype=torch.uint8).bool() for _ in range(e0, e1)]
                for sk, nm in zip(dn_skeys, dn_negs_cpu):
                    add_rec(SignVector(sk, nm, 1024))
                dn_negs_gpu = [nm.to(dev) for nm in dn_negs_cpu]
                dn_names = [f"{p}experts.{e}.down" for e in range(e0, e1)]
                dn_recs = encode_packed_batch(
                    w2_f32, quantizer, code_desc, 1024, dn_skeys, dn_negs_gpu, dn_names, b, "experts", H1024
                )
                for r in dn_recs:
                    add_rec(r)

        print(f"  block {b:2d}/39 ({'DSA' if is_dsa else 'GDP'}/{ffn_kind:5s}, cvec={'YES' if cv else 'no '}) "
              f"done in {time.time() - tb:.1f}s (total {time.time() - t0:.1f}s)", flush=True)

    reader.close()

    # Assemble model.fitq in single pass using DirectWriter + PrepackedRecord
    fitq_path = out_dir / "model.fitq"
    print(f"Planning & writing {fitq_path} ({len(prepacked)} records) ...", flush=True)
    tw = time.time()
    w = DirectWriter(fitq_path, names=names_spec, verify_prepacked=False)
    for pp in prepacked:
        w.plan(pp)
    meta = {
        "snapshot": "1.0",
        "names": names_spec.meta(),
        "model": {"model_type": "mistral5", "config": cfg_json},
        "source_files": source_files,
        "activation_route": "a8",
    }
    info = w.begin(meta)
    for pp in prepacked:
        w.put(pp)
    w.finish()
    print(f"Wrote {fitq_path} ({info['file_bytes'] / (1024**3):.2f} GiB) in {time.time() - tw:.1f}s! "
          f"Total elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
