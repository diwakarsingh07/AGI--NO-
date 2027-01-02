"""Real Causal Decoder-only Symbolic Transformer (V2.2) + int8 .bin Exporter.

Architecture:
  - Shared frozen `UniversalSymbolicTokenizer` (~5 KB, byte fallback)
  - RMSNorm + Rotary Positional Embeddings (RoPE) + Causal Multi-Head Attention + SwiGLU FFN
  - Tied input/output token embeddings
  - Cross-entropy next-token loss STRICTLY masked to response tokens (`<STEP> ... <ANS> ... <EOS>`)
  - Per-row int8 quantization export with mandatory `tokenizer_hash` check on load

Presets:
  - `mvp`       : ~0.8M params (~0.9 MB int8) — fast laptop CPU smoke test
  - `small_15m` : ~15M params (~15 MB int8)  — recommended Colab T4 specialist
  - `med_30m`   : ~30M params (~30 MB int8)  — high-capacity Colab T4 specialist
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
import torch
from torch import nn
import torch.nn.functional as F

from .step_verifier import verify_derivation_steps
from .symbolic_tokenizer import UniversalSymbolicTokenizer


MAGIC = b"STXF"
FORMAT_VERSION = 1


@dataclass
class TransformerConfig:
    vocab_size: int = 384
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 384
    max_seq_len: int = 192
    dropout: float = 0.0
    rope_theta: float = 10000.0


PRESETS: dict[str, dict[str, int]] = {
    "mvp": {"d_model": 128, "n_layers": 4, "n_heads": 4, "d_ff": 384, "max_seq_len": 192},
    "small_15m": {"d_model": 512, "n_layers": 5, "n_heads": 8, "d_ff": 1280, "max_seq_len": 256},
    "long_15m": {"d_model": 512, "n_layers": 5, "n_heads": 8, "d_ff": 1280, "max_seq_len": 640},
    "med_30m": {"d_model": 640, "n_layers": 6, "n_heads": 10, "d_ff": 1792, "max_seq_len": 256},
}


def make_config(preset: str, vocab_size: int) -> TransformerConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(PRESETS)}")
    return TransformerConfig(vocab_size=vocab_size, **PRESETS[preset])


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def _build_rope_cache(seq_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    t = x.size(2)
    c = cos[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:t].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, d = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        c_slice = cos[pos_offset : pos_offset + t]
        s_slice = sin[pos_offset : pos_offset + t]
        q = _apply_rope(q, c_slice, s_slice)
        k = _apply_rope(k, c_slice, s_slice)
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_kv = (k, v)
        # During single-token incremental decode, attend causally to full cached prefix
        use_causal = past_kv is None and t > 1
        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=use_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.wo(y.transpose(1, 2).contiguous().view(b, t, d)), new_kv


class SwiGLU(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h, new_kv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv, pos_offset=pos_offset)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, new_kv


class SymbolicTransformer(nn.Module):
    """Lightweight RoPE + RMSNorm + SwiGLU causal Transformer for symbolic derivations."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        self.apply(self._init_weights)
        cos, sin = _build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @staticmethod
    def _init_weights(mod: nn.Module) -> None:
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        elif isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, t = idx.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {t} exceeds max_seq_len {self.cfg.max_seq_len}")
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x, _ = blk(x, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        eos_id: int,
        max_new_tokens: int = 128,
        device: torch.device | None = None,
        use_cache: bool = True,
    ) -> list[int]:
        dev = device or next(self.parameters()).device
        self.eval()
        if not use_cache:
            ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            out: list[int] = []
            for _ in range(max_new_tokens):
                if ids.size(1) >= self.cfg.max_seq_len:
                    break
                logits, _ = self.forward(ids)
                next_id = int(torch.argmax(logits[0, -1]).item())
                if next_id == eos_id:
                    break
                out.append(next_id)
                ids = torch.cat([ids, torch.tensor([[next_id]], dtype=torch.long, device=dev)], dim=1)
            return out

        # KV-cached prefill + O(1)-step incremental decode
        prompt = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        if prompt.size(1) >= self.cfg.max_seq_len:
            return []
        x = self.tok_emb(prompt)
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk in self.blocks:
            x, new_kv = blk(x, self.rope_cos, self.rope_sin, past_kv=None, pos_offset=0)
            kv_cache.append(new_kv)
        logits = self.lm_head(self.norm_f(x[:, -1:, :]))
        next_id = int(torch.argmax(logits[0, -1]).item())
        out: list[int] = []
        cur_pos = prompt.size(1)

        for _ in range(max_new_tokens):
            if next_id == eos_id or cur_pos >= self.cfg.max_seq_len:
                break
            out.append(next_id)
            if len(out) >= max_new_tokens:
                break
            step_tok = torch.tensor([[next_id]], dtype=torch.long, device=dev)
            x = self.tok_emb(step_tok)
            for i, blk in enumerate(self.blocks):
                x, new_kv = blk(
                    x, self.rope_cos, self.rope_sin,
                    past_kv=kv_cache[i], pos_offset=cur_pos,
                )
                kv_cache[i] = new_kv
            logits = self.lm_head(self.norm_f(x))
            next_id = int(torch.argmax(logits[0, -1]).item())
            cur_pos += 1
        return out


# ── Per-row int8 binary serialization ────────────────────────────────────────

def save_int8_module(
    model: SymbolicTransformer,
    tokenizer: UniversalSymbolicTokenizer,
    out_path: Path | str,
    domain: str = "math",
) -> dict[str, Any]:
    """Quantize 2D weights to per-row int8 and save with strict tokenizer hash header."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    entries: list[dict[str, Any]] = []
    blob = bytearray()

    for name, tensor in sd.items():
        if name == "lm_head.weight":
            continue  # tied to tok_emb.weight
        arr = tensor.detach().cpu().float().numpy()
        if arr.ndim == 2:
            max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
            scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)
            q = np.clip(np.round(arr / scales.astype(np.float32)), -127, 127).astype(np.int8)
            q_bytes = q.tobytes()
            s_bytes = scales.reshape(-1).tobytes()
            entries.append({
                "name": name, "dtype": "int8_row", "shape": list(arr.shape),
                "offset": len(blob), "q_len": len(q_bytes), "s_len": len(s_bytes),
            })
            blob.extend(q_bytes)
            blob.extend(s_bytes)
        else:
            f_bytes = arr.astype(np.float32).tobytes()
            entries.append({
                "name": name, "dtype": "fp32", "shape": list(arr.shape),
                "offset": len(blob), "len": len(f_bytes),
            })
            blob.extend(f_bytes)

    header = {
        "format": "stxf_int8",
        "version": FORMAT_VERSION,
        "domain": domain,
        "tokenizer_hash": tokenizer.vocab_hash,
        "config": asdict(model.cfg),
        "params": model.num_parameters(),
        "tensors": entries,
    }
    hdr_bytes = json.dumps(header).encode("utf-8")
    with dest.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(blob)

    return {
        "path": str(dest),
        "file_bytes": dest.stat().st_size,
        "file_mb": round(dest.stat().st_size / (1024 * 1024), 3),
        "params": model.num_parameters(),
        "tokenizer_hash": tokenizer.vocab_hash,
    }


def load_int8_module(
    path: Path | str,
    tokenizer: UniversalSymbolicTokenizer,
    device: str | torch.device = "cpu",
) -> tuple[SymbolicTransformer, dict[str, Any]]:
    """Load an int8 .bin Transformer module and enforce exact tokenizer hash match."""
    raw = Path(path).read_bytes()
    if raw[:4] != MAGIC:
        raise ValueError(f"Invalid magic header in {path}")
    hdr_len = struct.unpack("<I", raw[4:8])[0]
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    if header.get("tokenizer_hash") != tokenizer.vocab_hash:
        raise ValueError(
            f"Tokenizer hash mismatch! module={header.get('tokenizer_hash')} "
            f"tokenizer={tokenizer.vocab_hash}"
        )
    blob = raw[8 + hdr_len :]
    cfg = TransformerConfig(**header["config"])
    model = SymbolicTransformer(cfg)
    sd = model.state_dict()

    for ent in header["tensors"]:
        name = ent["name"]
        off = ent["offset"]
        shape = tuple(ent["shape"])
        if ent["dtype"] == "int8_row":
            q_len = ent["q_len"]
            s_len = ent["s_len"]
            q = np.frombuffer(blob, dtype=np.int8, count=q_len, offset=off).reshape(shape)
            s = np.frombuffer(blob, dtype=np.float16, count=s_len // 2, offset=off + q_len).reshape(shape[0], 1)
            w = q.astype(np.float32) * s.astype(np.float32)
            sd[name] = torch.from_numpy(w.copy())
        else:
            b_len = ent["len"]
            w = np.frombuffer(blob, dtype=np.float32, count=b_len // 4, offset=off).reshape(shape)
            sd[name] = torch.from_numpy(w.copy())

    sd["lm_head.weight"] = sd["tok_emb.weight"]
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model, header


# ── Training & Unseen Held-out Evaluation ────────────────────────────────────

def _encode_batch(
    records: list[dict[str, Any]],
    tok: UniversalSymbolicTokenizer,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[list[int]] = []
    ys: list[list[int]] = []
    for r in records:
        p_ids = tok.encode(r["prompt"], add_bos=True, add_eos=False)
        t_ids = tok.encode(r["target"], add_bos=False, add_eos=True)
        full = (p_ids + t_ids)[:max_seq_len]
        if len(full) < 2:
            continue
        x = full[:-1]
        y = full[1:]
        # Mask prompt tokens so cross-entropy trains strictly on the derivation + answer
        mask_len = max(0, len(p_ids) - 1)
        y = [-100 if i < mask_len else tok_id for i, tok_id in enumerate(y)]
        xs.append(x)
        ys.append(y)
    max_len = max(len(x) for x in xs)
    x_pad = [x + [tok.pad_id] * (max_len - len(x)) for x in xs]
    y_pad = [y + [-100] * (max_len - len(y)) for y in ys]
    return (
        torch.tensor(x_pad, dtype=torch.long, device=device),
        torch.tensor(y_pad, dtype=torch.long, device=device),
    )


def train_symbolic_transformer(
    train_records: list[dict[str, Any]],
    tokenizer: UniversalSymbolicTokenizer,
    preset: str = "mvp",
    steps: int = 300,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str = "auto",
    seed: int = 42,
    log_every: int = 50,
) -> tuple[SymbolicTransformer, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    cfg = make_config(preset, tokenizer.vocab_size)
    model = SymbolicTransformer(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))

    use_amp = dev.type == "cuda"
    t0 = time.perf_counter()
    losses: list[float] = []

    for step in range(1, steps + 1):
        batch = rng.sample(train_records, k=min(batch_size, len(train_records)))
        x, y = _encode_batch(batch, tokenizer, cfg.max_seq_len, dev)
        # Cosine LR decay with short warmup
        warm = max(1, int(steps * 0.08))
        if step <= warm:
            cur_lr = lr * (step / warm)
        else:
            prog = (step - warm) / max(1, steps - warm)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        losses.append(lv)
        if log_every > 0 and (step == 1 or step % log_every == 0 or step == steps):
            print(f"[step {step:>5}/{steps}] loss={lv:.4f} lr={cur_lr:.5f} dev={dev}")

    info = {
        "preset": preset,
        "device": str(dev),
        "params": model.num_parameters(),
        "steps": steps,
        "loss_start": round(losses[0], 4),
        "loss_end": round(float(np.mean(losses[-min(20, len(losses)):])), 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return model, info


def _symbolic_equiv(pred: str, expected: str) -> bool:
    pred = pred.strip()
    expected = expected.strip()
    if not pred:
        return False
    if pred == expected:
        return True
    try:
        p = sp.sympify(pred)
        e = sp.sympify(expected)
        return sp.simplify(sp.expand(p - e)) == 0
    except Exception:
        return False


def evaluate_unseen(
    model: SymbolicTransformer,
    tokenizer: UniversalSymbolicTokenizer,
    test_records: list[dict[str, Any]],
    max_eval: int | None = None,
    max_new_tokens: int = 128,
    module_key: str | None = None,
) -> dict[str, Any]:
    """Evaluate strictly on unseen held-out problems with domain verifier / SymPy check."""
    from .verifiers import VERIFY_DISPATCH

    domain_verifier = VERIFY_DISPATCH.get(module_key) if module_key else None
    dev = next(model.parameters()).device
    subset = test_records[:max_eval] if max_eval else test_records
    exact = 0
    step_verified = 0
    by_dom: dict[str, list[int]] = {}
    samples: list[dict[str, Any]] = []

    for r in subset:
        p_ids = tokenizer.encode(r["prompt"], add_bos=True, add_eos=False)
        gen_ids = model.generate(p_ids, eos_id=tokenizer.eos_id, max_new_tokens=max_new_tokens, device=dev)
        out_txt = tokenizer.decode(gen_ids, skip_special=False)

        ans_m = re.search(r"<ANS>\s*(.*)$", out_txt, flags=re.S)
        pred_ans = ans_m.group(1).strip() if ans_m else ""
        ok_ans = _symbolic_equiv(pred_ans, r["answer"])
        if ok_ans:
            exact += 1

        step_ok = False
        st_m = re.search(r"<STEP>\s*lhs=(.*?)\s*;\s*rhs=(.*?)\s*<CHECK>", out_txt, flags=re.S)
        if st_m:
            lhs_s = st_m.group(1).strip()
            rhs_s = st_m.group(2).strip()
            if domain_verifier is not None:
                # For code_py_c / graphics_3d, payload is in <ANS> rather than duplicated in rhs
                check_rhs = pred_ans if rhs_s == "plan_ok" else rhs_s
                v = domain_verifier(lhs_s, check_rhs, r.get("task", ""))
                step_ok = bool(v.get("valid"))
            else:
                v = verify_derivation_steps([{"lhs": lhs_s, "rhs": rhs_s}])
                step_ok = bool(v["accepted"])
            if step_ok:
                step_verified += 1

        d = r["domain"]
        by_dom.setdefault(d, [0, 0])
        by_dom[d][1] += 1
        if ok_ans:
            by_dom[d][0] += 1

        if len(samples) < 8:
            samples.append({
                "domain": d,
                "prompt": r["prompt"],
                "expected": r["answer"],
                "predicted": pred_ans,
                "raw_gen": out_txt[:180],
                "exact_match": ok_ans,
                "step_verified": step_ok,
            })

    n = len(subset)
    return {
        "n_unseen": n,
        "exact_match": exact,
        "exact_acc": round(exact / max(1, n), 4),
        "step_verified": step_verified,
        "step_verified_rate": round(step_verified / max(1, n), 4),
        "by_domain": {
            d: {"correct": c, "n": tot, "acc": round(c / max(1, tot), 4)}
            for d, (c, tot) in sorted(by_dom.items())
        },
        "samples": samples,
    }


def _load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--data-dir", default="sovereign/artifacts/symbolic_v2_data")
    tr.add_argument("--out-dir", default="sovereign/artifacts/symbolic_v2_math")
    tr.add_argument("--preset", choices=list(PRESETS), default="mvp")
    tr.add_argument("--steps", type=int, default=400)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument("--max-eval", type=int, default=100)
    tr.add_argument("--max-new-tokens", type=int, default=128)
    tr.add_argument("--device", default="auto")
    tr.add_argument("--module-name", default="mod_001_math_v2.bin")
    tr.add_argument("--domain", default="math")

    args = ap.parse_args()
    if args.cmd == "train":
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tok = UniversalSymbolicTokenizer()
        tok_meta = tok.save(out / "tokenizer.json")
        train_recs = _load_jsonl(Path(args.data_dir) / "train.jsonl")
        test_id_path = Path(args.data_dir) / "test_id.jsonl"
        test_id_recs = _load_jsonl(test_id_path) if test_id_path.is_file() else []
        test_recs = _load_jsonl(Path(args.data_dir) / "test_ood.jsonl")

        model, train_info = train_symbolic_transformer(
            train_recs, tok,
            preset=args.preset, steps=args.steps,
            batch_size=args.batch_size, lr=args.lr,
            device=args.device,
        )
        mod_path = out / args.module_name
        bin_meta = save_int8_module(model, tok, mod_path, domain=args.domain)
        reloaded, _ = load_int8_module(mod_path, tok, device=train_info["device"])
        mod_key = args.module_name.removesuffix(".bin")
        eval_id_report = (
            evaluate_unseen(reloaded, tok, test_id_recs, max_eval=args.max_eval, max_new_tokens=args.max_new_tokens, module_key=mod_key)
            if test_id_recs else None
        )
        eval_report = evaluate_unseen(reloaded, tok, test_recs, max_eval=args.max_eval, max_new_tokens=args.max_new_tokens, module_key=mod_key)

        report = {
            "tokenizer": tok_meta,
            "train": train_info,
            "int8_module": bin_meta,
            "unseen_id_eval": eval_id_report,
            "unseen_ood_eval": eval_report,
        }
        (out / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
