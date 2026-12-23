#!/usr/bin/env python3
"""
Controlled 3-Seed Matched-LR FineWeb-10B 162.2M-Parameter Modern GPT-2 Benchmark
(RoPE + QK-Norm + ReLU^2 MLP + Logit Softcap 30 + Flash SDPA + torch.compile).

Directly compares `Ours R5_e2_10pct_5` vs `KellerJordan_5` under IDENTICAL:
  - Normalizer: Warm-started Block-4 4-step Power Iteration (`Blk4 4-PI`) + `1.05x` safety divisor
  - Learning rates: BOTH `lr = 0.017` AND `lr = 0.020` (paired matched-LR comparison)
  - 3 seeds (`20261223`, `20261224`, `20261225`), each with its own initial weights and
    disjoint 16.38M-token FineWeb-10B training slice, while pairing R5 and KellerJordan
    on identical initial weights, identical token batches, and identical PI probe RNG per seed.
  - 500 steps x 32,768 tokens/step = 16.384M tokens per run, matching `eval_fineweb_qknorm_gpt.py`.
  - Pinned FineWeb-10B (`kjj0/fineweb10B-gpt2` commit `889765ea1f903759787add96995d81171b632d0c`)
    with strict SHA-256 verification of both train and val shards (no silent fallback).
"""

import argparse
import hashlib
import json
import math
import pathlib
import statistics
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Exact IEEE-754 bfloat16 Hex Schedules (100% matching Lean 4 MuonCert)
# =============================================================================

def hex_to_bf16_scalar(h: str, device: torch.device) -> torch.Tensor:
    return torch.tensor([int(h, 16)], dtype=torch.uint16, device=device).view(torch.bfloat16)[0]


def make_bf16_hex(triples, device):
    return [(hex_to_bf16_scalar(a, device),
             hex_to_bf16_scalar(b, device),
             hex_to_bf16_scalar(c, device)) for (a, b, c) in triples]


def make_bf16_fp64(triples, device):
    return [(torch.tensor(a, dtype=torch.bfloat16, device=device),
             torch.tensor(b, dtype=torch.bfloat16, device=device),
             torch.tensor(c, dtype=torch.bfloat16, device=device)) for (a, b, c) in triples]


R5_HEX = [
    ("0x40be", "0xc126", "0x409e"),
    ("0x4078", "0xc046", "0x3f24"),
    ("0x4040", "0xc00b", "0x3ee9"),
    ("0x4007", "0xbfb8", "0x3eb8"),
    ("0x3ff2", "0xbfa3", "0x3ec4"),
]

KJ_5_FP64 = [(3.4445, -4.7750, 2.0315)] * 5


def build_schedules(device: torch.device):
    return {
        "KellerJordan_5": make_bf16_fp64(KJ_5_FP64, device),
        "R5_e2_10pct_5": make_bf16_hex(R5_HEX, device),
    }


# =============================================================================
# 2. Pinned Official FineWeb-10B Token Loader (Strict SHA-256 Verification)
# =============================================================================

FINEWEB_REVISION = "889765ea1f903759787add96995d81171b632d0c"
FINEWEB_SHA256 = {
    "fineweb_val_000000.bin": "5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640",
    "fineweb_train_000001.bin": "771fa4a99b9fe0946ffb6e848b4ba5c6a9b0fe87860ebf03bc2c1c7e45f8178e",
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_and_verify_shard(fname: str, dest_dir: pathlib.Path) -> Tuple[pathlib.Path, str]:
    dest = dest_dir / fname
    expected = FINEWEB_SHA256[fname]
    if not (dest.is_file() and dest.stat().st_size > 1_000_000):
        url = f"https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/{FINEWEB_REVISION}/{fname}"
        print(f"Downloading {url} ...", flush=True)
        urllib.request.urlretrieve(url, dest)
    actual = sha256_file(dest)
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {fname}: got {actual}, expected {expected}")
    print(f"Verified SHA-256 for {fname}: {actual}", flush=True)
    return dest, actual


def load_fineweb_bin(path: pathlib.Path) -> torch.Tensor:
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520, f"Unexpected magic {header[0]} in {path}"
    num_tokens = int(header[2])
    tokens = np.fromfile(path, dtype=np.uint16, offset=256 * 4, count=num_tokens)
    return torch.from_numpy(tokens.astype(np.int32))


def load_pinned_fineweb(cache_dir: pathlib.Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    val_p, val_sha = download_and_verify_shard("fineweb_val_000000.bin", cache_dir)
    tr_p, tr_sha = download_and_verify_shard("fineweb_train_000001.bin", cache_dir)
    tr_tok = load_fineweb_bin(tr_p)
    va_tok = load_fineweb_bin(val_p)
    sha_map = {
        "fineweb_val_000000.bin": val_sha,
        "fineweb_train_000001.bin": tr_sha,
    }
    dname = f"FineWeb-10B GPT-2 ({len(tr_tok):,} train / {len(va_tok):,} val tokens)"
    return tr_tok, va_tok, 50304, dname, sha_map


# =============================================================================
# 3. Modern modded-nanogpt Style 162.2M GPT-2 (RoPE + QK-Norm + ReLU^2 + Softcap)
# =============================================================================

@dataclass
class ModernGPTConfig:
    vocab_size: int = 50304
    seq_len: int = 512
    n_layer: int = 12
    n_head: int = 6       # head_dim = 128
    n_embd: int = 768     # 162,201,600 params with untied 50,304 vocab


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


class Rotary(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, :, None, :].bfloat16(), persistent=False)
        self.register_buffer("sin", freqs.sin()[None, :, None, :].bfloat16(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        cos = self.cos[:, :T]
        sin = self.sin[:, :T]
        d = x.size(-1) // 2
        x1, x2 = x[..., :d], x[..., d:]
        return torch.cat([x1 * cos + x2 * sin, -x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModernGPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, x: torch.Tensor, rotary: Rotary) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)
        q, k = rms_norm(q), rms_norm(k)
        q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class ReLUSquaredMLP(nn.Module):
    def __init__(self, cfg: ModernGPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.relu(self.fc(x)).square())


class Block(nn.Module):
    def __init__(self, cfg: ModernGPTConfig):
        super().__init__()
        self.attn = CausalSelfAttention(cfg)
        self.mlp = ReLUSquaredMLP(cfg)

    def forward(self, x: torch.Tensor, rotary: Rotary) -> torch.Tensor:
        x = x + self.attn(rms_norm(x), rotary)
        x = x + self.mlp(rms_norm(x))
        return x


class ModernGPT(nn.Module):
    def __init__(self, cfg: ModernGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.rotary = Rotary(cfg.n_embd // cfg.n_head, max_seq_len=cfg.seq_len)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        nn.init.zeros_(self.lm_head.weight)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = rms_norm(self.wte(idx))
        for blk in self.blocks:
            x = blk(x, self.rotary)
        logits = self.lm_head(rms_norm(x))
        logits = 30.0 * torch.tanh(logits / 30.0)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


# =============================================================================
# 4. Muon Optimizer with Warm-Started Block-4 4-PI + 1.05x Safety Divisor
# =============================================================================

@torch.no_grad()
def ns_bf16_block_pi_step(
    G: torch.Tensor,
    coeffs,
    v_state: torch.Tensor,
    g_probe: torch.Generator,
    block_size: int = 4,
    pi_steps: int = 4,
    safety_divisor: float = 1.05,
    measure_overshoot: bool = False,
) -> Tuple[torch.Tensor, bool, Optional[float], Optional[float]]:
    transposed = G.shape[0] > G.shape[1]
    X = G.T if transposed else G
    Xf = X.float()
    cols = Xf.shape[1]

    # Warm-started Block-4 subspace iteration: col 0 = previous singular vector, cols 1..3 = random probes
    probes = torch.randn(cols, block_size - 1, device=Xf.device, dtype=torch.float32, generator=g_probe)
    Q = torch.cat([v_state.unsqueeze(1), probes], dim=1)
    Q, _ = torch.linalg.qr(Q, mode="reduced")

    for _ in range(pi_steps):
        U = Xf @ Q
        U, _ = torch.linalg.qr(U, mode="reduced")
        V = Xf.T @ U
        Q, _ = torch.linalg.qr(V, mode="reduced")

    XQ = Xf @ Q
    col_norms = XQ.norm(dim=0)
    best_idx = int(col_norms.argmax().item())
    sigma_est = col_norms[best_idx].clamp_min(1e-7)
    v_state.copy_(Q[:, best_idx])

    denom = sigma_est * safety_divisor
    overshoot = None
    if measure_overshoot:
        true_s = torch.linalg.matrix_norm(Xf, ord=2).item()
        if true_s > 1e-12:
            overshoot = true_s / denom.item()

    Xb = (Xf / denom).to(torch.bfloat16)
    for (a, b, c) in coeffs:
        A = Xb @ Xb.T
        B = b * A + c * (A @ A)
        Xb = a * Xb + B @ Xb

    out = Xb.T if transposed else Xb
    ok = bool(torch.isfinite(out).all().item()) and float(out.abs().max().item()) < 50.0
    fail_ov = None
    if not ok:
        true_s = torch.linalg.matrix_norm(Xf, ord=2).item()
        fail_ov = true_s / denom.item()
        if overshoot is None:
            overshoot = fail_ov
    return out, ok, overshoot, fail_ov


class HybridMuonBlockPI:
    def __init__(
        self,
        model: nn.Module,
        coeffs,
        lr_muon: float,
        seed: int,
        block_size: int = 4,
        pi_steps: int = 4,
        safety_divisor: float = 1.05,
        lr_embed: float = 0.008,
        lr_head: float = 0.002,
        beta: float = 0.95,
        wd: float = 0.0,
    ):
        self.coeffs = coeffs
        self.lr_muon = lr_muon
        self.block_size = block_size
        self.pi_steps = pi_steps
        self.safety_divisor = safety_divisor
        self.lr_embed = lr_embed
        self.lr_head = lr_head
        self.beta = beta
        self.wd = wd

        self.muon_params, embed_params, head_params = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "wte" in name:
                embed_params.append(p)
            elif "lm_head" in name:
                head_params.append(p)
            elif p.ndim == 2:
                self.muon_params.append(p)
            else:
                head_params.append(p)

        dev = self.muon_params[0].device
        self.bufs = [torch.zeros_like(p) for p in self.muon_params]
        self.g_probe = torch.Generator(device=dev).manual_seed(seed + 1337)
        self.v_states = []
        for p in self.muon_params:
            cols = max(p.shape[0], p.shape[1])
            v = torch.randn(cols, device=dev, dtype=torch.float32, generator=self.g_probe)
            self.v_states.append(v / v.norm().clamp_min(1e-7))

        self.adam = torch.optim.AdamW(
            [{"params": embed_params, "lr": lr_embed},
             {"params": head_params, "lr": lr_head}],
            betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0,
        )
        self.overshoots: List[float] = []

    @torch.no_grad()
    def step(self, lr_scale: float, step_idx: int) -> Tuple[bool, Optional[int], Optional[float]]:
        self.adam.param_groups[0]["lr"] = self.lr_embed * lr_scale
        self.adam.param_groups[1]["lr"] = self.lr_head * lr_scale
        self.adam.step()

        lr = self.lr_muon * lr_scale
        for idx, (p, buf, v) in enumerate(zip(self.muon_params, self.bufs, self.v_states)):
            if p.grad is None:
                continue
            g = p.grad
            buf.mul_(self.beta).add_(g)
            m = g.add(buf, alpha=self.beta)
            meas = (idx in (0, 2, 12) and step_idx > 0 and step_idx % 25 == 0)
            U, ok, ov, fail_ov = ns_bf16_block_pi_step(
                m, self.coeffs, v, self.g_probe,
                block_size=self.block_size,
                pi_steps=self.pi_steps,
                safety_divisor=self.safety_divisor,
                measure_overshoot=meas,
            )
            if ov is not None:
                self.overshoots.append(ov)
            if not ok:
                return False, idx, fail_ov
            aspect = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
            if self.wd > 0.0:
                p.mul_(1.0 - lr * self.wd)
            p.add_(U.to(p.dtype), alpha=-lr * aspect)
        return True, None, None

    def zero_grad(self):
        self.adam.zero_grad(set_to_none=True)
        for p in self.muon_params:
            p.grad = None


def next_batch(tokens_cpu: torch.Tensor, ptr: int, batch_size: int, seq_len: int, device: torch.device):
    span = batch_size * seq_len
    if ptr + span + 1 >= len(tokens_cpu):
        ptr = 0
    chunk = tokens_cpu[ptr:ptr + span + 1]
    x = chunk[:-1].view(batch_size, seq_len).to(device, dtype=torch.long, non_blocking=True)
    y = chunk[1:].view(batch_size, seq_len).to(device, dtype=torch.long, non_blocking=True)
    return x, y, ptr + span


@torch.no_grad()
def evaluate_val(model: nn.Module, val_cpu: torch.Tensor, batch_size: int, seq_len: int,
                 device: torch.device, n_batches: int = 16) -> float:
    model.eval()
    losses = []
    ptr = 0
    for _ in range(n_batches):
        x, y, ptr = next_batch(val_cpu, ptr, batch_size, seq_len, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        if not torch.isfinite(loss):
            model.train()
            return float("nan")
        losses.append(loss.item())
    model.train()
    return float(sum(losses) / len(losses))


def compute_summary(runs_dict: Dict[str, dict], lrs: List[float], seeds: List[int]) -> dict:
    summary = {}
    for lr in lrs:
        lr_key = f"lr_{lr:.3f}"
        r5_vals, kj_vals, paired_diffs = [], [], []
        r5_fails, kj_fails = 0, 0
        for seed in seeds:
            r5_k = f"R5_e2_10pct_5|lr={lr:.3f}|seed={seed}"
            kj_k = f"KellerJordan_5|lr={lr:.3f}|seed={seed}"
            r5 = runs_dict.get(r5_k)
            kj = runs_dict.get(kj_k)
            if r5 is not None:
                if r5["fail_reason"] is None and r5["final_val_loss"] is not None:
                    r5_vals.append(r5["final_val_loss"])
                else:
                    r5_fails += 1
            if kj is not None:
                if kj["fail_reason"] is None and kj["final_val_loss"] is not None:
                    kj_vals.append(kj["final_val_loss"])
                else:
                    kj_fails += 1
            if (r5 is not None and kj is not None
                    and r5["final_val_loss"] is not None and kj["final_val_loss"] is not None):
                paired_diffs.append(r5["final_val_loss"] - kj["final_val_loss"])
        summary[lr_key] = {
            "lr": lr,
            "n_seeds": len(seeds),
            "R5_completed": len(r5_vals),
            "R5_failed": r5_fails,
            "R5_mean": statistics.mean(r5_vals) if r5_vals else None,
            "R5_std": statistics.stdev(r5_vals) if len(r5_vals) >= 2 else None,
            "R5_vals": r5_vals,
            "KJ_completed": len(kj_vals),
            "KJ_failed": kj_fails,
            "KJ_mean": statistics.mean(kj_vals) if kj_vals else None,
            "KJ_std": statistics.stdev(kj_vals) if len(kj_vals) >= 2 else None,
            "KJ_vals": kj_vals,
            "paired_diff_R5_minus_KJ_mean": statistics.mean(paired_diffs) if paired_diffs else None,
            "paired_diff_R5_minus_KJ_std": statistics.stdev(paired_diffs) if len(paired_diffs) >= 2 else None,
            "paired_diffs_R5_minus_KJ": paired_diffs,
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seeds", type=str, default="20261223,20261224,20261225")
    parser.add_argument("--lrs", type=str, default="0.017,0.020")
    parser.add_argument("--compile", action="store_true", default=True)
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    parser.add_argument("--cache-dir", type=str, default="/tmp/fineweb10b")
    parser.add_argument("--out", type=str, default="/tmp/fineweb_3seed_matched_lr_results.json")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    lrs = [float(x.strip()) for x in args.lrs.split(",") if x.strip()]

    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    train_cpu, val_cpu, vocab_size, dname, sha_map = load_pinned_fineweb(pathlib.Path(args.cache_dir))
    tok_per_step = args.batch_size * args.seq_len * args.grad_accum
    cfg = ModernGPTConfig(vocab_size=vocab_size, seq_len=args.seq_len)

    print("=" * 96, flush=True)
    print(f"GPU: {gpu_name} (sm_{cc[0]}{cc[1]}, {vram_gb:.1f} GB) | PyTorch {torch.__version__} | CUDA {torch.version.cuda}", flush=True)
    print(f"Dataset: {dname} | revision={FINEWEB_REVISION}", flush=True)
    print(f"Steps: {args.steps} | {tok_per_step:,} tok/step -> {args.steps * tok_per_step / 1e6:.3f}M tokens/run", flush=True)
    print(f"Normalizer: Blk4 4-PI + 1.05x safety divisor | LRs={lrs} | Seeds={seeds}", flush=True)
    print("=" * 96, flush=True)

    scheds = build_schedules(device)

    # Compile a single ModernGPT module once and reload per-seed init weights in-place
    raw_model = ModernGPT(cfg).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    model = torch.compile(raw_model) if args.compile else raw_model
    print(f"ModernGPT params: {n_params:,} | compiled={args.compile}", flush=True)

    # Disjoint training-stream offsets per seed (16.384M tokens/run -> stride 20M tokens)
    seed_offsets = {seed: idx * 20_000_000 for idx, seed in enumerate(seeds)}

    results = {
        "hardware": {
            "gpu_name": gpu_name,
            "compute_capability": f"sm_{cc[0]}{cc[1]}",
            "vram_gb": round(vram_gb, 2),
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "dataset": dname,
        "fineweb_revision": FINEWEB_REVISION,
        "fineweb_sha256": sha_map,
        "params": n_params,
        "steps": args.steps,
        "tokens_per_step": tok_per_step,
        "normalizer": {
            "type": "warm_block_subspace_pi",
            "block_size": 4,
            "pi_steps": 4,
            "safety_divisor": 1.05,
        },
        "seeds": seeds,
        "seed_token_offsets": {str(k): v for k, v in seed_offsets.items()},
        "learning_rates": lrs,
        "compiled": args.compile,
        "runs": {},
        "summary": {},
    }

    out_p = pathlib.Path(args.out)

    # Warmup torch.compile once on dummy batch so timing across all 12 runs is uniform
    if args.compile:
        print("Warming up torch.compile graph (1 dummy fwd+bwd)...", flush=True)
        torch.manual_seed(0)
        x_w, y_w, _ = next_batch(train_cpu, 0, args.batch_size, args.seq_len, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss_w = model(x_w, y_w)
        loss_w.backward()
        raw_model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print("torch.compile warmup complete.", flush=True)

    for seed in seeds:
        # Build paired initial weights for this seed
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        init_model = ModernGPT(cfg).to(device)
        init_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}
        del init_model
        start_ptr = seed_offsets[seed]

        for lr_val in lrs:
            for sname in ["KellerJordan_5", "R5_e2_10pct_5"]:
                run_key = f"{sname}|lr={lr_val:.3f}|seed={seed}"
                raw_model.load_state_dict(init_state)
                raw_model.zero_grad(set_to_none=True)
                model.train()

                opt = HybridMuonBlockPI(
                    raw_model,
                    scheds[sname],
                    lr_muon=lr_val,
                    seed=seed,
                    block_size=4,
                    pi_steps=4,
                    safety_divisor=1.05,
                )

                ptr = start_ptr
                fail_reason = None
                fail_step = None
                fail_overshoot = None
                val_hist = []
                warmup = max(20, args.steps // 15)

                torch.cuda.synchronize()
                t0 = time.perf_counter()

                for step in range(args.steps):
                    if step < warmup:
                        lr_scale = (step + 1) / warmup
                    else:
                        prog = (step - warmup) / max(1, args.steps - warmup)
                        lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

                    for _ in range(args.grad_accum):
                        x, y, ptr = next_batch(train_cpu, ptr, args.batch_size, args.seq_len, device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, loss = model(x, y)
                        if not torch.isfinite(loss):
                            fail_reason = "LOSS_NAN"
                            fail_step = step
                            break
                        (loss / args.grad_accum).backward()

                    if fail_reason is not None:
                        break

                    ok, bad_idx, f_ov = opt.step(lr_scale=lr_scale, step_idx=step)
                    opt.zero_grad()
                    if not ok:
                        fail_overshoot = f_ov
                        ov_tag = f"{f_ov:.4f}" if f_ov is not None else "nan"
                        fail_reason = f"NS_BLOWUP(L{bad_idx},ov={ov_tag})"
                        fail_step = step
                        break

                    if (step + 1) % 100 == 0 or step == args.steps - 1:
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - t0
                        vl = evaluate_val(raw_model, val_cpu, args.batch_size, args.seq_len, device, n_batches=16)
                        val_hist.append({
                            "step": step + 1,
                            "elapsed_s": round(elapsed, 2),
                            "val_loss": vl if math.isfinite(vl) else None,
                        })

                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                done_steps = fail_step if fail_step is not None else args.steps
                ms_step = 1000.0 * dt / max(1, done_steps)
                tok_s = (done_steps * tok_per_step) / max(1e-6, dt)
                fin_val = val_hist[-1]["val_loss"] if (val_hist and fail_reason is None) else None
                ov_max = max(opt.overshoots) if opt.overshoots else None
                ov_med = float(np.median(opt.overshoots)) if opt.overshoots else None

                results["runs"][run_key] = {
                    "schedule": sname,
                    "lr": lr_val,
                    "seed": seed,
                    "start_token_offset": start_ptr,
                    "fail_reason": fail_reason,
                    "fail_step": fail_step,
                    "fail_overshoot": fail_overshoot,
                    "final_val_loss": fin_val,
                    "elapsed_s": dt,
                    "ms_per_step": ms_step,
                    "tokens_per_sec": tok_s,
                    "overshoot_med": ov_med,
                    "overshoot_max": ov_max,
                    "val_history": val_hist,
                }
                results["summary"] = compute_summary(results["runs"], lrs, seeds)
                out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

                st = f"{fail_reason} @ {fail_step}" if fail_reason else f"val={fin_val:.4f}"
                ov_s = f" | ov_med={ov_med:.4f}, ov_max={ov_max:.4f}" if ov_med is not None else ""
                print(f"  {run_key:<38} | {st:<26} | {dt:5.1f}s ({ms_step:5.1f} ms/st) | {tok_s:7.0f} tok/s{ov_s}", flush=True)

    print("\n" + "=" * 96, flush=True)
    print("PAIRED 3-SEED MATCHED-LR SUMMARY:", flush=True)
    def fmt(v, signed=False):
        if v is None:
            return "N/A"
        return f"{v:+.4f}" if signed else f"{v:.4f}"
    for lr_key, s in results["summary"].items():
        print(
            f"  {lr_key}: R5={fmt(s['R5_mean'])} +/- {fmt(s['R5_std'])} (n={s['R5_completed']}/{s['n_seeds']}) | "
            f"KJ={fmt(s['KJ_mean'])} +/- {fmt(s['KJ_std'])} (n={s['KJ_completed']}/{s['n_seeds']}) | "
            f"paired (R5-KJ)={fmt(s['paired_diff_R5_minus_KJ_mean'], True)} +/- {fmt(s['paired_diff_R5_minus_KJ_std'])}",
            flush=True,
        )
    print(f"Saved complete 3-seed matched-LR results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
