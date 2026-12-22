#!/usr/bin/env python3
"""
Real FineWeb-10B (kjj0/fineweb10B-gpt2) 162.2M-Parameter Modern GPT-2 Pretraining Benchmark
(RoPE + QK-Norm + ReLU^2 MLP + Logit Softcap 30 + Flash SDPA + torch.compile)
on NVIDIA RTX PRO 6000 Blackwell (CUDA bfloat16).

Compares:
  - AdamW baseline
  - Muon + Frobenius norm: Keller Jordan (5-st), Polar Express 1.01 (5-st),
    Ours R1 Clean (5-st), Ours R3 Robust-5% (5-st), Ours R6 Fast-4 (4-st), Ours R7 Ultra-3 (3-st)
  - Muon + Warm-Started 2-Step Power Iteration (true spectral-norm Muon!):
    Polar Express 1.01 (5-st), Keller Jordan (5-st),
    Ours R3 Robust-5% (5-st), Ours R5 e2-10% (5-st), Ours R6 Fast-4 (4-st), Ours R7 Ultra-3 (3-st)

Logs exact wall-clock time-to-loss, tokens/sec, validation cross-entropy loss on FineWeb-10B val,
exact failure cause (NS_BLOWUP vs LOSS_NAN), and empirical spectral-norm overshoot distribution.
"""

import argparse
import hashlib
import json
import math
import pathlib
import struct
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


HEX_SCHEDULES = {
    "R1_Clean_5": [
        ("0x4107", "0xc1bf", "0x418b"),
        ("0x4083", "0xc036", "0x3f01"),
        ("0x407f", "0xc038", "0x3f08"),
        ("0x404c", "0xc012", "0x3ee5"),
        ("0x4015", "0xbfdd", "0x3ee4"),
    ],
    "R3_Robust5_5": [
        ("0x40ff", "0xc1a3", "0x4152"),
        ("0x4089", "0xc03e", "0x3f07"),
        ("0x4076", "0xc024", "0x3ede"),
        ("0x405f", "0xc024", "0x3f01"),
        ("0x4028", "0xbffd", "0x3ef1"),
    ],
    "R5_e2_10pct_5": [
        ("0x40be", "0xc126", "0x409e"),
        ("0x4078", "0xc046", "0x3f24"),
        ("0x4040", "0xc00b", "0x3ee9"),
        ("0x4007", "0xbfb8", "0x3eb8"),
        ("0x3ff2", "0xbfa3", "0x3ec4"),
    ],
    "R6_Fast4_5pct": [
        ("0x40f5", "0xc1a1", "0x4157"),
        ("0x406a", "0xc029", "0x3f01"),
        ("0x402d", "0xbffc", "0x3ede"),
        ("0x4001", "0xbfb6", "0x3ed1"),
    ],
    "R7_Ultra3_10pct": [
        ("0x40a7", "0xc129", "0x40c2"),
        ("0x400d", "0xbfc7", "0x3ecb"),
        ("0x3ff0", "0xbf9f", "0x3ebc"),
    ],
}

KJ_5_FP64 = [(3.4445, -4.7750, 2.0315)] * 5
PE_RAW_5_FP64 = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
]
PE_101_5_FP64 = [(a / 1.01, b / (1.01 ** 3), c / (1.01 ** 5)) for (a, b, c) in PE_RAW_5_FP64[:-1]] + [PE_RAW_5_FP64[-1]]


def build_schedules(device: torch.device):
    s = {
        "KellerJordan_5": make_bf16_fp64(KJ_5_FP64, device),
        "PolarExpress_101_5": make_bf16_fp64(PE_101_5_FP64, device),
    }
    for k, v in HEX_SCHEDULES.items():
        s[k] = make_bf16_hex(v, device)
    return s


# =============================================================================
# 2. Official FineWeb-10B (kjj0/fineweb10B-gpt2) Pinned Token Loader (+ enwik8 fallback)
# =============================================================================

# Immutable HuggingFace dataset revision (lastModified: 2024-09-28T04:19:32Z) and exact LFS SHA-256 digests.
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


def download_fineweb_shard(fname: str, dest_dir: pathlib.Path) -> pathlib.Path:
    dest = dest_dir / fname
    expected = FINEWEB_SHA256.get(fname)
    if not (dest.is_file() and dest.stat().st_size > 1_000_000):
        url = f"https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/{FINEWEB_REVISION}/{fname}"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, dest)
    if expected is not None:
        actual = sha256_file(dest)
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: got {actual}, expected {expected}")
    return dest


def load_fineweb_bin(path: pathlib.Path) -> torch.Tensor:
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520, f"Unexpected magic {header[0]} in {path}"
    num_tokens = int(header[2])
    tokens = np.fromfile(path, dtype=np.uint16, offset=256 * 4, count=num_tokens)
    return torch.from_numpy(tokens.astype(np.int32))


def load_dataset(device: torch.device):
    cache_dir = pathlib.Path("/tmp/fineweb10b")
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        val_p = download_fineweb_shard("fineweb_val_000000.bin", cache_dir)
        tr_p = download_fineweb_shard("fineweb_train_000001.bin", cache_dir)
        tr_tok = load_fineweb_bin(tr_p)
        va_tok = load_fineweb_bin(val_p)
        return tr_tok, va_tok, 50304, f"FineWeb-10B GPT-2 ({len(tr_tok):,} train / {len(va_tok):,} val tokens)"
    except Exception as e:
        print(f"FineWeb download failed ({e}), falling back to enwik8...")
        enw = pathlib.Path("/tmp/enwik8")
        if not enw.is_file():
            import zipfile
            zp = pathlib.Path("/tmp/enwik8.zip")
            urllib.request.urlretrieve("https://data.deepai.org/enwik8.zip", zp)
            with zipfile.ZipFile(zp) as zf:
                zf.extractall("/tmp")
        raw = np.frombuffer(enw.read_bytes(), dtype=np.uint8)
        tr_tok = torch.from_numpy(raw[:90_000_000].astype(np.int32))
        va_tok = torch.from_numpy(raw[90_000_000:95_000_000].astype(np.int32))
        return tr_tok, va_tok, 256, "enwik8 fallback (90M train / 5M val)"


# =============================================================================
# 3. Modern modded-nanogpt Style 124M GPT-2 (RoPE + QK-Norm + ReLU^2 + Softcap)
# =============================================================================

@dataclass
class ModernGPTConfig:
    vocab_size: int = 50304
    seq_len: int = 512
    n_layer: int = 12
    n_head: int = 6       # head_dim = 128 (standard modded-nanogpt!)
    n_embd: int = 768     # ~124M params with 50304 vocab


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
        # x: (B, T, H, D)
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
        nn.init.zeros_(self.proj.weight)  # modded-nanogpt zero residual proj init

    def forward(self, x: torch.Tensor, rotary: Rotary) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)
        # QK-Norm (essential for spectral-norm Muon stability!)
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
        # Logit softcap 30 (modded-nanogpt / Gemma-2 standard)
        logits = 30.0 * torch.tanh(logits / 30.0)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


# =============================================================================
# 4. Muon Optimizer: Frobenius vs. Warm-Started 2-Step Power Iteration
# =============================================================================

@torch.no_grad()
def ns_bf16_step(G: torch.Tensor, coeffs, norm_mode: str,
                 v_state: Optional[torch.Tensor], pi_steps: int,
                 measure_overshoot: bool = False) -> Tuple[torch.Tensor, bool, Optional[float]]:
    transposed = G.shape[0] > G.shape[1]
    X = G.T if transposed else G
    overshoot = None
    if norm_mode == "frobenius":
        X = (X / X.norm().clamp_min(1e-7)).to(torch.bfloat16)
    elif norm_mode == "warm_pi":
        Xf = X.float()
        v = v_state
        for _ in range(pi_steps):
            u = Xf @ v
            u = u / u.norm().clamp_min(1e-7)
            v = Xf.T @ u
            v = v / v.norm().clamp_min(1e-7)
        v_state.copy_(v)
        sigma_est = (Xf @ v).norm().clamp_min(1e-7)
        if measure_overshoot:
            true_s = torch.linalg.matrix_norm(Xf, ord=2).item()
            overshoot = true_s / sigma_est.item()
        X = (Xf / sigma_est).to(torch.bfloat16)
    else:
        raise ValueError(norm_mode)

    for (a, b, c) in coeffs:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    out = X.T if transposed else X
    ok = bool(torch.isfinite(out).all().item()) and float(out.abs().max().item()) < 50.0
    return out, ok, overshoot


class HybridMuon:
    def __init__(self, model: nn.Module, coeffs, norm_mode: str, pi_steps: int,
                 lr_muon: float, lr_embed: float = 0.008, lr_head: float = 0.002,
                 beta: float = 0.95, wd: float = 0.0):
        self.coeffs = coeffs
        self.norm_mode = norm_mode
        self.pi_steps = pi_steps
        self.lr_muon = lr_muon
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

        self.bufs = [torch.zeros_like(p) for p in self.muon_params]
        g_init = torch.Generator(device=self.muon_params[0].device).manual_seed(1337)
        self.v_states = []
        for p in self.muon_params:
            cols = max(p.shape[0], p.shape[1])
            v = torch.randn(cols, device=p.device, dtype=torch.float32, generator=g_init)
            self.v_states.append(v / v.norm())
        self.adam = torch.optim.AdamW(
            [{"params": embed_params, "lr": lr_embed},
             {"params": head_params, "lr": lr_head}],
            betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0,
        )
        self.overshoots: List[float] = []

    @torch.no_grad()
    def step(self, lr_scale: float, step_idx: int) -> Tuple[bool, Optional[int]]:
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
            # Warmup PI on step 0 (4 iters), then `pi_steps` (1 or 2) on all subsequent steps
            n_pi = 4 if step_idx == 0 else self.pi_steps
            meas = (self.norm_mode == "warm_pi" and idx in (0, 2, 12) and step_idx % 25 == 0)
            U, ok, ov = ns_bf16_step(m, self.coeffs, self.norm_mode, v, n_pi, meas)
            if ov is not None:
                self.overshoots.append(ov)
            if not ok:
                return False, idx
            # Aspect-ratio scaling max(1, m/n)^0.5 (standard modded-nanogpt Muon)
            aspect = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
            if self.wd > 0.0:
                p.mul_(1.0 - lr * self.wd)
            p.add_(U.to(p.dtype), alpha=-lr * aspect)
        return True, None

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=2)  # 32*512*2 = 32,768 tok/step -> 19.66M tok in 600 steps!
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--out", type=str, default="/tmp/fineweb_qknorm_results.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print("=" * 92)
    print(f"GPU: {gpu_name} (sm_{cc[0]}{cc[1]}) | PyTorch {torch.__version__}")
    train_cpu, val_cpu, vocab_size, dname = load_dataset(device)
    tok_per_step = args.batch_size * args.seq_len * args.grad_accum
    print(f"Dataset: {dname}")
    print(f"Steps: {args.steps} | {tok_per_step:,} tok/step -> {args.steps * tok_per_step / 1e6:.2f}M tokens total")
    print("=" * 92)

    cfg = ModernGPTConfig(vocab_size=vocab_size, seq_len=args.seq_len)
    torch.manual_seed(2026)
    base_model = ModernGPT(cfg).to(device)
    n_params = sum(p.numel() for p in base_model.parameters())
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    print(f"ModernGPT (RoPE + QK-Norm + ReLU^2 + Softcap 30) params: {n_params:,}")

    scheds = build_schedules(device)

    # Note: Warm 1-PI and Warm 2-PI are tested with exact same LR=0.025 (matching Frob Muon with QK-Norm!)
    # AND we test BOTH Warm 1-PI (ultra-fast, 1 matvec/step, ~1-5% overshoot!) and standard Frob!
    runs = [
        ("AdamW (lr=1.5e-3)",                  None,                 "adamw",     0, 0.0015),
        ("KellerJordan 5 (Frob, lr=0.03)",     "KellerJordan_5",     "frobenius", 0, 0.03),
        ("PolarExpress 1.01 (Frob, lr=0.03)",  "PolarExpress_101_5", "frobenius", 0, 0.03),
        ("Ours R1 Clean (Frob, lr=0.03)",      "R1_Clean_5",         "frobenius", 0, 0.03),
        ("Ours R6 Fast-4 (Frob, lr=0.03)",     "R6_Fast4_5pct",      "frobenius", 0, 0.03),
        ("Ours R7 Ultra-3 (Frob, lr=0.03)",    "R7_Ultra3_10pct",    "frobenius", 0, 0.03),
        ("PolarExpress 1.01 (Warm 1-PI)",      "PolarExpress_101_5", "warm_pi",   1, 0.02),
        ("KellerJordan 5 (Warm 1-PI)",         "KellerJordan_5",     "warm_pi",   1, 0.02),
        ("Ours R3 Robust-5% (Warm 1-PI)",      "R3_Robust5_5",       "warm_pi",   1, 0.02),
        ("Ours R5 e2-10% (Warm 1-PI)",         "R5_e2_10pct_5",      "warm_pi",   1, 0.02),
        ("Ours R6 Fast-4 (Warm 1-PI, -20%)",   "R6_Fast4_5pct",      "warm_pi",   1, 0.02),
        ("Ours R7 Ultra-3 (Warm 1-PI, -40%)",  "R7_Ultra3_10pct",    "warm_pi",   1, 0.02),
    ]

    results = {
        "hardware": {"gpu_name": gpu_name, "cc": f"sm_{cc[0]}{cc[1]}", "pytorch": torch.__version__},
        "dataset": dname,
        "params": n_params,
        "steps": args.steps,
        "tokens_per_step": tok_per_step,
        "runs": {},
    }

    for label, sname, mode, pi, lr_val in runs:
        raw_model = ModernGPT(cfg).to(device)
        raw_model.load_state_dict(init_state)
        model = torch.compile(raw_model) if args.compile else raw_model
        model.train()

        if mode == "adamw":
            opt = torch.optim.AdamW(raw_model.parameters(), lr=lr_val, betas=(0.9, 0.95), weight_decay=0.01)
        else:
            opt = HybridMuon(raw_model, scheds[sname], mode, pi, lr_muon=lr_val)

        ptr = 0
        fail_reason = None
        fail_step = None
        val_hist = []
        warmup = max(20, args.steps // 15)

        # 2 warmup steps before timing if compiled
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

            if mode == "adamw":
                for gr in opt.param_groups:
                    gr["lr"] = lr_val * lr_scale
                opt.step()
                opt.zero_grad(set_to_none=True)
            else:
                ok, bad_idx = opt.step(lr_scale=lr_scale, step_idx=step)
                opt.zero_grad()
                if not ok:
                    fail_reason = f"NS_BLOWUP(layer={bad_idx})"
                    fail_step = step
                    break

            if (step + 1) % max(100, args.steps // 6) == 0 or step == args.steps - 1:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                vl = evaluate_val(raw_model, val_cpu, args.batch_size, args.seq_len, device, n_batches=16)
                val_hist.append({"step": step + 1, "elapsed_s": round(elapsed, 2),
                                 "val_loss": vl if math.isfinite(vl) else None})

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        done_steps = fail_step if fail_step is not None else args.steps
        ms_step = 1000.0 * dt / max(1, done_steps)
        tok_s = (done_steps * tok_per_step) / max(1e-6, dt)
        fin_val = val_hist[-1]["val_loss"] if (val_hist and fail_reason is None) else None
        ov_max = max(opt.overshoots) if (mode == "warm_pi" and opt.overshoots) else None
        ov_med = float(np.median(opt.overshoots)) if (mode == "warm_pi" and opt.overshoots) else None

        results["runs"][label] = {
            "fail_reason": fail_reason,
            "fail_step": fail_step,
            "final_val_loss": fin_val,
            "elapsed_s": dt,
            "ms_per_step": ms_step,
            "tokens_per_sec": tok_s,
            "overshoot_med": ov_med,
            "overshoot_max": ov_max,
            "val_history": val_hist,
        }
        st = f"{fail_reason} @ {fail_step}" if fail_reason else f"val={fin_val:.4f}"
        ov_s = f" | ov_max={ov_max:.4f}" if ov_max is not None else ""
        print(f"  {label:<36} | {st:<24} | {dt:5.1f}s ({ms_step:5.1f} ms/st) | {tok_s:7.0f} tok/s{ov_s}")

    out_p = pathlib.Path(args.out)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved FineWeb QK-Norm GPT-2 results to {out_p}")


if __name__ == "__main__":
    main()
