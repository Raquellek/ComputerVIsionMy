# 2026_computer_vision/gunsurgalt/diffusion_slm_transformerunet.ipynb

Source notebook: [`2026_computer_vision/gunsurgalt/diffusion_slm_transformerunet.ipynb`](../2026_computer_vision/gunsurgalt/diffusion_slm_transformerunet.ipynb)

# 🧠 Diffusion Small Language Model (dSLM) — TransformerUNet from Scratch

## What is a Diffusion Language Model?

Unlike autoregressive LLMs (GPT-style) that generate text **token-by-token left to right**, a **Diffusion Language Model (dLM)** works through two phases:

- **Forward process**: Corrupt clean text by progressively masking tokens (`[MASK]` tokens replace real tokens at rate `t`)
- **Reverse process**: Learn to **denoise** — predict all masked tokens simultaneously from noisy input

This enables **parallel generation**, **bidirectional context**, and **iterative refinement**.

### Key papers:
- **MDLM** (Masked Diffusion Language Model) — the foundation
- **LLaDA** (2025) — 8B param dLM competitive with LLaMA3 8B
- **SEDD** (ICML 2024 Best Paper) — score entropy discrete diffusion

## Architecture: TransformerUNet

We adapt the UNet design from image diffusion (encoder→bottleneck→decoder with skip connections) to **1D token sequences**:

```
Input tokens → [Embed + Time embed]
    ↓
Encoder: [TransformerBlock × L] → downsample (stride conv)
    ↓
Bottleneck: [TransformerBlock × L_mid]
    ↓
Decoder: [TransformerBlock × L] + skip connections → upsample
    ↓
Output: logits over vocab
```

**Why UNet for text?**
- Skip connections preserve fine-grained token-level info at multiple scales
- Multi-scale representation: local syntax (early layers) ↔ global semantics (bottleneck)
- Analogous to how DDPM UNet captures image details at multiple resolutions

## 1. Setup & Imports

## Cell 3

```python
# Install dependencies
!pip install torch transformers datasets einops tqdm matplotlib datasets
```

## Cell 4

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import math
import numpy as np
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from einops import rearrange, repeat
from transformers import AutoTokenizer
from datasets import load_dataset
import warnings
warnings.filterwarnings('ignore')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {DEVICE}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
```

## 2. Hyperparameters & Config

## Cell 6

```python
class Config:
    tokenizer_name  = 'gpt2'
    vocab_size      = 50257
    mask_token_id   = 50256

    seq_len         = 128
    d_model         = 256
    n_heads         = 8
    d_ff            = 1024
    dropout         = 0.1

    encoder_layers    = [2, 2, 2]
    bottleneck_layers = 4
    decoder_layers    = [2, 2, 2]

    T               = 1000
    batch_size      = 32
    lr              = 2e-4
    n_epochs        = 30
    max_steps       = 30_000
    grad_clip       = 1.0
    warmup_steps    = 500
    n_steps_inf     = 50

cfg = Config()
print('Config loaded.')
```

```markdown

╔══════════════════════════════════════════════════════════════════════════╗
║              TRANSFORMER UNET — DIFFUSION LANGUAGE MODEL                 ║
║                     Forward Pass  (B, L) → (B, L, V)                     ║
╚══════════════════════════════════════════════════════════════════════════╝

  INPUT
  ─────
  x_t  (B, L)   noisy token ids at timestep t
  t    (B,)     diffusion timestep  [1 … T]

  ┌─────────────────────────────────────────────────────────────────────┐
  │  EMBEDDING LAYER                                                    │
  │                                                                     │
  │   x_t ──► TokenEmbed(V→D)  ──┐                                      │
  │                              ├──► ADD ──► Dropout ──► x  (B,L,D)    │
  │   pos ──► PosEmbed(L→D)    ──┘                                      │
  │                                                                     │
  │   t   ──► SinusoidalEmbed ──► MLP(D→4D→D) ──► time_emb  (B,D)       │
  └─────────────────────────────────────────────────────────────────────┘
                          │                  │
                          │ x (B,L,D)        │ time_emb (B,D)
                          │                  │  (broadcast to every block)
                          ▼                  ▼
  ╔═════════════════════════════════════════════════════╗
  ║  ENCODER                                            ║   skip connections
  ║                                                     ║   saved here (↓)
  ║  Scale 0   L=128, D=256                             ║
  ║  ┌─────────────────────────────────────────────┐    ║
  ║  │  TransformerBlock × 2                       │    ║
  ║  │  ┌──────────────────────────────────────┐   │    ║
  ║  │  │  AdaLN(x, time_emb)                  │   │    ║
  ║  │  │    scale,shift = Linear(D → 2D)(t_e) │   │    ║
  ║  │  │    x̂ = LN(x) * (1+scale) + shift     │   │    ║
  ║  │  │  MultiHeadSelfAttention(H=8)         │   │    ║
  ║  │  │  x = x + Attn(x̂)                     │   │    ║
  ║  │  │  x = x + FFN(LN(x))  [D→4D→D, GELU]  │   │    ║
  ║  │  └──────────────────────────────────────┘   │    ║
  ║  └─────────────────────────────────────────────┘    ║
  ║          │  skip_0  (B, 128, D)   ──────────────────╬──────────────┐
  ║          ▼                                          ║              │
  ║  Downsample: Conv1D(stride=2) + LN                  ║              │
  ║          │  (B, 64, D)                              ║              │
  ║          ▼                                          ║              │
  ║  Scale 1   L=64, D=256                              ║              │
  ║  ┌─────────────────────────────────────────────┐    ║              │
  ║  │  TransformerBlock × 2                       │    ║              │
  ║  └─────────────────────────────────────────────┘    ║              │
  ║          │  skip_1  (B, 64, D)    ──────────────────╬──────────┐   │
  ║          ▼                                          ║          │   │
  ║  Downsample: Conv1D(stride=2) + LN                  ║          │   │
  ║          │  (B, 32, D)                              ║          │   │
  ║          ▼                                          ║          │   │
  ║  Scale 2   L=32, D=256                              ║          │   │
  ║  ┌─────────────────────────────────────────────┐    ║          │   │
  ║  │  TransformerBlock × 2                       │    ║          │   │
  ║  └─────────────────────────────────────────────┘    ║          │   │
  ║          │  skip_2  (B, 32, D)    ──────────────────╬──────┐   │   │
  ╚══════════╪══════════════════════════════════════════╝      │   │   │
             │  (B, 32, D)                                     │   │   │
             ▼                                                 │   │   │
  ╔══════════════════════════════════╗                         │   │   │
  ║  BOTTLENECK   L=32, D=256        ║                         │   │   │
  ║                                  ║                         │   │   │
  ║  TransformerBlock × 4            ║                         │   │   │
  ║  (deepest global context)        ║                         │   │   │
  ╚══════════╪═══════════════════════╝                         │   │   │
             │  (B, 32, D)                                     │   │   │
             ▼                                                 │   │   │
  ╔═════════════════════════════════════════════════╗          │   │   │
  ║  DECODER                                        ║          │   │   │
  ║                                                 ║          │   │   │
  ║  Scale 0  (mirror of Enc Scale 2)   L=32        ║          │   │   │
  ║  ┌──────────────────────────────────────────┐   ║          │   │   │
  ║  │  GatedSkipFusion                         │◄──╬──────────┘   │   │
  ║  │    gate = sigmoid(α)                     │   ║  skip_2      │   │
  ║  │    fused = gate*skip + (1-gate)*x_up     │   ║              │   │
  ║  │    out = Linear(2D→D)(cat[x_up, fused])  │   ║              │   │
  ║  │  TransformerBlock × 2                    │   ║              │   │
  ║  └──────────────────────────────────────────┘   ║              │   │
  ║          │  (B, 32, D)                          ║              │   │
  ║          ▼                                      ║              │   │
  ║  Upsample: Interpolate(×2) + Conv1D + LN        ║              │   │
  ║          │  (B, 64, D)                          ║              │   │
  ║          ▼                                      ║              │   │
  ║  Scale 1  (mirror of Enc Scale 1)   L=64        ║              │   │
  ║  ┌──────────────────────────────────────────┐   ║              │   │
  ║  │  GatedSkipFusion                         │◄──╬──────────────┘   │
  ║  │  TransformerBlock × 2                    │   ║  skip_1          │
  ║  └──────────────────────────────────────────┘   ║                  │
  ║          │  (B, 64, D)                          ║                  │
  ║          ▼                                      ║                  │
  ║  Upsample: Interpolate(×2) + Conv1D + LN        ║                  │
  ║          │  (B, 128, D)                         ║                  │
  ║          ▼                                      ║                  │
  ║  Scale 2  (mirror of Enc Scale 0)   L=128       ║                  │
  ║  ┌──────────────────────────────────────────┐   ║                  │
  ║  │  GatedSkipFusion                         │◄──╬──────────────────┘
  ║  │  TransformerBlock × 2                    │   ║  skip_0
  ║  └──────────────────────────────────────────┘   ║
  ╚══════════╪══════════════════════════════════════╝
             │  (B, 128, D)
             ▼
  ┌──────────────────────────────────┐
  │  OUTPUT HEAD                     │
  │  LayerNorm(D)                    │
  │  Linear(D → V)                   │
  │  logits  (B, L, V)               │
  └──────────────────────────────────┘
             │
             ▼

  ╔══════════════════════════════════════════════════════════════════════╗
  ║  TRAINING  (masked diffusion objective)                              ║
  ║                                                                      ║
  ║  1. sample t ~ importance_weighted(1, T)                             ║
  ║  2. mask x_0 tokens w.p. ᾱ_t  →  x_t                                 ║
  ║  3. [50% chance] warm-up pass → x̂_prev  (self-conditioning)          ║
  ║  4. logits = model(x_t, t, x̂_prev)                                   ║
  ║  5. loss = CrossEntropy(logits[masked], x_0[masked])                 ║
  ╚══════════════════════════════════════════════════════════════════════╝

  ╔══════════════════════════════════════════════════════════════════════╗
  ║  INFERENCE  (iterative denoising)                                    ║
  ║                                                                      ║
  ║  x_T = [MASK … MASK]        fully masked start                       ║
  ║                                                                      ║
  ║  for t = T, T-Δ, … 1:                                                ║
  ║    logits = model(x_t, t)                                            ║
  ║    x̂_0   = sample(softmax(logits / τ), top_k=50)                     ║
  ║    conf   = 1 - entropy(p) / log(V)   per token confidence           ║
  ║    remask = Bernoulli(ᾱ_{t-1} · (1 - conf·0.5))                      ║
  ║    x_{t-1} = x̂_0;  x_{t-1}[remask] = [MASK]                          ║
  ║                                                                      ║
  ║  return x_0   ← fully denoised tokens                                ║
  ╚══════════════════════════════════════════════════════════════════════╝


  TRANSFORMER BLOCK (detail)          GATED SKIP FUSION (detail)
  ──────────────────────────          ──────────────────────────
  x (B,L,D)   time_emb (B,D)         x_up (B,L,D)   skip (B,L,D)
       │             │                      │               │
       │    ┌────────┘                      │         α (scalar)
       │    │  AdaLayerNorm                 │         sigmoid(α) = gate
       │    │  scale,shift=Linear(D→2D)     │               │
       │    │  x̂ = LN(x)*(1+s)+sh           ├──────────────►│
       │    └────────────────────►x̂         │    fused = gate·skip
       │                          │         │           +(1-gate)·x_up
       │    ┌─────────────────────┘         │               │
       │    │  MHSA(Q=K=V=x̂, H heads)       └──►cat[x_up, fused]
       │    │  attn_out (B,L,D)                      │
       ├────┤  residual: x = x + attn_out            ▼
       │    │                               Linear(2D → D)
       │    │  LayerNorm(x)                          │
       │    │  FFN: Linear→GELU→Drop→Linear          ▼
       ├────┘  residual: x = x + ffn_out      out (B,L,D)
       │
       ▼
  out (B,L,D)


  PARAMETER COUNT  (d_model=256, seq_len=128, vocab=50257)
  ─────────────────────────────────────────────────────────
  Token + Position embed   50257×256 + 128×256   ≈  13.0M
  Time embed MLP           256→1024→256          ≈   0.5M
  Encoder  (3 scales×2 blocks)                   ≈  12.6M
  Bottleneck (4 blocks)                          ≈   8.4M
  Decoder  (3 scales×2 blocks + fusions)         ≈  13.2M
  Output head              256→50257             ≈  13.0M
  ─────────────────────────────────────────────────────────
  Total                                          ≈  60.7M

## 3. Masking Schedule (Discrete Diffusion)

For **Masked Diffusion Language Models**, the forward process is:

$$q(x_t | x_0) = \text{Mask each token independently with probability } \bar{\alpha}_t$$

We use a **cosine schedule** for the masking rate $\bar{\alpha}_t$.

## Cell 9

```python
def cosine_mask_schedule(T: int, s: float = 0.008):
    """
    Cosine schedule for masking probability.
    alpha_bar[t] = P(token is MASKED at step t)
    alpha_bar[0] ≈ 0, alpha_bar[T] = 1
    """
    steps = T + 1
    t = torch.linspace(0, T, steps)
    # map to [0,1] masking prob via cosine
    alphas_bar = 1 - torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    alphas_bar = alphas_bar / alphas_bar.max()  # normalize to [0, 1]
    return alphas_bar  # shape: (T+1,)


# Build schedule
alphas_bar = cosine_mask_schedule(cfg.T).to(DEVICE)

# Visualize
plt.figure(figsize=(8, 3))
plt.plot(alphas_bar.cpu().numpy())
plt.xlabel('Timestep t')
plt.ylabel('Mask probability ᾱ(t)')
plt.title('Cosine Masking Schedule — forward diffusion')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
print(f'ᾱ at t=0: {alphas_bar[0]:.4f} | t=T//2: {alphas_bar[cfg.T//2]:.4f} | t=T: {alphas_bar[-1]:.4f}')
```

## 4. Forward Diffusion Process

Given clean tokens $x_0$ and timestep $t$, sample noisy $x_t$:

$$x_t^i = \text{[MASK]} \text{ w.p. } \bar{\alpha}_t, \quad x_t^i = x_0^i \text{ otherwise}$$

## Cell 11

```python
def q_sample(x0: torch.Tensor, t: torch.Tensor, alphas_bar: torch.Tensor,
             mask_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Forward diffusion: corrupt x0 at timestep t.

    Args:
        x0:            (B, L) — clean token ids
        t:             (B,)   — timestep indices
        alphas_bar:    (T+1,) — masking probability schedule
        mask_token_id: int    — id of [MASK] token

    Returns:
        xt:      (B, L) — noisy token ids
        mask:    (B, L) — bool, True where token was masked
    """
    B, L = x0.shape
    # masking probability for each sample in the batch
    mask_prob = alphas_bar[t]  # (B,)
    mask_prob = mask_prob.unsqueeze(1).expand(B, L)  # (B, L)

    # sample binary mask
    mask = torch.bernoulli(mask_prob).bool()  # (B, L)

    xt = x0.clone()
    xt[mask] = mask_token_id
    return xt, mask


# Quick sanity check
x0_test = torch.randint(0, 1000, (4, cfg.seq_len))
t_test  = torch.tensor([0, 100, 500, 999])
xt_test, m_test = q_sample(x0_test, t_test, alphas_bar.cpu(), cfg.mask_token_id)
for i, tt in enumerate([0, 100, 500, 999]):
    frac = m_test[i].float().mean().item()
    print(f't={tt:4d} | masked fraction: {frac:.3f} | expected ≈ {alphas_bar[tt]:.3f}')
```

## 5. TransformerUNet Architecture

### Design
```
tokens (B, L) → embed → + time_embed
        ↓
   [Encoder scale 0]  L=64  → skip_0
        ↓ downsample (stride-2 conv1d)
   [Encoder scale 1]  L=32  → skip_1
        ↓ downsample
   [Encoder scale 2]  L=16  → skip_2
        ↓ downsample
   [Bottleneck]       L=8
        ↓ upsample (interpolate)
   [Decoder scale 2]  L=16  ← skip_2 (concat)
        ↓ upsample
   [Decoder scale 1]  L=32  ← skip_1
        ↓ upsample
   [Decoder scale 0]  L=64  ← skip_0
        ↓
   Linear → logits (B, L, V)
```

## Cell 13

```python
# ─── Sinusoidal Time Embedding ─────────────────────────────────────────────
class SinusoidalTimeEmbedding(nn.Module):
    """Encodes diffusion timestep t → vector of dim d_model."""
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (B,) int → (B, d_model)"""
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )  # (half,)
        # t: (B,) → (B, half)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, d_model)
        return self.mlp(emb)  # (B, d_model)
```

## Cell 14

```python
# ─── Transformer Block (1D sequence) ──────────────────────────────────────
class TransformerBlock(nn.Module):
    """
    Pre-LN Transformer block with time-step conditioning via AdaLayerNorm.
    Input: (B, L, d_model), time_emb: (B, d_model)
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Multi-head self-attention
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        # AdaLN: time embedding → scale + shift
        self.ada_ln_proj = nn.Linear(d_model, d_model * 2)  # → (scale, shift)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """
        x:        (B, L, d_model)
        time_emb: (B, d_model)
        returns:  (B, L, d_model)
        """
        # AdaLN conditioning
        scale_shift = self.ada_ln_proj(time_emb)  # (B, 2*d_model)
        scale, shift = scale_shift.chunk(2, dim=-1)  # (B, d_model) each
        scale = scale.unsqueeze(1)   # (B, 1, d_model)
        shift = shift.unsqueeze(1)   # (B, 1, d_model)

        # Self-attention with pre-LN
        h = self.norm1(x) * (1 + scale) + shift
        attn_out, _ = self.attn(h, h, h)
        x = x + attn_out

        # FFN with pre-LN
        x = x + self.ff(self.norm2(x))
        return x
```

## Cell 15

```python
# ─── UNet Scale Modules ────────────────────────────────────────────────────
class UNetScale(nn.Module):
    """A single UNet scale: N TransformerBlocks."""
    def __init__(self, n_blocks: int, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_blocks)
        ])

    def forward(self, x, time_emb):
        for blk in self.blocks:
            x = blk(x, time_emb)
        return x


class Downsample1D(nn.Module):
    """Halve sequence length: (B, L, C) → (B, L//2, C') via strided conv."""
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        # conv1d operates on (B, C, L)
        self.conv = nn.Conv1d(d_in, d_out, kernel_size=3, stride=2, padding=1)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        # x: (B, L, C)
        x = rearrange(x, 'b l c -> b c l')
        x = self.conv(x)
        x = rearrange(x, 'b c l -> b l c')
        return self.norm(x)


class Upsample1D(nn.Module):
    """Double sequence length: (B, L, C) → (B, 2L, C') via interpolation + conv."""
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.conv = nn.Conv1d(d_in, d_out, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        # x: (B, L, C)
        x = rearrange(x, 'b l c -> b c l')
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.conv(x)
        x = rearrange(x, 'b c l -> b l c')
        return self.norm(x)


class SkipFusion(nn.Module):
    """Gated blend instead of blind concat — prevents skip from dominating."""
    def __init__(self, d_model: int):
        super().__init__()
        self.proj  = nn.Linear(d_model * 2, d_model)
        # Learnable gate: starts at 0.5, learns how much skip to use
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_up, x_skip):
        gate = torch.sigmoid(self.alpha)
        # Gated blend before projection
        fused = gate * x_skip + (1 - gate) * x_up
        # Also keep the full concat path for expressiveness
        return self.proj(torch.cat([x_up, fused], dim=-1))
```

## Cell 16

```python
# ─── TransformerUNet ───────────────────────────────────────────────────────
class TransformerUNet(nn.Module):
    """
    Diffusion denoising model for text.

    Given noisy tokens x_t and timestep t, predicts x_0 (the clean tokens).
    Architecture: UNet with Transformer blocks at each scale.

    Shape flow (n_scales=3, seq_len=64):
      Input        : (B, 64, D)
      enc_scales[0]: (B, 64, D)  → skip[0]  → downsample → (B, 32, D)
      enc_scales[1]: (B, 32, D)  → skip[1]  → downsample → (B, 16, D)
      enc_scales[2]: (B, 16, D)  → skip[2]  (NO downsample — last encoder)
      bottleneck   : (B, 16, D)
      dec_scales[0]: upsample → (B, 32, D) + skip[1] → process
      dec_scales[1]: upsample → (B, 64, D) + skip[0] → process
      dec_scales[2]: (B, 64, D) + skip[2 (last enc)] → process  ← NO upsample
      output       : (B, 64, V)
    """
    def __init__(self, cfg: Config):
        super().__init__()
        V = cfg.vocab_size
        D = cfg.d_model
        H = cfg.n_heads
        F = cfg.d_ff
        drop = cfg.dropout
        n_scales = len(cfg.encoder_layers)  # 3
        self.self_cond_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.self_cond_gate  = nn.Parameter(torch.zeros(1))  # starts ignored
        # ── Embeddings ───────────────────────────────────────────────────
        self.token_embed = nn.Embedding(V, D)
        self.pos_embed   = nn.Embedding(cfg.seq_len, D)
        self.time_embed  = SinusoidalTimeEmbedding(D)
        self.embed_drop  = nn.Dropout(drop)

        # ── Encoder ──────────────────────────────────────────────────────
        # n_scales encoder blocks; downsample between all EXCEPT after last
        self.enc_scales  = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i, n_blk in enumerate(cfg.encoder_layers):
            self.enc_scales.append(UNetScale(n_blk, D, H, F, drop))
            if i < n_scales - 1:          # n_scales-1 downsamples total
                self.downsamples.append(Downsample1D(D, D))

        # ── Bottleneck ───────────────────────────────────────────────────
        self.bottleneck = UNetScale(cfg.bottleneck_layers, D, H, F, drop)

        # ── Decoder ──────────────────────────────────────────────────────
        # Mirror of encoder:
        #   dec_scales[0] → upsample first, then fuse skip from enc_scales[-2]
        #   dec_scales[1] → upsample,       fuse skip from enc_scales[-3] (= enc_scales[0])
        #   dec_scales[2] → NO upsample,    fuse skip from enc_scales[-1] (same length as bottleneck)
        #
        # In general: decoder scale i gets skip from encoder scale (n_scales-1-i).
        # Upsample happens for i = 0 .. n_scales-2  (all except the last decoder scale).
        self.dec_scales   = nn.ModuleList()
        self.upsamples    = nn.ModuleList()
        self.skip_fusions = nn.ModuleList()
        for i, n_blk in enumerate(cfg.decoder_layers):
            if i < n_scales - 1:          # upsample for all but the last decoder scale
                self.upsamples.append(Upsample1D(D, D))
            self.skip_fusions.append(SkipFusion(D))   # every decoder scale fuses a skip
            self.dec_scales.append(UNetScale(n_blk, D, H, F, drop))

        # ── Output head ──────────────────────────────────────────────────
        self.out_norm = nn.LayerNorm(D)
        self.out_proj = nn.Linear(D, V)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, xt: torch.Tensor, t: torch.Tensor, x_prev_pred=None) -> torch.Tensor:
        """
        xt: (B, L) — noisy token ids
        t:  (B,)   — diffusion timesteps
        returns logits: (B, L, V)
        """
        B, L = xt.shape
        n_scales = len(self.enc_scales)
        positions = torch.arange(L, device=xt.device).unsqueeze(0).expand(B, -1)

        # Embed tokens + positions
        x = self.token_embed(xt) + self.pos_embed(positions)  # (B, L, D)
        if x_prev_pred is not None:
          gate = torch.sigmoid(self.self_cond_gate)
          x = x + gate * self.self_cond_embed(x_prev_pred)
        x = self.embed_drop(x)

        # Time embedding
        time_emb = self.time_embed(t)  # (B, D)

        # ── Encoder ──────────────────────────────────────────────────────
        # skips[i] has length L >> (2**i)
        # skips[0]: L=64, skips[1]: L=32, skips[2]: L=16
        skips = []
        for i, enc in enumerate(self.enc_scales):
            x = enc(x, time_emb)
            skips.append(x)                    # save AFTER transformer, BEFORE downsample
            if i < len(self.downsamples):      # downsample between scales
                x = self.downsamples[i](x)

        # ── Bottleneck ───────────────────────────────────────────────────
        x = self.bottleneck(x, time_emb)       # still at smallest scale (L=16)

        # ── Decoder ──────────────────────────────────────────────────────
        #   bottleneck: L=16, fuse with skips[2] (L=16) — same length, just add
        #   upsample → L=32, fuse with skips[1]
        #   upsample → L=64, fuse with skips[0]
        up_idx = 0
        for i, (dec, fuse) in enumerate(zip(self.dec_scales, self.skip_fusions)):
            skip_idx = n_scales - 1 - i         # 2, 1, 0
            if i > 0:                            # upsample for i=1,2 (NOT i=0: same length as bottleneck)
                x = self.upsamples[up_idx](x)
                up_idx += 1
            x = fuse(x, skips[skip_idx])        # fuse skip connection
            x = dec(x, time_emb)

        # ── Output ───────────────────────────────────────────────────────
        x = self.out_norm(x)
        logits = self.out_proj(x)               # (B, L, V)
        return logits

    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f'Total params:     {total:,}')
        print(f'Trainable params: {trainable:,}')
        return total
```

## Cell 17

```python
# Instantiate and inspect
model = TransformerUNet(cfg).to(DEVICE)
model.count_params()

# Forward pass sanity check
dummy_xt = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len)).to(DEVICE)
dummy_t  = torch.randint(0, cfg.T, (4,)).to(DEVICE)
with torch.no_grad():
    dummy_logits = model(dummy_xt, dummy_t)
print(f'\nInput shape:  {dummy_xt.shape}')
print(f'Output shape: {dummy_logits.shape}  (B, L, V)')
assert dummy_logits.shape == (4, cfg.seq_len, cfg.vocab_size), "Shape mismatch!"
print('✅ Forward pass OK!')
```

## 6. Training Objective

The training loss is **cross-entropy only over masked positions**:

$$\mathcal{L} = -\mathbb{E}_{t, x_0, x_t} \left[ \sum_{i \in \text{masked}} \log p_\theta(x_0^i \mid x_t, t) \right]$$

The model learns to predict the **original token** at each masked position, conditioned on all visible tokens and the timestep.

```markdown
────────────────────────────────────────────────────────────────────
FUNCTION  diffusion_loss(model, x0, alphas_bar, cfg)
────────────────────────────────────────────────────────────────────

INPUT:
  model       : TransformerUNet — takes (x_t, t, x_prev?) → logits
  x0          : (B, L)   clean token ids from the dataset
  alphas_bar  : (T+1,)   precomputed cosine masking schedule
                          alphas_bar[t] = P(token masked at step t)
  cfg         : Config   hyperparameters

────────────────────────────────────────────────────────────────────
STEP 1 — Sample timesteps
────────────────────────────────────────────────────────────────────

  t ← sample_timesteps_weighted(B, T)
      # shape: (B,)  each value in [1, T]
      # 50% from [1, T//4]  ← easier, cleaner gradients
      # 50% from [1, T]     ← full range for generalization

  WHY NOT t=0?
    alphas_bar[0] ≈ 0.0  →  zero masks  →  zero loss  →  zero gradient
    useless step, skip it

────────────────────────────────────────────────────────────────────
STEP 2 — Forward diffusion: corrupt x0 → x_t
────────────────────────────────────────────────────────────────────

  mask_prob ← alphas_bar[t]          # (B,) — one prob per sample
  mask_prob ← expand to (B, L)       # broadcast over sequence

  mask ← Bernoulli(mask_prob)        # (B, L) bool
          # each token independently flipped to [MASK] w.p. mask_prob

  x_t ← copy of x0
  x_t[mask] ← MASK_TOKEN_ID          # replace masked positions

  CONCRETE EXAMPLE  (B=1, L=8, t=500, ᾱ_500≈0.50):
    x0    = [the, cat, sat, on,   the, mat, eos, pad]
    mask  = [  0,   1,   0,  1,     0,   1,   0,   0]
    x_t   = [the, MSK, sat, MSK, the, MSK, eos, pad]

────────────────────────────────────────────────────────────────────
STEP 3 — Self-conditioning (50% of training steps)
────────────────────────────────────────────────────────────────────

  x_prev ← None

  IF rand() < 0.5:
    WITH no_grad():                   # don't backprop through this
      logits_prev ← model(x_t, t, cond=None)   # (B, L, V)
      x_prev      ← argmax(logits_prev, dim=-1) # (B, L)  rough guess

    # x_prev is now a noisy estimate of x0
    # The main forward pass gets to see this hint

  WHY no_grad()?
    This is just a "hint" input, not part of the loss graph.
    Backpropping through it doubles memory and adds unstable gradients.

────────────────────────────────────────────────────────────────────
STEP 4 — Model forward pass
────────────────────────────────────────────────────────────────────

  logits ← model(x_t, t, cond=x_prev)    # (B, L, V)

  WHAT THE MODEL SEES:
    x_t      — partially masked sequence (context clues)
    t        — how noisy is this? (via sinusoidal + AdaLN)
    x_prev   — my own previous rough guess (optional hint)

  WHAT THE MODEL OUTPUTS:
    logits[b, i, v] = unnormalized score for token v
                      at position i in sample b

────────────────────────────────────────────────────────────────────
STEP 5 — Compute loss ONLY on masked positions
────────────────────────────────────────────────────────────────────

  logits_flat  ← reshape logits  (B, L, V) → (B*L, V)
  targets_flat ← reshape x0      (B, L)    → (B*L,)
  mask_flat    ← reshape mask    (B, L)    → (B*L,)  bool

  # Select only the destroyed positions
  logits_masked  ← logits_flat[mask_flat]    # (M, V)  M = num masked
  targets_masked ← targets_flat[mask_flat]   # (M,)

  loss ← CrossEntropyLoss(logits_masked, targets_masked, reduction='mean')

  WHAT CROSS ENTROPY DOES HERE:
    For each masked position i:
      p_i = softmax(logits_masked[i])          # prob over vocab
      ce_i = -log(p_i[targets_masked[i]])      # how wrong were we?

    loss = mean(ce_i  for all i in masked positions)

  EDGE CASE — what if no tokens were masked?
    Happens when t is very small (t≈1, ᾱ≈0.001)
    mask_flat.sum() == 0  →  return loss=0, skip update
    (extremely rare with importance weighting)

────────────────────────────────────────────────────────────────────
OUTPUT:
  loss    : scalar  — backprop through this
  n_masked: int     — how many positions contributed (for logging)
────────────────────────────────────────────────────────────────────

## Cell 20

```python
def sample_timesteps(B, T, device, low_t_bias=0.5):
    """
    Sample t with bias toward low timesteps where gradients are informative.
    low_t_bias=0.5 means half the batch uses t in [1, T//4].
    """
    if torch.rand(1) < low_t_bias:
        t = torch.randint(1, T // 4 + 1, (B,), device=device)
    else:
        t = torch.randint(1, T + 1, (B,), device=device)
    return t
```

## Cell 21

```python
# def diffusion_loss(
#     model: nn.Module,
#     x0: torch.Tensor,
#     alphas_bar: torch.Tensor,
#     cfg: Config,
# ) -> tuple[torch.Tensor, int]:
#     """
#     Masked diffusion training loss with self-conditioning.

#     Args:
#         model      : TransformerUNet — signature (x_t, t, cond=None) -> logits (B, L, V)
#         x0         : (B, L)  clean token ids
#         alphas_bar : (T+1,)  cosine masking schedule
#         cfg        : Config  hyperparameters

#     Returns:
#         loss     : scalar tensor — call .backward() on this
#         n_masked : int — number of positions that contributed (for logging)
#     """
#     B, L = x0.shape
#     device = x0.device

#     t = sample_timesteps(B, cfg.T, device)

#     x_t, mask = q_sample(x0, t, alphas_bar, cfg.mask_token_id)

#     mask_flat = mask.reshape(-1)
#     n_masked = int(mask_flat.sum().item())

#     if n_masked == 0:
#         return torch.zeros((), device=device, dtype=torch.float32, requires_grad=True), 0

#     # Self-conditioning
#     x_prev_pred = None
#     if getattr(cfg, "self_condition", True) and torch.rand(()) < 0.5:
#         with torch.no_grad():
#             logits_prev = model(x_t, t, x_prev_pred=None)
#             x_prev_pred = logits_prev.argmax(dim=-1)

#     logits = model(x_t, t, x_prev_pred=x_prev_pred)

#     V = logits.shape[-1]

#     logits_flat  = logits.reshape(B * L, V)
#     targets_flat = x0.reshape(B * L)

#     loss = F.cross_entropy(
#         logits_flat[mask_flat],
#         targets_flat[mask_flat],
#         reduction="mean"
#     )

#     return loss, n_masked
```

## Cell 22

```python
def diffusion_loss(model, x0, alphas_bar, cfg):
    """
    Masked diffusion loss: CE + SNR weighting + masked=0 баталгаа.
    """
    import torch.nn as nn
    device = x0.device
    B, L = x0.shape

    # STEP 1: t сонголт
    t = sample_timesteps(B, cfg.T, device)

    # STEP 2: Урагш диффузи
    mask_prob = alphas_bar[t].unsqueeze(1).expand(B, L)
    mask      = torch.bernoulli(mask_prob).bool()

    # Batch бүрт дор хаяж 1 маск байна
    no_mask = ~mask.any(dim=1)
    if no_mask.any():
        rand_pos = torch.randint(0, L, (no_mask.sum(),), device=device)
        mask[no_mask, rand_pos] = True

    x_t = x0.clone()
    x_t[mask] = cfg.mask_token_id
    n_masked = int(mask.sum().item())

    # STEP 3: Self-conditioning (50%)
    x_prev = None
    if torch.rand(1) < 0.5:
        with torch.no_grad():
            x_prev = model(x_t, t).argmax(dim=-1)

    # STEP 4: Forward pass
    logits = model(x_t, t, x_prev)

    # STEP 5: SNR жин
    ab    = alphas_bar[t].clamp(1e-5, 1 - 1e-5)
    snr_w = ((1.0 - ab) / ab).clamp(max=5.0)
    snr_w = snr_w / snr_w.mean().clamp(min=1e-8)

    # STEP 6: Label smoothing CE — зөвхөн маскдсан байрлалд
    ce_fn    = nn.CrossEntropyLoss(label_smoothing=0.1, reduction='none')
    loss_all = ce_fn(
        logits.reshape(B * L, -1),
        x0.reshape(B * L)
    ).reshape(B, L)

    per_sample = (loss_all * mask.float()).sum(1) / mask.float().sum(1).clamp(1)
    loss = (per_sample * snr_w).mean()

    return loss, n_masked
```

## 7. Dataset — TinyStories

## Cell 24

```python
class TextDataset(Dataset):
    """
    Chunks a token stream into fixed-length sequences.
    """
    def __init__(self, token_ids: torch.Tensor, seq_len: int):
        self.seq_len = seq_len
        # Trim to multiple of seq_len
        n = (len(token_ids) // seq_len) * seq_len
        self.data = token_ids[:n].reshape(-1, seq_len)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
tokenizer.pad_token = tokenizer.eos_token

# Load TinyStories
print('Loading TinyStories...')
raw = load_dataset('roneneldan/TinyStories', split='train')[:30000]
text = ' '.join(raw['text'])

# Tokenize
print('Tokenizing...')
token_ids = tokenizer.encode(text, return_tensors='pt').squeeze()
print(f'Total tokens: {len(token_ids):,}')

# Build dataset
train_ds = TextDataset(token_ids, cfg.seq_len)
train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                      num_workers=0, pin_memory=False)

print(f'Dataset: {len(train_ds):,} sequences × {cfg.seq_len} tokens')
print(f'Batches per epoch: {len(train_dl):,}')
```

## 8. Optimizer, LR Schedule & Training Loop

## Cell 26

```python
def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / max(1, warmup_steps)
        progress = float(current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=cfg.lr,
    betas=(0.9, 0.95),
    weight_decay=0.01
)
cfg.warmup_steps = 2000

total_steps = 60000
scheduler   = get_cosine_schedule_with_warmup(optimizer, cfg.warmup_steps, total_steps)

print(f'Total training steps: {total_steps:,}')
print(f'Warmup steps:         {cfg.warmup_steps}')
```

## Cell 27

```python
# ─── Training Loop ─────────────────────────────────────────────────────────
train_losses = []
global_step  = 0

model.train()
print('Starting training...\n')

for epoch in range(cfg.n_epochs):
    epoch_loss = 0.0
    n_batches  = 0
    pbar = tqdm(train_dl, desc=f'Epoch {epoch+1}/{cfg.n_epochs}', leave=True)

    for batch in pbar:
        if global_step >= cfg.max_steps:
            break

        x0 = batch.to(DEVICE)  # (B, L)

        loss, n_masked = diffusion_loss(model, x0, alphas_bar, cfg)

        # ── хэт цөөн masked → skip, zero_grad хийхгүй ──────────────────
        if n_masked < 10:
            continue

        optimizer.zero_grad()   # ← skip-ийн ДАРАА байх ёстой
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        epoch_loss += loss_val
        n_batches  += 1
        global_step += 1

        train_losses.append(loss_val)
        lr_now = scheduler.get_last_lr()[0]
        pbar.set_postfix(loss=f'{loss_val:.4f}', lr=f'{lr_now:.2e}',
                         masked=int(n_masked))

    avg = epoch_loss / max(n_batches, 1)
    print(f'Epoch {epoch+1} avg loss: {avg:.4f} | steps: {global_step}')

    if global_step >= cfg.max_steps:
        print('Reached max_steps, stopping.')
        break

print('Training complete!')
```

## 9. Training Curve

## Cell 29

```python
# Smooth and plot the training loss
def smooth(y, w=50):
    return np.convolve(y, np.ones(w)/w, mode='valid')

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# Raw loss
axes[0].plot(train_losses, alpha=0.3, color='steelblue', linewidth=0.8, label='raw')
if len(train_losses) > 50:
    axes[0].plot(smooth(train_losses), color='navy', linewidth=1.8, label='smoothed')
axes[0].set_xlabel('Training Step')
axes[0].set_ylabel('Cross-Entropy Loss')
axes[0].set_title('Training Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss in log scale
axes[1].semilogy(train_losses, alpha=0.3, color='tomato', linewidth=0.8, label='raw')
if len(train_losses) > 50:
    axes[1].semilogy(smooth(train_losses), color='darkred', linewidth=1.8, label='smoothed')
axes[1].set_xlabel('Training Step')
axes[1].set_ylabel('Loss (log)')
axes[1].set_title('Training Loss (log scale)')
axes[1].legend()
axes[1].grid(True, alpha=0.3, which='both')

plt.tight_layout()
plt.show()
print(f'Final loss: {train_losses[-1]:.4f} | Min loss: {min(train_losses):.4f}')
```

## 10. Reverse Diffusion — Sampling

At inference, we start with **all tokens masked** and iteratively denoise:

1. Start: $x_T = [\text{MASK}]^L$
2. For $t = T, T-1, \ldots, 1$:
   - Get logits $p_\theta(x_0 | x_t, t)$
   - Sample candidate tokens from the logits
   - **Re-mask** tokens with probability $\bar{\alpha}_{t-1}$ (anneal the noise)
   - Keep confident (low-entropy) predictions unmasked
3. Output $x_0$

## Cell 31

```python
@torch.no_grad()
def sample(
    model: TransformerUNet,
    cfg: Config,
    alphas_bar: torch.Tensor,
    n_samples: int = 4,
    n_steps: int = None,
    temperature: float = 1.0,
    top_k: int = 50,
    verbose: bool = False,
) -> torch.Tensor:
    """
    Ancestral sampling from the diffusion SLM.

    Returns:
        tokens: (n_samples, L) — generated token ids
    """
    model.eval()
    n_steps = n_steps or cfg.n_steps_inf
    L = cfg.seq_len
    device = next(model.parameters()).device

    # Timestep schedule for inference (uniform spacing)
    t_seq = torch.linspace(cfg.T, 1, n_steps).long()

    # Start from fully masked sequence
    x = torch.full((n_samples, L), cfg.mask_token_id, dtype=torch.long, device=device)

    for i, t_val in enumerate(t_seq):
        t_prev = t_seq[i + 1] if i + 1 < len(t_seq) else torch.tensor(0)
        t_batch = t_val.expand(n_samples).to(device)

        # Predict clean tokens
        logits = model(x, t_batch)  # (B, L, V)

        # Temperature scaling
        logits = logits / temperature

        # Top-k filtering
        if top_k > 0:
            v, _ = torch.topk(logits, top_k, dim=-1)
            logits[logits < v[..., -1:]] = float('-inf')

        # Sample from posterior
        probs = F.softmax(logits, dim=-1)  # (B, L, V)
        x_pred = torch.multinomial(
            probs.reshape(-1, cfg.vocab_size),
            num_samples=1
        ).reshape(n_samples, L)  # (B, L)

        # Masking rate at t_prev
        mask_prob_prev = alphas_bar[t_prev.item() if t_prev.dim() == 0 else t_prev[0].item()]

        # Confidence-based unmasking: keep tokens where model is confident
        # Entropy of predictions (lower = more confident)
        entropy = -(probs * (probs + 1e-9).log()).sum(-1)  # (B, L)
        max_entropy = math.log(cfg.vocab_size)
        confidence = 1.0 - entropy / max_entropy  # (B, L), high = confident

        # Re-mask tokens stochastically, biased by confidence
        remask_prob = mask_prob_prev * (1.0 - confidence * 0.5)  # modulate by confidence
        remask = torch.bernoulli(remask_prob.clamp(0, 1)).bool()

        # Update: use prediction, then re-mask uncertain tokens
        x = x_pred
        x[remask] = cfg.mask_token_id

        if verbose and (i % (n_steps // 5) == 0):
            n_masked = (x == cfg.mask_token_id).float().mean().item()
            print(f'  Step {i+1:3d}/{n_steps} | t={t_val.item():4d} | masked: {n_masked:.3f}')

    return x


print('Sampling function defined.')
```

## Cell 32

```python
# Generate samples
print('Generating samples...\n')
generated = sample(
    model, cfg, alphas_bar,
    n_samples=4,
    n_steps=cfg.n_steps_inf,
    temperature=0.9,
    top_k=50,
    verbose=True
)

print('\n' + '='*60)
print('GENERATED SAMPLES')
print('='*60)
for i, seq in enumerate(generated):
    # Replace mask tokens with <MASK> in decode
    ids = seq.tolist()
    text = tokenizer.decode([tok for tok in ids if tok != cfg.mask_token_id],
                             skip_special_tokens=True)
    remaining_masks = ids.count(cfg.mask_token_id)
    print(f'\n[Sample {i+1}] (remaining masks: {remaining_masks})')
    print(text[:300])
```

## 11. Conditional Generation (Prefix Infilling)

A key advantage of diffusion LMs: **arbitrary conditioning**. Given a prefix, fill in the rest.

## Cell 34

```python
@torch.no_grad()
def infill(
    model: TransformerUNet,
    cfg: Config,
    alphas_bar: torch.Tensor,
    prefix: str,
    n_steps: int = 40,
    temperature: float = 1.0,
) -> str:
    """
    Given a prefix string, complete the sequence.
    """
    model.eval()
    device = next(model.parameters()).device
    L = cfg.seq_len

    # Tokenize prefix
    prefix_ids = tokenizer.encode(prefix)
    prefix_len = min(len(prefix_ids), L)
    prefix_ids = prefix_ids[:prefix_len]

    # Build initial x: prefix + MASK tokens
    x = torch.full((1, L), cfg.mask_token_id, dtype=torch.long, device=device)
    x[0, :prefix_len] = torch.tensor(prefix_ids, device=device)

    # Mask indicating which positions are FIXED (prefix)
    fixed = torch.zeros(1, L, dtype=torch.bool, device=device)
    fixed[0, :prefix_len] = True

    t_seq = torch.linspace(cfg.T, 1, n_steps).long()

    for i, t_val in enumerate(t_seq):
        t_prev = t_seq[i + 1] if i + 1 < len(t_seq) else torch.tensor(0)
        t_batch = t_val.unsqueeze(0).to(device)

        logits = model(x, t_batch)  # (1, L, V)
        logits = logits / temperature

        probs = F.softmax(logits, dim=-1)
        x_pred = torch.multinomial(
            probs.reshape(-1, cfg.vocab_size), 1
        ).reshape(1, L)

        # Re-mask non-fixed positions
        mask_prob_prev = alphas_bar[t_prev.item() if t_prev.dim()==0 else 0].item()
        entropy = -(probs * (probs + 1e-9).log()).sum(-1)
        confidence = 1.0 - entropy / math.log(cfg.vocab_size)
        remask_prob = mask_prob_prev * (1.0 - confidence * 0.5)
        remask = torch.bernoulli(remask_prob.clamp(0,1)).bool()

        x = x_pred
        x[remask & ~fixed] = cfg.mask_token_id  # only remask non-fixed positions
        x[fixed] = torch.tensor(prefix_ids + [cfg.mask_token_id]*(prefix_len-len(prefix_ids)),
                                device=device)[:prefix_len]  # restore prefix always

    result = tokenizer.decode(
        [t for t in x[0].tolist() if t != cfg.mask_token_id],
        skip_special_tokens=True
    )
    return result


# Test infilling
prefixes = [
    "The story of",
    "In the year 1900, a little boy",
    "Science is the ",
]

print('CONDITIONAL GENERATION (PREFIX INFILLING)')
print('='*60)
for p in prefixes:
    result = infill(model, cfg, alphas_bar, p, n_steps=30, temperature=0.85)
    print(f'\nPrefix: "{p}"')
    print(f'Output: {result}')
```

## 12. Visualize the Denoising Process

## Cell 36

```python
@torch.no_grad()
def visualize_denoising(model, cfg, alphas_bar, n_steps=20):
    """Show token predictions at each denoising step."""
    model.eval()
    device = next(model.parameters()).device
    L = cfg.seq_len

    x = torch.full((1, L), cfg.mask_token_id, dtype=torch.long, device=device)
    t_seq = torch.linspace(cfg.T, 1, n_steps).long()

    mask_fracs = []
    step_labels = []

    for i, t_val in enumerate(t_seq):
        t_prev = t_seq[i+1] if i+1 < len(t_seq) else torch.tensor(0)
        t_batch = t_val.unsqueeze(0).to(device)

        logits = model(x, t_batch)
        probs   = F.softmax(logits / 0.9, dim=-1)
        x_pred  = torch.multinomial(probs.reshape(-1, cfg.vocab_size), 1).reshape(1, L)

        mask_prob_prev = alphas_bar[t_prev.item() if t_prev.dim()==0 else 0].item()
        entropy    = -(probs * (probs + 1e-9).log()).sum(-1)
        confidence = 1.0 - entropy / math.log(cfg.vocab_size)
        remask_prob = (mask_prob_prev * (1.0 - confidence * 0.5)).clamp(0, 1)
        remask = torch.bernoulli(remask_prob).bool()

        x = x_pred
        x[remask] = cfg.mask_token_id

        frac = (x == cfg.mask_token_id).float().mean().item()
        mask_fracs.append(frac)
        step_labels.append(t_val.item())

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Masked fraction over time
    axes[0].plot(list(range(n_steps)), mask_fracs, 'o-', color='steelblue', linewidth=2)
    axes[0].set_xlabel('Denoising step')
    axes[0].set_ylabel('Fraction still masked')
    axes[0].set_title('Reverse Diffusion: Unmasking Progress')
    axes[0].invert_xaxis()
    axes[0].grid(True, alpha=0.3)

    # Final token distribution (top-20 token ids)
    token_ids = x[0].cpu().numpy()
    valid_ids = token_ids[token_ids != cfg.mask_token_id]
    unique, counts = np.unique(valid_ids, return_counts=True)
    top_idx = np.argsort(counts)[-20:]
    axes[1].barh([tokenizer.decode([int(u)]) for u in unique[top_idx]],
                 counts[top_idx], color='steelblue')
    axes[1].set_xlabel('Count')
    axes[1].set_title('Top-20 Generated Tokens')
    axes[1].grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.show()


visualize_denoising(model, cfg, alphas_bar, n_steps=cfg.n_steps_inf)
```

## 13. Model Checkpoint Save/Load

## Cell 38

```python
import os

# Save checkpoint
checkpoint = {
    'model_state': model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'config': vars(cfg),
    'train_losses': train_losses,
    'global_step': global_step,
    'alphas_bar': alphas_bar.cpu(),
}
ckpt_path = 'diffusion_slm_checkpoint.pt'
torch.save(checkpoint, ckpt_path)
size_mb = os.path.getsize(ckpt_path) / 1e6
print(f'Checkpoint saved: {ckpt_path} ({size_mb:.1f} MB)')

# Load checkpoint (example)
def load_checkpoint(path, cfg, device):
    ckpt = torch.load(path, map_location=device)
    m = TransformerUNet(cfg).to(device)
    m.load_state_dict(ckpt['model_state'])
    ab = ckpt['alphas_bar'].to(device)
    print(f'Loaded checkpoint from step {ckpt["global_step"]} | final loss {ckpt["train_losses"][-1]:.4f}')
    return m, ab

# model, alphas_bar = load_checkpoint(ckpt_path, cfg, DEVICE)  # uncomment to reload
```

## 14. Architecture Summary & Extensions

### What we built

| Component | Details |
|---|---|
| **Diffusion type** | Masked Diffusion LM (MDLM) |
| **Forward process** | Cosine masking schedule |
| **Architecture** | TransformerUNet (3-scale encoder/decoder) |
| **Time conditioning** | Sinusoidal + AdaLayerNorm in every block |
| **Skip connections** | Concat + project at each decoder scale |
| **Training objective** | Cross-entropy on masked positions |
| **Sampling** | Confidence-based iterative unmasking |
| **Conditioning** | Prefix infilling (fixed tokens) |

### Scaling Up (LLaDA-style)
To scale this to a production dLM:
1. **Larger vocab/model**: 1B+ params, 32k vocab
2. **RoPE positional embeddings** instead of learned
3. **Flash Attention** for long sequences
4. **Absorbing diffusion** (SEDD) for better perplexity
5. **Self-conditioning**: pass previous prediction $\hat{x}_0$ back as input
6. **Hybrid AR+Diffusion** (MDLM + GPT) for speed

### Advantages over AR LLMs
- ✅ Parallel generation (faster at inference)
- ✅ Bidirectional context (better for understanding)
- ✅ Flexible conditioning (fill any span, not just prefix)
- ✅ No reversal curse
- ❌ More training steps needed
- ❌ Multi-step inference vs single-pass AR

## Cell 40

```python
# Final summary
total = sum(p.numel() for p in model.parameters())
print('='*55)
print('   DIFFUSION SLM — TransformerUNet Summary')
print('='*55)
print(f'  Vocab size:         {cfg.vocab_size:,}')
print(f'  Sequence length:    {cfg.seq_len}')
print(f'  d_model:            {cfg.d_model}')
print(f'  n_heads:            {cfg.n_heads}')
print(f'  UNet scales:        {len(cfg.encoder_layers)}')
print(f'  Total parameters:   {total:,}')
print(f'  Diffusion steps T:  {cfg.T}')
print(f'  Inference steps:    {cfg.n_steps_inf}')
print(f'  Training steps:     {global_step:,}')
print(f'  Final loss:         {train_losses[-1]:.4f}')
print('='*55)
```

## Cell 41

```python
@torch.no_grad()
def evaluate(model, tokenizer, alphas_bar, cfg, n_val_texts=500, batch_size=32):
    """
    Validation: CE loss + token accuracy at t = T//2 (≈50% masked).
    Returns dict with loss, accuracy, perplexity.
    """
    model.eval()
    device = next(model.parameters()).device

    # Load a small validation split
    from datasets import load_dataset
    raw_val = load_dataset('roneneldan/TinyStories', split='validation')[:n_val_texts]
    text_val = ' '.join(raw_val['text'])
    ids_val  = tokenizer.encode(text_val, return_tensors='pt').squeeze()

    # Build dataset
    val_ds = TextDataset(ids_val, cfg.seq_len)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    t_fixed = torch.tensor(cfg.T // 2)  # evaluate at 50% masking

    total_loss, total_correct, total_masked = 0.0, 0, 0

    for x0 in tqdm(val_dl, desc='Evaluating', leave=False):
        x0 = x0.to(device)
        B  = x0.size(0)
        t  = t_fixed.expand(B).to(device)

        # Forward diffusion
        mask_prob = alphas_bar[t[0]].item()
        mask      = torch.bernoulli(
            torch.full((B, cfg.seq_len), mask_prob, device=device)
        ).bool()
        # guarantee at least 1 mask per sample
        no_mask = ~mask.any(dim=1)
        if no_mask.any():
            mask[no_mask, 0] = True

        x_t = x0.clone()
        x_t[mask] = cfg.mask_token_id

        logits = model(x_t, t)                       # (B, L, V)

        # Loss — only masked
        flat_logits  = logits.reshape(-1, cfg.vocab_size)
        flat_targets = x0.reshape(-1)
        flat_mask    = mask.reshape(-1)

        loss = F.cross_entropy(
            flat_logits[flat_mask], flat_targets[flat_mask], reduction='sum'
        )
        preds   = flat_logits[flat_mask].argmax(-1)
        correct = (preds == flat_targets[flat_mask]).sum().item()

        total_loss    += loss.item()
        total_correct += correct
        total_masked  += flat_mask.sum().item()

    avg_loss = total_loss / max(total_masked, 1)
    accuracy = total_correct / max(total_masked, 1)
    ppl      = math.exp(min(avg_loss, 20))   # cap to avoid overflow

    print(f'\n📊 Validation Results (t = T//2)')
    print(f'  CE Loss:   {avg_loss:.4f}')
    print(f'  PPL:       {ppl:.2f}')
    print(f'  Accuracy:  {accuracy*100:.2f}%  ({total_correct:,}/{total_masked:,} masked tokens)')
    return {'loss': avg_loss, 'ppl': ppl, 'accuracy': accuracy}


val_metrics = evaluate(model, tokenizer, alphas_bar, cfg, n_val_texts=200)
```

## Cell 42

```python
@torch.no_grad()
def eval_across_timesteps(model, val_x0, alphas_bar, cfg, n_ts=20):
    """
    Compute CE loss at n_ts evenly spaced timesteps.
    val_x0: (N, L) tensor of clean tokens from validation set.
    """
    model.eval()
    device = next(model.parameters()).device
    ts     = torch.linspace(1, cfg.T, n_ts).long()
    losses = []

    for t_val in tqdm(ts, desc='Eval timesteps', leave=False):
        B = min(64, len(val_x0))
        x0 = val_x0[:B].to(device)
        t  = t_val.expand(B).to(device)

        mask_prob = alphas_bar[t_val].item()
        mask = torch.bernoulli(
            torch.full((B, cfg.seq_len), mask_prob, device=device)
        ).bool()
        no_mask = ~mask.any(dim=1)
        if no_mask.any():
            mask[no_mask, 0] = True

        x_t = x0.clone()
        x_t[mask] = cfg.mask_token_id

        logits = model(x_t, t)
        flat_l = logits.reshape(-1, cfg.vocab_size)
        flat_t = x0.reshape(-1)
        flat_m = mask.reshape(-1)
        loss   = F.cross_entropy(flat_l[flat_m], flat_t[flat_m]).item()
        losses.append(loss)

    ts_np    = ts.numpy()
    mask_pct = (alphas_bar[ts] * 100).cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].plot(ts_np, losses, 'o-', color='steelblue', linewidth=2)
    axes[0].set_xlabel('Timestep t')
    axes[0].set_ylabel('CE Loss')
    axes[0].set_title('Loss vs. Noise Level (timestep)')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(mask_pct, losses, 'o-', color='tomato', linewidth=2)
    axes[1].set_xlabel('Masking rate ᾱ(t)  [%]')
    axes[1].set_ylabel('CE Loss')
    axes[1].set_title('Loss vs. Masking Rate')
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Model Difficulty Curve — harder at higher noise', y=1.01)
    plt.tight_layout()
    plt.show()

    best_t = ts_np[int(np.argmin(losses))]
    print(f'Хамгийн бага loss: {min(losses):.4f} @ t={best_t}')
    return ts_np, losses


# Build small validation tensor
raw_val_small = load_dataset('roneneldan/TinyStories', split='validation')[:100]
_text = ' '.join(raw_val_small['text'])
_ids  = tokenizer.encode(_text, return_tensors='pt').squeeze()
val_x0 = TextDataset(_ids, cfg.seq_len).data  # (N, L)

ts_vals, ts_losses = eval_across_timesteps(model, val_x0, alphas_bar, cfg)
```

## Cell 43

```python
def apply_top_p(logits: torch.Tensor, p: float = 0.9) -> torch.Tensor:
    """
    Nucleus filtering: хуримтлагдсан магадлал p-ээс давсан токенуудыг -inf болгоно.
    logits: (B*L, V) эсвэл (B, L, V)
    """
    shape = logits.shape
    logits = logits.reshape(-1, shape[-1])

    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # p-ээс давсан эхний токен болон түүнээс цааших бүгдийг хасна
    remove = cum_probs - F.softmax(sorted_logits, dim=-1) > p
    sorted_logits[remove] = float('-inf')

    # Эх байрлалд буцаах
    logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)
    return logits.reshape(shape)


@torch.no_grad()
def sample_advanced(
    model, cfg, alphas_bar,
    n_samples=4, n_steps=None,
    decoding='top_k',    # 'greedy' | 'top_k' | 'top_p'
    temperature=1.0,
    top_k=50,
    top_p=0.9,
    verbose=False,
):
    """
    Сайжруулсан sampling — greedy / top_k / top_p сонголттой.
    """
    model.eval()
    n_steps = n_steps or cfg.n_steps_inf
    L       = cfg.seq_len
    device  = next(model.parameters()).device

    t_seq = torch.linspace(cfg.T, 1, n_steps).long()
    x     = torch.full((n_samples, L), cfg.mask_token_id, dtype=torch.long, device=device)

    for i, t_val in enumerate(t_seq):
        t_prev  = t_seq[i + 1] if i + 1 < len(t_seq) else torch.tensor(0)
        t_batch = t_val.expand(n_samples).to(device)

        logits = model(x, t_batch) / max(temperature, 1e-5)  # (B, L, V)

        if decoding == 'greedy':
            x_pred = logits.argmax(dim=-1)
        elif decoding == 'top_k':
            if top_k > 0:
                v, _ = torch.topk(logits, top_k, dim=-1)
                logits[logits < v[..., -1:]] = float('-inf')
            probs  = F.softmax(logits, dim=-1)
            x_pred = torch.multinomial(probs.reshape(-1, cfg.vocab_size), 1).reshape(n_samples, L)
        elif decoding == 'top_p':
            logits = apply_top_p(logits, p=top_p)
            probs  = F.softmax(logits, dim=-1)
            x_pred = torch.multinomial(probs.reshape(-1, cfg.vocab_size), 1).reshape(n_samples, L)
        else:
            raise ValueError(f'Unknown decoding: {decoding}')

        # Re-masking with confidence
        probs_for_conf = F.softmax(model(x, t_batch) / max(temperature, 1e-5), dim=-1)
        mask_prob_prev = alphas_bar[t_prev.item() if t_prev.dim()==0 else t_prev[0].item()]
        entropy    = -(probs_for_conf * (probs_for_conf + 1e-9).log()).sum(-1)
        confidence = 1.0 - entropy / math.log(cfg.vocab_size)
        remask     = torch.bernoulli(
            (mask_prob_prev * (1.0 - confidence * 0.5)).clamp(0, 1)
        ).bool()

        x = x_pred
        x[remask] = cfg.mask_token_id

        if verbose and i % max(1, n_steps // 5) == 0:
            frac = (x == cfg.mask_token_id).float().mean().item()
            print(f'  step {i+1:3d}/{n_steps} | masked={frac:.3f}')

    return x


# ── Гурван аргыг харьцуулах ──────────────────────────────────────────────
print('='*65)
print('  DECODING ХАРЬЦУУЛАЛТ  (greedy  |  top_k=50  |  nucleus p=0.9)')
print('='*65)

for dec in ['greedy', 'top_k', 'top_p']:
    tokens = sample_advanced(
        model, cfg, alphas_bar,
        n_samples=2, n_steps=cfg.n_steps_inf,
        decoding=dec, temperature=0.9, top_k=50, top_p=0.9,
    )
    print(f'\n── {dec.upper()} ──')
    for seq in tokens:
        ids  = seq.tolist()
        text = tokenizer.decode([t for t in ids if t != cfg.mask_token_id],
                                skip_special_tokens=True)
        print(' ', text[:200] or '(хоосон)')
```

## Cell 44

```python
@torch.no_grad()
def span_infill(
    model, cfg, alphas_bar, tokenizer,
    template: str,
    span_marker: str = '[SPAN]',
    n_steps: int = 40,
    temperature: float = 0.9,
) -> str:
    """
    Template дахь [SPAN] байрлалуудыг diffusion-аар нөхнө.

    Жишээ:
        template = "The [SPAN] sat on the [SPAN] and purred."
    """
    model.eval()
    device = next(model.parameters()).device
    L      = cfg.seq_len

    # Template-ийг токенчилж, [SPAN]-уудыг MASK болгоно
    parts    = template.split(span_marker)
    token_ids = []
    fixed_mask = []

    for pi, part in enumerate(parts):
        part_ids = tokenizer.encode(part, add_special_tokens=False)
        token_ids  += part_ids
        fixed_mask += [True] * len(part_ids)
        if pi < len(parts) - 1:
            # [SPAN] байрлалд 5 MASK токен оруулна (span урт)
            span_len = 5
            token_ids  += [cfg.mask_token_id] * span_len
            fixed_mask += [False] * span_len

    # seq_len-д тааруулна
    token_ids  = token_ids[:L]
    fixed_mask = fixed_mask[:L]
    pad_len    = L - len(token_ids)
    token_ids  += [cfg.mask_token_id] * pad_len
    fixed_mask += [False] * pad_len

    x     = torch.tensor(token_ids,  dtype=torch.long,  device=device).unsqueeze(0)
    fixed = torch.tensor(fixed_mask, dtype=torch.bool,   device=device).unsqueeze(0)

    t_seq = torch.linspace(cfg.T, 1, n_steps).long()

    for i, t_val in enumerate(t_seq):
        t_prev  = t_seq[i + 1] if i + 1 < len(t_seq) else torch.tensor(0)
        t_batch = t_val.unsqueeze(0).to(device)

        logits = model(x, t_batch) / temperature
        probs  = F.softmax(logits, dim=-1)
        x_pred = torch.multinomial(probs.reshape(-1, cfg.vocab_size), 1).reshape(1, L)

        mask_prob_prev = alphas_bar[t_prev.item() if t_prev.dim()==0 else 0].item()
        entropy    = -(probs * (probs + 1e-9).log()).sum(-1)
        confidence = 1.0 - entropy / math.log(cfg.vocab_size)
        remask     = torch.bernoulli(
            (mask_prob_prev * (1.0 - confidence * 0.5)).clamp(0, 1)
        ).bool()

        x = x_pred
        x[remask & ~fixed] = cfg.mask_token_id
        x[fixed] = torch.tensor(token_ids, device=device)[:L][fixed[0]].unsqueeze(0)                    if False else x[fixed]  # fixed токенуудыг буцаана
        # Fixed байрлалуудыг буцааж оруулна
        orig = torch.tensor(token_ids[:L], dtype=torch.long, device=device)
        x[0][fixed[0]] = orig[fixed[0]]

    result = tokenizer.decode(
        [t for t in x[0].tolist() if t != cfg.mask_token_id],
        skip_special_tokens=True
    )
    return result


# ── Тест ─────────────────────────────────────────────────────────────────
templates = [
    "The [SPAN] sat on the [SPAN] and looked around.",
    "Once upon a time, a [SPAN] lived in a [SPAN] forest.",
    "She opened the door and saw a [SPAN] standing there.",
]

print('SPAN INFILLING')
print('='*60)
for tmpl in templates:
    out = span_infill(model, cfg, alphas_bar, tokenizer,
                      template=tmpl, n_steps=35, temperature=0.9)
    print(f'\nTemplate : {tmpl}')
    print(f'Гаралт   : {out[:300]}')
```

## Cell 45

```python
@torch.no_grad()
def plot_attention(model, cfg, tokenizer, text: str, layer: int = 0, head: int = 0):
    """
    Encoder-ийн тодорхой layer, head-ийн attention matrix-ийг харуулна.
    """
    model.eval()
    device = next(model.parameters()).device
    L      = cfg.seq_len

    ids  = tokenizer.encode(text)[:L]
    pad  = [cfg.mask_token_id] * (L - len(ids))
    x    = torch.tensor(ids + pad, dtype=torch.long, device=device).unsqueeze(0)
    t    = torch.tensor([cfg.T // 4], device=device)

    # Hook суулгана
    attn_weights = {}

    def hook_fn(name):
        def fn(module, inp, out):
            # out = (attn_output, attn_weights) — need_weights=True байх ёстой
            attn_weights[name] = out[1]  # (B, L, L)
        return fn

    hooks = []
    blk = model.enc_scales[0].blocks[layer]

    # MultiheadAttention need_weights=True болгоно
    orig_forward = blk.attn.forward
    def patched(*args, **kwargs):
        kwargs['need_weights'] = True
        kwargs['average_attn_weights'] = False
        return orig_forward(*args, **kwargs)
    blk.attn.forward = patched
    h = blk.attn.register_forward_hook(hook_fn('enc0'))
    hooks.append(h)

    # Forward pass
    positions = torch.arange(L, device=device).unsqueeze(0)
    emb = model.token_embed(x) + model.pos_embed(positions)
    time_emb = model.time_embed(t)
    blk(emb, time_emb)

    # Restore
    for h in hooks:
        h.remove()
    blk.attn.forward = orig_forward

    if 'enc0' not in attn_weights:
        print('Attention hook бүртгэгдсэнгүй.')
        return

    W = attn_weights['enc0'][0]  # (n_heads, L, L)
    if W.dim() == 3:
        w = W[head].cpu().numpy()
    else:
        w = W.cpu().numpy()

    # Зөвхөн бодит токенуудыг харуулна
    n = len(ids)
    w = w[:n, :n]
    labels = [tokenizer.decode([i]) for i in ids]

    fig, ax = plt.subplots(figsize=(min(n * 0.5 + 2, 14), min(n * 0.5 + 2, 14)))
    im = ax.imshow(w, cmap='Blues', aspect='auto')
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8)
    ax.set_title(f'Attention Heatmap  (Encoder layer={layer}, head={head})')
    plt.colorbar(im, ax=ax, fraction=0.03)
    plt.tight_layout()
    plt.show()


plot_attention(
    model, cfg, tokenizer,
    text  = "Once upon a time a little girl lived in a big forest",
    layer = 0,
    head  = 0,
)
```

## Cell 46

```python
from IPython.display import display, HTML
import ipywidgets as widgets

def interactive_generate(_=None):
    mode    = mode_sel.value
    temp    = temp_slider.value
    steps   = steps_slider.value
    dec     = decoding_sel.value
    pfx     = prefix_box.value.strip() or 'Once upon a time'

    out_area.clear_output()
    with out_area:
        print(f'⚙️  mode={mode} | temp={temp} | steps={steps} | decoding={dec}')
        print('-' * 50)
        if mode == 'Free sample':
            tokens = sample_advanced(
                model, cfg, alphas_bar,
                n_samples=3, n_steps=steps,
                decoding=dec, temperature=temp,
            )
            for i, seq in enumerate(tokens):
                ids  = seq.tolist()
                text = tokenizer.decode([t for t in ids if t != cfg.mask_token_id],
                                        skip_special_tokens=True)
                print(f'[{i+1}] {text[:300] or "(хоосон)"}\n')
        else:
            result = infill(model, cfg, alphas_bar, tokenizer,
                            prefix=pfx, n_steps=steps, temperature=temp)
            print(f'Эхлэл : "{pfx}"')
            print(f'Гаралт: {result[:400] or "(хоосон)"}')

mode_sel     = widgets.Dropdown(options=['Free sample', 'Prefix infill'],
                                value='Free sample', description='Горим:')
temp_slider  = widgets.FloatSlider(value=0.9, min=0.5, max=1.5, step=0.05,
                                   description='Temp:', readout_format='.2f')
steps_slider = widgets.IntSlider(value=50, min=10, max=200, step=10,
                                  description='Steps:')
decoding_sel = widgets.Dropdown(options=['top_k', 'top_p', 'greedy'],
                                value='top_k', description='Decoding:')
prefix_box   = widgets.Text(value='Once upon a time', description='Prefix:',
                             layout=widgets.Layout(width='400px'))
run_btn      = widgets.Button(description='▶ Үүсгэх', button_style='success')
out_area     = widgets.Output()

run_btn.on_click(interactive_generate)

display(widgets.VBox([
    widgets.HBox([mode_sel, decoding_sel]),
    widgets.HBox([temp_slider, steps_slider]),
    prefix_box,
    run_btn,
    out_area,
]))
```

