"""
Fusion Experts (Refactored)
---------------------------
• Cleaned, readable, and well‑commented implementations of three fusion experts used by MoE VQA:
  1) DeepPerceiverResamplerFusionExpert
  2) QFormerXLFusionExpert
  3) MultiHeadMUTANXLFusionExpert

Design principles:
- No raw Tensor/nn.Parameter objects are stored inside nn.ModuleDict. Everything in a ModuleDict is a Module.
- Learnable scalars/vectors used in residual paths are wrapped by LayerScale, a tiny Module (y = gamma ⊙ x).
- Any constant learnable tensors (e.g., queries) live as module parameters; constants can be registered as buffers.
- Type annotations and detailed docstrings are provided.

Drop‑in: keep class names, signatures and input/output shapes the same.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Utility layers
# -----------------------------------------------------------------------------
class LayerScale(nn.Module):
    """Layer-scale module used on residual branches.

    Computes:  y = gamma ⊙ x, where gamma is a learnable vector (per-channel).
    LayerScale helps stabilize deep residual stacks (init gamma ≈ 1e-2).
    """
    def __init__(self, dim: int, init: float = 1e-2) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim) * float(init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [*, dim]
        return x * self.gamma


class DropPath(nn.Module):
    """Stochastic depth (per-sample) (a.k.a. DropPath).

    During training, drops entire residual branches with probability ``drop_prob``.
    See: "Deep Networks with Stochastic Depth", Huang et al., 2016.
    """
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        # Broadcast a Bernoulli mask over non-batch dims
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        mask.floor_()  # {0, 1}
        return x.div(keep_prob) * mask


# -----------------------------------------------------------------------------
# 1) Deep Perceiver-Resampler Expert
# -----------------------------------------------------------------------------
class DeepPerceiverResamplerFusionExpert(nn.Module):
    """Heavy Perceiver-Resampler expert (refactored).

    Intuition:
        A small set of learnable queries (size Nq) repeatedly cross-attend to a
        pool of pseudo-tokens built from the image/text vectors. Each block does:
            LN(q) -> CrossAttn(q <- kv) -> LS -> DropPath -> Residual
            FFN     -> LS -> DropPath -> Residual
        Finally we average-pool the queries and map to ``out_dim``.

    Inputs:
        x:  [B, in_dim] = concat([v, t]), with in_dim == img_dim + txt_dim
    Output:
        out: [B, out_dim]

    Suggested hyper-parameters:
        d_model in {512, 768, 1024}; n_heads | d_model; depth 4–8; n_q 16–32;
        n_v_tokens 8–16; n_t_tokens ≈ 8.
    """

    def __init__(
        self,
        in_dim: int,
        img_dim: int,
        txt_dim: int,
        out_dim: int,
        n_q: int = 32,
        n_v_tokens: int = 16,
        n_t_tokens: int = 8,
        d_model: int = 768,
        n_heads: int = 12,
        depth: int = 4,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.1,
        droppath: float = 0.1,
    ) -> None:
        super().__init__()
        assert in_dim == img_dim + txt_dim, (
            f"in_dim must equal img_dim+txt_dim, got {in_dim} vs {img_dim}+{txt_dim}"
        )
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        # Cache dims and token counts
        self.img_dim, self.txt_dim = img_dim, txt_dim
        self.n_v, self.n_t = n_v_tokens, n_t_tokens
        self.n_q, self.d = n_q, d_model

        # (1) Vector -> pseudo tokens: [B, tokens, d]
        self.img_proj = nn.Linear(img_dim, n_v_tokens * d_model, bias=False)
        self.txt_proj = nn.Linear(txt_dim, n_t_tokens * d_model, bias=False)

        # (2) Learnable queries: [Nq, d]
        self.queries = nn.Parameter(torch.randn(n_q, d_model) / math.sqrt(d_model))

        # (3) Cross-attention blocks
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        # Cross-Attn sublayer (pre-LN)
                        "pre_ln": nn.LayerNorm(d_model),
                        "attn": nn.MultiheadAttention(
                            d_model, n_heads, dropout=attn_dropout, batch_first=False
                        ),
                        # Use LayerScale modules (Modules, not raw Parameters!)
                        "ls1": LayerScale(d_model),
                        "drop1": DropPath(droppath),
                        # Position-wise FFN + residual
                        "ffn": nn.Sequential(
                            nn.LayerNorm(d_model),
                            nn.Linear(d_model, 4 * d_model),
                            nn.GELU(),
                            nn.Dropout(ffn_dropout),
                            nn.Linear(4 * d_model, d_model),
                            nn.Dropout(ffn_dropout),
                        ),
                        "ls2": LayerScale(d_model),
                        "drop2": DropPath(droppath),
                    }
                )
            )

        # (4) Output head
        self.out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, out_dim),
            nn.GELU(),
            nn.Dropout(ffn_dropout),
        )

    # ---- helpers -----------------------------------------------------------------
    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Split [v; t] and map to pseudo tokens.

        Returns:
            kv: [B, N, d], where N = Nv + Nt
        """
        B = x.size(0)
        v = x[:, : self.img_dim]
        t = x[:, self.img_dim :]
        v_tokens = self.img_proj(v).view(B, self.n_v, self.d)  # [B, Nv, d]
        t_tokens = self.txt_proj(t).view(B, self.n_t, self.d)  # [B, Nt, d]
        return torch.cat([v_tokens, t_tokens], dim=1)  # [B, N, d]

    # ---- forward -----------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)

        # Build KV from image/text tokens
        kv = self._tokens(x)  # [B, N, d]
        k_ = kv.transpose(0, 1)  # [N, B, d]
        v_ = kv.transpose(0, 1)  # [N, B, d]

        # Build batch of queries [B, Nq, d]
        h = self.queries.unsqueeze(0).expand(B, self.n_q, self.d)

        # Cross-attention stack
        for blk in self.blocks:
            # Cross-Attn (queries <- kv)
            h_norm = blk["pre_ln"](h)  # [B, Nq, d]
            q_ = h_norm.transpose(0, 1)  # [Nq, B, d]
            attn_out, _ = blk["attn"](q_, k_, v_, need_weights=False)
            attn_out = attn_out.transpose(0, 1)  # [B, Nq, d]
            h = h + blk["drop1"](blk["ls1"](attn_out))

            # FFN
            f = blk["ffn"](h)  # [B, Nq, d]
            h = h + blk["drop2"](blk["ls2"](f))

        # Pool queries -> [B, d] -> out_dim
        out = self.out_head(h.mean(dim=1))
        return out


# -----------------------------------------------------------------------------
# 2) Q-Former XL Expert
# -----------------------------------------------------------------------------
class QFormerXLFusionExpert(nn.Module):
    """Q-Former style expert (refactored).

    Each block performs Cross-Attn(queries <- vision) then Self-Attn(queries),
    with LayerScale + DropPath on both attention and FFN residual branches.
    A light text-conditioned bias is added after the cross stage to modulate
    queries with language context without extra attention cost.
    """

    def __init__(
        self,
        in_dim: int,
        img_dim: int,
        txt_dim: int,
        out_dim: int,
        n_q: int = 32,
        n_v_tokens: int = 16,
        d_model: int = 768,
        n_heads: int = 12,
        depth: int = 4,
        attn_dropout: float = 0.0,
        ffn_dropout: float = 0.1,
        droppath: float = 0.1,
    ) -> None:
        super().__init__()
        assert in_dim == img_dim + txt_dim
        assert d_model % n_heads == 0

        self.img_dim, self.txt_dim = img_dim, txt_dim
        self.n_v, self.n_q, self.d = n_v_tokens, n_q, d_model

        # Vision tokens and text conditioning
        self.img_proj = nn.Linear(img_dim, n_v_tokens * d_model, bias=False)
        self.txt_cond = nn.Sequential(
            nn.Linear(txt_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        # Learnable queries [Nq, d]
        self.queries = nn.Parameter(torch.randn(n_q, d_model) / math.sqrt(d_model))

        # Stacked Cross + Self blocks
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        # Cross-Attn
                        "pre_q": nn.LayerNorm(d_model),
                        "cross": nn.MultiheadAttention(
                            d_model, n_heads, dropout=attn_dropout, batch_first=False
                        ),
                        "ls_c": LayerScale(d_model),
                        "dp_c": DropPath(droppath),
                        "ffn_c": nn.Sequential(
                            nn.LayerNorm(d_model),
                            nn.Linear(d_model, 4 * d_model),
                            nn.GELU(),
                            nn.Dropout(ffn_dropout),
                            nn.Linear(4 * d_model, d_model),
                            nn.Dropout(ffn_dropout),
                        ),
                        "ls_cf": LayerScale(d_model),
                        "dp_cf": DropPath(droppath),
                        # Self-Attn
                        "pre_s": nn.LayerNorm(d_model),
                        "self": nn.MultiheadAttention(
                            d_model, n_heads, dropout=attn_dropout, batch_first=False
                        ),
                        "ls_s": LayerScale(d_model),
                        "dp_s": DropPath(droppath),
                        "ffn_s": nn.Sequential(
                            nn.LayerNorm(d_model),
                            nn.Linear(d_model, 4 * d_model),
                            nn.GELU(),
                            nn.Dropout(ffn_dropout),
                            nn.Linear(4 * d_model, d_model),
                            nn.Dropout(ffn_dropout),
                        ),
                        "ls_sf": LayerScale(d_model),
                        "dp_sf": DropPath(droppath),
                    }
                )
            )

        self.out_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, out_dim),
            nn.GELU(),
            nn.Dropout(ffn_dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        v = x[:, : self.img_dim]
        t = x[:, self.img_dim :]

        v_tokens = self.img_proj(v).view(B, self.n_v, self.d)  # [B, Nv, d]
        cond = self.txt_cond(t)  # [B, d]
        k_ = v_tokens.transpose(0, 1)  # [Nv, B, d]
        v_ = v_tokens.transpose(0, 1)  # [Nv, B, d]

        h = self.queries.unsqueeze(0).expand(B, self.n_q, self.d)  # [B, Nq, d]

        for blk in self.blocks:
            # Cross-Attn
            q_ = blk["pre_q"](h).transpose(0, 1)  # [Nq, B, d]
            c, _ = blk["cross"](q_, k_, v_, need_weights=False)
            c = c.transpose(0, 1)  # [B, Nq, d]
            h = h + blk["dp_c"](blk["ls_c"](c))
            h = h + blk["dp_cf"](blk["ls_cf"](blk["ffn_c"](h)))

            # Light text conditioning (additive)
            h = h + cond.unsqueeze(1)  # [B, Nq, d]

            # Self-Attn on queries
            s_ = blk["pre_s"](h).transpose(0, 1)
            s, _ = blk["self"](s_, s_, s_, need_weights=False)
            s = s.transpose(0, 1)
            h = h + blk["dp_s"](blk["ls_s"](s))
            h = h + blk["dp_sf"](blk["ls_sf"](blk["ffn_s"](h)))

        out = self.out_head(h.mean(dim=1))  # [B, out_dim]
        return out


# -----------------------------------------------------------------------------
# 3) Multi‑Head MUTAN/Tucker Expert
# -----------------------------------------------------------------------------
class MultiHeadMUTANXLFusionExpert(nn.Module):
    """Multi-head low-rank bilinear (MUTAN/Tucker) fusion expert (refactored).

    For each head h, we compute elementwise interactions between low-rank
    projections of v and t, then apply a gated residual and an MLP head.
    An orthogonality regularizer is provided to reduce redundancy among factors.

    Inputs:
        x: [B, in_dim] = concat([v, t])
    Outputs:
        out: [B, out_dim]
    """

    def __init__(
        self,
        in_dim: int,
        img_dim: int,
        txt_dim: int,
        out_dim: int,
        rank: int = 48,
        heads: int = 8,
        hidden_mlp: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert in_dim == img_dim + txt_dim, "in_dim must equal img_dim+txt_dim"
        assert rank > 0 and heads > 0

        self.img_dim, self.txt_dim, self.out_dim = img_dim, txt_dim, out_dim
        self.rank, self.heads = rank, heads
        if hidden_mlp is None:
            # Provide a sufficiently wide default
            hidden_mlp = max(out_dim, 4 * rank * heads)

        # Bilinear factor projections
        self.Uv = nn.Linear(img_dim, heads * rank, bias=False)
        self.Ut = nn.Linear(txt_dim, heads * rank, bias=False)

        # Gated residual in factor space: h + σ(Wg(h)) ⊙ h
        self.gate = nn.Sequential(
            nn.LayerNorm(heads * rank),
            nn.Linear(heads * rank, heads * rank),
            nn.GELU(),
            nn.Linear(heads * rank, heads * rank),
            nn.Sigmoid(),
        )

        # Project to output and deepen via an MLP
        self.proj = nn.Linear(heads * rank, out_dim, bias=False)
        self.post = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, hidden_mlp),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_mlp, out_dim),
            nn.Dropout(dropout),
        )

        # Init (empirically stable)
        nn.init.kaiming_uniform_(self.Uv.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.Ut.weight, a=math.sqrt(5))
        nn.init.xavier_uniform_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        v, t = x[:, : self.img_dim], x[:, self.img_dim :]

        uv = self.Uv(v).view(B, self.heads, self.rank)  # [B, H, R]
        ut = self.Ut(t).view(B, self.heads, self.rank)  # [B, H, R]

        # Head-wise Hadamard interaction then concat
        h = (uv * ut).reshape(B, self.heads * self.rank)  # [B, H*R]

        # Gated residual
        g = self.gate(h)
        h = h + g * h

        out = self.proj(h)
        out = self.post(out)
        return out

    @torch.no_grad()
    def orthogonal_regularizer(self) -> torch.Tensor:
        """Encourage orthogonality of factors within each head to reduce redundancy.

        Computes:  Σ_h (||G_v(h) - I||_F^2 + ||G_t(h) - I||_F^2)
        To be added to ``aux_loss`` by caller with a small multiplier.
        """
        H, R = self.heads, self.rank
        device = self.Uv.weight.device
        I = torch.eye(R, device=device)

        def gram(W: torch.Tensor, in_dim: int) -> torch.Tensor:
            W = W.view(H, R, in_dim)  # [H, R, Vi/Tt]
            return W @ W.transpose(1, 2)  # [H, R, R]

        Gv = gram(self.Uv.weight, self.img_dim)
        Gt = gram(self.Ut.weight, self.txt_dim)

        reg_v = F.mse_loss(Gv, I.expand_as(Gv), reduction="sum")
        reg_t = F.mse_loss(Gt, I.expand_as(Gt), reduction="sum")
        return reg_v + reg_t
