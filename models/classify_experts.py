"""
“重型、先进、互补”的分类头专家实现

统一接口：
    logits, meta = ExpertClass(...)(x)
    - x: [B, input_dim]，为拼接后的 [img; txt]
    - logits: [B, num_classes]
    - meta: {
        "aux_components": {           # 可加入总损失的项（标量 Tensor）
            "orth_penalty": ... ,
            "spec_penalty": ... ,
            # 未来可扩展 "logit_l2" 等
        },
        "monitor": { ... }            # 仅日志/可视化用（可选）
      }

包含的专家（互补）：
A) DeepCoTransformerClsExpert    —— 深层双向 Cross-Attn + SwiGLU + LayerScale + DropPath
B) HierTuckerBilinearClsExpert   —— 分层 Tucker 双线性堆叠 + 正交约束
C) HyperKronLoRAClsExpert        —— 文本条件超网络（LoRA + Kronecker 门控）
D) ProtoAdaptiveClsExpert        —— 原型记忆 + 文本自适应（可解释 & 稳定）

使用示例（在 vqa_model.py 内）：
    cls = DeepCoTransformerClsExpert(
        in_dim=img_dim+txt_dim, hid_dim=512, num_classes=num_ans,
        img_dim=img_dim, txt_dim=txt_dim, depth=6, heads=8)
    logits, meta = cls(torch.cat([img_feat, txt_feat], dim=-1))
    loss = CE(logits, labels) + aux_weight * sum(meta["aux_components"].values())
"""

from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------- 公用小组件 -----------------------------

class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 与 CLIP 一致的近似 GELU：数值稳定且开销小
        return x * torch.sigmoid(1.702 * x)

class SwiGLU(nn.Module):
    """
    SwiGLU 前馈： (W1 x) ⊙ σ(W2 x) → W3
    - 相比标准 MLP 更稳定/表现更好（见 PaLM/LLAMA 等）
    """
    def __init__(self, dim: int, hidden_mult: float = 2.0):
        super().__init__()
        h = int(dim * hidden_mult)
        self.w1 = nn.Linear(dim, h, bias=False)
        self.w2 = nn.Linear(dim, h, bias=False)
        self.w3 = nn.Linear(h, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(self.w1(x) * torch.sigmoid(self.w2(x)))


def layerscale_init(dim: int, init_value: float = 1e-2) -> nn.Parameter:
    """LayerScale 系数：对残差分支做可学习缩放，改善深层稳定性。"""
    return nn.Parameter(torch.ones(dim) * init_value)


class DropPath(nn.Module):
    """Stochastic Depth：按样本随机丢弃残差分支，缓解过拟合。"""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1 - self.drop_prob
        shape = (x.size(0),) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x / keep * mask


def orthonormal_penalty(W: torch.Tensor, by: str = "row") -> torch.Tensor:
    """
    正交软约束：||W W^T - I||_F^2 或 ||W^T W - I||_F^2
    - 降冗余、提升专家子空间多样性
    """
    if W.ndim == 1:
        W = W.unsqueeze(0)
    if by == "row":
        M = W @ W.t()
        I = torch.eye(M.size(0), device=W.device, dtype=W.dtype)
    else:
        M = W.t() @ W
        I = torch.eye(M.size(0), device=W.device, dtype=W.dtype)
    return (M - I).pow(2).mean()


def spectral_norm_penalty(W: torch.Tensor) -> torch.Tensor:
    """
    谱范数近似（最大奇异值），抑制最后线性层过度自信。
    - 固定 3 次 power iteration：稳定 & 小开销
    """
    if W.ndim == 1:
        W = W.unsqueeze(1)
    u = torch.randn(W.size(0), 1, device=W.device, dtype=W.dtype)
    for _ in range(3):
        v = F.normalize(W.t().matmul(u), dim=0, eps=1e-12)
        u = F.normalize(W.matmul(v), dim=0, eps=1e-12)
    sigma = (u.t().matmul(W).matmul(v)).abs().squeeze()
    return sigma.clamp_min(0).mean()


def pack_meta(orth: torch.Tensor | float = 0.0,
              spec: torch.Tensor | float = 0.0,
              monitor: Optional[Dict] = None) -> Dict:
    """
    统一 experts 的 meta 结构与 dtype/设备：
    - aux_components：可加进总损失的标量项（Tensor 标量）
    - monitor：非损失的监控指标（可选）
    """
    aux = {}
    if isinstance(orth, (float, int)) and orth != 0.0:
        orth = torch.tensor(orth)
    if isinstance(spec, (float, int)) and spec != 0.0:
        spec = torch.tensor(spec)
    if isinstance(orth, torch.Tensor) and orth.numel() > 0:
        aux["orth_penalty"] = orth
    if isinstance(spec, torch.Tensor) and spec.numel() > 0:
        aux["spec_penalty"] = spec
    return {"aux_components": aux, "monitor": (monitor or {})}

# ===================== A) 深层跨模态 Co-Transformer（重交互） =====================

class CrossBlock(nn.Module):
    """
    单层双向 Cross-Attention + FFN（SwiGLU） + LayerScale + DropPath
    - img<-txt 与 txt<-img 交替，引导两模态互相“对齐/指引”
    """
    def __init__(self, dim_i: int, dim_t: int,
                 heads: int = 8, mlp_ratio: float = 4.0,
                 p: float = 0.1, drop_path: float = 0.1):
        super().__init__()
        # img <- txt
        self.ln_qi = nn.LayerNorm(dim_i)
        self.ln_kvt = nn.LayerNorm(dim_t)
        self.attn_i = nn.MultiheadAttention(dim_i, heads, batch_first=True)
        self.gamma_i = layerscale_init(dim_i, 1e-2)
        self.dp_i = DropPath(drop_path)
        # txt <- img
        self.ln_qt = nn.LayerNorm(dim_t)
        self.ln_kvi = nn.LayerNorm(dim_i)
        self.attn_t = nn.MultiheadAttention(dim_t, heads, batch_first=True)
        self.gamma_t = layerscale_init(dim_t, 1e-2)
        self.dp_t = DropPath(drop_path)
        # FFN（SwiGLU）
        self.ffn_i = nn.Sequential(nn.LayerNorm(dim_i), SwiGLU(dim_i, mlp_ratio), nn.Dropout(p))
        self.ffn_t = nn.Sequential(nn.LayerNorm(dim_t), SwiGLU(dim_t, mlp_ratio), nn.Dropout(p))
        self.dp_ffn_i = DropPath(drop_path)
        self.dp_ffn_t = DropPath(drop_path)

    def forward(self, img_tok: torch.Tensor, txt_tok: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # img <- txt
        qi = self.ln_qi(img_tok); kvt = self.ln_kvt(txt_tok)
        yi, _ = self.attn_i(qi, kvt, kvt, need_weights=False)
        img_tok = img_tok + self.dp_i(yi * self.gamma_i)
        img_tok = img_tok + self.dp_ffn_i(self.ffn_i(img_tok))
        # txt <- img
        qt = self.ln_qt(txt_tok); kvi = self.ln_kvi(img_tok)
        yt, _ = self.attn_t(qt, kvi, kvi, need_weights=False)
        txt_tok = txt_tok + self.dp_t(yt * self.gamma_t)
        txt_tok = txt_tok + self.dp_ffn_t(self.ffn_t(txt_tok))
        return img_tok, txt_tok


class DeepCoTransformerClsExpert(nn.Module):
    """
    深层双向 Cross-Attn 堆叠 + 级联融合（Perceiver 风格简化变体）
    - 建议“重型”参数：depth ≥ 4, heads ≥ 8, drop_path 0.1~0.2
    """
    def __init__(self, in_dim: int, hid_dim: int, num_classes: int,
                 img_dim: int, txt_dim: int,
                 depth: int = 4, heads: int = 8,
                 p: float = 0.1, drop_path: float = 0.1):
        super().__init__()
        assert img_dim + txt_dim == in_dim
        self.img_dim, self.txt_dim = img_dim, txt_dim
        self.proj_i = nn.Linear(img_dim, img_dim)
        self.proj_t = nn.Linear(txt_dim, txt_dim)
        self.blocks = nn.ModuleList([CrossBlock(img_dim, txt_dim, heads, 4.0, p, drop_path) for _ in range(depth)])
        self.fuse = nn.Sequential(
            nn.LayerNorm(img_dim + txt_dim),
            SwiGLU(img_dim + txt_dim, hidden_mult=2.0),
            nn.Dropout(p),
            nn.Linear(img_dim + txt_dim, hid_dim),
        )
        self.out = nn.Linear(hid_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        img, txt = torch.split(x, [self.img_dim, self.txt_dim], dim=-1)
        # 这里将每模态视为“单 token”；若有 patch/phrase 特征，可扩展为序列
        img_tok = self.proj_i(img).unsqueeze(1)  # [B,1,Di]
        txt_tok = self.proj_t(txt).unsqueeze(1)  # [B,1,Dt]
        for blk in self.blocks:
            img_tok, txt_tok = blk(img_tok, txt_tok)
        feat = torch.cat([img_tok.squeeze(1), txt_tok.squeeze(1)], dim=-1)
        h = self.fuse(feat)
        logits = self.out(h)
        return logits, pack_meta()  # 无显式正则项，保持统一结构


# ===================== B) 分层 Tucker 双线性堆叠（细粒度乘性融合） =====================

class TuckerStage(nn.Module):
    """
    单 stage Tucker：V(img)->r，U(txt)->r，与对角核 w 做 Hadamard 乘性融合
    - 乘性交互更能表达“关系/计数/比较”等 VQA 模式
    - 残差 + LayerNorm + LayerScale 保持稳定
    """
    def __init__(self, img_dim: int, txt_dim: int, rank: int = 48, hid_mult: float = 1.5, p: float = 0.1):
        super().__init__()
        self.V = nn.Linear(img_dim, rank, bias=False)
        self.U = nn.Linear(txt_dim, rank, bias=False)
        self.w = nn.Parameter(torch.randn(rank))
        self.post = nn.Sequential(
            nn.LayerNorm(rank), QuickGELU(), nn.Dropout(p), nn.Linear(rank, int(rank * hid_mult))
        )
        self.skip = nn.Linear(img_dim + txt_dim, int(rank * hid_mult))
        self.gamma = layerscale_init(int(rank * hid_mult), 1e-2)

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.V(img) * self.U(txt) * self.w     # [B, r]
        y = self.post(z)
        y = y * self.gamma + self.skip(torch.cat([img, txt], dim=-1))
        # 行空间正交：减少子空间冗余
        pen = orthonormal_penalty(self.V.weight, "row") + orthonormal_penalty(self.U.weight, "row")
        return y, pen


class HierTuckerBilinearClsExpert(nn.Module):
    """
    多 stage 串联（rank 递增），逐级加深乘性交互粒度
    - 末端用 SwiGLU 头映射至 hid_dim → 线性分类
    """
    def __init__(self, in_dim: int, hid_dim: int, num_classes: int,
                 img_dim: int, txt_dim: int,
                 stages: int = 3, base_rank: int = 32, p: float = 0.1, ortho_reg: float = 1e-3):
        super().__init__()
        assert img_dim + txt_dim == in_dim
        self.img_dim, self.txt_dim = img_dim, txt_dim
        self.stages = nn.ModuleList()

        # progressive in_dims
        cur_img_dim, cur_txt_dim = img_dim, txt_dim
        last_dim = None
        for s in range(stages):
            rank = max(8, base_rank * (2 ** s))
            self.stages.append(TuckerStage(cur_img_dim, cur_txt_dim, rank=rank, hid_mult=1.5, p=p))
            last_dim = int(rank * 1.5)           # 该 stage 的输出通道
            # 下一 stage 的输入 = 该输出的一分为二
            cur_img_dim = last_dim // 2
            cur_txt_dim = last_dim // 2

        self.head = nn.Sequential(
            nn.LayerNorm(last_dim), SwiGLU(last_dim, hidden_mult=2.0), nn.Dropout(p), nn.Linear(last_dim, hid_dim)
        )
        self.out = nn.Linear(hid_dim, num_classes)
        self.ortho_reg = ortho_reg

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        img, txt = torch.split(x, [self.img_dim, self.txt_dim], dim=-1)
        ortho = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        h = None
        for stage in self.stages:
            h, pen = stage(img, txt)    # pen: 正交项（标量张量）
            # 将 stage 输出一分为二，作为下一 stage 的“混合输入”，增强层间耦合
            if h.size(-1) >= 2:
                split = h.size(-1) // 2
                img, txt = h[..., :split], h[..., -split:]
            ortho = ortho + pen
        h = self.head(h)
        logits = self.out(h)
        return logits, pack_meta(orth=self.ortho_reg * ortho)


# ===================== C) 文本条件超网络（LoRA + Kronecker 门控） =====================

class TextCondHyperHead(nn.Module):
    """
    文本条件生成 img→hid 的增量权重（LoRA: dW = A·B），并用小核 Kronecker 门控扩展
    - 强表达（条件化权重）与参数高效（低秩分解）的折中
    """
    def __init__(self, img_dim: int, txt_dim: int, hid_dim: int, rank: int = 16, p: float = 0.1):
        super().__init__()
        self.base = nn.Linear(img_dim, hid_dim, bias=True)
        # LoRA 低秩分解
        self.t2A = nn.Linear(txt_dim, img_dim * rank, bias=False)
        self.t2B = nn.Linear(txt_dim, rank * hid_dim, bias=False)
        # Kronecker 小核门控（简化实现）
        self.t2k1 = nn.Linear(txt_dim, 8, bias=False)
        self.t2k2 = nn.Linear(txt_dim, 8, bias=False)
        self.norm = nn.LayerNorm(hid_dim)
        self.act = QuickGELU()
        self.drop = nn.Dropout(p)

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        B, I = img.size(0), img.size(1)
        H = self.base.out_features
        r = self.t2B.out_features // H

        # LoRA: dW = A·B
        A = self.t2A(txt).view(B, I, r)
        Bm = self.t2B(txt).view(B, r, H)
        dW = torch.bmm(A, Bm)  # [B, I, H]

        # Kronecker 门控：构造 8×8 小核并平均为全局系数（轻量但有效）
        k1 = self.t2k1(txt)  # [B, 8]
        k2 = self.t2k2(txt)  # [B, 8]
        kron = torch.einsum('bi,bj->bij', k1, k2).reshape(B, 64).sigmoid().mean(dim=1, keepdim=True)  # [B,1]
        dW = dW * (1 + kron.view(B, 1, 1))

        y = torch.bmm(img.unsqueeze(1), self.base.weight.t().unsqueeze(0) + dW).squeeze(1) + self.base.bias
        y = self.act(self.norm(self.drop(y)))
        return y


class HyperKronLoRAClsExpert(nn.Module):
    """
    文本条件超网络头（LoRA + Kronecker 门控）→ 线性分类
    - 末线性层加入谱范数正则，抑制过度自信
    """
    def __init__(self, in_dim: int, hid_dim: int, num_classes: int,
                 img_dim: int, txt_dim: int, rank: int = 16, p: float = 0.1):
        super().__init__()
        assert img_dim + txt_dim == in_dim
        self.img_dim, self.txt_dim = img_dim, txt_dim
        self.hyper = TextCondHyperHead(img_dim, txt_dim, hid_dim, rank, p)
        self.skip = nn.Linear(in_dim, hid_dim)
        self.out = nn.Linear(hid_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        img, txt = torch.split(x, [self.img_dim, self.txt_dim], dim=-1)
        h = self.hyper(img, txt) + self.skip(x)
        logits = self.out(h)
        spec = spectral_norm_penalty(self.out.weight)
        return logits, pack_meta(spec=spec)


# ===================== D) 原型记忆 + 文本自适应（稳 & 可解释） =====================

# ===================== D) 原型记忆 + 文本自适应（简化版） =====================

class ProtoAdapter(nn.Module):
    """
    类原型记忆 + 文本自适应（FiLM）：
    - 将输入投影到共享空间（hid）
    - 文本生成仿射参数 (gamma, beta) 与按类门控 (gate)
    - 采用余弦相似(默认)或线性相似 与 原型 做匹配得到 logits
    """
    def __init__(self, in_dim: int, num_classes: int, txt_dim: int, hid: int = 512, cosine: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.cosine = cosine

        self.proj = nn.Linear(in_dim, hid, bias=False)
        self.protos = nn.Parameter(torch.randn(num_classes, hid) * 0.02)

        self.t2gamma = nn.Linear(txt_dim, hid)
        self.t2beta  = nn.Linear(txt_dim, hid)
        self.t2gate  = nn.Linear(txt_dim, num_classes)

    def forward(self, x: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        # x: [B, in_dim], txt: [B, txt_dim]
        h = self.proj(x)                                # [B, H]
        gamma = torch.tanh(self.t2gamma(txt))           # [B, H]
        beta  = self.t2beta(txt)                        # [B, H]
        h = h * (1 + gamma) + beta                      # FiLM

        gate = torch.sigmoid(self.t2gate(txt)).unsqueeze(-1)         # [B, C, 1]
        protos = self.protos.unsqueeze(0).expand(h.size(0), -1, -1)  # [B, C, H]
        protos = protos * gate                                        # 文本调制的类原型

        if self.cosine:
            h_n = F.normalize(h, dim=-1)
            p_n = F.normalize(protos, dim=-1)
            logits = torch.einsum('bh,bch->bc', h_n, p_n)
        else:
            logits = torch.einsum('bh,bch->bc', h, protos)
        return logits


class ProtoAdaptiveClsExpert(nn.Module):
    """
    原型记忆分类头（简化版，**必须显式传 img_dim 与 txt_dim**）
    约定：输入 x 是 [img; txt] 的拼接，其中
        - 前 img_dim 维是图像向量
        - 后 txt_dim 维是文本向量
    仅输出 logits（以及可选 meta）
    """
    def __init__(self,
                 in_dim: int,
                 num_classes: int,
                 img_dim: int,
                 txt_dim: int,
                 hid: int = 512,
                 cosine: bool = True,
                 p: float = 0.1):
        super().__init__()
        assert img_dim + txt_dim == in_dim, f"img_dim({img_dim}) + txt_dim({txt_dim}) 必须等于 in_dim({in_dim})"
        self.img_dim = img_dim
        self.txt_dim = txt_dim

        self.drop = nn.Dropout(p)
        self.adapter = ProtoAdapter(in_dim=in_dim,
                                    num_classes=num_classes,
                                    txt_dim=txt_dim,
                                    hid=hid,
                                    cosine=cosine)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        # 按约定切分，保持与其他专家一致的接口；这里文本向量仅用于 FiLM
        _, txt = torch.split(x, [self.img_dim, self.txt_dim], dim=-1)
        logits = self.adapter(self.drop(x), txt)  # [B, C]
        return logits, pack_meta()