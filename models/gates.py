"""
专用门控
两个“专用门控”以最大化专家性能：
1) FeatureFusionGate —— 面向“特征融合专家”的路由（注入跨模态先验）
2) HeadExpertsGate   —— 面向“分类头专家”的路由（注入不确定性/原型先验）

统一接口（便于在你的 Mixer 中直接替换）：
    probs, meta = gate(...inputs...)
    - probs: Tensor[float32]，形状 [B, E]，对每个样本的专家分布（softmax）
    - meta:  dict {
          "topk_idx": Tensor[int64] 形状 [B, K] —— Top-K 专家索引
          "entropy":  Tensor[float32] 标量      —— 门控分布熵（监控）
          "load_balance": Tensor[float32] 标量  —— 负载均衡 proxy（可入 aux）
      }

调参建议：
- temperature：从 1.5 → 1.0（甚至 0.8）逐 epoch 退火；温度越低分布越尖锐。
- noise：warmup 前期可设 "gumbel"（std=0.5~1.0）增加探索；中后期关闭或减小。
- top_k：一般 2~3 即可；过大稀释专家差异性。
"""

from typing import Optional, Tuple, Dict, List, Union, TypedDict
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------- 类型别名 / 元信息结构 ----------------------------

Tensor = torch.Tensor

class GateMeta(TypedDict):
    """门控的元信息，统一结构便于 Trainer/Mixer 使用。"""
    topk_idx: Tensor          # [B, K] int64
    entropy: Tensor           # 标量 float32
    load_balance: Tensor      # 标量 float32


# ---------------------------- 公用层 / 工具函数 ----------------------------

class MLP(nn.Module):
    """
    小而强的两层感知机，用于将多源“路由特征”压到门控 logits。
    结构：LayerNorm → Linear → GELU → Dropout → Linear
    """
    def __init__(self, in_dim: int, out_dim: int,
                 hidden_mult: float = 2.0, p: float = 0.1) -> None:
        super().__init__()
        hidden = max(out_dim, int(in_dim * hidden_mult))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def _add_noise(logits: Tensor, mode: Optional[str], std: float) -> Tensor:
    """
    为门控 logits 注入可选噪声以增强探索性。
    Args:
        logits: [B, E]
        mode:   None / "gaussian" / "gumbel"
        std:    噪声强度
    """
    if mode is None:
        return logits
    if mode == "gaussian":
        return logits + torch.randn_like(logits) * std
    # Gumbel(0,1) 噪声：用于 Top-k 路由探索
    u = torch.rand_like(logits).clamp_(1e-6, 1 - 1e-6)
    g = -torch.log(-torch.log(u))
    return logits + g * std


def _soft_topk(probs: Tensor, k: int) -> Tuple[Tensor, Tensor, Tensor]:
    """
    从概率分布中取 Top-K，并对 Top-K 值做行内 max-shift 的 softmax 作为融合权重。
    Returns:
        topk_val: [B, K]  Top-K 概率值（未归一化，取自 probs）
        topk_idx: [B, K]  Top-K 索引
        topk_w:   [B, K]  归一化权重（稳定 softmax）
    """
    topk_val, topk_idx = torch.topk(probs, k=k, dim=-1)          # [B, K], [B, K]
    # 数值稳定：先减去行内最大值再 softmax
    topk_w = F.softmax(topk_val - topk_val.max(dim=-1, keepdim=True).values, dim=-1)
    return topk_val, topk_idx, topk_w


def _load_balance_proxy(topk_idx: Tensor, n_experts: int) -> Tensor:
    """
    Switch/GShard 风格的简洁负载均衡 proxy：importance × load
    - importance：Top-K 被选中的频率（归一到 [0,1]）
    - load：每专家被选中的样本占比
    越小越好；可加权到 aux_loss 中。
    """
    B, K = topk_idx.shape
    counts = torch.bincount(topk_idx.reshape(-1), minlength=n_experts).float().to(topk_idx.device)  # [E]
    load = counts / max(B, 1)                   # 每专家被选概率
    importance = counts / max(B * K, 1)         # Top-K 重要性
    return (importance * load).sum()            # 标量


# ---------------------------- 1) 专用门控：特征融合（FeatureFusionGate） ----------------------------

class FeatureFusionGate(nn.Module):
    """
    面向“特征融合专家”的专用门控：
    将跨模态先验直接纳入路由特征（余弦 / 低秩双线性 / 问题类型提示），
    使“定位/计数/比较/因果”等不同模式更易被送到擅长的融合专家。

    Args:
        in_global:       全局特征维度（通常是 [img; txt] 拼接或其变换）
        dim_img:         图像全局/聚合特征维度
        dim_txt:         文本全局/聚合特征维度
        n_experts:       融合专家数量
        top_k:           每个样本选择的专家数（2~3 常见）
        bilinear_rank:   低秩双线性的秩 r（64/96/128）
        add_cosine:      是否加入余弦相似度先验
        qtype_dim:       问题类型 one-hot 维度（无则 0）
        temperature:     门控温度（越小分布越尖锐）
        noise:           "gumbel"/"gaussian"/None（探索用）
        noise_std:       噪声强度
    """
    def __init__(self,
                 in_global: int,
                 dim_img: int,
                 dim_txt: int,
                 n_experts: int,
                 top_k: int = 2,
                 bilinear_rank: int = 64,
                 add_cosine: bool = True,
                 qtype_dim: int = 0,
                 temperature: float = 1.0,
                 noise: Optional[str] = None,
                 noise_std: float = 1.0) -> None:
        super().__init__()
        assert 1 <= top_k <= n_experts, "top_k 必须在 [1, n_experts] 范围内"
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.noise, self.noise_std = noise, float(noise_std)
        self.add_cosine = bool(add_cosine)
        self.qtype_dim = int(qtype_dim)

        # ① 全局 summary：压缩全局特征，提供样本级语义概括
        self.summary = nn.Linear(in_global, max(1, in_global // 2), bias=False)

        # ② 低秩双线性：img^T (A B^T) txt ≈ (img A) ⊙ (txt B) → 线性池化
        r = int(bilinear_rank)
        self.A = nn.Linear(dim_img, r, bias=False)
        self.B = nn.Linear(dim_txt, r, bias=False)
        self.bilin_pool = nn.Linear(r, max(1, r // 2), bias=False)

        # ③ 门控路由网络：拼接 [summary, 低秩双线性, 余弦(可选), qtype(可选)] → n_experts logits
        in_route = (in_global // 2 or 1) + (r // 2 or 1)
        if self.add_cosine:
            in_route += 1
        if self.qtype_dim > 0:
            in_route += self.qtype_dim
        self.router = MLP(in_dim=in_route, out_dim=n_experts, hidden_mult=2.0, p=0.1)

    @torch.no_grad()
    def _cosine(self, a: Tensor, b: Tensor) -> Tensor:
        """计算余弦相似度（稳定归一化）。返回形状 [B, 1]。"""
        a = F.normalize(a, dim=-1); b = F.normalize(b, dim=-1)
        return (a * b).sum(dim=-1, keepdim=True)

    def forward(self,
                img_feat: Tensor,
                txt_feat: Tensor,
                global_feat: Tensor,
                qtype_onehot: Optional[Tensor] = None) -> Tuple[Tensor, GateMeta]:
        """
        Inputs:
            img_feat:     [B, Di]
            txt_feat:     [B, Dt]
            global_feat:  [B, Dg]
            qtype_onehot: [B, Q]（可选；若 qtype_dim=0 则忽略）
        """
        # 构造路由特征
        summary = self.summary(global_feat)                        # [B, Dg/2]
        zi = self.A(img_feat)                                      # [B, r]
        zt = self.B(txt_feat)                                      # [B, r]
        z_bilin = self.bilin_pool(zi * zt)                         # [B, r/2]
        route: List[Tensor] = [summary, z_bilin]

        if self.add_cosine:
            route.append(self._cosine(img_feat, txt_feat))         # [B, 1]
        if (self.qtype_dim > 0) and (qtype_onehot is not None):
            if qtype_onehot.size(-1) != self.qtype_dim:
                raise ValueError(f"qtype_onehot dim mismatch: expect {self.qtype_dim}, "
                                 f"got {qtype_onehot.size(-1)}")
            route.append(qtype_onehot)

        route_vec = torch.cat(route, dim=-1)                       # [B, R]

        # 门控分布
        logits = self.router(route_vec) / max(self.temperature, 1e-6)  # [B, E]
        logits = _add_noise(logits, self.noise, self.noise_std)
        probs = F.softmax(logits, dim=-1)                               # [B, E]

        # 监控 & 负载均衡
        entropy = (-probs.clamp_min(1e-9).log() * probs).sum(dim=-1).mean()  # 标量
        _, topk_idx, _ = _soft_topk(probs, self.top_k)
        load_balance = _load_balance_proxy(topk_idx, self.n_experts)

        meta: GateMeta = {"topk_idx": topk_idx, "entropy": entropy, "load_balance": load_balance}
        return probs, meta


# ---------------------------- 2) 专用门控：分类头融合（HeadExpertsGate） ----------------------------

class HeadExpertsGate(nn.Module):
    """
    面向“分类头专家”的专用门控：
    注入“不确定性驱动”的路由特征（熵/Top-2 边距/最大置信、原型距离），
    让难例/不确定样本优先走更重的分类头（如深层 Co-Transformer、超网络头）。

    Args:
        in_fused:        上游融合特征维度（进入分类头前）
        num_classes:     类别数（用于草稿 logits 投影）
        n_experts:       分类头专家数量
        top_k:           每个样本选择的专家数
        proj_logits_dim: 将草稿 logits 降维到的维度（信息压缩）
        use_draft:       若外部不提供 draft_logits，是否内置轻量 draft（Linear）
        temperature:     门控温度
        noise:           "gumbel"/"gaussian"/None
        noise_std:       噪声强度
    """
    def __init__(self,
                 in_fused: int,
                 num_classes: int,
                 n_experts: int,
                 top_k: int = 2,
                 proj_logits_dim: int = 128,
                 use_draft: bool = True,
                 temperature: float = 1.0,
                 noise: Optional[str] = None,
                 noise_std: float = 1.0) -> None:
        super().__init__()
        assert 1 <= top_k <= n_experts, "top_k 必须在 [1, n_experts] 范围内"
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.noise, self.noise_std = noise, float(noise_std)
        self.num_classes = int(num_classes)
        self.use_draft = bool(use_draft)

        # ① 融合特征 summary：轻量样本级语义概括
        self.summary = nn.Linear(in_fused, max(32, in_fused // 2), bias=False)

        # ② 轻量草稿头（可选）：若外部不提供 draft_logits，则用它生成初步 logits
        self.draft = nn.Linear(in_fused, num_classes) if self.use_draft else None

        # ③ 草稿 logits 压缩投影：保留“粗判信息”，避免维度过高
        self.logits_proj = nn.Linear(num_classes, proj_logits_dim, bias=False)

        # ④ 门控路由网络：拼接 [summary, logits_proj, entropy, margin, maxp, proto_min, proto_mean]
        in_route = (max(32, in_fused // 2)) + proj_logits_dim + 3 + 2
        self.router = MLP(in_dim=in_route, out_dim=n_experts, hidden_mult=2.0, p=0.1)

    @staticmethod
    def _uncertainty_stats(logits: Tensor, T: float = 1.5) -> Tuple[Tensor, Tensor, Tensor]:
        """
        从草稿 logits 计算不确定性指标：
            entropy = -∑ p log p,  margin = p_top1 - p_top2,  maxp = max(p)
        返回形状各为 [B, 1]
        """
        p = (logits / max(T, 1e-6)).softmax(dim=-1)
        entropy = (-p.clamp_min(1e-9).log() * p).sum(dim=-1, keepdim=True)  # [B,1]
        top2 = p.topk(k=2, dim=-1).values
        margin = (top2[:, :1] - top2[:, 1:2])                                # [B,1]
        maxp = p.max(dim=-1, keepdim=True).values                             # [B,1]
        return entropy, margin, maxp

    @staticmethod
    def _proto_stats(proto_dist: Tensor) -> Tuple[Tensor, Tensor]:
        """
        从原型距离（越小越可信）提取统计量：最小值/均值。返回形状各为 [B,1]。
        若不使用原型距离，请在 forward 传入 None。
        """
        proto_min = proto_dist.min(dim=-1, keepdim=True).values
        proto_mean = proto_dist.mean(dim=-1, keepdim=True)
        return proto_min, proto_mean

    def forward(self,
                fused_feat: Tensor,
                draft_logits: Optional[Tensor] = None,
                proto_dist: Optional[Tensor] = None,
                temp_calib: float = 1.5) -> Tuple[Tensor, GateMeta]:
        """
        Inputs:
            fused_feat:   [B, Df]
            draft_logits: [B, C]（可选；若 None 且 use_draft=True 则内部生成）
            proto_dist:   [B, C]（可选；到类原型的距离）
            temp_calib:   对 draft_logits 做温度校准（默认 1.5）

        Returns:
            probs: [B, E]，专家分布
            meta:  GateMeta，同上
        """
        B = fused_feat.size(0)
        device, dtype = fused_feat.device, fused_feat.dtype

        # 1) 准备不确定性信号（草稿 logits + 简单统计）
        summary = self.summary(fused_feat)                                    # [B, D/2]
        if draft_logits is None:
            if self.draft is None:
                raise ValueError("HeadExpertsGate: draft_logits is None and use_draft=False；"
                                 "请传入 draft_logits 或启用 use_draft=True。")
            draft_logits = self.draft(fused_feat)                              # [B, C]
        entropy, margin, maxp = self._uncertainty_stats(draft_logits, T=temp_calib)  # 各 [B,1]
        logits_proj = self.logits_proj(draft_logits)                           # [B, Pl]

        # 2) 原型距离（可选），无则用 0 占位，保持维度一致
        if proto_dist is not None:
            if proto_dist.size(-1) != self.num_classes:
                raise ValueError(f"proto_dist dim mismatch: expect {self.num_classes}, "
                                 f"got {proto_dist.size(-1)}")
            proto_min, proto_mean = self._proto_stats(proto_dist)              # 各 [B,1]
        else:
            proto_min = proto_mean = torch.zeros(B, 1, device=device, dtype=dtype)

        # 3) 拼接路由特征 → 门控分布
        route_vec = torch.cat(
            [summary, logits_proj, entropy, margin, maxp, proto_min, proto_mean], dim=-1
        )                                                                      # [B, R]

        logits = self.router(route_vec) / max(self.temperature, 1e-6)          # [B, E]
        logits = _add_noise(logits, self.noise, self.noise_std)
        probs = F.softmax(logits, dim=-1)                                      # [B, E]

        # 4) 监控 & 负载均衡
        gate_entropy = (-probs.clamp_min(1e-9).log() * probs).sum(dim=-1).mean()
        _, topk_idx, _ = _soft_topk(probs, self.top_k)
        load_balance = _load_balance_proxy(topk_idx, self.n_experts)

        meta: GateMeta = {"topk_idx": topk_idx, "entropy": gate_entropy, "load_balance": load_balance}
        return probs, meta



