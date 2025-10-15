"""
两级“重型”专家融合器（FeatureFusionMixer / ClassifierExpertsMixer）：
- 结合专用门控（FeatureFusionGate / HeadExpertsGate）进行 Top-K 稀疏路由
- 仅算 Top-K（可选）减少算力；自动汇总 experts 的正则项为 aux_loss
- 深层后处理头（SwiGLU/DropPath/LayerNorm）提升非线性表达与校准稳定性

依赖：
- gates.FeatureFusionGate, gates.HeadExpertsGate  (专用门控)
- fursion_experts.*        (特征融合专家，输出特征向量)
- classify_experts.*       (分类头专家，输出 logits)

形状约定：
- 图文拼接向量：x = torch.cat([img_feat, txt_feat], dim=-1)  # [B, in_dim]
- 特征融合专家：forward(x) -> out 或 (out, meta)；out: [B, out_dim]
- 分类头专家：  forward(feats) -> (logits, meta)；logits: [B, C]

作者建议：
- 使用 FeatureFusionGate 注入跨模态先验（余弦/双线性/Qtype）
- 使用 HeadExpertsGate 注入不确定性先验（熵/margin/maxp/原型距离）

参考：专用门控实现（gates.py）；重型专家实现（fursion_experts.py / classify_experts.py）
"""

from typing import List, Tuple, Dict, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- 依赖：专用门控 ----
from models.gates import FeatureFusionGate, HeadExpertsGate  # :contentReference[oaicite:3]{index=3}


# ----------------------------- 公共小组件 / 工具 -----------------------------

class DropPath(nn.Module):
    """Stochastic Depth：按样本随机丢弃残差分支，缓解过拟合。"""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        mask.floor_()
        return x * mask / keep


def _sum_aux_from_meta(meta: Optional[Dict], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    汇总专家 meta["aux_components"]（标量项）→ 标量 Tensor。
    兼容：meta=None / 不含 aux_components。
    """
    acc = torch.tensor(0.0, device=device, dtype=dtype)
    if isinstance(meta, dict):
        comps = meta.get("aux_components", {})
        if isinstance(comps, dict):
            for v in comps.values():
                acc = acc + torch.as_tensor(v, device=device, dtype=dtype)
    return acc


# ----------------------------- 1) 特征融合专家 Mixer -----------------------------

class FeatureFusionMixer(nn.Module):
    """
    将一组“特征融合专家”的输出融合为更强的融合特征（Feature-level Ensemble）。
    - 路由：使用 FeatureFusionGate（支持跨模态先验 + Top-K 稀疏）
    - 计算：可选只算 Top-K 的专家（compute_only_topk=True）以节省算力
    - 后处理：深层 MLP + LayerNorm + DropPath 残差，提升非线性表达能力
    - 正则：自动汇总专家正则（meta["aux_components"]）+ 门控负载均衡 → meta["aux_loss"]

    forward 输入：
        img_feat:       [B, Di] —— 图像全局/聚合特征
        txt_feat:       [B, Dt] —— 文本全局/聚合特征
        global_feat:    [B, Dg] —— 全局融合特征（常取 [img;txt] 或其线性变换）
        qtype_onehot:   [B, Q]  ——（可选）问题类型 one-hot/多热
    输出：
        fused: [B, out_dim]
        meta:  {
            "gate_probs": [B, E], "gate_topk_idx": [B, K],
            "gate_entropy": scalar, "aux_loss": scalar
        }
    """
    def __init__(self,
                 fusion_experts: List[nn.Module],
                 gate: FeatureFusionGate,
                 in_dim: int,
                 out_dim: int,
                 top_k: int = 2,
                 post_hidden_mult: float = 2.0,
                 post_dropout: float = 0.1,
                 droppath: float = 0.1,
                 aux_weight: float = 0.02,
                 compute_only_topk: bool = False):
        super().__init__()
        assert isinstance(gate, FeatureFusionGate), "gate 必须是 FeatureFusionGate"
        assert isinstance(fusion_experts, (list, nn.ModuleList)) and len(fusion_experts) > 0
        self.experts = nn.ModuleList(fusion_experts)
        self.gate = gate
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.top_k = min(top_k, len(self.experts))
        self.aux_weight = float(aux_weight)
        self.compute_only_topk = bool(compute_only_topk)

        # 融合后处理头（重型；LayerNorm + MLP + DropPath 残差）
        self.post = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, int(out_dim * post_hidden_mult)),
            nn.GELU(),
            nn.Dropout(post_dropout),
            nn.Linear(int(out_dim * post_hidden_mult), out_dim),
            nn.Dropout(post_dropout),
        )
        self.dp = DropPath(droppath)

    def forward(self,
                img_feat: torch.Tensor,
                txt_feat: torch.Tensor,
                global_feat: torch.Tensor,
                qtype_onehot: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        计算步骤：
        1) 门控：基于跨模态先验得到每样本的专家分布 probs（Top-K）
        2) 专家：对 x=[img;txt] 前向，取 Top-K 输出做加权求和
        3) 后处理：深层 MLP + DropPath 残差
        4) aux：专家正则 + 负载均衡
        """
        device, dtype = global_feat.device, global_feat.dtype
        # 1) 门控（跨模态先验）
        probs, gmeta = self.gate(img_feat, txt_feat, global_feat, qtype_onehot)  # [B,E]
        topk_val, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)            # [B,K]
        # 稳定权重
        topk_w = F.softmax(topk_val - topk_val.max(dim=-1, keepdim=True).values, dim=-1)

        # 2) 专家前向
        x = torch.cat([img_feat, txt_feat], dim=-1)  # [B, in_dim]
        assert x.size(-1) == self.in_dim, f"in_dim mismatch: expect {self.in_dim}, got {x.size(-1)}"

        if self.compute_only_topk:
            # 只算 Top-K 的专家（按 batch 汇总去重）
            uniq = torch.unique(topk_idx)
            cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for i in uniq.tolist():
                out_i = self.experts[i](x)
                if isinstance(out_i, tuple):
                    out_i, meta_i = out_i
                    reg_i = _sum_aux_from_meta(meta_i, device, dtype)
                else:
                    reg_i = torch.tensor(0.0, device=device, dtype=dtype)
                cache[i] = (out_i, reg_i)

            # 组装 [B, K, D]
            outs = []
            reg_sum = torch.tensor(0.0, device=device, dtype=dtype)
            for b in range(x.size(0)):
                row = []
                for j in range(self.top_k):
                    idx = int(topk_idx[b, j].item())
                    o, r = cache[idx]
                    row.append(o[b:b+1, ...])  # [1, D]
                    reg_sum = reg_sum + r
                outs.append(torch.cat(row, dim=0).unsqueeze(0))  # [1, K, D]
            expert_outs = torch.cat(outs, dim=0)  # [B, K, out_dim]
        else:
            # 计算所有专家，然后 gather Top-K
            stacked, reg_sum = [], torch.tensor(0.0, device=device, dtype=dtype)
            for e in self.experts:
                r = e(x)
                if isinstance(r, tuple):
                    o, m = r
                    reg_sum = reg_sum + _sum_aux_from_meta(m, device, dtype)
                else:
                    o = r
                stacked.append(o.unsqueeze(1))  # [B,1,D]
            all_outs = torch.cat(stacked, dim=1)  # [B,E,D]
            expert_outs = torch.gather(
                all_outs, 1, topk_idx.unsqueeze(-1).expand(-1, -1, all_outs.size(-1))
            )  # [B,K,D]

        # Top-K 加权融合
        fused = (expert_outs * topk_w.unsqueeze(-1)).sum(dim=1)  # [B, D]
        # 3) 后处理（残差）
        fused = fused + self.dp(self.post(fused))

        # 4) aux = 门控负载均衡 + 专家正则
        aux = self.aux_weight * (gmeta["load_balance"] + reg_sum)
        meta = {
            "gate_probs": probs,
            "gate_topk_idx": gmeta["topk_idx"],
            "gate_entropy": gmeta["entropy"],
            "aux_loss": aux,
        }
        return fused, meta


# ----------------------------- 2) 分类头专家 Mixer -----------------------------

class ClassifierExpertsMixer(nn.Module):
    """
    将一组“分类头专家”的 logits 融合为最终预测（Logits-level Ensemble）。
    - 路由：使用 HeadExpertsGate（不确定性 & 原型先验）
    - 计算：可选只算 Top-K 专家（compute_only_topk=True）
    - 后处理（可选）：SwiGLU/MLP 对融合 logits 做轻校准（提高稳健性）
    - 正则：专家正则 + 门控负载均衡 → meta["aux_loss"]

    forward 输入：
        fused_feat:   [B, Df] —— 上游融合特征（来自 FeatureFusionMixer）
        draft_logits: [B, C]  —— （可选）外部轻量草稿头；若 None 且 gate.use_draft=True，则内部自算
        proto_dist:   [B, C]  —— （可选）到类原型的距离（越小越可信）
        temp_calib:   float   —— （可选）门控侧用于计算不确定性的温度（默认 1.5）
    输出：
        logits: [B, C]
        meta:   同上（含 aux_loss）
    """
    def __init__(self,
                 head_experts: List[nn.Module],
                 gate: HeadExpertsGate,
                 num_classes: int,
                 top_k: int = 2,
                 aux_weight: float = 0.02,
                 compute_only_topk: bool = False,
                 post_calibration: bool = True,
                 post_hidden_mult: float = 2.0,
                 post_dropout: float = 0.1):
        super().__init__()
        assert isinstance(gate, HeadExpertsGate), "gate 必须是 HeadExpertsGate"
        assert isinstance(head_experts, (list, nn.ModuleList)) and len(head_experts) > 0
        self.experts = nn.ModuleList(head_experts)
        self.gate = gate
        self.num_classes = int(num_classes)
        self.top_k = min(top_k, len(self.experts))
        self.aux_weight = float(aux_weight)
        self.compute_only_topk = bool(compute_only_topk)

        # 可选：对融合 logits 做轻量校准（LayerNorm + 深层 MLP）
        if post_calibration:
            hid = max(256, int(num_classes * post_hidden_mult))
            self.post = nn.Sequential(
                nn.LayerNorm(num_classes),
                nn.Linear(num_classes, hid),
                nn.GELU(),
                nn.Dropout(post_dropout),
                nn.Linear(hid, num_classes),
            )
        else:
            self.post = nn.Identity()

    def forward(self,
                fused_feat: torch.Tensor,
                draft_logits: Optional[torch.Tensor] = None,
                proto_dist: Optional[torch.Tensor] = None,
                temp_calib: float = 1.5) -> Tuple[torch.Tensor, Dict]:
        """
        计算步骤：
        1) 门控：基于不确定性（entropy/margin/maxp）与原型距离得到 prob（Top-K）
        2) 专家：计算各分类头 logits，取 Top-K 做加权求和
        3) 后处理：轻量校准映射（可选）
        4) aux：专家正则 + 负载均衡
        """
        device, dtype = fused_feat.device, fused_feat.dtype

        # 1) 门控（不确定性 & 原型）
        probs, gmeta = self.gate(
            fused_feat, draft_logits=draft_logits, proto_dist=proto_dist, temp_calib=temp_calib
        )  # [B,E]
        topk_val, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)   # [B,K]
        topk_w = F.softmax(topk_val - topk_val.max(dim=-1, keepdim=True).values, dim=-1)

        # 2) 分类头专家前向
        if self.compute_only_topk:
            uniq = torch.unique(topk_idx)
            cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for i in uniq.tolist():
                lo_i, meta_i = self.experts[i](fused_feat)  # 强约定：(logits, meta)
                reg_i = _sum_aux_from_meta(meta_i, device, dtype)
                cache[i] = (lo_i, reg_i)

            # 组装 [B,K,C]
            logits_sel = []
            reg_sum = torch.tensor(0.0, device=device, dtype=dtype)
            for b in range(fused_feat.size(0)):
                row = []
                for j in range(self.top_k):
                    idx = int(topk_idx[b, j].item())
                    lo, r = cache[idx]
                    row.append(lo[b:b+1, ...])  # [1, C]
                    reg_sum = reg_sum + r
                logits_sel.append(torch.cat(row, dim=0).unsqueeze(0))  # [1, K, C]
            expert_logits = torch.cat(logits_sel, dim=0)              # [B, K, C]
        else:
            logits_all, reg_sum = [], torch.tensor(0.0, device=device, dtype=dtype)
            for e in self.experts:
                logits_e, meta_e = e(fused_feat)
                logits_all.append(logits_e.unsqueeze(1))              # [B,1,C]
                reg_sum = reg_sum + _sum_aux_from_meta(meta_e, device, dtype)
            logits_all = torch.cat(logits_all, dim=1)                 # [B,E,C]
            expert_logits = torch.gather(
                logits_all, 1, topk_idx.unsqueeze(-1).expand(-1, -1, logits_all.size(-1))
            )  # [B,K,C]

        # Top-K 加权融合 + 后处理
        logits = (expert_logits * topk_w.unsqueeze(-1)).sum(dim=1)     # [B, C]
        logits = self.post(logits)

        # 4) aux = 门控负载均衡 + 专家正则
        aux = self.aux_weight * (gmeta["load_balance"] + reg_sum)
        meta = {
            "gate_probs": probs,
            "gate_topk_idx": gmeta["topk_idx"],
            "gate_entropy": gmeta["entropy"],
            "aux_loss": aux,
        }
        return logits, meta