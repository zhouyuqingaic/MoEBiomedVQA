# bypass_gated_ensembler.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class BypassGatedEnsembler(nn.Module):
    """
    将主模型(main)与旁路(bypass)的logits做按样本自适应融合：
        logits = alpha * logits_main + (1 - alpha) * logits_bypass
    - gate 的输入优先用主模型返回的 'fused' (shape [B, D])；
      若主模型未返回 'fused'，则回退为基于两路logits的置信度统计特征 [B,4]。
    - 返回字典兼容你的 Trainer: {'logits', 'auxiliary_loss', 'fusion_gate_weights'}
    """

    def __init__(
        self,
        main_model: nn.Module,
        bypass_model: nn.Module,
        num_classes: int,
        feat_dim: int | None = None,      # 若 None，则首次前向自动推断
        gate_hidden: int = 256,
        gate_dropout: float = 0.1,
        gate_init_bias: float = 0.0,      # >0 偏向主模型；<0 偏向旁路
        use_classwise_gate: bool = False, # True 表示逐类 gate（[B,C]）；默认标量 gate（更稳）
        gate_entropy_weight: float = 0.0, # 轻微熵正则（鼓励非极端或按需反向）；默认0先关
        diversity_weight: float = 0.0,    # 轻微多样性正则（降低两路相关性）；默认0先关
        freeze_bypass: bool = True,       # 初期建议冻结旁路
    ):
        super().__init__()
        self.main = main_model
        self.bypass = bypass_model
        self.num_classes = num_classes
        self.use_classwise_gate = use_classwise_gate
        self.gate_entropy_weight = gate_entropy_weight
        self.diversity_weight = diversity_weight

        if freeze_bypass:
            for p in self.bypass.parameters():
                p.requires_grad = False
            self.bypass.eval()

        # 若未给 feat_dim，则延迟到首个 forward 再创建 gate
        self._feat_dim = feat_dim
        self._gate = None
        self._gate_hidden = gate_hidden
        self._gate_dropout = gate_dropout
        self._gate_init_bias = gate_init_bias

    def _build_gate(self, in_dim: int):
        out_dim = self.num_classes if self.use_classwise_gate else 1
        gate = nn.Sequential(
            nn.Linear(in_dim, self._gate_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(self._gate_dropout),
            nn.Linear(self._gate_hidden, out_dim),
        )
        with torch.no_grad():
            last = gate[-1]
            if hasattr(last, "bias") and last.bias is not None:
                last.bias.fill_(self._gate_init_bias)
        self._gate = gate

    @staticmethod
    def _fallback_feat(logits_m: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
        """当主模型未返回 'fused' 时，用两路 logits 构造一个简易的置信度+熵特征 [B,4]."""
        with torch.no_grad():
            pm = F.softmax(logits_m, dim=-1).clamp_min(1e-9)
            pb = F.softmax(logits_b, dim=-1).clamp_min(1e-9)
            fm = torch.stack([pm.max(dim=-1).values, -(pm * pm.log()).sum(dim=-1)], dim=-1)  # [B,2]
            fb = torch.stack([pb.max(dim=-1).values, -(pb * pb.log()).sum(dim=-1)], dim=-1)  # [B,2]
            feat = torch.cat([fm, fb], dim=-1)  # [B,4]
        return feat

    # --- 放在类里：辅助函数，跟 METERBypassVQA 的 _unify_inputs 一致风格 ---
    def _unify_inputs(self, *args, **kwargs):
        """
        返回 batch dict：{'pixel_values','input_ids','attention_mask'}
        兼容：
          - forward(pixel_values, input_ids, attention_mask=None)
          - forward(batch_dict)
          - forward(pixel_values=..., input_ids=..., attention_mask=...)
        """
        if len(args) == 1 and isinstance(args[0], dict):
            batch = args[0]
            pv = (batch.get("pixel_values") or batch.get("image") or batch.get("images"))
            ids = (batch.get("input_ids") or batch.get("input") or batch.get("text_ids"))
            mask = batch.get("attention_mask") or batch.get("mask")
        else:
            pv = args[0] if len(args) > 0 else kwargs.get("pixel_values") or kwargs.get("image")
            ids = args[1] if len(args) > 1 else kwargs.get("input_ids") or kwargs.get("input")
            mask = args[2] if len(args) > 2 else kwargs.get("attention_mask") or kwargs.get("mask")
        if pv is None or ids is None:
            raise TypeError(
                "BypassGatedEnsembler.forward expects (pixel_values, input_ids, [attention_mask]) or a batch dict.")
        return {"pixel_values": pv, "input_ids": ids, "attention_mask": mask}

    # --- 替换原 forward 签名与开头几行 ---
    def forward(self, *args, **kwargs):
        batch = self._unify_inputs(*args, **kwargs)

        # 主模型
        out_m = self.main(**batch)
        logits_m = out_m["logits"]
        aux_m = out_m.get("auxiliary_loss", 0.0)

        # 旁路：若冻结就不追踪梯度
        with torch.set_grad_enabled(any(p.requires_grad for p in self.bypass.parameters())):
            # out_b = self.bypass(batch)
            out_b = self.bypass(**batch)

        logits_b = out_b["logits"]

        # gate 输入特征：优先主模型 fused；再尝试旁路 fused；最后回退到 logits 统计
        fused = out_m.get("fused", None)
        if fused is None:
            fused = out_b.get("fused", None)
        if fused is None:
            fused = self._fallback_feat(logits_m, logits_b)  # [B,4]

        # 首次前向时构建 gate
        if self._feat_dim is None:
            self._feat_dim = fused.size(-1)
        if self._gate is None:
            self._build_gate(self._feat_dim)
            self._gate.to(fused.device)

        # gate 计算 α
        gate_logits = self._gate(fused)                        # [B,1] 或 [B,C]
        if self.use_classwise_gate:
            alpha = torch.sigmoid(gate_logits)                 # [B,C]
        else:
            alpha = torch.sigmoid(gate_logits).expand_as(logits_m)  # [B,C]

        # 融合 logits
        logits = alpha * logits_m + (1.0 - alpha) * logits_b   # [B,C]

        # 组装辅助损：主模型 MoE 的 aux + （可选）gate 正则
        aux = torch.as_tensor(0.0, device=logits.device, dtype=logits.dtype)
        # (a) 主模型 aux
        if isinstance(aux_m, torch.Tensor):
            aux = aux + aux_m
        else:
            aux = aux + torch.as_tensor(float(aux_m), device=logits.device, dtype=logits.dtype)

        # (b) gate 熵正则（默认关闭；>0 时鼓励 gate 信息量，可按需要改为惩罚极端）
        if self.gate_entropy_weight > 0:
            p = alpha.clamp_min(1e-9)
            gate_entropy = -(p * p.log() + (1 - p) * (1 - p).clamp_min(1e-9).log())
            aux = aux + self.gate_entropy_weight * gate_entropy.mean()

        # (c) 多样性正则（默认关闭；>0 时鼓励两路输出方向不一致，降低错误相关性）
        if self.diversity_weight > 0:
            m = F.normalize(logits_m.detach(), dim=-1)
            b = F.normalize(logits_b.detach(), dim=-1)
            aux = aux + self.diversity_weight * (1.0 - (m * b).sum(dim=-1).mean())

        # 回传 alpha 便于监控
        return {
            "logits": logits,
            "auxiliary_loss": aux,
            "fusion_gate_weights": alpha,   # 这里是按样本的 α（同形状 [B,C] 或 [B,1] 展开）
        }
