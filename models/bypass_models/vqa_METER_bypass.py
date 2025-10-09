# vqa_METER_bypass.py

import torch
import torch.nn as nn
from models.bypass_models.fusion_METER import METERStyleFusion
from models.bypass_models.classify_METER import METERStyleClassifier

class METERBypassVQA(nn.Module):
    """
    作为旁路模型使用的 METER 风格 VQA 分类器。
    兼容两种前向接口：
      1) 三参：forward(pixel_values, input_ids, attention_mask=None)
      2) batch-dict：forward({"image"/"pixel_values":..., "input_ids":..., "attention_mask":...})
    """
    def __init__(self, clip_backbone, feat_dim=512, num_classes=64,
                 fusion_layers=4, fusion_heads=8, fusion_mlp_ratio=4.0,
                 use_cls_token=True, dropout=0.1):
        super().__init__()
        self.backbone = clip_backbone
        self.feat_dim = feat_dim

        self.fusion = METERStyleFusion(
            dim=feat_dim, n_layers=fusion_layers, n_heads=fusion_heads,
            mlp_ratio=fusion_mlp_ratio, dropout=dropout,
            use_cls_token=use_cls_token, use_layernorm_final=True, max_len=512
        )
        self.classifier = METERStyleClassifier(in_dim=feat_dim, num_classes=num_classes, hidden=feat_dim, dropout=dropout)

    # ---------------- 关键：统一多种输入形式 ----------------
    def _unify_inputs(self, *args, **kwargs):
        """
        返回 (pixel_values, input_ids, attention_mask)
        支持：
          - forward(pixel_values, input_ids, attention_mask=None)
          - forward(batch_dict) 其中图像键可为 ["pixel_values","image","images"]
                                 文本键可为 ["input_ids","input","text_ids"]
                                 mask 键可为 ["attention_mask","mask"]
        """
        if len(args) == 1 and isinstance(args[0], dict):
            batch = args[0]
            pixel_values = batch.get("pixel_values", None)
            if pixel_values is None:
                pixel_values = batch.get("image", None)
            if pixel_values is None:
                pixel_values = batch.get("images", None)

            input_ids = batch.get("input_ids", None)
            if input_ids is None:
                input_ids = batch.get("input", None)
            if input_ids is None:
                input_ids = batch.get("text_ids", None)

            attention_mask = batch.get("attention_mask", None)
            if attention_mask is None:
                attention_mask = batch.get("mask", None)
        else:
            # 位置参数优先
            pixel_values = args[0] if len(args) > 0 else kwargs.get("pixel_values", kwargs.get("image"))
            input_ids    = args[1] if len(args) > 1 else kwargs.get("input_ids", kwargs.get("input"))
            attention_mask = args[2] if len(args) > 2 else kwargs.get("attention_mask", kwargs.get("mask", None))

        if pixel_values is None or input_ids is None:
            raise ValueError("METERBypassVQA.forward expects image(pixel_values) and input_ids.")

        return pixel_values, input_ids, attention_mask

    # ---------------- 编码器：按是否冻结自动决定是否需要梯度 ----------------
    def _encode_image(self, images):
        requires_grad = any(p.requires_grad for p in self.backbone.parameters())
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        with ctx:
            # 兼容 open_clip / 你的 BiomedCLIP 封装
            if hasattr(self.backbone, "encode_image"):
                img_feat = self.backbone.encode_image(images)
            elif hasattr(self.backbone, "visual") and callable(getattr(self.backbone.visual, "encode_image", None)):
                img_feat = self.backbone.visual.encode_image(images)
            else:
                # 如果你的 backbone.forward(images) 直接输出图像特征
                img_feat = self.backbone(images)

        # 统一区分：如果是特征图/序列则保持，否则 squeeze 成 [B, D]
        if img_feat.dim() == 4:      # [B, C, H, W] -> GAP
            img_feat = img_feat.mean(dim=[2,3])
        # [B, Nimg, D] 或 [B, D] 都可，fusion 里有惰性投影兜底
        return img_feat

    def _encode_text(self, input_ids, attention_mask=None):
        requires_grad = any(p.requires_grad for p in self.backbone.parameters())
        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        with ctx:
            if hasattr(self.backbone, "encode_text"):
                try:
                    txt_feat = self.backbone.encode_text(input_ids, attention_mask=attention_mask)
                except TypeError:
                    txt_feat = self.backbone.encode_text(input_ids)
            else:
                # 如果 backbone 里是 text_encoder
                text_enc = getattr(self.backbone, "text_encoder", None)
                if text_enc is None:
                    raise AttributeError("Backbone has no encode_text/text_encoder.")
                txt_feat = text_enc(input_ids, attention_mask=attention_mask)

        # [B, Ntxt, D] 或 [B, D] 都可
        return txt_feat

    # ---------------- 关键：兼容多形态入参的 forward ----------------
    def forward(self, *args, **kwargs):
        pixel_values, input_ids, attention_mask = self._unify_inputs(*args, **kwargs)

        # 编码到图文向量
        img_feat = self._encode_image(pixel_values)                 # [B, D] or [B, Nimg, D]
        txt_feat = self._encode_text(input_ids, attention_mask)     # [B, D] or [B, Ntxt, D]

        # METER 风格跨模态融合
        fused_seq, fused_cls = self.fusion(img_feat, txt_feat)      # [B, L, D], [B, D]
        logits = self.classifier(fused_cls)                         # [B, C]

        return {
            "logits": logits,
            "auxiliary_loss": torch.as_tensor(0.0, device=logits.device, dtype=logits.dtype),
            "fused": fused_cls,                                     # 提供给外层 gate 用
        }
