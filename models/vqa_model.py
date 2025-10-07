import torch.nn as nn
from models.moe_structure import MultiExpertFusion,MultiExpertClassifier
import torch
import open_clip
import json
import os

class MOEEnhanceBiomedVQA(nn.Module):
    def __init__(self, model, num_answers, hidden_dim=512, dropout=0.3,
                 #MoE超参:透传给融合门控/分类门控
                 expert_top_k=4, gate_temperature=1.0, gate_gumbel=False):
        super().__init__()

        """
        - backbone: 你的 BiomedCLIP（保持冻结/分组学习率由 Trainer 管）
        - fusion:   多专家融合（输入 img/text 各 512，经 MoE 融合到 hidden_dim）
        - classifier: 多专家分类头（吃 [img;txt] 拼接向量，输出 num_answers）
        """
        self.backbone = model
        self.hidden_dim = hidden_dim
        self.num_answers = num_answers

        # 你原来从 backbone 取到的图像/文本特征维度
        self.img_dim = 512  # 举例：按你的工程里实际维度填写
        self.txt_dim = 512  # 举例：按你的工程里实际维度填写

        # === 融合端 MoE（输入 img/txt，各 512；输出 hidden_dim）===
        #   这里的 MultiExpertFusion 会在 forward(img, txt) 内部做 cat/交互/专家路由
        self.fusion = MultiExpertFusion(
            input_dim=self.img_dim,
            hidden_dim=hidden_dim,
            expert_top_k=expert_top_k,
            gate_temperature=gate_temperature,
            gate_gumbel=gate_gumbel
        )

        # === 分类头 MoE（输入为 [img;txt] 拼接，维度 1024）===
        #   分类专家族里有按段切分的（LowRank/FiLM/HyperCond），需要 img_dim/txt_dim
        self.classifier = MultiExpertClassifier(
            input_dim=self.img_dim + self.txt_dim,  # x_cls = [img; txt]
            hidden_dim=hidden_dim,
            num_classes=num_answers,
            expert_top_k=expert_top_k,
            img_dim=self.img_dim,
            txt_dim=self.txt_dim,
            dropout=dropout
        )

    # 供 Trainer 退火门控温度（训练中从 1.5 -> 1.0）
    def set_gate_temperature(self, tau: float):
        # 融合门控
        if hasattr(self.fusion, "gate"):
            self.fusion.gate.temperature = float(tau)
        # 分类门控（如果实现里也暴露了 temperature，可一起退火）
        if hasattr(self.classifier, "classifier_gate") and hasattr(self.classifier.classifier_gate, "temperature"):
            self.classifier.classifier_gate.temperature = float(tau)

    def forward(self, pixel_values, input_ids, attention_mask):
        # # 1) 优先使用 encode_image / encode_text（很多 CLIP 封装都提供）
        # if hasattr(self.backbone, "encode_image") and hasattr(self.backbone, "encode_text"):
        #     img_feat = self.backbone.encode_image(pixel_values)
        #     # encode_text 有的只接收 input_ids，有的支持 attention_mask——做个兜底
        #     try:
        #         txt_feat = self.backbone.encode_text(input_ids=input_ids, attention_mask=attention_mask)
        #     except TypeError:
        #         txt_feat = self.backbone.encode_text(input_ids)
        # else:
        #     # 2) 没有 encode_* 时，检查 forward 的签名
        #     # 2a) 常见：forward(image, text_tokens)
        #     try:
        #         img_feat, txt_feat = self.backbone(pixel_values, input_ids)
        #     except TypeError:
        #         # 2b) 一些实现要求把文本打包成 dict（HF BERT 风格）
        #         txt_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        #         img_feat, txt_feat = self.backbone(pixel_values, txt_inputs)
        #
        # # 后续流程不变
        # fused, fusion_probs = self.fusion(img_feat, txt_feat)
        # logits = self.classifier(fused)
        # return {
        #     "logits": logits,
        #     "auxiliary_loss": torch.tensor(0.0, device=logits.device),
        #     "fusion_gate_weights": fusion_probs,
        #     "classifier_gate_weights": None
        # }

        # —— 取 backbone 特征（已兼容 encode_* / forward 两种写法）——
        if hasattr(self.backbone, "encode_image") and hasattr(self.backbone, "encode_text"):
            img_feat = self.backbone.encode_image(pixel_values)
            try:
                txt_feat = self.backbone.encode_text(input_ids=input_ids, attention_mask=attention_mask)
            except TypeError:
                txt_feat = self.backbone.encode_text(input_ids)
        else:
            try:
                img_feat, txt_feat = self.backbone(pixel_values, input_ids)
            except TypeError:
                txt_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
                img_feat, txt_feat = self.backbone(pixel_values, txt_inputs)

        # —— 融合端 MoE：输出 fused（给可视化/对齐用，可不直接分类）——
        fused, fusion_probs = self.fusion(img_feat, txt_feat)

        # —— 分类头 MoE：吃 [img;txt] 拼接，直出 logits ——   ★ 新增/替换
        x_cls = torch.cat([img_feat, txt_feat], dim=1)  # [B, 1024]
        logits, cls_gate = self.classifier(x_cls)  # [B, C], [B, E]

        return {
            "logits": logits,
            "auxiliary_loss": torch.tensor(0.0, device=logits.device),  # 若后续加负载均衡/稀疏正则，在此累加
            "fusion_gate_weights": fusion_probs,
            "classifier_gate_weights": cls_gate
        }
