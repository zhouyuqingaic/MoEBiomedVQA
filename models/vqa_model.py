import torch.nn as nn
from models.moe_experts import MultiExpertFusion,MultiExpertClassifier
import torch
import open_clip
import json
import os


class MultiGranularityBiomedVQA(nn.Module):
    def __init__(self,model, num_answers, hidden_dim=512, dropout=0.3):
        super().__init__()

        #设置预训练模型BiomedCLIP
        self.model=model

        # 冻结BiomedCLIP模型参数
        for param in self.model.parameters():
            param.requires_grad = False

        print("成功加载 BiomedCLIP 模型")

        # BiomedCLIP 的输出维度是 512
        input_dim = 512

        # 特征投影层
        self.image_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.text_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # 跨模态注意力
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )

        # 第一层输入维度是 hidden_dim * 2
        self.fusion_layer1 = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim)
        )

        # 第二层融合层输入维度是 hidden_dim
        self.fusion_layer2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim)
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_answers)
        )


    def forward(self, pixel_values, input_ids, attention_mask=None):
        #编码图像
        img_features=self.model.encode_image(pixel_values, normalize=True)

        #编码文本
        txt_features=self.model.encode_text(input_ids, normalize=True)

        # 投影到相同维度
        img_proj = self.image_proj(img_features)
        txt_proj = self.text_proj(txt_features)

        # 跨模态注意力 (图像作为query，文本作为key/value)
        attn_output, attn_weights = self.cross_attn(
            query=img_proj.unsqueeze(1),
            key=txt_proj.unsqueeze(1),
            value=txt_proj.unsqueeze(1)
        )

        # 特征融合 - 修复维度问题
        # img_proj: [batch_size, hidden_dim]
        # attn_output: [batch_size, 1, hidden_dim] -> squeeze: [batch_size, hidden_dim]
        fused = torch.cat([img_proj, attn_output.squeeze(1)], dim=1)  # [batch_size, hidden_dim * 2]

        # 层次化融合
        fused = self.fusion_layer1(fused)  # [batch_size, hidden_dim]
        fused = self.fusion_layer2(fused)  # [batch_size, hidden_dim]

        # 分类
        logits = self.classifier(fused)
        return logits, attn_weights

class MOEEnhanceBiomedVQA(nn.Module):
    """
    MOE增强的BiomedVQA模型
    """
    def __init__(self, model, num_answers, hidden_dim=512, dropout=0.3,
                 num_fusion_experts=10,num_classifier_experts=10):
        super().__init__()

        #BiomedCLIP编码器
        self.model=model

        # BiomedCLIP通常输出512维特征
        clip_output_dim = 512  # 根据实际模型调整

        #冻结全部层
        for param in self.model.parameters():
            param.requires_grad = False

        # 特征投影层 - 如果hidden_dim与clip_output_dim相同，可以跳过投影
        if hidden_dim != clip_output_dim:
            self.image_proj = nn.Sequential(
                nn.Linear(clip_output_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.text_proj = nn.Sequential(
                nn.Linear(clip_output_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
        else:
            # 如果维度相同，使用恒等映射
            self.image_proj = nn.Identity()
            self.text_proj = nn.Identity()
            
        # 跨模态注意力
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, 
            num_heads=8, 
            dropout=dropout,
            batch_first=True
        )

        # MOE融合模块
        self.moe_fusion = MultiExpertFusion(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_experts=num_fusion_experts,
            expert_top_k=min(5, num_fusion_experts)
        )

        # MOE分类头
        self.moe_classifier = MultiExpertClassifier(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_classes=num_answers,
            num_experts=num_classifier_experts,
            expert_top_k=min(5, num_classifier_experts)
        )

        # 辅助损失权重
        self.aux_loss_weight = 0.01

    def _freeze_encoder_layers(self):
        """冻结编码器前几层"""
        # 冻结视觉编码器的前6层
        if hasattr(self.biomedclip.vision_model.encoder, 'layers'):
            for i, layer in enumerate(self.biomedclip.vision_model.encoder.layers):
                if i < 6:
                    for param in layer.parameters():
                        param.requires_grad = False

        # 冻结文本编码器的前6层
        if hasattr(self.biomedclip.text_model.encoder, 'layer'):
            for i, layer in enumerate(self.biomedclip.text_model.encoder.layer):
                if i < 6:
                    for param in layer.parameters():
                        param.requires_grad = False

    def compute_auxiliary_loss(self, gate_weights, importance_target=0.1):
        """计算负载均衡辅助损失"""
        # 专家重要性（平均门控权重）
        expert_importance = gate_weights.mean(dim=0)  # [num_experts]

        # 负载均衡损失 - 鼓励均匀使用专家
        load_balance_loss = ((expert_importance - importance_target) ** 2).mean()

        return load_balance_loss

    def forward(self,pixel_values, input_ids, attention_mask=None):
        # 编码图像 - 使用正确的方法
        img_features = self.model.encode_image(pixel_values, normalize=True)

        # # 编码文本 - 根据参数情况决定
        # if attention_mask is not None:
        #     txt_features = self.model.encode_text(input_ids, attention_mask, normalize=True)
        # else:
        #     txt_features = self.model.encode_text(input_ids, normalize=True)
        txt_features = self.model.encode_text(input_ids, normalize=True)

        # 投影到相同维度
        img_proj = self.image_proj(img_features)
        txt_proj = self.text_proj(txt_features)

        # 跨模态注意力
        attn_output, attn_weights = self.cross_attn(
            query=img_proj.unsqueeze(1), #图像查询文本
            key=txt_proj.unsqueeze(1),
            value=txt_proj.unsqueeze(1)
        )

        # # MOE融合
        # fused_features, fusion_gate_weights = self.moe_fusion(
        #     img_proj, txt_proj
        # )

        #增加夸模态注意力
        fused_features, fusion_gate_weights = self.moe_fusion(img_proj, attn_output.squeeze(1))


        # MOE分类
        logits, classifier_gate_weights = self.moe_classifier(fused_features)

        # 计算辅助损失
        aux_loss = 0.0
        if self.training:
            fusion_aux_loss = self.compute_auxiliary_loss(fusion_gate_weights)
            classifier_aux_loss = self.compute_auxiliary_loss(classifier_gate_weights)
            #易于调参
            aux_loss = (fusion_aux_loss + classifier_aux_loss) * self.aux_loss_weight

        return {
            'logits': logits,
            'fusion_gate_weights': fusion_gate_weights,
            'classifier_gate_weights': classifier_gate_weights,
            'auxiliary_loss': aux_loss
        }