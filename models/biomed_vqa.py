import torch.nn as nn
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


    def forward(self, pixel_values, input_ids, attention_mask):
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