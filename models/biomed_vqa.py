import torch.nn as nn
import torch
import open_clip
import json
import os


class MultiGranularityBiomedVQA(nn.Module):
    def __init__(self, num_answers, hidden_dim=512, dropout=0.3):
        super().__init__()

        # 使用 open_clip 加载 BiomedCLIP 模型
        model_path = "/home/zhouyuqing/Models/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

        print("正在使用 open_clip 加载 BiomedCLIP 模型...")

        try:
            # 加载配置
            with open(os.path.join(model_path, "open_clip_config.json"), 'r') as f:
                config = json.load(f)

            # 注册模型配置
            model_name = "biomedclip_local"
            if model_name not in open_clip.factory._MODEL_CONFIGS:
                open_clip.factory._MODEL_CONFIGS[model_name] = config["model_cfg"]

            # 加载模型
            self.model, _, _ = open_clip.create_model_and_transforms(
                model_name=model_name,
                pretrained=os.path.join(model_path, 'open_clip_pytorch_model.bin'),
            )

            self.tokenizer = open_clip.get_tokenizer(model_name)

            # 冻结模型参数
            for param in self.model.parameters():
                param.requires_grad = False

            print("成功加载 BiomedCLIP 模型")
            self.use_open_clip = True

        except Exception as e:
            print(f"加载 BiomedCLIP 失败: {e}")
            print("使用标准 CLIP 模型作为替代")
            self._initialize_with_clip()
            self.use_open_clip = False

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

        # 修复融合层 - 第一层输入维度是 hidden_dim * 2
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

    def _initialize_with_clip(self):
        """使用标准 CLIP 模型作为替代"""
        from transformers import CLIPModel
        print("使用 CLIP 模型作为替代")
        self.biomedclip = CLIPModel.from_pretrained("openai/clip-vit-base-patch16")

        # 冻结模型参数
        for param in self.biomedclip.parameters():
            param.requires_grad = False

    def forward(self, pixel_values, input_ids, attention_mask):
        if self.use_open_clip:
            # open_clip 模型的前向传播
            # 编码图像
            img_features = self.model.encode_image(pixel_values, normalize=False)

            # 编码文本 - 简化处理
            batch_size = input_ids.shape[0]
            text_features = []

            # 由于 open_clip 的 tokenizer 与 transformers 不同，我们需要简化处理
            # 这里我们假设 input_ids 已经是适合 open_clip 的格式
            for i in range(batch_size):
                # 提取非填充的 token
                non_pad_mask = attention_mask[i] == 1
                if non_pad_mask.sum() == 0:
                    # 如果所有token都是填充的，使用一个token
                    text_tokens = torch.tensor([[0]]).to(pixel_values.device)
                else:
                    non_pad_tokens = input_ids[i][non_pad_mask].unsqueeze(0)
                    # 限制序列长度
                    max_len = min(non_pad_tokens.shape[1], 77)  # CLIP最大长度是77
                    text_tokens = non_pad_tokens[:, :max_len]

                text_feat = self.model.encode_text(text_tokens, normalize=False)
                text_features.append(text_feat)

            txt_features = torch.cat(text_features, dim=0)
        else:
            # transformers CLIP 模型的前向传播
            # 限制序列长度
            max_len = min(input_ids.shape[1], 77)
            input_ids = input_ids[:, :max_len]
            attention_mask = attention_mask[:, :max_len]

            outputs = self.biomedclip(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            img_features = outputs.image_embeds
            txt_features = outputs.text_embeds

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