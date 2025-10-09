# meter_fusion.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class METERStyleFusion(nn.Module):
    """
    简化版 METER 融合：
    - 输入：图像特征 img_feat [B, D] 或 [B, Nimg, D]；文本特征 txt_feat [B, D] 或 [B, Ntxt, D]
    - 流程：投影到共同维度 → 添加 [CLS] → 加模态/位置嵌入 → TransformerEncoder 跨模态融合
    - 输出：fused 序列 [B, 1+Nimg+Ntxt, D]，以及 CLS 向量 [B, D]
    """
    def __init__(self, dim=512, n_layers=4, n_heads=8, mlp_ratio=4.0, dropout=0.1,
                 use_cls_token=True, use_layernorm_final=True, max_len=512):
        super().__init__()
        self.dim = dim
        self.use_cls = use_cls_token
        self.pos_embed = nn.Embedding(max_len, dim)
        self.mod_embed = nn.Embedding(3, dim)  # 0: CLS, 1: IMG, 2: TXT
        self.use_ln_final = use_layernorm_final

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=int(dim*mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # 若上游特征维度不等于 dim，可用惰性投影兜底
        self._img_proj = None
        self._txt_proj = None

        if self.use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.final_ln = nn.LayerNorm(dim) if use_layernorm_final else nn.Identity()

    def _maybe_proj(self, x, proj_attr_name, target_dim):
        if x.dim() == 2:    # [B, D] -> [B, 1, D]
            x = x.unsqueeze(1)
        D = x.size(-1)
        if D != target_dim:
            proj = getattr(self, proj_attr_name, None)
            if proj is None:
                proj = nn.Linear(D, target_dim)
                setattr(self, proj_attr_name, proj)
            x = proj(x)
        return x

    def forward(self, img_feat, txt_feat):
        """
        img_feat: [B, D] or [B, Nimg, D]
        txt_feat: [B, D] or [B, Ntxt, D]
        """
        B = img_feat.size(0)
        img = self._maybe_proj(img_feat, "_img_proj", self.dim)    # [B, Nimg, D]
        txt = self._maybe_proj(txt_feat, "_txt_proj", self.dim)    # [B, Ntxt, D]

        seq = []
        mod_ids = []

        if self.use_cls:
            cls_tok = self.cls_token.expand(B, -1, -1)             # [B,1,D]
            seq.append(cls_tok);     mod_ids.append(torch.zeros(B, 1, dtype=torch.long, device=img.device))

        seq.append(img);              mod_ids.append(torch.ones(B, img.size(1), dtype=torch.long, device=img.device))
        seq.append(txt);              mod_ids.append(torch.full((B, txt.size(1)), 2, dtype=torch.long, device=img.device))

        x = torch.cat(seq, dim=1)                                  # [B, L, D]
        mod = torch.cat(mod_ids, dim=1)                            # [B, L]

        # 位置嵌入
        L = x.size(1)
        pos_ids = torch.arange(L, device=x.device).unsqueeze(0).expand(B, -1)  # [B, L]
        x = x + self.pos_embed(pos_ids) + self.mod_embed(mod)

        x = self.encoder(x)                                        # [B, L, D]
        x = self.final_ln(x)
        cls = x[:, 0] if self.use_cls else x.mean(dim=1)
        return x, cls   # fused sequence & pooled/CLS
