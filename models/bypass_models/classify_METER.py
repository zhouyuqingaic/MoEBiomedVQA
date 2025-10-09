# meter_head.py
import torch.nn as nn
import torch.nn.functional as F

class METERStyleClassifier(nn.Module):
    """
    简单的 LayerNorm + MLP 分类头；输入是 CLS（或池化）后的融合向量 [B, D]
    """
    def __init__(self, in_dim=512, num_classes=64, hidden=512, dropout=0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, fused_cls):
        logits = self.head(fused_cls)
        return logits
