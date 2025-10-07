import torch
import torch.nn as nn

class ResMLPSEExpert(nn.Module):
    """
    ResMLP+SE：残差多层感知机 + 通道注意力（轻、稳、常胜将军）
    适合：作为多数专家的“底座”，收敛稳、计算开销小。
    """
    def __init__(self, in_dim, out_dim, dropout=0.1, expand=2):
        super().__init__()
        hid = out_dim * expand
        self.fc1 = nn.Linear(in_dim, hid)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hid, out_dim)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(out_dim)
        # Squeeze-Excitation (通道注意力)
        self.se = nn.Sequential(
            nn.Linear(out_dim, out_dim // 4, bias=False),
            nn.GELU(),
            nn.Linear(out_dim // 4, out_dim, bias=False),
            nn.Sigmoid()
        )
        self.proj = nn.Linear(in_dim, out_dim)  # 残差对齐

    def forward(self, x):
        res = self.proj(x)
        y = self.fc2(self.act(self.fc1(x)))
        y = self.drop(y)
        # 通道注意力
        w = self.se(self.ln(y))
        y = y * w
        return self.ln(y + res)

class FiLMExpert(nn.Module):
    """
    FiLM / Feature-wise Linear Modulation：用文本调制图像
    适合：语义条件强、文字主导的问答（如“是否存在…/哪个部位…”）

    假设 x = [img; txt]，用文本生成 (gamma, beta) 去调制图像，再融合
    """
    def __init__(self, in_dim, out_dim, img_dim=None, txt_dim=None, dropout=0.1):
        super().__init__()
        assert img_dim is not None and txt_dim is not None
        self.img_proj = nn.Linear(img_dim, out_dim)
        self.txt_to_gamma = nn.Linear(txt_dim, out_dim)
        self.txt_to_beta  = nn.Linear(txt_dim, out_dim)
        self.fuse = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x):
        img_dim = self.img_proj.in_features
        txt_dim = self.txt_to_gamma.in_features
        assert x.size(1) == img_dim + txt_dim, \
            f"FiLMExpert expects {img_dim + txt_dim}, got {x.size(1)}"

        img, txt = torch.split(x, [img_dim, txt_dim], dim=1)

        v = self.img_proj(img)
        gamma = self.txt_to_gamma(txt)
        beta = self.txt_to_beta(txt)
        v_mod = v * (1 + torch.tanh(gamma)) + beta
        return self.fuse(v_mod)


class LowRankBilinearExpert(nn.Module):
    """
    低秩双线性（Mutan 风格）：捕捉高阶互作用但计算友好
    适合：复杂交互、需要比简单 MLP 更强的多模态特征耦合。
    
    
    x = [img; txt]，做低秩双线性交互： (U^T img) ⊙ (V^T txt) 再投到 out_dim
    """
    def __init__(self, in_dim, out_dim, img_dim=None, txt_dim=None, rank=32, dropout=0.1):
        super().__init__()
        assert img_dim is not None and txt_dim is not None
        self.U = nn.Linear(img_dim, rank, bias=False)
        self.V = nn.Linear(txt_dim, rank, bias=False)
        self.proj = nn.Sequential(
            nn.Linear(rank, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(out_dim)
        )
        self.skip = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        img_dim = self.U.in_features
        txt_dim = self.V.in_features
        assert x.size(1) == img_dim + txt_dim, \
            f"LowRankBilinearExpert expects {img_dim + txt_dim}, got {x.size(1)}"

        img, txt = torch.split(x, [img_dim, txt_dim], dim=1)
        inter = self.U(img) * self.V(txt)  # [B, rank]
        y = self.proj(inter)  # [B, out_dim]
        return y + self.skip(x)


class GatedAdditiveExpert(nn.Module):
    """
    Gated Additive Fusion（GLU 版）：门控加性融合（稳定、快）
    适合：替代纯 concat-MLP，常作为“不同风格”的专家以增加多样性。
    """
    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.fc_img = nn.Linear(in_dim//2, out_dim)
        self.fc_txt = nn.Linear(in_dim//2, out_dim)
        self.gate   = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.Sigmoid()
        )
        self.out = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim)
        )
        self.skip = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        img, txt = torch.chunk(x, 2, dim=1)
        base = self.fc_img(img) + self.fc_txt(txt)
        g = self.gate(x)
        y = base * g + self.skip(x) * (1 - g)  # GLU风格门控加性
        return self.out(y)

class ChunkedHadamardExpert(nn.Module):
    """
    Chunked Multi-Head Hadamard：分头做元素级交互（极轻量“多头注意力”替代）
    适合：你希望有“多头”感知但不想上真正 self-attention 的场景

    把向量分成 h 个 chunk，逐头做 (W_img h) ⊙ (W_txt h)，最后拼接投影
    """
    def __init__(self, in_dim, out_dim, heads=4, dropout=0.1):
        super().__init__()
        assert in_dim % 2 == 0
        half = in_dim // 2
        self.heads = heads
        self.size_per_head = out_dim // heads
        self.img_proj = nn.Linear(half, self.size_per_head * heads, bias=False)
        self.txt_proj = nn.Linear(half, self.size_per_head * heads, bias=False)
        self.out = nn.Sequential(
            nn.Linear(self.size_per_head * heads, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(out_dim)
        )

    def forward(self, x):
        img, txt = torch.chunk(x, 2, dim=1)
        qi = self.img_proj(img).view(img.size(0), self.heads, self.size_per_head)
        kt = self.txt_proj(txt).view(txt.size(0), self.heads, self.size_per_head)
        inter = (qi * kt).reshape(img.size(0), -1)  # concat heads
        return self.out(inter)

class HyperCondExpert(nn.Module):
    """
    HyperNet 调制：用文本生成对图像投影的“权重偏置”（强表达、略重）
    适合：小数据但文本条件信息很强的情况，专家更容易“专职化”


    文本生成一个小尺度的权重偏置 ΔW, Δb ，用于修饰图像线性层
    """
    def __init__(self, in_dim, out_dim, img_dim=None, txt_dim=None, rank=16, dropout=0.1):
        super().__init__()
        assert img_dim is not None and txt_dim is not None
        self.base = nn.Linear(img_dim, out_dim, bias=True)
        # 文本 -> 低秩因子
        self.txt_to_A = nn.Linear(txt_dim, img_dim * rank, bias=False)
        self.txt_to_B = nn.Linear(txt_dim, rank * out_dim, bias=False)
        self.txt_to_b = nn.Linear(txt_dim, out_dim, bias=False)
        self.norm_act = nn.Sequential(nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout))
        self.skip = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        # >>> 原来是错的：
        # img, txt = torch.split(x, [self.base.in_features,
        #                            self.txt_to_A.in_features // self.base.in_features], dim=1)

        # >>> 正确做法：
        img_dim = self.base.in_features  # 就是 img 的输入维度
        txt_dim = self.txt_to_A.in_features  # 就是 txt 的输入维度（别再除 img_dim 了！）
        assert x.size(1) == img_dim + txt_dim, \
            f"HyperCondExpert expects x dim {img_dim + txt_dim}, got {x.size(1)}"
        img, txt = torch.split(x, [img_dim, txt_dim], dim=1)

        B = x.size(0)
        # 下面这些按你的实现来：rank 从权重形状里推断，避免再手写
        out_dim = self.base.out_features
        rank = self.txt_to_B.out_features // out_dim  # rank = (r*out_dim)/out_dim = r

        A = self.txt_to_A(txt).view(B, img_dim, rank)  # [B, img_dim, r]
        C = self.txt_to_B(txt).view(B, rank, out_dim)  # [B, r, out_dim]
        deltaW = torch.bmm(A, C)  # [B, img_dim, out_dim]

        # Linear 的 weight 形状是 [out_dim, img_dim]，乘法要转置一下
        W = self.base.weight.t().unsqueeze(0)  # [1, img_dim, out_dim]
        y = torch.bmm(img.unsqueeze(1), W + deltaW).squeeze(1)  # [B, out_dim]
        y = y + self.base.bias + self.txt_to_b(txt)
        y = self.norm_act(y)
        return y + self.skip(x)
