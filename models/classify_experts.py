import torch
import torch.nn as nn

# =============== 基础块 ===============
class QuickGELU(nn.Module):
    def forward(self, x): return x * torch.sigmoid(1.702 * x)

# =============== 1) ResMLP+SE（分类版） ===============
class ResMLPSEClsExpert(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, num_classes: int,
                 dropout: float = 0.1, expand: int = 2):
        super().__init__()
        mid = hid_dim * expand
        self.fc1 = nn.Linear(in_dim, mid)
        self.act = QuickGELU()
        self.fc2 = nn.Linear(mid, hid_dim)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hid_dim)
        self.se = nn.Sequential(
            nn.Linear(hid_dim, max(1, hid_dim // 4), bias=False),
            QuickGELU(),
            nn.Linear(max(1, hid_dim // 4), hid_dim, bias=False),
            nn.Sigmoid()
        )
        self.proj_res = nn.Linear(in_dim, hid_dim)
        self.head = nn.Linear(hid_dim, num_classes)

    def forward(self, x):
        res = self.proj_res(x)
        y = self.fc2(self.act(self.fc1(x)))
        y = self.drop(y)
        w = self.se(self.ln(y))
        y = self.ln(y * w + res)
        return self.head(y)  # [B, C]

# =============== 2) Gated Additive（分类版） ===============
class GatedAdditiveClsExpert(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        assert in_dim % 2 == 0, "expect fused input [img;txt] with even in_dim"
        half = in_dim // 2
        self.fc_img = nn.Linear(half, hid_dim)
        self.fc_txt = nn.Linear(half, hid_dim)
        self.gate   = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.Sigmoid())
        self.fuse   = nn.Sequential(
            nn.LayerNorm(hid_dim),
            QuickGELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
        )
        self.head = nn.Linear(hid_dim, num_classes)

    def forward(self, x):
        img, txt = torch.chunk(x, 2, dim=1)
        base = self.fc_img(img) + self.fc_txt(txt)        # [B, H]
        g = self.gate(x)                                  # [B, H]
        y = self.fuse(base * g + (1 - g) * base)          # 简化 GLU
        return self.head(y)                               # [B, C]

# =============== 3) Chunked Hadamard（分类版，极轻） ===============
class ChunkedHadamardClsExpert(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, num_classes: int,
                 heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert in_dim % 2 == 0, "expect fused input [img;txt]"
        self.heads = heads
        self.img_proj = nn.Linear(in_dim // 2, hid_dim)
        self.txt_proj = nn.Linear(in_dim // 2, hid_dim)
        self.post = nn.Sequential(
            nn.LayerNorm(hid_dim),
            QuickGELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
        )
        self.head = nn.Linear(hid_dim, num_classes)

    def forward(self, x):
        img, txt = torch.chunk(x, 2, dim=1)
        vi = self.img_proj(img)                           # [B, H]
        vt = self.txt_proj(txt)                           # [B, H]
        # 分块 Hadamard
        h = self.heads
        assert vi.size(1) % h == 0, "hid_dim must be divisible by heads"
        chunk = vi.size(1) // h
        vi = vi.view(vi.size(0), h, chunk)
        vt = vt.view(vt.size(0), h, chunk)
        v = (vi * vt).reshape(vi.size(0), -1)            # [B, H]
        v = self.post(v)
        return self.head(v)                               # [B, C]

# =============== 4) 低秩双线性（分类版） ===============
class LowRankBilinearClsExpert(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, num_classes: int,
                 img_dim: int, txt_dim: int, rank: int = 32, dropout: float = 0.1):
        super().__init__()
        assert img_dim + txt_dim == in_dim, f"in_dim({in_dim}) ≠ img_dim+txt_dim({img_dim}+{txt_dim})"
        self.U = nn.Linear(img_dim, rank, bias=False)
        self.V = nn.Linear(txt_dim, rank, bias=False)
        self.proj = nn.Sequential(
            nn.Linear(rank, hid_dim),
            QuickGELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hid_dim),
            nn.Linear(hid_dim, hid_dim)
        )
        self.skip = nn.Linear(in_dim, hid_dim)
        self.head = nn.Linear(hid_dim, num_classes)

    def forward(self, x):
        img, txt = torch.split(x, [self.U.in_features, self.V.in_features], dim=1)
        inter = self.U(img) * self.V(txt)                 # [B, r]
        y = self.proj(inter) + self.skip(x)               # [B, H]
        return self.head(y)                               # [B, C]

# =============== 5) FiLM（分类版） ===============
class FiLMClsExpert(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, num_classes: int,
                 img_dim: int, txt_dim: int, dropout: float = 0.1):
        super().__init__()
        assert img_dim + txt_dim == in_dim
        self.img_proj = nn.Linear(img_dim, hid_dim)
        self.txt_to_gamma = nn.Linear(txt_dim, hid_dim)
        self.txt_to_beta  = nn.Linear(txt_dim, hid_dim)
        self.fuse = nn.Sequential(
            nn.LayerNorm(hid_dim),
            QuickGELU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim)
        )
        self.head = nn.Linear(hid_dim, num_classes)

    def forward(self, x):
        img, txt = torch.split(x, [self.img_proj.in_features, self.txt_to_gamma.in_features], dim=1)
        v = self.img_proj(img)
        gamma = self.txt_to_gamma(txt)
        beta  = self.txt_to_beta(txt)
        v_mod = v * (1 + torch.tanh(gamma)) + beta
        y = self.fuse(v_mod)
        return self.head(y)

# =============== 6) HyperCond（分类版，最重） ===============
class HyperCondClsExpert(nn.Module):
    """
    生成低秩增量权重 ΔW，对一个基础 Linear(img_dim->hid_dim) 做条件化，再接分类头。
    """
    def __init__(self, in_dim: int, hid_dim: int, num_classes: int,
                 img_dim: int, txt_dim: int, rank: int = 16, dropout: float = 0.1):
        super().__init__()
        assert img_dim + txt_dim == in_dim
        self.img_dim = img_dim
        self.txt_dim = txt_dim
        self.base = nn.Linear(img_dim, hid_dim, bias=True)
        # 产生 A∈R^{img_dim×r}, C∈R^{r×hid_dim}, b∈R^{hid_dim}
        self.txt_to_A = nn.Linear(txt_dim, img_dim * rank, bias=False)
        self.txt_to_C = nn.Linear(txt_dim, rank * hid_dim, bias=False)
        self.txt_to_b = nn.Linear(txt_dim, hid_dim, bias=True)
        self.norm_act = nn.Sequential(nn.LayerNorm(hid_dim), QuickGELU(), nn.Dropout(dropout))
        self.head = nn.Linear(hid_dim, num_classes)
        self.skip = nn.Linear(in_dim, hid_dim)

    def forward(self, x):
        img, txt = torch.split(x, [self.img_dim, self.txt_dim], dim=1)
        B = x.size(0)
        out_dim = self.base.out_features
        rank = self.txt_to_C.out_features // out_dim

        A = self.txt_to_A(txt).view(B, self.img_dim, rank)    # [B, I, r]
        C = self.txt_to_C(txt).view(B, rank, out_dim)         # [B, r, O]
        dW = torch.bmm(A, C)                                  # [B, I, O]

        W = self.base.weight.t().unsqueeze(0)                 # [1, I, O]
        y = torch.bmm(img.unsqueeze(1), W + dW).squeeze(1)    # [B, O]
        y = y + self.base.bias + self.txt_to_b(txt)
        y = self.norm_act(y) + self.skip(x)
        return self.head(y)                                   # [B, C]
