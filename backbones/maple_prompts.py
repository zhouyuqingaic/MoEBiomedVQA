# -*- coding: utf-8 -*-
"""
maple_prompts.py
=================
自包含的 MaPLe（Multi-modal Prompt Learning）实现：
- 深层可学习 Prompt（通用于文本/视觉）
- 文本→视觉的“全耦合”提示：从第 0 层开始，视觉侧提示即为 F(P_text)；不再单独学习视觉提示
- 与 backbone 解耦的“回调式”API：你只需提供逐层的 run_block(i, x) 与初始嵌入序列

用法（示例）
-----------
from maple_prompts import MaPLePromptEngine
engine = MaPLePromptEngine(dim=hidden, num_prompts=8, num_layers=6, prompt_dropout=0.1)

# 文本分支
txt_tokens = backbone.embed_text(input_ids, attention_mask)    # [B,T,D]
def text_run(i, x): return backbone.text_layers[i](x)
txt_out = engine.forward_text_tokens(txt_tokens, text_run, num_layers_total=len(backbone.text_layers))

# 视觉分支
img_patches = backbone.embed_image(pixel_values)               # [B,P,D]
def vis_run(i, x): return backbone.vision_layers[i](x)
img_out = engine.forward_vision_tokens(img_patches, vis_run, num_layers_total=len(backbone.vision_layers))
"""

from typing import Callable, Tuple, Optional
import torch
import torch.nn as nn


# ------------------- 基础：Prompt 配置与深层注入器 -------------------

class PromptConfig:
    """Prompt 配置（只存超参）"""
    def __init__(self, dim: int, num_prompts: int = 8, num_layers: int = 6, dropout: float = 0.0):
        """
        dim:        Transformer 隐层维度（提示维度需一致）
        num_prompts:每层注入的提示个数 N
        num_layers: 前 L 层进行“拼接 -> 过层 -> 切片”的深层传递
        dropout:    提示的 dropout（0~0.2 常见）
        """
        self.dim = int(dim)
        self.num_prompts = int(num_prompts)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)


class DeepPrompt(nn.Module):
    """
    通用深层 Prompt 注入器
    - 通过回调 run_block(i, x) 与外部 Transformer 解耦
    - forward_deep 会在前 L 层进行“注入-传递”，并返回第 L 层的提示输出缓存
    """
    def __init__(self, cfg: PromptConfig):
        super().__init__()
        self.cfg = cfg
        # 可学习提示参数：形状 [N, D]
        self.prompts = nn.Parameter(torch.randn(cfg.num_prompts, cfg.dim) * 0.02)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def get_initial_prompts(self, batch: int, device=None, dtype=None) -> torch.Tensor:
        """复制提示到 batch 维：返回 [B, N, D]"""
        p = self.prompts
        if device is not None:
            p = p.to(device)
        if dtype is not None:
            p = p.to(dtype)
        return p.unsqueeze(0).expand(batch, -1, -1).contiguous()

    def forward_deep(
        self,
        hidden_seq: torch.Tensor,                           # [B, L0, D] 初始序列（文本 token / 视觉 patch）
        run_block: Callable[[int, torch.Tensor], torch.Tensor],
        num_layers_total: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回：
          final_seq         : [B, L0, D] 经过所有层后的序列（L 层前含提示，其后不含）
          last_layer_prompts: [B, N,  D] 第 L 层输出的提示缓存（供耦合使用）
        """
        B, L0, D = hidden_seq.shape
        assert D == self.cfg.dim, f"Prompt dim {self.cfg.dim} must match hidden dim {D}"

        L_maple = min(self.cfg.num_layers, num_layers_total)
        p_curr = self.get_initial_prompts(B, device=hidden_seq.device, dtype=hidden_seq.dtype)
        x = hidden_seq

        # 前 L_maple 层：每层拼接提示、过层、切片提示传递
        for i in range(L_maple):
            x_in = torch.cat([self.drop(p_curr), x], dim=1)          # [B, N+L0, D]
            x_out = run_block(i, x_in)                                # 约定：层不改变序列长度
            p_next, x = x_out[:, :self.cfg.num_prompts, :], x_out[:, self.cfg.num_prompts:, :]
            p_curr = p_next

        last_layer_prompts = p_curr

        # 剩余层：不再注入提示
        for i in range(L_maple, num_layers_total):
            x = run_block(i, x)

        return x, last_layer_prompts


# ------------------- MaPLe：文本→视觉 全耦合提示 -------------------

class MaPLeCoupler(nn.Module):
    """
    文本提示 → 视觉提示 的“翻译器”
    - 这里采用共享 MLP（参数更省，也更稳）。若需每层独立，可改为 nn.ModuleList([...])
    - 输入/输出形状：均 [B, N, D]
    """
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, p_text: torch.Tensor) -> torch.Tensor:
        return self.net(p_text)


class MaPLePromptEngine(nn.Module):
    def __init__(self, dim: int, num_layers: int, num_prompts: int, prompt_dropout: float = 0.1):
        super().__init__()
        self.dim = int(dim)
        self.L = int(num_layers)          # 在前 L 层注入/耦合
        self.N = int(num_prompts)         # 每层 N 个 prompt

        # self.text_prompt = DeepPrompt(dim=self.dim, num_prompts=self.N, dropout=prompt_dropout)
        # 这里改为先构造 PromptConfig，再传给 DeepPrompt
        cfg = PromptConfig(dim=self.dim, num_prompts=self.N, num_layers=self.L, dropout=prompt_dropout)
        self.text_prompt = DeepPrompt(cfg)

        self.coupler = MaPLeCoupler(dim=self.dim)  # 文本prompt -> 视觉prompt
        # 缓存“文本末层的提示”（简化版 MaPLe：一次耦合，复用到视觉前 L 层）
        self._cached_p_txt: torch.Tensor | None = None

    # @torch.no_grad()
    # def reset_state(self):
    #     """一次 batch 的文本->视觉流程开始前，清空缓存。"""
    #     self._cached_p_txt = None
    #
    # def forward_text_tokens(self, x0: torch.Tensor, run_block, num_layers_total: int):
    #     """
    #     x0: [B, T_txt, D]
    #     run_block(i, x): 调用上层第 i 个文本 block, 返回 [B, L, D]
    #     num_layers_total: 文本总层数
    #     返回：文本序列 [B, T_txt, D]
    #     额外副作用：缓存最后一层文本提示 self._cached_p_txt: [B, N, D]
    #     """
    #     B, T, D = x0.shape
    #     assert D == self.dim, f"MaPLe dim={self.dim} but input hidden dim={D}"
    #
    #     # 在前 L 层深注入文本 prompt
    #     x = x0
    #     p_txt_last = None
    #     for i in range(min(self.L, num_layers_total)):
    #         # 在第 i 层前拼接 N 个文本提示
    #         x, p_txt_last = self.text_prompt.forward_deep(x)  # 你已有的API：返回 (拼接序列, 当前层提示)
    #         x = run_block(i, x)
    #
    #     # 后续层常规前向（不再带提示）
    #     for i in range(self.L, num_layers_total):
    #         x = run_block(i, x)
    #
    #     # 缓存“文本末层提示”，供视觉侧耦合使用
    #     self._cached_p_txt = p_txt_last     # [B, N, D]
    #     return x
    #
    # def forward_image_tokens(self, x0: torch.Tensor, run_block, num_layers_total: int):
    #     """
    #     x0: [B, P_img, D] （不含视觉 CLS，仅 patch + pos_embed）
    #     run_block(i, x): 调用上层第 i 个视觉 block, 返回 [B, L, D]
    #     num_layers_total: 视觉总层数
    #     返回：视觉序列 [B, P_img, D]
    #     依赖：必须先跑过 forward_text_tokens，使 self._cached_p_txt 可用
    #     """
    #     B, P, D = x0.shape
    #     assert D == self.dim, f"MaPLe dim={self.dim} but vision hidden dim={D}"
    #
    #     # 文本 -> 视觉：把“最后一层文本提示”映射为“视觉提示”
    #     if self._cached_p_txt is None:
    #         # 兜底策略：若用户没先调用 forward_text_tokens，就用零向量当文本提示
    #         p_txt = torch.zeros(B, self.N, D, device=x0.device, dtype=x0.dtype)
    #     else:
    #         p_txt = self._cached_p_txt
    #
    #     # 一次耦合：得到视觉提示（简化版 MaPLe，复用到前 L 层）
    #     p_vis = self.coupler(p_txt)     # [B, N, D]
    #
    #     x = x0
    #     # 在前 L 层，每层都把同一组 p_vis 拼到序列最前（MaPLe 论文里也有“文本->视觉”单向耦合的实现方式）
    #     for i in range(min(self.L, num_layers_total)):
    #         x = torch.cat([p_vis, x], dim=1)  # [B, N+P, D]
    #         x = run_block(i, x)
    #
    #     # 后续层不再带提示
    #     for i in range(self.L, num_layers_total):
    #         x = run_block(i, x)
    #
    #     return x

    @torch.no_grad()
    def reset_state(self):
        self._cached_p_txt = None

    def forward_text_tokens(self, x0: torch.Tensor, run_block, num_layers_total: int):
        """
        x0: [B, T_txt, D]
        作用：在前 L 层做深层文本 prompt 注入，并缓存“文本末层提示”以供视觉侧耦合
        """
        B, T, D = x0.shape
        assert D == self.dim, f"MaPLe dim={self.dim} but input hidden dim={D}"

        # ✅ 交给 DeepPrompt 一次性完成「前 L 层：注入-过层-切片；后续层：常规」
        x, p_txt_last = self.text_prompt.forward_deep(
            hidden_seq=x0,
            run_block=run_block,
            num_layers_total=num_layers_total,
        )
        # 缓存给视觉侧
        self._cached_p_txt = p_txt_last  # [B, N, D]
        return x

    def forward_image_tokens(self, x0: torch.Tensor, run_block, num_layers_total: int):
        """
        x0: [B, P_img, D]  (不含视觉 CLS，只是 patch + pos)
        作用：在前 L 层把「文本末层提示」经耦合器变为视觉提示，并逐层注入
        """
        B, P, D = x0.shape
        assert D == self.dim, f"MaPLe dim={self.dim} but vision hidden dim={D}"

        # 文本 -> 视觉：若没跑过文本，就用零向量兜底
        if self._cached_p_txt is None:
            p_txt = torch.zeros(B, self.N, D, device=x0.device, dtype=x0.dtype)
        else:
            p_txt = self._cached_p_txt

        # 一次耦合，复用到视觉前 L 层（与“论文开头先将文本提示转为视觉提示”的思路一致）
        p_vis = self.coupler(p_txt)  # [B, N, D]

        x = x0
        L_maple = min(self.L, num_layers_total)
        for i in range(L_maple):
            # ✅ 每层：拼接 -> 过层 -> 切掉前 N 个 prompt，保持序列长度不增长
            x_in = torch.cat([p_vis, x], dim=1)   # [B, N+P, D]
            x_out = run_block(i, x_in)            # 假定层不改长度
            x = x_out[:, self.N:, :]              # 只取掉前 N 个，保留 [B, P, D]

        # 后续层不再带提示
        for i in range(L_maple, num_layers_total):
            x = run_block(i, x)

        return x

