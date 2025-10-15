# -*- coding: utf-8 -*-
"""
极简版 BiomedCLIPBackbone（仅支持“本地目录 + config + bin/pt”）
----------------------------------------------------------------
使用方法：
  args['backbone'] = "/path/to/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
  目录内必须存在：
    - open_clip_config.json
    - open_clip_pytorch_model.bin  或  open_clip_pytorch_model.pt

设计取舍：
  - 只实现你指定的情况B（本地加载），其它来源一概不处理；
  - 维度直接读 config 中的 embed_dim，避免探测模型内部命名差异；
  - 全中文日志 + 明确的错误提示。
"""

import os
import json
import torch
import torch.nn as nn
import open_clip
from open_clip.factory import _MODEL_CONFIGS  # 注册本地模型配置


class BiomedCLIPBackbone(nn.Module):
    def __init__(
        self,
        model_path: str,
        proj_norm: bool = True,     # 是否对输出特征做 LayerNorm，训练更稳
        context_length: int = 256,  # 文本最大长度
    ) -> None:
        super().__init__()
        self.model_path = str(model_path)
        self.context_length = int(context_length)

        # ---------- 1) 校验目录与文件 ----------
        if not os.path.isdir(self.model_path):
            raise RuntimeError(
                f"【Backbone】只支持“本地目录加载”，请传入目录路径：{self.model_path}"
            )

        cfg_path = os.path.join(self.model_path, "open_clip_config.json")
        bin_path = os.path.join(self.model_path, "open_clip_pytorch_model.bin")
        pt_path  = os.path.join(self.model_path, "open_clip_pytorch_model.pt")

        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"【Backbone】缺少配置文件：{cfg_path}")
        if not (os.path.isfile(bin_path) or os.path.isfile(pt_path)):
            raise FileNotFoundError(
                "【Backbone】缺少权重文件：\n"
                f"  - {bin_path}\n"
                f"  - {pt_path}\n"
                "二者至少其一。"
            )

        # ---------- 2) 读 config 并注册“本地模型名” ----------
        with open(cfg_path, "r") as f:
            config_json = json.load(f)

        model_cfg = config_json["model_cfg"]          # 模型骨架配置
        preprocess_cfg = config_json["preprocess_cfg"]  # 预处理参数（图像尺寸/均值/方差等）
        local_model_name = "biomedclip_local"         # 本地自定义名，避免与内置重名

        if local_model_name not in _MODEL_CONFIGS:
            _MODEL_CONFIGS[local_model_name] = model_cfg  # 注册后 open_clip 才能据此构建“正确骨架”

        # ---------- 3) 选择权重文件（优先 .bin） ----------
        weight_file = bin_path if os.path.isfile(bin_path) else pt_path

        # ---------- 4) 调 open_clip 载入模型 + 预处理 ----------
        # 按官方做法：将 preprocess_cfg 以 image_* 传入，确保与训练时一致
        image_kwargs = {f"image_{k}": v for k, v in preprocess_cfg.items()}
        self.clip, _pt, self._image_preprocess = open_clip.create_model_and_transforms(
            model_name=local_model_name,
            pretrained=weight_file,
            **image_kwargs,
        )
        self._tokenizer = open_clip.get_tokenizer(local_model_name)

        # === 关键：对外暴露与数据管道一致的属性名 ===
        self.preprocess = self._image_preprocess  # datas_vqa_rad 会读 backbone.preprocess
        self.preprocess_val = self._image_preprocess  # 兼容有些实现读取 preprocess_val
        self.tokenizer = self._tokenizer  # datas_vqa_rad 会读 backbone.tokenizer

        # ---------- 5) 读 embed_dim 作为输出维度（最简单且可靠） ----------
        embed_dim = int(model_cfg.get("embed_dim", 512))
        self.img_dim = embed_dim
        self.txt_dim = embed_dim

        # 训练时轻量归一化（按需）
        self.norm_img = nn.LayerNorm(self.img_dim) if proj_norm else nn.Identity()
        self.norm_txt = nn.LayerNorm(self.txt_dim) if proj_norm else nn.Identity()

        print("【Backbone】本地配置+权重加载成功：")
        print(f"  - 配置：{cfg_path}")
        print(f"  - 权重：{weight_file}")
        print(f"  - 输出维度：img_dim={self.img_dim}, txt_dim={self.txt_dim}")

    # ---------- 推理/训练期统一接口 ----------
    @torch.no_grad()
    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """输入 Bx3xHxW，返回 Bximg_dim。"""
        feats = self.clip.encode_image(pixel_values)
        return self.norm_img(feats)

    @torch.no_grad()
    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """输入 BxT（open_clip 的 tokenizer 不需要 attention_mask），返回 Bxtxt_dim。"""
        feats = self.clip.encode_text(input_ids)
        return self.norm_txt(feats)

    def forward(self, pixel_values, input_ids, attention_mask=None):
        """返回图文特征及拼接后的全局特征，兼容你们上层融合逻辑。"""
        img_feat = self.encode_image(pixel_values)
        txt_feat = self.encode_text(input_ids, attention_mask)
        global_feat = torch.cat([img_feat, txt_feat], dim=-1)
        return {"img_feat": img_feat, "txt_feat": txt_feat, "global_feat": global_feat}

    # ---------- 数据侧便捷方法 ----------
    def preprocess_image(self, pil_or_ndarray):
        """将 PIL/ndarray 转为模型需要的 pixel_values。"""
        return self._image_preprocess(pil_or_ndarray)

    def tokenize(self, texts: list[str]):
        """将文本列表转为 input_ids / attention_mask（mask 这里统一给全1）。"""
        ids = self._tokenizer(texts, context_length=self.context_length)
        attn = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": attn}
