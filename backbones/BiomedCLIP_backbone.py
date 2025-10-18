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
from backbones.maple_prompts import MaPLePromptEngine


class BiomedCLIPBackbone(nn.Module):
    def __init__(
        self,
        model_path: str,
        proj_norm: bool = True,     # 是否对输出特征做 LayerNorm，训练更稳
        context_length: int = 256,  # 文本最大长度
        maple_num_layers: int = 6,  # <<< 新增
        maple_num_prompts: int = 8,  # <<< 新增
        maple_dropout: float = 0.1,  # <<< 新增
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


        # ====== 将 open_clip 的内部模块包一层，先做“塔识别 + 挂层” ======
        # ---- 文本塔：CLIP vs HuggingFace BERT ----
        self.text_mode = None  # "clip" or "bert"
        self.maple_available = False  # 实现逐层前向后置 True

        if hasattr(self.clip, "transformer"):
            # open_clip 原生 CLIP 文本塔
            self.text_mode = "clip"
            txt_tr = self.clip.transformer
            self.text_layers = nn.ModuleList(list(txt_tr.resblocks))
            self.token_embedding = self.clip.token_embedding
            self.text_pos_embed = self.clip.positional_embedding
            self.text_ln_final = self.clip.ln_final
            self.text_width = self.text_pos_embed.shape[-1]
            self.maple_available = True

        elif hasattr(self.clip, "text") and hasattr(self.clip.text, "transformer"):
            # BiomedCLIP 的 HFTextEncoder(BertModel)
            self.text_mode = "bert"
            self.hf_text = self.clip.text.transformer  # 即 BertModel
            self.maple_available = True
        else:
            raise RuntimeError("未知文本塔：既无 .transformer 也无 .text.transformer")

        # ---- 视觉塔：timm ViT（TimmModel.trunk）优先；否则 open_clip ViT ----
        if hasattr(self.clip.visual, "trunk"):
            trunk = self.clip.visual.trunk  # timm VisionTransformer
            self.vision_layers = nn.ModuleList(list(trunk.blocks))
            self.v_patch_embed = trunk.patch_embed
            self.v_pos_embed = getattr(trunk, "pos_embed", None)  # [1, 1+P, D]
            self.v_cls_token = getattr(trunk, "cls_token", None)  # [1, 1, D]
            self.v_norm_pre = getattr(trunk, "norm_pre", nn.Identity())
            assert self.v_pos_embed is not None, "timm ViT 未检测到 pos_embed"
        else:
            vis = self.clip.visual
            self.vision_layers = nn.ModuleList(list(vis.transformer.resblocks))
            self.v_conv1 = vis.conv1
            self.v_pos_embed = getattr(vis, "positional_embedding", getattr(vis, "pos_embed", None))
            self.v_cls_token = getattr(vis, "class_embedding", None)
            self.v_norm_pre = vis.ln_pre
            assert self.v_pos_embed is not None, "open_clip ViT 未检测到 pos_embed/positional_embedding"

        # ====== 现在计算隐藏维度，并创建 MaPLe ======
        if self.text_mode == "clip":
            hidden_text_dim = int(self.text_width)  # 一般 512/768
        elif self.text_mode == "bert":
            hidden_text_dim = int(self.hf_text.config.hidden_size)  # 768
        else:
            raise RuntimeError("unknown text tower")

        hidden_vision_dim = int(self.v_pos_embed.shape[-1])  # timm/open_clip 都可取

        # 常规 BiomedCLIP：两者都是 768；若不等，通常要分别建两套 prompt（此处先断言）
        print(f"[MaPLe] hidden_text_dim={hidden_text_dim}, hidden_vision_dim={hidden_vision_dim}")
        assert hidden_text_dim == hidden_vision_dim, \
            f"text/vision hidden dim mismatch: {hidden_text_dim} vs {hidden_vision_dim}"

        prompt_dim = hidden_text_dim  # 关键：MaPLe 的 prompt 维度=编码器隐藏维度（不是 512 的投影维度）

        # 创建 MaPLe 引擎（用 __init__ 的 3 个入参）
        self.maple = MaPLePromptEngine(
            dim=prompt_dim,
            num_layers=maple_num_layers,
            num_prompts=maple_num_prompts,
            prompt_dropout=maple_dropout,
        )

    #--------------------增加针对Maple的两对“token 级前向”------------------------
    def embed_text(self, input_ids: torch.Tensor, attention_mask=None) -> torch.Tensor:
        """
        返回 [B, T, D] 文本 token 序列嵌入（不经过 transformer）
        - CLIP：token_embedding + pos_embed
        - BERT：hf_text.embeddings(input_ids)
        """
        if self.text_mode == "clip":
            x = self.token_embedding(input_ids).to(self.text_pos_embed.dtype)
            pe = self.text_pos_embed
            if pe.dim() == 2:  # [context, D]
                x = x + pe[:x.size(1), :].unsqueeze(0).to(x.dtype)
            else:  # [1, context, D]
                x = x + pe[:, :x.size(1), :].to(x.dtype)
            return x

        elif self.text_mode == "bert":
            return self.hf_text.embeddings(input_ids)  # BertEmbeddings: [B,T,D]

        else:
            raise RuntimeError("未知文本塔模式")

    def embed_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        返回不带视觉 CLS 的 patch 序列 [B, P, D]（不经过 transformer）
        - timm ViT：trunk.patch_embed(img) -> [B,P,D]，然后 + pos_embed[:,1:,:]
        - open_clip ViT：沿用 conv1 + reshape 的旧逻辑（上面 __init__ 里已兜底）
        """
        if hasattr(self, "v_patch_embed"):  # timm 路径
            x = self.v_patch_embed(pixel_values)  # [B,P,D]
            pos_wo_cls = self.v_pos_embed[:, 1:, :]           # [1,P,D]
            x = x + pos_wo_cls[:, :x.size(1), :].to(x.dtype)  # 对齐长度
            x = self.v_norm_pre(x)                            # 你这版是 Identity
            return x

        # ---- open_clip ViT 兜底路径 ----
        x = self.v_conv1(pixel_values)                  # [B, D, H/ps, W/ps]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # [B,P,D]
        if self.v_pos_embed.shape[1] == x.shape[1] + 1:
            pos_wo_cls = self.v_pos_embed[:, 1:, :]
        else:
            pos_wo_cls = self.v_pos_embed[:, :x.shape[1], :]
        x = x + pos_wo_cls.to(x.dtype)
        x = self.v_norm_pre(x)
        return x

    def encode_text_tokens_with_maple(self, input_ids, attention_mask=None):
        """
        文本 token 级前向（MaPLe 深层提示注入）：
        - 先通过 embed_text 得到 [B,T,D]
        - 前 L 层：MaPLe 会把提示拼在序列前端；BERT 路径要同步扩展 attention_mask
        """
        assert self.maple is not None and self.maple_available, "maple 引擎未创建或不支持"
        self.maple.reset_state()
        x0 = self.embed_text(input_ids, attention_mask)  # [B,T,D]
        B, T, D = x0.shape
        device = x0.device

        if self.text_mode == "clip":
            def run_block(i, x):  # x:[B,L,D]
                return self.text_layers[i](x)

            return self.maple.forward_text_tokens(x0, run_block, num_layers_total=len(self.text_layers))

        # -------- BERT：逐层扩 mask 的闭包 --------
        if attention_mask is None:
            base_mask = torch.ones(B, T, device=device, dtype=torch.long)  # 1=可见
        else:
            base_mask = attention_mask.to(device).long()

        bert_layers = self.hf_text.encoder.layer
        num_layers_total = len(bert_layers)

        def run_block(i, x):  # x:[B,L,D]
            Lx = x.size(1)
            if Lx > T:  # 当前层在“注入阶段”：前端多了 N 个 prompt
                N = Lx - T
                prompt_ones = torch.ones(B, N, device=device, dtype=base_mask.dtype)
                m = torch.cat([prompt_ones, base_mask], dim=1)  # [B, N+T]
            else:
                m = base_mask

            # BERT 的 additive mask: [B,1,1,L]，可见=0，遮挡=-1e4
            attn = (1.0 - m.float()) * -10000.0
            attn = attn[:, None, None, :]  # [B,1,1,L]

            out = bert_layers[i](x, attention_mask=attn)[0]  # 取 hidden_states
            return out

        return self.maple.forward_text_tokens(x0, run_block, num_layers_total)


    def encode_image_tokens_with_maple(self, pixel_values):
        """
        视觉 token 级前向（MaPLe）：
        - 文本→视觉耦合下，视觉侧第 i 层的 prompt 来自文本侧第 i-1 层（引擎内部已处理）
        - 这里只需提供逐层 block 的前向
        """
        assert self.maple is not None and self.maple_available, "maple 引擎未创建或不支持"
        x0 = self.embed_image(pixel_values)     # [B,P,D]

        if hasattr(self, "vision_layers"):  # timm 或 open_clip 都会有
            def run_block(i, x):            # x:[B,L,D]
                return self.vision_layers[i](x)
            return self.maple.forward_image_tokens(x0, run_block, num_layers_total=len(self.vision_layers))

        raise RuntimeError("未检测到 vision_layers，无法进行视觉 token 前向")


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
