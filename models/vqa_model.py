"""
MoE-BiomedVQA 主模型（高可读性 & 注释丰富版）

拓扑：
    BiomedCLIPBackbone
      → FeatureFusionMixer(FeatureFusionGate)     # 特征级专家融合（Top-K 稀疏路由）
      → ClassifierExpertsMixer(HeadExpertsGate)   # 分类头专家融合（Top-K 稀疏路由）
      → logits

工程友好特性：
- forward 返回统一字典：{logits, aux_loss, fusion_gate_weights, classifier_gate_weights}
- 暴露 .backbone 供 Trainer 冻结/解冻
- .set_gate_temperature(tau) 支持门控温度退火（两级门控统一设置）
- .eval_temperature 用于验证阶段温度校准（不改变 argmax，仅改善校准/CE）

注意：
- BiomedCLIP 封装位于 biomedclip_backbone.py（本地/离线加载更稳）
- 若未显式传入专家清单，本文件会构造“合理的重型默认专家组合”，便于直接跑通
"""

from typing import Dict,List,Optional,Tuple
import torch
import torch.nn as nn


# 1) 本地 BiomedCLIP 封装（你前面已落盘）：支持离线加载与稳定的投影向量输出
from backbones.BiomedCLIP_backbone import BiomedCLIPBackbone

# 2) 两级“专用门控”（跨模态先验 / 不确定性先验）
from models.gates import FeatureFusionGate, HeadExpertsGate

# 3) 两级 Mixer（已封装 Top-K 稀疏路由、负载均衡、专家正则聚合等）
from models.experts_mixer import FeatureFusionMixer, ClassifierExpertsMixer

# 4) 重型“特征融合专家”（输出特征向量）
from models.fursion_experts import (
    DeepPerceiverResamplerFusionExpert,
    QFormerXLFusionExpert,
    MultiHeadMUTANXLFusionExpert,
)

# 5) 重型“分类头专家”（输入特征，输出 logits, meta）
from models.classify_experts import (
    DeepCoTransformerClsExpert,
    HierTuckerBilinearClsExpert,
    HyperKronLoRAClsExpert,
    ProtoAdaptiveClsExpert,
)

def _default_fusion_experts(in_dim: int, img_dim: int, txt_dim: int, out_dim: int) -> List[nn.Module]:
    """
    特征融合专家（总计 7 个）：
      - Q-Former XL ×3  ：对齐/推理主力（多实例学到不同注意力子空间）
      - Perceiver-Resampler ×2：全局聚合兜底（长程依赖与跨模态聚合）
      - MultiHead MUTAN ×2：乘性交互细化（计数/比较/关系）

    顺序即默认偏好：先对齐/推理 → 再全局聚合 → 最后乘性细化。
    """
    experts: List[nn.Module] = []

    # 1) 对齐/推理主力：Q-Former XL × 3
    experts.append(QFormerXLFusionExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, out_dim=out_dim))
    experts.append(QFormerXLFusionExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, out_dim=out_dim))
    experts.append(QFormerXLFusionExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, out_dim=out_dim))

    # 2) 全局聚合兜底：Perceiver-Resampler × 2
    experts.append(DeepPerceiverResamplerFusionExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, out_dim=out_dim))
    experts.append(DeepPerceiverResamplerFusionExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, out_dim=out_dim))

    # 3) 细粒度乘性交互：MultiHead MUTAN × 2
    experts.append(MultiHeadMUTANXLFusionExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, out_dim=out_dim))
    experts.append(MultiHeadMUTANXLFusionExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim, out_dim=out_dim))

    return experts


def _default_head_experts(in_dim: int, img_dim: int, txt_dim: int, num_classes: int) -> List[nn.Module]:
    """
    分类头专家（总计 8 个）：
      - DeepCo-Transformer ×3：跨模态推理压轴（主力，负责复杂对齐与多步推理）
      - Hierarchical Tucker ×2：乘性关系细化（对细粒度与组合关系更敏感）
      - Hyper-Kronecker-LoRA ×2：文本条件自适应（长尾/语义漂移更稳）
      - Proto-Adaptive ×1：原型记忆与校准（稳 & 可解释，做最终兜底）

    顺序同样表达偏好：先融合三路推理主力，再叠乘性与超网络，最后由原型兜底。
    """
    experts: List[nn.Module] = []

    # 1) 主力推理头：Deep Co-Transformer × 3
    experts.append(DeepCoTransformerClsExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim,
                                              hid_dim=max(512, in_dim // 2), num_classes=num_classes))
    experts.append(DeepCoTransformerClsExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim,
                                              hid_dim=max(512, in_dim // 2), num_classes=num_classes))
    experts.append(DeepCoTransformerClsExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim,
                                              hid_dim=max(512, in_dim // 2), num_classes=num_classes))

    # 2) 乘性关系头：Hierarchical Tucker × 2
    experts.append(HierTuckerBilinearClsExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim,
                                               hid_dim=max(512, in_dim // 2), num_classes=num_classes))
    experts.append(HierTuckerBilinearClsExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim,
                                               hid_dim=max(512, in_dim // 2), num_classes=num_classes))

    # 3) 文本条件超网络头：Hyper-Kron-LoRA × 2
    experts.append(HyperKronLoRAClsExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim,
                                          hid_dim=max(512, in_dim // 2), num_classes=num_classes))
    experts.append(HyperKronLoRAClsExpert(in_dim=in_dim, img_dim=img_dim, txt_dim=txt_dim,
                                          hid_dim=max(512, in_dim // 2), num_classes=num_classes))

    # 4) 稳健校准头：Proto-Adaptive × 1
    experts.append(ProtoAdaptiveClsExpert(
        in_dim=in_dim,
        num_classes=num_classes,
        img_dim=img_dim,
        txt_dim=txt_dim,
        hid=max(512, in_dim // 2),
        cosine=True))

    return experts




# ---------------------------------------------------------------------
# 主模型：两级专用门控 + 两级 Mixer
# ---------------------------------------------------------------------
class MoEBiomedVQAModel(nn.Module):
    """
    两级 MoE VQA 模型（读者友好版）

    Parameters
    ----------
    num_classes : int
        答案类别数（你的 LabelEncoder/vocab 大小）。
    backbone_path : str
        BiomedCLIP 本地目录或模型名（离线推荐传绝对目录；在线可传 HF 名称）。
    local_files_only : bool
        是否仅从本地加载 BiomedCLIP（默认 True；本地无缓存可改 False）。
    proj_norm : bool
        是否对投影后的 img/text 向量做 LayerNorm（推荐 True）。
    fusion_out_dim : int
        特征融合后的维度（进入分类头的“主表征”）。
    fusion_gate_* / head_gate_* : *
        两级专用门控的关键超参（Top-K、特征先验/不确定性先验等）。
    aux_weight : float
        门控负载均衡 + 各专家正则项的聚合权重（已在 Mixer 内部使用）。
    compute_only_topk : bool
        是否仅计算 Top-K 专家以节省算力（建议 True；显存/速度友好）。

    Forward Inputs
    --------------
    pixel_values : FloatTensor [B, 3, H, W]
    input_ids    : LongTensor  [B, L]
    attention_mask : LongTensor[B, L]
    qtype_onehot : Optional[FloatTensor[B, Q]]
        （可选）问题类型 one-hot/多热，用于 FeatureFusionGate 的先验路由。

    Forward Outputs (dict)
    ----------------------
    "logits"                     : FloatTensor [B, num_classes]
    "aux_loss"                   : FloatTensor 标量（LB + 正则聚合）
    "fusion_gate_weights"        : FloatTensor [B, #fusion_experts]
    "classifier_gate_weights"    : FloatTensor [B, #head_experts]
    """

    def __init__(self,
                 num_classes: int,
                 # Backbone
                 backbone_path: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                 # local_files_only: bool = True,
                 proj_norm: bool = True,
                 # 特征融合门控（跨模态先验）
                 fusion_gate_topk: int = 6,
                 fusion_gate_bilin_rank: int = 64,
                 fusion_gate_add_cosine: bool = True,
                 fusion_gate_qtype_dim: int = 0,
                 # 分类头门控（不确定性/原型先验）
                 head_gate_topk: int = 6,
                 head_gate_proj_logits: int = 128,
                 # Mixer 结构
                 fusion_out_dim: int = 1024,
                 fusion_post_hidden_mult: float = 2.0,
                 fusion_post_dropout: float = 0.1,
                 fusion_droppath: float = 0.1,
                 head_post_calibration: bool = True,
                 head_post_hidden_mult: float = 2.0,
                 head_post_dropout: float = 0.1,
                 # MoE 正则/算力
                 aux_weight: float = 0.02,
                 compute_only_topk: bool = True,
                 # 专家清单（可外部注入；未给则构造默认“重型且互补”组合）
                 fusion_experts: Optional[List[nn.Module]] = None,
                 head_experts: Optional[List[nn.Module]] = None) -> None:
        super().__init__()

        # --- 1) Backbone（暴露为 .backbone，Trainer 可冻结前若干 epoch） ---
        self.backbone = BiomedCLIPBackbone(
            model_path=backbone_path,
            proj_norm=proj_norm,
            # local_files_only=local_files_only
        )

        print(f"\n\nself.backbone:{self.backbone}\n\n")

        self.num_classes = int(num_classes)
        Di, Dt = self.backbone.img_dim, self.backbone.txt_dim
        Dg = Di + Dt  # 全局拼接维度

        # --- 2) 专家缺省组合（若未传入） ---
        if not fusion_experts:
            fusion_experts = _default_fusion_experts(in_dim=Dg, img_dim=Di, txt_dim=Dt, out_dim=fusion_out_dim)
        if not head_experts:
            head_experts = _default_head_experts(in_dim=fusion_out_dim, img_dim=fusion_out_dim//2,
                                                 txt_dim=fusion_out_dim - fusion_out_dim//2,
                                                 num_classes=num_classes)
            # 说明：分类头专家的 in_dim 是融合后的维度；img_dim/txt_dim 的划分仅用于少数结构做内部拆分，
            #       这里用 1:1 近似切分（不会影响绝大多数分类头专家的正确性/稳定性）。

        # --- 3) 两级专用门控 ---
        self.fusion_gate = FeatureFusionGate(
            in_global=Dg, dim_img=Di, dim_txt=Dt,
            n_experts=len(fusion_experts), top_k=fusion_gate_topk,
            bilinear_rank=fusion_gate_bilin_rank,
            add_cosine=fusion_gate_add_cosine,
            qtype_dim=fusion_gate_qtype_dim,
            temperature=1.0, noise=None, noise_std=1.0
        )
        self.head_gate = HeadExpertsGate(
            in_fused=fusion_out_dim, num_classes=num_classes,
            n_experts=len(head_experts), top_k=head_gate_topk,
            proj_logits_dim=head_gate_proj_logits, use_draft=True,
            temperature=1.0, noise=None, noise_std=1.0
        )

        # --- 4) 两级 Mixer（内部已实现 Top-K 稀疏路由、aux 汇总、深层后处理等） ---
        self.feature_mixer = FeatureFusionMixer(
            fusion_experts=fusion_experts,
            gate=self.fusion_gate,
            in_dim=Dg, out_dim=fusion_out_dim,
            top_k=fusion_gate_topk,
            post_hidden_mult=fusion_post_hidden_mult,
            post_dropout=fusion_post_dropout,
            droppath=fusion_droppath,
            aux_weight=aux_weight,
            compute_only_topk=compute_only_topk,
        )
        self.classifier_mixer = ClassifierExpertsMixer(
            head_experts=head_experts,
            gate=self.head_gate,
            num_classes=num_classes,
            top_k=head_gate_topk,
            aux_weight=aux_weight,
            compute_only_topk=compute_only_topk,
            post_calibration=head_post_calibration,
            post_hidden_mult=head_post_hidden_mult,
            post_dropout=head_post_dropout,
        )

        # --- 5) 验证阶段的温度校准（Trainer 在 validate 前可临时修改） ---
        self.eval_temperature: float = 1.0

    # ----------------- 训练期辅助：门控温度退火 -----------------
    def set_gate_temperature(self, tau: float) -> None:
        """
        统一设置两级门控的温度（τ 越小分布越尖锐）。
        建议：训练早期开大（~2.0），随后线性退火到 1.0 甚至 0.8。
        """
        t = float(tau)
        self.fusion_gate.temperature = t
        self.head_gate.temperature = t

    # ----------------------------- 前向 -----------------------------
    def forward(self,
                pixel_values: torch.Tensor,      # [B, 3, H, W]
                input_ids: torch.Tensor,         # [B, L]
                attention_mask: torch.Tensor,    # [B, L]
                qtype_onehot: Optional[torch.Tensor] = None  # [B, Q]（可选）
                ) -> Dict[str, torch.Tensor]:
        """
        Step 1) Backbone：得到 img_feat / txt_feat / global_feat
        Step 2) FeatureFusionMixer（带跨模态先验门控）→ fused_feat
        Step 3) ClassifierExpertsMixer（带不确定性/原型门控）→ logits
        Step 4) 汇总 aux_loss；若为 eval 模式且设置了 eval_temperature，对 logits 做温度缩放
        """
        # 1) 编码
        backs = self.backbone(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        img_feat: torch.Tensor = backs["img_feat"]        # [B, Di]
        txt_feat: torch.Tensor = backs["txt_feat"]        # [B, Dt]
        global_feat: torch.Tensor = backs["global_feat"]  # [B, Dg]

        # 2) 特征融合（专家 + 门控）
        fused_feat, meta_fuse = self.feature_mixer(
            img_feat=img_feat,
            txt_feat=txt_feat,
            global_feat=global_feat,
            qtype_onehot=qtype_onehot
        )  # fused_feat: [B, fusion_out_dim]

        # 3) 分类头融合（专家 + 门控）
        logits, meta_head = self.classifier_mixer(
            fused_feat=fused_feat,
            draft_logits=None,   # 若你有外部“草稿头”可传入以增强不确定性估计
            proto_dist=None,     # 若你有“类原型距离”可传入以增强先验
            temp_calib=1.5
        )  # logits: [B, num_classes]

        # 4) 汇总 aux，并在 eval 时做温度校准（不影响 argmax）
        aux_loss = meta_fuse["aux_loss"] + meta_head["aux_loss"]
        if (not self.training) and (self.eval_temperature != 1.0):
            logits = logits / max(float(self.eval_temperature), 1e-6)

        return {
            "logits": logits,
            "aux_loss": aux_loss,
            "fusion_gate_weights": meta_fuse["gate_probs"],
            "classifier_gate_weights": meta_head["gate_probs"],
        }





