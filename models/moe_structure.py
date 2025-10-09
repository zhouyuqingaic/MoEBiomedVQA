import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fursion_experts import (ResMLPSEExpert,FiLMExpert,
                                    LowRankBilinearExpert,GatedAdditiveExpert,
                                    ChunkedHadamardExpert,HyperCondExpert)

from models.classify_experts import (ResMLPSEClsExpert,GatedAdditiveClsExpert,
                                     ChunkedHadamardClsExpert,LowRankBilinearClsExpert,
                                     FiLMClsExpert,HyperCondClsExpert)

class MOEGate(nn.Module):
    def __init__(self, input_dim, num_experts, top_k=2, temperature=1.0, gumbel_noise=False):
        super().__init__()
        self.gate_network = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Linear(input_dim // 2, num_experts)
        )
        self.top_k = top_k
        self.temperature = temperature
        self.gumbel_noise = gumbel_noise

    @staticmethod
    def _gumbel(shape, device):
        u = torch.rand(shape, device=device)
        return -torch.log(-torch.log(u + 1e-9) + 1e-9)

    def forward(self, x):
        # 仅返回 logits；top-k & softmax 由上层做，避免重复
        logits = self.gate_network(x)  # [B, E]
        if self.gumbel_noise and self.training:
            logits = logits + self._gumbel(logits.shape, logits.device)
        return logits / max(self.temperature, 1e-6)

class MultiExpertFusion(nn.Module):
    """
    融合多特征融合专家
    """
    def __init__(self, input_dim, hidden_dim, expert_top_k=4,
                 gate_temperature=1.0, gate_gumbel=False):
        super().__init__()
        self.expert_top_k = expert_top_k


        img_dim = input_dim
        txt_dim = input_dim

        #创建多位专家
        self.experts = nn.ModuleList(
            # 6 × ResMLPSE（轻、稳）
            [ResMLPSEExpert(input_dim * 2, hidden_dim, dropout=0.1, expand=2) for _ in range(6)]
            +
            # 6 × GatedAdditive（轻）
            [GatedAdditiveExpert(input_dim * 2, hidden_dim, dropout=0.1) for _ in range(6)]
            +
            # 5 × ChunkedHadamard（极轻）
            [ChunkedHadamardExpert(input_dim * 2, hidden_dim, heads=4, dropout=0.1) for _ in range(5)]
            +
            # 3 × LowRankBilinear（中等计算）
            [LowRankBilinearExpert(input_dim * 2, hidden_dim,
                                   img_dim=img_dim, txt_dim=txt_dim,
                                   rank=32, dropout=0.1) for _ in range(3)]
            +
            # 3 × FiLM（文本调制）
            [FiLMExpert(input_dim * 2, hidden_dim,
                        img_dim=img_dim, txt_dim=txt_dim,
                        dropout=0.1) for _ in range(3)]
            +
            # 1 × HyperCond（最重，点缀）
            [HyperCondExpert(input_dim * 2, hidden_dim,
                             img_dim=img_dim, txt_dim=txt_dim,
                             rank=16, dropout=0.1)]
        )

        # —— 你已有的 self.experts 列表在此之上定义 —— #
        self.num_experts = len(self.experts)  # 修复：用实际专家数
        # 门控：只产出 logits，top-k 在 forward 里做一次
        self.gate = MOEGate(input_dim*4, self.num_experts,
                            top_k=self.expert_top_k,
                            temperature=gate_temperature,
                            gumbel_noise=gate_gumbel)
        # 输出投影 + 残差短路（更稳）
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.residual = nn.Linear(input_dim * 2, hidden_dim)

    def _aggregate_topk(self, expert_outputs, topk_idx, topk_w):
        """
        expert_outputs: dict{eid -> Tensor[B, D]} 仅包含被选中的专家
        topk_idx: LongTensor[B, K]
        topk_w:  Tensor[B, K] (已 softmax)
        return: Tensor[B, D]
        """
        B, K = topk_idx.shape
        D = next(iter(expert_outputs.values())).size(-1)
        # 收集每个样本对应专家的输出
        gathered = []
        for b in range(B):
            outs = [expert_outputs[int(eid)][b] for eid in topk_idx[b].tolist()]
            gathered.append(torch.stack(outs, dim=0))  # [K, D]
        stacked = torch.stack(gathered, dim=0)         # [B, K, D]
        return (stacked * topk_w.unsqueeze(-1)).sum(dim=1)  # [B, D]

    def forward(self, img_features, txt_features):
        B = img_features.size(0)
        # 基础特征
        base_fusion = torch.cat([img_features, txt_features], dim=1)  # [B, 2*F]

        # # —— 1) 路由：仅一次 top-k —— #
        # gate_input = 0.5 * (img_features + txt_features)              # [B, F]
        # logits = self.gate(gate_input)                                # [B, E]

        #让门控“看得懂关系”，别再用均值做路由
        v, t = img_features, txt_features
        gate_input = torch.cat([v, t, v * t, (v - t).abs()], dim=1)  # [B, 4F]
        logits = self.gate(gate_input)  # [B, E]

        # 稳定 softmax：减去每行 max
        topk_w_raw, topk_idx = torch.topk(logits, self.expert_top_k, dim=-1)  # [B,K]
        # topk_w = torch.softmax(topk_w_raw, dim=-1)                                 # [B,K]
        #稳定 softmax，避免数值飙升 
        topk_w = torch.softmax(topk_w_raw - topk_w_raw.max(dim=-1, keepdim=True).values, dim=-1)

        # —— 2) 懒计算：只前向“被选择”的专家 —— #
        # 找到本 batch 用到的专家集合
        uniq_eids = torch.unique(topk_idx)                            # [U]
        expert_outputs = {}
        for eid in uniq_eids.tolist():
            expert_outputs[eid] = self.experts[eid](base_fusion)      # [B, D]

        # 加权汇聚
        fused = self._aggregate_topk(expert_outputs, topk_idx, topk_w)  # [B, D]

        # 残差与投影
        out = self.output_proj(fused) + self.residual(base_fusion)

        # # —— 3) 统计信息（用于 aux loss / 监控） —— #
        # with torch.no_grad():
        #     # 负载：每个专家被选中的次数（归一化）
        #     counts = torch.bincount(uniq_eids, minlength=self.num_experts).float()  # [E] 仅粗略统计
        #     # 门控熵（越大越均匀）
        #     probs = torch.softmax(logits, dim=-1)                                   # [B, E]

        # —— 3) 统计信息 + 负载均衡 aux loss（以 topk 为准） —— #
        # 说明：
        # - importance: 各专家平均被选中的“概率/频度”近似
        # - load: 各专家在本 batch 被选中的样本占比（基于 topk 索引的严格计数）
        B, K = topk_idx.size()  # [B, K]

        # 每个专家被 top-k 命中的总次数（严格计数）
        counts = torch.bincount(
            topk_idx.reshape(-1),
            minlength=self.num_experts
        ).float().to(logits.device)                         # [E]

        # 负载（被分配到该专家的样本占比）
        load = counts / B                                   # [E]

        # 重要性（门控的平均分配情况，近似用命中频次/B/K）
        importance = counts / (B * K)                       # [E]
        # 也可改成：importance = torch.softmax(logits, dim=-1).mean(dim=0)

        # 负载均衡损失（Shazeer 风格）
        aux_loss = (importance * load).sum() * 0.02         # 系数可调 0.01~0.05

        # （可选）门控熵用于监控
        with torch.no_grad():
            probs = torch.softmax(logits, dim=-1)           # [B, E]
            entropy = (-probs.clamp_min(1e-9).log() * probs).sum(dim=-1).mean()

        # 返回“主输出 + meta”
        meta = {
            "gate_probs": probs,  # [B, E]
            "gate_topk_idx": topk_idx,  # [B, K]
            "aux_loss": aux_loss,  # 标量张量
            "gate_entropy": entropy,  # 标量张量
        }

        # 返回与原接口兼容：主输出 + gate 权重（这里给概率）
        # 若你想严丝合缝兼容旧签名，可把 gate_weights 定义为 probs 或者把 topk 稀疏权重返回
        return out, meta


class MultiExpertClassifier(nn.Module):
    """融合多专家分类头"""

    def __init__(self, input_dim, hidden_dim, num_classes,
                 expert_top_k: int = 4,
                 img_dim: int = None, txt_dim: int = None, dropout: float = 0.1):
        super().__init__()
        assert img_dim is not None and txt_dim is not None

        # 1) 实际创建专家列表（你那套 6+6+5+3+3+1）
        """
        24 个分类专家：
          6 × ResMLPSECls
          6 × GatedAdditiveCls
          5 × ChunkedHadamardCls
          3 × LowRankBilinearCls (rank=32)
          3 × FiLMCls
          1 × HyperCondCls (rank=16)
        输入 x 形状： [B, img_dim + txt_dim]
        """
        in_dim=img_dim+txt_dim
        self.classifier_experts = nn.ModuleList(
            # 6 × ResMLPSECls
            [ResMLPSEClsExpert(in_dim, hidden_dim, num_classes, dropout=dropout, expand=2) for _ in range(6)]
            +
            # 6 × GatedAdditiveCls
            [GatedAdditiveClsExpert(in_dim, hidden_dim, num_classes, dropout=dropout) for _ in range(6)]
            +
            # 5 × ChunkedHadamardCls
            [ChunkedHadamardClsExpert(in_dim, hidden_dim, num_classes, heads=4, dropout=dropout) for _ in range(5)]
            +
            # 3 × LowRankBilinearCls (rank=32)
            [LowRankBilinearClsExpert(in_dim, hidden_dim, num_classes, img_dim, txt_dim, rank=32, dropout=dropout)
             for _ in range(3)]
            +
            # 3 × FiLMCls
            [FiLMClsExpert(in_dim, hidden_dim, num_classes, img_dim, txt_dim, dropout=dropout) for _ in range(3)]
            +
            # 1 × HyperCondCls (rank=16)
            [HyperCondClsExpert(in_dim, hidden_dim, num_classes, img_dim, txt_dim, rank=16, dropout=dropout)]
        )

        # 2) 用列表长度作为真实专家数
        self.num_experts = len(self.classifier_experts)

        # 3) 规范化/校验 top-k
        self.expert_top_k = min(expert_top_k, self.num_experts)
        assert self.expert_top_k >= 1, "expert_top_k 必须 ≥ 1"

        # 4) 用“真实专家数”创建门控（MOEGate 仍需要知道输出维度）
        self.classifier_gate = MOEGate(input_dim,
                                       self.num_experts,
                                       self.expert_top_k)

    def forward(self, x):
        gate_logits = self.classifier_gate(x)  # [B, E]
        expert_logits = torch.stack([exp(x) for exp in self.classifier_experts], dim=1)  # [B, E, C]

        topk_raw, topk_idx = torch.topk(gate_logits, self.expert_top_k, dim=-1)
        topk_w = torch.softmax(topk_raw, dim=-1)  # [B, K]
        selected = torch.gather(expert_logits, 1,
                                topk_idx.unsqueeze(-1).expand(-1, -1, expert_logits.size(-1)))  # [B, K, C]
        final_logits = (selected * topk_w.unsqueeze(-1)).sum(dim=1)  # [B, C]
        return final_logits, gate_logits