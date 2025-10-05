import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    """
    单个特征融合专家网络
    """
    def __init__(self, hidden_dim,output_dim,dropout=0.3):
        super(Expert, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self,x):
        return self.network(x)


class MOEGate(nn.Module):
    """MOE门控网络"""

    def __init__(self, input_dim, num_experts, top_k=2):
        super().__init__()
        self.gate_network = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Linear(input_dim // 2, num_experts)
        )
        self.top_k = top_k
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # 计算门控权重
        gate_logits = self.gate_network(x)  # [batch_size, num_experts]

        if self.training:
            # 训练时使用top-k路由
            top_k_weights, top_k_indices = torch.topk(
                gate_logits, self.top_k, dim=-1
            )
            top_k_weights = self.softmax(top_k_weights)

            # 创建稀疏门控矩阵
            gate_output = torch.zeros_like(gate_logits)
            gate_output.scatter_(-1, top_k_indices, top_k_weights)
            return gate_output
        else:
            # 推理时使用softmax
            return self.softmax(gate_logits)

class MultiExpertFusion(nn.Module):
    """
    多专家融合模块
    """
    def __init__(self,input_dim,hidden_dim,num_experts=8,expert_top_k=4):
        super(MultiExpertFusion, self).__init__()

        self.num_experts=num_experts
        self.expert_top_k=expert_top_k

        #多个融合专家
        self.experts=nn.ModuleList([
            Expert(input_dim*2,hidden_dim)
            for _ in range(num_experts)
        ])

        #门控网络
        self.gate=MOEGate(input_dim,num_experts,expert_top_k)

        #输出投影
        self.output_proj=nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

    def forward(self,img_features,txt_features):
        batch_size = img_features.size(0)

        # 基础特征融合
        base_fusion = torch.cat([img_features, txt_features], dim=1)

        # 门控输入（使用原始特征计算路由）
        gate_input = (img_features + txt_features) / 2
        gate_weights = self.gate(gate_input)  # [batch_size, num_experts]

        # 专家输出
        expert_outputs = []
        for expert in self.experts:
            expert_out = expert(base_fusion)
            expert_outputs.append(expert_out.unsqueeze(1))  # [batch_size, 1, hidden_dim]

        expert_outputs = torch.cat(expert_outputs, dim=1)  # [batch_size, num_experts, hidden_dim]

        #加权融合
        if self.training:
            #训练时使用top-k路由
            top_k_weights,top_k_indices=torch.topk(
                gate_weights,self.expert_top_k,dim=-1
            )

            # 选择top-k专家输出
            selected_experts = torch.gather(
                expert_outputs, 1,
                top_k_indices.unsqueeze(-1).expand(-1, -1, expert_outputs.size(-1))
            )

            # 加权求和
            weighted_output = (selected_experts * top_k_weights.unsqueeze(-1)).sum(dim=1)
        else:
            # 推理时使用所有专家加权
            weighted_output = (expert_outputs * gate_weights.unsqueeze(-1)).sum(dim=1)

        return self.output_proj(weighted_output), gate_weights

class MultiExpertClassifier(nn.Module):
    """多专家分类头"""
    def __init__(self, input_dim, hidden_dim, num_classes, num_experts=3, expert_top_k=2):
        super(MultiExpertClassifier, self).__init__()

        self.num_experts=num_experts
        self.expert_top_k=expert_top_k

        # 多个分类专家
        self.classifier_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, num_classes)
            ) for _ in range(num_experts)
        ])

        # 分类门控网络
        self.classifier_gate = MOEGate(input_dim, num_experts, expert_top_k)

    def forward(self, x):
        # 计算分类门控权重
        classifier_gate_weights = self.classifier_gate(x)

        # 各专家分类logits
        expert_logits = []
        for expert in self.classifier_experts:
            logits = expert(x)
            expert_logits.append(logits.unsqueeze(1))  # [batch_size, 1, num_classes]

        expert_logits = torch.cat(expert_logits, dim=1)  # [batch_size, num_experts, num_classes]

        # 加权融合分类logits
        if self.training:
            top_k_weights, top_k_indices = torch.topk(
                classifier_gate_weights, self.expert_top_k, dim=-1
            )

            selected_logits = torch.gather(
                expert_logits, 1,
                top_k_indices.unsqueeze(-1).expand(-1, -1, expert_logits.size(-1))
            )
            final_logits = (selected_logits * top_k_weights.unsqueeze(-1)).sum(dim=1)
        else:
            final_logits = (expert_logits * classifier_gate_weights.unsqueeze(-1)).sum(dim=1)

        return final_logits, classifier_gate_weights



