"""症状-中药二阶因子分解模型（FM）：面向稀疏单症状主导数据的可加结构。

score(record, i) = b_i + Σ_{s∈S_u} [ b_s + u_s·v_i + α·Ndot[s,i] ]

- b_i / b_s: 全局药偏置与症状偏置（捕获流行度与症状先验）
- u_s·v_i: 低秩症状-药物交互（可泛化到未见组合）
- Ndot[s,i]: 冻结BGE名称向量点积，α为可学习的名称先验缩放
对未见症状组合是可加的，泛化能力来自低秩结构而非记忆。
"""
import torch
from torch import nn


class SymptomHerbFM(nn.Module):
    def __init__(self, num_symptoms, num_herbs, name_dot, dim=64):
        super().__init__()
        self.num_symptoms = num_symptoms
        self.name_dot = name_dot  # [num_symptoms, num_herbs] 冻结
        self.register_buffer('ndot', name_dot)
        self.name_scale = nn.Parameter(torch.tensor(0.5))
        self.herb_bias = nn.Parameter(torch.zeros(num_herbs))
        self.sym_bias = nn.Parameter(torch.zeros(num_symptoms + 1))  # 0为padding
        self.sym_emb = nn.Embedding(num_symptoms + 1, dim, padding_idx=0)
        self.herb_emb = nn.Embedding(num_herbs, dim)
        nn.init.normal_(self.sym_emb.weight, std=0.01)
        nn.init.normal_(self.herb_emb.weight, std=0.01)
        with torch.no_grad():
            self.sym_emb.weight[0].zero_()

    def forward(self, symptoms):
        # symptoms: [B, L]，已+1，0为padding
        mask = symptoms.ne(0).float().unsqueeze(-1)          # [B, L, 1]
        inter = self.sym_emb(symptoms) @ self.herb_emb.weight.T  # [B, L, I]
        sb = self.sym_bias[symptoms].unsqueeze(-1)            # [B, L, 1]
        safe_idx = symptoms.clamp(min=1) - 1  # padding位取0号症状，随后被mask清零
        per_sym = inter + sb + self.name_scale * self.ndot[safe_idx].clamp(
            min=-10.0, max=10.0) * symptoms.ne(0).unsqueeze(-1)
        summed = ((per_sym) * mask).sum(dim=1)               # [B, I]
        return summed + self.herb_bias
