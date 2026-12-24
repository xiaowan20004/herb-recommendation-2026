"""改进双塔：加性注意力池化 + 残差FC塔，dim=64，用于多标签打分。

与基线 HerbRecommender 的区别：
1. 症状侧用加性注意力池化替代平均池化（症状多时显著受益）；
2. 塔更深且带残差连接与 LayerNorm；
3. 默认 dim=64。
"""
import torch
from torch import cat, nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = self.fc2(h)
        return self.norm(x + h)


class AttentionPool(nn.Module):
    """加性注意力池化：对变长症状集合做加权聚合。"""

    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, vectors, mask):
        # vectors: [B, L, D]; mask: [B, L, 1] bool
        weight = self.score(vectors)  # [B, L, 1]
        weight = weight.masked_fill(~mask, float('-inf'))
        weight = F.softmax(weight, dim=1)
        return (vectors * weight).sum(dim=1)


class HerbRecommenderV2(nn.Module):
    def __init__(self, symptom_names, herb_names, dim=64, herb_dim=None):
        super().__init__()
        if herb_dim is None:
            herb_dim = dim
        super().__init__()
        self.dim = dim
        self.symptom_embedding = nn.Embedding(len(symptom_names) + 1, dim, padding_idx=0)
        self.herb_embedding = nn.Embedding(len(herb_names), herb_dim)
        self.register_buffer('symptom_names', F.pad(symptom_names, (0, 0, 1, 0)))
        self.register_buffer('herb_names', herb_names)
        in_dim = dim + symptom_names.shape[1]
        self.pool = AttentionPool(in_dim)
        self.symptom_tower = nn.Sequential(
            nn.Linear(in_dim, dim * 2),
            nn.ReLU(),
            ResidualBlock(dim * 2),
            nn.Linear(dim * 2, dim),
        )
        herb_in = herb_dim + herb_names.shape[1]
        self.herb_tower = nn.Sequential(
            nn.Linear(herb_in, herb_dim * 2),
            nn.ReLU(),
            ResidualBlock(herb_dim * 2),
            nn.Linear(herb_dim * 2, herb_dim),
        )

    def forward(self, symptoms):
        mask = symptoms.ne(0).unsqueeze(-1)
        vectors = cat((self.symptom_embedding(symptoms), self.symptom_names[symptoms]), dim=-1)
        pooled = self.pool(vectors, mask)
        prescription_vectors = self.symptom_tower(pooled)
        herb_vectors = self.herb_tower(cat((self.herb_embedding.weight, self.herb_names), dim=-1))
        return prescription_vectors @ herb_vectors.T
