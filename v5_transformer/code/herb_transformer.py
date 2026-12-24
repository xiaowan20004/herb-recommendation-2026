"""Permutation invariant symptom encoder and herb-query cross-attention decoder.

Inspired by Set Transformer and Query2Label; this is a task-specific adaptation,
not a reproduction or a generative language model. Scores all labels jointly.
"""
import torch
from torch import nn
from torch.nn import functional as F


class LabelBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.qnorm = nn.LayerNorm(dim)
        self.mnorm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(dim * 2, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, memory, padding):
        q, m = self.qnorm(queries), self.mnorm(memory)
        queries = queries + self.dropout(self.attention(
            q, m, m, key_padding_mask=padding, need_weights=False)[0])
        return queries + self.dropout(self.ff(self.norm(queries)))


class HerbSetTransformer(nn.Module):
    def __init__(self, symptom_vectors, herb_vectors, dim=128, heads=4,
                 encoder_layers=2, decoder_layers=2, dropout=.15):
        super().__init__()
        if dim % heads:
            raise ValueError('dim must be divisible by heads')
        self.ns, self.nh = len(symptom_vectors), len(herb_vectors)
        # Internal zero is padding; actual symptom IDs are shifted by one.
        self.register_buffer('symptom_vectors', F.pad(F.normalize(symptom_vectors, dim=1), (0, 0, 1, 0)))
        self.register_buffer('herb_vectors', F.normalize(herb_vectors, dim=1))
        self.symptom_id = nn.Embedding(self.ns + 1, dim, padding_idx=0)
        self.herb_query = nn.Embedding(self.nh, dim)
        self.symptom_projection = nn.Linear(symptom_vectors.shape[1], dim, bias=False)
        self.herb_projection = nn.Linear(herb_vectors.shape[1], dim, bias=False)
        self.input_norm = nn.LayerNorm(dim)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * .02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout,
                                            activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, encoder_layers, norm=nn.LayerNorm(dim),
                                             enable_nested_tensor=False)
        # TransformerEncoder clones its prototype; initialize layers independently.
        for block in self.encoder.layers:
            for name, p in block.named_parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
                elif 'bias' in name:
                    nn.init.zeros_(p)
        self.decoder = nn.ModuleList([LabelBlock(dim, heads, dropout) for _ in range(decoder_layers)])
        self.output_norm = nn.LayerNorm(dim)
        self.output_weight = nn.Parameter(torch.randn(self.nh, dim) * .02)
        self.bias = nn.Parameter(torch.zeros(self.nh))
        # A global readout of the same encoder complements per-herb attention.
        self.global_head = nn.Linear(dim, self.nh, bias=False)
        nn.init.normal_(self.symptom_id.weight, std=.02)
        with torch.no_grad():
            self.symptom_id.weight[0].zero_()

    def forward(self, ids):
        padding = ids.eq(0)
        x = self.input_norm(self.symptom_id(ids) + self.symptom_projection(self.symptom_vectors[ids]))
        x = torch.cat([self.cls.expand(len(ids), -1, -1), x], dim=1)
        padding = F.pad(padding, (1, 0), value=False)
        # No positional embeddings: symptom permutations leave predictions invariant.
        memory = self.encoder(x, src_key_padding_mask=padding)
        q = (self.herb_query.weight + self.herb_projection(self.herb_vectors))[None].expand(len(ids), -1, -1)
        for block in self.decoder:
            q = block(q, memory, padding)
        logits = (self.output_norm(q) * self.output_weight[None]).sum(-1)
        return logits + self.global_head(memory[:, 0]) + self.bias
