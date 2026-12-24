"""症状-药物二部共现图 GCN 通道 + 与双塔分数融合。

图结构：390症状节点 + 805药物节点，边为训练记录中共现的(症状,药物)对，
权重 = 共现次数（行归一化）。用 LightGCN 风格的均匀传播（无可训练权重矩阵），
仅学习节点 Embedding，CPU 训练无压力。

用法:
  python graph.py --v2-dir result_v2_bce --output-dir result_graph   # 验证+融合调权
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import load_data, load_name_vectors, make_labels, pad_symptoms, split_train
from metrics import f1_at_5
from model import HerbRecommender
from model_v2 import HerbRecommenderV2
from train import pop_log_from_labels, score_all, top5

ROOT = Path(__file__).resolve().parent


class BipartiteGCN(torch.nn.Module):
    """LightGCN风格二部图传播：仅学习Embedding，邻接矩阵为归一化共现权重。"""

    def __init__(self, num_symptoms, num_items, adj, dim=64, layers=2):
        super().__init__()
        self.adj = adj  # [N+N, N+N] 归一化邻接，前num_symptoms为症状节点
        self.num_symptoms = num_symptoms
        self.symptom_emb = torch.nn.Embedding(num_symptoms + 1, dim, padding_idx=0)
        self.herb_emb = torch.nn.Embedding(num_items, dim)
        torch.nn.init.xavier_uniform_(self.symptom_emb.weight)
        torch.nn.init.xavier_uniform_(self.herb_emb.weight)
        with torch.no_grad():
            self.symptom_emb.weight[0].zero_()
        self.layers = layers

    def propagate(self):
        x = torch.cat([self.symptom_emb.weight[1:], self.herb_emb.weight], dim=0)
        out = x
        for _ in range(self.layers):
            out = self.adj @ out
        return out

    def forward(self, symptoms):
        """symptoms: [B, L] 已+1的padding索引；返回 [B, num_items] 分数。"""
        nodes = self.propagate()  # [S+I, dim]
        herb_nodes = nodes[self.num_symptoms:]
        # 症状节点向量（索引已+1，0为padding）
        sym_vectors = self.symptom_emb(symptoms) + F.pad(
            nodes[:self.num_symptoms], (0, 0, 1, 0))[symptoms]
        mask = symptoms.ne(0).unsqueeze(-1)
        pooled = (sym_vectors * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return pooled @ herb_nodes.T


def build_adj(features, labels, train_ids, num_symptoms, num_items):
    """共现邻接：症状-药物边权=共现次数，行归一化（含自环）。"""
    n = num_symptoms + num_items
    adj = torch.zeros(n, n)
    for uid in train_ids:
        for s in features[uid]:
            for i in labels[uid]:
                adj[s, num_symptoms + i] += 1.0
                adj[num_symptoms + i, s] += 1.0
    # 药物-药物共现（弱化权重）
    for uid in train_ids:
        items = sorted(labels[uid])
        for a in items:
            for b in items:
                if a != b:
                    adj[num_symptoms + a, num_symptoms + b] += 0.5
    deg = adj.sum(dim=1).clamp_min(1e-6)
    adj = adj / deg.unsqueeze(1)
    return adj


def evaluate_scores(scores, val_ids, labels, pop_log, taus):
    """给定分数矩阵，搜索最佳tau并返回 (best_tau, best_f1, all)。"""
    results = []
    for tau in taus:
        ranked = top5(scores, tau, pop_log)
        predictions = {uid: row.tolist() for uid, row in zip(val_ids, ranked)}
        f1 = f1_at_5(predictions, {u: sorted(labels[u]) for u in val_ids})
        results.append((tau, f1))
    best_tau, best_f1 = max(results, key=lambda x: x[1])
    return best_tau, best_f1, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--v2-dir', type=Path, default=ROOT / 'result_v2_bce',
                        help='包含val_model.pt的双塔模型目录')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_graph')
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)

    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    num_symptoms, num_items = len(symptoms), len(herbs)
    train_part, val_ids = split_train(labels, 0.1, args.seed)
    train_part, val_ids = sorted(train_part), sorted(val_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 构图（只用训练部分，防泄露）
    print('构建共现图...', flush=True)
    adj = build_adj(features, labels, train_part, num_symptoms, num_items)

    model = BipartiteGCN(num_symptoms, num_items, adj, args.dim, args.layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x_train = pad_symptoms(features, train_part, 'cpu')
    rng = np.random.default_rng(args.seed)
    pop_log_gnn = pop_log_from_labels(labels, train_part, num_items)

    print(f'训练GCN: train={len(train_part)}, val={len(val_ids)}', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = rng.permutation(len(train_part))
        loss_sum = 0.0
        for start in range(0, len(indices), args.batch_size):
            batch = indices[start:start + args.batch_size]
            user_ids = [train_part[int(i)] for i in batch]
            logits = model(x_train[torch.as_tensor(batch)])
            target = make_labels(user_ids, labels, num_items, 'cpu')
            loss = loss_fn(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        if epoch % 10 == 0:
            print(f'[gnn] epoch={epoch} loss={loss_sum / len(train_part):.6f}', flush=True)
    torch.save({'state_dict': model.state_dict(), 'dim': args.dim,
                'layers': args.layers}, args.output_dir / 'gnn_val_model.pt')

    # GCN 单独评估
    model.eval()
    x_val = pad_symptoms(features, val_ids, 'cpu')
    with torch.inference_mode():
        scores_gnn = model(x_val).numpy()
    taus = [round(t, 2) for t in np.arange(-0.6, 0.61, 0.1)]
    best_tau, best_f1, _ = evaluate_scores(scores_gnn, val_ids, labels, pop_log_gnn, taus)
    print(f'GCN单独: 最佳tau={best_tau}, F1@5={best_f1:.5f}', flush=True)

    # 加载双塔v2验证模型分数
    checkpoint = torch.load(args.v2_dir / 'val_model.pt', map_location='cpu', weights_only=True)
    symptom_names = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                      'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                                   'item_ids', 'herb_names')
    v2 = HerbRecommenderV2(symptom_names, herb_names, checkpoint['dim'])
    v2.load_state_dict(checkpoint['state_dict'])
    v2.eval()
    with torch.inference_mode():
        scores_v2 = score_all(v2, x_val, args.batch_size).numpy()
    pop_log_v2 = pop_log_from_labels(labels, train_part, num_items)

    # 融合：z-score标准化后加权，τ也一起调
    def zscore(x):
        if isinstance(x, torch.Tensor):
            std = x.std(dim=1, keepdim=True).clamp_min(1e-6)
            return (x - x.mean(dim=1, keepdim=True)) / std
        std = np.maximum(x.std(axis=1, keepdims=True), 1e-6)
        return (x - x.mean(axis=1, keepdims=True)) / std

    z_v2 = torch.from_numpy(zscore(scores_v2.astype(np.float32)))
    z_gnn = torch.from_numpy(zscore(scores_gnn.astype(np.float32)))
    pop_log = pop_log_v2.astype(np.float32)
    best = (None, -1, None)
    for alpha in np.arange(0.0, 1.01, 0.1):
        fused = (alpha * z_v2 + (1 - alpha) * z_gnn).numpy()
        for tau in np.arange(-0.4, 0.21, 0.05):
            ranked = top5(fused, tau, pop_log)
            predictions = {uid: row.tolist() for uid, row in zip(val_ids, ranked)}
            f1 = f1_at_5(predictions, {u: sorted(labels[u]) for u in val_ids})
            if f1 > best[1]:
                best = (round(float(alpha), 2), f1, round(float(tau), 3))
        print(f'alpha={alpha:.1f} 完成', flush=True)
    print(f'融合最佳: alpha(v2权重)={best[0]}, tau={best[2]}, F1@5={best[1]:.5f}', flush=True)
    (args.output_dir / 'fusion.json').write_text(json.dumps({
        'gnn_alone': {'tau': best_tau, 'f1': best_f1},
        'fusion_best': {'alpha': best[0], 'tau': best[2], 'f1': best[1]},
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
