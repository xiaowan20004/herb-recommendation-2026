# -*- coding: utf-8 -*-
"""测试自适应流行度先验：机制检验 + 提交生成。

思想：流行度校准目前用训练集药边缘分布 log(pop_train)。
但测试集的症状分布已知（test.csv），可估计测试分布下的药边缘期望：
  pop_adapt[h] = Σ_{u∈test} P(h | S_u)
其中 P(h|S_u) 用训练集中同症状组合处方的经验分布估计（未见组合回退全局）。
这是分布级信息（非逐条记忆），理论上比静态流行度更贴近线上评测分布。

模式：
  --mode check   在验证集上检验机制：自适应 vs 静态流行度的F1对比
  --mode submit  用已训好的全量v2模型 + 自适应流行度生成提交
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from data import load_data, load_name_vectors, pad_symptoms, split_train
from metrics import f1_at_5
from model_v2 import HerbRecommenderV2
from train import score_all, top5

ROOT = Path(__file__).resolve().parent


def build_empirical(features, labels, train_ids):
    """症状组合 -> 药物经验分布 + 组合计数。"""
    combo_herbs = defaultdict(Counter)
    for uid in train_ids:
        combo_herbs[tuple(sorted(features[uid]))].update(labels[uid])
    return combo_herbs


def adaptive_pop(features, query_ids, combo_herbs, global_freq, num_items):
    """对给定记录集合估计药边缘期望计数（未见组合回退全局频率）。"""
    total = sum(global_freq.values()) if isinstance(global_freq, dict) else global_freq.sum()
    pop = np.zeros(num_items, dtype=np.float64)
    for uid in query_ids:
        combo = tuple(sorted(features[uid]))
        cnt = combo_herbs.get(combo)
        if cnt and sum(cnt.values()) > 0:
            n = sum(cnt.values())
            for h, c in cnt.items():
                pop[h] += c / n
        else:
            pop += global_freq / total
    return pop


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['check', 'submit'], required=True)
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'result_final_v2')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_adaptive_pop')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    num_items = len(herbs)
    symptom_names = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                      'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                                   'item_ids', 'herb_names')

    ckpt = torch.load(args.model_dir / 'model.pt', map_location='cpu', weights_only=True)
    model = HerbRecommenderV2(symptom_names, herb_names, ckpt['dim'])
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    if args.mode == 'check':
        # 机制检验：在验证集上比较 自适应 vs 静态 流行度校准
        train_part, val_ids = split_train(labels, args.val_ratio, args.seed)
        train_part, val_ids = sorted(train_part), sorted(val_ids)
        combo_herbs = build_empirical(features, labels, train_part)
        gfreq = np.zeros(num_items)
        for uid in train_part:
            gfreq[sorted(labels[uid])] += 1.0

        x_val = pad_symptoms(features, val_ids, 'cpu')
        scores = score_all(model, x_val, args.batch_size).numpy()
        pop_static = np.log(gfreq + 1.0)
        pop_adapt = np.log(adaptive_pop(features, val_ids, combo_herbs, gfreq, num_items) + 1.0)

        print('tau | 静态pop | 自适应pop')
        for tau in [round(t, 3) for t in np.arange(-0.3, 0.31, 0.05)]:
            r1 = top5(scores, tau, pop_static)
            p1 = {u: r.tolist() for u, r in zip(val_ids, r1)}
            f1_static = f1_at_5(p1, {u: sorted(labels[u]) for u in val_ids})
            r2 = top5(scores, tau, pop_adapt)
            p2 = {u: r.tolist() for u, r in zip(val_ids, r2)}
            f1_adapt = f1_at_5(p2, {u: sorted(labels[u]) for u in val_ids})
            print(f'{tau:+.2f} | {f1_static:.5f} | {f1_adapt:.5f}  diff={f1_adapt-f1_static:+.5f}')
    else:
        # 提交模式：全量统计 + 测试自适应流行度
        args.output_dir.mkdir(parents=True, exist_ok=True)
        all_ids = sorted(labels)
        combo_herbs = build_empirical(features, labels, all_ids)
        gfreq = np.zeros(num_items)
        for uid in all_ids:
            gfreq[sorted(labels[uid])] += 1.0
        test_ids = sorted(test)
        pop_adapt = np.log(adaptive_pop(features, test_ids, combo_herbs, gfreq, num_items) + 1.0)
        x_test = pad_symptoms(features, test_ids, 'cpu')
        scores = score_all(model, x_test, args.batch_size).numpy()
        for tau in [round(t, 3) for t in np.arange(-0.2, 0.11, 0.05)]:
            ranked = top5(scores, tau, pop_adapt)
            preds = {u: r.tolist() for u, r in zip(test_ids, ranked)}
            out = args.output_dir / f'submission_tau{tau:+.3f}.csv'.replace('+', 'p').replace('-', 'm')
            from data import write_submission
            write_submission(out, preds)
            print(f'生成: {out} (tau={tau})', flush=True)


if __name__ == '__main__':
    main()
