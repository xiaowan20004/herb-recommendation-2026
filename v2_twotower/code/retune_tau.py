"""加载已保存的验证模型，做精细 tau 网格搜索（不重新训练）。

用法: python retune_tau.py --model-dir result_v2_bce --start -0.3 --stop 0.1 --step 0.02
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import load_data, load_name_vectors, pad_symptoms, split_train
from metrics import f1_at_5
from model import HerbRecommender
from model_v2 import HerbRecommenderV2
from train import pop_log_from_labels, score_all, top5

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--start', type=float, default=-0.3)
    parser.add_argument('--stop', type=float, default=0.1)
    parser.add_argument('--step', type=float, default=0.02)
    args = parser.parse_args()

    checkpoint = torch.load(args.model_dir / 'val_model.pt', map_location='cpu', weights_only=True)
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    symptom_names = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                      'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                                   'item_ids', 'herb_names')
    model_cls = HerbRecommender if checkpoint.get('model') == 'v1' else HerbRecommenderV2
    model = model_cls(symptom_names, herb_names, checkpoint['dim'])
    model.load_state_dict(checkpoint['state_dict'])

    _, val_ids = split_train(labels, args.val_ratio, args.seed)
    val_ids = sorted(val_ids)
    x_val = pad_symptoms(features, val_ids, 'cpu')
    scores_val = score_all(model, x_val, args.batch_size).numpy()
    num_items = len(herbs)
    pop_log = pop_log_from_labels(labels, [u for u in sorted(labels) if u not in set(val_ids)],
                                  num_items)
    grid = [round(t, 3) for t in np.arange(args.start, args.stop + 1e-9, args.step)]
    results = []
    for tau in grid:
        ranked = top5(scores_val, tau, pop_log)
        predictions = {uid: row.tolist() for uid, row in zip(val_ids, ranked)}
        f1 = f1_at_5(predictions, {u: sorted(labels[u]) for u in val_ids})
        results.append((tau, f1))
        print(f'tau={tau:.3f} F1@5={f1:.5f}', flush=True)
    best_tau, best_f1 = max(results, key=lambda x: x[1])
    print(f'最佳 tau={best_tau}, 验证F1@5={best_f1:.5f}', flush=True)
    (args.model_dir / 'tau_fine.json').write_text(
        json.dumps({'grid': grid, 'f1': [f for _, f in results],
                    'best_tau': best_tau, 'best_f1': best_f1}, indent=2),
        encoding='utf-8')


if __name__ == '__main__':
    main()
