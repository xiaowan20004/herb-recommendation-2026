# -*- coding: utf-8 -*-
"""5模型bagging（两阶段并行）：

阶段1 train: 每个seed独立进程训练一个模型（各抽掉不同10%记录），
      保存 OOF 分数(npz) 与测试分数(npz)
阶段2 merge: 合并OOF做全量本地评估 + 测试分数平均生成提交

用法:
  python bagging_submit.py --stage train --seed 2026 --run-dir runs/bag2026
  python bagging_submit.py --stage merge --output-dir result_bagging5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import load_data, load_name_vectors, pad_symptoms, split_train, write_submission
from metrics import f1_at_5
from train import score_all, top5, train_one

ROOT = Path(__file__).resolve().parent


def stage_train(args):
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    num_items = len(herbs)
    symptom_names = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                      'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                                   'item_ids', 'herb_names')
    all_ids = sorted(labels)
    test_ids = sorted(test)
    seed = args.seed
    args.output_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)
    torch.manual_seed(seed)
    train_part, holdout = split_train(labels, 0.1, seed)
    train_part, holdout = sorted(train_part), sorted(holdout)
    args.freq = np.zeros(num_items)  # bce不用，仅为契约
    model, _ = train_one(args, train_part, features, labels, herbs,
                         symptom_names, herb_names, 'cpu', f'bag-s{seed}')
    torch.save({'state_dict': model.state_dict(), 'dim': args.dim, 'seed': seed,
                'model': args.model}, args.output_dir / f'model_s{seed}.pt')

    gfreq = np.zeros(num_items)
    for uid in all_ids:
        gfreq[sorted(labels[uid])] += 1.0
    pop_log = np.log(gfreq + 1.0).astype(np.float32)

    x_h = pad_symptoms(features, holdout, 'cpu')
    s_h = score_all(model, x_h, args.batch_size).numpy()
    np.savez_compressed(args.output_dir / f'oof_s{seed}.npz',
                        user_ids=np.array(holdout, dtype=np.int64), scores=s_h)

    x_test = pad_symptoms(features, test_ids, 'cpu')
    s_t = score_all(model, x_test, args.batch_size).numpy()
    np.savez_compressed(args.output_dir / f'test_s{seed}.npz',
                        user_ids=np.array(test_ids, dtype=np.int64), scores=s_t)
    print(f'[bag seed={seed}] OOF/测试分数已保存', flush=True)


def stage_merge(args):
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    num_items = len(herbs)
    all_ids = sorted(labels)
    test_ids = sorted(test)
    gfreq = np.zeros(num_items)
    for uid in all_ids:
        gfreq[sorted(labels[uid])] += 1.0
    pop_log = np.log(gfreq + 1.0).astype(np.float32)

    oof, test_sum, n_models = {}, None, 0
    for seed in args.seeds:
        d = np.load(args.run_dir / f'oof_s{seed}.npz')
        for uid, row in zip(d['user_ids'], d['scores']):
            oof[int(uid)] = row
        t = np.load(args.run_dir / f'test_s{seed}.npz')
        test_sum = t['scores'] if test_sum is None else test_sum + t['scores']
        n_models += 1

    oof_ids = sorted(oof)
    oof_scores = np.vstack([oof[u] for u in oof_ids])
    print(f'合并 {n_models} 个模型, OOF覆盖 {len(oof_ids)} 条', flush=True)
    results = {}
    for tau in [-0.15, -0.125, -0.1, -0.075, -0.05, -0.025, 0.0]:
        ranked = top5(oof_scores, tau, pop_log)
        preds = {u: r.tolist() for u, r in zip(oof_ids, ranked)}
        f1 = f1_at_5(preds, {u: sorted(labels[u]) for u in oof_ids})
        results[tau] = f1
        print(f'tau={tau:+.3f}: Bagging OOF F1@5={f1:.5f}', flush=True)
    best_tau = max(results, key=results.get)

    scores_test = test_sum / n_models
    ranked = top5(scores_test, args.tau, pop_log)
    preds = {u: r.tolist() for u, r in zip(test_ids, ranked)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / 'submission.csv'
    write_submission(out, preds)
    (args.output_dir / 'oof_result.json').write_text(json.dumps({
        'oof_by_tau': {str(k): v for k, v in results.items()},
        'best_oof_tau': best_tau, 'submit_tau': args.tau, 'seeds': args.seeds,
        'config': {'model': args.model, 'dim': args.dim, 'epochs': args.epochs,
                   'augment': True, 'loss': 'bce'},
    }, indent=2), encoding='utf-8')
    print(f'提交文件: {out} (tau={args.tau})', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['train', 'merge'], required=True)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--seeds', type=int, nargs='+',
                        default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs' / 'bagging')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_bagging5')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--model', default='v2')
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--tau', type=float, default=-0.1)
    args = parser.parse_args()
    args.loss = 'bce'
    args.augment = True

    torch.use_deterministic_algorithms(True)
    if args.stage == 'train':
        stage_train(args)
    else:
        stage_merge(args)


if __name__ == '__main__':
    main()
