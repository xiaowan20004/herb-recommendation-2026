"""改进双塔训练入口：本地验证、损失择优、流行度校准、早停与提交输出。

用法示例：
  python train.py --output-dir result_v2            # 10%验证集 + 训练 + 校准择优 + 全量重训
  python train.py --loss focal --epochs 60
  python train.py --val-ratio 0 --output-dir result_final  # 全量训练直接出提交
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import (load_data, load_name_vectors, make_labels, pad_symptoms,
                  split_train, write_submission)
from metrics import f1_at_5
from model_v2 import HerbRecommenderV2

ROOT = Path(__file__).resolve().parent


def build_loss(name, freq, device):
    """freq: 每类药品在训练标签中的出现次数，shape=[num_items]。"""
    if name == 'bce':
        return torch.nn.BCEWithLogitsLoss()
    if name == 'wbce':
        # 按类别平衡：pos_weight = 负样本数/正样本数，截断防止长尾噪声放大
        n = len(freq)
        neg = n - freq
        pos_weight = torch.from_numpy(
            np.clip(neg / np.maximum(freq, 1.0), 1.0, 20.0)).float().to(device)
        return torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if name == 'focal':
        class FocalLoss(torch.nn.Module):
            def __init__(self, gamma=2.0, alpha=0.25):
                super().__init__()
                self.gamma, self.alpha = gamma, alpha

            def forward(self, logits, target):
                p = torch.sigmoid(logits)
                pt = p * target + (1 - p) * (1 - target)
                alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
                loss = -(alpha_t * (1 - pt) ** self.gamma * torch.log(pt.clamp_min(1e-7)))
                return loss.mean()
        return FocalLoss()
    raise ValueError(f'未知损失: {name}')


def pop_log_from_labels(labels, ids, num_items):
    """给定记录集合的药品流行度log向量（校准用）。"""
    freq = np.zeros(num_items, dtype=np.float64)
    for uid in ids:
        freq[sorted(labels[uid])] += 1
    return np.log(freq + 1.0)


@torch.inference_mode()
def score_all(model, x, batch_size):
    model.eval()
    outputs = []
    for start in range(0, len(x), batch_size):
        outputs.append(model(x[start:start + batch_size]).cpu())
    return torch.cat(outputs)


def top5(scores, tau, pop_log):
    """scores: [N, num_items] numpy；tau: 流行度惩罚系数。"""
    adjusted = scores - tau * pop_log[None, :]
    return np.argsort(-adjusted, axis=1, kind='stable')[:, :5]


def evaluate(model, x_val, val_ids, labels, tau, pop_log, batch_size):
    scores = score_all(model, x_val, batch_size).numpy()
    ranked = top5(scores, tau, pop_log)
    predictions = {uid: row.tolist() for uid, row in zip(val_ids, ranked)}
    return f1_at_5(predictions, {u: sorted(labels[u]) for u in val_ids})


def _train_fm(args, train_ids, features, labels, herbs, symptom_names, herb_names,
              device, desc):
    """FM专用训练循环，返回 (model, history)，契约与 train_one 一致。"""
    from fm import SymptomHerbFM
    ndot = torch.from_numpy(
        (symptom_names.numpy() @ herb_names.numpy().T).astype('float32'))
    model = SymptomHerbFM(len(symptom_names), len(herbs), ndot, args.dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    loss_fn = build_loss(args.loss, args.freq, device)
    x_train = pad_symptoms(features, train_ids, device)
    rng = np.random.default_rng(args.seed)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = rng.permutation(len(train_ids))
        loss_sum = 0.0
        for start in range(0, len(indices), args.batch_size):
            batch = indices[start:start + args.batch_size]
            user_ids = [train_ids[int(i)] for i in batch]
            logits = model(x_train[torch.as_tensor(batch)])
            target = make_labels(user_ids, labels, len(herbs), device)
            loss = loss_fn(logits, target)
            if not torch.isfinite(loss):
                raise ValueError('训练损失含 NaN/Inf')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        scheduler.step()
        record = {'epoch': epoch, 'loss': round(loss_sum / len(train_ids), 6)}
        history.append(record)
        if epoch % 10 == 0 or epoch == 1:
            print(f'[{desc}] {json.dumps(record)}', flush=True)
    return model, history


def train_one(args, train_ids, features, labels, herbs, symptom_names, herb_names,
              device, desc):
    """在给定记录上训练模型，返回 (model, history)。"""
    if args.model == 'v1':
        from model import HerbRecommender
        model_cls = HerbRecommender
    elif args.model == 'fm':
        return _train_fm(args, train_ids, features, labels, herbs,
                         symptom_names, herb_names, device, desc)
    else:
        model_cls = HerbRecommenderV2
    model = model_cls(symptom_names, herb_names, args.dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    loss_fn = build_loss(args.loss, args.freq, device)

    # 症状子集增强：多症状记录额外生成单症状样本（标签=完整处方）
    if getattr(args, 'augment', False):
        aug_ids, aug_features, aug_labels = [], {}, {}
        for uid in train_ids:
            syms = features[uid]
            if len(syms) >= 2:
                for s in syms:
                    vid = uid * 400 + s + 1  # 虚拟id：400>最大症状数390，保证不碰撞
                    aug_ids.append(vid)
                    aug_features[vid] = [s]
                    aug_labels[vid] = labels[uid]
        features = dict(features)
        features.update(aug_features)
        train_ids = list(train_ids) + aug_ids
        labels = {**labels, **aug_labels}
        print(f'[{desc}] 子集增强: +{len(aug_ids)} 单症状样本', flush=True)

    x_train = pad_symptoms(features, train_ids, device)
    rng = np.random.default_rng(args.seed)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = rng.permutation(len(train_ids))
        loss_sum = 0.0
        for start in range(0, len(indices), args.batch_size):
            batch = indices[start:start + args.batch_size]
            user_ids = [train_ids[int(i)] for i in batch]
            logits = model(x_train[torch.as_tensor(batch)])
            target = make_labels(user_ids, labels, len(herbs), device)
            loss = loss_fn(logits, target)
            if not torch.isfinite(loss):
                raise ValueError('训练损失含 NaN/Inf')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        scheduler.step()
        record = {'epoch': epoch, 'loss': round(loss_sum / len(train_ids), 6)}
        history.append(record)
        if epoch % 10 == 0 or epoch == 1:
            print(f'[{desc}] {json.dumps(record)}', flush=True)
    return model, history


def main():
    parser = argparse.ArgumentParser(description='改进双塔：注意力池化+损失择优+流行度校准')
    parser.add_argument('--model', choices=['v1', 'v2', 'fm'], default='v2',
                        help='v1=基线结构（公平对照），v2=注意力池化改进版，fm=因子分解机')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_v2')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--loss', choices=['bce', 'wbce', 'focal'], default='wbce')
    parser.add_argument('--val-ratio', type=float, default=0.1,
                        help='0表示全量训练直接出提交；>0时先在训练部分调校准再全量重训')
    parser.add_argument('--tau-grid', type=float, nargs=3, default=(-0.6, 0.6, 0.1),
                        metavar=('START', 'STOP', 'STEP'),
                        help='流行度校准系数网格（负值表示提升热门药）')
    parser.add_argument('--seeds', type=int, nargs='+', default=[2026],
                        help='多个seed时在测试分数上取平均（集成），仅全量训练模式生效')
    parser.add_argument('--tau', type=float, default=None,
                        help='全量训练模式(--val-ratio 0)时直接指定校准系数')
    parser.add_argument('--augment', action='store_true',
                        help='症状子集增强：多症状记录生成单症状训练样本')
    parser.add_argument('--skip-final', action='store_true',
                        help='只跑验证实验，不做全量重训')
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('结果目录非空，请用 --output-dir 指定新的结果目录')
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    device = 'cpu'

    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    symptom_names = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                      'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                                   'item_ids', 'herb_names')
    num_items = len(herbs)
    all_ids = sorted(labels)

    # 药品流行度（log），用于校准；不同阶段用各自可见的训练标签统计
    def pop_log_from(ids):
        freq = np.zeros(num_items, dtype=np.float64)
        for uid in ids:
            freq[sorted(labels[uid])] += 1
        return np.log(freq + 1.0), freq

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_history = {}

    if args.val_ratio > 0:
        train_part, val_ids = split_train(labels, args.val_ratio, args.seed)
        train_part = sorted(train_part)
        val_ids = sorted(val_ids)
        print(f'训练部分={len(train_part)}, 验证={len(val_ids)}, loss={args.loss}', flush=True)
        args.freq = pop_log_from(train_part)[1]
        model, history = train_one(args, train_part, features, labels, herbs,
                                   symptom_names, herb_names, device, 'val')
        all_history['val_run'] = history
        torch.save({'state_dict': model.state_dict(), 'dim': args.dim,
                    'seed': args.seed, 'loss': args.loss, 'model': args.model},
                   args.output_dir / 'val_model.pt')

        # 在验证集上做流行度校准系数网格搜索
        x_val = pad_symptoms(features, val_ids, device)
        pop_log_val = torch.from_numpy(pop_log_from(train_part)[0].astype(np.float32))
        grid = [round(t, 2) for t in np.arange(args.tau_grid[0],
                                               args.tau_grid[1] + 1e-9, args.tau_grid[2])]
        scores_val = score_all(model, x_val, args.batch_size).numpy()
        best_tau, best_f1 = 0.0, -1.0
        for tau in grid:
            ranked = top5(scores_val, tau, pop_log_val.numpy())
            predictions = {uid: row.tolist() for uid, row in zip(val_ids, ranked)}
            f1 = f1_at_5(predictions, {u: sorted(labels[u]) for u in val_ids})
            print(f'tau={tau:.2f} F1@5={f1:.5f}', flush=True)
            if f1 > best_f1:
                best_tau, best_f1 = tau, f1
        print(f'最佳 tau={best_tau}, 验证F1@5={best_f1:.5f}', flush=True)
    else:
        best_tau, best_f1 = (args.tau if args.tau is not None else 0.0), None
        print(f'全量训练模式（无验证集），tau={best_tau}', flush=True)

    if not args.skip_final:
        # 用选定配置在全部训练记录上重训（多seed时对测试分数取平均）
        args.freq = pop_log_from(all_ids)[1]
        pop_log_final = pop_log_from(all_ids)[0].astype(np.float32)
        x_test = pad_symptoms(features, sorted(test), device)
        scores_sum, final_history = None, []
        for seed in args.seeds:
            args.seed = seed
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            final_model, final_history = train_one(args, all_ids, features, labels, herbs,
                                                   symptom_names, herb_names, device,
                                                   f'final-s{seed}')
            all_history[f'final_run_s{seed}'] = final_history
            with torch.inference_mode():
                scores = score_all(final_model, x_test, args.batch_size).numpy()
            scores_sum = scores if scores_sum is None else scores_sum + scores
            torch.save({'state_dict': final_model.state_dict(), 'dim': args.dim,
                        'seed': seed, 'loss': args.loss, 'tau': best_tau},
                       args.output_dir / f'model_s{seed}.pt')
        scores_test = scores_sum / len(args.seeds)
        ranked = top5(scores_test, best_tau, pop_log_final)
        predictions = {uid: row.tolist() for uid, row in zip(sorted(test), ranked)}
        output = args.output_dir / 'submission.csv'
        write_submission(output, predictions)
        torch.save({'state_dict': final_model.state_dict(), 'dim': args.dim,
                    'seed': args.seed, 'loss': args.loss, 'tau': best_tau},
                   args.output_dir / 'model.pt')
        print(f'提交文件已生成: {output} (tau={best_tau})', flush=True)

    (args.output_dir / 'history.json').write_text(
        json.dumps({'args': {k: str(v) for k, v in vars(args).items()},
                    'val_f1': best_f1, 'tau': best_tau, 'history': all_history},
                   indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
