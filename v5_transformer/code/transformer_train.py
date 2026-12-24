"""Validate, refit, or infer a herb-query Transformer. No training on import.

Requires only the existing NumPy/PyTorch environment and supplied BGE vectors.
Full training is intended for the user's cloud GPU.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from data import load_data, load_name_vectors, pad_symptoms, split_train, write_submission
from herb_transformer import HerbSetTransformer
from kg_features import load_kg_prior, score_kg_users
from train import pop_log_from_labels, top5

ROOT = Path(__file__).resolve().parent
# 云端平铺布局（脚本与 data/ 同目录）直接用脚本目录；
# 本地整理后脚本位于 v5_transformer/code/，数据在项目根目录，逐级向上查找。
if not (ROOT / 'data').exists():
    for _candidate in (ROOT.parent, ROOT.parent.parent):
        if (_candidate / 'data').exists():
            ROOT = _candidate
            break


def vocabulary_hash(symptoms, herbs):
    return hashlib.sha256(json.dumps([symptoms, herbs], ensure_ascii=False).encode()).hexdigest()


def targets(labels, ids, nh):
    y = torch.zeros(len(ids), nh)
    for i, u in enumerate(ids):
        y[i, list(labels[u])] = 1
    return y


def row_f1(scores, y, pop, tau):
    rows = top5(scores, tau, pop)
    hits = np.take_along_axis(y, rows, 1).sum(1)
    return 2 * hits / (5 + y.sum(1))


@torch.inference_mode()
def predict(model, x, args, device):
    model.eval()
    chunks = []
    for start in range(0, len(x), args.eval_batch_size):
        # Float32 inference gives comparable score artifacts across modes.
        z = model(x[start:start + args.eval_batch_size].to(device)).float()
        if not torch.isfinite(z).all():
            raise ValueError('Non-finite predictions')
        chunks.append(z.cpu().numpy())
    return np.vstack(chunks)


def save_checkpoint(path, model, config, pop, vocab_hash, epoch, tau, beta):
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'config': config, 'pop': torch.as_tensor(pop), 'vocabulary_hash': vocab_hash,
                'epoch': epoch, 'tau': tau, 'kg_beta': beta}, path)


def fit(model, x, y, args, device, evaluate=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(x) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    warmup = max(1, int(total_steps * .05))
    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        return .05 + .95 * .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    use_amp = args.amp != 'off' and device.type == 'cuda'
    dtype = torch.bfloat16 if args.amp == 'bf16' else torch.float16
    if use_amp and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError('GPU does not support bf16; use --amp fp16 or --amp off')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp and dtype == torch.float16)
    rng = np.random.default_rng(args.seed)
    history, best, stale = [], {'f1': -1., 'epoch': 0}, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, loss_sum = rng.permutation(len(x)), 0.
        for start in range(0, len(x), args.batch_size):
            ix = order[start:start + args.batch_size]
            xb, yb = x[ix].to(device), y[ix].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                z = model(xb)
                loss = F.binary_cross_entropy_with_logits(z, yb)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += float(loss.detach()) * len(ix)
        record = {'epoch': epoch, 'loss': loss_sum / len(x)}
        if evaluate is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
            record.update(evaluate(model, epoch))
            if record['f1'] > best['f1']:
                best = {k: v for k, v in record.items() if k != 'loss'}
                stale = 0
            else:
                stale += 1
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        (args.output_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        if evaluate is not None and stale >= args.patience:
            break
    return history, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['validate', 'final', 'predict'], default='validate')
    ap.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    ap.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'result_transformer_2026')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--selection-report', type=Path, help='final: take selected epoch and settings from validation report')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--dim', type=int, default=128)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--encoder-layers', type=int, default=2)
    ap.add_argument('--decoder-layers', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=.15)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--eval-batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=.0003)
    ap.add_argument('--weight-decay', type=float, default=.01)
    ap.add_argument('--amp', choices=['off', 'fp16', 'bf16'], default='off')
    ap.add_argument('--eval-every', type=int, default=2)
    ap.add_argument('--patience', type=int, default=10, help='number of evaluation events without improvement')
    ap.add_argument('--val-ratio', type=float, default=.1)
    ap.add_argument('--tau', type=float, default=-.1)
    ap.add_argument('--kg-path', type=Path, default=ROOT / 'kg/kg_edges_direct.csv')
    ap.add_argument('--kg-beta', type=float, default=0., help='fixed inference prior; default isolates the new model')
    ap.add_argument('--augment-single', action='store_true',
                    help='多症状训练记录拆单症状伪样本(标签=完整处方)，与v2子集增强同口径')
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    if args.mode == 'predict' and args.checkpoint is None:
        ap.error('--mode predict requires --checkpoint')
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.eval_every, args.patience,
           args.dim, args.heads, args.encoder_layers, args.decoder_layers) < 1:
        ap.error('counts must be positive')
    if args.selection_report and args.mode != 'final':
        ap.error('--selection-report is only used in final mode')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {args.output_dir}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    vhash = vocabulary_hash(symptoms, herbs)
    sv = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms, 'symptom_ids', 'symptom_names')
    hv = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs, 'item_ids', 'herb_names')
    if args.selection_report:
        selected = json.loads(args.selection_report.read_text(encoding='utf-8'))
        if selected['vocabulary_hash'] != vhash or selected['mode'] != 'validate':
            raise ValueError('selection report is not a matching validation report')
        args.epochs = selected['best']['epoch']
        for k in ['dim', 'heads', 'encoder_layers', 'decoder_layers', 'dropout', 'lr', 'weight_decay',
                  'batch_size', 'tau', 'kg_beta']:
            setattr(args, k, selected['args'][k])
        args.augment_single = bool(selected['args'].get('augment_single', False))
    config = {k: getattr(args, k) for k in ['dim', 'heads', 'encoder_layers', 'decoder_layers', 'dropout']}
    if args.mode == 'predict':
        ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if ck['vocabulary_hash'] != vhash:
            raise ValueError('checkpoint vocabulary mismatch')
        config = ck['config']
        args.tau, args.kg_beta = ck['tau'], ck['kg_beta']
    model = HerbSetTransformer(sv, hv, **config).to(device)
    kg = None
    if args.kg_beta != 0:
        kg, meta = load_kg_prior(args.kg_path, symptoms, herbs)
        if not meta['enabled']:
            raise ValueError('KG has no aligned edges')
    report = {'mode': args.mode, 'vocabulary_hash': vhash,
              'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'parameters': sum(p.numel() for p in model.parameters())}
    if args.mode == 'predict':
        model.load_state_dict(ck['state_dict'])
        pop, selected_epoch = ck['pop'].numpy(), ck['epoch']
    else:
        tr, va = split_train(labels, args.val_ratio, args.seed) if args.mode == 'validate' else (sorted(labels), [])
        train_ids = tr
        features_train, labels_train = features, labels
        if args.augment_single:
            # 症状子集增强：多症状记录额外生成单症状样本（标签=完整处方），与 v2 train.py 同口径。
            # 虚拟ID加 10,000,000 偏移，避免 v2 方案 (uid*400+s+1) 与真实 user_id 的少量碰撞。
            features_train = dict(features)
            labels_train = dict(labels)
            aug_ids = []
            for uid in tr:
                syms = features[uid]
                if len(syms) >= 2:
                    for s in syms:
                        vid = 10_000_000 + uid * 400 + s + 1
                        features_train[vid] = [s]
                        labels_train[vid] = set(labels[uid])
                        aug_ids.append(vid)
            assert not (set(aug_ids) & set(labels)), '虚拟ID与真实ID冲突'
            train_ids = list(tr) + aug_ids
            report['augmented_samples'] = len(aug_ids)
            print(f'[augment-single] 子集增强: +{len(aug_ids)} 单症状样本', flush=True)
        x, y = pad_symptoms(features_train, train_ids, 'cpu'), targets(labels_train, train_ids, len(herbs))
        pop = pop_log_from_labels(labels, tr, len(herbs))
        with torch.no_grad():
            model.bias.copy_(torch.logit(y.mean(0).clamp(1e-4, 1-1e-4)).to(device))
        evaluate = None
        if va:
            xv, yv = pad_symptoms(features, va, 'cpu'), targets(labels, va, len(herbs)).numpy()
            seen = {tuple(sorted(features[u])) for u in tr}
            unseen = np.array([tuple(sorted(features[u])) not in seen for u in va])
            single = np.array([len(features[u]) == 1 for u in va])
            report['validation_counts'] = {'train': len(tr), 'validation': len(va),
                                           'unseen': int(unseen.sum()), 'single': int(single.sum())}
            prior = np.zeros_like(yv) if kg is None else score_kg_users(features, va, kg)
            best_score = [-1.]
            def evaluate(current, epoch):
                raw = predict(current, xv, args, device)
                values = row_f1(raw + args.kg_beta * prior, yv, pop, args.tau)
                info = {'f1': float(values.mean()), 'raw_f1': float(row_f1(raw, yv, pop, args.tau).mean())}
                for name, mask in [('unseen', unseen), ('seen', ~unseen), ('single', single), ('multi', ~single)]:
                    info[name + '_f1'] = float(values[mask].mean()) if mask.any() else None
                if info['f1'] > best_score[0]:
                    best_score[0] = info['f1']
                    save_checkpoint(args.output_dir / 'best.pt', current, config, pop, vhash, epoch, args.tau, args.kg_beta)
                    np.savez_compressed(args.output_dir / 'val_scores.npz', user_ids=np.array(va), scores=raw)
                return info
        _, best = fit(model, x, y, args, device, evaluate)
        report['best'] = best if va else {'epoch': args.epochs}
        selected_epoch = report['best']['epoch']
        if not va:
            save_checkpoint(args.output_dir / 'model.pt', model, config, pop, vhash, selected_epoch, args.tau, args.kg_beta)
    if args.mode != 'validate':
        te = sorted(test)
        scores = predict(model, pad_symptoms(features, te, 'cpu'), args, device)
        prior = np.zeros_like(scores) if kg is None else score_kg_users(features, te, kg)
        rows = top5(scores + args.kg_beta * prior, args.tau, pop)
        output = args.output_dir / 'submission.csv'
        write_submission(output, {u: r.tolist() for u, r in zip(te, rows)})
        np.savez_compressed(args.output_dir / 'test_scores.npz', user_ids=np.array(te), scores=scores)
        report.update({'submission_rows': len(te), 'epoch': selected_epoch,
                       'submission_sha256': hashlib.sha256(output.read_bytes()).hexdigest()})
    (args.output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
