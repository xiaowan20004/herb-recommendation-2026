"""Advanced ensemble training entrypoint.

This script combines the strongest signals found in the data:

1. statistical memory from repeated symptom combinations;
2. the existing v2 neural two-tower model;
3. an optional external TCM knowledge-graph prior;
4. validation-set fusion directly optimized for F1@5.

Typical use:
  python advanced_train.py --output-dir result_advanced_ensemble

Fast smoke test:
  python advanced_train.py --epochs 1 --seeds 2026 --output-dir result_smoke
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from data import load_data, load_name_vectors, pad_symptoms, split_train, write_submission
from kg_features import load_kg_prior, score_kg_users
from metrics import f1_at_5
from stats_memory import StatisticalMemoryScorer, default_stat_grid, topk, zscore_rows
from train import pop_log_from_labels, score_all, train_one

ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def arange_grid(start, stop, step, digits=4):
    values = []
    current = start
    while current <= stop + step * 0.5:
        values.append(round(float(current), digits))
        current += step
    return values


def f1_from_rows(rows, user_ids, labels):
    predictions = {uid: row.tolist() for uid, row in zip(user_ids, rows)}
    truth = {uid: sorted(labels[uid]) for uid in user_ids}
    return f1_at_5(predictions, truth)


def eval_scores(scores, user_ids, labels, pop_log=None, tau=0.0):
    adjusted = scores if pop_log is None else scores - tau * pop_log[None, :]
    return f1_from_rows(topk(adjusted, 5), user_ids, labels)


def select_stat_channel(features, labels, train_ids, val_ids, num_items):
    results = []
    for config in default_stat_grid():
        scorer = StatisticalMemoryScorer(num_items, **config).fit(features, labels, train_ids)
        scores = scorer.score_users(features, val_ids)
        score = eval_scores(scores, val_ids, labels)
        results.append({'f1': score, 'config': scorer.config()})
        print(f'[stat] f1={score:.5f} config={json.dumps(scorer.config())}', flush=True)
    best = max(results, key=lambda row: row['f1'])
    scorer = StatisticalMemoryScorer(num_items, **best['config']).fit(features, labels, train_ids)
    scores = scorer.score_users(features, val_ids)
    return scorer, scores, best, results


def fuse_scores(stat_scores, nn_scores, kg_scores, weights, tau, pop_log):
    fused = weights['stat'] * zscore_rows(stat_scores)
    if nn_scores is not None and weights.get('nn', 0.0):
        fused = fused + weights['nn'] * zscore_rows(nn_scores)
    if kg_scores is not None and weights.get('kg', 0.0):
        fused = fused + weights['kg'] * zscore_rows(kg_scores)
    return fused - tau * pop_log[None, :]


def search_fusion(args, stat_scores, nn_scores, kg_scores, val_ids, labels, pop_log):
    nn_grid = [0.0] if nn_scores is None else arange_grid(0.0, 0.7, args.nn_alpha_step)
    kg_grid = [0.0] if kg_scores is None else arange_grid(0.0, 0.25, args.kg_alpha_step)
    tau_grid = arange_grid(args.tau_grid[0], args.tau_grid[1], args.tau_grid[2])

    best = None
    tried = 0
    for nn_alpha in nn_grid:
        for kg_alpha in kg_grid:
            stat_alpha = 1.0 - nn_alpha - kg_alpha
            if stat_alpha < -1e-9:
                continue
            weights = {
                'stat': max(0.0, round(stat_alpha, 6)),
                'nn': round(nn_alpha, 6),
                'kg': round(kg_alpha, 6),
            }
            for tau in tau_grid:
                scores = fuse_scores(stat_scores, nn_scores, kg_scores, weights, tau, pop_log)
                f1 = f1_from_rows(topk(scores, 5), val_ids, labels)
                tried += 1
                if best is None or f1 > best['f1']:
                    best = {'f1': f1, 'weights': weights, 'tau': tau}

    print(f'[fusion] tried={tried} best={json.dumps(best)}', flush=True)
    return best


def validate_submission(path, expected_user_ids, num_items):
    import csv
    import json as json_module

    seen = set()
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['user_id', 'item_ids']:
            raise ValueError('submission header must be user_id,item_ids')
        for row in reader:
            uid = int(row['user_id'])
            items = json_module.loads(row['item_ids'])
            if uid in seen:
                raise ValueError(f'duplicate user_id: {uid}')
            if len(items) != 5 or len(set(items)) != 5:
                raise ValueError(f'user {uid}: item_ids must contain 5 unique ids')
            if any(type(item) is not int or not 0 <= item < num_items for item in items):
                raise ValueError(f'user {uid}: illegal item id in {items}')
            seen.add(uid)
    missing = set(expected_user_ids) - seen
    extra = seen - set(expected_user_ids)
    if missing or extra:
        raise ValueError(f'submission user mismatch: missing={len(missing)} extra={len(extra)}')


def train_neural_scores(args, ids, score_ids, features, labels, herbs, symptom_names, herb_names,
                        output_dir, desc, save_models):
    if args.no_neural:
        return None, {}

    histories = {}
    scores_sum = None
    for seed in args.seeds:
        args.seed = seed
        set_seed(seed)
        model, history = train_one(args, ids, features, labels, herbs,
                                   symptom_names, herb_names, 'cpu', f'{desc}-s{seed}')
        histories[f'{desc}_s{seed}'] = history
        x_score = pad_symptoms(features, score_ids, 'cpu')
        scores = score_all(model, x_score, args.batch_size).numpy().astype(np.float32)
        scores_sum = scores if scores_sum is None else scores_sum + scores
        if save_models:
            torch.save({
                'state_dict': model.state_dict(),
                'dim': args.dim,
                'seed': seed,
                'loss': args.loss,
                'model': args.model,
            }, output_dir / f'model_s{seed}.pt')
    return scores_sum / len(args.seeds), histories


def main():
    parser = argparse.ArgumentParser(description='Statistical-memory + v2 neural + optional KG ensemble')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_advanced_ensemble')
    parser.add_argument('--model', choices=['v1', 'v2'], default='v2')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--seeds', type=int, nargs='+', default=[2026, 2027, 2028])
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--loss', choices=['bce', 'wbce', 'focal'], default='bce')
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--skip-final', action='store_true')
    parser.add_argument('--no-neural', action='store_true',
                        help='Use only statistical memory and optional KG channels.')
    parser.add_argument('--use-kg', choices=['none', 'auto', 'require'], default='auto')
    parser.add_argument('--kg-path', type=Path, default=None,
                        help='CSV/TSV/JSON/JSONL file or directory containing external KG rows.')
    parser.add_argument('--tau-grid', type=float, nargs=3, default=(-0.2, 0.25, 0.025),
                        metavar=('START', 'STOP', 'STEP'))
    parser.add_argument('--nn-alpha-step', type=float, default=0.05)
    parser.add_argument('--kg-alpha-step', type=float, default=0.05)
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('output directory is not empty; choose a new --output-dir')
    if not 0 < args.val_ratio < 1:
        raise ValueError('--val-ratio must be between 0 and 1 for fusion tuning')

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    symptom_names = load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                                      'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                                   'item_ids', 'herb_names')
    num_items = len(herbs)
    all_train_ids = sorted(labels)
    test_ids = sorted(test)

    train_ids, val_ids = split_train(labels, args.val_ratio, args.seed)
    train_ids, val_ids = sorted(train_ids), sorted(val_ids)
    print(f'[data] train={len(train_ids)} val={len(val_ids)} test={len(test_ids)} items={num_items}', flush=True)

    args.freq = np.zeros(num_items, dtype=np.float32)
    for uid in train_ids:
        args.freq[sorted(labels[uid])] += 1.0

    stat_model, stat_val, stat_best, stat_results = select_stat_channel(
        features, labels, train_ids, val_ids, num_items)

    kg_prior, kg_meta = load_kg_prior(args.kg_path, symptoms, herbs) if args.use_kg != 'none' else (
        np.zeros((len(symptoms), num_items), dtype=np.float32),
        {'enabled': False, 'reason': 'disabled by --use-kg', 'matched_edges': 0, 'files': []},
    )
    if args.use_kg == 'require' and not kg_meta.get('enabled'):
        raise ValueError(f'KG was required but no matched symptom-herb edges were found: {kg_meta}')
    kg_val = score_kg_users(features, val_ids, kg_prior) if kg_meta.get('enabled') else None
    print(f'[kg] {json.dumps(kg_meta, ensure_ascii=False)}', flush=True)

    nn_val, val_histories = train_neural_scores(
        args, train_ids, val_ids, features, labels, herbs, symptom_names, herb_names,
        args.output_dir, 'val', save_models=False)

    channel_scores = {'stat': eval_scores(stat_val, val_ids, labels)}
    if nn_val is not None:
        channel_scores['nn'] = eval_scores(
            nn_val, val_ids, labels, pop_log_from_labels(labels, train_ids, num_items), tau=-0.125)
    if kg_val is not None:
        channel_scores['kg'] = eval_scores(kg_val, val_ids, labels)
    print(f'[channels] {json.dumps(channel_scores)}', flush=True)

    pop_log_val = pop_log_from_labels(labels, train_ids, num_items).astype(np.float32)
    fusion = search_fusion(args, stat_val, nn_val, kg_val, val_ids, labels, pop_log_val)

    history = {
        'args': {key: str(value) for key, value in vars(args).items()},
        'stat_best': stat_best,
        'stat_results': stat_results,
        'kg': kg_meta,
        'channel_scores': channel_scores,
        'fusion': fusion,
        'histories': val_histories,
    }

    if not args.skip_final:
        print('[final] fitting full statistical memory channel', flush=True)
        stat_final = StatisticalMemoryScorer(num_items, **stat_best['config']).fit(
            features, labels, all_train_ids)
        stat_test = stat_final.score_users(test, test_ids)
        kg_test = score_kg_users(test, test_ids, kg_prior) if kg_meta.get('enabled') else None

        args.freq = np.zeros(num_items, dtype=np.float32)
        for uid in all_train_ids:
            args.freq[sorted(labels[uid])] += 1.0
        nn_test, final_histories = train_neural_scores(
            args, all_train_ids, test_ids, features, labels, herbs, symptom_names, herb_names,
            args.output_dir, 'final', save_models=True)
        history['histories'].update(final_histories)

        pop_log_final = pop_log_from_labels(labels, all_train_ids, num_items).astype(np.float32)
        final_scores = fuse_scores(
            stat_test, nn_test, kg_test, fusion['weights'], fusion['tau'], pop_log_final)
        ranked = topk(final_scores, 5)
        predictions = {uid: row.tolist() for uid, row in zip(test_ids, ranked)}
        submission_path = args.output_dir / 'submission.csv'
        write_submission(submission_path, predictions)
        validate_submission(submission_path, test_ids, num_items)
        print(f'[final] submission written: {submission_path}', flush=True)

    (args.output_dir / 'fusion_config.json').write_text(
        json.dumps({
            'stat_config': stat_best['config'],
            'fusion': fusion,
            'kg': kg_meta,
        }, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )
    (args.output_dir / 'history.json').write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )


if __name__ == '__main__':
    main()
