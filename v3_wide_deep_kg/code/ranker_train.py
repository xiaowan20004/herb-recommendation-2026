"""Train a leakage-safe empirical-Bayes + gradient-boosted herb ranker.

Architecture: symptom/pair/exact-combination conditional estimators generate
candidate herbs; one global histogram gradient-boosted classifier reranks them.
Training rows use leave-one-out counts. No test labels or external KG are used.

Run: python ranker_train.py --output-dir result_ranker_2026
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from data import load_data, split_train, write_submission

ROOT = Path(__file__).resolve().parent


def top(scores, k):
    return np.argsort(-scores, kind='stable')[:k]


def f1_rows(ranked, ids, labels):
    return float(np.mean([2 * len(set(row[:5]) & labels[u]) / (5 + len(labels[u]))
                          for row, u in zip(ranked, ids)]))


class ConditionalCounts:
    def __init__(self, features, labels, refs, n_sym, n_item):
        self.features = features
        self.labels = labels
        self.n = len(refs)
        self.n_item = n_item
        self.pop = np.zeros(n_item, np.float32)
        self.sym = np.zeros((n_sym, n_item), np.float32)
        self.sym_n = np.zeros(n_sym, np.float32)
        self.pair = defaultdict(lambda: np.zeros(n_item, np.float32))
        self.pair_n = Counter()
        self.combo = defaultdict(lambda: np.zeros(n_item, np.float32))
        self.combo_n = Counter()
        for uid in refs:
            ss = tuple(sorted(features[uid]))
            yy = list(labels[uid])
            self.pop[yy] += 1
            for s in ss:
                self.sym[s, yy] += 1
                self.sym_n[s] += 1
            for pair in combinations(ss, 2):
                self.pair[pair][yy] += 1
                self.pair_n[pair] += 1
            self.combo[ss][yy] += 1
            self.combo_n[ss] += 1

    def score(self, symptoms, exclude_uid=None):
        ss = tuple(sorted(symptoms))
        own = self.labels[exclude_uid] if exclude_uid is not None else ()
        sub = np.zeros(self.n_item, np.float32)
        if own:
            sub[list(own)] = 1
        n = self.n - bool(own)
        pop = self.pop - sub
        prior = (pop + 0.5) / (n + 1)
        sym_rate = np.zeros(self.n_item, np.float32)
        sym_max = np.zeros(self.n_item, np.float32)
        sym_min = np.ones(self.n_item, np.float32)
        sym_support = 0.
        for s in ss:
            cnt = self.sym[s] - sub
            den = self.sym_n[s] - bool(own)
            rate = (cnt + 25 * prior) / (den + 25)
            sym_rate += rate
            sym_max = np.maximum(sym_max, rate)
            sym_min = np.minimum(sym_min, rate)
            sym_support += den
        sym_rate /= len(ss)
        pairs = list(combinations(ss, 2))
        pair_rate = np.zeros(self.n_item, np.float32)
        pair_support = 0.
        if pairs:
            for p in pairs:
                cnt = self.pair.get(p)
                den = self.pair_n[p] - bool(own)
                if cnt is None:
                    cnt = np.zeros(self.n_item, np.float32)
                rate = (cnt - sub + 12 * sym_rate) / (den + 12)
                pair_rate += rate
                pair_support += den
            pair_rate /= len(pairs)
        else:
            pair_rate = sym_rate.copy()
        combo_count = self.combo.get(ss)
        combo_n = self.combo_n[ss] - bool(own)
        if combo_count is None:
            combo_count = np.zeros(self.n_item, np.float32)
        combo_rate = (combo_count - sub + 35 * (0.75 * sym_rate + 0.25 * pair_rate)) / (combo_n + 35)
        # Additive log-odds generalizes when no exact symptom set has been seen.
        eps = 1e-5
        logit = lambda p: np.log(np.clip(p, eps, 1-eps) / np.clip(1-p, eps, 1-eps))
        nb = logit(prior)
        for s in ss:
            cnt = self.sym[s] - sub
            den = self.sym_n[s] - bool(own)
            rate = (cnt + 50 * prior) / (den + 50)
            nb += (logit(rate) - logit(prior)) / np.sqrt(len(ss))
        nb_rate = 1 / (1 + np.exp(-np.clip(nb, -20, 20)))
        # Each feature is available for all 805 herbs, including zero-count herbs.
        arr = np.stack([
            prior, sym_rate, sym_max, sym_min, pair_rate, combo_rate,
            nb_rate, np.log1p(pop), np.full(self.n_item, np.log1p(combo_n)),
            np.full(self.n_item, np.log1p(sym_support / len(ss))),
            np.full(self.n_item, np.log1p(pair_support / max(1, len(pairs)))),
            np.full(self.n_item, len(ss)), combo_count - sub,
        ], axis=1).astype(np.float32)
        base = 0.55 * combo_rate + 0.25 * nb_rate + 0.2 * sym_rate
        return arr, [base, combo_rate, nb_rate, sym_rate, pair_rate, prior]


def candidates(channels, k=18):
    result = set()
    for c in channels:
        result.update(top(c, k).tolist())
    return np.array(sorted(result), dtype=np.int32)


def make_training(counts, features, labels, ids, candidate_k, max_users, seed):
    rng = np.random.default_rng(seed)
    use = np.array(ids)
    if max_users and len(use) > max_users:
        use = rng.choice(use, max_users, replace=False)
    chunks_x, chunks_y = [], []
    covered, positives = 0, 0
    for j, uid in enumerate(use):
        x, ch = counts.score(features[int(uid)], exclude_uid=int(uid))
        cand = candidates(ch, candidate_k)
        y = np.isin(cand, list(labels[int(uid)])).astype(np.uint8)
        covered += int(y.sum())
        positives += len(labels[int(uid)])
        chunks_x.append(x[cand])
        chunks_y.append(y)
        if (j+1) % 5000 == 0:
            print(f'  LOO features {j+1}/{len(use)}', flush=True)
    return np.concatenate(chunks_x), np.concatenate(chunks_y), covered / positives


def predict(counts, features, ids, model, candidate_k):
    rows, raw_rows, recall_count = [], [], []
    for uid in ids:
        x, ch = counts.score(features[uid])
        cand = candidates(ch, candidate_k)
        p = model.predict_proba(x[cand])[:, 1]
        row = cand[np.lexsort((cand, -p))[:5]]
        rows.append(row)
        raw_rows.append(top(ch[0], 5))
        recall_count.append(len(cand))
    return np.array(rows), np.array(raw_rows), float(np.mean(recall_count))


def fit_ranker(counts, features, labels, ids, args, seed):
    x, y, recall = make_training(counts, features, labels, ids,
                                 args.candidate_k, args.max_train_users, seed)
    print(f'训练候选 {len(y)}，正例比例 {y.mean():.3f}，真实药物候选召回 {recall:.3f}', flush=True)
    model = HistGradientBoostingClassifier(
        max_iter=args.iterations, max_leaf_nodes=args.leaves,
        learning_rate=args.learning_rate, l2_regularization=10.0,
        min_samples_leaf=80, early_stopping=False, random_state=seed)
    model.fit(x, y)
    return model, {'rows': len(y), 'candidate_recall': recall}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'result_ranker_2026')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--val-ratio', type=float, default=.1)
    ap.add_argument('--candidate-k', type=int, default=18)
    ap.add_argument('--max-train-users', type=int, default=16000)
    ap.add_argument('--iterations', type=int, default=120)
    ap.add_argument('--leaves', type=int, default=15)
    ap.add_argument('--learning-rate', type=float, default=.05)
    ap.add_argument('--skip-final', action='store_true')
    args = ap.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'输出目录非空: {args.output_dir}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    train_ids, val_ids = split_train(labels, args.val_ratio, args.seed)
    print(f'验证训练={len(train_ids)} 验证={len(val_ids)}', flush=True)
    val_counts = ConditionalCounts(features, labels, train_ids, len(symptoms), len(herbs))
    model, info = fit_ranker(val_counts, features, labels, train_ids, args, args.seed)
    pred, raw, size = predict(val_counts, features, val_ids, model, args.candidate_k)
    val_metrics = {
        'ranker_f1': f1_rows(pred, val_ids, labels),
        'raw_f1': f1_rows(raw, val_ids, labels),
        'unseen_ranker_f1': f1_rows([r for u, r in zip(val_ids,pred)
                                    if val_counts.combo_n[tuple(sorted(features[u]))] == 0],
                                   [u for u in val_ids if val_counts.combo_n[tuple(sorted(features[u]))] == 0], labels),
        'mean_candidates': size, **info}
    print('验证:', json.dumps(val_metrics, ensure_ascii=False), flush=True)
    if not args.skip_final:
        all_ids = sorted(labels)
        final_counts = ConditionalCounts(features, labels, all_ids, len(symptoms), len(herbs))
        final_model, final_info = fit_ranker(final_counts, features, labels, all_ids, args, args.seed)
        test_ids = sorted(test)
        test_pred, _, test_size = predict(final_counts, features, test_ids, final_model, args.candidate_k)
        write_submission(args.output_dir / 'submission.csv',
                         {u: row.tolist() for u, row in zip(test_ids, test_pred)})
        joblib.dump(final_model, args.output_dir / 'ranker.joblib')
        val_metrics['final_training'] = final_info
        val_metrics['test_mean_candidates'] = test_size
    val_metrics['seconds'] = round(time.time() - started, 1)
    (args.output_dir / 'metrics.json').write_text(json.dumps(val_metrics, indent=2), encoding='utf-8')
    print(f'完成: {args.output_dir}', flush=True)


if __name__ == '__main__':
    main()
