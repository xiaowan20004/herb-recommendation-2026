"""Build the final test submission from a trained direct classifier and v2.

Seen symptom combinations use the direct classifier. For unseen combinations,
the direct logits and the established v2 logits are averaged. The rule was
checked on two held-out seeds (2026, 2049) before using any test labels.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data import load_data, load_name_vectors, pad_symptoms, write_submission
from model_v2 import HerbRecommenderV2
from train import pop_log_from_labels, score_all, top5

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, default=ROOT/'data')
    ap.add_argument('--features-dir', type=Path, default=ROOT/'features')
    ap.add_argument('--direct-dir', type=Path, default=ROOT/'result_wide_deep_final')
    ap.add_argument('--v2-dir', type=Path, default=ROOT/'result_final_v2')
    ap.add_argument('--output-dir', type=Path, default=ROOT/'result_rebuilt_2026')
    ap.add_argument('--tau', type=float, default=-.1)
    args = ap.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'输出目录非空: {args.output_dir}')
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    test_ids = sorted(test)
    d = np.load(args.direct_dir/'test_scores.npz')
    if d['user_ids'].tolist() != test_ids:
        raise ValueError('direct test scores user_id mismatch')
    direct = d['scores']
    sym_names = load_name_vectors(args.features_dir/'symptom_bge.npz', symptoms,
                                  'symptom_ids', 'symptom_names')
    herb_names = load_name_vectors(args.features_dir/'herb_bge.npz', herbs,
                                   'item_ids', 'herb_names')
    ck = torch.load(args.v2_dir/'model.pt', map_location='cpu', weights_only=True)
    v2 = HerbRecommenderV2(sym_names, herb_names, ck['dim'])
    v2.load_state_dict(ck['state_dict'])
    torch.set_num_threads(4)
    old = score_all(v2, pad_symptoms(features, test_ids, 'cpu'), 256).numpy()
    combo = Counter(tuple(sorted(features[u])) for u in labels)
    unseen = np.array([combo[tuple(sorted(features[u]))] == 0 for u in test_ids])
    combined = direct.copy()
    combined[unseen] = .5*direct[unseen] + .5*old[unseen]
    pop = pop_log_from_labels(labels, sorted(labels), len(herbs))
    rows = top5(combined, args.tau, pop)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir/'submission.csv'
    write_submission(out, {u:r.tolist() for u,r in zip(test_ids,rows)})
    with out.open(encoding='utf-8-sig', newline='') as f:
        records = list(csv.DictReader(f))
    assert len(records) == len(test_ids)
    assert [int(r['user_id']) for r in records] == test_ids
    assert all(len(set(json.loads(r['item_ids']))) == 5 and
               all(0 <= item < len(herbs) for item in json.loads(r['item_ids']))
               for r in records)
    direct_rows = top5(direct, args.tau, pop)
    old_rows = top5(old, args.tau, pop)
    report = {
        'rows': len(records), 'items': len(herbs), 'tau': args.tau,
        'unseen_combo_rows': int(unseen.sum()),
        'different_from_direct': int(np.any(rows != direct_rows, axis=1).sum()),
        'different_from_v2': int(np.any(rows != old_rows, axis=1).sum()),
        'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
        'recipe': 'direct WideDeep if combo seen; 0.5 direct + 0.5 v2 if unseen',
    }
    (args.output_dir/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    print(out.resolve(), flush=True)


if __name__ == '__main__':
    main()
