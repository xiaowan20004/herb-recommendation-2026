"""Build an experimental KG-assisted submission without replacing the winner.

The KG residual uses only direct symptom -> efficacy <- herb paths. The
coefficient is intentionally small; two local holdouts did not show consistent
gain, so this is a platform probe rather than a promoted model.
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
from kg_features import load_kg_prior, score_kg_users
from model_v2 import HerbRecommenderV2
from train import pop_log_from_labels, score_all, top5

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kg-file', type=Path, default=ROOT/'kg'/'kg_edges_direct.csv')
    ap.add_argument('--direct-dir', type=Path, default=ROOT/'result_wide_deep_final')
    ap.add_argument('--v2-dir', type=Path, default=ROOT/'result_final_v2')
    ap.add_argument('--output-dir', type=Path, default=ROOT/'result_kg_direct_probe')
    ap.add_argument('--beta', type=float, default=.1)
    ap.add_argument('--tau', type=float, default=-.1)
    args = ap.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'output directory is not empty: {args.output_dir}')
    torch.set_num_threads(4)
    features, labels, test, herbs, symptoms = load_data(ROOT/'data')
    ids = sorted(test)
    direct_data = np.load(args.direct_dir/'test_scores.npz')
    if direct_data['user_ids'].tolist() != ids:
        raise ValueError('direct test score IDs do not match test.csv')
    direct = direct_data['scores']
    svec = load_name_vectors(ROOT/'features'/'symptom_bge.npz', symptoms,
                             'symptom_ids', 'symptom_names')
    hvec = load_name_vectors(ROOT/'features'/'herb_bge.npz', herbs,
                             'item_ids', 'herb_names')
    ck = torch.load(args.v2_dir/'model.pt', map_location='cpu', weights_only=True)
    old_model = HerbRecommenderV2(svec,hvec,ck['dim'])
    old_model.load_state_dict(ck['state_dict'])
    old = score_all(old_model,pad_symptoms(features,ids,'cpu'),256).numpy()
    combo = Counter(tuple(sorted(features[u])) for u in labels)
    unseen = np.array([combo[tuple(sorted(features[u]))] == 0 for u in ids])
    base = direct.copy()
    base[unseen] = .5*direct[unseen] + .5*old[unseen]
    kg, meta = load_kg_prior(args.kg_file,symptoms,herbs)
    if not meta['enabled']:
        raise ValueError('KG has no aligned edges')
    kg_score = score_kg_users(features,ids,kg)
    fused = base + args.beta*kg_score
    pop = pop_log_from_labels(labels,sorted(labels),len(herbs))
    baseline_rows = top5(base,args.tau,pop)
    rows = top5(fused,args.tau,pop)
    args.output_dir.mkdir(parents=True)
    output = args.output_dir/'submission.csv'
    write_submission(output,{u:r.tolist() for u,r in zip(ids,rows)})
    with output.open(encoding='utf-8-sig',newline='') as f:
        records = list(csv.DictReader(f))
    assert [int(r['user_id']) for r in records] == ids
    assert all(len(set(json.loads(r['item_ids']))) == 5 and
               all(0 <= h < len(herbs) for h in json.loads(r['item_ids']))
               for r in records)
    report = {
        'status':'experimental; local validation did not show consistent gain',
        'source':str(args.kg_file), 'kg_edges':meta['matched_edges'],
        'kg_active_test_rows':int((kg_score.max(axis=1)>0).sum()),
        'beta':args.beta,'tau':args.tau,'rows':len(records),
        'changed_top5_rows':int(np.any(rows != baseline_rows,axis=1).sum()),
        'unseen_combo_rows':int(unseen.sum()),
        'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (args.output_dir/'report.json').write_text(
        json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    print(output.resolve(),flush=True)


if __name__ == '__main__':
    main()
