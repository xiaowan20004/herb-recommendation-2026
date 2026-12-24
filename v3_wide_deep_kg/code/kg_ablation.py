"""Evaluate external KG residuals against the submitted gate on two holdouts.

Only validation labels enter the metrics; the KG is read from kg/kg_edges.csv.
No test labels are accessed. The chosen coefficient is fixed before test scoring.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from data import load_data, load_name_vectors, pad_symptoms, split_train
from kg_features import load_kg_prior, score_kg_users
from model_v2 import HerbRecommenderV2
from train import pop_log_from_labels, score_all, top5

ROOT = Path(__file__).resolve().parent


def run(seed, features, labels, herbs, symptoms, kg):
    tr, va = split_train(labels, .1, seed)
    direct_art = np.load(ROOT/f'result_wide_deep_val{seed}'/'val_scores.npz')
    assert direct_art['user_ids'].tolist() == va
    direct = direct_art['scores']
    s_names = load_name_vectors(ROOT/'features'/'symptom_bge.npz', symptoms,
                                'symptom_ids', 'symptom_names')
    h_names = load_name_vectors(ROOT/'features'/'herb_bge.npz', herbs,
                                'item_ids', 'herb_names')
    ck_dir = ROOT/('result_v2_bce' if seed == 2026 else f'result_v2_val_s{seed}')
    ck = torch.load(ck_dir/'val_model.pt', map_location='cpu', weights_only=True)
    model = HerbRecommenderV2(s_names, h_names, ck['dim'])
    model.load_state_dict(ck['state_dict'])
    old = score_all(model, pad_symptoms(features, va, 'cpu'), 256).numpy()
    combo = Counter(tuple(sorted(features[u])) for u in tr)
    unseen = np.array([combo[tuple(sorted(features[u]))] == 0 for u in va])
    base = direct.copy()
    base[unseen] = .5*direct[unseen] + .5*old[unseen]
    prior = score_kg_users(features, va, kg)
    active = prior.max(axis=1) > 0
    pop = pop_log_from_labels(labels, tr, len(herbs))
    y = np.zeros((len(va), len(herbs)), bool)
    sizes = np.array([len(labels[u]) for u in va])
    for i,u in enumerate(va):
        y[i,list(labels[u])] = True

    def metric(scores):
        rows = top5(scores, -.1, pop)
        f = 2*y[np.arange(len(va))[:,None], rows].sum(axis=1)/(5+sizes)
        return {'all': round(float(f.mean()),6),
                'unseen': round(float(f[unseen].mean()),6),
                'active': round(float(f[active].mean()),6)}

    result = {'seed':seed, 'n_val':len(va), 'unseen':int(unseen.sum()),
              'kg_active':int(active.sum()), 'baseline':metric(base),
              'configs':[]}
    trained_path = ROOT/f'result_kg_wide_deep_val{seed}'/'val_scores.npz'
    if trained_path.exists():
        trained = np.load(trained_path)
        assert trained['user_ids'].tolist() == va
        kg_direct = trained['scores']
        kg_gated = kg_direct.copy()
        kg_gated[unseen] = .5*kg_direct[unseen] + .5*old[unseen]
        result['trained_kg_direct'] = metric(kg_direct)
        result['trained_kg_gated'] = metric(kg_gated)
    for scope in ['all','unseen']:
        mask = np.ones(len(va),bool) if scope=='all' else unseen
        for beta in [0,.05,.1,.2,.4,.8,1.6,-.1,-.4]:
            s = base + beta * prior * mask[:,None]
            result['configs'].append({'scope':scope,'beta':beta,**metric(s)})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT/'kg'/'kg_ablation.json')
    ap.add_argument('--kg-file', type=Path, default=ROOT/'kg'/'kg_edges.csv')
    args = ap.parse_args()
    torch.set_num_threads(4)
    features, labels, test, herbs, symptoms = load_data(ROOT/'data')
    kg, meta = load_kg_prior(args.kg_file, symptoms, herbs)
    print('KG:', meta['matched_edges'], 'edges,',
          int(np.any(kg,axis=1).sum()), 'symptoms,',
          int(np.any(kg,axis=0).sum()), 'herbs', flush=True)
    result = {'source':str(args.kg_file),'meta':meta,'splits':[
        run(seed,features,labels,herbs,symptoms,kg) for seed in (2026,2049)]}
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    for r in result['splits']:
        print('seed',r['seed'],'baseline',r['baseline'])
        print('trained_kg_direct',r.get('trained_kg_direct'))
        print('trained_kg_gated',r.get('trained_kg_gated'))
        for c in r['configs']:
            print(c)
    print(args.output,flush=True)


if __name__ == '__main__':
    main()
