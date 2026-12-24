"""Compare direct classifier with the previous two-tower model on held-out rows."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from data import load_data, load_name_vectors, pad_symptoms, split_train
from model_v2 import HerbRecommenderV2
from train import pop_log_from_labels, score_all, top5
from wide_deep_train import matrix

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=2026)
args = ap.parse_args()
features, labels, test, herbs, symptoms = load_data(ROOT/'data')
tr, va = split_train(labels, .1, args.seed)
direct = np.load(ROOT/f'result_wide_deep_val{args.seed}'/'val_scores.npz')
assert direct['user_ids'].tolist() == va
wide = direct['scores']
names_s = load_name_vectors(ROOT/'features'/'symptom_bge.npz', symptoms,
                            'symptom_ids', 'symptom_names')
names_h = load_name_vectors(ROOT/'features'/'herb_bge.npz', herbs,
                            'item_ids', 'herb_names')
v2_path = ROOT/('result_v2_bce' if args.seed == 2026 else f'result_v2_val_s{args.seed}')
ck = torch.load(v2_path/'val_model.pt', map_location='cpu', weights_only=True)
v2 = HerbRecommenderV2(names_s, names_h, ck['dim'])
v2.load_state_dict(ck['state_dict'])
v2score = score_all(v2, pad_symptoms(features, va, 'cpu'), 256).numpy()
pop = pop_log_from_labels(labels, tr, len(herbs))
combo = Counter(tuple(sorted(features[u])) for u in tr)
seen = np.array([combo[tuple(sorted(features[u]))] > 0 for u in va])
multi = np.array([len(features[u]) > 1 for u in va])
y = np.zeros((len(va), len(herbs)), bool)
sizes = np.array([len(labels[u]) for u in va])
for i,u in enumerate(va):
    y[i, list(labels[u])] = True

# Density-ratio model estimates how representative each validation row is of
# the known, unlabeled test symptom distribution.
xtr = matrix(features, sorted(labels), len(symptoms)).numpy()
xte = matrix(features, sorted(test), len(symptoms)).numpy()
x_all = np.vstack([xtr, xte])
z = np.concatenate([np.zeros(len(xtr)), np.ones(len(xte))])
prop = LogisticRegression(C=.1, max_iter=200).fit(x_all, z)
p = prop.predict_proba(matrix(features, va, len(symptoms)).numpy())[:,1]
ratio = p/(1-p) * len(xtr)/len(xte)
ratio = np.clip(ratio, .25, 4.)
ratio /= ratio.mean()

def evaluate(scores, tau):
    rows = top5(scores, tau, pop)
    hit = y[np.arange(len(va))[:,None], rows].sum(1)
    f = 2*hit/(5+sizes)
    return [float(np.mean(f)), float(np.average(f, weights=ratio)),
            float(np.mean(f[~seen])), float(np.mean(f[multi]))]

print('val size',len(va),'unseen',int((~seen).sum()),'multi',int(multi.sum()))
best = []
for alpha in [0, .25, .5, .75, 1]:
    s = (1-alpha)*v2score + alpha*wide
    for tau in np.arange(-.3, .151, .025):
        vals = evaluate(s, tau)
        best.append((vals[1], vals[0], vals[2], vals[3], alpha, round(float(tau),3)))
print('weighted top 12:')
for row in sorted(best, reverse=True)[:12]: print(row)
for a in [0, .25, .5, .75, 1]:
    rows = sorted((r for r in best if r[4]==a), reverse=True)
    print('alpha',a,'best',rows[0])
for a_unseen in [0, .25, .5, .75, 1]:
    alpha = np.where(seen, 1., a_unseen).astype(np.float32)[:,None]
    scores = alpha*wide + (1-alpha)*v2score
    rows = [(evaluate(scores,t),round(float(t),3)) for t in np.arange(-.25,.051,.025)]
    print('gated unseen alpha',a_unseen,'best',max(rows,key=lambda r:r[0][1]))
fixed = np.where(seen[:,None], wide, .5*wide+.5*v2score)
print('fixed tau -0.1:')
print('v2', evaluate(v2score, -.1))
print('direct', evaluate(wide, -.1))
print('gated', evaluate(fixed, -.1))
