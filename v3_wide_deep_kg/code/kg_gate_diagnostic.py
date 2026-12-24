"""Find which query groups benefit from a fixed KG direct-path residual."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from data import load_data, split_train
from kg_optimize import path_matrices, variants, baseline_val, test_ratio
from kg_features import score_kg_users
from train import pop_log_from_labels, top5

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(4)
features,labels,test,herbs,syms=load_data(ROOT/'data')
counts,idf=path_matrices(syms,herbs)
all_rows=[]
for seed in (2026,2049):
    refs,ids=split_train(labels,.1,seed)
    base,unseen=baseline_val(seed,features,labels,herbs,syms,refs,ids)
    pop=pop_log_from_labels(labels,refs,len(herbs))
    truth=np.zeros((len(ids),len(herbs)),bool)
    sizes=np.array([len(labels[u]) for u in ids])
    for i,u in enumerate(ids):truth[i,list(labels[u])]=True
    multi=np.array([len(features[u])>1 for u in ids])
    combo=Counter(tuple(sorted(features[u])) for u in refs)
    rare=np.array([combo[tuple(sorted(features[u]))]<5 for u in ids])
    weights=test_ratio(features,labels,test,syms,ids)
    graph=variants(features,labels,refs,syms,herbs,counts,idf)
    base_rows=top5(base,-.1,pop)
    base_f=2*truth[np.arange(len(ids))[:,None],base_rows].sum(1)/(5+sizes)
    groups={'all':np.ones(len(ids),bool),'seen':~unseen,'unseen':unseen,
            'single':~multi,'multi':multi,'rare':rare,'common':~rare}
    for name,prior in graph.items():
        kg=score_kg_users(features,ids,prior)
        for beta in (.1,.2,.3):
            for scope in ('all','seen','unseen','single','multi','rare','common'):
                mask=groups[scope]
                rows=top5(base+beta*kg*mask[:,None],-.1,pop)
                f=2*truth[np.arange(len(ids))[:,None],rows].sum(1)/(5+sizes)
                diff=f-base_f
                all_rows.append({'seed':seed,'variant':name,'beta':beta,'scope':scope,
                                 'delta':round(float(diff.mean()),6),
                                 'weighted_delta':round(float(np.average(diff,weights=weights)),6),
                                 'changed':int(np.any(rows!=base_rows,axis=1).sum())})
for name in ('binary','idf_reliability','log_paths'):
    rows=[r for r in all_rows if r['variant']==name and r['beta']==.1]
    print(name)
    for scope in ('all','seen','unseen','single','multi','rare','common'):
        print(scope,[(r['seed'],r['delta'],r['weighted_delta'],r['changed'])
                     for r in rows if r['scope']==scope])
(ROOT/'kg'/'kg_gate_diagnostic.json').write_text(json.dumps(all_rows,indent=2),
                                                 encoding='utf-8')
