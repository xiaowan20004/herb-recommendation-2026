"""Focused check of graph strength on common single-symptom records."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch

from data import load_data,split_train
from kg_optimize import baseline_val,test_ratio
from kg_features import load_kg_prior,score_kg_users
from train import pop_log_from_labels,top5

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(4)
features,labels,test,herbs,syms=load_data(ROOT/'data')
kg,_=load_kg_prior(ROOT/'kg'/'kg_edges_direct.csv',syms,herbs)
results={}
for seed in (2026,2049):
    tr,va=split_train(labels,.1,seed)
    base,unseen=baseline_val(seed,features,labels,herbs,syms,tr,va)
    k=score_kg_users(features,va,kg)
    pop=pop_log_from_labels(labels,tr,len(herbs))
    y=np.zeros((len(va),len(herbs)),bool)
    sizes=np.array([len(labels[u]) for u in va])
    for i,u in enumerate(va):y[i,list(labels[u])]=True
    weights=test_ratio(features,labels,test,syms,va)
    combo=Counter(tuple(sorted(features[u])) for u in tr)
    support=np.array([combo[tuple(sorted(features[u]))] for u in va])
    single=np.array([len(features[u])==1 for u in va])
    masks={'single':single,'single_common':single&(support>=5),
           'single_seen':single&(support>0),'common':support>=5}
    def metric(scores):
        rows=top5(scores,-.1,pop)
        f=2*y[np.arange(len(va))[:,None],rows].sum(1)/(5+sizes)
        return [round(float(f.mean()),6),round(float(np.average(f,weights=weights)),6)]
    winner=metric(base+.1*k)
    result={'winner':winner,'configs':[]}
    for scope,mask in masks.items():
        for beta in (.2,.25,.3,.35,.4,.5):
            sc=metric(base+beta*k*mask[:,None])
            result['configs'].append({'scope':scope,'beta':beta,'metric':sc,
                                      'delta':[round(a-b,6) for a,b in zip(sc,winner)]})
    results[seed]=result
    print('seed',seed,'winner',winner,flush=True)
all_keys=[(r['scope'],r['beta']) for r in results[2026]['configs']]
rank=[]
for key in all_keys:
    rows=[next(r for r in results[seed]['configs'] if (r['scope'],r['beta'])==key)
          for seed in (2026,2049)]
    rank.append((min(r['delta'][1] for r in rows),
                 sum(r['delta'][1] for r in rows)/2,key,
                 [r['delta'] for r in rows]))
for r in sorted(rank,reverse=True)[:12]:print(r)
(ROOT/'kg'/'kg_target_search.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
