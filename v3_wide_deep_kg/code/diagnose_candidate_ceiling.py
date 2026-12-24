"""Estimate how much validation truth appears in the current model's Top-K."""
import numpy as np
import torch

from data import load_data,split_train
from kg_optimize import baseline_val
from kg_features import load_kg_prior,score_kg_users
from train import pop_log_from_labels,top5

torch.set_num_threads(4)
features,labels,test,herbs,syms=load_data('data')
kg,_=load_kg_prior('kg/kg_edges_direct.csv',syms,herbs)
for seed in (2026,2049):
    tr,va=split_train(labels,.1,seed)
    base,unseen=baseline_val(seed,features,labels,herbs,syms,tr,va)
    scores=base+.1*score_kg_users(features,va,kg)
    pop=pop_log_from_labels(labels,tr,len(herbs))
    ranked=np.argsort(-(scores+.1*pop[None,:]),axis=1,kind='stable')
    values={}
    for k in (5,10,20,50):
        hits=np.array([len(set(row[:k])&labels[u]) for row,u in zip(ranked,va)])
        f=np.array([2*np.minimum(5,h)/(5+len(labels[u])) for h,u in zip(hits,va)])
        values[k]={'mean_truth_in_candidates':round(float(hits.mean()),3),
                   'oracle_f1_at5':round(float(f.mean()),5)}
    for name,mask in [('single',np.array([len(features[u])==1 for u in va])),
                      ('multi',np.array([len(features[u])>1 for u in va]))]:
        h5=np.array([len(set(row[:5])&labels[u]) for row,u in zip(ranked[mask],np.array(va)[mask])])
        h20=np.array([len(set(row[:20])&labels[u]) for row,u in zip(ranked[mask],np.array(va)[mask])])
        values[name]={'mean_hits5':round(float(h5.mean()),3),'mean_hits20':round(float(h20.mean()),3)}
    print(seed,values)
