"""Evaluate KG path strength and reliability on the existing ranker.

The baseline is the exact submitted wide/deep + v2 gate. Every validation
feature based on labels is fitted only on that split's training portion.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np
import torch


from data import load_data, load_name_vectors, pad_symptoms, split_train
from kg_features import load_kg_prior, score_kg_users
from kg.kg_lexicon import HERB_EN2ZH, SYMPTOM_ZH2EN
from model_v2 import HerbRecommenderV2
from train import pop_log_from_labels, score_all, top5
from wide_deep_train import matrix

ROOT = Path(__file__).resolve().parent
# 本地整理后脚本位于 v3_wide_deep_kg/code/，kg/ 数据在项目根目录，逐级向上查找。
if not (ROOT / 'kg').exists():
    for _candidate in (ROOT.parent, ROOT.parent.parent):
        if (_candidate / 'kg').exists():
            ROOT = _candidate
            break


def word_match(a,b):
    a,b=a.lower().strip(),b.lower().strip()
    if a==b:return True
    short,long=(a,b) if len(a)<=len(b) else (b,a)
    if len(short)<6 and len(short.split())<2:return False
    return re.search(r'(?<![a-z])'+re.escape(short)+r'(?![a-z])',long) is not None


def path_matrices(symptoms, herbs):
    folder = ROOT/'kg'
    with (folder/'node-v2-eng260502.csv').open(encoding='gb18030',newline='') as f:
        nodes = list(csv.DictReader(f))
    with (folder/'edge-v2-eng260502.csv').open(encoding='utf-8-sig',newline='') as f:
        edges = list(csv.DictReader(f))
    herb_vocab = {name:i for i,name in enumerate(herbs)}
    graph_herbs = {}
    for node in nodes:
        if node['LABEL'] != 'Chinese herb name':
            continue
        for zh in HERB_EN2ZH.get(node['ENGLISHNAME'], []):
            if zh in herb_vocab:
                graph_herbs[node['ID']] = herb_vocab[zh]
                break
            hits = [i for name,i in herb_vocab.items()
                    if (zh in name or name in zh) and len(name)>=2]
            if len(hits)==1:
                graph_herbs[node['ID']] = hits[0]
                break
    graph_syms = {node['ID']:node['ENGLISHNAME'].split(' (')[0].lower()
                  for node in nodes if 'Symptom' in node['LABEL']}
    reverse_sym = defaultdict(set)
    for s,zh in enumerate(symptoms):
        for node_id,base in graph_syms.items():
            if any(word_match(en,base) for en in SYMPTOM_ZH2EN.get(zh,[])):
                reverse_sym[node_id].add(s)
    effect_herbs = defaultdict(set)
    for e in edges:
        if e['TYPE']=='has_effect' and e['source_id'] in graph_herbs:
            effect_herbs[e['target_id']].add(graph_herbs[e['source_id']])
    counts = np.zeros((len(symptoms),len(herbs)),np.float32)
    idf = np.zeros_like(counts)
    for e in edges:
        if e['TYPE']!='treated_by' or e['source_id'] not in reverse_sym:
            continue
        hh = effect_herbs[e['target_id']]
        if not hh:
            continue
        contribution = 1/np.sqrt(len(hh))
        for s in reverse_sym[e['source_id']]:
            for h in hh:
                counts[s,h] += 1
                idf[s,h] += contribution
    binary,_ = load_kg_prior(folder/'kg_edges_direct.csv',symptoms,herbs)
    if not np.array_equal(counts>0,binary>0):
        raise ValueError('path extraction must match direct edge file')
    return counts,idf


def row_normalize(a):
    return (a/np.maximum(a.max(1,keepdims=True),1e-6)).astype(np.float32)


def item_reliability(kg, features, labels, refs, n_sym, n_item):
    # Per-item reliability estimated from visible training interactions only.
    x = matrix(features,refs,n_sym).numpy()
    y = np.zeros((len(refs),n_item),np.float32)
    for i,u in enumerate(refs):
        y[i,list(labels[u])] = 1
    active = (x@kg>0).astype(np.float32)
    count = active.sum(0)
    positive = (active*y).sum(0)
    prevalence = (y.sum(0)+5)/(len(refs)+10)
    observed = (positive+20*prevalence)/(count+20)
    lift = np.clip(observed/np.maximum(prevalence,1e-5),.25,3)
    shrink = count/(count+200)
    return (1+shrink*(lift-1)).astype(np.float32)


def variants(features,labels,refs,syms,herbs,counts,idf):
    binary=(counts>0).astype(np.float32)
    log_paths=row_normalize(np.log1p(counts))
    idf_paths=row_normalize(idf)
    reliability=item_reliability(binary,features,labels,refs,len(syms),len(herbs))
    # Propagate a symptom's KG herbs to herbs co-prescribed with them.
    # This is estimated only from visible training labels for each split.
    cooc=np.zeros((len(herbs),len(herbs)),np.float32)
    freq=np.zeros(len(herbs),np.float32)
    for uid in refs:
        items=np.array(sorted(labels[uid]),dtype=np.int32)
        freq[items]+=1
        cooc[np.ix_(items,items)]+=1
    np.fill_diagonal(cooc,0)
    prior=(freq+1)/(len(refs)+2)
    conditional=cooc/(freq[:,None]+20)
    residual=np.maximum(conditional-prior[None,:],0)
    lift=np.maximum(conditional/np.maximum(prior[None,:],1e-4)-1,0)
    lift=np.minimum(lift,5)
    degree=np.maximum(binary.sum(1,keepdims=True),1)
    propagated_resid=row_normalize((binary@residual)/degree)
    propagated_lift=row_normalize((binary@lift)/degree)
    return {
        'binary':binary,
        'log_paths':log_paths,
        'idf_paths':idf_paths,
        'item_reliability':row_normalize(binary*reliability[None,:]),
        'idf_reliability':row_normalize(idf_paths*reliability[None,:]),
        'cooc_residual':propagated_resid,
        'cooc_mix':row_normalize(.5*binary+.5*propagated_resid),
        'cooc_lift':propagated_lift,
    }


def baseline_val(seed,features,labels,herbs,syms,refs,ids):
    direct_art=np.load(ROOT/f'result_wide_deep_val{seed}'/'val_scores.npz')
    assert direct_art['user_ids'].tolist()==ids
    direct=direct_art['scores']
    sv=load_name_vectors(ROOT/'features'/'symptom_bge.npz',syms,'symptom_ids','symptom_names')
    hv=load_name_vectors(ROOT/'features'/'herb_bge.npz',herbs,'item_ids','herb_names')
    path=ROOT/('result_v2_bce' if seed==2026 else f'result_v2_val_s{seed}')/'val_model.pt'
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=HerbRecommenderV2(sv,hv,ck['dim'])
    model.load_state_dict(ck['state_dict'])
    old=score_all(model,pad_symptoms(features,ids,'cpu'),256).numpy()
    combo=Counter(tuple(sorted(features[u])) for u in refs)
    unseen=np.array([combo[tuple(sorted(features[u]))]==0 for u in ids])
    base=direct.copy()
    base[unseen]=.5*(direct[unseen]+old[unseen])
    return base,unseen


def test_ratio(features,labels,test,syms,ids):
    from sklearn.linear_model import LogisticRegression  # 懒加载：仅验证路径需要
    xtr=matrix(features,sorted(labels),len(syms)).numpy()
    xte=matrix(features,sorted(test),len(syms)).numpy()
    z=np.concatenate([np.zeros(len(xtr)),np.ones(len(xte))])
    model=LogisticRegression(C=.1,max_iter=200).fit(np.vstack([xtr,xte]),z)
    xv=matrix(features,ids,len(syms)).numpy()
    p=model.predict_proba(xv)[:,1]
    weight=np.clip(p/(1-p)*len(xtr)/len(xte),.25,4)
    return weight/weight.mean()


def evaluate(seed,features,labels,test,herbs,syms,counts,idf):
    refs,ids=split_train(labels,.1,seed)
    base,unseen=baseline_val(seed,features,labels,herbs,syms,refs,ids)
    pop=pop_log_from_labels(labels,refs,len(herbs))
    truth=np.zeros((len(ids),len(herbs)),bool)
    sizes=np.array([len(labels[u]) for u in ids])
    for i,u in enumerate(ids):truth[i,list(labels[u])]=True
    weights=test_ratio(features,labels,test,syms,ids)

    def score(logits):
        rows=top5(logits,-.1,pop)
        f=2*truth[np.arange(len(ids))[:,None],rows].sum(1)/(5+sizes)
        return round(float(f.mean()),6),round(float(np.average(f,weights=weights)),6),round(float(f[unseen].mean()),6)

    results=[]
    for name,prior in variants(features,labels,refs,syms,herbs,counts,idf).items():
        kg=score_kg_users(features,ids,prior)
        for beta in [0,.05,.1,.15,.2,.3,.4]:
            f,w,u=score(base+beta*kg)
            results.append({'variant':name,'beta':beta,'f1':f,'test_weighted':w,'unseen':u})
    return {'seed':seed,'baseline':score(base),'results':results,
            'n_val':len(ids),'n_unseen':int(unseen.sum())}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=ROOT/'kg'/'kg_optimized.json')
    args=ap.parse_args()
    torch.set_num_threads(4)
    features,labels,test,herbs,syms=load_data(ROOT/'data')
    counts,idf=path_matrices(syms,herbs)
    print('paths max',float(counts.max()),'mean on edges',float(counts[counts>0].mean()),flush=True)
    splits=[evaluate(s,features,labels,test,herbs,syms,counts,idf) for s in (2026,2049)]
    output={'splits':splits,'online_reference':{'beta_0':.18665514782910822,'binary_beta_0.1':.18757442530103127}}
    args.output.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    for split in splits:
        print('seed',split['seed'],'baseline',split['baseline'])
        for name in ['binary','log_paths','idf_paths','item_reliability','idf_reliability']:
            rows=[r for r in split['results'] if r['variant']==name]
            print(name,'beta=.1',next(r for r in rows if r['beta']==.1),
                  'best_w',max(rows,key=lambda r:r['test_weighted']),flush=True)
    print(args.output,flush=True)


if __name__=='__main__':
    main()
