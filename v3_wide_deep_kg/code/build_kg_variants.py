"""Build a small, controlled set of KG-assisted platform probes.

All candidates start from the identical submitted wide/deep + v2 logits.
They vary one KG scoring rule at a time; no test labels are used.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

# 本地整理后 kg/ 包在项目根目录；云端平铺布局下 kg/ 与脚本同目录、无需处理。
try:
    import kg.kg_lexicon  # noqa: F401
except ImportError:
    _root = Path(__file__).resolve().parent
    for _c in (_root.parent, _root.parent.parent):
        if (_c / 'kg' / 'kg_lexicon.py').exists():
            sys.path.insert(0, str(_c))
            break

from data import load_data, load_name_vectors, pad_symptoms, write_submission
from kg_features import load_kg_prior, score_kg_users
from kg_optimize import path_matrices, variants
from model_v2 import HerbRecommenderV2
from train import pop_log_from_labels, score_all, top5

ROOT=Path(__file__).resolve().parent
# 本地整理后脚本位于 v3_wide_deep_kg/code/，数据与产物在项目根目录及版本子目录下，逐级向上查找。
if not (ROOT / 'data').exists():
    for _candidate in (ROOT.parent, ROOT.parent.parent):
        if (_candidate / 'data').exists():
            ROOT = _candidate
            break
WD_FINAL = ROOT / 'v3_wide_deep_kg' / 'results' / 'result_wide_deep_final'
V2_FINAL = ROOT / 'v2_twotower' / 'results' / 'result_final_v2'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output-dir',type=Path,default=ROOT/'v3_wide_deep_kg'/'results'/'result_kg_dose_r4')
    args=ap.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'output directory is not empty: {args.output_dir}')
    torch.set_num_threads(4)
    features,labels,test,herbs,syms=load_data(ROOT/'data')
    ids=sorted(test)
    direct_art=np.load(WD_FINAL/'test_scores.npz')
    assert direct_art['user_ids'].tolist()==ids
    direct=direct_art['scores']
    sv=load_name_vectors(ROOT/'features'/'symptom_bge.npz',syms,'symptom_ids','symptom_names')
    hv=load_name_vectors(ROOT/'features'/'herb_bge.npz',herbs,'item_ids','herb_names')
    ck=torch.load(V2_FINAL/'model.pt',map_location='cpu',weights_only=True)
    model=HerbRecommenderV2(sv,hv,ck['dim'])
    model.load_state_dict(ck['state_dict'])
    old=score_all(model,pad_symptoms(features,ids,'cpu'),256).numpy()
    combo=Counter(tuple(sorted(features[u])) for u in labels)
    unseen=np.array([combo[tuple(sorted(features[u]))]==0 for u in ids])
    base=direct.copy()
    base[unseen]=.5*(direct[unseen]+old[unseen])
    counts,idf=path_matrices(syms,herbs)
    kg=variants(features,labels,sorted(labels),syms,herbs,counts,idf)
    kg['merged'],meta_m=load_kg_prior(ROOT/'kg'/'kg_edges.csv',syms,herbs)
    assert meta_m['enabled']
    pop=pop_log_from_labels(labels,sorted(labels),len(herbs))
    prior_winner=score_kg_users(features,ids,kg['binary'])
    # 质量匹配：以线上最优 binary beta=0.5 的平均注入强度为基准，给其他先验形式定 beta。
    mass_winner=.5*prior_winner.mean()
    prior_merged=score_kg_users(features,ids,kg['merged'])
    beta_merged=float(mass_winner/max(prior_merged.mean(),1e-9))
    prior_idf=score_kg_users(features,ids,kg['idf_paths'])
    beta_idf=float(mass_winner/max(prior_idf.mean(),1e-9))
    print(f'mass-match: merged beta={beta_merged:.4f}, idf_paths beta={beta_idf:.4f}',flush=True)
    winner_rows=top5(base+.5*prior_winner,-.1,pop)
    single=np.array([len(features[u])==1 for u in ids])
    recipes=[
        ('merged_mass_match','merged',beta_merged,np.ones(len(ids),bool)),
        ('idf_paths_mass_match','idf_paths',beta_idf,np.ones(len(ids),bool)),
    ]
    args.output_dir.mkdir(parents=True)
    report={'online_winner_score':.1885383496000173,
            'online_winner_recipe':'binary beta=0.5 all records (binary_b05_all, 2026-12-07)',
            'test_rows':len(ids),'recipes':[]}
    for title,name,beta,mask in recipes:
        prior=score_kg_users(features,ids,kg[name])
        scores=base+beta*prior*mask[:,None]
        rows=top5(scores,-.1,pop)
        directory=args.output_dir/title
        directory.mkdir()
        output=directory/'submission.csv'
        write_submission(output,{u:r.tolist() for u,r in zip(ids,rows)})
        with output.open(encoding='utf-8-sig',newline='') as stream:
            data=list(csv.DictReader(stream))
        assert [int(r['user_id']) for r in data]==ids
        assert all(len(set(json.loads(r['item_ids'])))==5 and
                   all(0<=h<len(herbs) for h in json.loads(r['item_ids']))
                   for r in data)
        report['recipes'].append({
            'name':title,'kg_variant':name,'beta':beta,'scope':'single' if title.endswith('single') else 'all',
            'affected_rows':int(mask.sum()),
            'changed_from_online_winner':int(np.any(rows!=winner_rows,axis=1).sum()),
            'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
            'file':str(output.resolve()),
        })
    (args.output_dir/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),
                                               encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
