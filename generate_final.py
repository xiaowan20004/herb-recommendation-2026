from pathlib import Path
import csv, json, hashlib
import numpy as np

root = Path(__file__).resolve().parent
with np.load(root / 'v8_hypergraph/cloud_full30/gate30.npz') as g:
    ids, mask, base, kg, pop, rows = [g[k] for k in ('ids', 'mask', 'base', 'kg', 'pop', 'ref')]
def mean_scores(paths):
    return (np.load(root / paths[0])['scores'] + np.load(root / paths[1])['scores']) / 2
graph = mean_scores([f'v8_hypergraph/evaluation/graph_{s}.npz' for s in (2026, 2049)])
plain = mean_scores([f'v8_hypergraph/evaluation/plain_{s}.npz' for s in (2026, 2049)])
tf = mean_scores([f'v5_transformer/results/result_transformer_final{s}/test_scores.npz' for s in (2026, 2049)])
m = (graph[mask] + plain[mask] + tf[mask]) / 3
scores = base + 0.70 * (m + 0.5 * kg - base)
rows = rows.copy()
rows[mask] = np.argsort(-(scores + 0.01 * pop[None, :]), axis=1, kind='stable')[:, :5]
out = root / 'output/submission.csv'
out.parent.mkdir(exist_ok=True)
with out.open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['user_id', 'item_ids'])
    for uid, row in zip(ids, rows):
        assert len(set(row)) == 5
        writer.writerow([uid, json.dumps([int(x) for x in row], separators=(',', ':'))])
expected = root / 'v10_unseen_transformer/results_ext/three_w70_taum001.csv'
hash_file = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
print('生成文件:', out)
print('SHA256:', hash_file(out))
print('与原最高分文件完全一致:', hash_file(out) == hash_file(expected))
assert out.read_bytes() == expected.read_bytes(), '与原始提交不同，请检查依赖和分数文件'
