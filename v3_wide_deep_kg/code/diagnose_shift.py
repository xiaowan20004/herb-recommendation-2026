"""Describe train/test feature shift without using hidden test labels."""
from collections import Counter
import numpy as np
from data import load_data, split_train


def stats(features, refs, queries):
    combo = Counter(tuple(sorted(features[u])) for u in refs)
    sym = Counter(s for u in refs for s in features[u])
    lengths = [len(features[u]) for u in queries]
    counts = [combo[tuple(sorted(features[u]))] for u in queries]
    return {
        'n': len(queries), 'mean_symptoms': round(float(np.mean(lengths)), 3),
        'single_symptom': round(float(np.mean(np.array(lengths) == 1)), 4),
        'combo_seen': round(float(np.mean(np.array(counts) > 0)), 4),
        'combo_median_count': float(np.median(counts)),
        'combo_ge_5': round(float(np.mean(np.array(counts) >= 5)), 4),
        'symptom_oov': sum(s not in sym for u in queries for s in features[u]),
    }


if __name__ == '__main__':
    features, labels, test, herbs, symptoms = load_data('data')
    tr, va = split_train(labels, .1, 2026)
    print('random val:', stats(features, tr, va))
    print('test vs full train:', stats(features, sorted(labels), sorted(test)))
    print('train vs test IDs:', (min(labels), max(labels)), (min(test), max(test)))
    a = Counter(s for u in labels for s in features[u])
    b = Counter(s for u in test for s in features[u])
    p = np.array([a[i] for i in range(len(symptoms))], dtype=float); p /= p.sum()
    q = np.array([b[i] for i in range(len(symptoms))], dtype=float); q /= q.sum()
    print('symptom total variation:', round(float(np.abs(p-q).sum()/2), 4))
    print('largest symptom shifts:', sorted(((symptoms[i], round(float(q[i]-p[i]),4)) for i in range(len(symptoms))), key=lambda x: abs(x[1]), reverse=True)[:15])
    ids = sorted(labels)
    tail = ids[-2701:]
    print('tail val:', stats(features, ids[:-2701], tail))
    print('test vs early train:', stats(features, ids[:-2701], sorted(test)))
    for name, query in [('head', ids[:2701]), ('tail', tail), ('test', sorted(test))]:
        freq = Counter(s for u in query for s in features[u]); arr = np.array([freq[i] for i in range(len(symptoms))], float); arr /= arr.sum()
        print(name, 'TV from test:', round(float(np.abs(arr-q).sum()/2), 4))
