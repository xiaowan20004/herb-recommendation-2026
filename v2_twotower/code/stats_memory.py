"""Statistical memory scorers for herb recommendation.

The competition split contains many repeated symptom sets.  This module turns
that signal into a reusable score channel: exact symptom-combo counts,
single-symptom counts, optional symptom-pair counts, and global herb popularity.
It is deliberately simple and deterministic so it can be fused with the neural
two-tower model without adding heavy dependencies.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np


class StatisticalMemoryScorer:
    def __init__(
        self,
        num_items,
        combo_weight=4.0,
        symptom_weight=0.5,
        pair_weight=0.0,
        popularity_weight=0.1,
        combo_shrink=0.0,
    ):
        self.num_items = int(num_items)
        self.combo_weight = float(combo_weight)
        self.symptom_weight = float(symptom_weight)
        self.pair_weight = float(pair_weight)
        self.popularity_weight = float(popularity_weight)
        self.combo_shrink = float(combo_shrink)
        self.global_counts = np.zeros(self.num_items, dtype=np.float32)
        self.combo_counts = defaultdict(self._zeros)
        self.symptom_counts = defaultdict(self._zeros)
        self.pair_counts = defaultdict(self._zeros)

    def _zeros(self):
        return np.zeros(self.num_items, dtype=np.float32)

    def fit(self, features, labels, user_ids):
        self.global_counts = np.zeros(self.num_items, dtype=np.float32)
        self.combo_counts = defaultdict(self._zeros)
        self.symptom_counts = defaultdict(self._zeros)
        self.pair_counts = defaultdict(self._zeros)
        for uid in user_ids:
            symptoms = tuple(features[uid])
            items = sorted(labels[uid])
            self.global_counts[items] += 1.0
            self.combo_counts[symptoms][items] += 1.0
            for symptom in symptoms:
                self.symptom_counts[int(symptom)][items] += 1.0
            if self.pair_weight:
                for pair in combinations(sorted(symptoms), 2):
                    self.pair_counts[pair][items] += 1.0
        return self

    def score_user(self, symptoms):
        symptoms = tuple(symptoms)
        scores = self.popularity_weight * np.log1p(self.global_counts)

        combo = self.combo_counts.get(symptoms)
        if combo is not None:
            weight = self.combo_weight
            if self.combo_shrink > 0:
                total = float(combo.sum())
                weight *= total / (total + self.combo_shrink)
            scores = scores + weight * np.log1p(combo)

        if self.symptom_weight:
            symptom_sum = np.zeros(self.num_items, dtype=np.float32)
            for symptom in symptoms:
                counts = self.symptom_counts.get(int(symptom))
                if counts is not None:
                    symptom_sum += counts
            scores = scores + self.symptom_weight * np.log1p(symptom_sum)

        if self.pair_weight and len(symptoms) >= 2:
            pair_sum = np.zeros(self.num_items, dtype=np.float32)
            for pair in combinations(sorted(symptoms), 2):
                counts = self.pair_counts.get(pair)
                if counts is not None:
                    pair_sum += counts
            scores = scores + self.pair_weight * np.log1p(pair_sum)

        return scores.astype(np.float32, copy=False)

    def score_users(self, features, user_ids):
        return np.vstack([self.score_user(features[uid]) for uid in user_ids])

    def config(self):
        return {
            'combo_weight': self.combo_weight,
            'symptom_weight': self.symptom_weight,
            'pair_weight': self.pair_weight,
            'popularity_weight': self.popularity_weight,
            'combo_shrink': self.combo_shrink,
        }


def zscore_rows(scores):
    scores = np.asarray(scores, dtype=np.float32)
    mean = scores.mean(axis=1, keepdims=True)
    std = np.maximum(scores.std(axis=1, keepdims=True), 1e-6)
    return (scores - mean) / std


def topk(scores, k=5):
    return np.argsort(-scores, axis=1, kind='stable')[:, :k]


def default_stat_grid():
    return [
        {'combo_weight': 4.0, 'symptom_weight': 0.5, 'pair_weight': 0.0, 'popularity_weight': 0.1},
        {'combo_weight': 8.0, 'symptom_weight': 1.0, 'pair_weight': 0.0, 'popularity_weight': 0.1},
        {'combo_weight': 8.0, 'symptom_weight': 0.5, 'pair_weight': 0.0, 'popularity_weight': 0.1},
        {'combo_weight': 2.0, 'symptom_weight': 0.25, 'pair_weight': 0.0, 'popularity_weight': 0.1},
        {'combo_weight': 4.0, 'symptom_weight': 0.25, 'pair_weight': 0.0, 'popularity_weight': 0.1},
        {'combo_weight': 4.0, 'symptom_weight': 1.0, 'pair_weight': 0.0, 'popularity_weight': 0.1},
        {'combo_weight': 4.0, 'symptom_weight': 0.5, 'pair_weight': 0.2, 'popularity_weight': 0.1},
        {'combo_weight': 8.0, 'symptom_weight': 0.5, 'pair_weight': 0.2, 'popularity_weight': 0.1},
        {'combo_weight': 1.0, 'symptom_weight': 0.5, 'pair_weight': 0.0, 'popularity_weight': 0.25},
    ]
