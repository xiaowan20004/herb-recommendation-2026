"""Optional knowledge-graph prior features.

The loader is intentionally permissive: it scans CSV/TSV/JSON/JSONL rows and
adds an edge whenever one cell exactly matches a known symptom name and another
cell exactly matches a known herb name after Unicode normalization.  This keeps
the competition pipeline reproducible while allowing different public TCM KG
exports to be tried without changing model code.
"""
import csv
import json
import re
import unicodedata
from pathlib import Path

import numpy as np


TEXT_EXTENSIONS = {'.csv', '.tsv', '.txt', '.json', '.jsonl', '.ndjson'}


def normalize_name(value):
    value = unicodedata.normalize('NFKC', str(value))
    value = re.sub(r'\s+', '', value)
    value = value.strip(' "\'`[]()（）{}<>《》,，;；:：')
    return value


def _iter_files(path):
    path = Path(path)
    if path.is_dir():
        for child in sorted(path.rglob('*')):
            if child.is_file() and child.suffix.lower() in TEXT_EXTENSIONS:
                yield child
    elif path.is_file():
        yield path
    else:
        raise FileNotFoundError(path)


def _flatten_json(value):
    if isinstance(value, dict):
        cells = []
        for item in value.values():
            cells.extend(_flatten_json(item))
        return cells
    if isinstance(value, (list, tuple)):
        cells = []
        for item in value:
            cells.extend(_flatten_json(item))
        return cells
    if value is None:
        return []
    return [str(value)]


def _read_rows(path):
    suffix = path.suffix.lower()
    if suffix in {'.jsonl', '.ndjson'}:
        with path.open(encoding='utf-8-sig') as stream:
            for line in stream:
                line = line.strip()
                if line:
                    yield _flatten_json(json.loads(line))
        return

    if suffix == '.json':
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        rows = data if isinstance(data, list) else [data]
        for row in rows:
            yield _flatten_json(row)
        return

    delimiter = '\t' if suffix == '.tsv' else ','
    with path.open(encoding='utf-8-sig', newline='') as stream:
        sample = stream.read(4096)
        stream.seek(0)
        if suffix == '.txt':
            delimiter = '\t' if sample.count('\t') >= sample.count(',') else ','
        reader = csv.reader(stream, delimiter=delimiter)
        header = next(reader, None)
        if header is None:
            return
        for row in reader:
            yield row


def load_kg_prior(path, symptom_names, herb_names):
    """Return (prior, metadata) where prior has shape [num_symptoms, num_herbs]."""
    if path is None:
        return np.zeros((len(symptom_names), len(herb_names)), dtype=np.float32), {
            'enabled': False,
            'reason': 'no kg path provided',
            'matched_edges': 0,
            'files': [],
        }

    symptom_map = {normalize_name(name): idx for idx, name in enumerate(symptom_names)}
    herb_map = {normalize_name(name): idx for idx, name in enumerate(herb_names)}
    symptom_map = {key: value for key, value in symptom_map.items() if key}
    herb_map = {key: value for key, value in herb_map.items() if key}

    prior = np.zeros((len(symptom_names), len(herb_names)), dtype=np.float32)
    files = []
    row_count = 0
    matched_edges = 0
    for file_path in _iter_files(path):
        files.append(str(file_path))
        for cells in _read_rows(file_path):
            row_count += 1
            normalized = [normalize_name(cell) for cell in cells if str(cell).strip()]
            symptom_ids = sorted({symptom_map[cell] for cell in normalized if cell in symptom_map})
            herb_ids = sorted({herb_map[cell] for cell in normalized if cell in herb_map})
            for symptom_id in symptom_ids:
                for herb_id in herb_ids:
                    prior[symptom_id, herb_id] += 1.0
                    matched_edges += 1

    if matched_edges:
        prior = np.log1p(prior)
        row_norm = np.maximum(prior.max(axis=1, keepdims=True), 1e-6)
        prior = prior / row_norm

    return prior.astype(np.float32, copy=False), {
        'enabled': bool(matched_edges),
        'matched_edges': int(matched_edges),
        'rows_scanned': int(row_count),
        'files': files,
    }


def score_kg_users(features, user_ids, kg_prior):
    if kg_prior.size == 0:
        raise ValueError('kg_prior must be a non-empty matrix')
    scores = []
    for uid in user_ids:
        symptom_ids = list(features[uid])
        if symptom_ids:
            scores.append(kg_prior[symptom_ids].mean(axis=0))
        else:
            scores.append(np.zeros(kg_prior.shape[1], dtype=np.float32))
    return np.vstack(scores).astype(np.float32, copy=False)
