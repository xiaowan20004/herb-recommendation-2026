"""Direct multi-label symptom-to-herb model (wide symptom effects + nonlinear set mixer).

The wide branch learns a separate herb response for each symptom. The deep
branch mixes the symptom indicator vector and frozen BGE symptom-name features.
Unlike the earlier two-tower models, all 805 herb logits are predicted jointly.
"""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import load_data, load_name_vectors, split_train, write_submission
from kg_features import load_kg_prior
from metrics import f1_at_5
from train import pop_log_from_labels, top5

ROOT = Path(__file__).resolve().parent


def matrix(features, ids, n_sym):
    x = np.zeros((len(ids), n_sym), np.float32)
    for i, uid in enumerate(ids):
        x[i, features[uid]] = 1.
    return torch.from_numpy(x)


def target_matrix(labels, ids, n_items):
    y = np.zeros((len(ids), n_items), np.float32)
    for i, uid in enumerate(ids):
        y[i, list(labels[uid])] = 1.
    return torch.from_numpy(y)


class WideDeepHerb(nn.Module):
    def __init__(self, symptom_names, n_items, hidden=256, dropout=.15,
                 kg_prior=None):
        super().__init__()
        n_sym = symptom_names.shape[0]
        self.register_buffer('name_vectors', F.normalize(symptom_names, dim=1))
        self.wide = nn.Linear(n_sym, n_items)
        self.deep = nn.Sequential(
            nn.Linear(n_sym + symptom_names.shape[1] + 1, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_items),
        )
        nn.init.zeros_(self.wide.weight)
        nn.init.zeros_(self.wide.bias)
        nn.init.normal_(self.deep[-1].weight, std=.005)
        nn.init.zeros_(self.deep[-1].bias)
        if kg_prior is not None:
            self.register_buffer('kg_prior', kg_prior)
            self.kg_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        length = x.sum(1, keepdim=True).clamp_min(1)
        pooled = x @ self.name_vectors / length
        logits = self.wide(x / length.sqrt()) + self.deep(
            torch.cat([x, pooled, torch.log(length)], dim=1))
        if hasattr(self, 'kg_prior'):
            logits = logits + self.kg_scale * (x @ self.kg_prior / length)
        return logits


@torch.inference_mode()
def predict(model, x, batch_size):
    model.eval()
    return np.vstack([model(x[i:i+batch_size]).cpu().numpy()
                      for i in range(0, len(x), batch_size)])


def train_model(x, y, names, n_items, epochs, seed, args, evaluate=None,
                kg_prior=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = WideDeepHerb(names, n_items, args.hidden, args.dropout, kg_prior)
    freq = y.mean(0).clamp(1e-4, 1-1e-4)
    with torch.no_grad():
        model.wide.bias.copy_(torch.logit(freq))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=args.lr*.05)
    rng = np.random.default_rng(seed)
    best = {'f1': -1., 'epoch': epochs, 'tau': 0.}
    best_state = None
    history = []
    for ep in range(1, epochs+1):
        model.train()
        order = rng.permutation(len(x))
        total = 0.
        for start in range(0, len(order), args.batch_size):
            ix = torch.as_tensor(order[start:start+args.batch_size])
            logits = model(x[ix])
            loss = F.binary_cross_entropy_with_logits(logits, y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(ix)
        sched.step()
        log = {'epoch': ep, 'loss': round(total / len(x), 6)}
        if kg_prior is not None:
            log['kg_scale'] = round(float(model.kg_scale.detach()), 5)
        if evaluate and (ep % 5 == 0 or ep == epochs):
            score, tau = evaluate(model)
            log['f1'] = round(score, 6)
            log['tau'] = tau
            if score > best['f1']:
                best = {'f1': score, 'epoch': ep, 'tau': tau}
                best_state = {k: v.detach().clone() for k,v in model.state_dict().items()}
        history.append(log)
        if ep % 5 == 0 or ep == 1:
            print(json.dumps(log), flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, default=ROOT/'data')
    ap.add_argument('--features-dir', type=Path, default=ROOT/'features')
    ap.add_argument('--output-dir', type=Path, default=ROOT/'result_wide_deep_2026')
    ap.add_argument('--epochs', type=int, default=70)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--dropout', type=float, default=.15)
    ap.add_argument('--lr', type=float, default=.001)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--skip-final', action='store_true')
    ap.add_argument('--final-only', action='store_true')
    ap.add_argument('--selected-epochs', type=int, default=60)
    ap.add_argument('--selected-tau', type=float, default=-.125)
    ap.add_argument('--kg-path', type=Path, default=None,
                    help='optional aligned external KG edge CSV')
    args = ap.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'输出目录非空: {args.output_dir}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    names = load_name_vectors(args.features_dir/'symptom_bge.npz', symptoms,
                              'symptom_ids', 'symptom_names')
    kg_prior = None
    kg_meta = None
    if args.kg_path is not None:
        kg_array, kg_meta = load_kg_prior(args.kg_path, symptoms, herbs)
        if not kg_meta['enabled']:
            raise ValueError('KG has no aligned symptom-herb edges')
        kg_prior = torch.from_numpy(kg_array)
        print('KG matched edges:', kg_meta['matched_edges'], flush=True)
    history = []
    if args.final_only:
        best = {'epoch': args.selected_epochs, 'tau': args.selected_tau, 'f1': None}
    else:
        tr, va = split_train(labels, .1, args.seed)
        xtr, ytr = matrix(features, tr, len(symptoms)), target_matrix(labels, tr, len(herbs))
        xva = matrix(features, va, len(symptoms))
        pop = pop_log_from_labels(labels, tr, len(herbs))
        tau_grid = np.round(np.arange(-.3, .301, .05), 3)

        def evaluate(model):
            scores = predict(model, xva, args.batch_size)
            results = []
            for tau in tau_grid:
                rows = top5(scores, tau, pop)
                f1 = f1_at_5({u: r.tolist() for u,r in zip(va, rows)},
                             {u: labels[u] for u in va})
                results.append((f1, float(tau)))
            return max(results)

        val_model, history, best = train_model(xtr, ytr, names, len(herbs),
                                                args.epochs, args.seed, args, evaluate,
                                                kg_prior=kg_prior)
        scores = predict(val_model, xva, args.batch_size)
        np.savez_compressed(args.output_dir/'val_scores.npz',
                            user_ids=np.array(va), scores=scores)
        torch.save({'state_dict': val_model.state_dict(), 'hidden': args.hidden,
                    'dropout': args.dropout, 'best': best, 'kg':kg_meta},
                   args.output_dir/'val_model.pt')
        print('验证最优:', best, flush=True)
    if not args.skip_final:
        all_ids = sorted(labels)
        xt, yt = matrix(features, all_ids, len(symptoms)), target_matrix(labels, all_ids, len(herbs))
        final, final_history, _ = train_model(xt, yt, names, len(herbs),
                                              best['epoch'], args.seed, args,
                                              kg_prior=kg_prior)
        xte = matrix(features, sorted(test), len(symptoms))
        test_scores = predict(final, xte, args.batch_size)
        final_pop = pop_log_from_labels(labels, all_ids, len(herbs))
        rows = top5(test_scores, best['tau'], final_pop)
        write_submission(args.output_dir/'submission.csv',
                         {u: r.tolist() for u,r in zip(sorted(test), rows)})
        torch.save({'state_dict': final.state_dict(), 'hidden': args.hidden,
                    'dropout': args.dropout, 'best': best, 'kg':kg_meta},
                   args.output_dir/'model.pt')
        np.savez_compressed(args.output_dir/'test_scores.npz',
                            user_ids=np.array(sorted(test)), scores=test_scores)
    (args.output_dir/'history.json').write_text(
        json.dumps({'args': {k:str(v) for k,v in vars(args).items()},
                    'best': best, 'history': history, 'kg':kg_meta},
                   indent=2), encoding='utf-8')
    print('完成:', args.output_dir, flush=True)


if __name__ == '__main__':
    main()
