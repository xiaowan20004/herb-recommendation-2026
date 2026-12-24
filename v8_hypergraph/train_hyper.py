"""V8: nonlinear prescription hyperedges + KG messages. No external cases."""
import argparse
import os
import sys
from pathlib import Path
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data import load_data, load_name_vectors, split_train, write_submission, make_labels
from kg_features import load_kg_prior


def normalize(a):
    return (a / a.sum(1, keepdim=True).clamp_min(1)).to_sparse().coalesce()


class PrescriptionNet(nn.Module):
    def __init__(self, x, y, names, kg, graph=True, dim=80):
        super().__init__()
        self.ns = x.shape[1]
        self.graph = graph
        self.register_buffer("names", F.normalize(names))
        prior = y.mean(0).clamp(.0001, .999)
        self.bias = nn.Parameter(torch.logit(prior))
        self.wide = nn.Linear(self.ns, y.shape[1], bias=False)
        nn.init.zeros_(self.wide.weight)
        self.ids = nn.Parameter(.1*torch.randn(len(names), dim))
        self.text = nn.Linear(names.shape[1], dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        if graph:
            # Only training rows form hyperedges. Keep symptom and herb roles separate.
            for key, a in (("sx",x), ("hy",y), ("xs",x.T), ("yh",y.T)):
                self.register_buffer(key, normalize(a), persistent=False)
            adj = torch.zeros(len(names), len(names))
            adj[:self.ns, self.ns:] = kg
            adj[self.ns:, :self.ns] = kg.T
            self.register_buffer("links", normalize(adj), persistent=False)
            self.edge = nn.Sequential(nn.Linear(2*dim, dim), nn.LayerNorm(dim), nn.GELU(),
                                      nn.Dropout(.2), nn.Linear(dim, dim))
            self.fuse = nn.Linear(2*dim, dim)
        self.query = nn.Sequential(nn.Linear(dim+1, 160), nn.LayerNorm(160),
                                   nn.GELU(), nn.Dropout(.2), nn.Linear(160, dim))
        self.labels = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        z = self.norm(self.ids+self.text(self.names))
        if self.graph:
            s, h = z[:self.ns], z[self.ns:]
            e = self.edge(torch.cat([self.sx @ s, self.hy @ h], 1))
            msg = torch.cat([self.xs @ e, self.yh @ e])
            z = F.layer_norm(z+self.fuse(torch.cat([msg, self.links @ z], 1)), (z.size(1),))
        n = x.sum(1, keepdim=True).clamp_min(1)
        q = self.query(torch.cat([x @ z[:self.ns]/n, n.log()], 1))
        h = self.labels(z[self.ns:])
        return self.bias + self.wide(x/n.sqrt()) + q @ h.T / h.shape[1]**.5


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if args.epochs < 1 or args.batch < 1:
        raise ValueError("epochs and batch must be positive")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    f, y, test, herbs, symptoms = load_data(ROOT/"data")
    tr, ids = (sorted(y), sorted(test)) if args.final else split_train(y,.1,args.seed)
    assert set(tr).isdisjoint(ids)
    sv = load_name_vectors(ROOT/"features/symptom_bge.npz", symptoms, "symptom_ids","symptom_names")
    hv = load_name_vectors(ROOT/"features/herb_bge.npz", herbs, "item_ids","herb_names")
    kg = torch.tensor(load_kg_prior(ROOT/"kg/kg_edges_direct.csv", symptoms, herbs)[0]>0).float()
    assert kg.sum().item() == 3278
    x = make_labels(tr,f,len(symptoms),"cpu")
    target = make_labels(tr,y,len(herbs),"cpu")
    q = make_labels(ids,f,len(symptoms),"cpu")
    prior = .5*(q @ kg)/q.sum(1,keepdim=True)+.1*target.sum(0).log1p()
    if not args.final:
        truth = make_labels(ids,y,len(herbs),"cpu")
        single = q.sum(1)==1
    model = PrescriptionNet(x,target,torch.cat([sv,hv]),kg,not args.no_graph).to(args.device)
    x, target, q = (a.to(args.device) for a in (x,target,q))
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    best = -1.
    for epoch in range(1,args.epochs+1):
        model.train()
        for ix in torch.randperm(len(x),device=x.device).split(args.batch):
            opt.zero_grad(set_to_none=True)
            pred = model(x[ix])
            t = target[ix]
            loss = F.binary_cross_entropy_with_logits(pred,t,reduction="none").mean(1)
            # For fixed K=5, each hit earns 2/(5+number of positives).
            loss = (loss * (11.5/(5+t.sum(1)))).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        if args.final and epoch < args.epochs:
            print(epoch, "loss", loss.item(), flush=True)
            continue
        model.eval()
        with torch.no_grad():
            raw = model(q).cpu()
        if not torch.isfinite(raw).all():
            raise FloatingPointError("non-finite logits")
        rows = torch.argsort(raw+prior,dim=1,descending=True,stable=True)[:,:5]
        if not args.final:
            metric = 2*truth.gather(1,rows).sum(1)/(5+truth.sum(1))
            score = metric.mean().item()
            print(epoch, "F1",score,"single",metric[single].mean().item(),
                  "multi",metric[~single].mean().item(),flush=True)
            if score <= best:
                continue
            best = score
        torch.save(dict(epoch=epoch,seed=args.seed,graph=not args.no_graph,
                        state_dict=model.state_dict()),out/"model.pt")
        np.savez_compressed(out/"scores.npz",user_ids=ids,scores=raw.numpy(),
                            epoch=epoch,seed=args.seed,graph=not args.no_graph,final=args.final)
        if args.final:
            write_submission(out/"submission.csv",dict(zip(ids,rows.tolist())))
    if not args.final:
        print("best epoch",int(np.load(out/"scores.npz")["epoch"]),"F1",best)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--epochs",type=int,default=55)
    p.add_argument("--batch",type=int,default=512)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--no-graph",action="store_true")
    p.add_argument("--final",action="store_true")
    run(p.parse_args())
