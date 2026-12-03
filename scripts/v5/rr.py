"""빠른 본 시험: split 9개를 모두 학습에 쓰고, 유저를 4묶음으로 나눠 학습에 안 쓴 유저를 split 9개 모두에서 평가한다.
python rr.py --name base [--dir c100] [--extra g1,g2] [--drop a,b] [--rounds 300] [--seed 0] [--compare base]"""
import argparse, json, time, gc
from pathlib import Path
import lightgbm as lgb, numpy as np
from v5paths import WORK
import os
SPL = [int(x) for x in os.environ.get("SPL", "42,1,2,3,4,5,6,7,8").split(",")]
ap = argparse.ArgumentParser()
ap.add_argument("--name"); ap.add_argument("--dir", default="c100"); ap.add_argument("--extra", default="")
ap.add_argument("--drop", default=""); ap.add_argument("--rounds", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--compare", default=""); ap.add_argument("--params", default="{}"); ap.add_argument("--folds", type=int, default=4)
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--top", type=int, default=0)
a = ap.parse_args(); D = WORK / a.dir
names = json.loads((D / "names.json").read_text()); groups = [g for g in a.extra.split(",") if g]
xn = {g: json.loads((D / f"x_{g}_names.json").read_text()) for g in groups}
allnames = names + [n for g in groups for n in xn[g]]
drop = set(a.drop.split(",")); keep = [j for j, n in enumerate(allnames) if n not in drop]; kn = [allnames[j] for j in keep]
M = {s: np.load(D / f"s{s}_meta.npz") for s in SPL}
Ms = {s: {k: M[s][k] for k in ("y", "users", "den", "sel")} for s in SPL}; N = Ms[42]["y"].shape[1]; T = a.top or N
Fm = {s: [np.load(D / f"s{s}_F.npy", mmap_mode="r")] + [np.load(D / f"x_{g}_s{s}.npy", mmap_mode="r") for g in groups] for s in SPL}
class Seq(lgb.Sequence):
    batch_size = 100 * 512
    def __init__(self, s): self.s = s; self.n = len(Ms[s]["y"]) * T
    def __len__(self): return self.n
    def _rows(self, r): return np.hstack([np.asarray(f[r // T, r % T]) for f in Fm[self.s]])[:, keep].astype(np.float64)
    def __getitem__(self, i):
        if isinstance(i, (int, np.integer)): return self._rows(np.array([i]))[0]
        if isinstance(i, slice):
            st, en, _ = i.indices(self.n); r = np.arange(st, en); return self._rows(r)
        return self._rows(np.asarray(i))
t0 = time.time(); n_all = int(max(Ms[s]["users"].max() for s in SPL)) + 1
fold = np.random.default_rng(a.seed).integers(0, a.folds, 40000)
P = dict(objective="lambdarank", metric="None", learning_rate=0.05, num_leaves=31, min_data_in_leaf=3000, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=a.threads, seed=a.seed, lambdarank_truncation_level=40)
import scripts.rerank2 as R2
P = {**R2.PARAMS, **{k: v for k, v in P.items() if k in ("objective", "metric", "learning_rate", "num_leaves", "min_data_in_leaf", "num_threads", "seed", "lambdarank_truncation_level", "verbose")}, **json.loads(a.params)}
y = np.concatenate([Ms[s]["y"][:, :T].ravel() for s in SPL]); ug = np.concatenate([Ms[s]["users"] for s in SPL]); G = len(ug)
full = lgb.Dataset([Seq(s) for s in SPL], label=y, group=np.full(G, T), feature_name=kn, params={**P}, free_raw_data=False); full.construct()
print(f"dataset {full.num_data()} x {full.num_feature()} ({time.time()-t0:.0f}s)", flush=True)
cks = [k for k in (150, 200, 250, 300, 350, 400, 500, 600, 800) if k <= a.rounds]
if a.rounds not in cks: cks.append(a.rounds)
pred = {k: {s: np.full((len(Ms[s]["y"]), T), -1e9, np.float32) for s in SPL} for k in cks}; imp = 0
for f in range(a.folds):
    g_tr = np.flatnonzero(fold[ug] != f)
    idx = (g_tr[:, None] * T + np.arange(T)).ravel()
    m = lgb.train(P, full.subset(idx), num_boost_round=a.rounds); imp = imp + m.feature_importance("gain")
    for s in SPL:
        ur = np.flatnonzero(fold[Ms[s]["users"]] == f)
        X = np.concatenate([np.asarray(fm[ur][:, :T]) for fm in Fm[s]], 2)[:, :, keep].reshape(len(ur) * T, -1)
        base, prev = 0, 0
        for k in cks:
            base = base + m.predict(X, start_iteration=prev, num_iteration=k - prev, raw_score=True, num_threads=a.threads); prev = k
            pred[k][s][ur] = base.reshape(-1, T)
        del X
    m.save_model(str(D / f"m_{a.name}_sd{a.seed}_f{f}.txt")); print(f"  fold {f} ({time.time()-t0:.0f}s)", flush=True)
def hits(p, s):
    o = np.argsort(-p, 1, kind="stable")[:, :20]; return np.take_along_axis(Ms[s]["y"][:, :T], o, 1).sum(1)
def full_hits(p, s):
    h = np.zeros(40000, np.int16); h[Ms[s]["users"]] = hits(p, s); return h
print("recall by rounds: " + " | ".join(f"{k}: {np.mean([hits(pred[k][s], s).sum()/Ms[s]['den'] for s in SPL]):.5f}" for k in cks))
best = max(cks, key=lambda k: np.mean([hits(pred[k][s], s).sum()/Ms[s]['den'] for s in SPL]))
H = {f"{k}_{s}": full_hits(pred[k][s], s) for k in cks for s in SPL}
np.savez(D / f"h_{a.name}_sd{a.seed}.npz", cks=cks, **H)
np.savez(D / f"p_{a.name}_sd{a.seed}.npz", cks=cks, **{f"{k}_{s}": pred[k][s] for k in cks for s in SPL})
print(f"[{a.name}] best rounds {best}; per split @{cks[-1]}: " + " ".join(f"{hits(pred[cks[-1]][s], s).sum()/Ms[s]['den']:.5f}" for s in SPL))
imp = imp / imp.sum(); o = np.argsort(-imp); rk = {kn[j]: r for r, j in enumerate(o)}
print("top: " + ", ".join(f"{kn[j]} {imp[j]:.3f}" for j in o[:20]))
for g in groups: print(f"  {g}: total {sum(imp[kn.index(n)] for n in xn[g] if n in kn):.3f} | " + ", ".join(f"{n} {imp[kn.index(n)]:.4f}(#{rk[n]+1})" for n in xn[g] if n in kn))
if a.compare:
    cd, cn = a.compare.split(":") if ":" in a.compare else (a.dir, a.compare)
    Z = np.load(WORK / cd / f"h_{cn}_sd{a.seed}.npz")
    for k in cks:
        kb = k if k in Z["cks"] else int(Z["cks"][-1])
        dif = [(H[f"{k}_{s}"].astype(float) - Z[f"{kb}_{s}"]) / float(Ms[s]["den"]) for s in SPL]
        per = [d.sum() for d in dif]; u = np.sum(dif, 0) / len(SPL); se = u.std() * np.sqrt(len(u))
        print(f"  vs {a.compare} @{k}: {np.mean(per):+.5f} ± {se:.5f} (z {np.mean(per)/se:+.2f}) up {sum(p>0 for p in per)}/{len(SPL)} | " + " ".join(f"{p*1e5:+.0f}" for p in per))
print(f"done {time.time()-t0:.0f}s")
