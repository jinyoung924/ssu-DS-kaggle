"""후보 200개 -> 가벼운 모델로 80개. 유저 4묶음으로 나눠, 그 유저를 학습에 쓰지 않은 모델로만 거른다.
python prune.py train c200 42,1,2
python prune.py prune c200 c80 80 42,1,...|full
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from v5paths import WORK  # noqa: E402
import scripts.rerank2 as R2  # noqa: E402

FOLD = np.random.default_rng(0).integers(0, 4, 40000)  # rr.py와 같은 나누기


def arrays(D, s):
    xs = sorted(p.name[2:-11] for p in D.glob("x_*_names.json"))
    names = json.loads((D / "names.json").read_text())
    A = [np.load(D / f"s{s}_F.npy", mmap_mode="r")]
    for g in xs:
        A.append(np.load(D / f"x_{g}_s{s}.npy", mmap_mode="r"))
        names += json.loads((D / f"x_{g}_names.json").read_text())
    return A, names


def train(D, seeds):
    t0 = time.time()
    As = {s: arrays(D, s) for s in seeds}
    names = As[seeds[0]][1]
    M = {s: np.load(D / f"s{s}_meta.npz") for s in seeds}
    meta = {s: (M[s]["y"], M[s]["users"]) for s in seeds}
    T = meta[seeds[0]][0].shape[1]

    class Seq(lgb.Sequence):
        batch_size = T * 256

        def __init__(self, s):
            self.s, self.n = s, len(meta[s][0]) * T

        def __len__(self):
            return self.n

        def _rows(self, r):
            return np.hstack([np.asarray(a[r // T, r % T]) for a in As[self.s][0]]).astype(np.float64)

        def __getitem__(self, i):
            if isinstance(i, (int, np.integer)):
                return self._rows(np.array([i]))[0]
            if isinstance(i, slice):
                st, en, _ = i.indices(self.n)
                return self._rows(np.arange(st, en))
            return self._rows(np.asarray(i))

    y = np.concatenate([meta[s][0].ravel() for s in seeds])
    ug = np.concatenate([meta[s][1] for s in seeds])
    P = {**R2.PARAMS, "objective": "lambdarank", "metric": "None", "learning_rate": 0.1, "num_leaves": 31,
         "min_data_in_leaf": 2000, "num_threads": 8, "lambdarank_truncation_level": 60, "seed": 0}
    full = lgb.Dataset([Seq(s) for s in seeds], label=y, group=np.full(len(ug), T), feature_name=names, params=P,
                       free_raw_data=False)
    full.construct()
    print(f"prerank data {full.num_data()} x {full.num_feature()} ({time.time() - t0:.0f}s)", flush=True)
    imp = 0
    for f in range(4):
        g = np.flatnonzero(FOLD[ug] != f)
        m = lgb.train(P, full.subset((g[:, None] * T + np.arange(T)).ravel()), num_boost_round=130)
        m.save_model(str(D / f"pre_f{f}.txt"))
        imp = imp + m.feature_importance("gain")
        print(f"  prerank fold {f} ({time.time() - t0:.0f}s)", flush=True)
    o = np.argsort(-imp)
    print("top: " + ", ".join(f"{names[j]} {imp[j] / imp.sum():.3f}" for j in o[:40]), flush=True)


def ctx2(cand, pre, store, Tm):
    """거른 뒤 순서(pre 점수순)에서 본 경쟁: 위에 같은 브랜드/거의 같은 상품이 몇 개, 20위 점수와의 차이."""
    n, K = cand.shape
    c = store[cand]
    bef, tb, tm = (np.zeros((n, K), np.float32) for _ in range(3))
    for s in range(0, n, 2048):
        cb = c[s:s + 2048]
        bef[s:s + 2048] = np.tril((cb[:, :, None] == cb[:, None, :]) & (cb[:, :, None] >= 0), -1).sum(2)
    for s in range(n):
        A = Tm[cand[s]]
        G = np.tril((A @ A.T).toarray(), -1)
        tb[s], tm[s] = (G >= 0.5).sum(1), G.max(1)
    e = np.exp(pre - pre.max(1, keepdims=True))
    f = {"pre": pre, "pre_rank": np.broadcast_to(np.arange(K), pre.shape), "pre_vs20": pre - pre[:, 19:20],
         "pre_vs1": pre - pre[:, :1], "pre_soft": e / e.sum(1, keepdims=True), "c2_store_bef": bef, "c2_txt_bef": tb,
         "c2_txt_max": tm, "c2_spread": np.broadcast_to(pre.std(1, keepdims=True), pre.shape)}
    return np.stack([np.asarray(v, np.float32) for v in f.values()], 2), list(f)


def prune(D, O, K, seeds):
    from src import data, features
    import newx
    O.mkdir(parents=True, exist_ok=True)
    enc = data.Encoder(data.load_train(), data.load_test_users())
    store, _ = pd.factorize(pd.Series(features.item_attr(enc, "store")).replace("", np.nan))
    Tm = newx.tfidf(enc)
    ms = [lgb.Booster(model_file=str(D / f"pre_f{f}.txt")) for f in range(4)]
    for s in seeds:
        if (O / f"s{s}_meta.npz").exists():
            continue
        t = time.time()
        A, names = arrays(D, s)
        z = np.load(D / f"s{s}_meta.npz")
        cand, y, users = z["cand"], z["y"], z["users"]
        n, T = cand.shape
        pre = np.zeros((n, T), np.float32)
        for f in range(4):
            ur = np.flatnonzero(FOLD[users] == f)
            for a in range(0, len(ur), 2000):
                r = ur[a:a + 2000]
                X = np.concatenate([np.asarray(q[r]) for q in A], 2).reshape(len(r) * T, -1)
                pre[r] = ms[f].predict(X, raw_score=True, num_threads=8).reshape(-1, T)
        top = np.argsort(-pre, 1, kind="stable")[:, :K]
        yt = np.take_along_axis(y, top, 1)
        keep = np.arange(n) if s == "full" else np.flatnonzero(yt.sum(1) > 0)
        h20 = yt[:, :20].sum() / max(float(z["den"]), 1)
        top, ct = top[keep], np.take_along_axis(cand, top, 1)[keep]
        pt = np.take_along_axis(pre[keep], top, 1)
        Fc, nc = ctx2(ct, pt, store, Tm)
        F = np.lib.format.open_memmap(O / f"s{s}_F.npy", mode="w+", dtype=np.float32, shape=(len(keep), K, len(names) + len(nc)))
        for a in range(0, len(keep), 1000):
            k = keep[a:a + 1000]
            X = np.concatenate([np.asarray(q[k]) for q in A], 2)
            F[a:a + 1000, :, :len(names)] = np.take_along_axis(X, top[a:a + 1000, :, None], 1)
        F[:, :, len(names):] = Fc
        F.flush()
        del F
        (O / "names.json").write_text(json.dumps(names + nc))
        np.savez(O / f"s{s}_meta.npz", cand=ct, y=yt[keep], users=users[keep], den=z["den"], sel=users[keep])
        print(f"[{s}] {len(keep)} users, pos in {T}: {int(y.sum())} -> in {K}: {int(yt.sum())}, prerank recall@20 {h20:.5f} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(WORK / sys.argv[2], [int(x) for x in sys.argv[3].split(",")])
    else:
        prune(WORK / sys.argv[2], WORK / sys.argv[3], int(sys.argv[4]),
              [x if x == "full" else int(x) for x in sys.argv[5].split(",")])
