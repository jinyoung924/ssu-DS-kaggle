"""CEASE-A Gram에 리뷰 유사도를 더하면 blend 후보(top-100)에 정답이 더 들어오나 (docs/개선안_03.md 8장).

rerank_v3 blend의 component를 seed split train으로 학습하고, CEASE-A만 rev_alpha를 바꿔 끼운다.
출력: 각 rev_alpha의 CEASE-A 단독 / blend의 Recall@20, @100 (test 유저, rerank2 캐시와 같은 정의).

  python -m scripts.cand_probe_rev --seed 42 --alphas 0 1 3 10
"""
import argparse
import time

import numpy as np
import pandas as pd

from src import data
from src.common import DEFAULTS, load_config
from src.models import build_model
from src.models.base import topk
from src.models.blend import rownorm
from src.split import get_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rerank_v3.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0, 1, 3, 10])
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config)
    df = data.load_train()
    test_users = data.load_test_users()
    enc = data.Encoder(df, test_users)
    tr, va, _ = get_split(df, **{**DEFAULTS["split"], "seed": args.seed})
    X = enc.matrix(tr).tocsr()
    gt = pd.DataFrame({"u": enc.user_index(va["user_id"]), "i": enc.item_index(va["item_id"])})
    gt = gt[gt["u"].isin(enc.user_index(test_users))].groupby("u")["i"].apply(set)
    users, gts = gt.index.to_numpy(), gt.tolist()
    den = np.minimum([len(g) for g in gts], 20).sum()
    ctx = {"df": tr, "enc": enc, "stage": "valid"}

    comps = [c for c in cfg["params"]["components"] if c.get("weight")]
    ia = next(j for j, c in enumerate(comps) if c["model"] == "cease")  # CEASE-A (weight 1.0)
    others = []
    for j, c in enumerate(comps):
        if j != ia:
            others.append((float(c["weight"]), build_model(c["model"], c.get("params") or {}).fit(X, ctx=ctx)))
    print(f"other components fitted ({time.time() - t0:.0f}s)", flush=True)
    pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
    tie = 1e-6 * pop / pop.max()
    wa = float(comps[ia]["weight"])

    base = {}  # 배치마다 다른 component 점수 합 (CEASE 변형마다 재사용)
    B = 2048
    batches = [users[s:s + B] for s in range(0, len(users), B)]
    for b, ub in enumerate(batches):
        S = np.tile(tie, (len(ub), 1))
        for w, m in others:
            S += w * rownorm(np.asarray(m.score(ub, X), dtype=np.float32))
        base[b] = S.astype(np.float16)
    print(f"base scores ({time.time() - t0:.0f}s)", flush=True)

    def hits(cand, gs, k):
        return sum(len(set(row[:k]) & g) for row, g in zip(cand, gs))

    for a in args.alphas:
        p = {**comps[ia]["params"], "rev_alpha": a}
        m = build_model("cease", p).fit(X, ctx=ctx)
        h = {"single20": 0, "single100": 0, "blend20": 0, "blend100": 0}
        off = 0
        for b, ub in enumerate(batches):
            s = np.asarray(m.score(ub, X), dtype=np.float32)
            Xu = X[ub]
            r, c = Xu.nonzero()
            gs = gts[off:off + len(ub)]
            off += len(ub)
            s1 = s.copy()
            s1[r, c] = -np.inf
            c1 = topk(s1, args.n)
            h["single20"] += hits(c1, gs, 20)
            h["single100"] += hits(c1, gs, args.n)
            S = base[b].astype(np.float32) + wa * rownorm(s)
            S[r, c] = -np.inf
            c2 = topk(S, args.n)
            h["blend20"] += hits(c2, gs, 20)
            h["blend100"] += hits(c2, gs, args.n)
        print(f"rev_alpha {a:g}: CEASE-A single R@20 {h['single20'] / den:.5f} R@{args.n} {h['single100'] / den:.4f} | "
              f"blend R@20 {h['blend20'] / den:.5f} R@{args.n} {h['blend100'] / den:.4f} (positives {h['blend100']}) "
              f"({time.time() - t0:.0f}s)", flush=True)
        del m


if __name__ == "__main__":
    main()
