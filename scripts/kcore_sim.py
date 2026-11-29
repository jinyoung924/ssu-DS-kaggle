"""k-core 보정 효과 측정 (docs/개선안_03.md).

  python -m scripts.kcore_sim --base configs/ease.yaml --world-core 12 --seeds 0 1

모의 세계(--world-core): train.csv를 원본으로 보고 대회와 같은 규칙(k-core + 유저별 20% holdout)으로
모의 train/test를 만든다. 로컬 split(train에서 랜덤 10%)은 k-core 효과가 없어서 보정 효과를 잴 수 없다.

보정: 후보 top-N의 점수(유저별 최댓값으로 정규화)에 r_i^beta를 곱해 다시 정렬한다.
  r_i = E[test_i | train 수 c_i] / (c_i에 비례한 기대값)   (src/kcore.py)
oracle은 실제 test 개수로 만든 r_i (상한 확인용).
"""
import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import data, kcore, metrics
from src.common import load_config
from src.models import build_model
from src.models.base import topk
from src.models.blend import rownorm

K = 20


def candidates(model, X, users, n_cand, batch=1024):
    """유저별 top-n_cand 후보와 정규화 점수."""
    idx = np.empty((len(users), n_cand), np.int64)
    val = np.empty((len(users), n_cand), np.float32)
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        sc = rownorm(np.asarray(model.score(u, X), dtype=np.float32))
        sc = np.maximum(sc, 0) + 1e-6 * model.popularity / model.popularity.max()
        r, c = X[u].nonzero()
        sc[r, c] = -np.inf
        top = topk(sc, n_cand)
        idx[s:s + len(u)] = top
        val[s:s + len(u)] = np.take_along_axis(sc, top, 1)
    return idx, val


def rerank(idx, val, ratio, beta):
    s = val * ratio[idx] ** beta
    o = np.argsort(-s, axis=1, kind="stable")[:, :K]
    return np.take_along_axis(idx, o, 1)


def run(ptr, pte, users_all, cfg, core, betas, n_cand, label):
    enc = data.Encoder(ptr, users_all)
    pte = pte[pte["item_id"].isin(enc.items)]
    X = enc.matrix(ptr)
    c = np.asarray(X.sum(axis=0)).ravel().astype(np.int64)
    m = np.diff(X.indptr)
    m = m[m > 0]
    k_est = kcore.user_test_counts(m, core).sum()
    p_keep = X.nnz / (X.nnz + k_est)
    ratio = kcore.item_ratio(c, p_keep, core)
    tcount = np.bincount(enc.item_index(pte["item_id"]), minlength=len(c))
    oracle = np.maximum(tcount, 0.1) / (c * (1 - p_keep) / p_keep)
    print(f"[{label}] users={X.shape[0]} items={X.shape[1]} train={X.nnz} test={len(pte)} "
          f"(추정 {k_est:.0f}) p_keep={p_keep:.4f} c_min={c.min()}", flush=True)

    gt = pd.DataFrame({"u": enc.user_index(pte["user_id"]), "i": enc.item_index(pte["item_id"])})
    gt = gt.groupby("u")["i"].apply(set)
    users, gts = gt.index.to_numpy(), gt.tolist()

    model = build_model(cfg["model"], cfg["params"])
    model.fit(X, ctx={"df": ptr, "enc": enc, "stage": "valid"})
    idx, val = candidates(model, X, users, n_cand)
    rows = []
    base = metrics.recall_at_k(idx[:, :K], gts, K)
    rows.append((label, "none", 0.0, base))
    for b in betas:
        rows.append((label, "kcore", b, metrics.recall_at_k(rerank(idx, val, ratio, b), gts, K)))
    for b in (0.5, 1.0):
        rows.append((label, "oracle", b, metrics.recall_at_k(rerank(idx, val, oracle, b), gts, K)))
    for r in rows:
        print(f"  {r[1]:7s} beta={r[2]:4.2f}  Recall@20={r[3]:.5f}  ({(r[3] / base - 1) * 100:+.2f}%)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="configs/ease.yaml")
    ap.add_argument("--world-core", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 1.5])
    ap.add_argument("--n-cand", type=int, default=200)
    args = ap.parse_args()

    cfg = load_config(args.base)
    df = data.load_train()
    out = []
    for s in args.seeds:
        ptr, pte = kcore.make_world(df, args.world_core, seed=s)
        out += run(ptr, pte, ptr["user_id"].unique(), cfg, args.world_core, args.betas, args.n_cand,
                   f"world-core{args.world_core}-s{s}")
    res = pd.DataFrame(out, columns=["world", "method", "beta", "recall"])
    print(res.pivot_table(index=["method", "beta"], columns="world", values="recall").round(5))


if __name__ == "__main__":
    main()
