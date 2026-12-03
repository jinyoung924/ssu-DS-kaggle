"""새 정보 묶음. 각 함수: (tr, enc, users, cand, ctx) -> (F [유저, 후보, k], 이름)"""
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.ndimage import convolve1d

from v5paths import HERE, WORK  # noqa: E402
from ials import ials  # noqa: E402
from src import data, features  # noqa: E402
from src.common import DEFAULTS, load_config  # noqa: E402
from src.features import DAY  # noqa: E402
from src.models import build_model  # noqa: E402
from src.split import get_split  # noqa: E402


def rk(x):
    return np.argsort(np.argsort(-x, axis=1, kind="stable"), axis=1).astype(np.float32)


def pad_rows(X, ub):
    lens = np.diff(X.indptr)[ub]
    L = max(int(lens.max()), 1)
    m = np.arange(L)[None] < lens[:, None]
    p = np.zeros((len(ub), L), np.int64)
    p[m] = X[ub].indices
    return p, m


def f_ials(tr, enc, users, cand, ctx):
    X = enc.matrix(tr).tocsr()
    X.sort_indices()
    out, names = [], []
    for nm, kw in ctx["ials"]:
        W, H = ials(X, **kw)
        o = np.empty(cand.shape + (3,), np.float32)
        Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-9)
        for s in range(0, len(users), 512):
            ub, cb = users[s:s + 512], cand[s:s + 512]
            sc = np.einsum("bk,bnk->bn", W[ub], H[cb])
            o[s:s + 512, :, 0] = sc
            o[s:s + 512, :, 1] = rk(sc)
            p, m = pad_rows(X, ub)
            C = np.matmul(Hn[p], Hn[cb].transpose(0, 2, 1))
            o[s:s + 512, :, 2] = np.where(m[:, :, None], C, -1).max(1)
        out.append(o)
        names += [nm, nm + "_rank", nm + "_simmax"]
    return np.concatenate(out, 2), names


def week(tr):
    w = (tr["timestamp"].to_numpy() // (7 * DAY)).astype(np.int64)
    return w - w.min()


def gauss(sig):
    r = int(3 * sig)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    return (k / k.sum()).astype(np.float32)


def f_tl(tr, enc, users, cand, ctx):
    """연결된 구매의 시점에서 본 후보의 판매 밀도 (그 무렵 점유율 / 평소 점유율, log)."""
    X = enc.matrix(tr).tocsr()
    X.sum_duplicates()
    X.sort_indices()
    u, i, w = enc.user_index(tr["user_id"]), enc.item_index(tr["item_id"]), week(tr)
    W = sp.csr_matrix((w + 1.0, (u, i)), shape=X.shape)
    W.sort_indices()
    assert (W.indices == X.indices).all() and (W.indptr == X.indptr).all()
    nW = int(w.max()) + 1
    P = np.zeros((X.shape[1], nW), np.float32)
    np.add.at(P, (i, w), 1)
    pop = P.sum(1)
    B = ctx["B"]
    Ms = []
    for sig in (3, 13):
        Ps = convolve1d(P, gauss(sig), axis=1, mode="constant")
        share = (Ps + 0.02 * pop[:, None] / nW) / np.maximum(Ps.sum(0), 1e-3)[None]
        Ms.append(np.log(share / (pop / pop.sum() + 1e-9)[:, None] + 1e-6).astype(np.float32))
    o = np.empty(cand.shape + (8,), np.float32)
    for s in range(0, len(users), 256):
        ub, cb = users[s:s + 256], cand[s:s + 256]
        p, m = pad_rows(X, ub)
        wk = np.zeros(p.shape, np.int64)
        wk[m] = (W[ub].data - 1).astype(np.int64)
        L = np.where(m[:, :, None], B[p[:, :, None], cb[:, None, :]], -np.inf)  # 유저 x 구매 x 후보
        j = L.argmax(1)
        tj = np.take_along_axis(wk, j, 1)
        Lp = np.where(np.isfinite(L), np.maximum(L, 0), 0)
        ss = Lp.sum(1) + 1e-6
        for q, M in enumerate(Ms):
            LF = M[cb[:, None, :], wk[:, :, None]]
            o[s:s + 256, :, 3 * q] = M[cb, tj]
            o[s:s + 256, :, 3 * q + 1] = (Lp * LF).sum(1) / ss
            o[s:s + 256, :, 3 * q + 2] = (Lp * np.exp(np.clip(LF, -3, 3))).sum(1)
        second = -np.sort(-L, axis=1)[:, 1] if L.shape[1] > 1 else np.zeros(cb.shape)
        o[s:s + 256, :, 6] = np.where(np.isfinite(second), second, 0)
        o[s:s + 256, :, 7] = Lp.sum(1)
    return o, ["tl3_link", "tl3_mean", "tl3_sum", "tl13_link", "tl13_mean", "tl13_sum", "ease_2nd", "ease_possum"]


def f_ctx(tr, enc, users, cand, ctx):
    """후보 목록 안의 경쟁: 같은 브랜드/카테고리/거의 같은 상품이 몇 개이고, 그중 몇 번째인가 (후보는 blend 순서)."""
    f = {}
    n, N = cand.shape
    for col in ("store", "leaf"):
        codes, _ = pd.factorize(pd.Series(features.item_attr(enc, col)).replace("", np.nan))
        c = codes[cand]
        cnt, bef = np.zeros((n, N), np.float32), np.zeros((n, N), np.float32)
        for s in range(0, n, 1024):
            cb = c[s:s + 1024]
            e = (cb[:, :, None] == cb[:, None, :]) & (cb[:, :, None] >= 0)
            cnt[s:s + 1024] = e.sum(2)
            bef[s:s + 1024] = np.tril(e, -1).sum(2)
        f[f"ctx_{col}_n"], f[f"ctx_{col}_bef"] = cnt, bef
    T = ctx["T"]
    sn, sb, sm = (np.zeros((n, N), np.float32) for _ in range(3))
    for s in range(n):
        A = T[cand[s]]
        G = (A @ A.T).toarray()
        np.fill_diagonal(G, 0)
        Lw = np.tril(G, -1)
        sn[s], sb[s], sm[s] = (G >= 0.5).sum(1), (Lw >= 0.5).sum(1), Lw.max(1)
    f["ctx_txt_n"], f["ctx_txt_bef"], f["ctx_txt_maxbef"] = sn, sb, sm
    return np.stack([np.asarray(v, np.float32) for v in f.values()], 2), list(f)


def f_prof(tr, enc, users, cand, ctx):
    """이 상품을 산 사람들의 평균 성향과, 그 평균과 유저 성향의 차이."""
    X = enc.matrix(tr).tocsr().astype(np.float64)
    X.data[:] = 1
    pop, un = np.asarray(X.sum(0)).ravel(), np.asarray(X.sum(1)).ravel()
    u, i = enc.user_index(tr["user_id"]), enc.item_index(tr["item_id"])
    pr = np.log1p(features.item_attr(enc, "price").astype(float))
    t = tr["timestamp"].to_numpy() / (365 * DAY)
    codes, uq = pd.factorize(pd.Series(features.item_attr(enc, "dept")).replace("", np.nan))
    wom = np.array([float("women" in str(x)) for x in uq] + [np.nan])[codes]
    kid = np.array([float(any(k in str(x) for k in ("boy", "girl", "baby"))) for x in uq] + [np.nan])[codes]

    def um(v):
        return pd.Series(v).groupby(u).mean().reindex(range(X.shape[0])).to_numpy()

    span = pd.Series(t).groupby(u).agg(lambda x: x.max() - x.min()).reindex(range(X.shape[0])).to_numpy()
    U = {"n": np.log1p(un), "pop": um(np.log1p(pop)[i]), "price": um(pr[i]), "wom": um(wom[i]), "kid": um(kid[i]),
         "rat": um(tr["rating"].to_numpy(float)), "tspan": np.log1p(span)}
    f = {}
    for k, v in U.items():
        ok = np.isfinite(v)
        Y = X[np.flatnonzero(ok)]
        s, c = np.asarray(Y.T @ v[ok]).ravel(), np.asarray(Y.sum(0)).ravel()
        m = (s + 5 * v[ok].mean()) / (c + 5)
        f[f"pf_{k}"] = m[cand].astype(np.float32)
        f[f"pfd_{k}"] = np.abs(m[cand] - v[users][:, None]).astype(np.float32)
    return np.stack(list(f.values()), 2), list(f)


def f_etau(tr, enc, users, cand, ctx):
    """두 달 안에 같이 산 관계를 크게 치는 EASE."""
    X = enc.matrix(tr).tocsr()
    m = build_model("easetime", dict(reg=200.0, tau_days=60, reg_pop=0.3)).fit(X, ctx={"df": tr, "enc": enc, "stage": "valid"})
    o = np.empty(cand.shape + (2,), np.float32)
    for s in range(0, len(users), 512):
        ub, cb = users[s:s + 512], cand[s:s + 512]
        sc = np.asarray(m.score(ub, X))[np.arange(len(ub))[:, None], cb]
        o[s:s + 512, :, 0] = sc
        o[s:s + 512, :, 1] = rk(sc)
    return o, ["et60", "et60_rank"]


FN = {"ials": f_ials, "tl": f_tl, "ctx": f_ctx, "prof": f_prof}


def tfidf(enc):
    txt = pd.Series(features.item_attr(enc, "text")).fillna("").str.lower()
    tok = [re.findall(r"[a-z0-9]+", x) for x in txt]
    voc, r, c = {}, [], []
    for a, ws in enumerate(tok):
        for w in ws:
            r.append(a)
            c.append(voc.setdefault(w, len(voc)))
    M = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(tok), len(voc)))
    M.sum_duplicates()
    M.data = 1 + np.log(M.data)
    d = np.asarray((M > 0).sum(0)).ravel()
    M = (M @ sp.diags(np.where(d >= 2, np.log(len(tok) / np.maximum(d, 1)), 0).astype(np.float32))).tocsr()
    nr = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
    return (sp.diags(1 / np.maximum(nr, 1e-9)) @ M).tocsr().astype(np.float32)


def context(tr, enc, groups, cfg="configs/rerank_v4.yaml"):
    p = HERE / "ials_cfg.json"
    ctx = {"ials": json.loads(p.read_text()) if p.exists() else [["ials", dict(d=128, a0=0.03, reg=0.003, iters=12)]]}
    if "tl" in groups:
        c = load_config(cfg)["params"]["components"][0]
        m = build_model(c["model"], c["params"]).fit(enc.matrix(tr).tocsr(), ctx={"df": tr, "enc": enc, "stage": "valid"})
        ctx["B"] = m.B.astype(np.float32)
        del m
        gc.collect()
    if "ctx" in groups:
        ctx["T"] = tfidf(enc)
    return ctx


if __name__ == "__main__":
    D = WORK / sys.argv[1]
    groups, seeds = sys.argv[2].split(","), [int(x) for x in sys.argv[3].split(",")]
    df = data.load_train()
    enc = data.Encoder(df, data.load_test_users())
    for s in seeds:
        gs = [g for g in groups if not (D / f"x_{g}_s{s}.npy").exists()]
        if not gs:
            continue
        tr = get_split(df, **{**DEFAULTS["split"], "seed": s})[0]
        z = np.load(D / f"s{s}_meta.npz")
        t = time.time()
        ctx = context(tr, enc, gs)
        print(f"[s{s}] context {time.time() - t:.0f}s", flush=True)
        for g in gs:
            t = time.time()
            F, n = FN[g](tr, enc, z["users"], z["cand"].astype(np.int64), ctx)
            np.save(D / f"x_{g}_s{s}.npy", F.astype(np.float32))
            (D / f"x_{g}_names.json").write_text(json.dumps(n))
            pos = z["y"] > 0
            print(f"[s{s} {g}] {F.shape} {time.time() - t:.0f}s | " + ", ".join(
                f"{a} {np.nanmean(F[..., j][pos]):.3g}/{np.nanmean(F[..., j][~pos]):.3g}" for j, a in enumerate(n)), flush=True)
        del ctx
        gc.collect()
