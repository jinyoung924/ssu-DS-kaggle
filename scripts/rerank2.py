"""2단계 추천 v2: blend 후보 top-N을 LightGBM으로 재정렬. 여러 split으로 학습 데이터를 늘린다 (docs/개선안_01.md 축 B).

  # 검증: seed 1~4 split으로 학습, seed 42 split(기존 로컬 검증)으로 평가
  python -m scripts.rerank2 --config configs/blend_best.yaml --train-seeds 1 2 3 4 --eval-seeds 42
  # 평가 split 3개: 각 seed를 차례로 평가 split으로 두고 나머지 split 전체로 학습해 평균 (docs/개선 계획_02.md)
  python -m scripts.rerank2 --config configs/rerank_v3.yaml --train-seeds 3 4 5 6 7 8 --eval-seeds 42 1 2 --compare <run_id>
  # 제출: 평가 split까지 모두 학습에 쓰고 train 전체로 만든 후보를 재정렬
  python -m scripts.rerank2 --config configs/blend_best.yaml --train-seeds 1 2 3 4 --eval-seeds 42 --submit
  # --bags N: 유저 묶음 나누기와 LightGBM seed를 바꿔 N번 학습해 평균. 현재 최고 설정의 전체 명령은 docs/개선 계획_02.md 4-2

v1(scripts/rerank.py)이 실패한 이유: 정답이 split 하나의 6,781개뿐이라 GBDT가 blend보다 못 배웠다.
v2: split마다 component를 다시 학습해 후보와 feature를 만들고(data/processed/rerank/에 캐시), 정답을 split 수만큼 늘린다.
각 split의 valid는 그 split의 train에 없는 아이템이므로, test 상황(정답은 train에 없음)과 같다.
--extra로 고른 추가 feature 묶음은 기존 캐시를 다시 만들지 않도록 split마다 따로 캐시한다.
"""
import argparse
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import data, experiments, features, metrics
from src.common import DEFAULTS, load_config, make_run_id
from src.features import DAY
from src.models import build_model
from src.models.base import topk
from src.models.blend import rownorm
from src.split import get_split
from src.validate_sub import check

YEAR = 365 * DAY
CACHE = data.PROCESSED / "rerank"
FEAT_V = int(os.environ.get("RERANK_FEAT_V", 2))  # feature를 바꾸면 올린다 (캐시 파일 이름에 들어감)
PARAMS = dict(
    objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.7,
    bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, metric="auc", verbose=-1, num_threads=16, seed=0,
)
RANKING = ("lambdarank", "rank_xendcg")  # 유저 = 그룹으로 학습하는 목표 (정답 없는 유저는 학습에서 뺀다)


def _agg(values, groups, how, n):
    return pd.Series(values).groupby(groups).agg(how).reindex(range(n)).to_numpy()


class FeatureBuilder:
    """component를 학습하고, 유저 배치마다 blend 후보 top-N과 feature 행렬을 만든다."""

    def __init__(self, cfg, X, df, enc, stage):
        self.X = X = X.tocsr()
        ctx = {"df": df, "enc": enc, "stage": stage}
        self.comps = []  # (이름, blend 가중치, 모델). feature: true인 component는 가중치 0으로 feature만 만든다
        for j, c in enumerate(cfg["params"]["components"]):
            if c.get("weight") or c.get("feature"):
                t = time.time()
                m = build_model(c["model"], c.get("params") or {}).fit(X, ctx=ctx)
                self.comps.append((f"{c['model']}{j}", float(c.get("weight") or 0.0), m))
                print(f"    fit {c['model']}{j} {time.time() - t:.0f}s", flush=True)
        n_u, n_i = X.shape
        self.n_u = n_u
        self.pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        self.tie = 1e-6 * self.pop / self.pop.max()
        self.user_n = np.asarray(X.sum(axis=1)).ravel().astype(np.float32)
        # 유저가 평소 사는 아이템의 인기도 (log) 평균
        self.user_logpop = np.asarray(X @ np.log1p(self.pop)).ravel() / np.maximum(self.user_n, 1)
        # EASE 계열 component의 B: 후보와 가장 강하게 연결된 '하나의' 구매 아이템 (합이 아니라 최대)
        self.ease_B = next((m.B for _, _, m in self.comps
                            if getattr(m, "B", None) is not None and m.B.shape == (n_i, n_i)), None)
        self.attr = {}
        for col in ["store", "leaf", "path", "dept"]:
            codes, uniq = pd.factorize(pd.Series(features.item_attr(enc, col)).replace("", np.nan))
            ok = codes >= 0
            L = sp.csr_matrix((np.ones(ok.sum(), np.float32), (np.flatnonzero(ok), codes[ok])), shape=(n_i, len(uniq)))
            self.attr[col] = (codes, L)
        self.logprice = np.log1p(features.item_attr(enc, "price").astype(np.float64))
        u, i = enc.user_index(df["user_id"]), enc.item_index(df["item_id"])
        t = df["timestamp"].to_numpy() / YEAR
        self.item_t = {h: _agg(t, i, h, n_i) for h in ("min", "median", "max")}
        self.user_t = {h: _agg(t, u, h, n_u) for h in ("min", "median", "max")}
        self.user_price = _agg(self.logprice[i], u, "median", n_u)
        r = df["rating"].to_numpy().astype(np.float32)
        self.item_rating, self.user_rating = _agg(r, i, "mean", n_i), _agg(r, u, "mean", n_u)
        # 아이템 월별 누적 판매 수 -> 유저 활동 기간(첫~마지막 구매 월) 안의 판매 수
        m = (df["timestamp"].to_numpy() // (30 * DAY)).astype(np.int64)
        m -= m.min()
        cnt = np.zeros((n_i, int(m.max()) + 2), np.float32)
        np.add.at(cnt, (i, m + 1), 1)
        self.cum = cnt.cumsum(axis=1)
        self.user_m = (_agg(m, u, "min", n_u).astype(np.int64), _agg(m, u, "max", n_u).astype(np.int64))
        # Ordering Artifact: 파일 위치, (유저, 아이템) 구매 여부 조회용 정렬 key
        self.order = features.user_file_order(enc)
        self.pos = np.empty(n_u, np.int64)
        self.pos[self.order] = np.arange(n_u)
        coo = X.tocoo()
        self.n_i = n_i
        self.keys = np.sort(coo.row.astype(np.int64) * n_i + coo.col)
        # 유저가 파일 이웃(+-1, +-3)과 겹치는 아이템 수: 같은 상품 페이지에서 발견된 무리 안에 있는지
        ov = {}
        for d in range(1, 4):
            a, b = self.order[:-d], self.order[d:]
            ov[d] = np.asarray(X[a].multiply(X[b]).sum(axis=1)).ravel().astype(np.float32)
        self.user_ov = {}
        for W in (1, 3):
            s = np.zeros(n_u, np.float32)
            for d in range(1, W + 1):
                np.add.at(s, self.order[:-d], ov[d])
                np.add.at(s, self.order[d:], ov[d])
            self.user_ov[W] = s
        # 아이템 구매자들이 파일에서 몰려 있는 정도: 구매자 중 다른 구매자가 +-W칸 안에 있는 비율
        p = self.pos[coo.row]
        o = np.lexsort((p, coo.col))
        it, ps = coo.col[o], p[o]
        big = np.int64(10 ** 9)
        gap_prev = np.where(np.r_[False, it[1:] == it[:-1]], np.r_[big, np.diff(ps)], big)
        gap_next = np.where(np.r_[it[:-1] == it[1:], False], np.r_[np.diff(ps), big], big)
        g = np.minimum(gap_prev, gap_next)
        n_b = np.maximum(np.bincount(it, minlength=n_i), 1)
        self.item_clu = {W: np.bincount(it, weights=(g <= W), minlength=n_i) / n_b for W in (3, 10)}
        # 거의 같은 상품: TF-IDF 유사도가 thr 이상인 아이템을 유저가 몇 개 샀나
        self.text_thr = []
        ts = [m for name, _, m in self.comps if name.startswith("textsim") and getattr(m, "field", "") == "text"]
        if ts:
            for thr in (0.3, 0.5, 0.7):
                St = ts[0].S.copy()
                St.data = (St.data >= thr).astype(np.float32)
                St.eliminate_zeros()
                self.text_thr.append((thr, St.tocsr()))

    def batch(self, users, n_cand):
        X = self.X
        raw, C = {}, {}
        S = np.tile(self.tie, (len(users), 1))
        for name, w, m in self.comps:
            s = np.asarray(m.score(users, X), dtype=np.float32)
            s = np.where(np.isfinite(s), s, 0.0).astype(np.float32)
            raw[name], C[name] = s, rownorm(s)
            if w:
                S += w * C[name]
        Xu = X[users]
        r, c = Xu.nonzero()
        S[r, c] = -np.inf
        cand = topk(S, n_cand)
        rows = np.arange(len(users))[:, None]
        shape = cand.shape
        f = {}
        f["blend"] = S[rows, cand]
        f["blend_rel"] = f["blend"] / np.maximum(f["blend"][:, :1], 1e-9)
        f["blend_rank"] = np.broadcast_to(np.arange(n_cand, dtype=np.float32), shape)
        for name in raw:
            v = C[name][rows, cand]
            f[f"n_{name}"] = v
            f[f"raw_{name}"] = raw[name][rows, cand]
            f[f"k_{name}"] = np.argsort(np.argsort(-v, axis=1, kind="stable"), axis=1).astype(np.float32)
        f["logpop"] = np.log1p(self.pop[cand])
        f["pop_diff"] = f["logpop"] - self.user_logpop[users][:, None]
        un = self.user_n[users][:, None]
        f["user_n"] = np.broadcast_to(un, shape)
        if self.ease_B is not None:
            lens = np.diff(Xu.indptr)
            L = int(lens.max())
            mask = np.arange(L)[None, :] < lens[:, None]
            pad = np.zeros((len(users), L), np.int64)
            pad[mask] = Xu.indices
            V = np.where(mask[:, :, None], self.ease_B[pad[:, :, None], cand[:, None, :]], -np.inf)
            f["ease_max"] = V.max(axis=1)
            f["ease_cnt"] = (V > 0.003).sum(axis=1).astype(np.float32)
        for col, (codes, L) in self.attr.items():
            P = (Xu @ L).toarray()
            cc = codes[cand]
            v = np.where(cc >= 0, P[rows, np.maximum(cc, 0)], np.nan)
            f[f"same_{col}"] = v
            f[f"same_{col}_frac"] = v / un
        f["price"] = self.logprice[cand]
        f["price_diff"] = self.logprice[cand] - self.user_price[users][:, None]
        f["item_rating"] = self.item_rating[cand]
        f["user_rating"] = np.broadcast_to(self.user_rating[users][:, None], shape)
        f["dt_med"] = self.user_t["median"][users][:, None] - self.item_t["median"][cand]
        f["item_first_minus_user_last"] = self.item_t["min"][cand] - self.user_t["max"][users][:, None]
        f["user_first_minus_item_last"] = self.user_t["min"][users][:, None] - self.item_t["max"][cand]
        f["item_span"] = self.item_t["max"][cand] - self.item_t["min"][cand]
        f["user_span"] = np.broadcast_to((self.user_t["max"] - self.user_t["min"])[users][:, None], shape)
        lo, hi = self.user_m[0][users][:, None], self.user_m[1][users][:, None]
        inwin = self.cum[cand, hi + 1] - self.cum[cand, lo]
        f["inwin"] = np.log1p(inwin)
        f["inwin_frac"] = inwin / np.maximum(self.pop[cand], 1)
        # 파일 이웃: +-W칸 안에서 이 아이템을 산 이웃 수, 가장 가까운 이웃까지의 거리
        pos = self.pos[users]
        cnt = np.zeros(shape, np.float32)
        near = np.full(shape, 99.0, np.float32)
        for d in range(1, 11):
            for sgn in (-1, 1):
                q = pos + sgn * d
                ok = (q >= 0) & (q < self.n_u)
                v = self.order[np.clip(q, 0, self.n_u - 1)]
                hit = self.has(v[:, None], cand) & ok[:, None]
                cnt += hit
                near = np.where(hit & (near > d), d, near)
            if d in (1, 3, 10):
                f[f"nb{d}"] = cnt.copy()
        f["nb_near"] = near
        f["fpos"] = np.broadcast_to((pos / self.n_u)[:, None], shape).astype(np.float32)
        for W, s in self.user_ov.items():
            f[f"u_ov{W}"] = np.broadcast_to(s[users][:, None], shape)
        for W, s in self.item_clu.items():
            f[f"i_clu{W}"] = s[cand]
        for thr, St in self.text_thr:
            f[f"txt{thr}"] = (Xu @ St).toarray()[rows, cand]
        F = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in f.values()], axis=1)
        return cand, F, list(f)

    def has(self, users, items):
        """users, items: 같은 shape의 index 배열 -> train에서 그 유저가 그 아이템을 샀는지 (bool)."""
        q = users.astype(np.int64) * self.n_i + items
        idx = np.minimum(np.searchsorted(self.keys, q), len(self.keys) - 1)
        return self.keys[idx] == q


def build(fb, users, n_cand, batch=1024):
    cands, Fs = [], []
    names = None
    for s in range(0, len(users), batch):
        c, F, names = fb.batch(users[s:s + batch], n_cand)
        cands.append(c)
        Fs.append(F)
    return np.vstack(cands), np.vstack(Fs), names


def split_features(cfg, cfg_tag, seed, n_cand, df, enc, test_users, nested_of=None):
    """seed split의 train으로 component를 학습하고 valid 유저의 후보/feature/label을 만든다 (캐시).

    nested_of=s: seed s split의 train(전체의 90%)을 다시 나눈다 (train 81% / valid 9%).
    feature를 '가진 데이터의 90%'로 만들어 학습하고 100%로 만든 feature에 적용하는 제출 상황을 로컬에서 재현할 때 쓴다.
    """
    nest = f"_nest{nested_of}" if nested_of is not None else ""
    path = CACHE / f"{cfg_tag}_N{n_cand}_f{FEAT_V}{nest}_s{seed}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return z["cand"], z["F"], z["y"], z["users"], list(z["names"]), z["gt_n"]
    t0 = time.time()
    split = {**DEFAULTS["split"], "seed": seed}
    if nested_of is not None:
        df = get_split(df, **{**DEFAULTS["split"], "seed": nested_of})[0]
    tr, va, _ = get_split(df, **split)
    X = enc.matrix(tr)
    gt = pd.DataFrame({"u": enc.user_index(va["user_id"]), "i": enc.item_index(va["item_id"])})
    gt = gt[gt["u"].isin(enc.user_index(test_users))].groupby("u")["i"].apply(set)
    users = gt.index.to_numpy()
    print(f"  [seed {seed}] build features ({len(users)} users)", flush=True)
    fb = FeatureBuilder(cfg, X, tr, enc, "valid")
    cand, F, names = build(fb, users, n_cand)
    y = np.array([[i in g for i in row] for row, g in zip(cand, gt.tolist())], dtype=np.int8)
    gt_n = np.array([len(g) for g in gt.tolist()], np.int32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, cand=cand.astype(np.int32), F=F, y=y, users=users, names=np.array(names), gt_n=gt_n)
    print(f"  [seed {seed}] {F.shape}, positives {int(y.sum())}, cand recall@{n_cand} "
          f"{y.sum() / np.minimum(gt_n, 20).sum():.4f} ({time.time() - t0:.0f}s)", flush=True)
    return cand, F, y, users, names, gt_n


def sd_features(tr, enc, users, cand, batch=1024):
    """같은 날 동시구매 (docs/개선 계획_02.md 2-2): 같은 날 쓴 리뷰는 같은 주문으로 받은 상품일 가능성이 높다.
    리뷰의 38%가 같은 날 다른 리뷰와 함께 있고, 정답의 26%가 유저의 train 아이템과 '다른 유저가 같은 날 함께 산' 관계로 이어진다."""
    X = enc.matrix(tr).tocsr()
    n_u, n_i = X.shape
    u, i = enc.user_index(tr["user_id"]), enc.item_index(tr["item_id"])
    bk = pd.factorize(pd.Series(u.astype(np.int64) * 10 ** 6 + tr["timestamp"].to_numpy() // DAY))[0]
    B = sp.csr_matrix((np.ones(len(bk), np.float32), (bk, i)), shape=(int(bk.max()) + 1, n_i))
    B.data[:] = 1.0
    C_sd = (B.T @ B).tocsr()  # 같은 날 함께 산 유저 수 (희소)
    C_sd.setdiag(0)
    C_sd.eliminate_zeros()
    C_all = (X.T @ X).tocsr()  # 기간과 무관하게 함께 산 유저 수
    C_all.setdiag(0)
    C_all.eliminate_zeros()
    r = sp.diags((1.0 / np.sqrt(np.maximum(np.asarray(X.sum(axis=0)).ravel(), 1))).astype(np.float32))
    C_cos = (r @ C_sd @ r).toarray().astype(np.float32)  # 최대값 조회용으로만 dense
    sizes = np.bincount(bk)
    u_basket = (np.bincount(u, weights=(sizes[bk] >= 2), minlength=n_u)
                / np.maximum(np.bincount(u, minlength=n_u), 1)).astype(np.float32)
    out = np.zeros((len(users), cand.shape[1], 5), np.float32)
    for s in range(0, len(users), batch):
        ub, cb = users[s:s + batch], cand[s:s + batch]
        rows = np.arange(len(ub))[:, None]
        Xu = X[ub]
        ssd = (Xu @ C_sd).toarray()[rows, cb]
        sall = (Xu @ C_all).toarray()[rows, cb]
        lens = np.diff(Xu.indptr)
        mask = np.arange(int(lens.max()))[None, :] < lens[:, None]
        pad = np.zeros(mask.shape, np.int64)
        pad[mask] = Xu.indices
        V = np.where(mask[:, :, None], C_cos[pad[:, :, None], cb[:, None, :]], 0.0)
        o = out[s:s + len(ub)]
        o[..., 0] = ssd
        o[..., 1] = V.sum(axis=1)
        o[..., 2] = V.max(axis=1)
        o[..., 3] = ssd / np.maximum(sall, 1.0)
        o[..., 4] = u_basket[ub][:, None]
    return out.reshape(-1, 5), ["sd_sum", "sd_cos", "sd_max", "sd_frac", "u_basket"]


def rv_features(tr, enc, users, cand, batch=1024):
    """리뷰 본문 (docs/개선안_03.md 2장). 그 split의 train 리뷰만 쓴다.

    rv_sum / rv_max / rv_cnt: 리뷰 TF-IDF 아이템 유사도(아이템마다 top-50)로 본 후보와 유저 구매 아이템의 관계
      (합 = X_u @ S, 가장 비슷한 구매 아이템 하나의 유사도, 유사도 0.2 이상인 구매 아이템 수)
    ut_cos: 유저가 직접 쓴 리뷰의 구별력 있는 단어(누구를 위해 샀는지, 체형, 사이즈 등)와 후보 아이템 리뷰의 코사인
    """
    from src.models.itemknn import topk_sim
    from src.models.reviewsim import review_user_item

    X = enc.matrix(tr).tocsr()
    n_i = X.shape[1]
    E, U, E_u = review_user_item(tr, enc)
    S = topk_sim(lambda s, e: (E[s:e] @ E.T).toarray(), n_i, 50).tocsr()
    del E
    E_uT = E_u.T.tocsr()
    out = np.zeros((len(users), cand.shape[1], 4), np.float32)
    for s in range(0, len(users), batch):
        ub, cb = users[s:s + batch], cand[s:s + batch]
        rows = np.arange(len(ub))[:, None]
        Xu = X[ub]
        o = out[s:s + len(ub)]
        o[..., 0] = (Xu @ S).toarray()[rows, cb]
        # 유저가 산 아이템 j마다 S[j] 행을 펼쳐 (유저, 후보) 최대값과 개수를 센다
        owner = np.repeat(np.arange(len(ub)), np.diff(Xu.indptr))
        R = S[Xu.indices].tocoo()
        u_of = owner[R.row]
        D = np.zeros((len(ub), n_i), np.float32)
        np.maximum.at(D, (u_of, R.col), R.data)
        o[..., 1] = D[rows, cb]
        D[:] = 0.0
        np.add.at(D, (u_of, R.col), (R.data >= 0.2).astype(np.float32))
        o[..., 2] = D[rows, cb]
        o[..., 3] = (U[ub] @ E_uT).toarray()[rows, cb]
    return out.reshape(-1, 4), ["rv_sum", "rv_max", "rv_cnt", "ut_cos"]


def rv2_features(tr, enc, users, cand, batch=1024, n_recent=3, top_terms=64):
    """리뷰 본문 2차 (docs/개선안_03.md 5장). rv와 함께 쓴다. 그 split의 train 리뷰만 쓴다.

    rv_rec_sum / rv_rec_max: 유저의 최근 구매 n_recent개와의 리뷰 TF-IDF 유사도 (합, 최대). 시간 감쇠 EASE처럼 최근 구매를 더 본다.
    ut_meta: 유저가 쓴 리뷰의 단어와 후보 아이템의 상품 텍스트(제목·브랜드·카테고리·특징)의 코사인.
      "for my son", "petite" 같은 자기 묘사를 "Boys", "Petite" 같은 상품 속성과 직접 맞춘다.
      유저 쪽 단어 가중치는 리뷰 단위 문서 빈도로 계산한다 (아이템 문서를 이어 붙이면 "son" 같은 단어가 흔해진다).
    u_terms: 유저가 리뷰에 쓴 서로 다른 단어 수 (log). 텍스트 feature를 얼마나 믿을지.
    """
    from src.models.itemknn import topk_sim
    from src.models.reviewsim import _entries, _norm, _TOK, load_review_vocab

    X = enc.matrix(tr).tocsr()
    n_u, n_i = X.shape
    u, i, w, c, V = _entries(tr, enc)
    n_rev = len(tr)
    # 아이템 리뷰 문서 TF-IDF -> 유사도 top-50 (rv와 같은 정의)
    Ti = sp.csr_matrix((c, (i, w)), shape=(n_i, V))
    Ti.data = np.log1p(Ti.data)
    dfc = np.bincount(Ti.indices, minlength=V)
    keep = np.flatnonzero((dfc >= 3) & (dfc <= 0.2 * n_i))
    E = _norm(Ti[:, keep] @ sp.diags(np.log(n_i / dfc[keep]).astype(np.float32)))
    S = topk_sim(lambda s, e: (E[s:e] @ E.T).toarray(), n_i, 50).tocsr()
    del E, Ti
    # 유저 단어: 리뷰 단위 문서 빈도 (캐시의 토큰은 리뷰 안에서 중복이 없다)
    df_r = np.bincount(w, minlength=V)
    keep_r = (df_r >= 3) & (df_r <= 0.1 * n_rev)
    Tu = sp.csr_matrix((c, (u, w)), shape=(n_u, V))
    u_terms = np.log1p(np.diff(Tu.indptr)).astype(np.float32)
    Tu.data = np.log1p(Tu.data) * np.log(n_rev / np.maximum(df_r[Tu.indices], 1)).astype(np.float32)
    Tu.data[~keep_r[Tu.indices]] = 0.0
    for r in range(n_u):  # 유저마다 상위 top_terms 단어만
        s0, e0 = Tu.indptr[r], Tu.indptr[r + 1]
        if e0 - s0 > top_terms:
            d = Tu.data[s0:e0]
            d[d < np.partition(d, e0 - s0 - top_terms)[e0 - s0 - top_terms]] = 0.0
    Tu.eliminate_zeros()
    Uv = _norm(Tu)
    del Tu, u, i, w, c
    # 상품 텍스트를 같은 단어 id로 (리뷰 어휘에 없는 단어는 버린다)
    wid = {t: k for k, t in enumerate(load_review_vocab())}
    from src import features as feats
    rows, cols, vals = [], [], []
    for r, t in enumerate(feats.item_attr(enc, "text")):
        ids = [wid[x] for x in _TOK.findall(str(t).lower()) if x in wid]
        if ids:
            k_, n_ = np.unique(np.asarray(ids, np.int64), return_counts=True)
            rows.append(np.full(len(k_), r))
            cols.append(k_)
            vals.append(n_.astype(np.float32))
    M = sp.csr_matrix((np.log1p(np.concatenate(vals)), (np.concatenate(rows), np.concatenate(cols))), shape=(n_i, V))
    df_m = np.bincount(M.indices, minlength=V)
    M.data *= np.log(n_i / np.maximum(df_m[M.indices], 1)).astype(np.float32)
    M.data[(df_m[M.indices] < 2) | (df_m[M.indices] > 0.2 * n_i)] = 0.0
    M.eliminate_zeros()
    MT = _norm(M).T.tocsr()
    # 최근 구매 n_recent개
    d = pd.DataFrame({"u": enc.user_index(tr["user_id"]), "i": enc.item_index(tr["item_id"]),
                      "t": tr["timestamp"].to_numpy()}).sort_values(["u", "t"], kind="mergesort")
    rec = d.groupby("u").tail(n_recent)
    Xr = sp.csr_matrix((np.ones(len(rec), np.float32), (rec["u"], rec["i"])), shape=(n_u, n_i))
    Xr.data[:] = 1.0
    out = np.zeros((len(users), cand.shape[1], 4), np.float32)
    for s in range(0, len(users), batch):
        ub, cb = users[s:s + batch], cand[s:s + batch]
        rws = np.arange(len(ub))[:, None]
        Xu = Xr[ub]
        o = out[s:s + len(ub)]
        o[..., 0] = (Xu @ S).toarray()[rws, cb]
        owner = np.repeat(np.arange(len(ub)), np.diff(Xu.indptr))
        R = S[Xu.indices].tocoo()
        D = np.zeros((len(ub), n_i), np.float32)
        np.maximum.at(D, (owner[R.row], R.col), R.data)
        o[..., 1] = D[rws, cb]
        o[..., 2] = (Uv[ub] @ MT).toarray()[rws, cb]
        o[..., 3] = u_terms[ub][:, None]
    return out.reshape(-1, 4), ["rv_rec_sum", "rv_rec_max", "ut_meta", "u_terms"]


def rvd_features(tr, enc, users, cand, batch=256, chunk=2048):
    """텍스트 유사도를 top-k로 자르지 않은 것 (docs/개선안_03.md 7장). 그 split의 train 리뷰만 쓴다.

    rv_sum / rv_max와 blend의 textsim은 아이템마다 top-50 이웃만 남긴 유사도라, 후보 행의 42%에서 rv_sum이 0이다
    (그 행에 정답의 25%가 있다). 여기서는 (유저가 산 아이템 j, 후보 c)의 코사인을 전부 계산해 모은다.
    rvd_max / rvd_mean / rvd_top3: 리뷰 TF-IDF (rv와 같은 아이템 문서)
    tdd_max / tdd_mean / tdd_top3: 상품 텍스트 TF-IDF (blend의 textsim field=text와 같은 정의)
    """
    from src.models.reviewsim import review_user_item
    from src.models.textsim import TextSim

    X = enc.matrix(tr).tocsr()
    n_i = X.shape[1]
    sims = []
    for M in (review_user_item(tr, enc)[0], TextSim(field="text")._tfidf(enc)):
        MT = M.T.tocsc()
        S = np.empty((n_i, n_i), np.float16)  # 아이템 2만 개 -> 약 0.8GB
        for s in range(0, n_i, chunk):
            S[s:s + chunk] = (M[s:s + chunk] @ MT).toarray()
        sims.append(S)
        del M, MT
    out = np.zeros((len(users), cand.shape[1], 6), np.float32)
    for s in range(0, len(users), batch):
        ub, cb = users[s:s + batch], cand[s:s + batch]
        Xu = X[ub]
        lens = np.diff(Xu.indptr)
        L = int(lens.max())
        mask = np.arange(L)[None, :] < lens[:, None]
        pad = np.zeros((len(ub), L), np.int64)
        pad[mask] = Xu.indices
        o = out[s:s + len(ub)]
        for m, S in enumerate(sims):
            V = S[pad[:, :, None], cb[:, None, :]].astype(np.float32)  # (유저, 구매 아이템, 후보)
            V[~mask] = -1.0
            o[..., 3 * m] = V.max(axis=1)
            o[..., 3 * m + 1] = np.where(mask[:, :, None], V, 0.0).sum(axis=1) / lens[:, None]
            k3 = min(3, L)
            o[..., 3 * m + 2] = np.maximum(-np.partition(-V, k3 - 1, axis=1)[:, :k3], 0.0).mean(axis=1)
    return out.reshape(-1, 6), ["rvd_max", "rvd_mean", "rvd_top3", "tdd_max", "tdd_mean", "tdd_top3"]


def uk_features(tr, enc, users, cand, batch=1024, ks=(50, 200)):
    """유저-유저 협업 이웃 (docs/개선안_03.md 11장): 구매 목록이 비슷한 유저(코사인 top-k)가 후보를 샀는가.
    nb3/nb10은 리뷰 파일에서 가까이 등장한 유저(Ordering Artifact)이고, 이것은 파일 순서와 무관한 이웃이다.
    blend의 CF 점수(EASE 계열, ItemKNN)는 모두 아이템-아이템이라 유저-유저 이웃은 아직 없다.

    uk50_sum / uk50_cnt / uk50_max: 가장 비슷한 50명 중 후보를 산 유저의 유사도 합 / 수 / 최대 유사도
    uk200_sum / uk200_frac: 200명으로 넓힌 유사도 합, 그것을 200명 유사도 합으로 나눈 비율
    """
    X = enc.matrix(tr).tocsr().astype(np.float32)
    X.data[:] = 1.0
    n_u, n_i = X.shape
    deg = np.asarray(X.sum(axis=1)).ravel()
    Xn = (sp.diags((1.0 / np.sqrt(np.maximum(deg, 1))).astype(np.float32)) @ X).tocsr()
    XnT = Xn.T.tocsr()
    k1, k2 = ks
    out = np.zeros((len(users), cand.shape[1], 5), np.float32)
    for s in range(0, len(users), batch):
        ub, cb = users[s:s + batch], cand[s:s + batch]
        b = len(ub)
        rows = np.arange(b)[:, None]
        Sb = (Xn[ub] @ XnT).toarray()
        Sb[np.arange(b), ub] = 0.0  # 자기 자신 제외
        nbr = np.argpartition(-Sb, k2, axis=1)[:, :k2]
        w = np.take_along_axis(Sb, nbr, axis=1)
        o_ = np.argsort(-w, axis=1, kind="stable")
        nbr, w = np.take_along_axis(nbr, o_, axis=1), np.take_along_axis(w, o_, axis=1)
        del Sb
        o = out[s:s + b]
        for j, (k, cols) in enumerate([(k1, (0, 1)), (k2, (3, None))]):
            r = np.repeat(np.arange(b), k)
            W = sp.csr_matrix((w[:, :k].ravel(), (r, nbr[:, :k].ravel())), shape=(b, n_u))
            o[..., cols[0]] = (W @ X).toarray()[rows, cb]
            if cols[1] is not None:
                Wc = sp.csr_matrix((np.ones(b * k, np.float32), (r, nbr[:, :k].ravel())), shape=(b, n_u))
                o[..., cols[1]] = (Wc @ X).toarray()[rows, cb]
        o[..., 4] = o[..., 3] / np.maximum(w.sum(axis=1), 1e-6)[:, None]
        # 50명 중 후보를 산 이웃의 최대 유사도
        R = X[nbr[:, :k1].ravel()]
        cnt = np.diff(R.indptr)
        owner = np.repeat(np.repeat(np.arange(b), k1), cnt)
        D = np.zeros((b, n_i), np.float32)
        np.maximum.at(D, (owner, R.indices), np.repeat(w[:, :k1].ravel(), cnt))
        o[..., 2] = D[rows, cb]
    return out.reshape(-1, 5), ["uk50_sum", "uk50_cnt", "uk50_max", "uk200_sum", "uk200_frac"]


def _gauss(sig):
    r = int(3 * sig)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    return (k / k.sum()).astype(np.float32)


def _share_feats(P, Q, users, cand, sigs, prefix, batch=1024):
    """P: 아이템 x 칸 count, Q: 유저 x 칸 count (csr). 칸을 가우시안 σ로 흐린 뒤 칸마다 아이템 점유율을 구하고,
    유저가 있는 칸들에서 본 후보의 점유율(평균, 평소 점유율 대비 log 배율, 최댓값)을 낸다."""
    from scipy.ndimage import convolve1d

    pop = P.sum(axis=1)
    g = np.maximum(pop / pop.sum(), 1e-12)
    out = np.zeros((len(users), cand.shape[1], 3 * len(sigs)), np.float32)
    names = []
    for j, sig in enumerate(sigs):
        Ps = convolve1d(P, _gauss(sig), axis=1, mode="constant")
        M = (Ps / np.maximum(Ps.sum(axis=0), 1e-6)[None, :]).astype(np.float32)  # 칸별 점유율
        MT = np.ascontiguousarray(M.T)
        for s in range(0, len(users), batch):
            ub, cb = users[s:s + batch], cand[s:s + batch]
            rows = np.arange(len(ub))[:, None]
            Qb = Q[ub]
            n = np.maximum(np.asarray(Qb.sum(axis=1)).ravel(), 1)[:, None]
            sh = (Qb @ MT)[rows, cb] / n
            o = out[s:s + len(ub)]
            o[..., 3 * j] = sh
            o[..., 3 * j + 1] = np.log(np.maximum(sh, 1e-12) / g[cb])
            lens = np.diff(Qb.indptr)
            L = max(int(lens.max()), 1)  # 묶음 안 유저가 모두 빈 칸이어도 동작하게 (vp)
            mask = np.arange(L)[None, :] < lens[:, None]
            pad = np.zeros((len(ub), L), np.int64)
            pad[mask] = Qb.indices
            V = np.where(mask[:, :, None], M[cb[:, None, :], pad[:, :, None]], 0.0)
            o[..., 3 * j + 2] = V.max(axis=1)
        names += [f"{prefix}{sig}_share", f"{prefix}{sig}_lift", f"{prefix}{sig}_max"]
        del Ps, M, MT
    return out.reshape(-1, out.shape[2]), names


def tk_features(tr, enc, users, cand, sigs=(4, 26)):
    """시간대 인기도 (docs/개선안_03.md 12장): 유저가 리뷰를 쓴 주(week)들에서 후보 아이템이 차지한 점유율.
    inwin(유저 활동 기간 전체의 판매 수)보다 촘촘하게, 유저가 실제로 활동한 시점에 팔리던 아이템인지 본다. σ=4, 26주."""
    u, i = enc.user_index(tr["user_id"]), enc.item_index(tr["item_id"])
    w = (tr["timestamp"].to_numpy() // (7 * DAY)).astype(np.int64)
    w -= w.min()
    n_u, n_i, W = len(enc.users), len(enc.items), int(w.max()) + 1
    P = np.zeros((n_i, W), np.float32)
    np.add.at(P, (i, w), 1)
    Q = sp.csr_matrix((np.ones(len(u), np.float32), (u, w)), shape=(n_u, W))
    Q.sum_duplicates()
    return _share_feats(P, Q, users, cand, sigs, "tk")


def pl_features(tr, enc, users, cand, sigs=(1, 5), bin_users=100):
    """파일 위치 넓은 범위 인기도 (12장): 리뷰 파일을 100명 단위 칸으로 나눠 유저 근처(σ=100, 500명)에서 후보의 점유율.
    +-10칸 이웃은 nb feature가 이미 본다. 유저마다 칸이 하나라 *_max는 *_share와 같다 (--drop으로 뺀다)."""
    u, i = enc.user_index(tr["user_id"]), enc.item_index(tr["item_id"])
    n_u, n_i = len(enc.users), len(enc.items)
    order = features.user_file_order(enc)
    pos = np.empty(n_u, np.int64)
    pos[order] = np.arange(n_u)
    b = pos // bin_users
    P = np.zeros((n_i, int(b.max()) + 1), np.float32)
    np.add.at(P, (i, b[u]), 1)
    Q = sp.csr_matrix((np.ones(n_u, np.float32), (np.arange(n_u), b)), shape=(n_u, P.shape[1]))
    return _share_feats(P, Q, users, cand, sigs, "pl")


def mf_features(tr, enc, users, cand, ks=(32, 128), batch=2048):
    """저차원 잠재요인 (12장): 인기도 정규화한 interaction 행렬의 PureSVD (차수 32, 128) 점수와 후보 안 순위.
    EASE·ItemKNN·CEASE 같은 아이템 이웃 모델과 다른 방식의 협업 신호."""
    from scipy.sparse.linalg import svds

    X = enc.matrix(tr).tocsr().astype(np.float32)
    X.data[:] = 1.0
    deg = np.asarray(X.sum(axis=0)).ravel()
    Xn = (X @ sp.diags((1.0 / np.sqrt(np.maximum(deg, 1))).astype(np.float32))).tocsr()
    _, _, Vt = svds(Xn, k=max(ks), random_state=0)
    Vt = Vt[::-1].astype(np.float32)  # 특이값 큰 순서
    out = np.zeros((len(users), cand.shape[1], 2 * len(ks)), np.float32)
    names = []
    for j, k in enumerate(ks):
        V = np.ascontiguousarray(Vt[:k].T)
        for s in range(0, len(users), batch):
            ub, cb = users[s:s + batch], cand[s:s + batch]
            sc = np.einsum("bk,bnk->bn", Xn[ub] @ V, V[cb])
            o = out[s:s + len(ub)]
            o[..., 2 * j] = sc
            o[..., 2 * j + 1] = np.argsort(np.argsort(-sc, axis=1, kind="stable"), axis=1)
        names += [f"mf{k}", f"mf{k}_rank"]
    return out.reshape(-1, out.shape[2]), names


def nbs_features(tr, enc, users, cand, D=10):
    """파일 이웃을 왼쪽/오른쪽으로 나눠 센다 (docs/개선안_03.md 12장, Ordering Artifact의 '무리' 구조).

    기본 feature nb1/nb3/nb10은 양쪽 합이라, 같은 상품 근처에서 발견된 무리 한가운데 있는 유저(양쪽에 보유자)와
    무리 끝에 있는 유저(한쪽에만 보유자)를 구분하지 못한다.
    nbL{d}/nbR{d}: 왼쪽/오른쪽 d칸 안 보유자 수, runL/runR: 바로 옆부터 이어진 보유자 수 (빈칸 1개까지 허용),
    two3/two10/two_run: 양쪽 중 적은 쪽, u_ovL/u_ovR: 유저가 왼쪽/오른쪽 바로 옆 유저와 겹치는 아이템 수
    """
    X = enc.matrix(tr).tocsr()
    n_u, n_i = X.shape
    order = features.user_file_order(enc)
    pos = np.empty(n_u, np.int64)
    pos[order] = np.arange(n_u)
    coo = X.tocoo()
    keys = np.sort(coo.row.astype(np.int64) * n_i + coo.col)

    def has(v, items):
        q = v.astype(np.int64)[:, None] * n_i + items
        idx = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
        return keys[idx] == q

    p = pos[users]
    shape = cand.shape
    f = {}
    for side, sgn in (("L", -1), ("R", 1)):
        cnt = np.zeros(shape, np.float32)
        run = np.zeros(shape, np.float32)
        alive = np.ones(shape, bool)  # 아직 무리가 이어지는 중
        miss = np.zeros(shape, np.int8)  # 연속으로 비어 있는 칸 수
        for d in range(1, D + 1):
            q = p + sgn * d
            ok = (q >= 0) & (q < n_u)
            hit = has(order[np.clip(q, 0, n_u - 1)], cand) & ok[:, None]
            cnt += hit
            run += hit & alive
            miss = np.where(hit, 0, miss + 1).astype(np.int8)
            alive &= miss < 2
            if d in (1, 3, 10):
                f[f"nb{side}{d}"] = cnt.copy()
        f[f"run{side}"] = run
    f["two3"] = np.minimum(f["nbL3"], f["nbR3"])
    f["two10"] = np.minimum(f["nbL10"], f["nbR10"])
    f["two_run"] = np.minimum(f["runL"], f["runR"])
    a, b = order[:-1], order[1:]  # b가 a의 오른쪽 이웃
    ov = np.asarray(X[a].multiply(X[b]).sum(axis=1)).ravel().astype(np.float32)
    ovL, ovR = np.zeros(n_u, np.float32), np.zeros(n_u, np.float32)
    ovR[a], ovL[b] = ov, ov
    f["u_ovL"] = np.broadcast_to(ovL[users][:, None], shape)
    f["u_ovR"] = np.broadcast_to(ovR[users][:, None], shape)
    names = list(f)
    return np.stack([np.asarray(f[n], np.float32).reshape(-1) for n in names], axis=1), names


def _review_flags():
    """train_reviews.jsonl의 verified_purchase, helpful_vote. 리뷰 파일은 train.csv와 행 순서가 달라 (user_id, item_id)로 합친다."""
    path = data.PROCESSED / "review_flags_v1.pkl"
    if path.exists():
        return pd.read_pickle(path)
    rows = []
    with open(data.RAW / "train_reviews.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rows.append((d["user_id"], d["item_id"], bool(d.get("verified_purchase")), int(d.get("helpful_vote") or 0)))
    rv = pd.DataFrame(rows, columns=["user_id", "item_id", "verified", "helpful"])
    rv.to_pickle(path)
    return rv


def vp_features(tr, enc, users, cand, sigs=(2, 8)):
    """구매 인증 없는 리뷰 (docs/개선안_03.md 13장). 그 split의 train 리뷰만 쓴다.

    미인증 리뷰(전체의 10.2%)는 일부 유저와 일부 아이템에 몰려 있다 (체험단 리뷰로 보인다). seed 42 split에서
    미인증 비율이 0.5 넘는 유저는 정답 아이템의 미인증 비율이 평균 0.60, 미인증 리뷰가 없는 유저는 0.06이다.
    vp_u / vp_i: 유저 / 아이템 리뷰 중 미인증 비율, vp_x: 둘의 곱, vp_ucnt / vp_icnt: 미인증 리뷰 수 (log1p)
    hv_u / hv_i: 유저 / 아이템 리뷰의 helpful_vote 평균 (log1p)
    vt{σ}_share / _lift / _max: 유저가 미인증 리뷰를 쓴 주마다 미인증 리뷰 중 후보가 차지한 점유율 (tk와 같은 계산).
      미인증 리뷰가 없는 유저는 NaN
    """
    t = tr[["user_id", "item_id", "timestamp"]].merge(_review_flags(), on=["user_id", "item_id"], how="left")
    assert len(t) == len(tr) and t["verified"].notna().all(), "train 행과 리뷰 key가 맞지 않음"
    u, i = enc.user_index(t["user_id"]), enc.item_index(t["item_id"])
    unv = ~t["verified"].to_numpy(bool)
    hv = np.log1p(t["helpful"].to_numpy(np.float64))
    n_u, n_i = len(enc.users), len(enc.items)
    cu, ci = np.bincount(u, minlength=n_u), np.bincount(i, minlength=n_i)
    uu, ui = np.bincount(u, weights=unv, minlength=n_u), np.bincount(i, weights=unv, minlength=n_i)
    vpu, vpi = uu / np.maximum(cu, 1), ui / np.maximum(ci, 1)
    shape = cand.shape
    f = {"vp_u": np.broadcast_to(vpu[users][:, None], shape), "vp_i": vpi[cand]}
    f["vp_x"] = f["vp_u"] * f["vp_i"]
    f["vp_ucnt"] = np.broadcast_to(np.log1p(uu)[users][:, None], shape)
    f["vp_icnt"] = np.log1p(ui)[cand]
    f["hv_u"] = np.broadcast_to((np.bincount(u, weights=hv, minlength=n_u) / np.maximum(cu, 1))[users][:, None], shape)
    f["hv_i"] = (np.bincount(i, weights=hv, minlength=n_i) / np.maximum(ci, 1))[cand]
    F = np.stack([np.asarray(v, np.float32).reshape(-1) for v in f.values()], axis=1)
    w = (t["timestamp"].to_numpy() // (7 * DAY)).astype(np.int64)
    w -= w.min()
    P = np.zeros((n_i, int(w.max()) + 1), np.float32)
    np.add.at(P, (i[unv], w[unv]), 1)
    Q = sp.csr_matrix((np.ones(int(unv.sum()), np.float32), (u[unv], w[unv])), shape=(n_u, P.shape[1]))
    Q.sum_duplicates()
    Fv, nv = _share_feats(P, Q, users, cand, sigs, "vt")
    Fv = Fv.reshape(len(users), shape[1], -1)
    Fv[uu[users] == 0] = np.nan
    return np.hstack([F, Fv.reshape(F.shape[0], -1)]), list(f) + nv


def _date_first_available():
    """item_meta details의 'Date First Available' (ms, item_id index). 1995~2023 밖의 값(1969, 2100 등)은 NaN."""
    path = data.PROCESSED / "item_dfa_v1.pkl"
    if path.exists():
        return pd.read_pickle(path)
    ids, vals = [], []
    with open(data.RAW / "item_meta.jsonl", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            det = m.get("details") if isinstance(m.get("details"), dict) else {}
            ids.append(m["item_id"])
            vals.append(det.get("Date First Available"))
    s = pd.Series(vals, index=ids, dtype=object)
    d = pd.to_datetime(s, format="%B %d, %Y", errors="coerce")
    rest = d.isna() & s.notna()
    if rest.any():
        d[rest] = pd.to_datetime(s[rest], errors="coerce", format="mixed")
    d = d.where((d >= "1995-01-01") & (d <= "2023-12-31"))
    out = ((d - pd.Timestamp(0)).dt.total_seconds() * 1000).astype(np.float64)
    out.to_pickle(path)
    return out


def dfa_features(tr, enc, users, cand):
    """상품 등록일 'Date First Available' (docs/개선안_03.md 13장). 개선안_01은 train 첫 판매 시점과 정보가 겹친다고 보고
    보류했다. 단위는 년, 등록일이 없으면 NaN.
    dfa_minus_ulast / _ufirst / _umed: 등록일 - 유저 리뷰 시각 (마지막, 처음, 중앙값),
    ifirst_minus_dfa: 아이템의 train 첫 리뷰 - 등록일 (등록 후 리뷰가 늦게 붙은 상품)"""
    dfa = _date_first_available().reindex(enc.items).to_numpy(np.float64)
    u, i = enc.user_index(tr["user_id"]), enc.item_index(tr["item_id"])
    t = tr["timestamp"].to_numpy(np.float64)
    n_u, n_i = len(enc.users), len(enc.items)
    ut = {h: _agg(t, u, h, n_u)[users][:, None] for h in ("min", "median", "max")}
    dc = dfa[cand]
    f = {"dfa_minus_ulast": (dc - ut["max"]) / YEAR, "dfa_minus_ufirst": (dc - ut["min"]) / YEAR,
         "dfa_minus_umed": (dc - ut["median"]) / YEAR, "ifirst_minus_dfa": (_agg(t, i, "min", n_i)[cand] - dc) / YEAR}
    return np.stack([np.asarray(v, np.float32).reshape(-1) for v in f.values()], axis=1), list(f)


def _puresvd(tr, enc, k):
    """mf_features와 같은 행렬(인기도 정규화)의 PureSVD -> (Xn, Vt). Vt는 특이값 큰 순서."""
    from scipy.sparse.linalg import svds

    X = enc.matrix(tr).tocsr().astype(np.float32)
    X.data[:] = 1.0
    deg = np.asarray(X.sum(axis=0)).ravel()
    Xn = (X @ sp.diags((1.0 / np.sqrt(np.maximum(deg, 1))).astype(np.float32))).tocsr()
    _, s, Vt = svds(Xn, k=k, random_state=0)
    return Xn, Vt[np.argsort(-s)].astype(np.float32)


def mfx_features(tr, enc, users, cand, ks=(256, 512), batch=512):
    """PureSVD 차수를 mf(32, 128)보다 높인 것 (docs/개선안_03.md 13장). mf128이 mf32보다 중요해서 더 높은 차수를 본다."""
    Xn, Vt = _puresvd(tr, enc, max(ks))
    out = np.zeros((len(users), cand.shape[1], 2 * len(ks)), np.float32)
    names = []
    for j, k in enumerate(ks):
        V = np.ascontiguousarray(Vt[:k].T)
        for s in range(0, len(users), batch):
            ub, cb = users[s:s + batch], cand[s:s + batch]
            sc = np.einsum("bk,bnk->bn", Xn[ub] @ V, V[cb])
            o = out[s:s + len(ub)]
            o[..., 2 * j] = sc
            o[..., 2 * j + 1] = np.argsort(np.argsort(-sc, axis=1, kind="stable"), axis=1)
        names += [f"mf{k}", f"mf{k}_rank"]
    return out.reshape(-1, out.shape[2]), names


def nbm_features(tr, enc, users, cand, k=128, wins=(1, 3, 10), batch=2048):
    """파일 이웃의 잠재요인 취향 (docs/개선안_03.md 13장, Ordering Artifact x PureSVD).

    nb1/nb3/nb10은 이웃이 후보 그 자체를 샀는지 센다. 여기서는 파일 위치 +-W칸 이웃(자기 자신 제외)이 산 아이템들의
    잠재요인 합과 후보의 내적을 본다 (이웃이 산 것과 비슷한 아이템). nbm1, nbm3, nbm10, nbm10_rank
    """
    Xn, Vt = _puresvd(tr, enc, k)
    V = np.ascontiguousarray(Vt.T)
    A = np.asarray(Xn @ V, dtype=np.float64)  # 유저 x k
    order = features.user_file_order(enc)
    n_u = len(order)
    assert n_u == A.shape[0], "파일 순서에 없는 유저가 있음"
    Ao = A[order]
    cs = np.vstack([np.zeros((1, k)), np.cumsum(Ao, axis=0)])
    p = np.arange(n_u)
    out = np.zeros((len(users), cand.shape[1], len(wins) + 1), np.float32)
    for j, W in enumerate(wins):
        S = cs[np.minimum(p + W + 1, n_u)] - cs[np.maximum(p - W, 0)] - Ao  # 파일 순서 기준, 자기 자신 제외
        Su = np.empty((n_u, k), np.float32)
        Su[order] = S
        for s in range(0, len(users), batch):
            ub, cb = users[s:s + batch], cand[s:s + batch]
            sc = np.einsum("bk,bnk->bn", Su[ub], V[cb])
            out[s:s + len(ub), :, j] = sc
            if j == len(wins) - 1:
                out[s:s + len(ub), :, -1] = np.argsort(np.argsort(-sc, axis=1, kind="stable"), axis=1)
    return out.reshape(-1, out.shape[2]), [f"nbm{W}" for W in wins] + [f"nbm{wins[-1]}_rank"]


def cq_features(tr, enc, users, cand):
    """후보 목록 빈도: 이 아이템이 다른 유저들의 후보 목록에 몇 번 올랐나 (docs/개선안_03.md 13장).

    test는 유저마다 interaction의 20%를 무작위로 뗀 것이라, 아이템의 정답 수는 train 판매 수에 거의 비례한다.
    협업 모델이 판매 수보다 훨씬 많은 유저에게 추천하는 아이템은 후보 한 번당 정답일 확률이 낮다.
    유저 한 명씩 보는 재정렬은 다른 유저의 후보 목록을 모르므로, 아이템마다 판매 수와 후보 등장 수의 비를 준다.
    cand는 그 split(또는 제출) 유저 전체의 blend 후보 (blend 점수 순서).
    cq20 / cq100: blend 상위 20 / 100개 후보에 이 아이템을 둔 유저 수 (log1p)
    cq20_ratio / cq100_ratio / cqw_ratio: log(판매 점유율 / 후보 등장 점유율). w는 순위 가중 1/log2(순위+2)
    """
    n_i = len(enc.items)
    pop = np.bincount(enc.item_index(tr["item_id"]), minlength=n_i).astype(np.float64)
    ps = pop / pop.sum()
    f = {}
    for K in (20, 100):
        c = np.bincount(cand[:, :K].ravel(), minlength=n_i).astype(np.float64)
        f[f"cq{K}"] = np.log1p(c)[cand]
        f[f"cq{K}_ratio"] = np.log((ps + 1e-9) / (c / c.sum() + 1e-9))[cand]
    w = np.broadcast_to(1.0 / np.log2(np.arange(cand.shape[1]) + 2.0), cand.shape)
    c = np.bincount(cand.ravel(), weights=w.ravel(), minlength=n_i)
    f["cqw_ratio"] = np.log((ps + 1e-9) / (c / c.sum() + 1e-9))[cand]
    return np.stack([np.asarray(v, np.float32).reshape(-1) for v in f.values()], axis=1), list(f)


def _emb_features(tr, enc, users, cand, fname, okname, prefix, script, batch=256):
    """아이템 임베딩(item_id 순서, L2 정규화)으로 본 후보와 유저 구매 아이템의 유사도 4개.
    {p}_max / {p}_top3: 구매 아이템들과의 코사인 최댓값 / 상위 3개 평균, {p}_mean: 구매 아이템 평균 벡터와의 코사인,
    {p}_cnt8: 코사인 0.8 이상인 구매 아이템 수. 임베딩이 없는 아이템은 계산에서 빼고, 후보에 없으면 NaN."""
    path = data.ROOT / "data" / "external" / fname
    if not path.exists():
        raise FileNotFoundError(f"{path} 없음: {script} 결과를 data/external/에 넣는다 (kaggle/README.md)")
    E = np.load(path).astype(np.float32)
    ok_path = path.with_name(okname) if okname else None
    ok = np.load(ok_path) if ok_path is not None and ok_path.exists() else np.linalg.norm(E, axis=1) > 0
    # Encoder의 아이템 순서(enc.items)로 맞춘다 (파일은 item_id 순서)
    E, ok = E[enc.items.to_numpy()], ok[enc.items.to_numpy()]
    X = enc.matrix(tr).tocsr()
    out = np.full((len(users), cand.shape[1], 4), np.nan, np.float32)
    for s in range(0, len(users), batch):
        ub, cb = users[s:s + batch], cand[s:s + batch]
        Xu = X[ub]
        lens = np.diff(Xu.indptr)
        L = int(lens.max())
        pad = np.zeros((len(ub), L), np.int64)
        mask = np.arange(L)[None, :] < lens[:, None]
        pad[mask] = Xu.indices
        mask &= ok[pad]
        Eu = E[pad]  # b x L x d
        C = np.einsum("bld,bnd->bln", Eu, E[cb])
        Cm = np.where(mask[:, :, None], C, -np.inf)
        o = out[s:s + len(ub)]
        o[..., 0] = Cm.max(axis=1)
        top = -np.sort(-Cm, axis=1)[:, :3]  # 구매 아이템이 3개보다 적으면 -inf가 섞인다
        fin = np.isfinite(top)
        o[..., 1] = np.where(fin, top, 0.0).sum(axis=1) / np.maximum(fin.sum(axis=1), 1)
        mu = (Eu * mask[:, :, None]).sum(axis=1)
        mu /= np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-8)
        o[..., 2] = np.einsum("bd,bnd->bn", mu, E[cb])
        o[..., 3] = ((C >= 0.8) & mask[:, :, None]).sum(axis=1)
        bad = ~ok[cb] | (mask.sum(axis=1) == 0)[:, None]
        o[bad] = np.nan
    return out.reshape(-1, 4), [f"{prefix}_max", f"{prefix}_top3", f"{prefix}_mean", f"{prefix}_cnt8"]


def im_features(tr, enc, users, cand):
    """상품 대표 이미지 유사도 (12장). data/external/image_emb.npy, image_ok.npy (kaggle/image_embed_gpu.py)."""
    return _emb_features(tr, enc, users, cand, "image_emb.npy", "image_ok.npy", "im", "kaggle/image_embed_gpu.py")


def te_features(tr, enc, users, cand):
    """상품 텍스트 문장 임베딩 유사도. data/external/text_emb.npy (kaggle/text_embed_gpu.py).
    blend component로는 떨어졌지만(개선안_01 1-2) 재정렬 feature로는 시험하지 않았다."""
    return _emb_features(tr, enc, users, cand, "text_emb.npy", None, "te", "kaggle/text_embed_gpu.py")


EXTRA_FN = {"sd": sd_features, "rv": rv_features, "rv2": rv2_features, "rvd": rvd_features, "uk": uk_features,
            "tk": tk_features, "pl": pl_features, "mf": mf_features, "nbs": nbs_features,
            "vp": vp_features, "dfa": dfa_features, "mfx": mfx_features, "nbm": nbm_features, "cq": cq_features,
            "im": im_features, "te": te_features}
EXTRA_V = 1  # 추가 feature 계산을 바꾸면 올린다 (캐시 파일 이름에 들어감)


def extra_block(groups, tag, seed, N, df, enc, cand, users, nested_of=None):
    """추가 feature 묶음을 split마다 따로 계산해 캐시한다. seed="full"이면 train 전체(제출용)."""
    blocks, names = [np.zeros((cand.size, 0), np.float32)], []
    nest = f"_nest{nested_of}" if nested_of is not None else ""
    for g in groups:
        path = CACHE / f"{tag}_N{N}_x{g}{EXTRA_V}{nest}_s{seed}.npz"
        if path.exists():
            z = np.load(path, allow_pickle=True)
            Fx, nx = z["F"], list(z["names"])
        else:
            t = time.time()
            if seed == "full":
                tr = df
            else:
                d = df if nested_of is None else get_split(df, **{**DEFAULTS["split"], "seed": nested_of})[0]
                tr = get_split(d, **{**DEFAULTS["split"], "seed": seed})[0]
            Fx, nx = EXTRA_FN[g](tr, enc, users, cand)
            np.savez(path, F=Fx, names=np.array(nx))
            print(f"  [extra {g}, seed {seed}] {Fx.shape} ({time.time() - t:.0f}s)", flush=True)
        blocks.append(Fx)
        names += nx
    return np.hstack(blocks), names


def train_part(F, Fx, y, N, objective, neg_rate, rng):
    """학습에 쓸 행만 메모리에 남긴다. lambdarank는 정답이 있는 유저(그룹)만 (정답 없는 그룹은 gradient 0),
    binary는 오답을 neg_rate만큼 샘플링 (유저 안 점수 순위는 그대로)."""
    if objective in RANKING:
        ur = np.flatnonzero(y.sum(axis=1) > 0)
        rows = (ur[:, None] * N + np.arange(N)).ravel()
    else:
        yr = y.ravel()
        rows = np.arange(len(yr)) if neg_rate >= 1.0 else np.flatnonzero((yr > 0) | (rng.random(len(yr)) < neg_rate))
    return {"F": np.hstack([F[rows], Fx[rows]]), "y": y.ravel()[rows], "u": rows // N}


def gather(tparts, seeds, user_mask, keep, objective, N):
    """여러 split의 학습 행 중 user_mask 유저의 행만 모은다."""
    Fs, ys, group = [], [], []
    for s in seeds:
        p = tparts[s]
        sel = user_mask[p["u"]]
        Fs.append(p["F"][sel][:, keep])
        ys.append(p["y"][sel])
        if objective in RANKING:
            group += [N] * int(sel.sum() // N)
    return np.vstack(Fs), np.concatenate(ys), (group or None)


def partition(n_users, K, seed):
    """유저 K묶음과 early stopping 유저(10%). seed 0은 docs/개선안_01.md의 결과와 같은 나누기."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, K, n_users), rng.random(n_users) < 0.1


def user_hits(pred, cand, y, k=20):
    order = np.argsort(-pred.reshape(cand.shape), axis=1, kind="stable")[:, :k]
    return np.take_along_axis(y, order, axis=1).sum(axis=1).astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[42],
                    help="평가 split. 여러 개면 각 seed를 차례로 평가 split으로 두고, 나머지 split 전체(train-seeds + 다른 "
                         "평가 seed)로 학습해 평균한다. 학습 split 수는 같게 유지된다")
    ap.add_argument("--eval-seed", type=int, default=None, help=argparse.SUPPRESS)  # 이전 명령 호환
    ap.add_argument("--extra", default="", help="추가 feature 묶음 (쉼표 구분). sd: 같은 날 동시구매, rv: 리뷰 본문 (개선안_03)")
    ap.add_argument("--bags", type=int, default=1,
                    help="유저 묶음 나누기와 LightGBM seed만 바꿔 B번 학습하고 예측을 평균 (같은 모델의 분산 줄이기)")
    ap.add_argument("--seed", type=int, default=0, help="유저 묶음 나누기와 LightGBM의 seed (bag b는 seed + b)")
    ap.add_argument("--compare", default=None, help="이 run id와 같은 평가 split에서 유저별 적중 차이와 표준오차를 출력")
    ap.add_argument("--cands", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--neg-rate", type=float, default=1.0,
                    help="학습 시 오답 후보를 이 비율만 사용 (binary). 유저 안 점수 순위는 그대로라 속도만 빨라짐")
    ap.add_argument("--objective", default="binary", choices=["binary", *RANKING],
                    help="rank_xendcg: LightGBM의 cross-entropy NDCG 근사 (lambdarank보다 빠르고 학습이 덜 흔들림)")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--min-leaf", type=int, default=300)
    ap.add_argument("--folds", type=int, default=2,
                    help="유저를 K묶음으로 나눠, 묶음 k는 그 유저를 학습에 쓰지 않은 모델로만 평가/제출 (외우기 누출 방지)")
    ap.add_argument("--drop", default="", help="뺄 feature 이름 (쉼표 구분)")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--build-only", type=int, nargs="*", default=None,
                    help="이 seed들의 feature 캐시만 만들고 끝낸다 (여러 프로세스로 나눠 만들 때)")
    ap.add_argument("--nested-of", type=int, default=None,
                    help="학습 split을 이 seed split의 train 안에서 다시 나눈다 (feature 분포 차이 시뮬레이션)")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tag = __import__("pathlib").Path(args.config).stem
    N, k, K = args.cands, 20, args.folds
    t0 = time.time()

    df = data.load_train()
    test_users = data.load_test_users()
    enc = data.Encoder(df, test_users)
    extras = [g for g in args.extra.split(",") if g]
    if args.build_only is not None:  # --extra를 주면 추가 feature 캐시도 만든다
        for s in args.build_only:
            cand, _, _, u_s, _, _ = split_features(cfg, tag, s, N, df, enc, test_users, nested_of=args.nested_of)
            extra_block(extras, tag, s, N, df, enc, cand, u_s, nested_of=args.nested_of)
        return
    if args.nested_of is not None and args.submit:
        raise SystemExit("--nested-of는 검증 전용 (--submit과 같이 쓰지 않음)")
    eval_seeds = [args.eval_seed] if args.eval_seed is not None else args.eval_seeds
    # 평가 split마다 나머지 split 전체로 학습한다. --nested-of면 평가 split은 nested가 아니므로 학습에 쓰지 않는다.
    pool = list(dict.fromkeys([*args.train_seeds, *eval_seeds]))
    train_seeds_of = {e: (list(args.train_seeds) if args.nested_of is not None else [s for s in pool if s != e])
                      for e in eval_seeds}
    rng_load = np.random.default_rng(1)
    tparts, eparts, users, names = {}, {}, None, None
    for s in pool:
        loads = []
        if s in args.train_seeds:
            loads.append(args.nested_of)
        if s in eval_seeds and (args.nested_of is not None or not loads):
            loads.append(None)
        for nest in dict.fromkeys(loads):
            cand, F, y, u_s, nm, gt_n = split_features(cfg, tag, s, N, df, enc, test_users, nested_of=nest)
            Fx, nx = extra_block(extras, tag, s, N, df, enc, cand, u_s, nested_of=nest)
            if users is None:
                users, names = u_s, nm + nx
            assert (u_s == users).all() and nm + nx == names, "split마다 유저 순서와 feature가 같아야 함"
            if s in eval_seeds and nest is None:
                eparts[s] = {"cand": cand, "F": F, "Fx": Fx, "y": y, "gt_n": gt_n}
            if s in args.train_seeds and nest == args.nested_of or args.nested_of is None:
                tparts[s] = train_part(F, Fx, y, N, args.objective, args.neg_rate, rng_load)
            del F, Fx
    drop = [d for d in args.drop.split(",") if d]
    keep = [j for j, n in enumerate(names) if n not in drop]
    names_k = [names[j] for j in keep]
    n_users = len(users)
    n_base = len(names) - (eparts[eval_seeds[0]]["Fx"].shape[1])

    params = {**PARAMS, "learning_rate": args.lr, "num_leaves": args.leaves, "min_data_in_leaf": args.min_leaf}
    if args.objective == "lambdarank":
        params.update(objective="lambdarank", metric="ndcg", ndcg_eval_at=[20], lambdarank_truncation_level=40)
    elif args.objective == "rank_xendcg":
        params.update(objective="rank_xendcg", metric="ndcg", ndcg_eval_at=[20])
    # 같은 유저의 (유저, 아이템) 정답 쌍이 여러 split에 나오므로, 평가 유저는 학습에서 완전히 뺀다.
    # early stopping 유저도 모든 split에서 학습에서 뺀다.
    run_id = make_run_id("rerank2", f"N{N}")
    best_iters, imp, per_seed, blend_seed = [], np.zeros(len(names_k)), {}, {}
    for e in eval_seeds:
        ep = eparts[e]
        den = np.minimum(ep["gt_n"], k).sum()
        pred = np.zeros(ep["cand"].size, np.float64)
        for b in range(args.bags):
            fold, es_flag = partition(n_users, K, args.seed + b)
            prm = {**params, "seed": args.seed + b}
            for f in range(K):
                Ftr, ytr, gtr = gather(tparts, train_seeds_of[e], (fold != f) & ~es_flag, keep, args.objective, N)
                Fes, yes, ges = gather(tparts, train_seeds_of[e], (fold != f) & es_flag, keep, args.objective, N)
                dtr = lgb.Dataset(Ftr, ytr, group=gtr, feature_name=names_k, free_raw_data=True)
                des = lgb.Dataset(Fes, yes, group=ges, reference=dtr, feature_name=names_k, free_raw_data=True)
                model = lgb.train(prm, dtr, num_boost_round=args.rounds, valid_sets=[des],
                                  callbacks=[lgb.early_stopping(100, verbose=False)])
                rows = np.flatnonzero(np.repeat(fold == f, N))
                Xe = np.hstack([ep["F"][rows], ep["Fx"][rows]])[:, keep]
                pred[rows] += model.predict(Xe, num_iteration=model.best_iteration) / args.bags
                best_iters.append(model.best_iteration)
                imp += model.feature_importance("gain")
                print(f"  [eval {e}] bag {b} fold {f}: train rows {len(ytr)} (pos {int(ytr.sum())}), "
                      f"best_iter {model.best_iteration} ({time.time() - t0:.0f}s)", flush=True)
                del Ftr, ytr, Fes, yes, dtr, des, Xe
        hits = user_hits(pred, ep["cand"], ep["y"], k)
        per_seed[e] = float(hits.sum() / den)
        blend_seed[e] = float(ep["y"][:, :k].sum() / den)
        np.save(CACHE / f"hits_{run_id}_s{e}.npy", hits)
        np.save(CACHE / (f"pred_{run_id}_eval.npy" if e == 42 else f"pred_{run_id}_eval_s{e}.npy"),
                pred.astype(np.float32))  # 앙상블 평가용 (scripts/rerank_ens.py는 seed 42)
        print(f"[eval seed {e}, {K}-fold by user, {args.bags} bag] Recall@{k}: blend {blend_seed[e]:.5f} -> "
              f"rerank {per_seed[e]:.5f} ({time.time() - t0:.0f}s)", flush=True)
    r_mean = float(np.mean(list(per_seed.values())))
    imp = pd.Series(imp, index=names_k).sort_values(ascending=False)
    print(f"\nRecall@{k} by eval seed: " + ", ".join(f"{e}: {r:.5f}" for e, r in per_seed.items())
          + f" | mean {r_mean:.5f} (blend {np.mean(list(blend_seed.values())):.5f}), best_iter {best_iters}")
    print("top features (gain): " + ", ".join(f"{n} {v / imp.sum():.3f}" for n, v in imp.head(15).items()))
    print(f"run id: {run_id}")
    if args.compare:
        diffs, ses = [], []
        for e in eval_seeds:
            ref = CACHE / f"hits_{args.compare}_s{e}.npy"
            if not ref.exists():
                print(f"  compare: {ref.name} 없음")
                continue
            d = np.load(CACHE / f"hits_{run_id}_s{e}.npy").astype(np.float64) - np.load(ref)
            den = np.minimum(eparts[e]["gt_n"], k).sum()
            diffs.append(d.sum() / den)
            ses.append(d.std() * np.sqrt(len(d)) / den)
            print(f"  vs {args.compare} [seed {e}]: {diffs[-1]:+.5f} (짝지은 표준오차 {ses[-1]:.5f})")
        if diffs:
            m, se = np.mean(diffs), np.sqrt(np.sum(np.square(ses))) / len(ses)
            print(f"  vs {args.compare} [평균]: {m:+.5f} ± {se:.5f} (z={m / se:+.2f}, split 사이 독립 가정)")
    experiments.append(run_id, "valid", "rerank2",
                       {"config": args.config, "cands": N, "train_seeds": args.train_seeds, "eval_seeds": eval_seeds,
                        "per_seed": {str(e): round(r, 5) for e, r in per_seed.items()}, "folds": K,
                        "bags": args.bags, "seed": args.seed, "extra": extras, "best_iter": best_iters,
                        "objective": args.objective, "neg_rate": args.neg_rate, "lr": args.lr, "leaves": args.leaves,
                        "min_leaf": args.min_leaf, "drop": drop, "feat_v": FEAT_V,
                        "blend_valid": round(float(np.mean(list(blend_seed.values()))), 5)},
                       "random", r_mean, args.note)
    (data.OUTPUTS / "tune").mkdir(parents=True, exist_ok=True)
    imp.to_csv(data.OUTPUTS / "tune" / f"{run_id}_importance.csv", header=["gain"])

    if not args.submit:
        return
    # 제출: 평가 split까지 모든 split을 쓰되, 유저 묶음 k의 test 추천은 그 유저를 학습에 쓰지 않은 모델로 만든다
    # (같은 유저로 학습하면 test 정답이 학습 split에서 '오답'으로 외워져 불리해짐).
    n_iter = int(np.mean(best_iters) * 1.1)
    models = []
    for b in range(args.bags):  # 최종 모델을 먼저 학습하고 split feature를 지운 뒤 test feature를 만든다 (메모리)
        fold, _ = partition(n_users, K, args.seed + b)
        for f in range(K):
            Ftr, ytr, gtr = gather(tparts, pool, fold != f, keep, args.objective, N)
            models.append((fold, f, lgb.train({**params, "seed": args.seed + b},
                                              lgb.Dataset(Ftr, ytr, group=gtr, feature_name=names_k),
                                              num_boost_round=n_iter)))
            print(f"  final bag {b} fold {f}: {len(pool)} splits, {n_iter} rounds ({time.time() - t0:.0f}s)", flush=True)
            del Ftr, ytr
    del tparts, eparts, ep, pred
    tu = enc.user_index(test_users)
    full_path = CACHE / f"{tag}_N{N}_f{FEAT_V}_full.npz"
    if full_path.exists():
        z = np.load(full_path, allow_pickle=True)
        cand, F = z["cand"], z["F"]
    else:
        fb = FeatureBuilder(cfg, enc.matrix(df), df, enc, "full")
        cand, F, _ = build(fb, tu, N)
        del fb
        np.savez(full_path, cand=cand.astype(np.int32), F=F)
    assert F.shape[1] == n_base, "train 전체 feature 캐시의 열 수가 split 캐시와 다름"
    Fx, _ = extra_block(extras, tag, "full", N, df, enc, cand, tu)
    pred = np.zeros(cand.shape, np.float64)
    tu_pos = np.searchsorted(users, tu)
    for fold, f, model in models:
        sel = fold[tu_pos] == f
        rows = np.flatnonzero(np.repeat(sel, N))
        pred[sel] += model.predict(np.hstack([F[rows], Fx[rows]])[:, keep]).reshape(-1, N) / args.bags
    np.save(CACHE / f"pred_{run_id}_test.npy", pred.astype(np.float32))
    rec = np.take_along_axis(cand, np.argsort(-pred, axis=1, kind="stable")[:, :k], axis=1)
    item_ids = enc.items.to_numpy()[rec]
    out = data.OUTPUTS / "submissions" / f"{run_id}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"user_id": test_users, "item_id": [" ".join(map(str, row)) for row in item_ids]}).to_csv(out, index=False)
    experiments.append(run_id, "submit", "rerank2", {"config": args.config, "cands": N, "n_iter": n_iter,
                                                     "train_seeds": pool, "bags": args.bags, "extra": extras},
                       "full", None,
                       args.note or f"rerank2 of {args.config}")
    errors = check(out, k=k)
    print(f"\nsubmission: {out}\n" + ("format OK" if not errors else "format ERROR:\n  " + "\n  ".join(errors)))
    print("제출 전: MMDD_NN_<strategy>.csv로 이름을 바꾸고 outputs/submissions/README.md 표에 한 줄 추가")
    print(f"제출 후: python -m src.experiments lb {run_id} <public score>  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
