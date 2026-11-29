"""리뷰 본문 기반 신호 (docs/개선안_03.md 2장).

- 아이템-아이템: 아이템마다 그 아이템에 달린 리뷰(title + text)를 이어 붙여 문서로 보고 TF-IDF 코사인 top-k.
  상품 설명(판매자가 쓴 글)과 달리 구매자가 쓴 말(핏, 용도, 함께 산 것, 사이즈)이 들어간다.
- 유저-아이템: 유저가 직접 쓴 리뷰의 구별력 있는 단어(누구를 위해 샀는지, 체형 등)와 아이템 리뷰 문서의 코사인.

누출 방지: 넘겨받은 df(= 그 split의 train)에 있는 interaction의 리뷰만 쓴다.
valid로 뗀 interaction의 리뷰는 어느 문서에도 들어가지 않는다.
"""
import json
import re
from array import array

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .. import data
from .base import Recommender
from .itemknn import topk_sim

_TOK = re.compile(r"[a-z0-9]+")
_S_CACHE = {}


def load_review_tokens() -> dict:
    """리뷰별 토큰을 numpy로 캐시: user_id, item_id (리뷰 순서), ptr (offset), tok (단어 id), cnt (횟수)."""
    path = data.PROCESSED / "review_tokens_v2.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    vocab, us, its = {}, array("i"), array("i")
    ptr, tok, cnt = array("q", [0]), array("i"), array("i")
    with open(data.RAW / "train_reviews.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            words = _TOK.findall(f"{d.get('title') or ''} {d.get('text') or ''}".lower())
            ids = np.unique(np.fromiter((vocab.setdefault(w, len(vocab)) for w in words), np.int64, len(words)),
                            return_counts=True)
            us.append(d["user_id"])
            its.append(d["item_id"])
            tok.extend(ids[0].astype(np.int32))
            cnt.extend(ids[1].astype(np.int32))
            ptr.append(len(tok))
    out = {"user_id": np.frombuffer(us, np.int32), "item_id": np.frombuffer(its, np.int32),
           "ptr": np.frombuffer(ptr, np.int64), "tok": np.frombuffer(tok, np.int32),
           "cnt": np.frombuffer(cnt, np.int32), "n_vocab": np.array([len(vocab)])}
    data.PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def load_review_vocab() -> list:
    """load_review_tokens()의 단어 id 순서 그대로의 단어 목록 (같은 순서로 다시 토큰화해서 만든다). 캐시."""
    path = data.PROCESSED / "review_vocab_v2.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").split("\n")
    vocab = {}
    with open(data.RAW / "train_reviews.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            for w in _TOK.findall(f"{d.get('title') or ''} {d.get('text') or ''}".lower()):
                vocab.setdefault(w, len(vocab))
    words = list(vocab)
    assert len(words) == int(load_review_tokens()["n_vocab"][0]), "리뷰 토큰 캐시와 단어 수가 다름"
    path.write_text("\n".join(words), encoding="utf-8")
    return words


def _entries(df: pd.DataFrame, enc):
    """df에 있는 (user, item)의 리뷰 토큰을 펼친다 -> (user index, item index, 단어 id, 횟수), 단어 수."""
    z = load_review_tokens()
    rv = pd.DataFrame({"user_id": z["user_id"], "item_id": z["item_id"], "r": np.arange(len(z["user_id"]))})
    r = rv.merge(df[["user_id", "item_id"]].drop_duplicates(), on=["user_id", "item_id"])
    lo, hi = z["ptr"][r["r"].to_numpy()], z["ptr"][r["r"].to_numpy() + 1]
    lens = hi - lo
    pos = np.repeat(lo - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
    u = np.repeat(enc.user_index(r["user_id"]), lens)
    i = np.repeat(enc.item_index(r["item_id"]), lens)
    return u, i, z["tok"][pos], z["cnt"][pos].astype(np.float32), int(z["n_vocab"][0])


def _norm(M):
    nr = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    return (sp.diags(1.0 / np.maximum(nr, 1e-9)) @ M).tocsr()


def review_user_item(df: pd.DataFrame, enc, min_df=3, max_df=0.2, user_max_df=0.05, top_terms=64):
    """train 리뷰로 (E, U, E_u)를 만든다.

    E  : 아이템 x 단어 TF-IDF (행 L2 정규화). 단어는 아이템 문서 빈도 min_df 이상, max_df 비율 이하.
    U  : 유저 x 단어 TF-IDF (행 L2 정규화). 아이템 문서 빈도 user_max_df 이하인 구별력 있는 단어만,
         유저마다 가중치 상위 top_terms개.
    E_u: E를 U와 같은 단어로 제한해 다시 정규화한 것 (유저-아이템 코사인용).
    """
    u, i, w, c, V = _entries(df, enc)
    n = enc.n_items
    Ti = sp.csr_matrix((c, (i, w)), shape=(n, V))
    Tu = sp.csr_matrix((c, (u, w)), shape=(enc.n_users, V))
    del u, i, w, c
    Ti.data = np.log1p(Ti.data)
    Tu.data = np.log1p(Tu.data)
    dfc = np.bincount(Ti.indices, minlength=V)
    idf = np.log(n / np.maximum(dfc, 1)).astype(np.float32)
    keep = np.flatnonzero((dfc >= min_df) & (dfc <= max_df * n))
    E = _norm(Ti[:, keep] @ sp.diags(idf[keep]))
    keep_u = np.flatnonzero((dfc >= min_df) & (dfc <= user_max_df * n))
    U = (Tu[:, keep_u] @ sp.diags(idf[keep_u])).tocsr()
    for r in range(U.shape[0]):  # 유저마다 상위 top_terms 단어만 (흔한 단어 잡음과 scoring 비용을 줄인다)
        s, e = U.indptr[r], U.indptr[r + 1]
        if e - s > top_terms:
            d = U.data[s:e]
            d[d < np.partition(d, e - s - top_terms)[e - s - top_terms]] = 0.0
    U.eliminate_zeros()
    E_u = _norm(Ti[:, keep_u] @ sp.diags(idf[keep_u]))
    return E, _norm(U), E_u


def review_tfidf(df: pd.DataFrame, enc, min_df=3, max_df=0.2) -> sp.csr_matrix:
    """train interaction의 리뷰로 아이템 x 단어 TF-IDF (행 L2 정규화)."""
    u, i, w, c, V = _entries(df, enc)
    n = enc.n_items
    T = sp.csr_matrix((c, (i, w)), shape=(n, V))
    T.data = np.log1p(T.data)
    dfc = np.bincount(T.indices, minlength=V)
    keep = np.flatnonzero((dfc >= min_df) & (dfc <= max_df * n))
    return _norm(T[:, keep] @ sp.diags(np.log(n / dfc[keep]).astype(np.float32)))


class ReviewSim(Recommender):
    """score = X_u @ S, S = 리뷰 TF-IDF 코사인을 아이템마다 top-k."""

    def __init__(self, k=50, min_df=3, max_df=0.2):
        self.k, self.min_df, self.max_df = k, min_df, max_df

    def _fit(self, X, eval_fn=None):
        df, enc = self.ctx["df"], self.ctx["enc"]
        key = (self.k, self.min_df, self.max_df, len(df), int(df["item_id"].sum()), enc.n_items)
        if key not in _S_CACHE:
            E = review_tfidf(df, enc, self.min_df, self.max_df)
            _S_CACHE[key] = topk_sim(lambda s, e: (E[s:e] @ E.T).toarray(), X.shape[1], self.k)
        self.S = _S_CACHE[key]

    def score(self, users, X):
        return (X[users] @ self.S).toarray()
