"""데이터 생성 규칙 역추정: 15-core + 유저별 20% 랜덤 holdout (docs/개선안_03.md 1장).

대회 데이터는 원본에서 유저·아이템 모두 전체 interaction이 core 이상인 것만 남긴 뒤(k-core),
유저마다 round(0.2 * 전체 수)개를 랜덤으로 test로 뗀 것으로 보인다. 그 결과:
- 유저: train 수 m -> 전체 수 n, test 수 k를 거의 정확히 알 수 있다.
- 아이템: train에 적게 남은 아이템(c < core)은 test에 최소 core - c개가 있어야 한다.
  test 인기도가 train 인기도에 비례한다는 가정(모든 모델과 로컬 split의 가정)이 저인기 아이템에서 틀린다.

item_test_prior()는 아이템별 test 기대 개수 E[t_i | c_i]를 경험적 Bayes(NPMLE 역합성곱)로 구한다.
make_world()는 같은 규칙으로 train에서 모의 train/test를 만들어, 로컬 split으로는 보이지 않는 효과를 잰다.
"""
import numpy as np
import pandas as pd
from scipy.stats import binom


def holdout_k(n):
    """전체 n개 중 test 개수. round half up (Python round의 banker's rounding과 0.5에서만 다름)."""
    return np.floor(0.2 * np.asarray(n) + 0.5).astype(int)


def user_test_counts(m: np.ndarray, core: int = 15) -> np.ndarray:
    """train 수 m -> test 수 기대값. m 하나에 n이 두 개 대응하는 경우(m=14, 18, ...)는 평균."""
    n = np.arange(core, int(np.max(m) * 1.3) + core + 10)
    mm = n - holdout_k(n)
    out = np.zeros(len(m))
    for v in np.unique(m):
        ks = holdout_k(n[mm == v])
        out[m == v] = ks.mean() if len(ks) else np.nan
    return out


def item_test_prior(c: np.ndarray, p_keep: float, core: int = 15, iters: int = 5000):
    """아이템 train 수 c -> test 기대 개수 E[n - c | c], n >= core.

    c | n ~ Binomial(n, p_keep)로 보고, n의 분포는 support n >= core에서 NPMLE(EM)로 추정한다.
    반환: (Et, info). Et는 c와 같은 길이.
    """
    c = np.asarray(c, dtype=np.int64)
    H = np.bincount(c)
    cs = np.nonzero(H)[0]
    sup = np.arange(core, int(c.max() / p_keep) + 60)
    L = binom.pmf(cs[:, None], sup[None, :], p_keep)
    w = np.full(len(sup), 1.0 / len(sup))
    for _ in range(iters):
        num = L * w
        w = (H[cs][:, None] * num / (num.sum(1, keepdims=True) + 1e-300)).sum(0)
        w /= w.sum()
    post = L * w
    post /= post.sum(1, keepdims=True) + 1e-300
    et_c = (post * (sup[None, :] - cs[:, None])).sum(1)
    lut = np.zeros(c.max() + 1)
    lut[cs] = et_c
    loglik = float((H[cs] * np.log((L * w).sum(1) + 1e-300)).sum())
    return lut[c], {"loglik": loglik, "support_min": core}


def item_ratio(c: np.ndarray, p_keep: float, core: int = 15) -> np.ndarray:
    """r_i = E[test_i] / (train 비례 기대값). 1보다 크면 모델이 test 인기도를 과소평가하는 아이템."""
    et, _ = item_test_prior(c, p_keep, core)
    prop = c * (1 - p_keep) / p_keep
    return et / prop


def kcore(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """유저·아이템 모두 k개 이상이 될 때까지 반복해서 걸러낸다."""
    while True:
        cu = df.groupby("user_id")["item_id"].transform("size")
        ci = df.groupby("item_id")["user_id"].transform("size")
        keep = (cu >= k) & (ci >= k)
        if keep.all():
            return df
        df = df[keep]


def make_world(df: pd.DataFrame, core: int = 12, seed: int = 0):
    """train.csv를 '원본'으로 보고 대회와 같은 규칙으로 모의 train/test를 만든다.

    1) core-core로 거른다 (대회는 15, train은 이미 일부가 빠져 있어서 그보다 작은 값을 쓴다)
    2) 유저마다 round(0.2 n)개를 랜덤으로 test로 뗀다
    """
    full = kcore(df, core)
    rng = np.random.default_rng(seed)
    d = full.assign(_r=rng.random(len(full))).sort_values(["user_id", "_r"], kind="mergesort")
    rank = d.groupby("user_id").cumcount().to_numpy()
    n = d.groupby("user_id")["item_id"].transform("size").to_numpy()
    is_test = rank < holdout_k(n)
    cols = list(df.columns)
    return d.loc[~is_test, cols], d.loc[is_test, cols]
