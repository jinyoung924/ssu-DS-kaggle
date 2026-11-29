"""후보 생성 확장 측정 (docs/개선안_03.md 3장): 여러 추천기의 후보를 합치면 정답이 얼마나 더 들어오나.

  python -m scripts.cand_probe --config configs/rerank_v3.yaml --seed 42

지금 재정렬은 blend top-100만 후보로 쓴다 (정답의 약 15%만 들어온다). 후보를 넓히는 두 방법을 비교한다.
  (가) blend를 그냥 더 깊게: 101~200위
  (나) 각 추천기(component)의 top-K 중 blend top-100에 없는 것을 합친다
각 방법이 새로 들여오는 정답 수와 추가 후보 수(= 재정렬이 걸러야 할 오답)를 센다.
추천기 점수는 양수인 것만 후보로 친다 (점수가 0인 아이템을 인기순으로 채운 것은 제외).
"""
import argparse
import time

import numpy as np
import pandas as pd

from scripts.rerank2 import FeatureBuilder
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
    ap.add_argument("--n", type=int, default=100, help="지금 후보 수 (blend top-N)")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--batch", type=int, default=512)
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
    den = sum(min(len(g), 20) for g in gts)

    fb = FeatureBuilder(cfg, X, tr, enc, "valid")
    ctx = {"df": tr, "enc": enc, "stage": "valid"}
    extra = {"reviewsim": build_model("reviewsim", {"k": 50}).fit(X, ctx=ctx)}  # blend 밖의 새 추천기
    names = [n for n, _, _ in fb.comps] + list(extra)
    N, K = args.n, max(args.ks)
    hit_b, hit_ext = 0, 0
    alone = {(m, k): 0 for m in names for k in args.ks}
    new = {(m, k): 0 for m in names for k in args.ks}
    add = {(m, k): 0 for m in names for k in args.ks}
    uni = {k: [0, 0] for k in args.ks}  # 모든 추천기 합집합: 새 정답, 추가 후보
    for s in range(0, len(users), args.batch):
        ub, g = users[s:s + args.batch], gts[s:s + args.batch]
        r, c = X[ub].nonzero()
        S = np.tile(fb.tie, (len(ub), 1))
        tops = {}

        def top_pos(sc):
            sc = np.where(np.isfinite(sc), sc, 0.0).astype(np.float32)
            sc[r, c] = -np.inf
            t = topk(sc + fb.tie, K)
            return np.where(np.take_along_axis(sc, t, 1) > 0, t, -1)  # 점수 0 이하는 후보 아님

        for name, w, m in fb.comps:
            sc = np.asarray(m.score(ub, X), dtype=np.float32)
            if w:
                S += w * rownorm(sc)
            tops[name] = top_pos(sc)
        for name, m in extra.items():
            tops[name] = top_pos(np.asarray(m.score(ub, X), dtype=np.float32))
        S[r, c] = -np.inf
        bt = topk(S, 2 * N)
        for j, gs in enumerate(g):
            b = set(bt[j, :N].tolist())
            hit_b += len(gs & b)
            hit_ext += len(gs & set(bt[j, N:].tolist()))
            miss = gs - b
            for k in args.ks:
                U = set()
                for m in names:
                    t = set(tops[m][j, :k].tolist()) - {-1}
                    alone[(m, k)] += len(gs & t)
                    d = t - b
                    add[(m, k)] += len(d)
                    new[(m, k)] += len(miss & d)
                    U |= d
                uni[k][0] += len(miss & U)
                uni[k][1] += len(U)
        print(f"  {s + len(ub)}/{len(users)} users ({time.time() - t0:.0f}s)", flush=True)

    nu = len(users)
    print(f"\nseed {args.seed}: 평가 유저 {nu}, 정답(분모) {den}")
    print(f"blend top-{N}: 정답 {hit_b} (재현율 {hit_b / den:.4f})")
    print(f"(가) blend {N + 1}~{2 * N}위: 새 정답 {hit_ext}, 추가 후보 {N}/유저, 정답 밀도 {hit_ext / (nu * N) * 1000:.2f}‰")
    rows = []
    for m in names:
        for k in args.ks:
            a = add[(m, k)]
            rows.append({"추천기": m, "K": k, "단독 재현율": alone[(m, k)] / den, "새 정답": new[(m, k)],
                         "추가 후보/유저": a / nu, "정답 밀도(‰)": new[(m, k)] / max(a, 1) * 1000})
    for k in args.ks:
        rows.append({"추천기": "(나) 전체 합집합", "K": k, "단독 재현율": np.nan, "새 정답": uni[k][0],
                     "추가 후보/유저": uni[k][1] / nu, "정답 밀도(‰)": uni[k][0] / max(uni[k][1], 1) * 1000})
    res = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(res.round(4).to_string(index=False))
    out = data.OUTPUTS / "tune" / f"cand_probe_s{args.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    print(f"saved {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
