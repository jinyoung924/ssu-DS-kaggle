"""재정렬(rerank2) 결과에 k-core 보정을 적용해 새 제출 파일을 만든다 (docs/개선안_03.md 3장).

  python -m scripts.kcore_adjust --config configs/rerank_v3.yaml --run 1128-120025_rerank2_N100 --beta 1.0

재정렬 모델은 로컬 split(train의 랜덤 10%)로 학습해서 "test 인기도 ∝ train 인기도"를 배운다.
실제 test는 15-core 원본에서 뗀 것이라 train에 적게 남은 아이템일수록 test에 더 많이 있다.
아이템별 비율 r_i = E[test_i] / (train 비례 기대값)를 점수에 곱한다 (logit에 log r_i를 더한다).

lambdarank 점수는 확률이 아니므로, 평가 split(seed 42)의 예측과 정답으로 logistic 보정
  logit P(정답) ≈ a * score + b
를 맞춘 뒤 score' = score + beta * log(r_i) / a 로 바꾼다. beta=1이 이론값이다.

입력 (rerank2 --submit이 만든 캐시):
  data/processed/rerank/<config 이름>_N<N>_f<FEAT_V>_full.npz   (test 유저 후보)
  data/processed/rerank/pred_<run>_test.npy                     (test 점수)
  data/processed/rerank/<config 이름>_N<N>_f<FEAT_V>_s42.npz    (평가 split 정답, 보정용)
  data/processed/rerank/pred_<run>_eval.npy                     (평가 split 점수, 보정용)
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src import data, experiments, kcore
from src.common import make_run_id
from src.validate_sub import check

CACHE = data.PROCESSED / "rerank"
FEAT_V = int(os.environ.get("RERANK_FEAT_V", 2))


def logit_slope(score: np.ndarray, y: np.ndarray) -> float:
    """1차원 logistic regression (Newton). 반환: a (score의 계수)."""
    x = (score - score.mean()) / score.std()
    a, b = 0.0, np.log(y.mean() / (1 - y.mean()))
    for _ in range(50):
        z = a * x + b
        p = 1 / (1 + np.exp(-z))
        g = np.array([((y - p) * x).sum(), (y - p).sum()])
        w = p * (1 - p)
        H = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]])
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-8:
            break
    return a / score.std()


def item_ratio_full(df: pd.DataFrame, enc) -> np.ndarray:
    c = np.bincount(enc.item_index(df["item_id"]), minlength=enc.n_items)
    m = df.groupby("user_id").size().to_numpy()
    k = kcore.user_test_counts(m, 15).sum()
    p_keep = len(df) / (len(df) + k)
    return kcore.item_ratio(c, p_keep, 15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="rerank2에 쓴 config (캐시 파일 이름)")
    ap.add_argument("--run", required=True, help="rerank2 --submit run id")
    ap.add_argument("--cands", type=int, default=100)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    tag, N = Path(args.config).stem, args.cands
    df = data.load_train()
    test_users = data.load_test_users()
    enc = data.Encoder(df, test_users)
    ratio = item_ratio_full(df, enc)

    ev = np.load(CACHE / f"{tag}_N{N}_f{FEAT_V}_s42.npz", allow_pickle=True)
    pe = np.load(CACHE / f"pred_{args.run}_eval.npy").astype(np.float64)
    a = logit_slope(pe, ev["y"].ravel().astype(np.float64))
    print(f"logit slope a={a:.4f} (score 1 단위 = odds x{np.exp(a):.3f})")

    full = np.load(CACHE / f"{tag}_N{N}_f{FEAT_V}_full.npz", allow_pickle=True)
    cand = full["cand"]
    pred = np.load(CACHE / f"pred_{args.run}_test.npy").astype(np.float64)
    adj = pred + args.beta * np.log(ratio[cand]) / a
    order = np.argsort(-adj, axis=1, kind="stable")[:, :20]
    rec = np.take_along_axis(cand, order, axis=1)
    old = np.take_along_axis(cand, np.argsort(-pred, axis=1, kind="stable")[:, :20], axis=1)
    changed = np.mean([len(set(r) - set(o)) for r, o in zip(rec, old)])
    print(f"유저당 바뀐 아이템 수 평균 {changed:.2f} / 20")

    run_id = make_run_id("kcore", args.name or f"b{args.beta}")
    out = data.OUTPUTS / "submissions" / f"{run_id}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    item_ids = enc.items.to_numpy()[rec]
    pd.DataFrame({"user_id": test_users, "item_id": [" ".join(map(str, r)) for r in item_ids]}).to_csv(out, index=False)
    experiments.append(run_id, "submit", "kcore_adjust", {"run": args.run, "beta": args.beta, "slope": a},
                       "full", None, f"k-core 보정 of {args.run}")
    errors = check(out)
    print(f"submission: {out}\n" + ("format OK" if not errors else "format ERROR:\n  " + "\n  ".join(errors)))


if __name__ == "__main__":
    main()
