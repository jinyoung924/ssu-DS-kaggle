"""후보 N개(기본 200) 데이터를 만든다. split에서는 정답이 후보 안에 있는 유저만 저장한다 (나머지는 학습·평가에 영향이 없다).
python build5.py <폴더> <N> <seed,...|full>
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from v5paths import WORK  # noqa: E402
import newx  # noqa: E402
import scripts.rerank2 as R2  # noqa: E402
from src import data  # noqa: E402
from src.common import DEFAULTS, load_config  # noqa: E402
from src.models.base import topk  # noqa: E402
from src.models.blend import rownorm  # noqa: E402
from src.split import get_split  # noqa: E402

DROP = {"fpos", "user_rating", "user_span", "pl1_max", "pl5_max"}


class FB(R2.FeatureBuilder):
    """FeatureBuilder.batch와 같은 feature. 후보를 먼저 뽑고, 골라낸 유저만 feature를 만든다."""

    def batch5(self, users, N, gt=None):
        X, raw, C = self.X, {}, {}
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
        cand = topk(S, N)
        if gt is not None:
            y = np.zeros(cand.shape, np.int8)
            for k, u in enumerate(users):
                g = gt.get(u)
                if g is not None:
                    y[k] = np.isin(cand[k], g)
            sel = np.flatnonzero(y.sum(1) > 0)
        else:
            y, sel = None, np.arange(len(users))
        rows = sel[:, None]
        cand, users = cand[sel], users[sel]
        self._S, self._raw, self._C = None, None, None
        shape, n_cand = cand.shape, N
        here = np.arange(len(users))[:, None]
        Xu = X[users]
        f = {}
        f["blend"] = S[rows, cand]
        f["blend_rel"] = f["blend"] / np.maximum(f["blend"][:, :1], 1e-9)
        f["blend_rank"] = np.broadcast_to(np.arange(n_cand, dtype=np.float32), shape)
        for name in raw:
            v = C[name][rows, cand]
            f[f"n_{name}"] = v
            f[f"raw_{name}"] = raw[name][rows, cand]
            f[f"k_{name}"] = np.argsort(np.argsort(-v, axis=1, kind="stable"), axis=1).astype(np.float32)
        del raw, C, S
        f["logpop"] = np.log1p(self.pop[cand])
        f["pop_diff"] = f["logpop"] - self.user_logpop[users][:, None]
        un = self.user_n[users][:, None]
        f["user_n"] = np.broadcast_to(un, shape)
        if self.ease_B is not None:
            lens = np.diff(Xu.indptr)
            mask = np.arange(int(lens.max()))[None, :] < lens[:, None]
            pad = np.zeros(mask.shape, np.int64)
            pad[mask] = Xu.indices
            V = np.where(mask[:, :, None], self.ease_B[pad[:, :, None], cand[:, None, :]], -np.inf)
            f["ease_max"] = V.max(axis=1)
            f["ease_cnt"] = (V > 0.003).sum(axis=1).astype(np.float32)
            del V
        for col, (codes, L) in self.attr.items():
            P = (Xu @ L).toarray()
            cc = codes[cand]
            v = np.where(cc >= 0, P[here, np.maximum(cc, 0)], np.nan)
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
        pos = self.pos[users]
        cnt, near = np.zeros(shape, np.float32), np.full(shape, 99.0, np.float32)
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
            f[f"txt{thr}"] = (Xu @ St).toarray()[here, cand]
        names = [n for n in f if n not in DROP]
        F = np.stack([np.asarray(f[n], np.float32) for n in names], 2)
        return users, cand, (y[sel] if y is not None else None), F, names


def main():
    D, N = WORK / sys.argv[1], int(sys.argv[2])
    D.mkdir(parents=True, exist_ok=True)
    seeds = [x if x == "full" else int(x) for x in sys.argv[3].split(",")]
    cfg = load_config("configs/rerank_v4.yaml")
    df = data.load_train()
    enc = data.Encoder(df, data.load_test_users())
    for s in seeds:
        if (D / f"s{s}_meta.npz").exists():
            continue
        t0 = time.time()
        if s == "full":
            tr, gt, allu, den = df, None, enc.user_index(data.load_test_users()), 0
        else:
            tr, va, _ = get_split(df, **{**DEFAULTS["split"], "seed": s})
            g = pd.DataFrame({"u": enc.user_index(va["user_id"]), "i": enc.item_index(va["item_id"])})
            gt = {u: x.to_numpy() for u, x in g.groupby("u")["i"]}
            allu = np.array(sorted(gt))
            den = sum(min(len(v), 20) for v in gt.values())
        fb = FB(cfg, enc.matrix(tr), tr, enc, "full" if s == "full" else "valid")
        print(f"[{s}] fit {time.time() - t0:.0f}s", flush=True)
        U, Cs, Ys, Fs = [], [], [], []
        tmp = None
        for a in range(0, len(allu), 512):
            u, c, y, F, names = fb.batch5(allu[a:a + 512], N, gt)
            U.append(u), Cs.append(c.astype(np.int32))
            if s == "full":  # 전체 유저는 커서 디스크에 바로 쓴다
                if tmp is None:
                    tmp = np.lib.format.open_memmap(D / "tmp_base.npy", mode="w+", dtype=np.float32, shape=(len(allu), N, F.shape[2]))
                tmp[a:a + len(u)] = F
            else:
                Fs.append(F)
            Ys.append(y if y is not None else np.zeros(c.shape, np.int8))
        B = fb.ease_B.astype(np.float32)
        del fb
        gc.collect()
        users, cand, y = np.concatenate(U), np.vstack(Cs), np.vstack(Ys)
        blocks, nm = [tmp if s == "full" else np.concatenate(Fs)], list(names)
        del Fs
        print(f"[{s}] base {blocks[0].shape} pos {int(y.sum())} recall@{N} {y.sum() / max(den, 1):.4f} ({time.time() - t0:.0f}s)", flush=True)
        for g in ["rv", "tk", "pl", "mf", "nbs"]:
            Fx, nx = R2.EXTRA_FN[g](tr, enc, users, cand.astype(np.int64))
            keep = [j for j, n in enumerate(nx) if n not in DROP]
            blocks.append(Fx.reshape(len(users), N, -1)[:, :, keep].astype(np.float32))
            nm += [nx[j] for j in keep]
        F = np.lib.format.open_memmap(D / f"s{s}_F.npy", mode="w+", dtype=np.float32, shape=(len(users), N, len(nm)))
        a = 0
        for b in blocks:
            F[:, :, a:a + b.shape[2]] = b
            a += b.shape[2]
        F.flush()
        del F, blocks, tmp
        gc.collect()
        (D / "tmp_base.npy").unlink(missing_ok=True)
        (D / "names.json").write_text(json.dumps(nm))
        ctx = newx.context(tr, enc, [g for g in newx.FN if g != "tl"])
        ctx["B"] = B
        for g, fn in newx.FN.items():
            t = time.time()
            Fx, n = fn(tr, enc, users, cand.astype(np.int64), ctx)
            np.save(D / f"x_{g}_s{s}.npy", Fx.astype(np.float32))
            (D / f"x_{g}_names.json").write_text(json.dumps(n))
            print(f"   [{s} {g}] {time.time() - t:.0f}s", flush=True)
        np.savez(D / f"s{s}_meta.npz", cand=cand, y=y, users=users, den=den, sel=users)
        print(f"[{s}] done {time.time() - t0:.0f}s", flush=True)
        del ctx, B
        gc.collect()


if __name__ == "__main__":
    main()
