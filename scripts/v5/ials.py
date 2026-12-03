"""iALS (implicit ALS, Rendle 2021 식 reg 스케일) numpy 구현."""
import numpy as np, time
def _solve_side(X, Y, YtY, a0, reg, nu, out, batch=2048):
    d = Y.shape[1]; n = X.shape[0]; lens = np.diff(X.indptr); order = np.argsort(lens)
    nI = X.shape[1]
    for s in range(0, n, batch):
        r = order[s:s+batch]; L = int(lens[r].max())
        if L == 0: out[r] = 0; continue
        if L * len(r) > 120000:   # 긴 행은 나눠서
            parts = np.array_split(r, int(np.ceil(L*len(r)/120000)))
        else: parts = [r]
        for q in parts:
            l = lens[q]; LL = int(l.max())
            if LL == 0: out[q] = 0; continue
            mask = np.arange(LL)[None] < l[:, None]
            pad = np.full((len(q), LL), 0)
            pad[mask] = np.concatenate([X.indices[X.indptr[j]:X.indptr[j+1]] for j in q])
            V = Y[pad] * mask[:, :, None].astype(np.float32)
            A = np.matmul(V.transpose(0, 2, 1), V) + a0 * YtY[None]
            rg = reg * (l + a0 * nI) ** nu
            A[:, np.arange(d), np.arange(d)] += rg[:, None].astype(np.float32)
            out[q] = np.linalg.solve(A, V.sum(1)[:, :, None])[:, :, 0]
    return out
def ials(X, d=128, a0=0.1, reg=0.003, nu=1.0, iters=12, seed=0, verbose=False, cb=None):
    X = X.tocsr().astype(np.float32); X.data[:] = 1; XT = X.T.tocsr()
    rng = np.random.default_rng(seed)
    W = (rng.normal(size=(X.shape[0], d)) * 0.1/np.sqrt(d)).astype(np.float32)
    H = (rng.normal(size=(X.shape[1], d)) * 0.1/np.sqrt(d)).astype(np.float32)
    for it in range(iters):
        t = time.time()
        W = _solve_side(X, H, H.T @ H, a0, reg, nu, W)
        H = _solve_side(XT, W, W.T @ W, a0, reg, nu, H)
        if cb and (it+1) % 4 == 0: cb(it+1, W, H)
        if verbose: print(f"   it {it+1} {time.time()-t:.1f}s", flush=True)
    return W, H
