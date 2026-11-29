"""Kaggle GPU용 상품 이미지 임베딩 (docs/개선안_03.md 12장). 이 파일 하나로 동작한다 (repo 코드 불필요).

대회 데이터 item_meta.jsonl의 images 필드에 있는 URL만 쓴다 (아이템마다 대표 이미지 MAIN의 large 1장).
대회 설명의 예시("이 상품 이미지가 이전에 산 상품과 스타일이 비슷하다")에 해당하는 정보다. 리뷰·평점 같은 원본 데이터는 받지 않는다.

Kaggle Notebook: 대회 데이터 추가 -> Accelerator: GPU -> Settings에서 Internet On (이미지와 모델 다운로드)
-> 이 파일 내용을 셀에 붙여넣고 실행. 이미지 다운로드 10~20분 + 임베딩 수 분 (추정).
결과 (/kaggle/working):
  image_emb.npy   (n_items, d) float16, item_id 순서, L2 정규화. 이미지를 못 받은 아이템은 0벡터
  image_ok.npy    (n_items,) bool, 이미지를 받은 아이템
  image_log.json  모델, 받은 수/실패 수, 시간
로컬: 두 npy를 data/external/에 넣는다. 재정렬 feature(--extra im)로 쓴다.

모델: 기본은 패션 상품 이미지로 미세조정한 CLIP (patrickjohncyh/fashion-clip). 못 받으면 openai/clip-vit-base-patch32.
로컬 동작 확인: QUICK=1 DATA_DIR=data/raw OUT_DIR=<폴더> python kaggle/image_embed_gpu.py
"""
import glob
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MODELS = [os.environ.get("IMG_MODEL", "patrickjohncyh/fashion-clip"), "openai/clip-vit-base-patch32"]
QUICK = os.environ.get("QUICK") == "1"  # 로컬 동작 확인용: 앞쪽 64개 아이템만
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
WORKERS, BATCH = 32, 256


def find_data():
    cands = [os.environ.get("DATA_DIR"), "/kaggle/input/ssu-data-science-amazon-top-k-recommendation",
             *glob.glob("/kaggle/input/*"), *glob.glob("/kaggle/input/*/*")]
    for d in cands:
        if d and os.path.exists(os.path.join(d, "item_meta.jsonl")):
            return d
    raise FileNotFoundError("item_meta.jsonl을 찾을 수 없음: 노트북에 대회 데이터를 추가했는지 확인")


def main_url(images):
    """대표 이미지(MAIN)의 large URL. 없으면 첫 이미지."""
    if not images:
        return None
    main = [im for im in images if im.get("variant") == "MAIN"] or images
    im = main[0]
    return im.get("large") or im.get("hi_res") or im.get("thumb")


def fetch(url, tries=3):
    import requests
    from PIL import Image
    for k in range(tries):
        try:
            r = requests.get(url, timeout=15)
            if r.status_code == 200:
                return Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception:
            pass
        time.sleep(0.5 * (k + 1))
    return None


def load_model(device):
    from transformers import CLIPModel, CLIPProcessor
    for name in MODELS:
        try:
            model = CLIPModel.from_pretrained(name).to(device).eval()
            if device == "cuda":
                model = model.half()
            return name, model, CLIPProcessor.from_pretrained(name)
        except Exception as e:  # 모델을 못 받으면 다음 후보
            print(f"모델 {name} 불러오기 실패: {e}")
    raise RuntimeError("CLIP 모델을 불러오지 못함 (Internet On 확인)")


def main():
    t0 = time.time()
    d = find_data()
    rows = []
    with open(os.path.join(d, "item_meta.jsonl"), encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            rows.append((int(m["item_id"]), main_url(m.get("images"))))
    rows.sort()
    n_items = rows[-1][0] + 1
    assert [r[0] for r in rows] == list(range(n_items)), "item_id가 0..n-1이 아님"
    if QUICK:
        rows = rows[:64]
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name, model, proc = load_model(device)
    print(f"items {len(rows)}, model {name}, device {device}", flush=True)

    emb, ok = None, np.zeros(n_items, bool)
    n_fail = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for s in range(0, len(rows), BATCH):
            part = rows[s:s + BATCH]
            imgs = list(ex.map(lambda r: fetch(r[1]) if r[1] else None, part))
            idx = [r[0] for r, im in zip(part, imgs) if im is not None]
            good = [im for im in imgs if im is not None]
            n_fail += len(part) - len(good)
            if good:
                x = proc(images=good, return_tensors="pt")["pixel_values"].to(device)
                if device == "cuda":
                    x = x.half()
                with torch.no_grad():
                    e = model.get_image_features(pixel_values=x).float().cpu().numpy()
                e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)
                if emb is None:
                    emb = np.zeros((n_items, e.shape[1]), np.float32)
                emb[idx] = e
                ok[idx] = True
            print(f"  {s + len(part)}/{len(rows)} 받음 {ok.sum()} 실패 {n_fail} ({time.time() - t0:.0f}s)", flush=True)

    if emb is None:
        raise RuntimeError("이미지를 하나도 받지 못함 (Internet On 확인)")
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "image_emb.npy"), emb.astype(np.float16))
    np.save(os.path.join(OUT, "image_ok.npy"), ok)
    log = dict(model=name, n_items=n_items, n_done=int(ok.sum()), n_fail=n_fail, dim=int(emb.shape[1]),
               seconds=round(time.time() - t0), quick=QUICK)
    with open(os.path.join(OUT, "image_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(log)


if __name__ == "__main__":
    main()
