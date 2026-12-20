# -*- coding: utf-8 -*-
"""불량품 종류 판별 (2026-11-26 사용자 지시). 기존 L1 7클래스 검출 모델은 그대로 (defect 검출만 사용, 재학습 없음).

defect 박스 영역을 잘라 사전 학습 특징 추출 모델 (JetPack 동봉 ImageNet ResNet50 의 전역 평균 풀링 2048 차원,
models/feature/resnet50_pool_fp16.engine) 로 특징을 뽑고, 사용자가 종류를 확인해 준 참고 이미지 특징과 코사인 유사도로 비교.
  종류: wood_cube_defect, pingpong_defect, paper_cup_defect, vita500_nocap, vita500_nolabel -> 파지법 KIND_TO_CLASS
  종류별 유사도 = 그 종류 참고 이미지와의 코사인 유사도 상위 top_k 평균. 1순위 < min_sim 이거나 1·2순위 차 < min_gap 이면 판정 안 함.
  유사도는 확률·정확도가 아니다.
참고 특징: models/feature/defect_refs.npz (build_refs 로 생성, datasets/defect_ref/manifest.json 의 사용자 라벨·참고 분할만 사용)
설정: integration/defect_kind_config.json
"""
import hashlib
import json
import logging
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(PROJECT, "vision")]
ENGINE = os.path.join(PROJECT, "models", "feature", "resnet50_pool_fp16.engine")
REFS = os.path.join(PROJECT, "models", "feature", "defect_refs.npz")
MANIFEST = os.path.join(PROJECT, "datasets", "defect_ref", "manifest.json")
CONFIG = os.path.join(HERE, "defect_kind_config.json")
KINDS = ["wood_cube_defect", "pingpong_defect", "paper_cup_defect", "vita500_nocap", "vita500_nolabel"]
KIND_KO = {"wood_cube_defect": "나무큐브 불량", "pingpong_defect": "탁구공 불량", "paper_cup_defect": "종이컵 불량",
           "vita500_nocap": "뚜껑 없는 비타500", "vita500_nolabel": "라벨 없는 비타500"}
KIND_TO_CLASS = {"wood_cube_defect": "wood_cube", "pingpong_defect": "pingpong", "paper_cup_defect": "paper_cup",
                 "vita500_nocap": "vita500", "vita500_nolabel": "vita500"}
DEFAULTS = {"min_sim": 0.60, "min_gap": 0.03, "top_k": 3, "crop_margin_frac": 0.10, "val_frac": 0.3}


def load_config():
    c = dict(DEFAULTS)
    if os.path.exists(CONFIG):
        try:
            c.update({k: v for k, v in json.load(open(CONFIG, encoding="utf-8")).items() if not k.startswith("_")})
        except ValueError:
            pass
    return c


def crop_box(img, bbox, margin):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    mx, my = margin * (x2 - x1), margin * (y2 - y1)
    X1, Y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    X2, Y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return img[Y1:Y2, X1:X2], [X1, Y1, X2, Y2]


class FeatureNet(object):
    """ResNet50 풀링 특징 엔진. 만든 스레드에서만 infer (TensorRT 실행 규칙)."""

    def __init__(self, engine=ENGINE):
        import l1_detect_stream as L1
        self.runner = L1.TrtRunner(engine, logging.getLogger("defect_kind"))
        self.size = int(self.runner.in_shape[-1])

    def feature(self, crop_bgr):
        import cv2
        h, w = crop_bgr.shape[:2]
        s = max(h, w)
        sq = cv2.copyMakeBorder(crop_bgr, (s - h) // 2, s - h - (s - h) // 2, (s - w) // 2, s - w - (s - w) // 2, cv2.BORDER_REPLICATE)
        im = cv2.resize(sq, (self.size, self.size), interpolation=cv2.INTER_AREA)[:, :, ::-1]   # RGB
        x = ((im.astype(np.float32) / 255.0 - 0.45) / 0.225).transpose(2, 0, 1)[None]
        f = np.asarray(self.runner.infer(np.ascontiguousarray(x, dtype=np.float32))).ravel().astype(np.float32)
        n = float(np.linalg.norm(f))
        return f / n if n > 0 else f

    def close(self):
        self.runner.close()


def split_of(item, val_frac):
    """같은 영상 묶음(clip) 은 한쪽에만 — 원본·증강본·연속 프레임이 참고/검증에 섞이지 않게. 해시로 고정 분할."""
    hv = int(hashlib.md5(item["clip"].encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return "val" if hv < val_frac else "ref"


def labeled_items(cfg=None):
    cfg = cfg or load_config()
    man = json.load(open(MANIFEST, encoding="utf-8"))
    out = []
    for it in man["items"]:
        if it.get("label") in KINDS:
            out.append(dict(it, split=split_of(it, cfg["val_frac"])))
    # 종류마다 영상 묶음이 2개 이상이면 검증에 최소 1개, 참고에 최소 1개
    for k in KINDS:
        clips = sorted(set(i["clip"] for i in out if i["label"] == k))
        sp = {c: next(i["split"] for i in out if i["clip"] == c) for c in clips}
        if len(clips) >= 2 and all(v == "ref" for v in sp.values()):
            sp[clips[-1]] = "val"
        if clips and all(v == "val" for v in sp.values()):
            sp[clips[0]] = "ref"
        for i in out:
            if i["label"] == k:
                i["split"] = sp[i["clip"]]
    return out


def build_refs(net, cfg=None):
    """참고 분할 이미지 특징 저장. 반환 (참고 수, 종류별 수)."""
    import cv2
    cfg = cfg or load_config()
    items = [i for i in labeled_items(cfg) if i["split"] == "ref"]
    feats, kinds, nos = [], [], []
    for it in items:
        img = cv2.imread(os.path.join(PROJECT, it["src_image"]))
        crop, _ = crop_box(img, it["bbox_px"], cfg["crop_margin_frac"])
        feats.append(net.feature(crop))
        kinds.append(it["label"])
        nos.append(it["no"])
    np.savez(REFS, feats=np.float32(feats), kinds=np.array(kinds), nos=np.int32(nos))
    cnt = {k: kinds.count(k) for k in KINDS}
    return len(items), cnt


class Refs(object):
    def __init__(self, path=REFS):
        d = np.load(path)
        self.feats, self.kinds, self.nos = d["feats"], [str(k) for k in d["kinds"]], d["nos"]


def judge(feat, refs, cfg=None):
    """특징 1개 -> 종류별 유사도 (상위 top_k 평균), 1·2순위, 판정."""
    cfg = cfg or load_config()
    sims = refs.feats.dot(feat)
    per = {}
    for k in KINDS:
        s = np.sort(sims[[i for i, kk in enumerate(refs.kinds) if kk == k]])[::-1]
        if s.size:
            per[k] = round(float(s[:int(cfg["top_k"])].mean()), 4)
    order = sorted(per.items(), key=lambda kv: -kv[1])
    out = {"similarity_by_kind": per, "ok": False}
    if not order:
        out["why"] = "참고 이미지 없음"
        return out
    out["first"] = list(order[0])
    out["second"] = list(order[1]) if len(order) > 1 else None
    out["gap"] = round(order[0][1] - order[1][1], 4) if len(order) > 1 else None
    k1, s1 = order[0]
    g1 = KIND_TO_CLASS[k1]
    other = [kv for kv in order[1:] if KIND_TO_CLASS[kv[0]] != g1]          # 파지법이 다른 종류 중 최고
    out["grasp_gap"] = round(s1 - other[0][1], 4) if other else None
    out["grasp_second"] = list(other[0]) if other else None
    if s1 < float(cfg["min_sim"]):
        out["why"] = "1순위 {} 유사도 {:.3f} < 최소 {}".format(KIND_KO[k1], s1, cfg["min_sim"])
        return out
    if other and out["grasp_gap"] < float(cfg["min_gap"]):                  # 서로 다른 파지법 사이 애매 -> 보류
        out["why"] = "파지법 구분 애매: 1순위 {} {:.3f} / 다른 파지법 최고 {} {:.3f} (차 {:.3f} < {})".format(
            KIND_KO[k1], s1, KIND_KO[other[0][0]], other[0][1], out["grasp_gap"], cfg["min_gap"])
        return out
    # 같은 파지법 종류끼리만 애매 (비타500 두 종류) -> 그 파지법으로 실행, 종류는 애매로 표시 (2026-11-26 사용자 지시)
    out["kind_ambiguous"] = bool(out["second"] and KIND_TO_CLASS[out["second"][0]] == g1 and out["gap"] < float(cfg["min_gap"]))
    out.update(ok=True, kind=k1, grasp_class=g1)
    return out


def classify(net, refs, img, bbox, cfg=None):
    """원본 영상의 defect 박스 -> 판정 dict (좌표 계산에는 쓰지 않음, 박스 좌표는 원본 기준 그대로)."""
    cfg = cfg or load_config()
    t0 = time.time()
    crop, cb = crop_box(img, bbox, cfg["crop_margin_frac"])
    if crop.size == 0 or min(crop.shape[:2]) < 4:
        return {"ok": False, "why": "잘라낸 영역이 너무 작음", "crop_xyxy": cb}
    f = net.feature(crop)
    out = judge(f, refs, cfg)
    out.update(crop_xyxy=cb, ms=round((time.time() - t0) * 1000, 1))
    return out
