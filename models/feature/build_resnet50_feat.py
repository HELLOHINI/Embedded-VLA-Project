# -*- coding: utf-8 -*-
"""불량품 종류 판별용 특징 추출 엔진 만들기 (2026-11-26). 새 학습 없음.
원본: JetPack 동봉 ImageNet 사전 학습 ResNet50 (/usr/src/tensorrt/data/resnet50/ResNet50.onnx).
분류층(FC·softmax) 대신 전역 평균 풀링 출력 (2048 차원) 을 엔진 출력으로 지정해 FP16 TensorRT 엔진 저장.
  python3 models/feature/build_resnet50_feat.py
결과: models/feature/resnet50_pool_fp16.engine (입력 1x3x224x224 float32 RGB, (x/255-0.45)/0.225 — TensorRT 샘플과 같은 전처리)
"""
import os
import sys
import tensorrt as trt

SRC = "/usr/src/tensorrt/data/resnet50/ResNet50.onnx"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resnet50_pool_fp16.engine")
log = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(log)
net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(net, log)
with open(SRC, "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        sys.exit("ONNX 읽기 실패")
pool = None
for i in range(net.num_layers):
    L = net.get_layer(i)
    if L.type == trt.LayerType.POOLING or "pool5" in L.name:
        o = L.get_output(0)
        if len(o.shape) == 4 and o.shape[1] == 2048:
            pool = o
print("입력", net.get_input(0).name, net.get_input(0).shape, "| 원래 출력", [net.get_output(i).name for i in range(net.num_outputs)])
if pool is None:
    sys.exit("2048 차원 풀링 출력 못 찾음")
for i in reversed(range(net.num_outputs)):
    net.unmark_output(net.get_output(i))
net.mark_output(pool)
print("특징 출력", pool.name, pool.shape)
cfg = builder.create_builder_config()
cfg.max_workspace_size = 256 << 20
cfg.set_flag(trt.BuilderFlag.FP16)
eng = builder.build_serialized_network(net, cfg)
if eng is None:
    sys.exit("엔진 만들기 실패")
with open(OUT, "wb") as f:
    f.write(eng)
print("저장", OUT, os.path.getsize(OUT), "bytes")
