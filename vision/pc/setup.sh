#!/bin/bash
# alta-vision venv (2026-12-25): MobileNetV4 -> per-tensor int8 TFLite for the Alta board NPU (Teflon).
# Own folder, own venv, no system packages; pip cache off (the root disk is 97% full).
set -x
cd ~/alta-vision || exit 1
python3 -m venv .venv || exit 1
P=.venv/bin/pip
export PIP_NO_CACHE_DIR=1
$P install -U pip wheel
$P install torch torchvision --index-url https://download.pytorch.org/whl/cpu || exit 1
$P install timm onnx onnxruntime onnxscript pillow || exit 1
$P install onnx2tf tensorflow-cpu tf-keras onnx_graphsurgeon sng4onnx simple_onnx_processing_tools psutil ai-edge-litert || exit 1
.venv/bin/python -c "import torch, timm, onnx, tensorflow as tf, onnx2tf; print(\"OK\", torch.__version__, timm.__version__, onnx.__version__, tf.__version__, onnx2tf.__version__)"
du -sh .venv; df -h ~ | tail -1
echo SETUP-DONE
