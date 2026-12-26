#!/usr/bin/env python3
"""MobileNetV4 -> int8 TFLite for the Alta board's NPU (Mesa Teflon / etnaviv), with accuracy checks.

Runs on the x86 PC in ~/alta-vision (venv from setup.sh; copy of ~/alta-npu/vision/pc on the board).
Why per-tensor: etnaviv runs a convolution on the NPU only when its weights have ONE scale per tensor
(etna_ml_operation_supported -> tensor_quantization_supported); a standard per-channel int8 export would run those
layers on the CPU. Per-tensor int8 loses accuracy on depthwise layers, so every model is measured.

Steps (all: every step in order, into out/<tag>/):
  fold     timm weights; the ImageNet normalisation folded into the stem conv + its batch norm, so the model takes raw
           RGB 0..255 (the board feeds pixels unchanged); float accuracy before / after the fold
  export   ONNX -> onnx2tf -> TF SavedModel (NHWC)
  quant    TFLite int8, per-tensor (the NPU's) and per-channel (to see what per-tensor costs), calibrated on CALIB
           images that are left out of the accuracy set
  eval     top-1 / top-5 on ImageNetV2 matched-frequency (10,000 images, 1000 classes) minus the calibration
           images, for every model file present, plus agreement with the float model's top-1
Data: data/imagenetv2-matched-frequency-format-val/<class 0..999>/*.jpeg (ImageNetV2, MIT licence).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "imagenetv2-matched-frequency-format-val")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def preprocess(path, size, crop_pct):
    """the board's preprocessing (chat/vision.py does the same): shorter side to size / crop_pct (bicubic), centre
    crop size x size, RGB uint8 HWC"""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    short = size / crop_pct
    nw, nh = (round(short), round(h * short / w)) if w <= h else (round(w * short / h), round(short))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def dataset():
    """[(path, class)] in a fixed order"""
    items = []
    for c in range(1000):
        d = os.path.join(DATA, str(c))
        items += [(os.path.join(d, f), c) for f in sorted(os.listdir(d))]
    return items


def split(calib):
    """every k-th image calibrates (spread over the classes), the rest is the accuracy set"""
    items = dataset()
    k = max(1, len(items) // calib)
    cal = items[::k][:calib]
    cal_set = set(p for p, _ in cal)
    return cal, [x for x in items if x[0] not in cal_set]


def _pre(args):
    return preprocess(*args)


def load_images(items, size, crop_pct):
    with Pool(min(16, os.cpu_count())) as pool:
        return np.stack(pool.map(_pre, [(p, size, crop_pct) for p, _ in items], chunksize=32))


def timm_model(name):
    import timm
    m = timm.create_model(name, pretrained=True).eval()
    cfg = m.pretrained_cfg
    return m, int(cfg["input_size"][-1]), float(cfg.get("crop_pct", 0.875)), cfg


def fold_normalisation(model):
    """conv_stem(norm(x)) with norm(x) = x / (255 std) - mean / std  ->  conv_stem'(x) and bn1 with the shift. Zero
    padding at the image border becomes black instead of the mean colour: measured below (float before / after)."""
    import torch
    conv, bn = model.conv_stem, model.bn1
    assert conv.bias is None and conv.in_channels == 3, "stem conv: no bias, 3 inputs expected"
    a = 1.0 / (255.0 * torch.tensor(STD))
    b = torch.tensor(MEAN) / torch.tensor(STD)
    with torch.no_grad():
        shift = (conv.weight * b.view(1, 3, 1, 1)).sum(dim=(1, 2, 3))
        conv.weight.mul_(a.view(1, 3, 1, 1))
        bn.running_mean.add_(shift)
    return model


def fuse_batchnorm(model):
    """every batch norm folded into the conv before it (a bias added); the norm left as an exact identity with its
    activation kept, so the graph and the outputs stay the same. Returns the number fused (all of them, checked)."""
    import torch
    pairs = [(model.conv_stem, model.bn1), (model.conv_head, model.norm_head)]
    for b in model.modules():
        name = type(b).__name__
        if name == "ConvNormAct":
            pairs.append((b.conv, b.bn))
        elif name == "EdgeResidual":
            pairs += [(b.conv_exp, b.bn1), (b.conv_pwl, b.bn2)]
        elif name == "ConvBnAct":
            pairs.append((b.conv, b.bn1))
    with torch.no_grad():
        for conv, bn in pairs:
            g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            conv.weight.mul_(g.view(-1, *([1] * (conv.weight.dim() - 1))))
            b0 = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
            conv.bias = torch.nn.Parameter(bn.bias + (b0 - bn.running_mean) * g)
            bn.weight.fill_(1)
            bn.bias.zero_()
            bn.running_mean.zero_()
            bn.running_var.fill_(1 - bn.eps)
    n_bn = sum(isinstance(x, torch.nn.BatchNorm2d) for x in model.modules())
    assert len(pairs) == n_bn, "fused %d of %d batch norms" % (len(pairs), n_bn)
    return len(pairs)


def _block_convs(b):
    name = type(b).__name__
    if name == "EdgeResidual":
        return [b.conv_exp, b.conv_pwl]
    if name == "UniversalInvertedResidual":
        return [x.conv for x in (b.dw_start, b.pw_exp, b.dw_mid, b.pw_proj, b.dw_end) if hasattr(x, "conv")]
    if name == "ConvBnAct":
        return [b.conv]
    raise ValueError("unknown block " + name)


def equalise(model, iterations=20):
    """cross-layer equalisation (Nagel et al. 2019, "Data-Free Quantization"): for two layers in a row, output
    channel i of the first divided by s_i and input channel i of the second multiplied by s_i, s_i = sqrt(r1/r2)
    (r = the channel's largest |weight|), so both ranges become sqrt(r1 r2). Exact in float because ReLU(x / s) =
    ReLU(x) / s for s > 0 (MobileNetV4-Conv: ReLU only) and average pooling is linear. Only pairs with no residual
    skip across them: inside a block, stem -> a first block without skip, last conv -> head conv -> classifier.
    Per-tensor weight quantization then wastes far less range on the small channels."""
    import torch
    blocks = [b for st in model.blocks for b in st]
    pairs = [p for b in blocks for p in zip(_block_convs(b), _block_convs(b)[1:])]
    if not getattr(blocks[0], "has_skip", True):
        pairs.append((model.conv_stem, _block_convs(blocks[0])[0]))
    cls = model.classifier[0] if isinstance(model.classifier, torch.nn.Sequential) else model.classifier
    pairs += [(_block_convs(blocks[-1])[-1], model.conv_head), (model.conv_head, cls)]

    def out_range(c):
        return c.weight.abs().reshape(c.weight.shape[0], -1).amax(1)

    def in_range(c):
        w = c.weight.abs()
        if isinstance(c, torch.nn.Linear):
            return w.amax(0)
        if c.groups == 1:
            return w.transpose(0, 1).reshape(w.shape[1], -1).amax(1)
        assert c.groups == w.shape[0] and w.shape[1] == 1, "depthwise or dense convs only"
        return w.reshape(w.shape[0], -1).amax(1)

    def scale_in(c, s):
        if isinstance(c, torch.nn.Linear):
            c.weight.mul_(s.view(1, -1))
        elif c.groups == 1:
            c.weight.mul_(s.view(1, -1, 1, 1))
        else:
            c.weight.mul_(s.view(-1, 1, 1, 1))

    # Dead channels (training left all-zero weights, the output is the bias alone) are left alone: with r ~ 0,
    # sqrt(r1 / r2) -> 0 and the iterations compound it (first try 2026-12-25: a dead depthwise channel scaled up
    # ~1e11, its constant output took the whole per-tensor range). Each channel's total scale is capped at 100x.
    dead, cap = 1e-3, 100.0
    total = [torch.ones(out_range(c1).shape) for c1, _ in pairs]
    with torch.no_grad():
        for _ in range(iterations):
            for k, (c1, c2) in enumerate(pairs):
                r1, r2 = out_range(c1), in_range(c2)
                live = (r1 > dead * r1.max()) & (r2 > dead * r2.max())
                s = torch.where(live, torch.sqrt(r1 / r2.clamp_min(1e-30)), torch.ones_like(r1))
                s = (total[k] * s).clamp(1 / cap, cap) / total[k]
                total[k] *= s
                c1.weight.div_(s.view(-1, *([1] * (c1.weight.dim() - 1))))
                c1.bias.div_(s)
                scale_in(c2, s)
    return len(pairs)


def spread(model):
    """mean over layers of (largest channel range / median channel range): what per-tensor scales suffer from"""
    import torch
    r = []
    for c in model.modules():
        if isinstance(c, (torch.nn.Conv2d, torch.nn.Linear)):
            x = c.weight.detach().abs().reshape(c.weight.shape[0], -1).amax(1)
            r.append(float(x.max() / x.median().clamp_min(1e-12)))
    return sum(r) / len(r)


def npu_head(model, size):
    """the head in layers Teflon gives the NPU (offline check 2026-12-25: MEAN and FULLY_CONNECTED were refused, so
    the model ran in two NPU pieces with the CPU between): the global pool as a fixed average pool over the last
    feature map, the classifier as a 1x1 convolution (as MobileNet V1's), then a reshape to [1, 1000]. Exact."""
    import torch
    k = size // 32
    with torch.no_grad():
        feat = model.forward_features(torch.zeros(1, 3, size, size))
    assert feat.shape[-2:] == (k, k), "last feature map %s, expected %dx%d" % (tuple(feat.shape), k, k)
    model.global_pool = torch.nn.AvgPool2d(k)
    lin = model.classifier
    conv = torch.nn.Conv2d(lin.in_features, lin.out_features, 1, bias=True)
    with torch.no_grad():
        conv.weight.copy_(lin.weight.view(lin.out_features, lin.in_features, 1, 1))
        conv.bias.copy_(lin.bias)
    model.flatten = torch.nn.Identity()
    model.classifier = torch.nn.Sequential(conv, torch.nn.Flatten(1))
    return k


def prepare(model, cle, head=False, size=256):
    """normalisation folded in; with cle also batch norms fused and the layers equalised; with head the NPU head"""
    fold_normalisation(model)
    info = {}
    if head:
        info["npu_head_pool"] = npu_head(model, size)
    if cle:
        info["bn_fused"] = fuse_batchnorm(model)
        info["spread_fused"] = spread(model)
        info["cle_pairs"] = equalise(model)
        info["spread_cle"] = spread(model)
    return info


def torch_eval(model, x_uint8, normalise, batch=100):
    import torch
    torch.set_num_threads(os.cpu_count())
    logits = []
    with torch.no_grad():
        for i in range(0, len(x_uint8), batch):
            x = torch.from_numpy(x_uint8[i:i + batch]).permute(0, 3, 1, 2).float()
            if normalise:
                x = (x / 255.0 - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
            logits.append(model(x).numpy())
    return np.concatenate(logits)


def tflite_eval(path, x_uint8, threads=16):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    try:
        it = Interpreter(model_path=path, num_threads=threads)
        it.allocate_tensors()
    except RuntimeError as e:                          # XNNPACK refuses some requantisation ratios
        print("XNNPACK refused (%s): builtin kernels" % str(e)[:80], flush=True)
        it = Interpreter(model_path=path, num_threads=threads,
                         experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    s_in, z_in = inp["quantization"]
    s_out, z_out = out["quantization"]
    res = []
    for img in x_uint8:
        x = img[None].astype(np.float32)
        if inp["dtype"] == np.uint8:                   # uint8 models (the board's V1) take the pixels as they are
            x = img[None]
        elif inp["dtype"] != np.float32:               # int8 (ours: float input = pixels 0..255): quantize
            x = np.clip(np.round(x / s_in + z_in), np.iinfo(inp["dtype"]).min, np.iinfo(inp["dtype"]).max)
        it.set_tensor(inp["index"], x.astype(inp["dtype"]))
        it.invoke()
        y = it.get_tensor(out["index"])[0].astype(np.float32)
        if out["dtype"] != np.float32:
            y = (y - z_out) * s_out
        res.append(y)
    return np.stack(res)


def scores(logits, labels, ref_top1=None, offset=0):
    top5 = np.argsort(-logits, axis=1)[:, :5] - offset
    r = dict(top1=float(np.mean(top5[:, 0] == labels)), top5=float(np.mean((top5 == labels[:, None]).any(1))),
             n=int(len(labels)))
    if ref_top1 is not None:
        r["agree_float_top1"] = float(np.mean(top5[:, 0] == ref_top1))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fold", "export", "quant", "eval", "all"])
    ap.add_argument("--model", default="mobilenetv4_conv_medium.e500_r256_in1k")
    ap.add_argument("--size", type=int, help="input size (default: the checkpoint's)")
    ap.add_argument("--calib", type=int, default=500, help="calibration images (left out of the accuracy set)")
    ap.add_argument("--limit", type=int, default=0, help="accuracy on the first N images only (quick check)")
    ap.add_argument("--extra", nargs="*", default=[], help="more .tflite files to score (e.g. the board's V1)")
    ap.add_argument("--cle", action="store_true", help="fuse batch norms + cross-layer equalisation (out/<tag>-cle)")
    ap.add_argument("--npu-head", action="store_true", help="average pool + 1x1-conv classifier (out/<tag>-npuhead)")
    a = ap.parse_args()
    import torch
    model, size, crop, cfg = timm_model(a.model)
    size = a.size or size
    tag = "%s-%d%s%s" % (a.model.split(".")[0], size, "-cle" if a.cle else "", "-npuhead" if a.npu_head else "")
    out = os.path.join(HERE, "out", tag)
    os.makedirs(out, exist_ok=True)
    res_path = os.path.join(out, "results.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    res.update(model=a.model, size=size, crop_pct=crop, calib=a.calib, mean=MEAN, std=STD)
    cal, acc = split(a.calib)
    if a.limit:
        acc = acc[:a.limit]
    labels = np.array([c for _, c in acc])
    steps = ["fold", "export", "quant", "eval"] if a.step == "all" else [a.step]
    t0 = time.time()
    x_acc = None
    folded_pt = os.path.join(out, "folded.pt")

    if "fold" in steps:
        x_acc = load_images(acc, size, crop)
        print("images: %d accuracy, %d calibration, %dx%d, crop %.3f (%.0f s)" % (len(acc), len(cal), size, size,
                                                                                crop, time.time() - t0), flush=True)
        lo = torch_eval(model, x_acc, normalise=True)
        res["float_timm"] = scores(lo, labels)
        res["prepare"] = prepare(model, a.cle, a.npu_head, size)
        lf = torch_eval(model, x_acc, normalise=False)
        res["float_folded"] = scores(lf, labels, ref_top1=lo.argmax(1))
        np.save(os.path.join(out, "float_top1.npy"), lf.argmax(1))
        torch.save(model.state_dict(), folded_pt)
        print("float:", res["float_timm"], "\nfolded:", res["float_folded"], flush=True)
    else:                                         # deterministic: the same weights as the fold step saved
        prepare(model, a.cle, a.npu_head, size)

    onnx_path, sm = os.path.join(out, "model.onnx"), os.path.join(out, "saved_model")
    if "export" in steps:
        x = torch.zeros(1, 3, size, size)
        torch.onnx.export(model, (x,), onnx_path, input_names=["input"], output_names=["logits"], opset_version=17,
                          dynamo=False)
        import subprocess
        subprocess.run([os.path.join(os.path.dirname(sys.executable), "onnx2tf"), "-i", onnx_path, "-o", sm, "-osd",
                        "-n", "-tb", "tf_converter"], check=True)     # 2.x default (flatbuffer_direct): no SavedModel
        print("exported:", sm, flush=True)

    if "quant" in steps:
        import tensorflow as tf
        x_cal = load_images(cal, size, crop).astype(np.float32)

        def rep():
            for img in x_cal:
                yield [img[None]]
        for kind, per_tensor in (("int8_pertensor", True), ("int8_perchannel", False)):
            c = tf.lite.TFLiteConverter.from_saved_model(sm)
            c.optimizations = [tf.lite.Optimize.DEFAULT]
            c.representative_dataset = rep
            c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            c.inference_input_type = tf.int8
            c.inference_output_type = tf.int8
            c._experimental_disable_per_channel = per_tensor
            path = os.path.join(out, "%s.tflite" % kind)
            with open(path, "wb") as f:
                f.write(c.convert())
            print("wrote", path, os.path.getsize(path), flush=True)

    if "eval" in steps:
        if x_acc is None:
            x_acc = load_images(acc, size, crop)
        ref = os.path.join(out, "float_top1.npy")
        ref_top1 = np.load(ref)[:len(labels)] if os.path.exists(ref) else None
        for kind in ("int8_pertensor", "int8_perchannel"):
            path = os.path.join(out, "%s.tflite" % kind)
            if os.path.exists(path):
                t1 = time.time()
                res[kind] = scores(tflite_eval(path, x_acc), labels, ref_top1)
                print(kind, res[kind], "(%.0f s)" % (time.time() - t1), flush=True)
        for path in a.extra:                          # a 224 uint8 model with a background class (the board's V1)
            x_e = load_images(acc, 224, 0.875)
            lg = tflite_eval(path, x_e)
            res["extra:" + os.path.basename(path)] = scores(lg, labels, offset=1 if lg.shape[1] == 1001 else 0)
            print(path, res["extra:" + os.path.basename(path)], flush=True)
    json.dump(res, open(res_path, "w"), indent=1)
    print("results:", res_path, "(%.0f s)" % (time.time() - t0))


if __name__ == "__main__":
    main()
