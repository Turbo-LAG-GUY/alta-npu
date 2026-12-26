#!/usr/bin/env python3
"""Alta Chat vision (2026-12-25, Jordan: "you can start the vision work"): an attached picture -> what an image
classifier sees in it -> one source for the turn, so the language model can talk about the picture.

The chat side (look(), note()) is standard library only: Alta Chat runs on the system Python, which has no numpy.
The model runs in a worker process with the venv's Python (ai_edge_litert + numpy + PIL):
  cpu   the worker runs LiteRT on the 4 A73 cores (about a second, most of it Python start-up)
  npu   the worker runs under scripts/npu-attempt (the global NPU lock, deadline, kernel-log check) with the Teflon
        delegate; refused (exit 75) while another NPU job holds the lock, e.g. Alta Chat's own engine -> cpu
  auto  npu when the model is in NPU_PROVEN and the NPU is free, else cpu
NPU_PROVEN lists the models that passed the NPU ladder with Jordan's OK (vision/VISION.md): MobileNet V1 (run 1,
2026-12-25, 7.65 ms). MobileNetV4, the default, is right on the NPU with the patched library (TEFLON_INT8 below: 67.2% top-1 at 18.7
ms vs the CPU's 66.3% at 30 ms; its ladder rung passed 2026-12-25) but is NOT in NPU_PROVEN on purpose: one picture through
npu-attempt took 26 s wall time (~15 s of npu-attempt's observation, ~8 s compiling the model) vs 0.64 s on the CPU, so
"npu when free" would make every picture turn ~25 s slower (VISION.md). The same holds for V1 if someone picks it.

Models (MODELS): MobileNet V1 (the kit's, 70% ImageNet top-1, proven on the NPU in the demo) and MobileNetV4
Conv-Medium (vision/pc/mnv4.py: per-tensor int8, the form etnaviv runs on the NPU), used when its file is present.
Usage: python3 chat/vision.py IMAGE [--backend cpu|npu|auto] [--model NAME] [--json]
"""
import argparse
import json
import os
import subprocess
import sys
import time

KIT = os.path.expanduser("~/alta-npu")
AI = os.path.expanduser("~/Documents/AI_Projects")
VENV_PY = AI + "/.venv/bin/python"
TEFLON = AI + "/mesa-axi-sram/build/src/gallium/targets/teflon/libteflon.so"   # the kit's default (isolation build)
# int8 models need the V7 int8 fixes (upstream/etnaviv-ml-fixes 0004-0007), which the kit tree lacks: the first NPU
# ladder (2026-12-25) gave MobileNetV4 a constant output with the kit library. mesa-llm has them (its isolation build).
# 2026-12-25 (Jordan: "point V4 at the patched library"): mesa-llm 31950f1a + the V7 interleave fix
# (vision/v7-interleave-fix.diff): without it MobileNetV4's 5x5 depthwise layers on 16-wide tiles are wrong.
TEFLON_INT8 = AI + "/npu-vision/lib/libteflon.so.cbba0ffb-v7il"
LABELS = KIT + "/models/imagenet_labels.txt"     # 1001 lines: "background" + ImageNet's 1000 classes
MODELS = {
    "mobilenetv4-medium": dict(
        name="MobileNetV4 (Conv-Medium)", path=AI + "/npu-vision/models/mobilenetv4_conv_medium-256-cle-npuhead-int8pt.tflite",
        size=256, crop=0.95, background=False, teflon=TEFLON_INT8),
    "mobilenet-v1": dict(
        name="MobileNet V1", path=AI + "/npu-demo/models/mobilenet_v1_1.0_224_quant.tflite",
        size=224, crop=0.875, background=True),
}
NPU_PROVEN = {"mobilenet-v1"}                     # model keys that passed the NPU ladder (VISION.md)
TOP = 3
WORKER_TIMEOUT = 60


def default_model():
    for key, m in MODELS.items():
        if os.path.exists(m["path"]):
            return key
    raise FileNotFoundError("no vision model file found (%s)" % ", ".join(m["path"] for m in MODELS.values()))


def pick_backend(backend, model):
    """auto -> npu for a model that passed the NPU ladder, else cpu (look() still falls back to cpu if the NPU is busy)"""
    if backend == "auto":
        return "npu" if model in NPU_PROVEN else "cpu"
    return backend


def look(path, backend="auto", model=None):
    """the picture at path -> dict(top=[[label, p]...], model, name, backend, ms, width, height, note?) or raises"""
    model = model or default_model()
    backend = pick_backend(backend, model)
    cmd = [VENV_PY, os.path.abspath(__file__), "--worker", path, "--model", model, "--backend", backend]
    env = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}   # the window's NPU guard must not follow
    note = None
    if backend == "npu":
        env["NPU_DEADLINE"] = "120"
        r = subprocess.run([KIT + "/scripts/npu-attempt", "VISION-" + model, "--"] + cmd, cwd=KIT, env=env,
                           capture_output=True, text=True, timeout=WORKER_TIMEOUT + 60)
        if r.returncode == 75:                    # the NPU is busy (Alta Chat's engine holds the lock): the CPU
            note, backend = "the NPU was busy, so the CPU looked", "cpu"
            cmd[-1] = "cpu"
            env.pop("NPU_DEADLINE")
        elif r.returncode:
            raise RuntimeError("vision worker on the NPU failed (%d): %s" % (r.returncode, r.stderr.strip()[-300:]))
    if backend == "cpu":
        env.update(OMP_NUM_THREADS="4")
        r = subprocess.run(["taskset", "-c", "2-5"] + cmd, env=env, capture_output=True, text=True,
                           timeout=WORKER_TIMEOUT)
        if r.returncode:
            raise RuntimeError("vision worker failed (%d): %s" % (r.returncode, r.stderr.strip()[-300:]))
    line = [x for x in r.stdout.splitlines() if x.startswith("{")][-1]
    res = json.loads(line)
    if note:
        res["note"] = note
    return res


def short_label(label):
    """"tench, Tinca tinca" -> "tench" """
    return label.split(",")[0].strip()


def labels(res):
    """the guesses' short names, for the agent's check of the reply"""
    return [short_label(lab) for lab, _ in res["top"]]


def note(res, name):
    """the source text the language model reads"""
    guesses = ", ".join("%s (%d%%)" % (short_label(lab), round(p * 100)) for lab, p in res["top"])
    text = ("An image classifier (%s, trained on 1,000 everyday categories) looked at the attached picture %s "
            "(%d x %d pixels). Its top guesses: %s." % (res["name"], name, res["width"], res["height"], guesses))
    if res["top"][0][1] < 0.3:
        text += " It is unsure: none of its guesses is likely."
    text += (" The classifier only names the main subject, from its 1,000 categories; it cannot read text, count "
             "things or describe the whole scene, and it can be wrong.")
    return text


# ---- the worker (venv Python)

def preprocess(path, size, crop):
    """as vision/pc/mnv4.py: the photo upright, shorter side to size / crop (bicubic), centre crop, RGB uint8"""
    import numpy as np
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")
    w, h = img.size
    short = size / crop
    nw, nh = (round(short), round(h * short / w)) if w <= h else (round(w * short / h), round(short))
    small = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    return np.asarray(small.crop((left, top, left + size, top + size)), dtype=np.uint8), (w, h)


def worker(path, model, backend):
    import numpy as np
    import ai_edge_litert.interpreter as tfl
    m = MODELS[model]
    t0 = time.perf_counter()
    x, (w, h) = preprocess(path, m["size"], m["crop"])
    delegates = [tfl.load_delegate(m.get("teflon", TEFLON))] if backend == "npu" else []
    try:
        it = tfl.Interpreter(model_path=m["path"], experimental_delegates=delegates, num_threads=4)
        it.allocate_tensors()
    except RuntimeError:                          # XNNPACK refuses some requantisation ratios: builtin kernels
        if delegates:
            raise
        it = tfl.Interpreter(model_path=m["path"], num_threads=4,
                             experimental_op_resolver_type=tfl.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    s_in, z_in = inp["quantization"]
    if inp["dtype"] == np.uint8:                  # uint8 models (V1) take the pixels as they are
        xin = x[None]
    else:                                         # int8 (vision/pc/mnv4.py: float input = pixels 0..255): quantize
        xin = x[None].astype(np.float32)
        if inp["dtype"] != np.float32:
            info = np.iinfo(inp["dtype"])
            xin = np.clip(np.round(xin / s_in + z_in), info.min, info.max)
    it.set_tensor(inp["index"], xin.astype(inp["dtype"]))
    t1 = time.perf_counter()
    it.invoke()
    t2 = time.perf_counter()
    y = it.get_tensor(out["index"])[0].astype(np.float32)
    s_out, z_out = out["quantization"]
    if out["dtype"] != np.float32 and s_out:
        y = (y - z_out) * s_out
    labels = [line.strip() for line in open(LABELS)]
    if m["background"]:                           # the V1 model: index 0 = background, already softmaxed
        probs = y
    else:
        labels = labels[1:]
        e = np.exp(y - y.max())
        probs = e / e.sum()
    if probs.sum() > 1.5 or probs.min() < 0:      # logits after all
        e = np.exp(probs - probs.max())
        probs = e / e.sum()
    order = np.argsort(-probs)[:TOP]
    print(json.dumps(dict(top=[[labels[i], round(float(probs[i]), 4)] for i in order], model=model, name=m["name"],
                          backend=backend, width=w, height=h, ms=round((t2 - t1) * 1e3, 1),
                          total_ms=round((t2 - t0) * 1e3, 1))))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--backend", choices=["cpu", "npu", "auto"], default="auto")
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a.image, a.model, a.backend)
    t0 = time.time()
    res = look(a.image, a.backend, a.model)
    if a.json:
        print(json.dumps(res))
        return
    print(note(res, os.path.basename(a.image)))
    print("(%s on the %s: %.1f ms model, %.2f s in all%s)" % (res["name"], res["backend"].upper(), res["ms"],
                                                             time.time() - t0, "; " + res["note"] if res.get("note")
                                                             else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
