#!/usr/bin/env bash
# offline_check.sh - fake-NPU dumps (teflon_offline.sh: bwrap, empty /dev, nothing runs) of the ladder's models with
# the kit library and the mesa-tpsplit library, then:
#   1. split library, switches unset: every NN/TP config field-identical to the kit's (addresses ignored);
#   2. every switch setting the ladder uses: verify_split.py (same input->output byte pairs as the kit, outputs unique).
# CPU only, no OK needed. Usage: research/tp-transpose/offline_check.sh
set -u
AI=/home/jordan/Documents/AI_Projects
D=/home/jordan/alta-npu/research/tp-transpose
T=/home/jordan/alta-npu/research/port/tools
PY=$AI/.venv/bin/python
KIT=$AI/mesa-axi-sram/build/src/gallium/targets/teflon/libteflon.so
SPLIT=$AI/mesa-tpsplit/build/src/gallium/targets/teflon/libteflon.so
OUT=$D/offline
fail=0
dump() { # NAME LIB STEM [ENV=VAL...]
   local name=$1 lib=$2 stem=$3; shift 3
   env -u ETNA_ML_TP_SPLIT -u ETNA_ML_TP_DETILE "$@" TEFLON_OFFLINE_DEBUG=ml_msgs,dump_shaders \
      $T/teflon_offline.sh "$OUT/$name" "$lib" "$D/models/$stem.tflite" "$D/models/${stem}_reference.npz" >/dev/null \
      || { echo "dump failed: $name"; fail=1; }
}
same_fields() { # DIR_A DIR_B
   $PY -I - "$1" "$2" <<'EOF' || fail=1
import glob, os, sys
sys.path.insert(0, "/home/jordan/alta-npu/research/port/tools")
import tp_decode as D
a, b = sys.argv[1:3]
fa = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a, "mesa-nn-*.bin")) + glob.glob(os.path.join(a, "mesa-tp-*.bin")))
fb = sorted(os.path.basename(f) for f in glob.glob(os.path.join(b, "mesa-nn-*.bin")) + glob.glob(os.path.join(b, "mesa-tp-*.bin")))
bad = [] if fa == fb else ["files %s vs %s" % (fa, fb)]
for f in fa if not bad else []:
    x, y = D.decode(os.path.join(a, f)), D.decode(os.path.join(b, f))
    bad += ["%s %s %s != %s" % (f, k, x[k], y[k]) for k in x if "address" not in k and x[k] != y.get(k)]
print("%s vs %s: %d configs, %s" % (os.path.basename(a), os.path.basename(b), len(fa), "fields identical" if not bad else "DIFFER: " + "; ".join(bad[:5])))
sys.exit(1 if bad else 0)
EOF
}
vs() { # verify_split.py args; print its op lines, keep its exit code
   local out rc
   out=$($PY -I $D/verify_split.py "$@"); rc=$?
   echo "$out" | grep -v "^VERIFY PASS"
   [ $rc = 0 ] || fail=1
}
for s in t112x112x256 t224x224x64 t448x448x16 t112x112x64; do
   for v in plain inplanar outplanar; do
      dump kit-${s}_$v "$KIT" ${s}_$v
      dump unset-${s}_$v "$SPLIT" ${s}_$v
      same_fields "$OUT/kit-${s}_$v" "$OUT/unset-${s}_$v"
   done
   for c in 2 4; do dump split$c-${s}_plain "$SPLIT" ${s}_plain ETNA_ML_TP_SPLIT=$c; done
   dump split4-${s}_outplanar "$SPLIT" ${s}_outplanar ETNA_ML_TP_SPLIT=4
   vs "$OUT/kit-${s}_plain" "$OUT/split2-${s}_plain" "$OUT/split4-${s}_plain"
   vs "$OUT/kit-${s}_outplanar" "$OUT/split4-${s}_outplanar"
done
s=t112x112x256_plain
dump detile1-$s "$SPLIT" $s ETNA_ML_TP_DETILE=1
dump detile112-$s "$SPLIT" $s ETNA_ML_TP_DETILE=112
dump split4detile1-$s "$SPLIT" $s ETNA_ML_TP_SPLIT=4 ETNA_ML_TP_DETILE=1
vs "$OUT/kit-$s" "$OUT/detile1-$s" "$OUT/detile112-$s" "$OUT/split4detile1-$s"
echo "OFFLINE CHECK $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
