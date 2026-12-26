#!/bin/bash
# Build the NPU-isolation Teflon libraries in the three trees, after the npuiso kernel build (runs detached).
# Per tree: save the working libteflon.so (the kit and scripts load it directly), build, keep the result as
# libteflon.so.<sha8>-npuiso, put the saved working library back (checked by sha256). Defaults never change.
set -uo pipefail
cd /home/jordan/Documents/AI_Projects
while systemctl --user is-active -q npuiso-kbuild; do sleep 60; done
echo "kernel build finished: $(tail -1 alta-filecache/kernel-v2-npuiso/build.log)"
rc=0
for t in mesa-axi-sram mesa-strips mesa-llm; do
    d=$t/build/src/gallium/targets/teflon; w=$d/libteflon.so
    echo "=== $t $(date -Is)"
    before=$(sha256sum < $w | cut -c1-64); cp -p $w $w.pre-npuiso
    if ninja -C $t/build -j3 src/gallium/targets/teflon/libteflon.so > /tmp/claude-1000/npuiso-$t.ninja.log 2>&1; then
        s=$(sha256sum < $w | cut -c1-8); cp -p $w $d/libteflon.so.$s-npuiso
        strings $d/libteflon.so.$s-npuiso | grep -q 'its own reservation (dma-buf)' && echo "built $d/libteflon.so.$s-npuiso" \
            || { echo "FAILED: $t built but the isolation string is missing"; rc=1; }
    else
        echo "FAILED: ninja in $t (log /tmp/claude-1000/npuiso-$t.ninja.log)"; tail -5 /tmp/claude-1000/npuiso-$t.ninja.log; rc=1
    fi
    cp -p $w.pre-npuiso $w && [ "$(sha256sum < $w | cut -c1-64)" = "$before" ] && rm $w.pre-npuiso \
        && echo "working libteflon.so restored (${before:0:8})" || { echo "RESTORE FAILED for $w (copy kept: $w.pre-npuiso)"; rc=1; }
done
echo "EXIT=$rc"
