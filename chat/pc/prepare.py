#!/usr/bin/env python3
"""prepare.py KEY: read one whole file into the PC LLM's context and save that context to the SSD.

For chat/ask_pc.py --whole (2026-12-15, Jordan: "use the SSD and extend the window"). Runs ON THE PC, copied there
and started detached by ask_pc.py, because a big file takes long to read once (PROGRESS.md, ~575k Qwen tokens: ~30
min at ~300 tokens/s in the long profile). Reads ~/Documents/AI_Projects/qwen-worker/docs/KEY.json (the exact
request ask_pc.py will send later, with a placeholder question), sends it to the local server in slot 1, then saves
slot 1 to slots/KEY.bin (llama-server --slot-save-path). Later questions restore that file (seconds) and only read
what was appended since plus the question. While it runs it touches the idle stamp, so the idle watchdog does not
stop the server, and holds runs/pc-llm/prepare.pid, so llm-ondemand.sh does not switch profile or model.
Status: docs/KEY.status (JSON: state running|done|failed, tokens, seconds).
"""
import json
import os
import shutil
import sys
import threading
import time
import urllib.request

W = os.path.expanduser("~/Documents/AI_Projects/qwen-worker")
RUNS = os.path.expanduser("~/Documents/AI_Projects/npu-llm/runs/pc-llm")
URL = "http://127.0.0.1:18440"
MIN_FREE = 10 << 30                 # leave this much of the PC's system SSD free


def post(path, body, timeout):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def main(key):
    status_path = os.path.join(W, "docs", key + ".status")
    t0 = time.time()

    def status(**kw):
        json.dump(dict(kw, key=key, started=t0, updated=time.time()), open(status_path, "w"))

    pid_path = os.path.join(RUNS, "prepare.pid")
    open(pid_path, "w").write(str(os.getpid()))
    done = threading.Event()

    def keep_awake():                      # the idle watchdog stops the server after N minutes without a question
        while not done.wait(60):
            os.utime(os.path.join(RUNS, "last-use"))
    threading.Thread(target=keep_awake, daemon=True).start()
    try:
        status(state="running")
        marker = os.path.join(W, "docs", "slot1.key")      # which file slot 1 holds (read by ask_pc.py --whole)
        if os.path.exists(marker):
            os.remove(marker)
        body = json.load(open(os.path.join(W, "docs", key + ".json")))
        body.update(max_tokens=1, id_slot=1, cache_prompt=True)
        r = post("/v1/chat/completions", body, timeout=6 * 3600)
        tm = r.get("timings", {})
        open(marker, "w").write(key + "\n")
        n = tm.get("prompt_n", 0) + tm.get("cache_n", 0)
        need = n * 21000                    # bytes, long profile (q8_0 KV): Qwen4 17.6 KB/token (DESIGN.md, 67.6k),
        #                                     Inkling 2 Mini 20.5 (RESULTS.md, 91k tokens -> 1.79 GB; 2026-12-16)
        free = shutil.disk_usage(os.path.join(W, "slots")).free
        if free - need < MIN_FREE:
            raise RuntimeError("not saved: ~%.1f GB needed, %.1f GB free, %d GB must stay free (llm-ondemand.sh "
                               "slots / rmslot NAME)" % (need / 1e9, free / 1e9, MIN_FREE >> 30))
        s = post("/slots/1?action=save", {"filename": key + ".bin"}, timeout=3600)
        status(state="done", tokens=n, seconds=time.time() - t0,
               prompt_per_second=tm.get("prompt_per_second"), saved_bytes=s.get("n_written"))
    except Exception as e:                  # noqa: BLE001
        status(state="failed", error=repr(e)[:500], seconds=time.time() - t0)
    finally:
        done.set()
        try:
            os.remove(pid_path)
        except OSError:
            pass


if __name__ == "__main__":
    main(sys.argv[1])
