#!/usr/bin/env python3
"""ask_pc.py: ask the LLM on the x86 PC's GPUs about big files; get a short answer with line numbers, not the file.

The model: Inkling 2 Mini since 2026-12-16 (Jordan: "Switch the model from qwen4 to inkling 2 mini"); Qwen4-35B-A3B
before, still selectable with ASK_PC_MODEL=qwen4 while its GGUF is on the PC. Per-model settings: MODELS below. The
history below was measured with Qwen4.

Built 2026-12-14 (Jordan: "build it") for Claude Code sessions. Default: excerpt.py picks the lines that answer the
question (-b 8000 tokens' worth, here on the board), the model reads them on the PC (thinking off) and answers
in a few sentences citing (L123). Tested on 7 note questions (alta-chat-data/eval/summary-20261214, qwen_eval.py
"excerpt8k"): 18/23 facts, the same as reading a 1000-token excerpt, in ~200 tokens, 0 wrong statements.
--whole (2026-12-15, Jordan: "use the SSD and extend the window"; the model reads up to 1M tokens): it reads the
WHOLE file instead of an excerpt. Up to ~56k tokens that runs in the fast profile (all on the GPUs). Bigger files
need the long profile (1M-token window, ~300 tokens/s reading): the file is read once, by a background job on the
PC that saves the processed context to the PC's SSD (llama-server slot save); later questions restore it in seconds
and only read what was appended since. Until that first read is done (PROGRESS.md, 593k tokens: 34 min, 8.4 GB on
the SSD; then ~1 min per answer), --whole answers from the excerpt and says so. Still a model's answer: check the cited lines before acting on a detail.
A usage audit of 62 session logs (2026-12-15) found that lookups like these were only 0.3-1.3% of Claude's tokens:
this is a convenience more than a saver.

Usage: ask_pc.py FILE [FILE ...] -q "question" [-b 8000] [--whole] [--cited] [--sentences 3] [--no-start]
       ask_pc.py --status | --stop
The server starts on demand (~15-45 s) through chat/pc/llm-ondemand.sh, which refuses to start while a PC GPU is
in use (a game) and stops the server after 30 idle minutes. When the PC is off, busy or failing, this prints why and
the excerpt at -fb tokens (default 1000) instead. The server listens on the PC's localhost only; this opens an ssh
tunnel to it (port 18440). Env: ASK_PC_MODEL (inkling2 | qwen4), ASK_PC_HOST (jordan@192.168.1.172),
ASK_PC_IDLE_MIN (30).
"""
import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import excerpt as E  # noqa: E402

HOST = os.environ.get("ASK_PC_HOST", "jordan@192.168.1.172")
PORT = 18440
URL = "http://127.0.0.1:%d" % PORT
HELPER = os.path.join(HERE, "pc", "llm-ondemand.sh")
PREPARE = os.path.join(HERE, "pc", "prepare.py")
PC_W = "~/Documents/AI_Projects/qwen-worker"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
TUNNEL_LOG = os.path.expanduser("~/.cache/alta-chat/ask_pc-tunnel.log")
SYSTEM = "You are a careful assistant. Use only the text you are given."          # as in the 2026-12-14 test
# per model: its launcher on the PC is run-KEY.sh (pc/llm-ondemand.sh); off / on = chat_template_kwargs for thinking
# off (ask_pc, pc_worker) and on (pc_worker --think); reason_room = tokens added to max_tokens for reasoning that
# "off" does not stop; read_tps = whole-file reading speed in the long profile (for the time estimates)
MODELS = {
    # Inkling 2 Mini (Thinking Machines; 24 layers, 6-17 looped 3 times = 48 per token; 26.4B MoE, 5.4B active; 1M
    # window). Measured on the PC 2026-12-16 (ggml-org NVFP4, both GPUs): fast 38 tokens/s out, ~480 in; long (1M,
    # --fit puts most experts in system RAM) 10 out, 98 in. It reasons a little even at reasoning_effort "none" (80-290
    # tokens; the model card says the lowest effort does not switch it off; neither does llama-server's top-level
    # reasoning_effort, and reasoning_budget_tokens 0 made it loop on empty thinking blocks), hence reason_room.
    # Sampling: temperature 1.0, top_p 1.0, top_k 0, min_p 0 (every guide, Unsloth's included; generation_config: 1.0)
    "inkling2": dict(name="Inkling 2 Mini", off=dict(reasoning_effort="none"), on=dict(reasoning_effort="medium"),
                     sampling=dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0),
                     think_sampling=dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0), reason_room=1000,
                     read_tps=100),
    "qwen4": dict(name="Qwen4", off=dict(enable_thinking=False), on=dict(enable_thinking=True),
                  sampling=dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5),  # non-thinking
                  think_sampling=dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0), reason_room=0, read_tps=300),
}
MODEL = os.environ.get("ASK_PC_MODEL", "inkling2")
if MODEL not in MODELS:
    sys.exit("ask_pc: ASK_PC_MODEL=%s: not one of %s" % (MODEL, ", ".join(MODELS)))
M = MODELS[MODEL]
NAME = M["name"]
SAMPLING = dict(M["sampling"], seed=1)
MAX_BUDGET = 20000      # excerpt tokens (the model's tokenizer counts up to ~1.7x more on tables/code; fast holds 64k)
FAST_MAX = 56000        # whole files up to this many model tokens run in the fast profile (64k window)
LONG_MAX = 950000       # the long profile's window is 1,048,576 tokens, shared with slot 0 (excerpts, pc_worker)
INLINE_MAX = 40000      # bigger files are read by a background job on the PC the first time (> ~2 min)
RESAVE_NEW = 4000       # re-save a whole-file context when a question had to read this many new tokens
WHOLE_SLOT = 1          # whole-file contexts live in slot 1 (where pc/prepare.py reads them); other questions use 0
N_CTX = {"fast": 65536, "long": 1048576}


class Unavailable(Exception):
    pass


def helper(cmd, force=False, timeout=60):
    env = ["PORT=%d" % PORT, "MODEL=%s" % MODEL]
    if os.environ.get("ASK_PC_IDLE_MIN"):
        env.append("IDLE_MIN=%d" % int(os.environ["ASK_PC_IDLE_MIN"]))
    if force:
        env.append("FORCE=1")
    try:
        with open(HELPER) as f:
            r = subprocess.run(SSH + [HOST, "%s bash -s -- %s" % (" ".join(env), cmd)], stdin=f,
                               capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise Unavailable("the PC (%s) did not answer within %d s" % (HOST, timeout))
    if r.returncode == 255:
        raise Unavailable("the PC (%s) does not answer ssh (off?)" % HOST)
    return r.returncode, (r.stdout + r.stderr).strip()


def pc_run(cmd, data=None, timeout=120):
    """a shell command on the PC (data -> its stdin); raises Unavailable"""
    try:
        r = subprocess.run(SSH + [HOST, cmd], input=data, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise Unavailable("the PC did not finish '%s' within %d s" % (cmd[:40], timeout))
    if r.returncode == 255:
        raise Unavailable("the PC (%s) does not answer ssh (off?)" % HOST)
    return r.returncode, r.stdout.decode(errors="replace")


def tunnel_up():
    try:
        socket.create_connection(("127.0.0.1", PORT), 1).close()
        return True
    except OSError:
        return False


def open_tunnel():
    os.makedirs(os.path.dirname(TUNNEL_LOG), exist_ok=True)
    with open(TUNNEL_LOG, "w") as err:      # not a pipe: ssh -f keeps it open after going to the background
        r = subprocess.run(SSH + ["-f", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30",
                                  "-L", "%d:127.0.0.1:%d" % (PORT, PORT), HOST],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, timeout=30)
    if r.returncode != 0 and not tunnel_up():
        raise Unavailable("could not open the ssh tunnel: %s" % open(TUNNEL_LOG).read().strip()[-200:])


def health():
    """'ok' | 'loading' | 'down' (not listening yet, or no tunnel)"""
    try:
        with urllib.request.urlopen(URL + "/health", timeout=3) as r:
            return "ok" if r.status == 200 else "loading"
    except urllib.error.HTTPError as e:
        return "loading" if e.code == 503 else "down"
    except (OSError, ValueError):            # refused, reset, remote end closed (the tunnel with no server behind)
        return "down"


def ensure_server(start, force, wait_s, log, profile="fast"):
    """-> (seconds spent starting, 0 when it was already up; the profile that runs); raises Unavailable"""
    t0 = time.monotonic()
    code, out = helper("start %s" % profile if start else "alive", force)   # "start" also marks a question
    if code == 3:
        raise Unavailable("the PC's GPUs are in use (%s); --force-start starts %s anyway" % (out, NAME))
    if code != 0:
        raise Unavailable("%s is not running (--no-start)" % NAME if not start else "%s did not start: %s" % (NAME, out))
    started = "STARTED" in out
    running = "fast" if profile == "any" else profile
    m = re.search(r"RUNNING \d+ (\w+)", out)
    if m:
        running = m.group(1)                  # e.g. long while a whole-file read runs
    if started:
        log("starting %s on the PC (%s profile, ~15-45 s) ..." % (NAME, "fast" if profile == "any" else profile))
    if not tunnel_up():
        open_tunnel()
    last_check = time.monotonic()
    while True:
        h = health()
        if h == "ok":
            return (time.monotonic() - t0 if started else 0.0), running
        if time.monotonic() - t0 > wait_s:
            raise Unavailable("%s was not ready after %d s (log: ~/Documents/AI_Projects/npu-llm/runs/pc-llm/"
                              "server.log on the PC)" % (NAME, wait_s))
        if time.monotonic() - last_check > 15:              # still loading, or did it die?
            last_check = time.monotonic()
            if helper("alive")[0] != 0:
                raise Unavailable("%s stopped while loading (see server.log on the PC)" % NAME)
        time.sleep(2)


def post(path, body, timeout=300):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        raise Unavailable("%s refused %s: %s" % (NAME, path, e.read().decode(errors="replace")[:300]))
    except OSError as e:
        raise Unavailable("lost %s during %s: %s" % (NAME, path, e))


def chat(body, timeout=300):
    r = post("/v1/chat/completions", body, timeout)
    c = r["choices"][0]
    out = (c["message"].get("content") or "").strip()
    if not out:
        raise Unavailable("%s gave an empty answer" % NAME)
    return out, c.get("finish_reason"), r.get("timings", {})


INSTRUCT = ("Answer using only the %s, in at most %d sentences. Keep the exact numbers, names and file names, and "
            "cite the line numbers you used, like %s. If the %s does not answer the question, say so.")


def excerpt_body(paths, question, text, sentences, max_tokens):
    multi = len(paths) > 1
    user = ("Excerpt of %s (each line starts with its line number, '...' = lines left out):\n\n%s\n\nQuestion: %s\n\n"
            % ("these files" if multi else paths[0], text, question)
            + INSTRUCT % ("excerpt", sentences, "(PROGRESS.md L123)" if multi else "(L123)", "excerpt"))
    return dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=user)],
                max_tokens=max_tokens + M["reason_room"], chat_template_kwargs=dict(M["off"]), cache_prompt=True,
                id_slot=0, **SAMPLING)


def slots():
    try:
        with urllib.request.urlopen(URL + "/slots", timeout=10) as r:
            return json.load(r)
    except (OSError, ValueError):
        return []


def make_room(need, running):
    """erase idle slots (not the whole-file one) whose cache would not leave room for `need` tokens"""
    used = {x["id"]: x.get("n_prompt_tokens", 0) for x in slots()}
    for x in slots():
        if x["id"] != WHOLE_SLOT and not x.get("is_processing") and used.get(x["id"]) and \
                sum(v for k, v in used.items() if k != WHOLE_SLOT) + need > N_CTX.get(running, 65536):
            post("/slots/%d?action=erase" % x["id"], {})
            used[x["id"]] = 0


def numbered(path):
    lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
    return "\n".join("L%d: %s" % (i, ln) for i, ln in enumerate(lines, 1))


def whole_body(path, text, question, sentences, max_tokens):
    """the file first and nothing that changes before it, so a saved context stays a prefix as the file grows"""
    user = ("File %s (each line starts with its line number):\n\n%s\n\nQuestion: %s\n\n" % (path, text, question)
            + INSTRUCT % ("file", sentences, "(L123)", "file"))
    return dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=user)],
                max_tokens=max_tokens + M["reason_room"], chat_template_kwargs=dict(M["off"]), cache_prompt=True,
                **SAMPLING)


def slot_key(path):
    """per model and file: a saved context only loads into the model that made it (the model is in the key since
    2026-12-16; the Qwen4 contexts saved before were deleted when the model became Inkling 2 Mini)"""
    return "whole-" + hashlib.sha1(("%s:%s" % (MODEL, os.path.abspath(path))).encode()).hexdigest()[:16]


def prepare_status(key):
    code, out = pc_run("cat %s/docs/%s.status 2>/dev/null" % (PC_W, key))
    try:
        return json.loads(out) if out.strip() else None
    except ValueError:
        return None


def start_prepare(key, body):
    pc_run("mkdir -p %s/docs && cat > %s/docs/%s.json" % (PC_W, PC_W, key), json.dumps(body).encode(), timeout=300)
    pc_run("cat > %s/prepare.py" % PC_W, open(PREPARE, "rb").read())
    r = subprocess.run(SSH + ["-f", HOST, "cd %s && setsid nohup python3 prepare.py %s > docs/%s.log 2>&1 < /dev/null &"
                              % (PC_W, key, key)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=60)
    if r.returncode != 0:
        raise Unavailable("could not start the whole-file read on the PC")


def ask_whole(a, log):
    """-> (answer, finish, note) or raises Unavailable / Pending(note)"""
    path = a.files[0]
    text = numbered(path)
    if len(text) / 2.0 > LONG_MAX * 1.3:
        raise Unavailable("the file is far beyond the 1M-token window")
    profile = "fast" if len(text) / 2.0 < FAST_MAX else "long"
    start_s, running = ensure_server(not a.no_start, a.force_start, a.wait, log, profile)
    n = len(post("/tokenize", {"content": text})["tokens"])
    if n > LONG_MAX:
        raise Unavailable("the file is %d tokens for %s, over the 1M window" % (n, NAME))
    if n > FAST_MAX and running != "long":
        s2, running = ensure_server(not a.no_start, a.force_start, a.wait, log, "long")
        start_s += s2
    body = whole_body(path, text, a.question, a.sentences, a.max_tokens)
    note = "the whole file, %dk tokens, %s profile" % (round(n / 1000), running)
    key = slot_key(path)
    saved = False
    if running == "long":
        code, out = helper("slots")
        saved = any(ln.split()[-1] == key + ".bin" for ln in out.splitlines() if ln.strip())
        held = pc_run("cat %s/docs/slot%d.key 2>/dev/null" % (PC_W, WHOLE_SLOT))[1].strip()
        s1 = next((x for x in slots() if x["id"] == WHOLE_SLOT), {})
        if held == key and s1.get("n_prompt_tokens", 0) > 0.9 * n:
            note += ", context already loaded"              # the last question (or the background read) left it there
        elif saved:
            make_room(n + 8000, running)
            pc_run("rm -f %s/docs/slot%d.key" % (PC_W, WHOLE_SLOT))
            t = time.monotonic()
            post("/slots/%d?action=restore" % WHOLE_SLOT, {"filename": key + ".bin"}, timeout=900)
            pc_run("echo %s > %s/docs/slot%d.key" % (key, PC_W, WHOLE_SLOT))
            note += ", context restored from the SSD in %.0f s" % (time.monotonic() - t)
        elif n > INLINE_MAX:
            st = prepare_status(key)
            if st and st.get("state") == "running":
                mins = (time.time() - st["started"]) / 60
                raise Pending("%s is still reading the whole file (started %.0f min ago; ~%.0f min in all at ~%d "
                              "tokens/s)" % (NAME, mins, n / M["read_tps"] / 60, M["read_tps"]))
            if st and st.get("state") == "failed" and time.time() - st.get("updated", 0) < 600:
                raise Unavailable("the whole-file read failed: %s" % st.get("error", "?"))
            start_prepare(key, whole_body(path, text, "(none yet)", a.sentences, 1))
            raise Pending("started reading the whole file on the PC (%dk tokens, ~%.0f min); it is saved to the SSD "
                          "when done, then --whole answers in seconds" % (round(n / 1000), n / M["read_tps"] / 60))
    body["id_slot"] = WHOLE_SLOT
    make_room(n + 8000, running)
    answer, why, tm = chat(body, timeout=1800)
    new = tm.get("prompt_n", 0)
    note += ", read %d new tokens" % new
    if running == "long":
        pc_run("echo %s > %s/docs/slot%d.key" % (key, PC_W, WHOLE_SLOT))
        if not saved or new > RESAVE_NEW:
            t = time.monotonic()
            post("/slots/%d?action=save" % WHOLE_SLOT, {"filename": key + ".bin"}, timeout=1800)
            note += ", context saved to the SSD (%.0f s)" % (time.monotonic() - t)
    return answer, why, note, start_s


class Pending(Exception):
    pass


CITE = re.compile(r"\bL(\d+)(?:\s*[-–]\s*L?(\d+))?|\blines? (\d+)(?:\s*[-–]\s*(\d+))?")


def cited_lines(answer, path, limit=40):
    lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
    want = set()
    for m in CITE.finditer(answer):
        a = int(m.group(1) or m.group(3))
        b = int(m.group(2) or m.group(4) or a)
        want.update(range(a, min(b, a + 10) + 1))
    return ["L%d: %s" % (n, lines[n - 1]) for n in sorted(want) if 0 < n <= len(lines)][:limit]


def main(argv):
    ap = argparse.ArgumentParser(prog="ask_pc.py", description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("-q", "--question")
    ap.add_argument("-b", "--budget", type=int, default=8000, help="excerpt size for the model, tokens (default 8000)")
    ap.add_argument("-fb", "--fallback-budget", type=int, default=1000,
                    help="excerpt size printed when the PC can't answer (default 1000)")
    ap.add_argument("--whole", action="store_true", help="the model reads the whole file (one file; up to 1M tokens)")
    ap.add_argument("--sentences", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=400, help="answer length cap (default 400)")
    ap.add_argument("--cited", action="store_true", help="also print the cited lines, copied from the file")
    ap.add_argument("--no-start", action="store_true", help="only use a running server")
    ap.add_argument("--force-start", action="store_true", help="start even when a PC GPU is in use")
    ap.add_argument("--wait", type=int, default=300, help="seconds to wait for a starting server (default 300)")
    ap.add_argument("--status", action="store_true", help="what runs on the PC")
    ap.add_argument("--stop", action="store_true", help="stop the model's server on the PC now")
    a = ap.parse_args(argv)
    log = lambda s: print("ask_pc: " + s, file=sys.stderr, flush=True)   # noqa: E731

    if a.status or a.stop:
        try:
            code, out = helper("stop" if a.stop else "status")
        except Unavailable as e:
            print("ask_pc: %s" % e)
            return 1
        print(out)
        if a.stop:                                   # the tunnel this script opened (ssh -f, its own process)
            subprocess.run(["pkill", "-f", "--", "-L %d:127.0.0.1:%d %s" % (PORT, PORT, HOST)])
            time.sleep(0.5)
        print("tunnel: %s" % ("open (127.0.0.1:%d)" % PORT if tunnel_up() else "closed"))
        return code
    if not a.files or not a.question:
        ap.error("give FILE ... and -q QUESTION (or --status / --stop)")
    for p in a.files:
        if not os.path.isfile(p):
            ap.error("not a file: %s" % p)
    if a.whole and len(a.files) != 1:
        ap.error("--whole takes one file")
    if not 500 <= a.budget <= MAX_BUDGET:
        ap.error("-b must be 500..%d" % MAX_BUDGET)

    t0 = time.monotonic()
    names = ", ".join(os.path.basename(p) for p in a.files)
    pending = None
    if a.whole:
        try:
            answer, why, note, start_s = ask_whole(a, log)
            return finish(a, answer, why, "%s on the PC read %s of %s" % (NAME, note, names), t0, start_s)
        except Pending as e:
            pending = str(e)
        except Unavailable as e:
            pending = "whole file not possible: %s" % e
    if pending and ("reading the whole file" in pending):   # the server is busy with that read: don't queue behind it
        print("[ask_pc: %s. Meanwhile the excerpt, -b %d:]" % (pending, a.fallback_budget))
        print(E.render(E.excerpt(a.files, a.question, a.fallback_budget)))
        return 0
    r = E.excerpt(a.files, a.question, a.budget)
    text = E.render(r)
    shown = sum(len({r["units"][i]["line"] for i in r["picked"] if r["units"][i]["file"] == fi})
                for fi in range(len(r["files"])))
    total = sum(len(f["lines"]) for f in r["files"])
    try:
        if not r["picked"]:
            raise Unavailable("no line of the file matches the question")
        start_s, _ = ensure_server(not a.no_start, a.force_start, a.wait, log, "fast")   # long is ~10x slower
        answer, why, _ = chat(excerpt_body(a.files, a.question, text, a.sentences, a.max_tokens))
    except Unavailable as e:
        print("[ask_pc: %s%s. The excerpt instead, -b %d:]" % (pending + "; " if pending else "", e,
                                                            a.fallback_budget))
        print(E.render(E.excerpt(a.files, a.question, a.fallback_budget)))
        return 0
    what = "%s on the PC read %d of %d lines (~%dk tokens) of %s" % (
        NAME, shown, total, round(E.est_tokens(len(text)) / 1000), names)
    return finish(a, answer, why, what + ("; NOT the whole file: " + pending if pending else ""), t0, start_s)


def finish(a, answer, why, what, t0, start_s):
    print(answer + (" …(cut at --max-tokens)" if why == "length" else ""))
    if a.cited:
        cl = cited_lines(answer, a.files[0]) if len(a.files) == 1 else []
        print("\n" + ("\n".join(cl) if cl else "(no line numbers to show)"))
    print("[ask_pc: %s; %.1f s%s. A model's answer: check the cited lines before acting on a detail.]" % (
        what, time.monotonic() - t0, ", incl. %.0f s starting it" % start_s if start_s else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
