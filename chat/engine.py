"""engine.py (2026-11-24): Alta Chat's side of the chat engine (jb_prefill --serve, llm/l3/jb_prefill.c).

The engine runs as its own systemd user unit (alta-chat-engine), so the model stays loaded if the window closes
or crashes, and it never inherits the window's environment (the window runs under the NPU guard). NPU mode goes
through scripts/npu-attempt -> npu-run, like every NPU job on this board: the global NPU lock, the kernel-error
watch, the STOP latch and a PROGRESS.md record. The engine ends itself before npu-run's deadline (--max-s), so
a long chat never trips the deadline latch.
"""
import json
import os
import socket
import subprocess
import sys

sys.path.append("/home/jordan/Documents/AI_Projects/.venv/lib/python3.12/site-packages")   # tokenizers only
from tokenizers import Tokenizer  # noqa: E402

AI = "/home/jordan/Documents/AI_Projects"
KIT = "/home/jordan/alta-npu"
# 20811b2f (2026-12-02) = 1bbe0063 + faster CPU glue: attention in blocks of 8 queries, the cached prefix read straight
# from the fp16 cache inside the attention, the cache store on 4 cores. Every bit = 1bbe0063 (glue-ladder.sh ALL PASSED
# on the NPU 2026-12-02: every hash = the 1bbe0063 ladder run, served ids =; offline 14/14 + serve): 135M pair at
# P = 300 -13% (1409 -> 1232 ms), the gain grows with the history. Jordan switched the app to it 2026-12-02.
# ENGINE = 1bbe0063 is the step back (same --pair support).
# 1bbe0063 (2026-12-02) = d56b97d3 + paired chunks (--pair, the PS3 / Cell double-buffering idea): a prompt segment of
# >= 513 new tokens runs two 256-token chunks interleaved, one chunk's CPU glue while the NPU computes the other's
# step. Bit-identical to d56b97d3 (pair-ladder.sh 6/6 on the NPU 2026-12-02, --serve --pair same ids; offline 16/16):
# 135M 1.24x, 1.7B ~1.15x on those segments, nothing else changes; +~30 MB. Jordan switched the app to it 2026-12-02.
# PAIR = False keeps 1bbe0063 without pairing (= d56b97d3's behaviour); ENGINE = d56b97d3 is the step back.
# d56b97d3 (2026-11-30) = 9e792865 + --readout zero: the glue reads each NPU step's outputs where the NPU wrote them,
# without the kernel's clean pass (zero-readout-ladder 9/9 PASS: logits bit-identical to 9e792865; read-out per
# chunk 135M 39 -> 13 ms, 1.7B ~248 -> 54 ms). Jordan switched the app to it 2026-12-01.
# 9e792865 (2026-11-29) = 399c19dd + SAVE / LOAD of a slot's cached prefix (--kv-dir): CPU-verified + NPU-proven.
# 399c19dd = 5947e6ad + --serve mlocks its own hot memory (int8 head, both slots' keys + values, the offset copies:
# ~445 MB for the 1.7B, under the 470 MiB RLIMIT_MEMLOCK) so other programs swap instead of the engine; NPU-proven
# 2026-11-29 (9-turn agent session, rc 0, trips 0). NPU mode keeps the proven binary until a session proves the new.
# 9e3f5d40 (2026-12-02, ~/alta-npu/lora/HANDOFF.md) = 20811b2f + --lora FILE@SLOT: a LoRA as a float side path beside
# the qkv step (CPU), per cache slot. Without --lora every bit = 20811b2f (lora-npu-ladder.sh L1 on the NPU: every hash +
# served ids = the 20811b2f glue ladder; CPU: lora-offline.sh). With the planner adapter on slot 1 (L2 on the NPU, the
# app's settings): 65/79 on the planner set with NO system prompt (fp32 69, simulator 67; today's 524-token prompt: sim
# 46, fp32 56). ENGINE = 20811b2f is the step back (then set PLANNER_LORA = False: it has no --lora).
ENGINE = AI + "/npu-llm/bin/jb_prefill-9e3f5d40"
# the planner LoRA (lora/export_adapter.py): the 1.7B's planner slot (1) runs it and agent.py drops the planner's system
# prompt when the engine reports it (info "lora": {"1": ...}); False = today's prompt again
PLANNER_LORA = True
# aaaf6fd4 (2026-12-03, chat/PROBE-PLAN.md) = 9e3f5d40 + --probe FILE: the topic probe (three small heads on layer 16's
# state: source about the question / reply sentence on subject / backed by the notes), SCORE requests in serve. Without
# --probe every bit = 9e3f5d40 (lora-offline.sh 4/4). NPU: probe_serve_test.py (scores = the PC simulator's, r 0.99) and
# two 8-turn agent sessions (runs/chat-agent-20261203-052331, -054322). Jordan switched the app to it 2026-12-03 ("Do 1
# 2 and 3"). PROBE = True runs PROBE_ENGINE with the probe (agent.py then scores sources and reply sentences); False =
# ENGINE (9e3f5d40) as before.
PROBE = True
PROBE_ENGINE = AI + "/npu-llm/bin/jb_prefill-aaaf6fd4"
PROBE_FILE = AI + "/npu-llm/models/jb/probe/topic-l16.jba"
# The probe's feature log (2026-12-03): 52818d8e = aaaf6fd4 + --probe-log FILE (ai-projects-a3; without the flag every
# bit = aaaf6fd4, lora-offline 4/4; NPU scores equal, runs/plog-offline-52818d8e). Each SCOREd span's head input goes
# to PROBE_LOG_DIR/features.plog (mode 600, stops at PROBE_LOG_GB) and agent.py writes the texts beside it, so the
# heads can be retrained on Jordan's own chats (training/probe/). It keeps more of his conversations: on since
# 2026-12-03 ~20:45 on his word in the chat session ("yes, log my chats"); False = aaaf6fd4 without a log.
PROBE_LOG = True
PROBE_LOG_ENGINE = AI + "/npu-llm/bin/jb_prefill-52818d8e"
PROBE_LOG_DIR = AI + "/alta-chat-data/probe-log"
PROBE_LOG_GB = 16
PAIR = True                    # 1bbe0063 and later: --pair (NPU backend only; the CPU backend doesn't chunk)
ENGINE_PROVEN = AI + "/npu-llm/bin/jb_prefill-9e792865"   # proven in chat sessions on the NPU (399c19dd before it)
# 5947e6ad: offset-ladder.sh 7/7 on 2026-11-26 (Jordan's OK; runs/llm-offset-ladder-20261126-214130): default path
# bit-identical to the share ladder (135M, 1.7B), offset chunks vs decode no worse than the first chunk (1.7B p0=256
# KL 0.093 / top-1 89.1%, p0=700 0.112 / 90.6%; p0=0 0.124 / 91.4%), 2 slots + a shifted chunk, trips 0, no warnings
NEW_ENGINE_NPU_PROVEN = True    # d56b97d3: zero-readout-ladder 9/9 on the NPU 2026-11-30 (chunks; --serve uses the same
                                # run_step); False = back to 9e792865 (no --readout option there)
# Context modes (2026-12-09, Jordan: "Wire it into Alta Chat", "add a 2048 and 4096 context mode"): the chat slot's
# size, picked on the setup page. A model's ctx is its standard mode (the engines above, half cache, unchanged). Its
# kvq_ctx sizes run the compressed k6v4 cache (~/alta-npu/llm/DESIGN.md "TurboQuant-style KV cache, step 2"):
# 1b4c3b81 = 52818d8e + JB_KVQ=1: keys 6 bits / values 4 bits after a random rotation, the newest 128 tokens also as
# halves; 63 KiB per token instead of 192. Without JB_KVQ every bit = 52818d8e. CPU-checked: 1.7B KL vs an fp32 cache
# 1.2e-3..4.5e-3 (1.2e-3 at positions 3800-4056), serve / SAVE / LOAD / --pair all pass. The NPU's part of a chunk is
# unchanged; llm/l3/kvq-ladder.sh passed 5/5 on the NPU on 2026-12-10 (runs/llm-kvq-ladder-20261210-050223).
# 4096: the offset values (34 MB) stay swappable (over RLIMIT_MEMLOCK, the rest is locked); prompt chunks late in a
# long chat take longer (the CPU attention over the history: ~2 s per 256 tokens at 700 cached, ~12 s at 3,000),
# whatever the cache format.
KVQ_ENGINE = AI + "/npu-llm/bin/jb_prefill-1b4c3b81"              # CPU backend
KVQ_SRAM_ENGINE = AI + "/npu-llm/bin/jb_prefill-sram-1b4c3b81-npuiso"    # NPU backend (build-prefill-sram.sh JB_SRC / JB_OUT)
# -npuiso (2026-12-25, Jordan): the same engines built from the NPU-isolation mesa-llm tree (the NPU maps only the
# engine's own AXI SRAM reservation); prompt logits byte-identical to the old builds on the NPU
# (research/npu-sram-isolation/llm-logit-check.sh). Old builds: drop "-npuiso" here and below (engine.py.pre-npuiso)
KVQ_ENV = ["JB_KVQ=1"]
# NPU backend: the compressed modes were CPU-only until an NPU check passed (as NEW_ENGINE_NPU_PROVEN for the engines).
# kvq-ladder.sh 5/5 PASS 2026-12-10; turned on by Jordan the same day.
KVQ_NPU_PROVEN = True
UNIT = "alta-chat-engine"
RUNDIR = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "alta-chat")
SOCK = os.path.join(RUNDIR, "engine.sock")
STATUS = SOCK + ".status"
# saved cache prefixes (planner prompt, topic packs): on the SD card with the rest of the chat data (Jordan,
# 2026-11-29: keeps the cache writes off the system disk); private like the knowledge base
KVDIR = AI + "/alta-chat-data/kvcache"

MODELS = {
    "SmolLM2 135M": dict(packs=AI + "/npu-llm/models/jb/real-135m", aux=AI + "/npu-llm/models/jb/aux-135m/model.jba",
                         tok=AI + "/npu-llm/models/SmolLM2-135M-Instruct/tokenizer.json", ctx=2048, planner=768,
                         label="135M", route="rules",       # too small for function calling: cue-word routing
                         env=[], mem_mb=600),
    "SmolLM2 1.7B": dict(packs=AI + "/npu-llm/models/jb/real-1p7b-split4",
                         aux=AI + "/npu-llm/models/jb/aux-1p7b/model.jba",
                         tok=AI + "/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json", ctx=1024, logical_ctx=8192, planner=640,
                         label="1p7b", route="model",       # its own function-calling format (~27/32 on the test set)
                         # int8 head: 101 MB per token instead of 201 MB of evictable file pages (x86 PC, the float
                         # model's own hidden states: KL 5.6e-4 / 1.8e-3, ppl 2.176 -> 2.186 / 24.19 -> 24.10)
                         env=["JB_HEAD8=1"], mem_mb=2500,
                         # context modes with the k6v4 cache: chat size -> engine memory vs the standard mode, MB
                         # (cache + window + the offset copies + probe states; planner 640 in all; the 4096 engine's
                         # own printout: slot 0 264 MB of codes + 25 MB window, 33.6 MB probe states)
                         kvq_ctx={2048: -80, 4096: 105},
                         lora=AI + "/npu-llm/models/jb/lora/planner-qv-r8-v2.jba"),   # planner slot (PLANNER_LORA)
}


def context_modes(model):
    """[(ctx, compressed)] for the setup page: the model's standard size, then its k6v4 sizes"""
    m = MODELS[model]
    return [(m["ctx"], False)] + [(c, True) for c in sorted(m.get("kvq_ctx", {}))]


def _kvq(model, ctx):
    return ctx in MODELS[model].get("kvq_ctx", {})
# the driver settings of the passing LLM ladders (prefill5-ladder.sh, share-ladder.sh)
NPU_ENV = ["ETNA_ML_KEEP_IMAGE_CACHE=1", "ETNA_ML_V7_TILE_FIT=262144", "ETNA_ML_EXACT_BO=1",
           "ETNA_ML_CACHED_COEFFS=1", "ETNA_ML_SHARE_TENSORS=1"]
# the 4 big cores (A73: CPUs 2-5); without it threads land on the A53s and every parallel loop waits for them. No
# OMP_WAIT_POLICY=active (the ladders' setting): it would spin 4 cores while the chat sits idle.
# GOMP_SPINCOUNT=3e7 (2026-12-02, Jordan): the 4 workers spin ~42 ms before sleeping, so they are still awake when the
# next NPU step's glue starts (the default 3e5 = ~1 ms: they slept in every NPU gap and waking them cost more than the
# glue). CPU decode 42-46 -> 38-39 ms/token (135M); prompt chunks on the NPU: serial -6%, paired -1..2% (glue-ladder
# Q7; the glue bench's ~2x was an emulation artefact); idle cost: 42 ms of spinning after the last token, then sleep
# as before. Results unchanged (thread wake-up only). Revert: drop it.
CPU_ENV = ["OMP_NUM_THREADS=4", "GOMP_CPU_AFFINITY=2-5", "GOMP_SPINCOUNT=30000000"]
SESSION_S = 3 * 3600          # the engine stops itself after this long; npu-run's deadline is 30 min later
IM_START, IM_END = 1, 2
SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"


def preflight(backend, model=None, ctx=None):
    """reasons not to start (empty list: OK)"""
    bad = []
    eng = ENGINE if backend != "npu" or NEW_ENGINE_NPU_PROVEN else ENGINE_PROVEN
    if model and ctx and _kvq(model, ctx):
        eng = KVQ_ENGINE
        if backend == "npu" and not KVQ_NPU_PROVEN:
            bad.append("The %d-token mode (compressed cache) has not had its NPU check yet: pick \"CPU only\", or "
                       "the standard %d-token mode" % (ctx, MODELS[model]["ctx"]))
    if not os.access(eng, os.X_OK):
        bad.append("engine binary missing: " + eng)
    if backend == "npu":
        if os.path.exists(KIT + "/runs/STOP"):
            bad.append("runs/STOP is set (an earlier NPU job hit a kernel error): Jordan reviews and clears it")
        if subprocess.run(["pgrep", "-i", "steam"], capture_output=True).returncode == 0:
            bad.append("Steam is running: close it first (it can land on the NPU)")
    return bad


def mem_available_mb():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) // 1024
    return -1


def warnings(model, ctx=None):
    """not blockers (Jordan: don't hold runs back for RAM), shown before loading"""
    w, need, avail = [], MODELS[model]["mem_mb"], mem_available_mb()
    need += MODELS[model].get("kvq_ctx", {}).get(ctx, 0)
    if avail < need:
        w.append("Only %d MB of memory free; %s wants about %d MB. It will run, but slowly if the board swaps "
                 "(close other programs, e.g. a second Claude session)." % (avail, model, need))
    return w


def unit_active():
    r = subprocess.run(["systemctl", "--user", "is-active", UNIT], capture_output=True, text=True)
    return r.stdout.strip() in ("active", "activating")


def start(model, backend, ctx=None):
    m = MODELS[model]
    ctx = ctx or m["ctx"]
    kvq = _kvq(model, ctx)
    if ctx != m["ctx"] and not kvq:
        raise ValueError("%s has no %d-token mode" % (model, ctx))
    if kvq and backend == "npu" and not KVQ_NPU_PROVEN:              # preflight says so first; a safety net
        raise ValueError("the %d-token mode has no NPU check yet (KVQ_NPU_PROVEN)" % ctx)
    os.makedirs(RUNDIR, exist_ok=True)
    for p in (SOCK, STATUS):
        try:
            os.unlink(p)
        except FileNotFoundError:
            pass
    new = backend != "npu" or NEW_ENGINE_NPU_PROVEN
    probe = new and PROBE and os.path.exists(PROBE_FILE) and os.access(PROBE_ENGINE, os.X_OK)
    plog = probe and PROBE_LOG and model == "SmolLM2 1.7B" and os.access(PROBE_LOG_ENGINE, os.X_OK)
    executable = (PROBE_LOG_ENGINE if plog else PROBE_ENGINE if probe else ENGINE) if new else ENGINE_PROVEN
    if backend == "npu" and new:
        sram_engine = AI + "/npu-llm/bin/jb_prefill-sram-npuiso"
        if os.access(sram_engine, os.X_OK):
            executable = sram_engine
    if kvq:                                                          # 1b4c3b81 = 52818d8e + JB_KVQ: every flag below
        executable = KVQ_SRAM_ENGINE if backend == "npu" and os.access(KVQ_SRAM_ENGINE, os.X_OK) else KVQ_ENGINE
        plog = probe and PROBE_LOG and model == "SmolLM2 1.7B"
    eng = [executable, "--npu" if backend == "npu" else "--ref", "--serve", SOCK]
    eng += ["--slots", "%d,%d" % (ctx, m["planner"])]               # both binaries have slots (5947e6ad on)
    if new:                                                          # 9e792865 on: SAVE / LOAD
        os.makedirs(KVDIR, mode=0o700, exist_ok=True)
        eng += ["--kv-dir", KVDIR]
        if backend == "npu":                                         # d56b97d3 on: zero-copy read-out
            eng += ["--readout", "zero"]
            if PAIR and "d56b97d3" not in ENGINE:                    # 1bbe0063 on: paired chunks
                eng += ["--pair"]
        if PLANNER_LORA and m.get("lora") and os.path.exists(m["lora"]):   # 9e3f5d40 on: the planner LoRA, slot 1
            eng += ["--lora", m["lora"] + "@1"]
        if probe and model == "SmolLM2 1.7B":                        # aaaf6fd4: the topic probe (made for the 1.7B)
            eng += ["--probe", PROBE_FILE]
            if plog:                                                 # 52818d8e: the feature log
                os.makedirs(PROBE_LOG_DIR, mode=0o700, exist_ok=True)
                eng += ["--probe-log", PROBE_LOG_DIR + "/features.plog", "--probe-log-max-gb", str(PROBE_LOG_GB)]
    eng += ["--max-s", str(SESSION_S), m["packs"], m["aux"]]
    menv = m["env"] + (KVQ_ENV if kvq else [])
    if backend == "npu":
        cmd = ["env"] + NPU_ENV + CPU_ENV + menv + ["NPU_DEADLINE=%d" % (SESSION_S + 1800),
                                                   KIT + "/scripts/npu-attempt", "CHAT-" + m["label"], "--"] + eng
    else:
        cmd = ["env"] + CPU_ENV + menv + eng
    subprocess.run(["systemctl", "--user", "reset-failed", UNIT], capture_output=True)
    return subprocess.run(["systemd-run", "--user", "--unit=" + UNIT, "--collect", "--working-directory=" + KIT,
                           "--description=Alta Chat engine (%s, %s, %d%s)" % (model, backend, ctx,
                                                                              " k6v4" if kvq else "")] + cmd,
                          capture_output=True, text=True)


def status():
    try:
        return open(STATUS).read().strip()
    except OSError:
        return ""


def journal_tail(n=15):
    r = subprocess.run(["journalctl", "--user", "-u", UNIT, "-n", str(n), "--no-pager", "-o", "cat"],
                       capture_output=True, text=True)
    return r.stdout.strip()


class Client:
    """one connection to the engine; lines in, lines out"""

    def __init__(self):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.connect(SOCK)
        self.f = self.s.makefile("rb")
        ready = self.f.readline().decode().strip()
        if not ready.startswith("READY "):
            raise RuntimeError("engine said: " + ready)
        self.info = json.loads(ready[6:])

    def send(self, line):
        self.s.sendall((line + "\n").encode())

    def gen(self, ids, max_new=256, temp=0.7, top_k=40, top_p=0.9, rep_pen=1.1, seed=0):
        """yields ("PREFILL", ms, path, new) / ("TOK", id) / ("END", reason, n, ms_per_token, prefill_ms); with
        --probe also ("SCORES", tag, [[source, subject, support] logits per span]) for SCOREs sent while it streams"""
        self.send("GEN %d %g %d %g %g %d %d %s" % (max_new, temp, top_k, top_p, rep_pen, seed, len(ids),
                                                    " ".join(map(str, ids))))
        while True:
            ln = self.f.readline().decode()
            if not ln:
                raise RuntimeError("the engine closed the connection")
            w = ln.split()
            if w[0] == "TOK":
                yield ("TOK", int(w[1]))
            elif w[0] == "PREFILL":                  # 5947e6ad adds: NPU chunks, decode steps
                yield ("PREFILL", float(w[1]), w[2], int(w[3])) + tuple(int(x) for x in w[4:6])
            elif w[0] == "END":
                yield ("END", w[1], int(w[2]), float(w[3]), float(w[4]))
                return
            elif w[0] == "SCORES":
                yield ("SCORES", w[1], self._triples(w[2:]))
            elif w[0] == "ERR":
                raise RuntimeError(ln[4:].strip())

    def slot(self, k):
        """the cache slot for the next GENs: 0 = chat, 1 = the agent's planner (its fixed prompt stays cached)"""
        self.send("SLOT %d" % k)
        ln = self.f.readline().decode().strip()
        if not ln.startswith("OK"):
            raise RuntimeError("engine said: " + ln)

    def cmd(self, line):
        """one request, one reply line: (True, words after OK) or RuntimeError"""
        self.send(line)
        ln = self.f.readline().decode().strip()
        if not ln.startswith("OK"):
            raise RuntimeError("engine said: " + (ln or "nothing"))
        return ln.split()[1:]

    def save(self, n, name):
        """the current slot's first n positions -> KVDIR/name (--kv-dir); -> (n, bytes, ms)"""
        w = self.cmd("SAVE %d %s" % (n, name))
        return int(w[0]), int(w[1]), float(w[2])

    def load(self, name):
        """KVDIR/name -> the current slot (its prefix); -> (n, ms)"""
        w = self.cmd("LOAD %s" % name)
        return int(w[0]), float(w[1])

    def stop(self):
        self.send("STOP")

    @staticmethod
    def _triples(w):
        v = [float(x) for x in w]                    # "nan": a position without a state
        return [v[i:i + 3] for i in range(0, len(v), 3)]

    def score_send(self, tag, spans):
        """--probe: ask for the heads on token spans [(a, b), ..] (positions a..b-1 of the current slot; <= 24).
        During a GEN the answer comes as its ("SCORES", tag, ..) event once the positions are decoded"""
        self.send("SCORE %s %s" % (tag, " ".join("%d %d" % (a, b) for a, b in spans[:24])))

    def score(self, tag, spans):
        """--probe, between GENs: -> [[source, subject, support] logits] per span"""
        self.score_send(tag, spans)
        ln = self.f.readline().decode().split()
        if not ln or ln[0] != "SCORES":
            raise RuntimeError("engine said: " + " ".join(ln))
        return self._triples(ln[2:])

    def quit(self):
        try:
            self.send("QUIT")
        except OSError:
            pass
        self.s.close()


class Conversation:
    """token ids of a chat, built piece by piece (the assistant's own ids kept verbatim, so the engine's cached
    prefix always matches)"""

    def __init__(self, tok_path, system=SYSTEM):
        self.tk = Tokenizer.from_file(tok_path)
        self.system = system
        self.reset()

    def enc(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def reset(self):
        self.ids = [IM_START] + self.enc("system\n" + self.system) + [IM_END] + self.enc("\n")

    def add_user(self, text):
        self.ids += [IM_START] + self.enc("user\n" + text) + [IM_END] + self.enc("\n")
        self.ids += [IM_START] + self.enc("assistant\n")

    def add_reply(self, toks):
        self.ids += list(toks) + ([] if toks and toks[-1] == IM_END else [IM_END]) + self.enc("\n")

    def text(self, toks):
        return self.tk.decode([t for t in toks if t not in (0, IM_END)], skip_special_tokens=False)
