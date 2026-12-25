#!/usr/bin/env python3
"""pc_worker.py: hand the LLM on the x86 PC a find job or a throwaway-script job; get back a short result.

The model: Inkling 2 Mini since 2026-12-16 (Jordan: "Switch the model from qwen4 to inkling 2 mini"); Qwen4 before
(ASK_PC_MODEL=qwen4 still selects it while its GGUF is on the PC). The test results below were measured with Qwen4.

Built 2026-12-15 (Jordan: "make it generate code and look for files ... yes build it and test it"). The aim is fewer
Claude tokens: instead of grep / find / read output (find) or a script + its output (script) landing in Claude's
context, the model does the steps and only its final answer comes back.
  find    "where is X / which file says Y": the model searches with read-only tools that run HERE on the board:
          search_notes (kb.py: the notes + memory index), grep, find_files, list_dir, read_file. Paths that hold keys
          or credentials are refused. Answer: path:line lines, a few words each.
  script  "compute X from these files": the model may look at the inputs with the same read tools, then writes Python
          that runs ON THE PC inside chat/pc/sandbox.py (Landlock + seccomp: reads only system dirs + its job folder,
          writes only its job folder, no network, numpy available), with the input files copied there. It fixes and
          reruns on errors. Answer: the result in <= 15 lines + how it was computed; the script stays on the PC.
The server is started through ask_pc.ensure_server (on-demand, refused while a PC GPU is in use, 30-min idle stop)
in the fast profile (64k window, all on the GPUs, ~2 s per step); a long server is switched back to fast (~20-45 s)
unless it is busy reading a whole file for ask_pc --whole (then the worker uses it, ~25-38 s per step). Full transcripts: ~/Documents/AI_Projects/alta-chat-data/pc-worker/ (private).
Results are a model's: check path:line before relying on it, and spot-check script results that matter.

Usage: pc_worker.py find "question" [--think] [--steps 14]
       pc_worker.py script "task" [-i FILE ...] [--timeout 120] [--think] [--steps 12]
"""
import argparse
import fnmatch
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ask_pc as AP  # noqa: E402

LOG_DIR = os.path.expanduser("~/Documents/AI_Projects/alta-chat-data/pc-worker")
SANDBOX = os.path.join(HERE, "pc", "sandbox.py")
PC_JOBS = "~/Documents/AI_Projects/qwen-worker/jobs"
HOME = os.path.expanduser("~")
RESULT_CAP = 8000          # chars of one tool result shown to the model
INPUT_CAP = 200 << 20      # bytes of input files per script run
SECRET = re.compile(r"/\.(ssh|gnupg|password-store|pki|aws|mozilla|docker)(/|$)|/\.local/share/keyrings|"
                    r"/\.config/(google-chrome|chromium|BraveSoftware|gh|rclone)(/|$)|/\.kube(/|$)|\.(pypirc|npmrc)$|\.netrc$|\.git-credentials$|credentials\.json$|"
                    r"\.(pem|key|p12|pfx)$|/id_(rsa|ed25519|ecdsa|dsa)[^/]*$|^/(proc|sys)(/|$)|/\.env$", re.I)
SKIP_DIRS = {".git", ".ssh", ".gnupg", "node_modules", "__pycache__", ".venv", "venv", ".cache", ".mozilla",
             "_build", ".ccache", "snap", "thinclient_drives", ".gvfs", "proc", "sys"}   # thinclient: xrdp FUSE, hangs
CARD = """You run on Jordan's Alta board (Libre Computer AML-A311D-CC: Amlogic A311D, arm64 Linux, user jordan,
home /home/jordan). Where things are:
- ~/alta-npu: the NPU project (a public git repo). PROGRESS.md = append-only log, one line per step
  ("- TIME boot=.. up=..s | STEP | STATUS | details"); RESULTS.md, README.md, CHANGELOG.md, CAPABILITIES.md.
  llm/ = the NPU LLM engine (DESIGN.md = its design log with "Resume here" sections; l3/ C engine jb_*.c; ref/
  Python reference). chat/ = Alta Chat (agent.py, kb.py, excerpt.py, ask_pc.py, AGENT-PLAN.md). research/ = one
  folder or .md per topic, often with a HANDOFF.md. incidents/ = hang reports. runs/ = run logs. upstream/ =
  patches. root-steps/ = numbered root scripts. Also npu-bench/, indicator/, memwatch/, training/, lora/, audit/.
- ~/Documents/AI_Projects: mesa-* (Mesa source trees: etnaviv, panfrost/panvk; huge, grep a src/ subfolder),
  panvk13/ (Vulkan geometry-shader notes: GEOMETRY-HANDOFF.md, GEOMETRY-STEPS-*.md), npu-llm/ (models, runs),
  npu-upscale/ (NPU game upscaler), dxvk-probe/, vk-cts/ (results), alta-chat-data/ (private), llama.cpp*.
- ~/.claude/projects/-home-jordan-Documents-AI-Projects/memory/: Claude's memory notes, one .md per topic
  (MEMORY.md = index).
Tips: search_notes searches an index of the notes, logs and memory (good for what / why / status questions) and
returns path:line hits; grep finds exact identifiers, numbers and file names. Use narrow paths: grep over all of ~
is slow and noisy. Read around a hit with read_file before answering."""
FIND = """Claude, a coding assistant, asks you to find something on this computer. Use the tools; several calls are
fine. When you know the answer, reply with ONLY the final answer: the file path(s) with line numbers (path:line)
and a few words each on what is there, at most 10 lines; quote a short key line when it helps. If it does not exist
or you cannot find it, say so and list where you looked. Never give a path or line you have not seen in a tool
result."""
SCRIPT = """Claude, a coding assistant, asks you to compute something with a Python script. You may first look at the
input files with the read tools, to see their format. Then call run_python. The script runs on another machine (an
x86 PC, Python 3.12 with numpy, tokenizers and yaml; no pandas, scipy or matplotlib; no network; no
multiprocessing) in an empty folder where each file listed in `inputs` is copied to inputs/ (names below); it sees
no other files. Print what the task asks for. If it fails or the numbers look wrong, fix it and run again. Final reply:
the result (numbers, a short table) in at most 15 lines, then one line on how you computed it. Do not paste the
script."""


def tool(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
READ_TOOLS = [
    tool("search_notes", "Search the index of notes, logs and memory files for a question or topic; returns the "
         "best passages with path:line.", {"query": S}, ["query"]),
    tool("grep", "Search files under a path for a regular expression (grep -rnE); returns path:line:text.",
         {"pattern": S, "path": S, "glob": dict(S, description="only files matching this name glob, e.g. *.c"),
          "ignore_case": B, "fixed": dict(B, description="pattern is a plain string"), "max_results": I},
         ["pattern", "path"]),
    tool("find_files", "Find files or folders whose name matches a glob (e.g. *HANDOFF*.md) under a path.",
         {"name": S, "path": S, "max_results": I}, ["name", "path"]),
    tool("list_dir", "List a folder: names, sizes, modification dates.", {"path": S}, ["path"]),
    tool("read_file", "Read lines of a text file, numbered.", {"path": S, "start_line": I, "num_lines": I}, ["path"]),
]
RUN_TOOL = tool("run_python", "Run a Python 3 script on the PC sandbox (numpy; no network). Files in inputs (paths "
                "on this computer) are copied to inputs/<file name>. Returns its output and exit code.",
                {"code": S, "inputs": {"type": "array", "items": S}, "timeout_s": I}, ["code"])


class Refused(Exception):
    pass


def safe_path(p, must_exist=True):
    if not p:
        raise Refused("no path given")
    p = os.path.normpath(os.path.expanduser(str(p).strip()))
    if not os.path.isabs(p):
        p = os.path.join(HOME, p)
    if SECRET.search(p):
        raise Refused("refused: %s may hold keys or credentials" % p)
    if must_exist and not os.path.exists(p):
        raise Refused("no such file or folder: %s" % p)
    return p


def cap(text, n=RESULT_CAP):
    return text if len(text) <= n else text[:n] + "\n[... %d more chars cut]" % (len(text) - n)


def t_search_notes(query):
    note = ""
    for extra in ([], ["--no-rerank"]):           # a reranker failure (kb.py handles null scores since 2026-12-16)
        r = subprocess.run([sys.executable, os.path.join(HERE, "kb.py"), "search", "-k", "6"] + extra + [str(query)],
                           capture_output=True, text=True, timeout=150, cwd=HERE)
        if "Traceback" not in r.stderr + r.stdout and r.returncode == 0:
            break
        note = "\n[search without reranking: the reranker failed]"
    if "Traceback" in r.stderr + r.stdout or r.returncode != 0:
        return "search_notes failed (%s); use grep instead" % (r.stderr.strip().splitlines() or ["?"])[-1][:200]
    return cap((r.stdout.strip() or "(no hits)") + note)


def t_grep(pattern, path, glob=None, ignore_case=False, fixed=False, max_results=40):
    p = safe_path(path)
    n = max(1, min(int(max_results or 40), 150))
    pattern = str(pattern)
    if pattern.startswith("(?i)"):                # a Perl flag: grep's -i
        pattern, ignore_case = pattern[4:], True
    perl = not fixed and re.search(r"\(\?|\\d|\\D|[+*?}]\?|\\b", pattern)   # Perl-only syntax: grep -P
    cmd = ["grep", "-rnIH", "-F" if fixed else ("-P" if perl else "-E"), "--color=never", "-m", "20"]
    if ignore_case:
        cmd.append("-i")
    if glob:
        cmd.append("--include=%s" % glob)
    cmd += ["--exclude-dir=%s" % d for d in sorted(SKIP_DIRS)]
    cmd += ["--exclude=*.pem", "--exclude=*.key", "--exclude=id_rsa*", "--exclude=id_ed25519*", "--exclude=id_ecdsa*",
            "--exclude=.netrc", "--exclude=*credentials*", "--exclude=.pypirc", "--exclude=.npmrc",
            "--", pattern, p]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=45, errors="replace")
        out = r.stdout
        err = [ln for ln in r.stderr.splitlines() if "Permission denied" not in ln and "No such file" not in ln]
        note = "\n[grep: %s]" % "; ".join(err)[:300] if err else ""
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        note = "\n[grep stopped after 45 s: use a narrower path]"
    lines = [ln[:300] for ln in out.splitlines() if not SECRET.search(ln.split(":", 1)[0])]
    more = len(lines) - n
    return cap(("\n".join(lines[:n]) or "(no matches)") + ("\n[%d more matches]" % more if more > 0 else "") + note)


def t_find_files(name, path, max_results=50):
    p = safe_path(path)
    n = max(1, min(int(max_results or 50), 200))
    out, t0, dev = [], time.monotonic(), os.stat(p).st_dev

    def same_fs(d):                                   # never walk into another mount (FUSE drives can block)
        try:
            return os.lstat(d).st_dev == dev
        except OSError:
            return False
    for root, dirs, files in os.walk(p):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not SECRET.search(os.path.join(root, d))
                   and same_fs(os.path.join(root, d))]
        for x in dirs + files:
            if fnmatch.fnmatch(x, name):
                out.append(os.path.join(root, x) + ("/" if x in dirs else ""))
        if len(out) > n or time.monotonic() - t0 > 30:
            break
    return "\n".join(out[:n]) + ("\n[more matches]" if len(out) > n else "") if out else "(nothing found)"


def t_list_dir(path):
    p = safe_path(path)
    if not os.path.isdir(p):
        return "not a folder: %s" % p
    rows = []
    for x in sorted(os.listdir(p))[:300]:
        fp = os.path.join(p, x)
        try:
            st = os.stat(fp)
            rows.append("%s%s  %d  %s" % (x, "/" if os.path.isdir(fp) else "", st.st_size,
                                          time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))))
        except OSError:
            rows.append(x)
    return cap("\n".join(rows)) or "(empty)"


def t_read_file(path, start_line=1, num_lines=150):
    p = safe_path(path)
    if os.path.isdir(p):
        return "a folder: use list_dir"
    a = max(1, int(start_line or 1))
    n = max(1, min(int(num_lines or 150), 250))
    out = []
    with open(p, encoding="utf-8", errors="replace") as f:
        for i, ln in enumerate(f, 1):
            if i >= a + n:
                out.append("[file continues after line %d]" % (i - 1))
                break
            if i >= a:
                out.append("%d: %s" % (i, ln.rstrip("\n")[:400]))
    return cap("\n".join(out)) or "(no lines there)"


_CLEANED = False


def input_names(paths):
    """inputs/<file name>; when two inputs share a name: <folder>-<file name>"""
    base = [os.path.basename(x) for x in paths]
    return [os.path.basename(os.path.dirname(x)) + "-" + b if base.count(b) > 1 else b for x, b in zip(paths, base)]


def t_run_python(code, inputs=None, timeout_s=120, _job=None):
    paths = [safe_path(x) for x in (inputs or [])]
    if sum(os.path.getsize(x) for x in paths) > INPUT_CAP:
        return "refused: inputs over %d MiB" % (INPUT_CAP >> 20)
    job = "%s-%s" % (time.strftime("%Y%m%d-%H%M%S"), uuid.uuid4().hex[:6])
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        data = code.encode()
        ti = tarfile.TarInfo("script.py")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
        for x, name in zip(paths, input_names(paths)):
            tf.add(x, arcname="inputs/" + name)
    AP.pc_run("mkdir -p %s/%s && tar -x -C %s/%s" % (PC_JOBS, job, PC_JOBS, job), buf.getvalue(), timeout=300)
    global _CLEANED
    if not _CLEANED:                               # once per worker run: drop job folders older than a week
        _CLEANED = True
        AP.pc_run("python3 - clean 7", open(SANDBOX, "rb").read(), timeout=60)
    t = max(5, min(int(timeout_s or 120), 600))
    code_, out = AP.pc_run("python3 - run %s %d" % (job, t), open(SANDBOX, "rb").read(), timeout=t + 60)
    if _job is not None:
        _job.append(job)
    return cap(out.strip(), 6000)


TOOLS = dict(search_notes=t_search_notes, grep=t_grep, find_files=t_find_files, list_dir=t_list_dir,
             read_file=t_read_file, run_python=t_run_python)


def call_tool(name, args, jobs):
    f = TOOLS.get(name)
    if not f:
        return "unknown tool %s" % name
    try:
        if name == "run_python":
            return f(_job=jobs, **args)
        return f(**args)
    except Refused as e:
        return str(e)
    except TypeError as e:
        return "bad arguments for %s: %s" % (name, e)
    except (OSError, subprocess.SubprocessError, AP.Unavailable) as e:
        return "%s failed: %s" % (name, e)


def parse_calls(msg):
    """llama-server's tool_calls; or Qwen4's own <function=...> tags left in the text"""
    calls = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = {}
        calls.append((c.get("id") or uuid.uuid4().hex[:12], fn.get("name"), args))
    if not calls:
        for n, body in re.findall(r"<function=([\w.-]+)>(.*?)</function>", msg.get("content") or "", re.S):
            args = {k: v.strip() for k, v in re.findall(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", body, re.S)}
            calls.append((uuid.uuid4().hex[:12], n, args))
    return calls


def shrink(messages, limit_chars=110000):
    """keep the conversation inside the window: shorten the oldest tool results first"""
    total = sum(len(json.dumps(m)) for m in messages)
    for m in messages:
        if total <= limit_chars:
            break
        if m.get("role") == "tool" and len(m["content"]) > 1200:
            total -= len(m["content"]) - 1200
            m["content"] = m["content"][:1200] + "\n[shortened: older result]"


def run(mode, task, inputs=(), think=False, steps=14, timeout=120, log=lambda s: None):
    t0 = time.monotonic()
    start_s, profile = AP.ensure_server(True, False, 300, log, "fast")   # long: 25-38 s per step, not ~2
    tools = READ_TOOLS + ([RUN_TOOL] if mode == "script" else [])
    user = task
    if mode == "script" and inputs:
        user += ("\n\nInput files (pass them all in run_python's inputs; the script sees each as inputs/NAME):\n"
                 + "\n".join("- %s -> inputs/%s" % (x, n) for x, n in zip(inputs, input_names(list(inputs)))))
    messages = [dict(role="system", content=(FIND if mode == "find" else SCRIPT) + "\n\n" + CARD),
                dict(role="user", content=user)]
    samp = AP.M["think_sampling"] if think else AP.M["sampling"]
    used, jobs, final, why, timing = [], [], None, None, []
    for step in range(steps + 1):
        last = step == steps
        if last:
            messages.append(dict(role="user", content="Stop using tools now and give your final answer."))
        body = dict(messages=messages, max_tokens=(4096 if think else 1500) + AP.M["reason_room"], seed=1,
                    cache_prompt=True, id_slot=0,
                    chat_template_kwargs=dict(AP.M["on"] if think else AP.M["off"]), **samp)
        if not last:
            body["tools"] = tools
        tq = time.monotonic()
        r = AP.post("/v1/chat/completions", body, timeout=900)
        timing.append(["llm", round(time.monotonic() - tq, 1), r.get("timings", {}).get("prompt_n"),
                       r.get("timings", {}).get("predicted_n")])
        msg = r["choices"][0]["message"]
        why = r["choices"][0].get("finish_reason")
        calls = parse_calls(msg) if not last else []
        if not calls:
            final = (msg.get("content") or "").strip()
            final = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", final, flags=re.S).strip()
            break
        am = dict(role="assistant", content=msg.get("content") or "",
                  tool_calls=[dict(id=i, type="function", function=dict(name=n, arguments=json.dumps(a)))
                              for i, n, a in calls])
        if msg.get("reasoning_content"):
            am["reasoning_content"] = msg["reasoning_content"]
        messages.append(am)
        for cid, name, args in calls:
            used.append(name)
            log("%s %s" % (name, json.dumps(args)[:120]))
            tt = time.monotonic()
            messages.append(dict(role="tool", tool_call_id=cid, content=call_tool(name, args, jobs)))
            timing.append([name, round(time.monotonic() - tt, 1)])
        shrink(messages)
    secs = time.monotonic() - t0
    os.makedirs(LOG_DIR, exist_ok=True)
    rec = dict(mode=mode, task=task, model=AP.MODEL, inputs=list(inputs), think=think, final=final, finish=why, tools=used,
               jobs=jobs, seconds=secs, timing=timing, start_s=start_s, profile=profile, messages=messages)
    json.dump(rec, open(os.path.join(LOG_DIR, "%s-%s.json" % (time.strftime("%Y%m%d-%H%M%S"), mode)), "w"), indent=1)
    return rec


def main(argv):
    ap = argparse.ArgumentParser(prog="pc_worker.py", description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["find", "script"])
    ap.add_argument("task")
    ap.add_argument("-i", "--input", action="append", default=[], help="input file for a script job (repeat)")
    ap.add_argument("--think", action="store_true", help="let the model think before each step (slower)")
    ap.add_argument("--steps", type=int, default=None, help="tool rounds (default find 14, script 12)")
    ap.add_argument("--timeout", type=int, default=120, help="seconds per script run (default 120)")
    a = ap.parse_args(argv)
    a.input = [os.path.abspath(os.path.expanduser(p)) for p in a.input]   # relative to here, not $HOME
    try:
        for p in a.input:
            safe_path(p)
    except Refused as e:
        ap.error(str(e))
    log = lambda s: print("pc_worker: " + s, file=sys.stderr, flush=True)   # noqa: E731
    try:
        rec = run(a.mode, a.task, a.input, a.think,
                  a.steps or (14 if a.mode == "find" else 12), a.timeout, log)
    except AP.Unavailable as e:
        print("[pc_worker: %s; do it yourself]" % e)
        return 1
    print(rec["final"] or "(no answer)")
    counts = {}
    for t in rec["tools"]:
        counts[t] = counts.get(t, 0) + 1
    print("[pc_worker: %s %s, %d tool calls (%s), %.0f s%s%s. A model's answer: check %s.]" % (
        AP.NAME, rec["profile"], len(rec["tools"]), ", ".join("%s x%d" % kv for kv in counts.items()) or "none",
        rec["seconds"], ", incl. %.0f s starting it" % rec["start_s"] if rec["start_s"] else "",
        "; scripts on the PC: %s/%s" % (PC_JOBS, rec["jobs"][-1]) if rec["jobs"] else "",
        "path:line before relying on it" if a.mode == "find" else "a number that matters"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
