#!/usr/bin/env python3
"""kb.py (2026-11-26): Alta Chat's knowledge base -- local RAG over the whole board.

One SQLite file (DATA/kb.sqlite, OUTSIDE the public alta-npu repo: it holds file contents) with two searches:
- keyword (BM25, SQLite FTS5) over every readable text file under the roots: notes, code, configs, logs, PDFs;
- meaning (bge-small-en-v1.5, 384 dims) over "tier 0" = Jordan's own notes and documents, embedded in idle time.
The two candidate lists are merged (reciprocal rank fusion) and the best few are reranked by jina-reranker-v1-tiny-en.

Measured on the A73s (2026-11-26, llama-server, Q8_0, 4 threads): bge-small ~200 tok/s, one query 74 ms, 75 MB;
jina-tiny rerank 707 tok/s, 89 MB; BGE-M3 29 tok/s, one query 1.0 s, 777 MB (not used: English only, 7x slower).
The system holds ~281k text files / 5.3 GB (mostly upstream source trees): dense embedding of all of it would take
months on this CPU, so code and upstream trees get keyword search only ("tier 1"), reranked at query time.

Files are deduplicated by content hash (the board holds ~10 copies of the Mesa tree). Build output directories
(build.ninja / CMakeCache.txt inside) are skipped. Secrets are never indexed: a path deny list (ssh / gpg keys,
browser profiles, keyrings, credential files, ~/.claude except its memory notes, ~/.codex, gh tokens) plus a
per-chunk secret scan (private keys, API tokens, password assignments).

Embedding runs only while the chat engine is stopped and no NPU job holds the lock (checked read-only through
/proc/locks, never by taking the lock), at nice 19, so it never competes with chat decode or an NPU measurement.

CLI:  kb.py index [--no-embed] [--embed-only] [--limit-s S]   kb.py search QUERY [-k N] [--no-rerank]   kb.py stats
"""
import fnmatch
import glob
import hashlib
import http.client
import json
import math
import os
import re
import socket
import sqlite3
import subprocess
import sys
import threading
import time

sys.path.append(os.path.expanduser("~/Documents/AI_Projects/.venv/lib/python3.12/site-packages"))
import numpy as np  # noqa: E402

HOME = os.path.expanduser("~")
AI = HOME + "/Documents/AI_Projects"
DATA = os.environ.get("ALTA_KB_DATA", AI + "/alta-chat-data")   # private: never inside ~/alta-npu (public repo)
DB = DATA + "/kb.sqlite"
VEC, VEC_IDS = DATA + "/vecs.npy", DATA + "/vec_ids.npy"
CONFIG = os.environ.get("ALTA_KB_CONFIG", HOME + "/.config/alta-chat/kb.json")
LLAMA = AI + "/llama.cpp/build/bin/llama-server"
MODELS = AI + "/npu-llm/models/rag"
EMBED_MODEL = MODELS + "/bge-small-en-v1.5-q8_0.gguf"
RERANK_MODEL = MODELS + "/jina-reranker-v1-tiny-en-Q8_0.gguf"
RUNDIR = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "alta-chat")
EMBED_SOCK, RERANK_SOCK = RUNDIR + "/embed.sock", RUNDIR + "/rerank.sock"
NPU_LOCK = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "alta-npu.lock")
CHAT_UNIT = "alta-chat-engine"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "     # bge v1.5 query instruction
DIM = 384

DEFAULTS = dict(first_roots=[HOME + "/alta-npu", HOME + "/.claude/projects/*/memory", HOME + "/Documents/AI_Projects"],
                roots=[HOME, "/etc", "/usr/share/doc", "/usr/share/man", "/opt", "/usr/local", "/srv"],
                extra_roots=[HOME + "/.claude/projects/*/memory"],          # Claude's notes on the projects
                deny=[], max_bytes=4_000_000)

# ---------------------------------------------------------------- what is never indexed
DENY_NAMES = {".ssh", ".gnupg", ".password-store", ".pki", "keyrings", ".mozilla", ".thunderbird",
              "thinclient_drives",                          # xrdp drive redirection: finds stall in it
              ".cache", ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "site-packages",
              "dist-packages", "lost+found", "Trash", ".Trash-1000", ".npm", ".cargo", ".rustup", ".gradle",
              ".m2", "SteamLibrary", "Steam", ".steam", "shell-snapshots",
              "asic_reg"}                                  # the kernel's AMD GPU register headers: ~hundreds of MB of #defines
DENY_PREFIX = [HOME + p for p in ("/.claude", "/.codex", "/.config/gh", "/.docker", "/.aws", "/.kube", "/.azure",
                                  "/.config/google-chrome", "/.config/chromium", "/.config/BraveSoftware",
                                  "/.config/Code", "/.vscode", "/snap", "/.local/share/keyrings",
                                  "/.local/share/Trash", "/.config/alta-chat", "/.local/share/recently-used.xbel",
                                  "/go")]
DENY_PREFIX += [DATA, "/proc", "/sys", "/dev", "/run", "/tmp", "/snap", "/var/tmp", "/etc/ssl/private",
                "/swapfile"]
DENY_FILE = re.compile(r"(^id_[a-z0-9_]+(\.pub)?$|\.(pem|key|p12|pfx|kdbx|keystore|jks|gpg|asc|ovpn|der|crt)$"
                       r"|^\.env(\..*)?$|^\.(netrc|git-credentials|pgpass|my\.cnf|npmrc|pypirc|boto|s3cfg|htpasswd)$"
                       r"|^(auth|credentials?|secrets?|tokens?)\.(json|ya?ml|toml|txt|ini|cfg)$|^hosts\.yml$"
                       r"|(^|[._-])(api[._-]?keys?|access[._-]?tokens?|auth[._-]?tokens?|secrets?|credentials?"
                       r"|passwords?|passwd|shadow|wallet)([._-]|$)|^\.?(bash|zsh|python)_history$|^\.lesshst$)",
                       re.I)
SECRET = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}"
                    r"|\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|\bAKIA[0-9A-Z]{16}\b|\bxox[abprs]-[A-Za-z0-9-]{10,}"
                    r"|\bAIza[0-9A-Za-z_-]{35}\b|\bhf_[A-Za-z0-9]{30,}"
                    r"|(?:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token|bearer)\s*[:=]\s*"
                    r"['\"][^'\"\s]{8,}['\"]|(?:^|\s)(?:password|passwd)\s*[:=]\s*\S{6,}", re.I | re.M)

TEXT_EXT = {".md", ".markdown", ".txt", ".rst", ".org", ".tex", ".adoc", ".html", ".htm", ".pdf", ".py", ".c",
            ".h", ".cc", ".cpp", ".hpp", ".cxx", ".sh", ".bash", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
            ".conf", ".xml", ".js", ".ts", ".rs", ".go", ".java", ".kt", ".mk", ".cmake", ".log", ".csv", ".tsv",
            ".lua", ".pl", ".rb", ".patch", ".diff", ".desktop", ".service", ".timer", ".rules", ".s", ".S", ".ld",
            ".dts", ".dtsi", ".glsl", ".frag", ".vert", ".comp", ".cl", ".meson", ".build", ".txt", ".jinja",
            ".mako", ".tmpl", ".sql", ".vim", ".el", ".lisp", ".hs", ".ml", ".swift", ".m", ".mm", ".php", ".cs",
            ".bat", ".ps1", ".nix", ".spec", ".in", ".am", ".ac", ".m4", ".def", ".inc", ".y", ".l", ".gperf"}
DOC_EXT = {".md", ".markdown", ".txt", ".rst", ".org", ".tex", ".adoc", ".pdf", ".html", ".htm"}
TEXT_NAMES = {"README", "LICENSE", "COPYING", "Makefile", "Kconfig", "Dockerfile", "CHANGELOG", "TODO", "NEWS",
              "INSTALL", "AUTHORS", "HACKING", "NOTES", "CMakeLists.txt", "meson.build", "meson_options.txt",
              ".bashrc", ".profile", ".bash_aliases", ".gitconfig", ".vimrc", ".tmux.conf", "fstab", "hosts",
              "config", "crontab"}
LOW_VALUE_DIRS = ("/runs/", "/.local/share/", "/var/log/", "/.wine/", "/.minecraft-pi/", "/.config/",
                  "/devcoredumps/")                         # keyword only even if they are docs
LOW_VALUE_NAME = re.compile(r"^(stdout|stderr|strace|kernel|meta|dmesg|journal|build|configure)[._-].*|.*\.log$", re.I)
BUILD_MARKERS = ("build.ninja", "CMakeCache.txt", "config.status")
# reference documentation (2026-12-03, Jordan: "knowledge base shouldn't be so limited just to this space"): man pages
# (English, sections 1 commands, 2 system calls, 5 file formats, 7 overviews, 8 admin), package docs and a kernel
# tree's Documentation/. Tier 1: searched for plain questions too, keyword only, the relevance check decides
MAN_RE = re.compile(r"^/usr/share/man/man[12578]/[^/]+\.[0-9]\w*\.gz$")
MAN_DIRS = re.compile(r"man[12578]")
# vendored code inside a repo of yours is still someone else's (xash3d-fwgs/3rdparty/... held Newton's Opticks)
VENDORED = {"3rdparty", "third_party", "third-party", "thirdparty", "vendor", "subprojects", "node_modules"}


def is_reference(path):
    if MAN_RE.match(path):
        return True
    base, ext = os.path.basename(path), os.path.splitext(path)[1].lower()
    if path.startswith("/usr/share/doc/"):
        return (ext in DOC_EXT or base.startswith("README")) and \
            not re.match(r"(copyright|changelog|news|license)", base, re.I)
    return "/Documentation/" in path and ext in (".rst", ".txt")


_CFG = None


def cfg():
    global _CFG
    if _CFG is None:
        c = dict(DEFAULTS)
        try:
            c.update(json.load(open(CONFIG)))
        except (OSError, ValueError):
            pass
        c["_allow"] = [os.path.abspath(a) for r in c["extra_roots"] for a in glob.glob(os.path.expanduser(r))]
        c["_deny"] = DENY_PREFIX + [os.path.abspath(os.path.expanduser(d)) for d in c["deny"]]
        _CFG = c
    return _CFG


def denied(path):
    """True if the path (file or dir) must never be indexed or shown to the model"""
    p = os.path.abspath(path)
    c = cfg()
    if any(p == a or p.startswith(a + "/") for a in c["_allow"]):
        return bool(DENY_FILE.search(os.path.basename(p)))
    if any(p == d or p.startswith(d + "/") for d in c["_deny"]):
        return True
    if any(part in DENY_NAMES for part in p.split("/")):
        return True
    return bool(DENY_FILE.search(os.path.basename(p)))


# ---------------------------------------------------------------- tiers: whose text is it?
_repo_cache = {}


def _repo_owner(d):
    """for a directory: 'mine' if inside Jordan's own git repo or no repo, 'upstream' if inside someone else's"""
    if d in _repo_cache:
        return _repo_cache[d]
    g = os.path.join(d, ".git")
    if os.path.basename(d) in VENDORED and d != HOME:
        r = "upstream"
    elif os.path.exists(g):
        conf = None
        try:
            if os.path.isdir(g):
                conf = open(os.path.join(g, "config"), errors="replace").read()
            else:
                # a .git file: a worktree ("gitdir: <main>/.git/worktrees/x": the config is two up) or a submodule
                # ("gitdir: ../../.git/modules/x", relative to d: its own config). Before 2026-12-03 the relative
                # path was read from the wrong directory, so every submodule counted as Jordan's own
                gd = os.path.normpath(os.path.join(d, open(g).read().split("gitdir:", 1)[1].strip()))
                if "/worktrees/" in gd:
                    gd = os.path.normpath(os.path.join(gd, "..", ".."))
                conf = open(os.path.join(gd, "config"), errors="replace").read()
        except (OSError, IndexError):
            pass
        if conf is None:                             # unreadable: whatever holds it decides
            r = _repo_owner(os.path.dirname(d)) if d not in ("/", HOME) else "mine"
        else:
            urls = re.findall(r"url\s*=\s*(\S+)", conf)
            own = not urls or any("Turbo-LAG-GUY" in u for u in urls) or d == HOME + "/alta-npu"
            r = "mine" if own else "upstream"
    elif d in ("/", HOME) or not d.startswith("/"):
        r = "mine"
    elif any(os.path.exists(os.path.join(d, f)) for f in ("COPYING", "LICENSE", "MAINTAINERS", "VERSION")) and \
            any(os.path.exists(os.path.join(d, f)) for f in ("meson.build", "Makefile", "CMakeLists.txt", "configure",
                                                            "setup.py", "Cargo.toml")):
        r = "upstream"                               # a project's root without its .git (tarball, vendored copy)
    else:
        r = _repo_owner(os.path.dirname(d))
    _repo_cache[d] = r
    return r


def tier_of(path):
    """0 = your own documents (also embedded), 1 = your other files (code, configs, logs, run captures),
    2 = upstream source trees and system files (searched only when a question names an identifier or a file).
    A document with several copies takes the highest tier of its paths (add_text): identical to an upstream file =
    upstream code, wherever the copy sits"""
    if path.startswith(("chat://", "web://", "note://")):
        return 0
    if is_reference(path):
        return 1
    if not path.startswith(HOME + "/") or _repo_owner(os.path.dirname(path)) != "mine":
        return 2
    ext = os.path.splitext(path)[1].lower()
    low = any(s in path for s in LOW_VALUE_DIRS) or LOW_VALUE_NAME.match(os.path.basename(path))
    return 0 if ext in DOC_EXT and not low else 1


# ---------------------------------------------------------------- reading and chunking
def is_text_name(name):
    ext = os.path.splitext(name)[1]
    return ext.lower() in TEXT_EXT or ext in TEXT_EXT or name in TEXT_NAMES or name.startswith("README")


def read_man(path):
    """a man page -> plain text (man -l renders it; col -bx drops the overstrike bold)"""
    try:
        r = subprocess.run(["sh", "-c", 'man -l -E UTF-8 "$1" 2>/dev/null | col -bx', "sh", path],
                           capture_output=True, timeout=60, env=dict(os.environ, MANWIDTH="100"))
    except (OSError, subprocess.TimeoutExpired):
        return None
    t = r.stdout.decode("utf-8", "replace")
    return t if t.strip() else None


def read_text(path, size):
    """file -> str, or None if binary / unreadable"""
    if MAN_RE.match(path):
        return read_man(path)
    if path.lower().endswith(".pdf"):
        try:
            r = subprocess.run(["pdftotext", "-q", "-enc", "UTF-8", path, "-"], capture_output=True, timeout=60)
            return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None
    try:
        with open(path, "rb") as f:
            b = f.read(size + 1)
    except OSError:
        return None
    if b"\0" in b[:8192]:
        return None
    t = b.decode("utf-8", "replace")
    if t.count("�") > len(t) // 50 + 5:
        return None
    if path.lower().endswith((".html", ".htm")):
        t = html_to_text(t)
    return t


def html_to_text(h):
    try:
        import trafilatura
        t = trafilatura.extract(h, include_comments=False, include_tables=True)
        if t:
            return t
    except Exception:  # noqa: BLE001
        pass
    h = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", h)
    return re.sub(r"[ \t]+", " ", re.sub(r"(?s)<[^>]+>", " ", h))


# tier-0 documents (your own notes) since 2026-12-01: ~400-700 chars (~100-175 tokens). BM25's length penalty ranked
# the 1300-char chunk that explains ETNA_ML_KEEP_IMAGE_CACHE in llm/DESIGN.md 68th of 142 matches (after the run
# demotion; only 40 become candidates); simulated at 400/700 + bullet boundaries: 16th. Also about the size the
# 1.7B's source budget shows of one source (~100-200 tokens)
SMALL_CHUNK = (400, 700)


def split_long(ln, cap):
    """a line longer than cap -> pieces <= cap: after a sentence end, else at a space, else hard"""
    out = []
    while len(ln) > cap:
        cut = max(ln.rfind(". ", 0, cap), ln.rfind("; ", 0, cap))
        if cut < cap // 2:
            cut = ln.rfind(" ", 0, cap)
        if cut < cap // 2:
            cut = cap - 1
        out.append(ln[:cut + 1].rstrip())
        ln = ln[cut + 1:].lstrip()
    out.append(ln)
    return out


def chunk(text, doc, small=False):
    """text -> [(line, heading, chunk)], ~900 chars for prose (~220 tokens), ~1100 for code; bge-small takes 512
    tokens, the reranker gets the first 800 chars. small (tier-0 documents): SMALL_CHUNK, a new top-level list item
    is a boundary too (notes are bullet lists without blank lines), and a line longer than the cap is split, not
    cut off (otherwise 463 note lines would lose 136 KB at 700; at 1300 today 25 lose 20 KB)"""
    target, cap = SMALL_CHUNK if small else (900, 1300) if doc else (1100, 1400)
    out, cur, n, start, head = [], [], 0, 1, ""

    def flush():
        nonlocal cur, n
        s = "\n".join(cur).strip()
        if len(s) >= 40:
            out.append((start, head, s))
        cur, n = [], 0
    for i, raw in enumerate(text.splitlines(), 1):
        for k, ln in enumerate(split_long(raw, cap) if small else [raw[:cap]]):
            m = re.match(r"(#{1,6})\s+(\S.*)", ln) if doc and k == 0 else None
            if m:
                flush()
                head = m.group(2).strip()[:120]
            item = small and doc and k == 0 and re.match(r"(- |\* |\d+\. )", ln)
            if (not ln.strip() and n >= target) or (n + len(ln) > cap and cur) or (item and n >= target):
                flush()
                if not ln.strip():
                    continue
            if not cur:
                start = i
            cur.append(ln)
            n += len(ln) + 1
    flush()
    return out


# ---------------------------------------------------------------- llama-server over a unix socket
class _UConn(http.client.HTTPConnection):
    def __init__(self, path, timeout=600):
        super().__init__("localhost", timeout=timeout)
        self.path_ = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path_)


def _post(sock, path, body, timeout=600):
    c = _UConn(sock, timeout)
    try:
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError("%s %s: HTTP %d %s" % (sock, path, r.status, data[:300].decode("utf-8", "replace")))
        return json.loads(data)
    finally:
        c.close()


def _healthy(sock):
    try:
        c = _UConn(sock, 2)
        c.request("GET", "/health")
        ok = c.getresponse().status == 200
        c.close()
        return ok
    except OSError:
        return False


SERVERS = {   # kind: (socket, model, unit, nice). embed-bg = the indexer's own copy at nice 19: it only takes CPU
              # nobody else wants (another session may be benchmarking), and stops when the pass ends
    "embed": (EMBED_SOCK, EMBED_MODEL, "alta-kb-embed", 10),
    "embed-bg": (RUNDIR + "/embed-bg.sock", EMBED_MODEL, "alta-kb-embed-bg", 19),
    "rerank": (RERANK_SOCK, RERANK_MODEL, "alta-kb-rerank", 10),
}


def ensure_server(kind):
    """start an embed / rerank llama-server as a systemd user unit (A73s, no busy polling) if it is not up"""
    sock, model, unit, nice = SERVERS[kind]
    if _healthy(sock):
        return sock
    os.makedirs(RUNDIR, exist_ok=True)
    active = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True).stdout.strip()
    if active not in ("active", "activating"):
        try:
            os.unlink(sock)
        except FileNotFoundError:
            pass
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
        args = [LLAMA, "-m", model, "--host", sock, "-t", "4", "-Cr", "2-5", "--poll", "0", "-c", "2048", "-np", "4",
                "-b", "2048", "-ub", "2048", "--no-webui", "--log-disable"]
        args += ["--embedding", "--pooling", "cls"] if kind.startswith("embed") else ["--reranking"]
        r = subprocess.run(["systemd-run", "--user", "--unit=" + unit, "--collect", "--nice=%d" % nice,
                            "--description=Alta Chat %s model (llama-server)" % kind] + args,
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("could not start %s: %s" % (unit, r.stderr.strip()))
    for _ in range(120):
        if _healthy(sock):
            return sock
        time.sleep(0.25)
    raise RuntimeError("%s did not come up on %s" % (unit, sock))


def _fit(sock, t, max_tok=500):
    """cut a text to the embedder's 512-token window (500 + [CLS] / [SEP]); dense text (paths, numbers, hex) runs
    ~2.5 chars per token, so a char limit alone would overflow"""
    t = t[:2400]
    toks = _post(sock, "/tokenize", {"content": t})["tokens"]
    return t if len(toks) <= max_tok else _post(sock, "/detokenize", {"tokens": toks[:max_tok]})["content"]


# one lock for starting, using and stopping the model servers in this process: the agent stops them before each
# engine generation (memory) while a background thread may still be embedding the last turn (2026-11-29: a topic-pack
# lookup raced that stop and silently found nothing for the rest of the chat)
SERVER_LOCK = threading.RLock()


def stop_server(kind):
    with SERVER_LOCK:
        subprocess.run(["systemctl", "--user", "stop", SERVERS[kind][2]], capture_output=True)


def embed(texts, query=False, background=False):
    """list of str -> float32 (n, 384), L2-normalized"""
    vs = []
    with SERVER_LOCK:
        sock = ensure_server("embed-bg" if background else "embed")
        for i in range(0, len(texts), 16):
            part = [_fit(sock, QUERY_PREFIX + t if query else t) for t in texts[i:i + 16]]
            r = _post(sock, "/v1/embeddings", {"input": part})
            vs += [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
    v = np.asarray(vs, dtype=np.float32).reshape(-1, DIM)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def rerank(query, docs):
    """-> relevance scores (higher = better), in the order of docs"""
    if not docs:
        return []
    # the reranker's context is 512 tokens for the question + one document; 600 chars of hex / code can be more, and
    # then the server refuses the WHOLE batch (HTTP 400 exceed_context_size: the search failed and the agent got no
    # sources, found 2026-12-02): shorter cuts, then no rerank (the fused order) rather than no search
    r = None
    for cut in (800, 400, 200):
        try:
            with SERVER_LOCK:
                r = _post(ensure_server("rerank"), "/v1/rerank", {"query": query[:400],
                                                                  "documents": [d[:cut] for d in docs]})
            break
        except RuntimeError as e:
            if "exceed_context_size" not in str(e) and "larger than the max context" not in str(e):
                raise
    if r is None:
        return [0.0] * len(docs)
    s = _scores(r, len(docs))
    if None in s:
        # the server sends null for a score that came out NaN (2026-12-16, with the board nearly out of memory: every
        # search crashed on -None for minutes; not reproducible from the inputs): ask once more, then rank the bad
        # ones last (all bad: the fused order, as when the documents don't fit)
        with SERVER_LOCK:
            s2 = _scores(_post(ensure_server("rerank"), "/v1/rerank", {"query": query[:400],
                                                                        "documents": [d[:cut] for d in docs]}),
                         len(docs))
        if s2.count(None) < s.count(None):
            s = s2
        if None in s:
            good = [v for v in s if v is not None]
            print("kb: reranker gave no score for %d of %d passages, ranking them last" % (s.count(None), len(s)),
                  file=sys.stderr)
            if not good:
                return [0.0] * len(docs)
            low = min(good) - 1.0
            s = [low if v is None else v for v in s]
    return s


def _scores(r, n):
    """the server's results -> n scores in document order; None where a score is missing or not a finite number"""
    s = [None] * n
    for x in r.get("results") or []:
        v, i = x.get("relevance_score"), x.get("index")
        if isinstance(i, int) and 0 <= i < n and isinstance(v, (int, float)) and math.isfinite(v):
            s[i] = float(v)
    return s


# ---------------------------------------------------------------- database
SCHEMA = """
CREATE TABLE IF NOT EXISTS files(id INTEGER PRIMARY KEY, path TEXT UNIQUE, mtime REAL, size INTEGER, hash TEXT,
                                 seen INTEGER);
CREATE INDEX IF NOT EXISTS files_hash ON files(hash);
CREATE TABLE IF NOT EXISTS docs(hash TEXT PRIMARY KEY, tier INTEGER, nchunk INTEGER, embedded INTEGER DEFAULT 0,
                                prio REAL DEFAULT 0);
CREATE INDEX IF NOT EXISTS docs_todo ON docs(tier, embedded, prio);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, hash TEXT, ord INTEGER, line INTEGER);
CREATE INDEX IF NOT EXISTS chunks_hash ON chunks(hash);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(name, heading, body, tokenize="unicode61 tokenchars '_'");
CREATE TABLE IF NOT EXISTS vecs(chunk_id INTEGER PRIMARY KEY, v BLOB);
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
"""


def connect():
    os.makedirs(DATA, mode=0o700, exist_ok=True)
    db = sqlite3.connect(DB, timeout=60, check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript(SCHEMA)
    os.chmod(DB, 0o600)
    return db


def _prio(path, mtime):
    """embedding order for tier 0: Jordan's project notes first, newest first"""
    p = 0.0
    if path.startswith(HOME + "/alta-npu/"):
        p += 3
    if "/research/" in path or "HANDOFF" in path or "DESIGN" in path or path.endswith(("PROGRESS.md", "README.md")):
        p += 1
    if "/.claude/projects/" in path:
        p += 2
    return p + mtime / 1e10


def _drop_doc(db, h):
    ids = [r[0] for r in db.execute("SELECT id FROM chunks WHERE hash=?", (h,))]
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        q = ",".join("?" * len(part))
        db.execute("DELETE FROM fts WHERE rowid IN (%s)" % q, part)
        db.execute("DELETE FROM vecs WHERE chunk_id IN (%s)" % q, part)
    db.execute("DELETE FROM chunks WHERE hash=?", (h,))
    db.execute("DELETE FROM docs WHERE hash=?", (h,))


def add_text(db, path, text, mtime=None, tier=None):
    """index one document's text under a (possibly virtual) path, e.g. chat://<id> or web://<url>; returns hash"""
    h = hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=16).hexdigest()
    mtime = time.time() if mtime is None else mtime
    tier = tier_of(path) if tier is None else tier
    old = db.execute("SELECT hash FROM files WHERE path=?", (path,)).fetchone()
    db.execute("INSERT INTO files(path, mtime, size, hash, seen) VALUES(?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET "
               "mtime=excluded.mtime, size=excluded.size, hash=excluded.hash, seen=excluded.seen",
               (path, mtime, len(text), h, int(time.time())))
    if old and old[0] != h and not db.execute("SELECT 1 FROM files WHERE hash=? LIMIT 1", (old[0],)).fetchone():
        _drop_doc(db, old[0])
    row = db.execute("SELECT tier FROM docs WHERE hash=?", (h,)).fetchone()
    if row:
        if tier > row[0]:                            # a copy in a higher tier (e.g. an upstream tree) wins
            db.execute("UPDATE docs SET tier=? WHERE hash=?", (tier, h))
        return h
    doc = os.path.splitext(path)[1].lower() in DOC_EXT or "://" in path
    n = _insert_chunks(db, h, path, text, doc, small=doc and tier == 0)
    db.execute("INSERT INTO docs(hash, tier, nchunk, prio) VALUES(?,?,?,?)", (h, tier, n, _prio(path, mtime)))
    return h


def _insert_chunks(db, h, path, text, doc, small):
    """a document's chunks into chunks + fts; returns how many (chunks holding a secret are left out)"""
    name = "/".join(path.rstrip("/").split("/")[-2:])
    n = 0
    for ord_, (line, head, body) in enumerate(chunk(text, doc, small)):
        if SECRET.search(body):
            continue
        cid = db.execute("INSERT INTO chunks(hash, ord, line) VALUES(?,?,?)", (h, ord_, line)).lastrowid
        db.execute("INSERT INTO fts(rowid, name, heading, body) VALUES(?,?,?,?)", (cid, name, head, body))
        n += 1
    return n


def rechunk_tier0(log=print, dry_run=False):
    """re-chunk every tier-0 document from its file with the small tier-0 chunks (SMALL_CHUNK, 2026-12-01). A
    document whose chunks already match is left alone (it keeps its vectors), so this is safe to run again; one whose
    file changed since it was indexed is left to the next index run; virtual documents (chat://, web://) keep their
    chunks. A re-chunked document loses its vectors and is embedded again by the next pass (kb.py index
    --embed-only, or the nightly index)."""
    db = connect()
    c = cfg()
    n_new = n_same = n_skip = old_chunks = new_chunks = 0
    t0 = time.monotonic()
    for (h,) in db.execute("SELECT hash FROM docs WHERE tier=0").fetchall():
        paths = [p for (p,) in db.execute("SELECT path FROM files WHERE hash=? ORDER BY length(path)", (h,))]
        real = [p for p in paths if "://" not in p and os.path.isfile(p)]
        text = read_text(real[0], c["max_bytes"]) if real else None
        if text is None or hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=16).hexdigest() != h:
            n_skip += 1
            continue
        path = real[0]
        doc = os.path.splitext(path)[1].lower() in DOC_EXT
        new = [(line, head, body) for line, head, body in chunk(text, doc, small=doc) if not SECRET.search(body)]
        old = db.execute("SELECT c.line, f.heading, f.body FROM chunks c JOIN fts f ON f.rowid=c.id WHERE c.hash=? "
                         "ORDER BY c.ord", (h,)).fetchall()
        if [tuple(x) for x in old] == new:
            n_same += 1
            continue
        n_new += 1
        old_chunks += len(old)
        new_chunks += len(new)
        if dry_run:
            continue
        prio = db.execute("SELECT prio FROM docs WHERE hash=?", (h,)).fetchone()[0]
        _drop_doc(db, h)
        n = _insert_chunks(db, h, path, text, doc, small=doc)
        db.execute("INSERT INTO docs(hash, tier, nchunk, prio) VALUES(?,?,?,?)", (h, 0, n, prio))
    if not dry_run:
        db.commit()
        save_vectors(db)
    log("rechunk tier 0%s: %d documents re-chunked (%d -> %d chunks, to embed again), %d already small, %d left "
        "(file changed / virtual), %.0f s" % (" (dry run)" if dry_run else "", n_new, old_chunks, new_chunks, n_same,
                                            n_skip, time.monotonic() - t0))
    return n_new


def remove_path(db, path):
    old = db.execute("SELECT hash FROM files WHERE path=?", (path,)).fetchone()
    db.execute("DELETE FROM files WHERE path=?", (path,))
    if old and not db.execute("SELECT 1 FROM files WHERE hash=? LIMIT 1", (old[0],)).fetchone():
        _drop_doc(db, old[0])


# ---------------------------------------------------------------- indexing
def generated(t):
    """a big file that is mostly #define lines (register maps, generated tables): no use to search"""
    if len(t) < 16000:
        return False
    lines = t.count("\n") + 1
    return lines > 300 and t.count("#define") > 0.8 * lines


def walk(roots, max_bytes, log=None):
    """yields (path, stat) of candidate text files"""
    for r in roots:
        for d0 in sorted(glob.glob(r)):
            if denied(d0) or not os.path.isdir(d0):
                continue
            for dp, dn, fn in os.walk(d0, onerror=lambda e: None):
                if any(m in fn for m in BUILD_MARKERS) and dp != d0:
                    dn[:] = []                       # build output: generated files
                    continue
                dn[:] = sorted(d for d in dn if not os.path.islink(os.path.join(dp, d))
                               and not denied(os.path.join(dp, d)))
                if dp == "/usr/share/man":               # English man pages, the useful sections
                    dn[:] = [d for d in dn if MAN_DIRS.fullmatch(d)]
                for f in fn:
                    if not is_text_name(f) and "." in f and not MAN_RE.match(os.path.join(dp, f)):
                        continue
                    p = os.path.join(dp, f)
                    if DENY_FILE.search(f):
                        continue
                    try:
                        st = os.stat(p, follow_symlinks=False)
                    except OSError:
                        continue
                    if not os.path.isfile(p) or os.path.islink(p) or st.st_size == 0 or st.st_size > max_bytes:
                        continue
                    if not is_text_name(f) and st.st_size > 1_000_000:
                        continue
                    yield p, st


def busy():
    """why embedding should wait now ('' = free): chat engine running, or an NPU job holds the lock"""
    r = subprocess.run(["systemctl", "--user", "is-active", CHAT_UNIT], capture_output=True, text=True)
    if r.stdout.strip() in ("active", "activating"):
        return "chat engine running"
    try:
        ino = os.stat(NPU_LOCK).st_ino
        for ln in open("/proc/locks"):
            w = ln.split()
            if len(w) > 5 and w[1] == "FLOCK" and w[5].split(":")[-1] == str(ino):
                return "an NPU job holds the lock"
    except OSError:
        pass
    return ""


def index(embed_after=True, keywords=True, limit_s=None, log=print, only=None):
    """only: index just these roots (e.g. /usr/share/man) and remove nothing: files outside them weren't seen"""
    c = cfg()
    db = connect()
    t0 = time.monotonic()
    run = int(time.time())
    if keywords:
        n_new = n_seen = n_skip = 0
        finished = True
        roots = only or c.get("first_roots", []) + c["roots"] + c["extra_roots"]     # your own material first
        last = time.monotonic()
        for p, st in walk(roots, c["max_bytes"]):
            n_seen += 1
            row = db.execute("SELECT mtime, size FROM files WHERE path=?", (p,)).fetchone()
            if row and row[0] == st.st_mtime and row[1] == st.st_size:
                db.execute("UPDATE files SET seen=? WHERE path=?", (run, p))
            else:
                t = read_text(p, c["max_bytes"])
                if t is None or (len(t) > 2000 and t.count("\n") < len(t) / 2000) or generated(t):
                    n_skip += 1
                    db.execute("INSERT OR REPLACE INTO files(path, mtime, size, hash, seen) VALUES(?,?,?,?,?)",
                               (p, st.st_mtime, st.st_size, "", run))
                else:
                    add_text(db, p, t, st.st_mtime)
                    db.execute("UPDATE files SET size=? WHERE path=?", (st.st_size, p))
                    n_new += 1
            if time.monotonic() - last > 30:
                db.commit()
                last = time.monotonic()
                log("  keyword pass: %d files seen, %d (re)indexed, %d skipped, %.0f s" %
                    (n_seen, n_new, n_skip, time.monotonic() - t0))
            if limit_s and time.monotonic() - t0 > limit_s:
                log("  time limit: stopping the keyword pass early (no deletions this run)")
                finished = False
                break
        db.commit()
        if finished and only:                        # a partial pass: it saw only its roots, so it removes nothing
            log("keyword pass over %s done: %d files seen, %d (re)indexed, %d skipped, %.0f s" %
                (" ".join(only), n_seen, n_new, n_skip, time.monotonic() - t0))
        elif finished:
            gone = [r[0] for r in db.execute("SELECT path FROM files WHERE seen<? AND path NOT LIKE '%://%'", (run,))]
            for p in gone:
                remove_path(db, p)
            db.commit()
            log("keyword pass done: %d files seen, %d (re)indexed, %d skipped, %d removed, %.0f s" %
                (n_seen, n_new, n_skip, len(gone), time.monotonic() - t0))
    if embed_after:
        embed_pending(db, limit_s=None if not limit_s else max(0, limit_s - (time.monotonic() - t0)), log=log)
    db.close()


def embed_pending(db, limit_s=None, log=print, group=64, save_every_s=600):
    """embed tier-0 chunks that have no vector yet, best documents first, committing every `group` chunks (a stop
    at any point loses at most one group); pauses while the chat engine runs or an NPU job holds the lock"""
    import fcntl
    lk = open(DATA + "/embed.lock", "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one embedder at a time (two raced on 2026-11-26)
    except OSError:
        log("another embedding pass is running: this one skips")
        return
    t0 = last_log = last_save = time.monotonic()
    done = 0
    while True:
        why = busy()
        if why:
            log("embedding paused: %s" % why)
            break
        if limit_s is not None and time.monotonic() - t0 > limit_s:
            break
        row = db.execute("SELECT hash FROM docs WHERE tier=0 AND embedded=0 ORDER BY prio DESC LIMIT 1").fetchone()
        if not row:
            break
        rows = db.execute("SELECT c.id, f.name, f.heading, f.body FROM chunks c JOIN fts f ON f.rowid=c.id "
                          "LEFT JOIN vecs v ON v.chunk_id=c.id WHERE c.hash=? AND v.chunk_id IS NULL ORDER BY c.ord "
                          "LIMIT ?", (row[0], group)).fetchall()
        if not rows:
            db.execute("UPDATE docs SET embedded=1 WHERE hash=?", row)
            db.commit()
            continue
        v = embed([("%s > %s\n%s" % (r[1], r[2], r[3])) if r[2] else ("%s\n%s" % (r[1], r[3])) for r in rows],
                  background=True)
        db.executemany("INSERT OR REPLACE INTO vecs(chunk_id, v) VALUES(?,?)",
                       [(r[0], v[i].astype(np.float16).tobytes()) for i, r in enumerate(rows)])
        db.commit()
        done += len(rows)
        now = time.monotonic()
        if now - last_log > 60:
            left = db.execute("SELECT COALESCE(SUM(nchunk),0) FROM docs WHERE tier=0 AND embedded=0").fetchone()[0]
            log("  embedded %d chunks in %.0f s (%.2f chunks/s); about %d left in unfinished documents" %
                (done, now - t0, done / (now - t0), left))
            last_log = now
        if now - last_save > save_every_s:
            save_vectors(db)                         # searches see the new vectors during a long run
            last_save = now
    stop_server("embed-bg")
    if done:
        log("embedded %d chunks in %.0f s" % (done, time.monotonic() - t0))
        save_vectors(db)
    elif not os.path.exists(VEC):
        save_vectors(db)


def save_vectors(db):
    """vecs table -> vecs.npy (float16, n x 384) + vec_ids.npy for fast search"""
    rows = db.execute("SELECT chunk_id, v FROM vecs ORDER BY chunk_id").fetchall()   # one snapshot (a COUNT
    n = len(rows)                                                                     # first can go stale)
    ids = np.zeros(n, dtype=np.int64)
    m = np.zeros((n, DIM), dtype=np.float16)
    for i, (cid, b) in enumerate(rows):
        ids[i] = cid
        m[i] = np.frombuffer(b, dtype=np.float16)
    for path, arr in ((VEC + ".tmp.npy", m), (VEC_IDS + ".tmp.npy", ids)):
        np.save(path, arr)
    os.replace(VEC + ".tmp.npy", VEC)
    os.replace(VEC_IDS + ".tmp.npy", VEC_IDS)


# ---------------------------------------------------------------- search
STOP = set("a an the and or but if of to in on at by for with from as is are was were be been being it its this "
           "that these those what which who whom how why when where do does did can could should would will i me "
           "my we our you your he she they them their there here about into over under than then so not no yes "
           "please tell show find give any some all".split())


# relevance(): a reranker score this high counts as relevant on its own (half of it, with the question's words)
RELEVANT = 0.10

# question words that ask HOW something is, not WHAT: no weight in _coordinate (in a code-heavy index "big" is rarer
# than "sram", and kernel sources with "big"-endian took the NPU SRAM question, 2026-12-02)
QWORDS = set("big bigger small smaller fast faster slow slower quick quickly much many large long short size sized "
             "run runs running ran use uses used using work works working need needs needed get gets make makes "
             "happen happens exactly really actually again does do did done".split())


def _terms(q):
    return list(dict.fromkeys(t for t in re.findall(r"[A-Za-z0-9_]{2,}", q.lower()) if t not in STOP))[:12]


# words a planner adds to a name that only mean "what is it" (drop_filler)
FILLER = set("function functions purpose meaning mean means definition define explanation explain explained role "
             "usage overview description describe details detail info information setting do does did work "
             "works".split())


def _names(q):
    """the question's names: words with a letter and a digit or "_" (GOMP_SPINCOUNT, JB_HEAD8, 1.7B, 3x3, A73)"""
    return list(dict.fromkeys(t for t in re.findall(r"[a-z0-9_](?:[a-z0-9_.]*[a-z0-9_])?", q.lower())
                              if len(t) >= 3 and re.search(r"[a-z]", t) and re.search(r"[0-9_]", t)))


def _has_name(text, name):
    return re.search(r"(?<![a-z0-9_.])%s(?![a-z0-9_])" % re.escape(name), text.lower()) is not None


def window_start(text, terms, size):
    """where the size-char stretch of text with the most query-term hits starts (-1: no term in it); at a line or
    sentence start where one is near. Used for what the reranker reads (_window) and for the excerpt of each source in
    the answer (agent.py): both took the first 600 chars / the first hit of the first query word, and missed "The
    engine's threads are pinned to the four A73 cores" (chat/README.md, past char 600) and "The 1.7B needs about 2.5 GB
    of free memory" (the excerpt started at "model", the chunk's last line), 2026-12-02.
    A stretch scores by the DIFFERENT terms it holds (a name with "_" or a digit counts 3), repeats only break ties:
    by raw hits, five "Alta Chat"s beat the one "GOMP_SPINCOUNT=3e7 (workers spin ~42 ms before sleeping" and the
    1.7B never saw it (PC run 2026-12-02)"""
    low = text.lower()
    pos = sorted((m.start(), t.lower()) for t in terms if len(t) >= 2
                 for m in re.finditer(r"(?<![a-z0-9_])%s(?![a-z0-9_])" % re.escape(t.lower()), low))
    if not pos:
        return -1
    weight = {t: 3.0 if re.search(r"[_0-9]", t) else 1.0 for _, t in pos}
    best, start = -1.0, 0
    for p, _ in pos:
        s0 = max(0, min(p - size // 6, len(text) - size))
        inside = [t for q, t in pos if s0 <= q < s0 + size]
        n = sum(weight[t] for t in set(inside)) + 0.01 * len(inside)
        if n > best:
            best, start = n, s0
    if start:
        cut = max(text.rfind("\n", 0, start + 1), text.rfind(". ", 0, start + 1))
        if cut >= 0 and start - cut < size // 4:
            start = cut + 1
    return start


def _window(text, terms, size):
    """the size-char stretch of text with the most query-term hits (see window_start)"""
    if len(text) <= size:
        return text
    start = window_start(text, terms, size)
    return text[:size] if start < 0 else text[start:start + size].strip()


class Searcher:
    """hybrid search; one instance per thread that searches (the app keeps one for its worker)"""

    def __init__(self):
        self.db = connect()
        self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts_vocab USING fts5vocab(fts, 'row')")
        self._v = None
        self._vt = 0

    def _vectors(self):
        try:
            mt = os.stat(VEC).st_mtime
        except OSError:
            return None, None
        if self._v is None or mt != self._vt:
            self._v = (np.load(VEC, mmap_mode="r"), np.load(VEC_IDS))
            self._vt = mt
            t = self._tiers(int(c) for c in self._v[1])
            self._vtier = np.array([t.get(int(c), 2) for c in self._v[1]], dtype=np.int8)
        return self._v

    def _total(self):
        if not getattr(self, "_tot", None) or time.monotonic() - self._tot[1] > 600:
            self._tot = (max(1, self.db.execute("SELECT MAX(id) FROM chunks").fetchone()[0] or 1), time.monotonic())
        return self._tot[0]

    def _sets(self, rare, n, cap=3000):
        """your notes (tier 0) that set a named variable: NAME=value, for the rare names with an underscore
        (JB_HEAD8, ETNA_ML_KEEP_IMAGE_CACHE), in bm25 order. When every candidate holds the rare name, bm25 ranks by
        how often a short chunk repeats it, and notes ABOUT a question repeat it more than the note that explains
        it: 2026-12-16, 331 chunks named JB_HEAD8 (planner LoRA data and notes on how the agent answered "What does
        JB_HEAD8 do?") and llm/DESIGN.md's "int8 head (JB_HEAD8=1, opt-in)" was 226th, 35th of the 39 in notes;
        5 of those 39 set it, both answers among them. Run captures set variables too: notes only."""
        out = []
        for t in [t for t in rare if "_" in t][:2]:
            rx = re.compile(r"(?<![a-z0-9_])%s\s*=\s*[^\s=]" % re.escape(t), re.I)
            ids = [cid for cid, body in self.db.execute(
                "SELECT rowid, body FROM fts WHERE fts MATCH ? ORDER BY bm25(fts, 4.0, 2.0, 1.0) LIMIT ?",
                ('"%s"' % t, cap)) if rx.search(body or "")]
            tiers = self._tiers(ids)
            out += [c for c in ids if tiers.get(c) == 0 and c not in out]
        return out[:n]

    def _keyword(self, query, n, coord=False):
        """-> (ranked lists, specific). Lists: [identifier-like terms AND-ed] (x2), [notes that set one: _sets] (x2),
        [each alone], [file-name matches]
        (x2), [all terms OR-ed]. A term counts as a key term when it LOOKS like a name (_ or digits, ALLCAPS,
        CamelCase, a file name) and is rare (< 5% of chunks): in a code-heavy index English words ("much") are rarer
        than identifiers. specific = the question names an identifier or a file: search every tier"""
        terms = _terms(query)
        if not terms:
            return [], False
        special = set()
        for raw in re.findall(r"[A-Za-z0-9_./-]{2,}", query):
            # identifiers only: _ or digits, inner capitals (CamelCase), file names, paths; not acronyms (NPU is in
            # every one of your notes but rare system-wide: as a key term it pulled in unrelated audit logs)
            if re.search(r"[_0-9]|[a-z][A-Z]|\.[a-z]{1,4}$|/", raw):
                special.update(t for t in re.findall(r"[a-z0-9_]{2,}", raw.lower()) if t not in STOP)
        df = {t: (self.db.execute("SELECT doc FROM fts_vocab WHERE term=?", (t,)).fetchone() or (0,))[0]
              for t in terms}
        terms = [t for t in terms if df[t] > 0]
        total = self._total()
        rare = [t for t in terms if t in special and df[t] < total / 20]     # "npu" is in 36%: not a filter
        lists = []
        sql = "SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts, 4.0, 2.0, 1.0) LIMIT ?"
        if rare:
            req = " AND ".join('"%s"' % t for t in rare)
            rest = [t for t in terms if t not in rare]
            got = []
            if rest:                                 # the rare terms required, ranked with the other words too
                got = [r[0] for r in self.db.execute(sql, ("%s AND (%s)" % (req, " OR ".join('"%s"' % t for t in rest)),
                                                           n))]
            if len(got) < n // 4:
                got += [r[0] for r in self.db.execute(sql, (req, n)) if r[0] not in got]
            lists.append((2.0, got[:n]))
            sets = self._sets(rare, n)
            if sets:
                lists.append((2.0, sets))
            if len(rare) > 1:                        # no chunk has all of them: each rare term alone
                for t in rare[:4]:
                    lists.append((1.0, [r[0] for r in self.db.execute(sql, ('"%s"' % t, n // 2))]))
        named = []
        for t in terms:                              # a file whose name IS the term (fstab, PROGRESS, kb.py)
            if len(t) >= 4:
                rows = self.db.execute("SELECT rowid, name FROM fts WHERE fts MATCH ? LIMIT 200",
                                       ('name : "%s"' % t,)).fetchall()
                ids = [cid for cid, nm in rows if os.path.splitext(nm.rsplit("/", 1)[-1])[0].lower() == t]
                if 0 < len(ids) <= 60:
                    named += ids
        if named:
            lists.append((2.0, named[:n]))
        specific = bool(rare or named)
        if terms:
            m = n if specific else n * 10            # plain question: most OR matches are upstream code, filtered
            got = [r[0] for r in self.db.execute(sql, (" OR ".join('"%s"' % t for t in terms), m))]
            if coord and len(terms) > 1 and got:
                got = self._coordinate(got, terms, df, total)
            lists.append((1.0, got))
        return lists, specific

    def _coordinate(self, ids, terms, df, total):
        """the OR list re-sorted by how much of the question each chunk holds: the summed rarity (idf) of the query
        terms it contains, BM25 order within a tie (2026-12-02). BM25 alone ranked a short chunk with one rare word
        above one that has them all ("NPU on-chip SRAM size": the "1 MiB on-chip SRAM" note at 47, outside the
        rerank pool)"""
        idf = {t: 0.0 if t in QWORDS else math.log(1 + total / max(1, df.get(t, 1))) for t in terms}
        have = {}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for cid, nm, hd, body in self.db.execute("SELECT rowid, name, heading, body FROM fts WHERE rowid IN (%s)"
                                                     % ",".join("?" * len(part)), part):
                toks = set(re.findall(r"[a-z0-9_]+", ("%s %s %s" % (nm, hd, body)).lower()))
                have[cid] = sum(idf[t] for t in terms if t in toks)
        order = {c: r for r, c in enumerate(ids)}
        return sorted(ids, key=lambda c: (-round(have.get(c, 0), 3), order[c]))

    def _df(self, t):
        c = self.__dict__.setdefault("_dfc", {})
        if t not in c:
            c[t] = (self.db.execute("SELECT doc FROM fts_vocab WHERE term=?", (t,)).fetchone() or (0,))[0]
        return c[t]

    def relevance(self, question, hits):
        """marks each hit h["relevant"] for the question (2026-12-03, Jordan: the model should adapt to the most
        relevant info, not only this project's notes). The jina-tiny reranker alone can't tell: real answers in the
        notes scored 0.001-0.17 (GOMP_SPINCOUNT 0.001) and Newton's Opticks 0.087 for "What is photosynthesis?".
        Relevant = it holds a name from the question (GOMP_SPINCOUNT, 1.7B) and half the question's weighted words;
        or the reranker is sure (RELEVANT); or it holds 60% of the question's words, weighted by rarity, and is one
        of your notes (tier 0) or the reranker half-agrees on a question of two or more words. Measured with
        test_relevance_eval.py (the search eval's 36 questions, reference and general-knowledge questions)"""
        terms = [t for t in _terms(question) if len(t) >= 3 and t not in QWORDS and t not in FILLER]
        names = _names(question)
        tot = self._total()
        idf = {t: math.log(1 + tot / (1 + self._df(t))) for t in terms}
        for h in hits:
            body = ("%s %s %s" % (h.get("heading") or "", h.get("text") or "", h.get("path") or "")).lower()
            toks = set(re.findall(r"[a-z0-9_]{2,}", body))

            def has(w):
                return w in toks or any(x.startswith(w[:max(4, len(w) - 2)]) for x in toks)
            cov = sum(idf[t] for t in terms if has(t)) / sum(idf.values()) if terms else 0.0
            rr = h.get("rerank") or 0.0
            name = any(_has_name(body, n) for n in names)
            h["coverage"] = round(cov, 2)
            h["strong"] = bool((name and cov >= 0.5) or rr >= RELEVANT)     # no web needed next to it
            h["relevant"] = bool(h["strong"] or
                                 (cov >= 0.6 and (h.get("tier") == 0 or (len(terms) >= 2 and rr >= RELEVANT / 2))))
        return hits

    def _tiers(self, ids):
        out = {}
        ids = list(ids)
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for cid, t in self.db.execute("SELECT c.id, d.tier FROM chunks c JOIN docs d ON d.hash=c.hash WHERE c.id "
                                          "IN (%s)" % ",".join("?" * len(part)), part):
                out[cid] = t
        return out

    def search(self, query, k=5, use_rerank=True, n_cand=40, n_rerank=10, path_filter=None, per_doc=3, exclude=(),
               demote=(), demote_factor=0.5, pool_per_doc=None, rerank_query=None, debug=None, window=True,
               coord=True, names_first=True, drop_filler=True):
        """-> [dict(path, line, heading, text, score, via, copies)] best first.
        exclude: fnmatch patterns; a chunk whose every path matches is dropped from the candidate lists (3x
        over-fetched, then cut to n_cand), so it takes no candidate slot (2026-12-01: 36 of the 74 chunks naming
        JB_HEAD8 were old agent session logs and kept llm/DESIGN.md, ranks 72-73, out of the keyword top 40).
        demote: fnmatch patterns; a chunk whose every path matches counts demote_factor x in each candidate list
        (re-sorted before the cut, so it gives up its slot to a note further down) and in the final blend: ranked
        below the notes, not removed (2026-12-01: "What does ETNA_ML_KEEP_IMAGE_CACHE do?" got only run artifacts
        that set the variable - env.txt, summary.json, meta.txt). Limit: a note must be a candidate first. BM25's
        length penalty ranked long note chunks last among many short files (140 chunks name ETNA_ML_KEEP_IMAGE_CACHE,
        127 tier 1, llm/DESIGN.md's explanation at 136-139); a tier-0-only keyword list did not lift it either (still
        last within tier 0) and cost up to 4 s a search, so it was not kept. Small tier-0 chunks (SMALL_CHUNK) fixed
        it: keyword rank ~30, meaning rank 8, top 2 overall (2026-12-01).
        2026-12-02 (Jordan: "fix the search"; chat/test_search_eval.py, 24 tuned + 12 held-out questions, the answer
        in the top 4): coord (the OR list by the summed rarity of the question's terms it holds, _coordinate), window
        (the reranker reads the term-densest 600 chars, _window) and per_doc 3 (was 2: a third chunk of the one note
        that answers): 54 -> 57 of 72 (held out, planner-style queries: 10 -> 12 of 12), same speed (~2.4 s).
        names_first: the chunks that hold the question's names (_names: GOMP_SPINCOUNT, 1.7B, 3x3) go first, stable;
        "What does GOMP_SPINCOUNT do in Alta Chat?" had three README chunks about Alta Chat above the one note that
        explains it (rank 4 -> 1; nothing else moved).
        drop_filler: when the query names something, FILLER words ("function", "purpose") are left out of it: the
        planner LoRA searched "JB_HEAD8 function", and chat/README.md's line that uses JB_HEAD8 as an example next to
        "function-calling format" came first; the 1.7B answered "a function for routing" (live session 2026-12-02).
        Tried and not kept: a bigger rerank pool (n_rerank 20: no gain, +3 s), the question as the rerank query (no
        gain), no reranker (fewer answers). Still missed: "which CPU cores does the Alta Chat engine run on" (the
        reranker scores the "four A73 cores" chunk below the README's intro), the SRAM size, MobileNet's 8 ms, the
        board's kernel (in thousands of logs): the topic packs answer the last two.
        pool_per_doc: how many chunks of one document may enter the rerank pool (default per_doc); rerank_query:
        what the reranker scores against (default query); debug: a dict that gets the keyword / meaning / fused /
        pool id lists"""
        if drop_filler and _names(query):
            kept = [w for w in query.split() if re.sub(r"\W+", "", w.lower()) not in FILLER]
            query = " ".join(kept) or query
        if debug is not None:
            debug["query"] = query
        cand, via, kind = {}, {}, {}

        def classify(cid):
            """-> "gone" (all paths excluded), "low" (all remaining paths demoted) or "ok" """
            if cid not in kind:
                r = self.db.execute("SELECT hash FROM chunks WHERE id=?", (cid,)).fetchone()
                ps = [p for (p,) in self.db.execute("SELECT path FROM files WHERE hash=?", (r[0],))] if r else []
                ps = [p for p in ps if not any(fnmatch.fnmatch(p, x) for x in exclude)]
                kind[cid] = "gone" if not ps else \
                    "low" if demote and all(any(fnmatch.fnmatch(p, x) for x in demote) for p in ps) else "ok"
            return kind[cid]
        over = 3 if exclude or demote else 1

        def cut(ids, w):
            """[(cid, contribution)]: excluded out, demoted at demote_factor, the best n_cand"""
            if not (exclude or demote):
                return [(c, w / (60 + r)) for r, c in enumerate(ids[:n_cand])]
            live = [c for c in ids if classify(c) != "gone"]
            out = [(c, w / (60 + r) * (demote_factor if kind[c] == "low" else 1.0)) for r, c in enumerate(live)]
            return sorted(out, key=lambda x: -x[1])[:n_cand]

        def add(scored, how):
            for cid, s in scored:
                cand[cid] = cand.get(cid, 0) + s
                via[cid] = how if via.get(cid) in (None, how) else "both"
        lists, specific = self._keyword(query, n_cand * over, coord=coord)
        if not specific:                             # plain question: your own files only (tiers 0 and 1)
            tiers = self._tiers({c for _, ids in lists for c in ids})
            lists = [(w, [c for c in ids if tiers.get(c, 2) <= 1]) for w, ids in lists]
        for w, ids in lists:
            add(cut(ids, w), "keyword")
            if debug is not None:
                debug.setdefault("keyword", []).append((w, [c for c, _ in cut(ids, w)]))
        V, ids = self._vectors()
        if V is not None and len(ids):
            q = embed([query], query=True)[0].astype(np.float32)
            sc = np.empty(len(ids), dtype=np.float32)
            for i in range(0, len(ids), 65536):
                sc[i:i + 65536] = np.asarray(V[i:i + 65536], dtype=np.float32) @ q
            # your notes (tier 0) and reference docs (tier 1: only they have vectors there, made on the PC by
            # remote_embed.py, 2026-12-03) each get their own list, so 83k reference vectors don't push your notes
            # out of the candidates (one shared list cost 1-2 of the search eval's answers). Same weight: 1.0 for
            # reference found 5 of test_relevance_eval's 10 reference answers, 1.5 found 7, notes unchanged.
            # Vectors stay when a document leaves those tiers (retier): their rows are skipped
            for tier, w in ((0, 1.5), (1, 1.5)):
                rows = np.flatnonzero(self._vtier == tier)
                if len(rows):
                    best = rows[np.argsort(-sc[rows])[:n_cand * over]]
                    add(cut([int(ids[j]) for j in best], w), "meaning")
            if debug is not None:
                debug["meaning"] = [int(ids[j]) for j in np.argsort(-sc)[:400]]
        hits, per = [], {}
        pool_cap = pool_per_doc or per_doc
        if debug is not None:
            debug["fused"] = sorted(cand, key=lambda c: -cand[c])
        for cid in sorted(cand, key=lambda c: -cand[c]):
            r = self.db.execute("SELECT c.hash, c.line, f.heading, f.body FROM chunks c JOIN fts f ON f.rowid=c.id "
                                "WHERE c.id=?", (cid,)).fetchone()
            if not r or per.get(r[0], 0) >= pool_cap:
                continue
            paths = [p for (p,) in self.db.execute("SELECT path FROM files WHERE hash=? ORDER BY length(path)",
                                                   (r[0],))]
            paths = [p for p in paths if "://" in p or (os.path.exists(p) and not denied(p))]
            if path_filter:
                paths = [p for p in paths if fnmatch.fnmatch(p, path_filter) or p.startswith(path_filter)]
            if exclude:
                paths = [p for p in paths if not any(fnmatch.fnmatch(p, x) for x in exclude)]
            if not paths:
                continue
            per[r[0]] = per.get(r[0], 0) + 1
            hits.append(dict(id=cid, path=paths[0], copies=len(paths), line=r[1], heading=r[2], text=r[3],
                             score=cand[cid], via=via[cid], doc=r[0]))
            if len(hits) >= max(n_rerank, k):
                break
        if debug is not None:
            debug["pool"] = [h["id"] for h in hits]
        tiers = self._tiers(h["id"] for h in hits)
        for h in hits:
            h["tier"] = tiers.get(h["id"])
        if use_rerank and len(hits) > 2:
            rq = rerank_query or query
            docs = [("%s\n%s" % (h["heading"], h["text"]) if h["heading"] else h["text"]) for h in hits]
            rs = rerank(rq, [_window(d, _terms(rq), 600) if window else d[:600] for d in docs])
            order = sorted(range(len(hits)), key=lambda i: -rs[i])
            for rank, i in enumerate(order):         # blend: the tiny reranker alone over-trusts surface words
                hits[i]["rerank"] = rs[i]
                hits[i]["score"] = 1 / (10 + rank) + 1 / (10 + i) + (0.03 if tiers.get(hits[i]["id"]) == 0 else 0)
                if demote and classify(hits[i]["id"]) == "low":
                    hits[i]["score"] *= demote_factor
            hits.sort(key=lambda h: -h["score"])
        names = _names(query) if names_first else []
        if names:                                    # chunks holding the question's names first (stable)
            held = [sum(1 for n in names if _has_name(h["text"], n)) for h in hits]
            if any(held):
                hits = [h for _, h in sorted(enumerate(hits), key=lambda x: -held[x[0]])]
        if pool_cap > per_doc:                       # the pool held more of one document: per_doc in the results
            seen, out = {}, []
            for h in hits:
                if seen.get(h["doc"], 0) < per_doc:
                    seen[h["doc"]] = seen.get(h["doc"], 0) + 1
                    out.append(h)
            hits = out
        return hits[:k]


def retier(log=print):
    """recompute every document's tier from all of its paths (highest wins); a document newly in tier 0 gets
    embedded by the next index run"""
    db = connect()
    best = {}
    for path, h in db.execute("SELECT path, hash FROM files WHERE hash != ''"):
        best[h] = max(best.get(h, 0), tier_of(path))
    changed = 0
    for h, t in best.items():
        r = db.execute("SELECT tier FROM docs WHERE hash=?", (h,)).fetchone()
        if r and r[0] != t:
            db.execute("UPDATE docs SET tier=? WHERE hash=?", (t, h))
            changed += 1
    db.commit()
    n = {t: db.execute("SELECT COUNT(*) FROM docs WHERE tier=?", (t,)).fetchone()[0] for t in (0, 1, 2)}
    log("retier: %d documents changed; tier 0 / 1 / 2 = %d / %d / %d" % (changed, n[0], n[1], n[2]))
    db.close()


def stats():
    db = connect()
    q = lambda s: db.execute(s).fetchone()[0]  # noqa: E731
    return dict(files=q("SELECT COUNT(*) FROM files WHERE hash!=''"), unique_docs=q("SELECT COUNT(*) FROM docs"),
                chunks=q("SELECT COUNT(*) FROM chunks"), tier0_docs=q("SELECT COUNT(*) FROM docs WHERE tier=0"),
                tier0_chunks=q("SELECT COALESCE(SUM(nchunk),0) FROM docs WHERE tier=0"),
                embedded_chunks=q("SELECT COUNT(*) FROM vecs"),
                db_mb=round(os.path.getsize(DB) / 1e6, 1) if os.path.exists(DB) else 0)


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="kb.py")
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("index")
    a.add_argument("--no-embed", action="store_true")
    a.add_argument("--embed-only", action="store_true")
    a.add_argument("--limit-s", type=float)
    a.add_argument("--only", nargs="+", help="index just these roots, remove nothing (e.g. /usr/share/man)")
    a = sp.add_parser("search")
    a.add_argument("query")
    a.add_argument("-k", type=int, default=5)
    a.add_argument("--no-rerank", action="store_true")
    a.add_argument("--path")
    sp.add_parser("stats")
    sp.add_parser("retier")
    a = sp.add_parser("rechunk", help="tier-0 documents -> the small chunks (then: index --embed-only)")
    a.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "index":
        index(embed_after=not a.no_embed, keywords=not a.embed_only, limit_s=a.limit_s, only=a.only,
              log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
    elif a.cmd == "search":
        t = time.monotonic()
        hits = Searcher().search(a.query, a.k, not a.no_rerank, path_filter=a.path)
        for h in hits:
            print("%.3f %-7s %s:%d%s%s" % (h["score"], h["via"], h["path"], h["line"],
                                          "  (+%d copies)" % (h["copies"] - 1) if h["copies"] > 1 else "",
                                          "  # " + h["heading"] if h["heading"] else ""))
            print("    " + h["text"][:240].replace("\n", " ") + "\n")
        print("%.2f s" % (time.monotonic() - t))
    elif a.cmd == "retier":
        retier()
    elif a.cmd == "rechunk":
        rechunk_tier0(dry_run=a.dry_run)
    else:
        print(json.dumps(stats(), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
