#!/usr/bin/env python3
"""gen_data.py (2026-12-02, x86 PC, GPUs): training data for the Alta Chat planner LoRA.

1. questions: Qwen3-8B (bf16 over both GPUs, no thinking) writes realistic user messages of known KINDS: own work /
   setup (-> search_files), public information (-> web_search), own + public (-> both), a named path (-> read_file),
   no tool needed (-> []), and follow-ups in agent.py's "Earlier question: ...\nQuestion: ..." form.
2. label: Qwen3-8B, given the planner's own system prompt + routing rules + examples (NOT the kind), writes the tool
   call. A message is kept only if its label's tools match its kind (ambiguous ones drop out), its queries have a
   content word, and a read_file path is the one in the message. Queries come from Qwen.
3. split: dedupe, drop what agent.py's rules answer before the planner, drop near-copies of eval_real.jsonl,
   train / val.
Usage: gen_data.py [questions|label|split|all] [--scale 1.0]
Writes WORK/data/{questions,labels,train,val}.jsonl and stats.json (WORK = ~/Documents/AI_Projects/npu-llm/lora).
"""
import argparse
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AI, HERE, SYSTEM, P, PATH_RX, WORK, caught_by_rules, parse, toolset, useful_query  # noqa: E402

QWEN = AI + "/npu-llm/models/Qwen3-8B"
DATA = WORK + "/data"

BACKGROUND = """The user (a hobbyist developer) runs a local AI chat app, "Alta Chat", on their own ARM single-board
computer, "the Alta board" (Amlogic A311D: 4 Cortex-A73 + 2 Cortex-A53 cores, Mali-G52 GPU, a Vivante GC8000 NPU,
1 MiB on-chip AXI SRAM, about 3.7 GB RAM, eMMC + SD card, no real-time clock). Their own projects and words:
- NPU driver work: etnaviv kernel driver builds (job-queue build, keep_powered, reset on power-up, hw_job_limit),
  NPU hangs and freezes, "ladders" (step-by-step NPU test runs, e.g. offset ladder, half ladder, pieces ladder),
  "incidents" folders, devcoredumps, the npu-run wrapper and its STOP latch, numbered "root steps" (e.g. root step 250).
- Mesa / Teflon: their mesa-llm worktree, Teflon TFLite delegate, ETNA_ML_* environment variables
  (ETNA_ML_KEEP_IMAGE_CACHE, ETNA_ML_CACHED_COEFFS, ETNA_ML_EXACT_BO), the Teflon disk cache, upstream patch series,
  NPU shader core kernels, conv throughput (TOPS) measurements.
- Their LLM engine: jb_prefill / jb_engine / jb_run in C, 8-bit weight packs (real_packs.py), SmolLM2 135M / 360M /
  1.7B, prompt chunks of 256 tokens on the NPU, decode on the CPU, JB_HEAD8, KV cache slots, saved prefixes, --pair,
  GOMP_SPINCOUNT, perplexity results, a simulator on their x86 PC.
- Alta Chat: agent.py (tool planner), kb.py (search index, bge-small embeddings, reranker), cag.py topic packs,
  compaction / memory.py, autotune.py, the alta-chat-engine systemd unit.
- NPU game upscaler (npunet hook mode, taa / shift modes, FPS in Portal and Half-Life 2), Steam and Portal on the
  board through FEX, x86 panfrost Mesa, panvk Vulkan, a DXVK probe for Portal 2, the Steam launcher override.
- Tray apps and services: npu_status.py, gpu_status.py, sram_status.py, memwatch (swap predictor), the CMA display
  leak guard, xrdp remote desktop, fail2ban, a Ghidra apt repo, the SoC DMA engine tests, root disk space.
- Notes: PROGRESS.md, HANDOFF and DESIGN.md files, run logs in runs/, their shell config and scripts."""
GENERAL_BG = "The user is a hobbyist developer chatting with a local AI assistant; they also ask everyday questions."

STYLES = ["short and casual, mostly lowercase, sometimes no question mark",
          "a complete, polite question",
          "terse, like words typed into a search box",
          "an instruction: find / look up / check / show me ...",
          "a longer message that gives a bit of context first",
          "casual, with a small typo or two"]

FILES_THEMES = ["the board's hardware and specs as the user has it set up", "NPU hangs, freezes, fixes and ladders",
                "the etnaviv driver builds and root steps", "Mesa, Teflon and the ETNA_ML_* settings",
                "the LLM engine: speed, memory, packs, quantization results", "Alta Chat and its parts",
                "the game upscaler, Steam, Portal, FEX and Vulkan", "tray apps, services, timers and monitors",
                "incidents, devcoredumps, run logs and PROGRESS.md notes", "what was decided or measured, and when",
                "how to start, stop or use one of the user's own tools or scripts",
                "the user's own files outside these projects: shell config, ssh config, backup scripts, todo notes, "
                "systemd units they wrote"]
WEB_THEMES = ["news and current events", "weather and forecasts", "sports results and schedules",
              "prices: shops, stocks, crypto, products", "product releases, reviews and recommendations",
              "software releases and version numbers", "programming documentation and how-to for public libraries "
              "and tools", "geography and places", "history and famous people", "science and nature facts",
              "movies, games, music and TV", "public hardware specs of chips, boards and GPUs (not the user's own)",
              "travel, opening hours and local services"]
NONE_THEMES = ["rewriting or proofreading a sentence the user includes in the message (no colon)",
               "translating a short phrase", "poems, short stories, jokes and slogans",
               "naming and brainstorming ideas", "writing a small piece of code from a description (Python, bash, C, "
               "JavaScript)", "arithmetic, percentages and unit conversion", "everyday advice and opinions",
               "small talk, longer than a greeting, and thanks", "questions about the assistant itself or the "
               "conversation (what can you do, say that shorter)"]
KINDS = {   # kind -> (gold tools, how many lines at scale 1, prompt text, themes, background)
    "files": (["search_files"], 1400, "questions or requests about the user's OWN projects, board, files, notes, "
              "results or setup (use their own names and words from the background)", FILES_THEMES, BACKGROUND),
    "web": (["web_search"], 1000, "questions that need PUBLIC information from the internet, unrelated to the user's "
            "own projects", WEB_THEMES, GENERAL_BG),
    "none": ([], 700, "messages that need NO search at all: the assistant can do them directly (writing, rewriting, "
             "code, math, chat). Never ask about facts, news, or the user's files", NONE_THEMES, GENERAL_BG),
    "both": (["search_files", "web_search"], 600, "questions that COMPARE the user's own measured result, version or "
             "setup (from the background, said as 'my' / 'our') with ONE named public thing (a product's published "
             "spec, a named release, a published benchmark), so answering needs both the user's notes and the web",
             ["speed and benchmarks", "software versions and releases", "hardware and specs", "upstream status of "
              "their patches", "games and graphics"], BACKGROUND),
    "read": (["read_file"], 200, "requests, each a full sentence, that ask to read, summarize, explain or check ONE "
             "file and include that file's full path starting with ~/ or / (e.g. what does ~/alta-npu/chat/kb.py "
             "do?). Use realistic paths from the background or common Linux files; never a bare path alone", ["the user's notes and code", "system files and "
                                                                 "logs"], BACKGROUND),
}
KINDS["web-docs"] = (["web_search"], 0, "questions about how to use a PUBLIC programming library, tool, command, API or "
                     "file format, or what a public error message / option means (documentation look-ups, not asking "
                     "the assistant to write code)", ["Python libraries", "Linux commands and config", "C / C++ and "
                     "build tools", "JavaScript and web APIs", "graphics APIs (Vulkan, OpenGL), GPU drivers",
                     "git, docker, systemd", "error messages and flags"], GENERAL_BG)
FOLLOW = {  # follow-up pairs: kind -> (gold, pairs at scale 1, what the FIRST message is)
    "follow-files": (["search_files"], 300, KINDS["files"][2], FILES_THEMES, BACKGROUND),
    "follow-web": (["web_search"], 200, KINDS["web"][2], WEB_THEMES, GENERAL_BG),
    "follow-none": ([], 80, KINDS["none"][2], NONE_THEMES[:6], GENERAL_BG),
    "follow-both": (["search_files", "web_search"], 40, KINDS["both"][2], KINDS["both"][3], BACKGROUND),
}
GOLD = {k: v[0] for k, v in list(KINDS.items()) + list(FOLLOW.items())}
FU = "Earlier question: %s\nQuestion: %s"

POLICY = """
Routing rules for this user:
- search_files: anything about the user's own work, computer, board, files, notes, logs, settings, results, scripts
  or projects, including their own names and identifiers (environment variables, script names, ladders, incidents,
  root steps) and questions about "my" / "our" / "the board" setup.
- web_search: public information: news, current events, weather, prices, sports, people, places, history, science
  facts, products, software releases and documentation.
- search_files AND web_search (two calls) when the message compares or relates the user's own setup or results with
  public information.
- read_file: only when the message names a file path; copy the path exactly.
- No tool, <tool_call>[]</tool_call>: writing, rewriting, translating, jokes, poems, brainstorming, writing code,
  arithmetic, advice, small talk and questions about the conversation itself.
- "Earlier question: ...\\nQuestion: ..." is a follow-up: route the Question using the Earlier question's topic, and
  make the query self-contained (name the earlier topic).
- query: 2-8 search words with the key names, identifiers and topic; no filler words, not a full sentence.
Write ONLY the tool call."""
SHOTS = [   # few-shot examples for the labeler (not in eval_real.jsonl)
    ("What does ETNA_ML_CACHED_COEFFS change?", [("search_files", "query", "ETNA_ML_CACHED_COEFFS")]),
    ("how long did the 1.7B take to load in alta chat", [("search_files", "query", "Alta Chat 1.7B load time")]),
    ("Who is the CEO of Valve?", [("web_search", "query", "Valve CEO")]),
    ("whats the forecast for chicago this weekend", [("web_search", "query", "Chicago weather forecast weekend")]),
    ("Is my board's GPU faster than a Raspberry Pi 5's GPU?",
     [("search_files", "query", "board GPU speed"), ("web_search", "query", "Raspberry Pi 5 GPU performance")]),
    ("is my emmc read speed better than a samsung evo plus sd card",
     [("search_files", "query", "eMMC read speed"), ("web_search", "query", "Samsung EVO Plus SD card read speed")]),
    ("Can you explain what ~/alta-npu/llm/l3/jb_run.c does?", [("read_file", "path", "~/alta-npu/llm/l3/jb_run.c")]),
    ("write me a limerick about a sleepy cat", []),
    ("convert 5 miles to kilometers", []),
    (FU % ("Why did the pieces ladder run slower than DDR?", "Did it ever get fixed?"),
     [("search_files", "query", "pieces ladder AXI SRAM slower than DDR fix")]),
    (FU % ("What's the newest Godot release?", "Does it support Vulkan on ARM?"),
     [("web_search", "query", "Godot newest release Vulkan ARM support")]),
]


def calls_of(spec):
    return [{"name": n, "arguments": {k: v}} for n, k, v in spec]


def shot_text(spec):
    return "<tool_call>" + json.dumps(calls_of(spec)) + "</tool_call>"


class Qwen:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(QWEN)
        self.tok.padding_side = "left"
        mem = {i: "9GiB" for i in range(torch.cuda.device_count())}   # 16.4 GB of weights; the rest = activations
        self.model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.bfloat16, device_map="auto",
                                                          max_memory=mem)
        self.model.eval()

    def chat(self, convs, max_new, temp=None):
        """convs: list of message lists -> list of reply strings (one batch)"""
        texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                 for c in convs]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        kw = dict(do_sample=True, temperature=temp, top_p=0.95, top_k=0) if temp else dict(do_sample=False)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id, **kw)
        return [self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]


def clean_line(s):
    s = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", s.strip()).strip()
    if len(s) > 1 and s[0] == s[-1] and s[0] in "\"'":      # a line wrapped in quotes (not a quote inside it)
        s = s[1:-1].strip()
    return s


def stage_questions(q, scale, bs, only=None):
    """only: {kind: lines} = an extra round of just these kinds (appended)"""
    rng = random.Random(1 if not only else 2)
    jobs = []
    for kind, (gold, n, what, themes, bg) in KINDS.items():
        if only is not None:
            if kind not in only:
                continue
            n, scale = only[kind], 1.0
        elif n == 0:
            continue
        per = 20
        for i in range(max(1, round(n * scale / per))):
            jobs.append((kind, per, False, what, themes[i % len(themes)], STYLES[(i // len(themes)) % len(STYLES)],
                         bg))
    for kind, (gold, n, what, themes, bg) in FOLLOW.items():
        if only is not None:
            if kind not in only:
                continue
            n, scale = only[kind], 1.0
        per = 10
        for i in range(max(1, round(n * scale / per))):
            jobs.append((kind, per, True, what, themes[i % len(themes)], STYLES[(i // len(themes)) % len(STYLES)],
                         bg))
    rng.shuffle(jobs)
    path = DATA + "/questions.jsonl"
    done = sum(1 for _ in open(path)) if os.path.exists(path) else 0
    print("question jobs:", len(jobs), "already have", done, "lines", flush=True)
    t0 = time.monotonic()
    with open(path, "a") as f:
        for b in range(0, len(jobs), bs):
            batch = jobs[b:b + bs]
            convs = []
            for kind, per, pair, what, theme, style, bg in batch:
                sysm = ("You write realistic messages that a user types into a local AI chat assistant. Output one "
                        "message per line: no numbering, no quotes, no blank lines, nothing else.")
                if pair:
                    task = ("Write %d PAIRS. Each pair = a first message (%s) and a SHORT follow-up QUESTION or "
                            "request that asks for something new about the same subject and only makes sense right "
                            "after the first (it uses it / that / they / what about ...); the follow-up is never a "
                            "statement or an answer. Format each line exactly as: FIRST ||| FOLLOW-UP" % (per, what))
                else:
                    task = "Write %d different messages: %s." % (per, what)
                convs.append([{"role": "system", "content": sysm},
                              {"role": "user", "content": "Background: %s\n\n%s\nFocus: %s.\nStyle: %s.\nVary the "
                               "wording, length and subject; every message must stand on its own." %
                               (bg, task, theme, style)}])
            outs = q.chat(convs, 1100, temp=0.9)
            for (kind, per, pair, what, theme, style, bg), out in zip(batch, outs):
                for ln in out.splitlines():
                    ln = clean_line(ln)
                    if pair:
                        if "|||" not in ln:
                            continue
                        a, c = [clean_line(x) for x in ln.split("|||", 1)]
                        if len(a) < 8 or len(c) < 3:
                            continue
                        text = FU % (a[:200], c)
                    else:
                        if len(ln) < 6:
                            continue
                        text = ln
                    f.write(json.dumps(dict(input=text, kind=kind, theme=theme, style=style)) + "\n")
            f.flush()
            print("  questions batch %d/%d  %.0f s" % (b // bs + 1, -(-len(jobs) // bs), time.monotonic() - t0),
                  flush=True)


def stage_label(q, bs):
    rows = [json.loads(ln) for ln in open(DATA + "/questions.jsonl")]
    seen, uniq = set(), []
    for r in rows:
        key = re.sub(r"[^a-z0-9]+", " ", r["input"].lower()).strip()
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    path = DATA + "/labels.jsonl"
    done = {json.loads(ln)["input"] for ln in open(path)} if os.path.exists(path) else set()
    todo = [r for r in uniq if r["input"] not in done]
    print("label: %d unique questions, %d to do" % (len(uniq), len(todo)), flush=True)
    base = [{"role": "system", "content": SYSTEM + "\n" + POLICY}]
    for text, spec in SHOTS:
        base += [{"role": "user", "content": text}, {"role": "assistant", "content": shot_text(spec)}]
    t0 = time.monotonic()
    with open(path, "a") as f:
        for b in range(0, len(todo), bs):
            batch = todo[b:b + bs]
            outs = q.chat([base + [{"role": "user", "content": r["input"]}] for r in batch], 160)
            for r, out in zip(batch, outs):
                calls, has = parse(out)
                f.write(json.dumps(dict(r, raw=out, calls=calls, tool_call=has)) + "\n")
            f.flush()
            if (b // bs) % 10 == 0:
                print("  label batch %d/%d  %.0f s" % (b // bs + 1, -(-len(todo) // bs), time.monotonic() - t0),
                      flush=True)


def words(s):
    return set(re.findall(r"[a-z0-9_]+", s.lower()))


def stage_split(seed=7, val_frac=0.08, keep_val=False):
    rows = [json.loads(ln) for ln in open(DATA + "/labels.jsonl")]
    ev = [words(json.loads(ln)["input"]) for ln in open(os.path.join(HERE, "eval_real.jsonl"))]
    keep, why = [], {}

    def drop(reason):
        why[reason] = why.get(reason, 0) + 1

    for r in rows:
        calls, gold, text = r["calls"], GOLD[r["kind"]], r["input"]
        if not r["tool_call"]:
            drop("no tool_call block")
            continue
        if toolset(calls) != sorted(gold) or len(calls) != len(gold):
            drop("label != kind")
            continue
        if not all(isinstance(c.get("arguments"), dict) and useful_query(c) for c in calls):
            drop("empty query")
            continue
        if any(c["name"] == "read_file" and c["arguments"].get("path") not in PATH_RX.findall(text) for c in calls):
            drop("read_file path not in message")
            continue
        if r["kind"] == "read" and len(PATH_RX.findall(text)) != 1:
            drop("read: not exactly one path")
            continue
        if caught_by_rules(text.split("\nQuestion: ")[-1]) and not r["kind"].startswith("follow"):
            drop("answered by agent.py rules first")
            continue
        w = words(text)
        if any(len(w & e) / max(1, len(w | e)) >= 0.6 for e in ev):
            drop("near-copy of an eval question")
            continue
        args_ok = all(set(c["arguments"]) == ({"path"} if c["name"] == "read_file" else {"query"}) for c in calls)
        if not args_ok:
            drop("wrong argument names")
            continue
        keep.append(dict(input=text, kind=r["kind"], calls=[{"name": c["name"], "arguments": c["arguments"]}
                                                            for c in calls]))
    rng = random.Random(seed)
    rng.shuffle(keep)
    if keep_val and os.path.exists(DATA + "/val.jsonl"):   # the earlier val set stays val (comparable scores);
        old = {json.loads(ln)["input"] for ln in open(DATA + "/val.jsonl")}   # new rows: val_frac of them
        oldv = [r for r in keep if r["input"] in old]
        rest = [r for r in keep if r["input"] not in old]
        prev = {json.loads(ln)["input"] for ln in open(DATA + "/train.jsonl")}
        new = [r for r in rest if r["input"] not in prev]
        nv = int(len(new) * val_frac)
        val = oldv + new[:nv]
        train = [r for r in rest if r not in new[:nv]]
    else:
        nval = int(len(keep) * val_frac)
        val, train = keep[:nval], keep[nval:]
    nval = len(val)
    for name, part in (("val", val), ("train", train)):
        with open(DATA + "/%s.jsonl" % name, "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
    kinds = {}
    for r in keep:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    st = dict(labeled=len(rows), kept=len(keep), train=len(train), val=nval, dropped=why, kinds=kinds,
              labeler="Qwen3-8B bf16 greedy, no thinking", time=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(st, open(DATA + "/stats.json", "w"), indent=1)
    print(json.dumps(st, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="all", choices=["questions", "label", "split", "all"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--label-bs", type=int, default=6)
    ap.add_argument("--only", help="extra round: kind:lines,... (e.g. both:1500,web-docs:400)")
    ap.add_argument("--keep-val", action="store_true")       # long prompts (system + rules + 10 examples)
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    q = Qwen() if a.stage in ("questions", "label", "all") else None
    if a.stage in ("questions", "all"):
        only = {k: int(v) for k, v in (x.split(":") for x in a.only.split(","))} if a.only else None
        stage_questions(q, a.scale, a.bs, only)
    if a.stage in ("label", "all"):
        stage_label(q, a.label_bs)
    if a.stage in ("split", "all"):
        stage_split(keep_val=a.keep_val)


if __name__ == "__main__":
    main()
