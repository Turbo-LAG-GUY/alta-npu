#!/usr/bin/env python3
"""test_search_eval.py (2026-12-02): how often search_files puts the answer in the 4 sources the model gets.
Not a unit test (named test_* so search_files leaves its questions out). Each case = a question, the keyword query
the planner would send, a regex for the answer, and an FTS term that finds the chunks holding it (to tell "search
missed it" from "not indexed"). Runs on the board's knowledge base (CPU only: kb's embed + rerank servers).
Jordan 2026-12-02: "fix the search to improve search results".
Usage: test_search_eval.py [--heldout] [VARIANT ...]   (variants below; default: all)"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import kb  # noqa: E402

# (question, planner-style query, answer regex, FTS term for the index check)
CASES = [
    ("Which CPU cores does the Alta Chat engine run on?", "CPU cores Alta Chat engine", r"A73 cores|GOMP_CPU_AFFINITY",
     "A73"),
    ("How big is the NPU's on-chip SRAM?", "NPU on-chip SRAM size", r"\b1 ?MiB", "SRAM"),
    ("How much free memory does the 1.7B model need?", "1.7B model free memory", r"2\.5 GB", "needs"),
    ("What does JB_HEAD8 do?", "JB_HEAD8", r"8-bit copy of the word table|int8 head|8-bit (word|head)", "JB_HEAD8"),
    ("What clock speed does the NPU run at?", "NPU clock speed", r"800 ?MHz", "800"),
    ("How fast is the SoC DMA engine?", "SoC DMA engine speed", r"147 ?MB/s", "147"),
    ("How many TOPS does a 3x3 convolution reach on the NPU?", "3x3 convolution TOPS NPU", r"1\.73", "TOPS"),
    ("What fixed the NPU freezing at the first job?", "NPU freeze first job fix",
     r"keep[-_ ]?powered|kept[- ]on|keep(ing)? (the NPU|it) powered", "powered"),
    ("What GPU is on the Alta board?", "Alta board GPU", r"Mali-G52", "Mali"),
    ("What does ETNA_ML_KEEP_IMAGE_CACHE do?", "ETNA_ML_KEEP_IMAGE_CACHE", r"KEEP_IMAGE_CACHE",
     "ETNA_ML_KEEP_IMAGE_CACHE"),
    ("How fast does MobileNet run on the NPU?", "MobileNet NPU speed", r"\b8 ms", "MobileNet"),
    ("What revision does etnaviv report for the NPU?", "etnaviv NPU revision", r"0x7120", "0x7120"),
    ("How many clean starts did the keep-powered build have?", "keep-powered clean starts", r"\b53\b", "53"),
    ("Where are the NPU hang dumps saved?", "NPU hang devcoredump location", r"devcoredumps", "devcoredumps"),
    ("How much faster does the Teflon disk cache make startup?", "Teflon disk cache startup",
     r"1200 ?(->|→|to) ?~?420|420 ms", "420"),
    ("What did the Portal 2 Vulkan probe find?", "Portal 2 DXVK probe", r"panvk bug|in-game hang|third panvk", "DXVK"),
    ("How big is the root eMMC?", "root eMMC size", r"117 GB", "eMMC"),
    ("What frame rate does the NPU upscaler get in 3D scenes?", "NPU upscaler FPS 3D", r"50-52 ?FPS", "FPS"),
    ("What is the 1.7B's decode speed in Alta Chat?", "1.7B decode speed ms per token", r"\b25[0-9] ?ms", "decode"),
    ("Which kernel does the board run?", "board kernel version", r"6\.12\.73", "6.12.73"),
    ("What does the reset-across-runtime-PM patch fix?", "etnaviv reset runtime PM patch",
     r"no reset|without (a )?reset|reset on power-up|power-up", "runtime"),
    ("What is the AXI SRAM split between the NPU and the CPU?", "AXI SRAM split NPU CPU", r"alta-sram|automatic split",
     "split"),
    ("How fast is a 1x1 convolution on the NPU?", "1x1 convolution NPU TOPS", r"0\.79", "0.79"),
    ("What does GOMP_SPINCOUNT do in Alta Chat?", "GOMP_SPINCOUNT", r"before sleeping|awake|~?42 ms", "GOMP_SPINCOUNT"),
]

# held out: written after the variants above were tuned on CASES; only for checking the final choice (--heldout)
HELDOUT = [
    ("What did glmark2 score with the CPU busy loops running?", "glmark2 CPU busy loops", r"\b530\b", "glmark2"),
    ("What does ETNA_ML_SHADER do?", "ETNA_ML_SHADER", r"transpose|softmax|avgpool", "ETNA_ML_SHADER"),
    ("What makes the NPU shader core hang?", "NPU shader core hang", r"512 vec4|above 512", "vec4"),
    ("How long did Teflon take to start before the disk cache?", "Teflon startup before disk cache", r"\b1200\b",
     "1200"),
    ("What does memwatch do?", "memwatch", r"swap", "memwatch"),
    ("How much faster is the x86 PC than the board for the simulations?", "x86 PC simulation speed vs board",
     r"~?9x|9 times", "9x"),
    ("Which Vulkan driver does the board use?", "board Vulkan driver", r"panvk", "panvk"),
    ("How much faster are paired chunks for the 135M?", "paired chunks 135M speed-up", r"1\.2[45] ?x", "1.24x"),
    ("What limits the speed of the SoC DMA engine?", "SoC DMA engine speed limit", r"latency|one read in flight",
     "latency"),
    ("What clock speed do the A73 cores run at?", "A73 clock speed", r"2\.2 ?GHz", "GHz"),
    ("What leaks CMA memory on the TV display?", "CMA display leak", r"gnome-shell", "CMA"),
    ("How many Mesa patches are in the etnaviv ML upstream series?", "etnaviv ML upstream Mesa patches", r"\b12\b",
     "upstream"),
]

OLD = dict(window=False, coord=False, per_doc=2, names_first=False, drop_filler=False)   # before 2026-12-02

# variant -> (search kwargs, use the question for the reranker)
VARIANTS = {
    "default": (dict(), False),                                # kb.Searcher.search as it is now
    "nonames": (dict(names_first=False), False),               # = default before names_first (2026-12-02)
    "nofiller": (dict(drop_filler=False), False),              # = default before drop_filler (2026-12-02)
    "base": (OLD, False),                                      # as shipped before 2026-12-02
    "win": (dict(OLD, window=True), False),                    # the reranker reads the term-densest 600 chars
    "coord": (dict(OLD, coord=True), False),                   # the OR list by summed idf of the terms present
    "win-coord": (dict(OLD, window=True, coord=True), False),
    "win-coord-pool3": (dict(OLD, window=True, coord=True, pool_per_doc=3), False),
    "win-coord-pool3-n15": (dict(OLD, window=True, coord=True, pool_per_doc=3, n_rerank=15), False),
    "wc-doc3": (dict(window=True, coord=True, per_doc=3, pool_per_doc=3, names_first=False, drop_filler=False),
                False),
    "wc-norerank": (dict(OLD, window=True, coord=True, use_rerank=False), False),
    "wc-doc3-norerank": (dict(window=True, coord=True, per_doc=3, pool_per_doc=3, use_rerank=False,
                              names_first=False, drop_filler=False), False),
    "pool4": (dict(OLD, pool_per_doc=4), False),               # up to 4 chunks of a document in the rerank pool
    "pool4-n20": (dict(OLD, pool_per_doc=4, n_rerank=20), False),
    "pool4-n20-q": (dict(OLD, pool_per_doc=4, n_rerank=20), True),  # ... the reranker scores against the question
    "n20": (dict(OLD, n_rerank=20), False),
    "base-q": (OLD, True),
}


def indexed(s, term, rx):
    rows = s.db.execute("SELECT body FROM fts WHERE fts MATCH ? LIMIT 3000", ('"%s"' % term.replace('"', ''),))
    return any(re.search(rx, b or "", re.I) for (b,) in rows)


def run(names, cases=None):
    global CASES
    CASES = cases or CASES
    s = kb.Searcher()
    rows = {}
    for q, kq, rx, term in CASES:
        rows[q] = dict(indexed=indexed(s, term, rx))
    for name in names:
        kw, use_q = VARIANTS[name]
        hit_q = hit_k = 0
        secs = []
        for q, kq, rx, term in CASES:
            for form, query in (("question", q), ("query", kq)):
                t = time.monotonic()
                hits = s.search(query, k=4, exclude=A.Agent.SEARCH_EXCLUDE, demote=A.Agent.SEARCH_DEMOTE,
                                rerank_query=q if use_q else None, **kw)
                secs.append(time.monotonic() - t)
                rank = next((i + 1 for i, h in enumerate(hits) if re.search(rx, h["text"], re.I)), None)
                rows[q][(name, form)] = rank
                if rank:
                    if form == "question":
                        hit_q += 1
                    else:
                        hit_k += 1
        n = len(CASES)
        print("%-12s question %2d/%d  query %2d/%d  (%.1f s / search, max %.1f)" % (
            name, hit_q, n, hit_k, n, sum(secs) / len(secs), max(secs)), flush=True)
    print()
    print("%-58s %-4s %s" % ("case (rank of the answer: question / query; - = not in the top 4)", "idx",
                             "  ".join("%-9s" % n for n in names)))
    for q, *_ in CASES:
        r = rows[q]
        print("%-58s %-4s %s" % (q[:58], "yes" if r["indexed"] else "NO", "  ".join(
            "%-9s" % ("%s/%s" % (r[(n, "question")] or "-", r[(n, "query")] or "-")) for n in names)))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--heldout"]
    run(args or list(VARIANTS), HELDOUT if "--heldout" in sys.argv else None)
