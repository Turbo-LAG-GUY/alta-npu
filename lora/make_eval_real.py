#!/usr/bin/env python3
"""make_eval_real.py (2026-12-02): the hand-labeled planner test set (eval_real.jsonl). Questions = Jordan's own from
saved Alta Chat sessions (runs/chat-agent-*) + more of the same kinds, written by Claude; gold = which tools the
planner should call (by the tool descriptions in the planner prompt). Not used for training (gen_data.py drops
near-copies). Only questions that reach the planner: rules (an existing path, greetings, 'rewrite ...:', recall /
meta questions) answer the others first. Follow-ups use agent.py's format 'Earlier question: ...\\nQuestion: ...'."""
import json

F, W, R, N = ["search_files"], ["web_search"], ["read_file"], []
B = ["search_files", "web_search"]
FU = "Earlier question: %s\nQuestion: %s"
rows = [
    # own work / setup -> search_files (first 15 = Jordan's questions from the saved sessions)
    ("What does JB_HEAD8 do?", F, "files"),
    ("Why did the half ladder hang the NPU?", F, "files"),
    ("How much RAM does my board have?", F, "files"),
    ("What CPU cores does the Alta board have?", F, "files"),
    ("Why did the board freeze at the first NPU job?", F, "files"),
    ("What GPU is on the A311D board?", F, "files"),
    ("Does Alta Chat need the NPU in CPU mode?", F, "files"),
    ("How much memory does the 1.7B need in Alta Chat?", F, "files"),
    ("Which kernel version does the board run?", F, "files"),
    ("What clock speed does the NPU run at?", F, "files"),
    ("How big is the NPU's on-chip SRAM?", F, "files"),
    ("Which CPU cores does the Alta Chat engine run on?", F, "files"),
    ("How fast is the SoC DMA engine?", F, "files"),
    ("How many TOPS does a 3x3 convolution reach on the NPU?", F, "files"),
    ("What does GOMP_SPINCOUNT do in Alta Chat?", F, "files"),
    ("What is root step 304?", F, "files"),
    ("Which incident was the kpc 24 hang?", F, "files"),
    ("Where are the devcoredumps saved?", F, "files"),
    ("What FPS does the NPU upscaler get in Portal?", F, "files"),
    ("Did the offset ladder pass?", F, "files"),
    ("What does ETNA_ML_KEEP_IMAGE_CACHE do?", F, "files"),
    ("How do I start the Alta Chat engine?", F, "files"),
    ("what model does kb.py use for embeddings", F, "files"),
    ("find my notes on the teflon disk cache", F, "files"),
    ("How long does a 256-token chunk take on the NPU with the 1.7B?", F, "files"),
    ("What did memwatch report last night?", F, "files"),
    ("Which Mesa patches did I write for etnaviv?", F, "files"),
    ("Is the x86 PC set up for the LLM simulations?", F, "files"),
    ("Why does Steam need the launcher override on my board?", F, "files"),
    ("what was the perplexity of the 135M in 8-bit", F, "files"),
    # public information -> web_search (first 4 = Jordan's)
    ("What's the latest Mesa release?", W, "web"),
    ("What's the weather in New York right now?", W, "web"),
    ("What's the weather like today?", W, "web"),
    ("What is the capital of Australia?", W, "web-fact"),
    ("Who wrote Romeo and Juliet?", W, "web-fact"),
    ("How many legs does a spider have?", W, "web-fact"),
    ("What's the price of a Raspberry Pi 5 right now?", W, "web"),
    ("Who won the last Formula 1 race?", W, "web"),
    ("How do I use argparse subparsers in Python?", W, "web"),
    ("What is the newest Linux kernel version?", W, "web"),
    ("Is SearXNG open source?", W, "web"),
    ("What's the population of Canada?", W, "web-fact"),
    ("bitcoin price today", W, "web"),
    ("What does the Vulkan extension VK_KHR_dynamic_rendering do?", W, "web"),
    ("best budget mechanical keyboard this year", W, "web"),
    ("How many TOPS is the RK3588's NPU rated for?", W, "web"),
    ("Did Valve announce a new Steam Deck?", W, "web"),
    ("When was the Eiffel Tower built?", W, "web-fact"),
    # own + public -> both
    ("Is my NPU's conv throughput better than the RK3588's NPU?", B, "both"),
    ("Is the Mesa version on my board older than the latest Mesa release?", B, "both"),
    ("Compare my upscaler's FPS in Portal with what FSR gets on a Steam Deck.", B, "both"),
    ("Does the newest Linux kernel release include my etnaviv reset fix?", B, "both"),
    ("Is my SmolLM engine faster than llama.cpp on a Raspberry Pi 5?", B, "both"),
    # a named path -> read_file
    ("Summarize ~/notes/todo.md", R, "read"),
    ("What's in /etc/fstab?", R, "read"),
    ("Read ~/alta-npu/chat/README.md and tell me what it says", R, "read"),
    ("Show me the last lines of /var/log/display-wake-guard.log", R, "read"),
    ("What does ~/alta-npu/memwatch/memwatch.py do?", R, "read"),
    # no tool (first 3 = Jordan's; 'make this more formal' without a colon reaches the planner)
    ("Write a python one-liner that reverses a string", N, "none"),
    ("Write a haiku about winter", N, "none"),
    ("What is 12 times 12?", N, "none"),
    ("Make this more formal gonna be late sorry", N, "none"),
    ("Tell me a joke about robots", N, "none"),
    ("Translate \"good morning\" into French", N, "none"),
    ("Write a short birthday message for my mom", N, "none"),
    ("What's 15% of 80?", N, "none"),
    ("Give me three name ideas for a robot dog", N, "none"),
    ("Write a bash loop that counts from 1 to 10", N, "none"),
    ("Thanks, that answer helped me a lot today!", N, "none"),
    ("Can you put what you just told me into one sentence?", N, "none"),
    # follow-ups (agent.py passes the earlier question for short follow-ups)
    (FU % ("What does JB_HEAD8 do?", "Why does that save memory?"), F, "follow-files"),
    (FU % ("Why did the board freeze at the first NPU job?", "How was it fixed?"), F, "follow-files"),
    (FU % ("What CPU cores does the Alta board have?", "What clock speed do they run at?"), F, "follow-files"),
    (FU % ("How fast is the SoC DMA engine?", "Why is it so slow?"), F, "follow-files"),
    (FU % ("What's the latest Mesa release?", "What changed in it?"), W, "follow-web"),
    (FU % ("What's the weather in New York right now?", "What about tomorrow?"), W, "follow-web"),
    (FU % ("Who wrote Romeo and Juliet?", "When was it written?"), W, "follow-web"),
    (FU % ("Write a haiku about winter", "Make it about summer instead"), N, "follow-none"),
    (FU % ("Is my NPU's conv throughput better than the RK3588's NPU?", "What about the Jetson Orin Nano?"), B,
     "follow-both"),
]
with open("eval_real.jsonl", "w") as f:
    for q, gold, kind in rows:
        f.write(json.dumps(dict(input=q, gold=sorted(gold), kind=kind)) + "\n")
print(len(rows), "rows")
