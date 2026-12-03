#!/usr/bin/env python3
"""planner_session.py (2026-12-02, planner LoRA): Alta Chat end to end on the 1.7B with the planner LoRA, the way the
app runs it: chat/agent_session.py (engine.start -> npu-attempt for --backend npu, agent.Agent, store=False), only the
turns are planner-focused: each route (search_files, web_search, both, no tool), follow-ups, and the questions the
adapter missed in the engine runs (memwatch, kb.py, the JB_HEAD8 follow-up: agent.localize may move them back).
Output: runs/chat-agent-<time>/session.log + session.json (per turn: plan, tools, every engine call, reply).
Usage (from ~/alta-npu): lora/planner_session.py [--backend npu|cpu] [--max-new 200]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chat"))
import agent_session as S  # noqa: E402

S.TURNS = ["What does JB_HEAD8 do?",                                          # files (adapter: web; localize)
           "Why does that save memory?",                                      # follow-up, files (adapter: web)
           "What's the latest Mesa release?",                                 # web
           "Is the Mesa version on my board older than the latest Mesa release?",   # both
           "What did memwatch report last night?",                            # files (adapter: web)
           "What model does kb.py use for embeddings?",                       # files (adapter: web)
           "Why did the half ladder hang the NPU?",                           # files
           "Make this more formal: gonna be late, sorry",                     # no tool
           "Write a haiku about winter",                                      # no tool
           "Remember that my board has 3.7 GB of RAM.",                       # no tool (memory)
           "What have we talked about so far?"]                               # no tool (chat overview)

if __name__ == "__main__":
    sys.exit(S.main())
