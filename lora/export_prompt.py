#!/usr/bin/env python3
"""export_prompt.py (2026-12-02, board): writes planner_prompt.json = Alta Chat's planner system prompt exactly as
agent.py builds it (PLANNER_SYSTEM + tools_json(DEFAULT_TOPICS)), so the PC scripts use the same text without
importing agent.py (it needs kb.py's database)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "chat"))
import agent  # noqa: E402

sysp = agent.PLANNER_SYSTEM.format(tools=json.dumps(agent.tools_json(agent.DEFAULT_TOPICS)))
# the rules that answer before the planner (agent.py): examples they catch never reach it
rules = {k: [getattr(agent, k).pattern, getattr(agent, k).flags]
         for k in ("SMALLTALK", "TRANSFORM", "REMEMBER", "META", "BACKREF")}
json.dump(dict(system=sysp, topics=agent.DEFAULT_TOPICS, im_start=agent.IM_START, im_end=agent.IM_END, rules=rules,
               source="chat/agent.py PLANNER_SYSTEM + tools_json(DEFAULT_TOPICS)"),
          open(os.path.join(HERE, "planner_prompt.json"), "w"), indent=1)
print("wrote planner_prompt.json, %d chars" % len(sysp))
