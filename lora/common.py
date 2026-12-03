"""common.py (2026-12-02): shared pieces for the planner LoRA (gen_data / train_lora / eval_planner).
Prompt ids are built exactly like chat/agent.py Agent._planner_ids (same tokenizer, same pieces), so training and eval
see the tokens the engine would."""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
AI = os.path.expanduser("~/Documents/AI_Projects")
MODEL_17B = AI + "/npu-llm/models/SmolLM2-1.7B-Instruct"
WORK = AI + "/npu-llm/lora"                     # data, adapters, results (PC)
P = json.load(open(os.path.join(HERE, "planner_prompt.json")))
SYSTEM, IM_START, IM_END = P["system"], P["im_start"], P["im_end"]
TOOLS = ("search_files", "web_search", "read_file")
# chat/agent.py PATH_RX (paths come from the user's message)
PATH_RX = re.compile(r"(?<![\w/])((?:~|/)[\w.+@-]*(?:/[\w.+@-]+)+/?)")
TOOL_CALL_RX = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)


class Prompter:
    """token ids for the planner: MODE 'full' = today's system prompt (524 tokens), 'none' = no system message"""

    def __init__(self, tok_path=MODEL_17B + "/tokenizer.json"):
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(tok_path)

    def enc(self, s):                           # = agent.py Agent.enc
        return self.tk.encode(s, add_special_tokens=False).ids

    def dec(self, ids):
        return self.tk.decode(ids, skip_special_tokens=False)

    def msg(self, role, text):
        return [IM_START] + self.enc(role + "\n" + text) + [IM_END] + self.enc("\n")

    def ids(self, question, mode):
        pre = self.msg("system", SYSTEM) if mode == "full" else []
        return pre + [IM_START] + self.enc("user\n" + question) + [IM_END] + self.enc("\n") + \
            [IM_START] + self.enc("assistant\n")


def parse(raw):
    """chat/agent.py Agent.plan's parser: calls (list) or [] (no tool_call block / bad JSON = no tool)"""
    m = TOOL_CALL_RX.search(raw)
    calls = []
    if m:
        try:
            v = json.loads(m.group(1).strip())
            calls = [c for c in (v if isinstance(v, list) else [v]) if isinstance(c, dict) and c.get("name")]
        except ValueError:
            calls = []
    return calls, bool(m)


def toolset(calls):
    return sorted({str(c.get("name")) for c in calls})


def render(calls):
    """the training target, in the base model's own one-line form (its replies with the full prompt look exactly like
    this: <tool_call>[{"name": "search_files", "arguments": {"query": "JB_HEAD8"}}]</tool_call>); no tool = an empty
    list (agent.py reads [] as no tool, like the base model's refusal sentence)"""
    return "<tool_call>" + json.dumps([{"name": c["name"], "arguments": c["arguments"]} for c in calls]) + \
        "</tool_call>"


STOP = set("""a an the and or but if of to in on at for from by with about into over under is are was were be been
being do does did done have has had i me my mine we our you your it its this that these those what which who whom whose
when where why how can could should would will shall may might must please tell show find look give get let know
there here then than so as not no yes just also any some more most very much many""".split())


def useful_query(c):
    """roughly chat/agent.py useful_call: a search query needs a content word (kb.STOP is bigger; close enough)"""
    if c.get("name") == "read_file":
        return bool(str((c.get("arguments") or {}).get("path", "")).strip())
    q = str((c.get("arguments") or {}).get("query", ""))
    return any(w not in STOP for w in re.findall(r"[a-z0-9_]{3,}", q.lower()))


RULES = {k: re.compile(p, f) for k, (p, f) in P["rules"].items()}


def caught_by_rules(text):
    """agent.py answers these before the planner (greeting, 'rewrite ...:', remember / recall / meta questions)"""
    return len(text.strip()) <= 2 or any(rx.search(text) if k != "SMALLTALK" and k != "TRANSFORM" and k != "REMEMBER"
                                         else rx.match(text) for k, rx in RULES.items())
