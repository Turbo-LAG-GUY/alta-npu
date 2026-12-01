"""offset_serve_test.py SOCK IDS.i32 (2026-11-26): offset chunks + slots through jb_prefill --serve (offset-ladder.sh O4).
Prints one JSON line per GEN: slot, prompt length, PREFILL path / chunks / decode steps, generated ids."""
import json
import socket
import struct
import sys

sock_path, toks_path = sys.argv[1], sys.argv[2]
ids = list(struct.unpack("<%di" % (len(open(toks_path, "rb").read()) // 4), open(toks_path, "rb").read()))
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect(sock_path)
f = s.makefile("rb")
ready = f.readline().decode().strip()
print(ready[:200])


def cmd(line):
    s.sendall((line + "\n").encode())
    return f.readline().decode().strip()


def gen(prompt, max_new=12):
    s.sendall(("GEN %d 0 0 1 1 1 %d %s\n" % (max_new, len(prompt), " ".join(map(str, prompt)))).encode())
    out, pre = [], None
    while True:
        w = f.readline().decode().split()
        if w[0] == "PREFILL":
            pre = w[1:]
        elif w[0] == "TOK":
            out.append(int(w[1]))
        elif w[0] == "END":
            return pre, out, w[1:]
        elif w[0] == "ERR":
            raise SystemExit("ERR " + " ".join(w[1:]))


res = {}
# 1. slot 0: a 600-token prompt (chunks at p0 = 0, 256, then decode or a chunk)
print(cmd("SLOT 0"))
p1 = ids[:600]
pre, out, end = gen(p1)
res["a"] = out
print(json.dumps(dict(step="slot0 600", prefill=pre, out=out)))
# 2. slot 1: another prompt (the planner's place), 400 tokens
print(cmd("SLOT 1"))
p2 = ids[700:1100]
p2[0] = 1
pre, out, end = gen(p2)
print(json.dumps(dict(step="slot1 400", prefill=pre, out=out)))
# 3. slot 1 again: + 190 new tokens; near the slot's end (cap 600) the chunk must start earlier
p3 = p2 + ids[1100:1290]
pre, out, end = gen(p3)
res["c"] = out
print(json.dumps(dict(step="slot1 590 (+190: shifted chunk)", prefill=pre, out=out)))
# 4. back to slot 0: its prefix must still be cached (only the new tokens processed)
print(cmd("SLOT 0"))
p4 = p1 + res["a"] + ids[600:640]
pre, out, end = gen(p4)
res["d"] = out
print(json.dumps(dict(step="slot0 continue (+%d)" % (len(p4) - len(p1)), prefill=pre, out=out)))
print(cmd("INFO"))
print("RESULT " + json.dumps(res))
s.sendall(b"QUIT\n")
