#!/usr/bin/env python3
"""remote_embed.py (2026-12-03): meaning vectors for reference documentation, made on the x86 PC.

The board embeds only tier 0 (Jordan's own notes, ~200 tok/s on the A73s). Reference docs (man pages, package docs,
kernel Documentation/: ~83k chunks) were keyword-only, so file search ranked /etc/init.d/rsync above rsync(1) for
"What does rsync --delete do?" (Jordan: "knowledge base shouldn't be so limited just to this space"). The PC's GPU
embeds them in minutes with the same model (BAAI/bge-small-en-v1.5; the board runs it as q8_0 GGUF), and the text of
each chunk is built exactly as kb.embed_pending builds it.

  board:  remote_embed.py export OUT.jsonl.gz      reference chunks without a vector + 300 tier-0 chunks that have
                                                   one (the check)
  PC:     remote_embed.py embed IN.jsonl.gz OUT.npz   (the PC's .venv-lora: torch + transformers)
  board:  remote_embed.py import IN.npz            refuses if the PC's vectors differ from the board's on the check
                                                   chunks (mean cosine < 0.97); then vecs table + vecs.npy
What goes to the PC (over the LAN, Jordan's own machine, as the LoRA session's data does): the reference chunks
(system documentation: kb.is_reference paths only) and the 300 check chunks, which are pieces of Jordan's own notes.
"""
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def text_of(name, heading, body):
    return ("%s > %s\n%s" % (name, heading, body)) if heading else ("%s\n%s" % (name, body))   # = kb.embed_pending


def export(out):
    import kb
    db = kb.connect()
    n = 0
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for h, in db.execute("SELECT hash FROM docs WHERE tier=1").fetchall():
            paths = [p for (p,) in db.execute("SELECT path FROM files WHERE hash=?", (h,))]
            if not paths or not all(kb.is_reference(p) or "://" in p for p in paths):
                continue                              # every copy must be reference documentation
            for cid, name, head, body in db.execute(
                    "SELECT c.id, f.name, f.heading, f.body FROM chunks c JOIN fts f ON f.rowid=c.id LEFT JOIN vecs v "
                    "ON v.chunk_id=c.id WHERE c.hash=? AND v.chunk_id IS NULL", (h,)):
                f.write(json.dumps(dict(id=cid, t=text_of(name, head, body or ""))) + "\n")
                n += 1
        for cid, name, head, body in db.execute(
                "SELECT c.id, f.name, f.heading, f.body FROM vecs v JOIN chunks c ON c.id=v.chunk_id JOIN fts f "
                "ON f.rowid=c.id ORDER BY random() LIMIT 300"):
            f.write(json.dumps(dict(id=cid, t=text_of(name, head, body or ""), check=True)) + "\n")
    print("exported %d reference chunks + 300 check chunks -> %s" % (n, out))


def embed(inp, out):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    rows = [json.loads(ln) for ln in gzip.open(inp, "rt", encoding="utf-8")]
    name = "BAAI/bge-small-en-v1.5"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    vs = []
    with torch.no_grad():
        for i in range(0, len(rows), 256):
            b = tok([r["t"] for r in rows[i:i + 256]], padding=True, truncation=True, max_length=512,
                    return_tensors="pt").to("cuda")
            v = model(**b).last_hidden_state[:, 0].float()          # bge: the [CLS] vector, normalized
            vs.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
    np.savez(out, ids=np.array([r["id"] for r in rows], dtype=np.int64), v=np.concatenate(vs).astype(np.float16),
             check=np.array([bool(r.get("check")) for r in rows]))
    print("embedded %d chunks -> %s" % (len(rows), out))


def import_(inp, min_cos=0.97):
    import kb                                         # first: it puts the venv's numpy on the path
    import numpy as np
    z = np.load(inp)
    ids, v, check = z["ids"], z["v"], z["check"]
    db = kb.connect()
    cos = []
    for cid, vec in zip(ids[check], v[check]):
        b = db.execute("SELECT v FROM vecs WHERE chunk_id=?", (int(cid),)).fetchone()
        if b:
            cos.append(float(np.dot(np.frombuffer(b[0], dtype=np.float16).astype(np.float32), vec.astype(np.float32))))
    print("check: %d chunks, cosine PC vs board mean %.4f min %.4f" % (len(cos), np.mean(cos), np.min(cos)))
    if not cos or np.mean(cos) < min_cos:
        sys.exit("refused: the PC's vectors don't match the board's")
    new = [(int(c), x.astype(np.float16).tobytes()) for c, x, k in zip(ids, v, check) if not k]
    db.executemany("INSERT OR REPLACE INTO vecs(chunk_id, v) VALUES(?,?)", new)
    db.execute("UPDATE docs SET embedded=1 WHERE hash IN (SELECT DISTINCT c.hash FROM chunks c JOIN vecs v "
               "ON v.chunk_id=c.id JOIN docs d ON d.hash=c.hash WHERE d.tier=1)")
    db.commit()
    kb.save_vectors(db)
    print("imported %d vectors; vecs.npy rewritten" % len(new))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        export(sys.argv[2])
    elif cmd == "embed":
        embed(sys.argv[2], sys.argv[3])
    elif cmd == "import":
        import_(sys.argv[2])
    else:
        sys.exit(__doc__)
