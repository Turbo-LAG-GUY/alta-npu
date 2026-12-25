# Recorder stage 1: the telemetry predictor (TP01, v1)

Jordan, 2026-12-24: "could you add any neural net logic to the core", then "yes go ahead with stage 1", then "you
could build a tage perceptron" (both uses: this hang watcher first, a CPU branch predictor later as a gateware
experiment). This is the hang watcher. Firmware only, no gateware change.

Division of work: the Alta-side session writes this spec, the bit-exact reference `tpred.py`, the test vectors, the
daemon and the fake FPGA. The FPGA session ports it to `recorder/firmware/main.c` and checks it against the vectors
(`recorder_host` first, then a RAM load). Flashing needs Jordan's OK in the FPGA session, each time.

## What it does

A hashed perceptron over geometric history lengths, the TAGE/perceptron idea from branch prediction. Each R record
the FPGA receives becomes an 8-bit symbol. Seven tables of int8 weights are indexed by hashes of the current symbol
and the 0, 1, 2, 4, 8, 16 and 32 symbols before it. Their sums (plus a bias) predict four "branches" over the next
8 records, and the tables learn online when each outcome is known. There's no offline training, no multiplier
except the hash, and no division apart from one 32-bit one for @dt.

| k | outcome (in the next 8 processed records) | why |
|---|---|---|
| 0 | stall: a record arrived >= 1500 ms after the one before it | the Alta stalled; the FPGA's own clock measures it |
| 1 | swap burst: swap used rose >= 8 MiB from one record to the next | swap storms come before swap stalls |
| 2 | memory dip: MemAvailable fell to <= this record's value - 200 MiB | |
| 3 | error: a record with kerr > 0 or gerr > 0 | kernel errors, GPU faults, timeouts, resets |

First replay of the ring (2026-12-23/24, 13,556 records, learning from zero): swap bursts precision 0.46 /
recall 0.59 (base rate 6.8%), memory dips 0.44 / 0.37 (base rate 5.3%). No stalls or errors happened, so those
learned "no". Swap predictions got better over time (second half 0.81 / 0.48, against 0.37 / 0.43 for "same as
this second").

## Which R lines it processes

An R line is processed if its payload (the text after `R `) has a `mem` key with a numeric value. The live
predictor parses the stored copy of the payload (printable, capped at 200 bytes, other bytes become `?`), so a
replay of the ring sees exactly what it saw. `!nn eval` parses its raw argument. Any other R line
(hwtest, garbage) is ignored entirely: no state changes, and @dt is not restarted by it. X lines (bad CRC) are never
processed. The daemon never sends a key named `nn`.

### Parsing

- Tokens are split on single spaces (0x20). Empty tokens are fine. A token without `=` is ignored.
- Keys used: `mem swp cpu gpu kerr gerr`, compared exactly. The first occurrence of a key wins.
- Value: decimal text to value x100, truncated toward zero:
  ```
  v = 0 (int64); neg = 0; digits = 0; p = value start
  if *p == '-': neg = 1; p++
  while isdigit(*p): { if v < 100000000000: v = v*10 + (*p - '0') }; digits++; p++
  v *= 100
  if *p == '.': p++; if isdigit(*p): { v += (*p-'0')*10; digits++; p++; if isdigit(*p): { v += *p-'0'; digits++ } }
  if digits == 0: missing
  if neg: v = -v
  v = clamp(v, -2147483647, 2147483647)            (saturation point 1 of 2)
  ```
  So `5.639` gives 563, `-.5` gives -50, `7.` gives 700, `1e5` gives 100, `abc` is missing.
- A missing key (absent or no digit) takes the previous processed record's value for that key, or 0 if there is none.
  So a missing key's delta is 0.

### @dt

`d = counter_now - counter_prev` (u64, counter at the previous processed line); `d32 = d > 0x7FFFFFFF ? 0x7FFFFFFF :
d`; `dt_ms = d32 / (hz / 1000)` (u32 division). The first processed record after a session break uses dt = 0, and
its deltas are 0.

## Per record (in this order)

`v[key]` = parsed (or held) values. `first` = no processed record since the last session break.
```
dt   = first ? 0 : dt_ms
dswp = first ? 0 : sat32(v.swp - prev.swp)
dmem = first ? 0 : sat32(v.mem - prev.mem)            sat32 = clamp to +-2147483647 (saturation point 2 of 2)
err  = v.kerr > 0 || v.gerr > 0
```
**1. Outcomes for pending predictions.** `ev = (dt >= 1500 ? 1 : 0) | (dswp >= 800 ? 2 : 0) | (err ? 8 : 0)`. For
each pending entry e, oldest first: `e.flags |= ev | (v.mem <= e.mem - 20000 ? 4 : 0)` (int64 compare, or keep
e.mem - 20000 from overflowing); `e.seen++`. Then, if the oldest entry has `seen >= 8`, train it (below) and drop it.
At most one entry is trained per record.

**2. Symbol.**
```
s  = v.mem < 60000 ? 3 : v.mem < 100000 ? 2 : v.mem < 150000 ? 1 : 0
s |= (dswp >= 100 ? 4 : 0) | (dmem <= -5000 ? 8 : 0) | (v.cpu >= 9000 ? 16 : 0) | (v.gpu >= 30000 ? 32 : 0)
s |= (dt >= 1150 ? 64 : 0) | (err ? 128 : 0)
```
History: `hist[0..32]` (33 bytes) shifts by one: `hist[i] = hist[i-1]` for i = 32..1, then `hist[0] = s`.

**3. Indices.** For table j = 0..6 with `L = {0, 1, 2, 4, 8, 16, 32}`: FNV-1a over the bytes
`j, hist[0], hist[1], ..., hist[L[j]]`:
```
h = 2166136261; for each byte b: h ^= b; h *= 16777619 (u32, wraps)
idx[j] = (h ^ (h >> 8) ^ (h >> 16) ^ (h >> 24)) & 0xFF
```
**4. Predict.** `y[k] = bias[k] + sum over j of T[j][idx[j]][k]` (int, range +-1016). Push a pending entry
`{idx[7], y[4], mem = v.mem, flags = 0, seen = 0}`. At most 8 entries are pending.

**5. Stall warning** (outcome 0 only):
```
above = y[0] >= 29 ? above + 1 : 0
below = y[0] <  0  ? below + 1 : 0
if armed && above >= 3:        warn: store a W entry after this R entry; warns++; armed = 0
else if !armed && below >= 3:  armed = 1
```
Then `prev = v`, `first = 0`.

### Training (an entry whose 8-record window is complete)

```
for k in 0..3:
  t = (e.flags >> k) & 1;  pred = e.y[k] >= 0
  stats[k][pred&&t ? 0 : pred ? 1 : t ? 2 : 3]++              (tp, fp, fn, tn; u32)
  if pred != t || abs(e.y[k]) <= 29:
     d = t ? +2 : -1
     for j in 0..6: T[j][e.idx[j]][k] = clamp(T[j][e.idx[j]][k] + d, -127, 127)
     bias[k] = clamp(bias[k] + d, -127, 127)
trained++
```
`e.y` is the sum when the prediction was made. The weights may have moved since; that's intended. Update the tables
in place in this order (k outer, j inner), because an entry's indices can collide.

### Session break

Happens at firmware start, after a successful `!nn commit`, on `!nn on` when it was off (nothing was watched
meanwhile), on `!mark stop` / `!mark stop <x>` (same rule as the gap
detector: not "stopper"), and for the scratch predictor on `!nn eval reset` (which also zeroes the weights) and
`!nn eval stop`. It clears the history (33 zeros), prev values (0) and `first = 1`, drops all pending entries
untrained, and sets `above = below = 0`, `armed = 1`. Weights, bias, stats, trained and warns are kept.

## What the firmware stores and reports

- **R entry:** with the predictor on, a processed R line's stored text gets ` nn=<y0>,<y1>,<y2>,<y3>` appended (signed decimal, at
  most 24 bytes, e.g. ` nn=-36,53,-40,-36`). The R reply stays `OK`. Daemon records are about 130 bytes now, and the
  daemon caps them at 200, well under the 427-byte limit.
- **W entry**, stored in its own block right after that R entry: `W stall y=<y0> nn=<y0>,<y1>,<y2>,<y3>`. warns
  is persisted like the other counts (blk_hdr.pad2 / the SDRAM header's pad2, the FPGA session's plan).
- **`!status`** gains ` nn=<y0>,<y1>,<y2>,<y3> warns=<n>` at the end (`nn=off` when off). The daemon's parser takes
  any extra keys.

## Image (card slots A/B in the MBR gap, and what `!nn put`/`commit` upload) - 7264 bytes, little-endian

| offset | size | field |
|---|---|---|
| 0 | 4 | magic `TP01` |
| 4 | 2 | version = 1 |
| 6 | 2 | tables = 7 |
| 8 | 2 | rows = 256 |
| 10 | 1 | outputs = 4 |
| 11 | 1 | 0 |
| 12 | 4 | trained |
| 16 | 4 | bias[4], int8 |
| 20 | 64 | stats[4][4] u32 (tp, fp, fn, tn per outcome) |
| 84 | 4 | warns |
| 88 | 8 | 0 |
| 96 | 7168 | T[7][256][4] int8, j outer, then row, then k |

The firmware saves the live image to the inactive slot now and then. Suggestion: every 600 processed records, one
512-byte block per record so no 0.7 s pause, with the header written last. It also saves on `!nn save`. At start it
loads the newest valid slot. With none, it starts from zeros. History and pending entries are not saved, because a
start is a session break.

As built (FPGA session, firmware "recorder v4", 2026-12-24): the slot header is at LBA 1024 (A) / 1088 (B) with
the image in the next 15 blocks; the header holds magic `TPS1`, gen, the on flag and the image's CRC-32. Slot =
gen & 1 (the first save goes to B), like the superblock. `!reboot` saves first. The warns count in the SDRAM header
and the block headers is authoritative at start and is copied into the image; a commit sets it from the image.

## Commands (all replies sealed as usual)

| command | reply | what |
|---|---|---|
| `!nn info` | `I nn v1 on=<0/1> trained=<n> warns=<n> bias=<b0>,<b1>,<b2>,<b3> s0=<tp>/<fp>/<fn>/<tn> s1=... s2=... s3=... slot=<A/B/-> gen=<n>` | |
| `!nn on` / `!nn off` | `OK` | off writes a newer header flagged off, so it stays off after a power-up |
| `!nn save` | `OK` / `ERR card` | write the live image now (`ERR card` with no card ring or a failed write) |
| `!nn begin <size>` | `OK` / `ERR size` | start an upload (size must be 7264) |
| `!nn put <off hex> <hex>` | `OK` / `ERR no begin` / `ERR ...` | up to 1024 bytes per line |
| `!nn commit <crc32 hex>` | `OK` / `ERR crc` / `ERR image` | check CRC-32 and header, install, save, session break |
| `!nn abort` | `OK` | firmware v6: close an open begin/put upload and drop the get snapshot; `OK` even with none open. Not a session break; no step, no ring entry, no card write. v4/v5 answer `ERR nn: ...` |
| `!nn get <off hex> <len>` | `I <hex>` / `ERR busy` | read the image back, len <= 1024. Firmware v5: served from a snapshot (below); `ERR busy` while a begin/put upload is open |
| `!nn get crc` | `I crc=<crc32 of the snapshot, 8 hex> trained=<n>` / `ERR busy` | firmware v5. v4 answers it with an ERR |
| `!nn eval reset` | `OK` | scratch predictor: zero everything (weights too) |
| `!nn eval stop` | `OK` | scratch predictor: session break |
| `!nn eval [#<n>] <dt_ms> <R payload>` | `I nn=<y0>,..,<y3> sym=<hh> idx=<7 x hh> upd=<h> w=<0/1>` or `I skip` | one full step on the scratch predictor; upd = bitmask of outcomes trained in this step. With `#<n>`: if n equals the last executed step number, resend that step's cached reply without stepping (the link drops bytes and the daemon retries; a double step would break the check). `reset` forgets the last step number |
| `!nn eval crc` | `I crc=<crc32 of scratch image, 8 hex> trained=<n> warns=<n>` | |

The scratch predictor is a second instance (about 7.3 KB plus pending), so evals never touch the live one.

`!nn get` snapshot (firmware v5, 2026-12-24). In v4, `!nn get` read the live image, so an R record trained between
two chunks of a download tore the copy (seen on the board: 3 bytes from the next step). In v5:
- every `!nn get` at offset 0 copies the live image into a snapshot, and later chunks are served from it;
- the first `!nn get` or `!nn get crc` after a begin/commit, or after a firmware start, also takes one;
- `!nn get crc` reports the snapshot's CRC-32 and trained count, and takes no new snapshot unless none is held;
- the snapshot shares the upload buffer, so get answers `ERR busy` while an upload is open (between `begin` and a
  successful `commit`). A failed commit (`ERR crc` / `ERR image`) leaves it open: a good commit, `!nn abort`
  (v6) or a firmware restart closes it.
- A failed commit stays open on purpose: over a lossy link a client can re-put just the bad chunk and commit
  again.
- Firmware v6 (flashed 2026-12-24 19:39): `!nn abort` clears the staging flag and the snapshot, then answers
  `OK`, open upload or not. The next get takes a fresh snapshot. A put after it answers `ERR no begin`. It does
  not touch the live predictor: no step, no session break, no ring entry, no card write. Checked on the board:
  begin, put, bad commit -> `ERR crc`, get -> `ERR busy`, abort -> `OK`, put -> `ERR no begin`, and `get crc`
  and `nn info` unchanged.

Client recipe (fpgarec.py `nn_get`):
1. Send no R record during the download (about 0.3 s).
2. Read chunks 0, 512, ... in order.
3. Send `!nn get crc` and compare the CRC with the assembled copy.
4. If the firmware is v4 (an ERR to `get crc`), read the first 16 bytes again instead and compare the trained
   count.
5. Start over on a mismatch, at most 3 times.
6. On `ERR busy` (an upload was left open, e.g. a load cut off by a daemon restart), send `!nn abort` and retry
   once; firmware before v6 answers it with an ERR, and then the get fails with a message saying so.

`nn load` sends `!nn abort` after any failed put or commit, so it never leaves an upload open on v6. On v4/v5 the
abort is an ERR, and the error that is reported is still the put or commit error.

## Test vectors: `testvec-v1.vec`

Start with `!nn eval reset`. Then each line:
- `S <dt> <payload> => <reply>` means send `!nn eval #<n> <dt> <payload>` (n = 1, 2, ... counting S lines) and
  expect `<reply>`;
- `B` means `!nn eval stop`;
- `Z => <reply>` means `!nn eval crc`.

There are 3,398 vectors:
- the edge cases (parse, saturation, skip, duplicates, breaks);
- 3,000 real ring records;
- the edge cases again, now with trained weights;
- a synthetic stall storm, a calm stretch and a second storm (two W warnings and one re-arm);
- the final image CRC.

`python3 tpred.py check testvec-v1.vec` re-checks the reference itself. Regenerate with `python3 tpred.py vectors
RING.txt testvec-v1.vec`; the vectors depend on the ring dump, so commit them, don't regenerate casually.

## Constants (v1; any change bumps the version, the image magic stays TP01)

L = {0,1,2,4,8,16,32}, 256 rows, 4 outputs, window H = 8, theta = 29, step +2 / -1, weights and bias +-127, W after
3 records with y0 >= 29, re-arm after 3 with y0 < 0. Thresholds: mem buckets 1500/1000/600 MiB, swap rise 1 MiB,
mem fall 50 MiB, cpu 90 %, gpu 300 irq/s, late 1150 ms, stall 1500 ms, swap burst 8 MiB, memory dip 200 MiB.
