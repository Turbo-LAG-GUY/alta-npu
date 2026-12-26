# Tang Nano 20K hang recorder: the Alta side

The Tang Nano 20K FPGA sits on the Alta's USB (BL616 debugger, FT2232 id 0403:6010; its UART is
`/dev/tangnano20k` → `ttyUSB1`, after root step 311). The FPGA side (gateware + VexRiscv firmware) belongs to
the FPGA session, in `~/Documents/Projects/FPGAs`. This folder holds the Alta side. Started 2026-12-23.

Jordan's choices (2026-12-23):
- USB only for now: no header wiring.
- Recorder first, then the 10 ns timing probe, then the FPGA as a co-processor.
- SysRq dumps sent by the FPGA are approved, but they need a wire to the debug UART (2J1 pin 3), so they wait for wiring.

## What it does

`fpgarec.py daemon` owns the FPGA's UART. Every second it sends one record, which doubles as the heartbeat:

    R seq=8 b=<boot id> up=<uptime s> wall=<epoch> mem=<MemAvailable MiB> swp=<swap used MiB> ld=<load1> cpu=<%> tC=<cpu °C> npu=<irq/s> gpu=<irq/s> cma=<CmaFree MiB> gf=<Mali MHz> kerr=<n> gerr=<n>

`kerr` counts new kernel log records at err level or worse since the last record; `gerr` counts new panfrost/mali
lines with fault, timeout, reset, hang or error (from /dev/kmsg, readable because kernel.dmesg_restrict=0). The
last four fields were added 2026-12-24 at the graphics session's suggestion, to tell a GPU hang from memory
exhaustion.

The FPGA stamps each line with its own 60 MHz counter and keeps the ring on its TF card. If no line arrives
for 10 s after a record (and before a stop mark), it stores an `I gap` incident.

When it saves the ring tail (to `~/Documents/AI_Projects/fpga-recorder/dumps/`):
- **At start, previous boot:** it reads the last 256 KiB. If the previous boot ended without `M stop` (freeze,
  watchdog reset, power cut) or has a gap incident, it saves `prev-<boot>-unclean|incident`.
- **At start, same boot (the daemon was restarted):** it saves `restart-<boot>-incident` only if the ring shows a
  gap, i.e. the daemon was gone or frozen for 10 s or more (for example, the OOM killer in a swap storm). A quick
  restart saves nothing.
- **While running:** it polls `!status` every 30 s, and right after any record that comes more than 5 s after the
  previous one (its own process was frozen). When the FPGA's incident count has gone up (a stall that recovered
  without a reboot), it saves the last 128 KiB as `boot-<id>-incident<n>`.

After each save it writes `M saved <label>`, and later checks ignore gaps before that mark, so an incident is
saved once. Each start writes `M boot` (or `M restart` in the same boot); a clean stop (SIGTERM) writes `M stop`.
A gap counts only between a record and the next `M stop`. A session ended clean if its last word is an `M stop`,
so a `release` pause (see below) is not a freeze.

The FPGA boots the recorder from flash and the ring is on its TF card, so it survives an Alta reset and FPGA power
loss. An Alta reboot test (does the Tang keep USB power through it?) is still to be done.

## Commands

    python3 fpgarec.py daemon                 # normally the system unit alta-fpga-recorder.service (root step 312)
    python3 fpgarec.py status                 # S t=<hex> hz=<dec> recs= used= size= inc= last_inc= boots=
    python3 fpgarec.py dump --pretty          # newest 1 MiB (--all for everything), counter as seconds since FPGA power-up
    python3 fpgarec.py dump --bytes 65536 -o tail.log
    python3 fpgarec.py mark "starting NPU run 42"
    python3 fpgarec.py gap 20 | time | clear --yes
    python3 fpgarec.py release 1800           # the daemon closes the port for 1800 s (default 600, max 86400)
    python3 fpgarec.py resume                 # ... and takes it back now

These go through the daemon's socket: `$XDG_RUNTIME_DIR/alta-fpga-recorder.sock` (started by hand), else
`/run/alta-fpga-recorder/recorder.sock` (the system unit; it outlives logouts). `--direct` opens the port instead.

`release` is how anyone else (the FPGA session, litex_term, a flash write) gets the UART while the service runs,
without sudo. It writes `M stop release <s>s ...` first, which disarms the FPGA's gap detector. When the time is
up the daemon reopens the port, unless someone still has it open, in which case it waits. After a release, end
your own test lines with `!mark stop ...` too, or a gap before the daemon is back counts as an incident. The port is never shared: the daemon refuses to open it if another program has it open, and sets
TIOCEXCL so later openers (litex_term, a terminal) get EBUSY instead of silently stealing bytes.
A dump can contain the same record twice: when the FPGA's OK reply is lost, the daemon resends the record, and
the `seq=` field shows the duplicate.

## Stage 1: the telemetry predictor (nn/)

Jordan, 2026-12-24: neural-net logic in the core, as a TAGE perceptron (he chose both uses: this hang watcher
first, a branch predictor inside the soft CPU later as a gateware experiment). The FPGA scores every R record
with a hashed perceptron over geometric history lengths and learns online. Spec: `nn/SPEC.md`. Bit-exact reference:
`nn/tpred.py`. Vectors: `nn/testvec-v1.vec`. The FPGA session ports it to the firmware; the fake already runs it.

    python3 fpgarec.py nn info                    # trained steps, warnings, bias, tp/fp/fn/tn per outcome
    python3 fpgarec.py nn load nn/pretrained-20261224.tp    # start from what it learned on the 12-23/24 ring
    python3 fpgarec.py nn get backup.tp | nn on | nn off | nn save
    python3 fpgarec.py nn check nn/testvec-v1.vec # the firmware against the reference (scratch predictor)
    python3 nn/tpred.py replay RING.txt           # what it would have learned from a ring dump (dump --all)

It predicts four things over the next 8 s: a stall (a record >= 1.5 s late by the FPGA's clock), a swap burst,
a memory dip, a kernel/GPU error. R entries get ` nn=y0,y1,y2,y3` (above 0 = expected). A stall forecast held for
3 s stores a `W` entry, and the daemon logs it.

Late records are training data now, so the daemon keeps sending records between the lines of long operations
(dump, nn load/check, incident saves). They stay <= 1.35 s apart (stall = 1.5 s).

`nn get` is the exception. `!nn get` reads the live predictor, so a record trained between two chunks tears the
copy. That happened on 2026-12-24: 3 bytes came from the next step. Since then the daemon sends no record during
the ~0.3 s of chunks, reads the header again at the end, and starts over if the trained count changed.

Before borrowing the port with an older daemon, run `nn save` and `release` back to back. The current daemon
saves by itself before a release or a shutdown. On 2026-12-24 one record trained between a manual save and the
release, and that one step was lost when the FPGA reloaded from the card.

Health check, 2026-12-24: 27,357 real records from 06:16 to 14:05, across FPGA starts boots 15 to 21, including
the flash of firmware v5. Every nn= field matched `nn/tpred.py`, and the live image was identical to the
reference. That needed two lost steps modelled: one record trained between a manual `nn save` and the
`release` before load 2 (boots 17), and one before the v5 test (boots 18). The old daemon sends a due record
between two separate client commands, so a manual save followed by a release can't close the gap. Only the
daemon's own save-on-release can.

Firmware v5 (flashed 2026-12-24 ~13:58 with Jordan's OK) serves `!nn get` from a snapshot and answers
`!nn get crc`; see nn/SPEC.md. In the emulator (bpred/), v5 gives the same replies, ring text and test-vector
results as v4, with 24% fewer instructions per record (18,058 → 13,718) and about 26% fewer estimated cycles.

Firmware v6 (flashed 2026-12-24 19:39 by the FPGA session, with Jordan's OK) adds `!nn abort`. It closes an
upload that a failed put or commit left open, which would otherwise make `!nn get` answer `ERR busy` until a
good commit or a restart. The daemon sends it after a failed `nn load`, and on `ERR busy` from a get before
retrying once. `fpgarec.py nn abort` sends it by hand. Older firmware answers it with a harmless ERR.

Daemon restarted 2026-12-24 20:04 with Jordan's OK, so all of today's fixes are now live: save on release and
shutdown (both seen in the journal), releases that survive a restart, the safe `nn get`, and `nn abort`.
Restarted again at 20:07 for one more fix. At the end of the 19:43 dump of 9.7 MB, the old client's `out +=
chunk` loop (quadratic: about 1 s for 10 MB) held the daemon's `sendall`. One record came 1.57 s late, and the
predictor learned a stall from it: s0 went from 0/1/0 to 0/7/8, since one late record labels every prediction
in its window. Now the client joins its chunks once, and the daemon sends big replies in 256 KiB pieces with a
tick between them. The same ~10 MB dump repeated after the fix: the longest record gap was 1.051 s.

Health recheck after v6, 2026-12-24 19:43: 47,661 records since boots 15 (13.3 h, starts 15 to 24, two flashes).
Every nn= field matched, there were no W entries on either side, and the live image (trained=61126) was
identical to the reference. This borrow lost no step: the FPGA session ran `nn save` and `release` within a
second, and the card slot held trained=61081, the count the reference reached at the stop. The two earlier lost
steps (boots 17, 18) are still the only ones.

Live since 2026-12-24 ~06:10: firmware v4 (TP01) flashed by the FPGA session with Jordan's OK (image at 0x200000
only; the v3 image is kept in its attic). Its C port matched all 3,398 vectors on recorder_host and on the board.
pretrained-20261224.tp loaded with `nn load` (read back identical, trained=13516, card slot B gen 1). In the first
89 live training steps it caught 23 swap bursts, missed 1, with 36 false alarms, and was still adapting.

Before a `release` and before its own shutdown, the daemon sends `!nn save`. A board test's reset, or an Alta
power-off (which cuts the FPGA's power), would otherwise lose what it learned since the last background save (every
600 records). On 12-24 the FPGA session's JTAG reset after the CFU benchmark lost 90 steps that way.

A release now survives a daemon restart: it's kept in `/dev/shm/alta-fpga-recorder_<port>.release` (boot id +
CLOCK_BOOTTIME deadline), checked before the port is opened, and cleared by `resume`. On 12-24 a service restart 15 s
into the FPGA session's release reopened the port early. No harm was done, because its flash write had already
finished.

Tests: daemon -> fake: 3,398/3,398 vectors on a clean emulated link (55 s) and with 0.3% of bytes dropped (169 s,
744 resends; eval steps are numbered so a resend is answered from cache). First replay over the ring (13,556
records, learning from zero): swap bursts precision 0.46 / recall 0.59 (base rate 6.8%); memory dips 0.44 / 0.37
(5.3%). Training step +2/-1 chosen over +1/-1 (F1 0.52 vs 0.40 for swap bursts).

## RGB status LED (firmware v7, agreed with the FPGA session 2026-12-25)

Jordan asked for a colour indicator on the FPGA. The board's WS2812 (pin 79) sits in the recorder SoC as LiteX's
WS2812 core (`--with-rbg-led`, a wishbone slave at 0x20000000, no new CSRs). Firmware v7 picks the colour
itself on every tick, from the FPGA's own state. So the LED still tells the truth when the Alta is hung or
the daemon is dead, which is the point of a hang watcher. Gateware and firmware are the FPGA session's work;
the host side and `fake_fpga.led_state()`, the reference for the colour choice, are here.
The six plain (orange) LEDs, which earlier firmware used for link and card bits, are off from v7 on (Jordan,
2026-12-25): the RGB LED is the only indicator.

Jordan's scheme (2026-12-25): **a rainbow cycle when the Alta is idle, steady yellow to red as load rises**,
and the rest of the first table kept ("white flash on start is cool"). Its warnings blink, so they can't be
mistaken for the steady load colours; the faster the blink, the more urgent. The first matching row wins. Every
colour is shown at about 1/16 brightness, host colours included:

| state (`led=`) | colour | when |
|---|---|---|
| start | white, ~0.5 s | firmware start |
| card | magenta | TF card failed or stale |
| stall | red, blinking 2 Hz | armed and no line for the gap time (`!gap`, 10 s by default): an `I gap` is open |
| host | host colour | `!led <rrggbb> <s>` until it expires (never hides card or stall) |
| warned | orange, blinking 1 Hz | the predictor has warned; until 3 calm records re-arm it |
| caution | yellow, blinking 0.5 Hz | the predictor is rising (y0 >= 29), the last record came >= 1150 ms late, or armed and silent >= 1500 ms so far (a stall in progress, before red) |
| waiting | blue | not armed: before the first R line, or after a clean stop (`!mark stop`: Alta shutdown or a release) |
| npu | green, steady | NPU work: `npu=` > 0 (NPU interrupts/s; idle is exactly 0), held 3 records after the last one so gaps between jobs don't flicker. Above load, because NPU jobs also load the CPU (Jordan, 2026-12-25) |
| load | steady: yellow ffc000 at 20 % -> orange ff6000 at 60 % -> red ff0000 at 100 % | smoothed load >= 20 %, until it falls below 15 % |
| idle | rainbow, one turn per ~6 s | records arriving, load low. Its motion also tells a live FPGA from a frozen one |

Silences count different lines. Caution's "silent >= 1500 ms so far" counts R lines only, so a `!status`
or `!led` query can't hide a stuck record producer. Stall counts any line, like the ring's `I gap` entries.
So a query ends a stall, and red is visible only while nothing at all arrives. "Late" = armed and this R line
>= 1150 ms after the previous one, with nn on or off; the first R line after a stop or a session break is never
late. All three are the FPGA session's v7 choices, mirrored in the fake.

Load = `cpu=` from each R record (busy % across all six cores, so one busy core is ~17 %). `npu=` is an
interrupt rate, not a percentage, so it drives the green row instead of the load colour.
Load is smoothed as `load += (new - load) / 4` per record. A 1 s blip doesn't change the colour; a sustained load shows
within ~2 s. Measured on the ring (68,328 records, 2026-12-22..25, a busy build period): 10th percentile 8 %,
median 28 %. A quiet desktop shows the rainbow; builds show yellow to red.
No NPU job has run since the ring began (all 68,325 records have npu=0), so green is checked against the fake only
until the next NPU job. Reference: `fake_fpga.load_update()`, `load_rgb()`, `cycle_rgb()`, `led_state()`.

| command | reply |
|---|---|
| `!led auto` | `OK`: drop the host colour |
| `!led <rrggbb> <s>` | `OK`; shows the colour for s seconds (1-3600), then back to auto, so a dead daemon can't leave a colour behind. Otherwise `ERR led: auto\|<rrggbb> <s>` |
| `!led` | `I led=<state> rgb=<rrggbb as shown: >>4, 000000 in a blink-off phase> load=<smoothed %> host=<s left, 0 = none> hw=ws2812\|none>` |
| `!info` | gains ` led=<state>`, the row in force: start, card, stall, host, warned, caution, waiting, npu, load or idle |

`fpgarec.py led cyan 30` (a name or rrggbb; 60 s by default), `fpgarec.py led auto`, and `fpgarec.py led`
alone prints the bare `!led` line. On v6 the command answers "this firmware has no '!led' (v7+)". The running
daemon learns the `led` operation at its next restart.

## The FPGA as a folder (`~/FPGA`, 2026-12-25)

`fpgafs.py` mounts the recorder read-only at `~/FPGA` (FUSE via fusepy in ~/Documents/AI_Projects/.venv; user
unit `alta-fpgafs.service`, starts at login; an FPGA bookmark sits in the Files sidebar). It uses only the
daemon socket and never the serial port, so recording goes on. Nothing in it can be written, and it offers no
operation that changes anything (no clear, mark, gap, led, nn load/save).

| Path | What |
|---|---|
| `status.txt` | live: records, log size, FPGA uptime, firmware starts, warnings, last nn=, firmware, LED (asks at most every 5 s) |
| `log/all.txt`, `last-hour.txt`, `last-day.txt` | the recorded log, oldest first; the last two cut by the Alta's wall= stamps |
| `log/by-day/DATE.txt`, `log/by-boot/...` | one file per local day, and per Alta boot (b= id) |
| `predictor/info.txt`, `live-image.tp` | live `nn info` (every 10 s at most) and an image snapshot (`nn get`, once a minute at most) |
| `incidents` | link to the daemon's saved ring tails |

The log comes from a local copy in `~/Documents/AI_Projects/fpga-recorder/cache` (`ring.txt` = stream bytes from
the ring's tail, `meta.json`). It was seeded once from a full `dump --all`, and since then only new bytes are
fetched: every 120 s, and when a log file is opened (at most every 15 s). A full read takes the daemon ~4 min
and blocks other clients meanwhile, so the folder never does one unless the copy is missing (or `--seed FILE`).
If the ring ever gets shorter than the copy (a `!clear`), the old copy is kept as `ring-before-clear-*.txt`.
### File store on the TF card (firmware v9)

Jordan 2026-12-25: "Both" (the folder, and his own files on the card), "64 GB files", "Like a USB stick".
Firmware v9 (FPGA session) adds a second MBR partition at the top of the card, type 0x0c, made once by
`!cardsplit SPLIT-TF-CARD <blocks>`. The ring shrinks to end below it without moving any data. `!blk r|w|z`
reach only that partition (LBAs relative to it): `r <lba> <n<=8>` gives B framing + CRC-32; `w <lba> <n<=8> <crc32>`
answers GO, takes exactly n*512 raw bytes, then OK, ERR crc or ERR timeout (1 s without a byte); `z <lba> <n>`
zeroes and answers "OK <done>" (it stops after 150 ms; repeat for the rest). `!cardinfo` shows `files=<start>+<count>`.

Alta side:
- **daemon op `blk`** (fpgarec.py): `blk info`; `blk r <lba> <n<=64>`; `blk w <lba> <n<=64>` with n*512 bytes
  after the request line; `blk z <lba> <n<=16384>`. Between firmware commands it lets records out (tick), so
  other clients wait at most ~1.5 s. All-zero 4 KiB pieces go as `!blk z`. A piece that keeps failing goes on as
  single blocks. Raw write data is paced at 48 B + 0.25 ms (the 2026-12-25 bridge test lost nothing from
  32 B + 2 ms down to 60 B + 0 ms). CLI: `fpgarec.py blk info | read LBA COUNT [FILE] | write LBA FILE | zero LBA COUNT`.
- **`~/FPGA/storage.img`** (fpgafs.py): the partition as a disk image, mode 0600. Writes reach the card before
  they return. Reads are cached in a sparse local copy (`cache/store-cache.img` + a page bitmap). The copy is
  emptied whenever the FPGA restarts or fpgafs didn't stop cleanly, and at 4 GiB. Opening it with O_TRUNC or
  O_APPEND, or resizing it, is refused, so `cp file storage.img` can't wipe the store. During a port release,
  store I/O waits up to 60 s, then fails (EIO).
- **`fpgafs.py format`**: FAT32, 64 KiB clusters, label FPGA, hidden sectors = the partition's start. It refuses a
  store that holds anything unless `--force`. Zero-fill makes it take seconds.
- **`fpgafs.py attach [--open]` / `detach`**: `udisksctl loop-setup` + mount (GNOME usually mounts it itself),
  and sync + unmount + loop-delete. The user unit attaches at login (`attach --wait 60 --quiet`) and detaches
  before it stops (TimeoutStopSec 15 min, room for a slow flush). Launcher: "FPGA Storage" in the app grid
  (`~/.local/share/applications/alta-fpga-storage.desktop`), for after an Eject.
- **Needs root step 315** (`user_allow_other` in /etc/fuse.conf). fpgafs then mounts with allow_other.
  Without it, udisksd (root) gets "Permission denied" reading the loop device's status, because the kernel
  has to stat the FUSE backing file. Tested 2026-12-25: loop-setup timed out and BackingFile came up empty.

**Live since 2026-12-25 16:31.** v9 was flashed and the card split by the FPGA session, with Jordan's yes. The
split is p2 = files=120451072+125001728 (64.0 GB) and a ring of 120,449,008 blocks. My full pre-split dump is
~/Documents/AI_Projects/fpga-recorder/backup-before-split-20261225.txt. Root step 315 has been run. The store
was formatted with `fpgafs.py format`, which took 103 s: mkfs.vfat writes the empty part of each FAT one 512-byte
sector at a time, and each sector became its own `blk z` round trip. `fsck.fat -n` is clean: 976,454 clusters of
64 KiB. GNOME shows it as FPGA at /media/jordan/FPGA, 60 GiB free.

Real-card speeds: raw `!blk` (FPGA session's speed window) w 29.8 KB/s, r 73.9 KB/s, z 4.5 MB/s. A 200 KB file
through the kernel vfat mount reached the card in 7.3 s (27.8 KB/s). Checked on the card itself with
`fpgarec.py blk read`, bypassing the local copy: the boot sectors, both FAT starts, the root directory and the
file's bytes were all correct.

Notes:
- udisks marks the loop devices it mounts autoclear, so an unmount (Eject) detaches the loop by itself; after
  that the device no longer counts as set up by the user, and `loop-delete` needs admin rights. `detach`
  checks for that first.
- An FPGA restart empties the local copy (the safety rule). The first mount afterwards reads the 3.8 MB FAT
  from the card when Files asks for free space (~50 s). fsck had loaded those pages, so the first mount was instant.
- Eject the store before a port release: store I/O waits only 60 s.
- Shutdown and reboot: a user unit can't be ordered against system units. On the 2026-12-25 16:58 reboot,
  udisks2, alta-fpga-recorder and ~/Documents stopped (16:58:13-14) before alta-fpgafs.service (16:58:19), so its
  safe eject couldn't flush. The volume came back "not properly unmounted" (empty store, nothing lost; fsck clean
  apart from the dirty bit), and the local copy started empty. **Root step 316** adds a system unit,
  `alta-fpga-store-eject.service`, that is stopped before all of those. It stops alta-fpgafs.service the normal
  way, then unmounts directly as a fallback. Logout without shutdown already worked.

Speeds before the real card: reads ~80 KB/s (USB side), writes ~23 KB/s through the fake's bridge model. Tested 2026-12-25 against fake_fpga (bridge model, byte loss both ways up to 3e-4) and
against the v9 host build (`recorder_host --card`, slow-card shim):
- after 120 random aligned, unaligned and zero-run writes through `storage.img`, the simulated card's
  partition equals a reference copy byte for byte;
- a full 64 MiB read-back matched;
- the cache rules held (kept after a clean stop or SIGTERM, emptied after an FPGA restart or a kill -9);
- format + `fsck.fat -n` passed;
- records went on throughout (inc=0).

## The link (measured by the FPGA session, 2026-12-23)

- The BL616 has no flow control from the Alta to the FPGA. It buffers about 64 bytes and drops the rest of a burst.
- A request/reply exchange takes about 6 ms.
- Long full-duplex streams lose 0.4–3% of bytes at any baud. Short stop-and-wait exchanges were 100% clean from
  115200 to 3 Mbaud; 4 M and above fail.

Hence protocol v2: lines go out in paced 32-byte chunks; every line carries a CRC; the FPGA answers every line;
the ring is read in blocks with a CRC-32 each.

## Protocol v2 (agreed with the FPGA session)

- Every line, in both directions, ends with ` *XXXX`: CRC-16/CCITT-FALSE over the bytes before ` *` (poly 0x1021,
  init 0xFFFF, no reflection, no xorout; `123456789` → `29B1`), 4 uppercase hex digits.
- The Alta writes at most 32 bytes at a time. After each chunk it calls tcdrain(), then waits `32*10/baud + 2 ms`.
- 1,000,000 baud 8N1, and `!read` blocks up to 4096 bytes. The FPGA session chose these after measuring FPGA→Alta bursts on 2026-12-23. The BL616 buffers about 7.5 KB towards the Alta and drains it to USB at 86–90 KiB/s, so at 1 Mbaud bursts up to 16 KiB came back clean; at 115200 even 64 KiB did. The firmware's LiteX UART gets a 128-byte RX FIFO.
- The FPGA answers every line and never sends anything unasked.

| Alta → FPGA | Reply |
|---|---|
| `R <payload>` (printable, ≤ 200 bytes) | `OK`. On a bad CRC: `ERR crc`, and the raw line (≤ 200 bytes) is stored as `X` |
| `!status` | `S t=<hex> hz=<dec> recs=<n> head=<hex> tail=<hex> size=<dec> inc=<n> last_inc=<hex> boots=<n> bad=<n>` |
| `!time` | `T <hex>` |
| `!mark <text>` | `OK` |
| `!clear` | `OK` (tail jumps to head; ring offsets are never reused) |
| `!gap <s>` | `OK` |
| `!read <start hex> <len dec>` | `B <start hex> <n> *XXXX\n`, then n raw ring bytes, then `C <crc32 hex> *XXXX\n` (n ≤ len); `ERR range` if start < tail or start > head |
| a bad command | `ERR <reason>` |

- `head` counts every ring byte ever written (64-bit; `!read` takes up to 16 hex digits). `tail` = max(clear point, head − size).
- Ring entries are `<counter hex> <type> <text>\n`: R = record, M = mark, I = incident (`gap <s>` / `resume <s>`),
  X = a line that failed its CRC.
- Gap detector (firmware rule since 2026-12-23):
  - Every received line, good CRC or bad, refreshes the timer, and first stores `I resume <s>` if a gap is open.
  - Only a line starting with `R` arms the detector. It is disarmed after a firmware start until the first R line.
  - `!mark stop` / `!mark stop <text>` disarms it (`!mark stopper` does not).
  - No gap is counted while a reply is being sent.

  So `I gap` means only "records stopped without a stop mark". One-off commands and clean stops leave no gap.

How the Alta retries:
- Records: 3 tries, then give up; the next record comes a second later.
- Commands: at least 3 tries, and keep retrying for up to 5 s.
- Block reads: a failed block halves the block size (4096 → 32); 8 good blocks in a row double it again. The read
  gives up only after 20 s without progress.
- After a failed exchange, the Alta flushes input for 20–50 ms before retrying.
- Lines with no ` *XXXX` seal at all are skipped as non-protocol text: the LiteX BIOS banner and memtest the FPGA
  prints for ~3 s after each power-up, now that it boots from flash. A seal with a wrong CRC still means a garbled
  reply and a retry.
- Boot-status lines in that skipped or flushed text go to the journal as `FPGA boot text: ...`, at most 20 a
  minute: lines with flashboot, serialboot, Booting, BIOS, Liftoff, Executing, error or fail. Lines that start like
  a protocol reply (`I `, `R `, `M `, `W `, `X `, `OK`, `ERR`) or carry a seal are never logged this way. This is
  for the FPGA session's slim BIOS, which prints `flashboot cycles: crc <n>, copy <n>` at each flash boot (2026-12-25;
  live after the next daemon restart). Read it with `journalctl -u alta-fpga-recorder | grep "boot text"`.
- The running daemon logs when the FPGA restarted under it (`boots` changed), and whether the ring was kept.
  Tested with `fake_fpga.py` SIGUSR2: one record was lost during the 3 s boot, the BIOS lines were skipped, and
  no false incident was recorded.

## Testing without the FPGA

`fake_fpga.py` implements v2 on a pty. It is also the reference for the firmware.

    python3 fake_fpga.py --link /tmp/x/fake --gap 3 --baud 115200 [--loss 0.003] &   # SIGUSR1 = FPGA power loss
    python3 fpgarec.py --port /tmp/x/fake --sock /tmp/x/rec.sock daemon --period 0.5

`--baud` emulates the BL616's 64-byte buffer: bytes beyond it are dropped. `--loss` drops random bytes in the
FPGA's replies. `--hz 60000000` matches the board's recorder SoC (it runs at 60 MHz: the 100 MHz build closed
timing at only 79.6 MHz on arm64). `--head-start 0xfffff800` tests the 64-bit ring offsets across 2^32.

Tested 2026-12-23:

| Test | Result |
|---|---|
| Three simulated boots: killed with -9, then a 3 s gap; next boot; clean stop | `incident` tail saved, then `clean`, nothing saved |
| BL616 emulation at 115200 | no overflow from paced writes. Once, under CPU load (load 6.8), the fake read three chunks at once; that is an emulator artifact, and the daemon recovered with one resend |
| 0% reply loss | 31.6 KB dump in 0.6 s, no missing records |
| 0.3% reply loss | complete dump, 10 duplicate records, 0 missing |
| 1% reply loss | complete dump, 0 missing; 44 s for 24 KB, 629 resends |
| 1 Mbaud, 4096-byte blocks (new defaults) | 108 KB dump in 1.5 s (71 KiB/s), 0 missing. 6 emulated overflows under load (same artifact as above); each became `ERR crc` + a resend, so 6 duplicates and 6 X entries |

| 64-bit offsets (head 0xfffff800 → 0x1000028fa) at hz=60000000 | 118 records across 2^32, 0 missing, timestamps right |
| Line boundaries: fresh ring at a big offset / `--bytes 1000` / wrapped 4 KiB ring | `M boot` kept / starts on a whole line / partial first line dropped; every line parses |
| Firmware incident handling, 2026-12-23. Run against fake_fpga.py AND the FPGA session's firmware compiled for the PC (`FPGAs/recorder/host/recorder_host`) | restart after 12 s away: 1 file; 12 s SIGSTOP freeze: +1 file; quick restart: +0. The ring entries are the same on both stand-ins |

The FPGA session's `tools/difftest.py` found the firmware and `fake_fpga.py` give the same replies to 31 test lines.
Firmware differences:
- size=6221824: the ring sits above the 2 MiB that the LiteX BIOS memtest overwrites.
- The ring survives a SoC reset without power loss; the firmware then logs `M fpga firmware start boots=<n>`.
- Extra commands `!reboot` and `!info`.

## On the real board (2026-12-23)

Firmware "recorder v3": 1 Mbaud, hz=60000000, SRAM-loaded (not in flash), tf=absent (SDRAM ring only).
The FPGA session's own hwtest: 200 records at 19.7 ms each; full ring read at 73.6 KiB/s; 0 failures.

| Case | Result |
|---|---|
| A: daemon killed with -9, back after 13 s | 1 file (`restart-<boot>-incident`) |
| B: daemon frozen (SIGSTOP) for 13 s | +1 file (`boot-<boot>-incident4`) |
| C: quick restart | +0 |
| D: clean stop, back after 13 s | +0 (verdict `clean`) |
| Full ring dump (3.6 KB) | 0.23 s, 0 resends |

The previous-session check ignores the `I gap` the FPGA logs 10 s after a clean `M stop`. Without that, every
normal reboot would count as an incident. When the session's `M boot` lies outside the 256 KiB tail (a session
longer than ~40 min), it identifies the boot from the `b=` field of the R records. Nine ring cases checked.

TF-card ring (since 2026-12-23 evening): the Tang Nano's 128 GB card (formatted by the FPGA session, empty
before, Jordan confirmed) now holds the ring, one entry per 512-byte block, written before the OK.
- The ring, its counts and `boots` survive FPGA power loss. The counter carries on from the last stamp; powered-off
  time isn't counted.
- `size=109961929728` is an upper bound, so the wrapped-ring case (tail == head − size) never happens.
- A record round trip takes 20.8 ms (19.7 ms without the card).
- Alta-side smoke test with the card: daemon start, mark, `dump --pretty` (0.2 s), clean stop. All fine, 0 resends,
  `tf=ok`.

Flash (Jordan approved it in the FPGA session, 2026-12-23):
- The recorder firmware is in SPI flash at 0x200000.
- The flash-boot bitstream is in SRAM; writing it to flash is pending, after a 60 MHz seed passes.
- Stay off the port while it writes, because an openFPGALoader run garbles the BL616 UART until the port is
  reopened. The daemon recovers by itself: after 5 failed records it reopens the port.

Flash write done (2026-12-24, FPGA session, Jordan OK'd seed 5 at 59.98 MHz): bitstream at offset 0, firmware
at 0x200000, both verified; a JTAG reset booted the recorder from flash (v3, tf=ok, boots=6, ring kept).

`release` on the real board (2026-12-24): daemon running, `release 15` (longer than the 10 s gap threshold),
`--direct status` worked during the pause, the daemon reopened the port on its own after 15 s; `inc` stayed 0,
no file saved, 0 resends. The ring shows `M stop release 15s`, `M reconnect`, `M stop`. With the fake: the same
with `resume`, and 16 previous-session cases (7 new ones with release pauses) all right.

At boot: root step 312 (`~/alta-npu/root-steps/312-fpga-recorder-at-boot.sh`) installs
`system/fpga-recorder/alta-fpga-recorder.service`: the daemon as jordan from boot to shutdown. Jordan ran it
2026-12-24 01:23; first start: "previous boot 66388655: clean (read 37524 bytes in 0.5 s, 0 resends)".

Alta power-off, 2026-12-24 (seen in the ring and the journals): the Alta was off from ~00:28 to 01:03. The Tang lost
power with it and came back ~26 s before the Alta's kernel started, from flash by itself, ring kept. It boots twice
~1 s apart on power-up (`boots` goes up by 2: harmless, the daemon only checks that it changed). The FPGA counter
doesn't run while unpowered, so FPGA time across a power-off is not wall time.

Reboot with the service running (2026-12-24 morning, Alta off ~15 min): passed. The old daemon wrote `M stop` at
shutdown; the new one started at 16.6 s, found the recorder at 19.7 s and judged "previous boot 263111d3: clean"
(262031 bytes in 3.7 s, 2 resends). The Tang again lost power with the Alta and booted twice (boots 9, 10). This
time the BL616 enumerated late (17.1 s vs 4.4-4.8 s for the other devices on the hub) and the second FPGA start lines
up ~0.7 s before that, which fits "the BL616's firmware start pulses the FPGA's reconfigure". Opening the port does
not reset the FPGA (no firmware-start entry across any release/resume or daemon restart). Open question for the FPGA
session: can that second reset land mid-write of the TF card's header?

`bad=1` in `!status` is the FPGA session's own bad-CRC test line (`X R hwtest bad *0000`); the count lives with the
ring. The daemon costs 0.42% of one core (51.7 s CPU over 12,294 s).
