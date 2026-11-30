"""Tests for sram_status (the AXI SRAM monitor) against fake /sys, /proc and /dev trees (no module, no NPU, no root).

    /usr/bin/python3 -m unittest discover -s tests      (from the npu-status folder)
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sram_status as s  # noqa: E402

MP = "/sys/module/alta_sram/parameters"


def write(root, path, data, mode="w"):
    full = os.path.join(root, path.lstrip("/"))
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, mode) as f:
        f.write(data)
    return full


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        s.ROOT = self.root
        s._teflon_cache.clear()
        write(self.root, "/sys/module/etnaviv/parameters/axi_sram", "Y\n")
        write(self.root, "/proc/interrupts", "           CPU0\n 27:   100    GICv2 179 Level     ff100000.npu\n")
        os.makedirs(os.path.join(self.root, "dev/dri/by-path"))
        os.symlink("../renderD129", os.path.join(self.root, "dev/dri/by-path/platform-etnaviv-render"))

    def tearDown(self):
        s.ROOT = "/"
        self.tmp.cleanup()

    def module(self, **params):
        p = dict(npu_kib=512, npu_reserved_kib=0, npu_reservations=0, npu_claims=0, pool_used_kib=0, pool_allocs=0,
                 proc_max_kib=0, allow_cached="N")
        p.update(params)
        for k, v in p.items():
            write(self.root, f"{MP}/{k}", f"{v}\n")

    def clients(self, *lines):
        write(self.root, s.CLIENTS, "# npu_floor_kib=512 npu_reserved_kib=0 pool_used_kib=0 pool_free_kib=0 "
              "proc_max_kib=0\n# kind pid comm offset_kib size_kib flags\n" + "".join(l + "\n" for l in lines))

    def proc(self, pid, comm, cmd, env="", lib="", npu=False):
        write(self.root, f"/proc/{pid}/comm", comm + "\n")
        write(self.root, f"/proc/{pid}/cmdline", "\0".join(cmd) + "\0")
        write(self.root, f"/proc/{pid}/environ", env)
        write(self.root, f"/proc/{pid}/maps", f"ffff0000-ffff1000 r-xp 00000000 b3:02 1 {lib}\n" if lib else "")
        os.makedirs(os.path.join(self.root, f"proc/{pid}/fd"), exist_ok=True)
        if npu:
            os.symlink("/dev/dri/renderD129", os.path.join(self.root, f"proc/{pid}/fd/5"))

    def lib(self, name, marker):
        return write(self.root, f"/libs/{name}", b"xx" + marker + b"yy", "wb").replace(self.root, "")


class TestParsing(Base):
    def test_clients_with_spaces_in_comm(self):
        h, cl = s.parse_clients("# npu_floor_kib=512 npu_reserved_kib=916 pool_used_kib=8 pool_free_kib=0 "
                                "proc_max_kib=0\n# kind ...\nnpu 10 python 0 916 reserve\npool 11 my prog 1016 8 wc\n")
        self.assertEqual(h["npu_reserved_kib"], 916)
        self.assertEqual([(c.kind, c.pid, c.comm, c.offset_kib, c.size_kib, c.flags) for c in cl],
                         [("npu", 10, "python", 0, 916, "reserve"), ("pool", 11, "my prog", 1016, 8, "wc")])

    def test_render_node_by_path(self):
        self.assertEqual(s.npu_render_node(), "/dev/dri/renderD129")


class TestSnapshot(Base):
    def test_not_loaded(self):
        snap = s.take_snapshot()
        self.assertEqual(snap.module, "")
        self.assertEqual(snap.npu_side_kib, 1024)
        self.assertEqual(s.icon_name(snap), "sram-off")
        self.assertIn("not loaded", s.report(snap))

    def test_v4_split_map_and_processes(self):
        self.module(npu_reserved_kib=916, npu_reservations=1, pool_used_kib=72, pool_allocs=2)
        self.clients("npu 4242 python 0 916 reserve", "pool 5151 vk_sram_bench 960 64 wc",
                     "pool 6161 altasram_guard 952 8 wc")
        auto = self.lib("libteflon.so.63d07d5a-columns-auto", b"automatic split")
        self.proc(4242, "python", ["python3", "-I", "/x/worker.py"], "ETNA_ML_AXI_SRAM=all\0", auto, npu=True)
        self.proc(5151, "vk_sram_bench", ["vk_sram_bench"])
        self.proc(6161, "altasram_guard", ["altasram_guard"])
        snap = s.take_snapshot()
        self.assertEqual((snap.module, snap.npu_side_kib, snap.pool_used_kib, snap.free_kib), ("v4", 916, 72, 36))
        self.assertEqual(snap.warnings, [])
        owners = s.granule_map(snap)
        self.assertEqual(owners[0][0], "npu")
        self.assertEqual(owners[228][0], "npu")          # 912 KiB
        self.assertIsNone(owners[229])                   # 916 KiB: free up to 952
        self.assertEqual(owners[238][1].comm, "altasram_guard")
        self.assertEqual(owners[255][1].comm, "vk_sram_bench")
        self.assertEqual([p.teflon_kind for p in snap.npu_procs], ["auto"])
        self.assertEqual(snap.npu_procs[0].name, "python worker.py")
        self.assertEqual(s.icon_name(snap), "sram-7-1")
        bar, legend = s.text_bar(snap)
        self.assertEqual(len(bar), 64)
        self.assertTrue(bar.startswith("N" * 57))

    def test_warns_about_split_ignoring_teflon(self):
        self.module(pool_used_kib=64, pool_allocs=1)
        self.clients("pool 5151 vk_sram_bench 960 64 wc")
        old = self.lib("libteflon.so.1593e603-sram-fixes2", b"AXI SRAM: placed")
        self.proc(7373, "python3", ["python3", "classify.py"], "ETNA_ML_AXI_SRAM=all\0", old, npu=True)
        self.proc(5151, "vk_sram_bench", ["vk_sram_bench"])
        snap = s.take_snapshot()
        self.assertEqual(len(snap.warnings), 1)
        self.assertIn("ignores the split", snap.warnings[0])
        self.assertIn("now in use", snap.warnings[0])
        self.assertTrue(s.icon_name(snap).startswith("sram-alert-"))

    def test_claim_build_off_is_quiet(self):
        self.module()
        self.clients()
        claim = self.lib("libteflon.so.65725718-claim", b"alta_sram loaded")
        self.proc(8000, "python3", ["python3", "demo.py"], "", claim, npu=True)
        snap = s.take_snapshot()
        self.assertEqual(snap.npu_procs[0].teflon_kind, "claim")
        self.assertFalse(snap.npu_procs[0].axi_on)
        self.assertEqual(snap.warnings, [])

    def test_exited_holder_is_reported(self):
        self.module(pool_used_kib=8, pool_allocs=1)
        self.clients("pool 999999 gone 1016 8 wc")
        snap = s.take_snapshot()
        self.assertFalse(snap.clients[0].alive)
        self.assertIn("has exited", snap.warnings[0])


class TestEvents(Base):
    def test_events_and_history(self):
        self.module()
        self.clients()
        mon = s.Monitor()
        mon.tick()
        self.module(npu_reserved_kib=980, npu_reservations=1)
        self.clients("npu 4242 python 0 980 reserve")
        mon.tick()
        self.module(npu_reserved_kib=0, pool_used_kib=44, pool_allocs=1)
        self.clients("pool 5151 bench 980 44 wc")
        mon.tick()
        texts = [t for _, t in mon.events]
        self.assertTrue(any("reserved 980 KiB for the NPU" in t for t in texts), texts)
        self.assertTrue(any("dropped its NPU reservation of 980 KiB" in t for t in texts), texts)
        self.assertTrue(any("allocated 44 KiB (wc) at +980 KiB" in t for t in texts), texts)
        self.assertEqual([h[1] for h in mon.history], [0, 980, 0])
        self.assertEqual([h[2] for h in mon.history], [0, 0, 44])


if __name__ == "__main__":
    unittest.main()
