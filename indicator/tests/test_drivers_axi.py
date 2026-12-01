"""Tests for the Vulkan/OpenGL driver rows of gpu_status and the AXI SRAM rows of npu_status, against fake /proc and
/usr trees (no GPU, no NPU, no root).

    /usr/bin/python3 -m unittest discover -s tests      (from the npu-status folder)
"""

import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gpu_status as g  # noqa: E402
import npu_status as n  # noqa: E402

DEMO = os.path.expanduser("~/Documents/AI_Projects/npu-demo/classify.py")


def write(root, path, data, mode="w"):
    full = os.path.join(root, path.lstrip("/"))
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, mode) as f:
        f.write(data)
    return full


class FakeRoot(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.old_root = n.ROOT
        n.ROOT = self.root
        g._versions.clear()

    def tearDown(self):
        n.ROOT = self.old_root
        self.tmp.cleanup()


class MesaVersions(FakeRoot):
    def test_versions_from_library_files(self):
        dev = write(self.root, "/a/libvulkan_panfrost.so", b"\0\1junk Mesa 27.0.0-devel (git-8a9009e048)\0more", "wb")
        ubu = write(self.root, "/b/libvulkan_panfrost.so", b"xx\0Mesa 25.2.8-0ubuntu0.24.04.5\0", "wb")
        none = write(self.root, "/c/libvulkan_panfrost.so", b"nothing here", "wb")
        self.assertEqual(g.mesa_version(dev), "27.0.0-devel (git-8a9009e048)")
        self.assertEqual(g.mesa_version(ubu), "25.2.8-0ubuntu0.24.04.5")
        self.assertIsNone(g.mesa_version(none))
        self.assertIsNone(g.mesa_version(os.path.join(self.root, "missing.so")))
        self.assertEqual(g.short_version("27.0.0-devel (git-8a9009e048)"), "Mesa 27.0.0-devel")
        self.assertEqual(g.short_version("25.2.8-0ubuntu0.24.04.5"), "Mesa 25.2.8")
        self.assertEqual(g.short_version(None), "Mesa ?")


class VulkanDrivers(FakeRoot):
    def make_libs(self):
        write(self.root, "/usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so", b"Mesa 27.0.0-devel (git-8a9009e048)\0", "wb")
        write(self.root, "/usr/lib/aarch64-linux-gnu/libvulkan_panfrost.so", b"Mesa 25.2.8-0ubuntu0.24.04.5\0", "wb")

    def test_root_step_260_layout(self):
        """Mesa main in /usr/local is the default, Ubuntu's ICD diverted, gate variable set at login."""
        self.make_libs()
        write(self.root, "/usr/local/share/vulkan/icd.d/panfrost_icd.aarch64.json",
              '{"ICD": {"library_path": "/usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so"}}')
        write(self.root, "/usr/share/vulkan/icd.d/panfrost_icd.json.ubuntu-25.2.8", '{"ICD": {"library_path": "libvulkan_panfrost.so"}}')
        write(self.root, "/usr/share/vulkan/icd.d/lvp_icd.json", '{"ICD": {"library_path": "libvulkan_lvp.so"}}')
        write(self.root, "/etc/environment.d/90-alta-panvk.conf", "# comment\nPAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1\nGSK_RENDERER=ngl\n")
        icds = g.panfrost_icds()
        self.assertEqual([(i.active, i.version) for i in icds],
                         [(True, "27.0.0-devel (git-8a9009e048)"), (False, "25.2.8-0ubuntu0.24.04.5")])
        self.assertTrue(g.gate_at_login())
        self.assertEqual(g.vulkan_row(icds, True),
                         "panvk Mesa 27.0.0-devel (/usr/local) · Mesa 25.2.8 set aside · gate variable set at login")

    def test_bare_name_prefers_usr_local(self):
        """The trap check.sh fell into: an active /usr/share ICD with a bare library name loads the /usr/local copy."""
        self.make_libs()
        write(self.root, "/usr/share/vulkan/icd.d/panfrost_icd.json", '{"ICD": {"library_path": "libvulkan_panfrost.so"}}')
        (icd,) = g.panfrost_icds()
        self.assertEqual(icd.lib, "/usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so")

    def test_two_drivers_and_no_gate(self):
        self.make_libs()
        write(self.root, "/usr/local/share/vulkan/icd.d/panfrost_icd.aarch64.json",
              '{"ICD": {"library_path": "/usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so"}}')
        write(self.root, "/usr/share/vulkan/icd.d/panfrost_icd.json",
              '{"ICD": {"library_path": "/usr/lib/aarch64-linux-gnu/libvulkan_panfrost.so"}}')
        write(self.root, "/etc/environment", "PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=0\n")
        row = g.vulkan_row(g.panfrost_icds(), g.gate_at_login())
        self.assertIn("panvk Mesa 27.0.0-devel (/usr/local) + panvk Mesa 25.2.8 (/usr)", row)
        self.assertIn("programs see the Mali twice", row)
        self.assertIn("not set at login", row)

    def test_nothing_installed(self):
        self.assertIn("llvmpipe", g.vulkan_row(g.panfrost_icds(), False))


class ProgramApis(FakeRoot):
    def test_api_from_maps(self):
        write(self.root, "/usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so", b"Mesa 27.0.0-devel (git-8a9009e048)\0", "wb")
        maps = ("aaaa-bbbb r-xp 00000000 b3:02 1234 /usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so\n"
                "aaaa-bbbb r--p 00000000 b3:02 1234 /usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so\n"
                "cccc-dddd r-xp 00000000 b3:02 99 /usr/lib/aarch64-linux-gnu/libgallium-25.2.8-0ubuntu0.24.04.5.so\n"
                "eeee-ffff rw-p 00000000 00:00 0 [heap]\n")
        write(self.root, "/proc/42/maps", maps)
        self.assertEqual(g.graphics_api(42), "Vulkan (Mesa 27.0.0-devel) + OpenGL (Mesa 25.2.8)")
        write(self.root, "/proc/43/maps",
              "1-2 r-xp 0 0:0 0 /snap/snapd-desktop-integration/396/gpu-2404/usr/lib/aarch64-linux-gnu/libgallium-25.2.8-0ubuntu0.24.04.2.so\n"
              "1-2 r-xp 0 0:0 0 /home/u/snap/steam/common/x86_rootfs/usr/lib/x86_64-linux-gnu/libvulkan_panfrost.so\n")
        self.assertEqual(g.graphics_api(43), "Vulkan (x86 Mesa ?, FEX) + OpenGL (snap Mesa 25.2.8)")
        self.assertEqual(g.graphics_api(44), "")  # gone


class AxiSetting(FakeRoot):
    def test_axi_tensors_matches_mesa(self):
        """etnaviv_ml.c: !env ? 0 : (!strcmp(env, "all") ? UINT_MAX : atoi(env))."""
        for value, want in [(None, 0), ("", 0), ("0", 0), ("yes", 0), ("-3", 0), ("all", math.inf), ("3", 3), (" 5x", 5)]:
            self.assertEqual(n.axi_tensors(value), want, value)

    def proc(self, pid, args, script=None, script_text=""):
        base = os.path.join(self.root, "proc", str(pid))
        os.makedirs(base, exist_ok=True)
        write(self.root, f"/proc/{pid}/cmdline", "\0".join(args) + "\0")
        if script:
            work = os.path.join(self.root, "work")
            write(self.root, f"/work/{script}", script_text)
            os.symlink(work, os.path.join(base, "cwd"))
        return base

    def test_script_defaults(self):
        text = 'import os\nos.environ.setdefault("ETNA_ML_AXI_SRAM", "all")\n'
        base = self.proc(1, ["/usr/bin/python3", "-u", "classify.py", "model.tflite"], "classify.py", text)
        self.assertEqual(n.axi_in_effect(base, None), ("all", "set by classify.py"))
        self.assertEqual(n.axi_in_effect(base, "0"), ("0", "started with"))  # setdefault keeps what it was given

    def test_script_forces(self):
        base = self.proc(2, ["python3", "run.py"], "run.py", "os.environ['ETNA_ML_AXI_SRAM'] = '2'\n")
        self.assertEqual(n.axi_in_effect(base, "all"), ("2", "set by run.py"))

    def test_not_python(self):
        base = self.proc(3, ["./jb_prefill", "--npu"])
        self.assertEqual(n.axi_in_effect(base, None), (None, ""))
        self.assertEqual(n.axi_in_effect(base, "all"), ("all", "started with"))

    @unittest.skipUnless(os.path.exists(DEMO), "demo not found")
    def test_real_demo(self):
        base = self.proc(4, ["/usr/bin/python3", DEMO])
        self.assertEqual(n.axi_in_effect(base, None), ("all", "set by classify.py"))

    def test_teflon_without_axi_code(self):
        with_code = write(self.root, "/m1/libteflon.so", b"..ETNA_ML_AXI_SRAM..", "wb")
        without = write(self.root, "/m2/libteflon.so", b"..ETNA_ML_SHADER..", "wb")
        self.assertTrue(n.has_axi_code(with_code))
        self.assertFalse(n.has_axi_code(without))
        self.assertIsNone(n.has_axi_code(os.path.join(self.root, "nope.so")))


class MemoryRow(unittest.TestCase):
    def client(self, axi, teflon_axi=True, src="started with", pid=7):
        return n.Client(pid=pid, name="python3", cmd="python3 classify.py", mapped=0, axi=axi, axi_from=src if axi else "",
                        teflon="mesa-strips", teflon_axi=teflon_axi)

    def row(self, clients, switch=True):
        return n.memory_row(n.Status("idle", clients=clients, axi_switch=switch))

    def test_rows(self):
        self.assertIn("no NPU program running", self.row([]))
        self.assertIn("none of the 1 NPU program uses it", self.row([self.client("0")]))  # was "asked for by 1 program"
        self.assertIn("none of the 2 NPU programs use it", self.row([self.client(None), self.client(None, pid=8)]))
        self.assertIn("used by python3 classify.py (pid 7)", self.row([self.client("all", src="set by classify.py")]))
        self.assertIn("none of the 1", self.row([self.client("all", teflon_axi=False)]))
        self.assertIn("driver switch off · 1 program asking get none", self.row([self.client("all")], switch=False))
        self.assertIn("can't use it", self.row([], switch=None))

    def test_labels(self):
        self.assertEqual(n.axi_label(self.client("all", src="set by classify.py")), "AXI SRAM all tensors (set by classify.py: all)")
        self.assertEqual(n.axi_label(self.client("0")), "AXI SRAM off (started with: 0)")
        self.assertEqual(n.axi_label(self.client("3")), "AXI SRAM up to 3 tensors (started with: 3)")
        self.assertIn("ignored, mesa-strips has no AXI code", n.axi_label(self.client("all", teflon_axi=False)))
        self.assertEqual(n.axi_label(self.client(None)), "")


if __name__ == "__main__":
    unittest.main()
