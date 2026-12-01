"""The tray shows why runs/STOP was set (not every latch is an NPU hang)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import npu_status as n  # noqa: E402


class StopReason(unittest.TestCase):
    def test_root_step_line(self):
        line = ("2026-12-01T12:45:23-05:00 /home/jordan/alta-npu/runs/20261201-124521-SOC-DMA "
                "(SoC DMA bench, stage peek: kernel messages)\n")
        self.assertEqual(n.stop_reason(line),
                         "SoC DMA bench, stage peek: kernel messages · run 20261201-124521-SOC-DMA, 12:45")

    def test_npu_run_line(self):
        line = "2026-11-20T09:01:02-05:00 /home/jordan/alta-npu/runs/20261120-090100-T3/ (deadline)\nmore"
        self.assertEqual(n.stop_reason(line), "deadline · run 20261120-090100-T3, 09:01")

    def test_unknown_and_empty(self):
        self.assertEqual(n.stop_reason("set by hand"), "set by hand")
        self.assertEqual(n.stop_reason(""), "")
        self.assertEqual(n.stop_reason(None), "")

    def test_alert_and_popup_name_the_reason(self):
        st = n.Status("idle", stopped=True, stop_reason="deadline · run R1, 12:45")
        (label, text), = n.alert_rows(st)
        self.assertIn("deadline · run R1", text)
        self.assertNotIn("since a hang", text)
        sent = []
        n.HangWatch(notify=lambda *a, **k: sent.append(a)).check(st)
        self.assertIn("deadline · run R1", sent[0][1])

    def test_empty_latch_still_alerts(self):
        st = n.Status("idle", stopped=True)
        self.assertIn("no reason given", n.alert_rows(st)[0][1])


if __name__ == "__main__":
    unittest.main()
