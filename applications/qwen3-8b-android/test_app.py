"""Offline checks. No USB connection, model download or third-party packages."""

import copy
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock

from pack import ROOT, SPEC, verify
from report import compare, measure, save, STATE_BYTES
from run import Phone, Failure


class Checks(unittest.TestCase):
    def setUp(self):
        self.ref = json.loads((ROOT / "data/emulator.json").read_text())
        self.a, self.b = self.ref["plain"], self.ref["trim"]

    def test_bundle(self):
        verify(ROOT / "data/plan.bin", SPEC["files"]["plan.bin"]["sha256"])
        for name, checksum in SPEC["arm64"].items():
            path = ROOT / "bin" / name
            verify(path, checksum)
            header = path.read_bytes()[:20]
            self.assertEqual(header[:6], b"\x7fELF\x02\x01")
            self.assertEqual(int.from_bytes(header[18:20], "little"), 183)
        self.assertEqual(STATE_BYTES, 261882124)

    def test_reference(self):
        observed = compare(self.a, self.b)
        self.assertTrue(observed["matched"])
        self.assertEqual(observed, self.ref["strict_comparison"])
        self.assertAlmostEqual(observed["speedup"], 1.443, 3)

    def test_first_step_mismatch(self):
        self.b["steps"][0]["state_sha256"] = "0" * 64
        self.assertFalse(compare(self.a, self.b)["matched"])

    def test_second_loss_mismatch(self):
        self.b["steps"][1]["losses"][7] += 1e-10
        self.assertFalse(compare(self.a, self.b)["matched"])

    def test_unavailable_counters_and_stale_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "usage.csv").write_text("pss_kib,hwm_kib\n0,90\n0,100\n")
            states = []
            for step in self.b["steps"]:
                states.append(step["state_sha256"])
                z = copy.deepcopy(step)
                z.update(physical=-1, direct=step["requested_bytes"])
                save(d / f"step{step['step']}.json", z)
            report = measure(d, states)
            self.assertIsNone(report["peak_pss_gib"])
            self.assertIsNone(report["read_gib"])
            self.assertAlmostEqual(report["vmhwm_gib"], 100 / 2**20)
            with self.assertRaises(ValueError):
                measure(d, states[:1] * 2)
            z["philox"] = 0
            save(d / "step1.json", z)
            with self.assertRaises(ValueError):
                measure(d, states)

    def test_reject_unsupported_targets(self):
        phone = Phone("unused")
        for model, qemu, page in (
            ("Pixel 8 Pro", "0", "4096"),
            ("Pixel 8", "1", "4096"),
            ("Pixel 8", "0", "16384"),
        ):
            phone.sh = Mock(side_effect=[model, "shiba", "arm64-v8a", "34", qemu, "build", page])
            with self.assertRaises(Failure):
                phone.info()

    def test_reject_unowned_directory(self):
        phone = Phone("unused")
        phone.sh = Mock(side_effect=["yes", "another application"])
        with self.assertRaises(Failure):
            phone.cleanup()
        self.assertEqual(phone.sh.call_count, 2)


if __name__ == "__main__":
    unittest.main()
