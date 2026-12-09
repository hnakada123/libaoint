# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/fetch_basis.py."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import fetch_basis

HAS_BSE = importlib.util.find_spec("basis_set_exchange") is not None


class BasisFilenameTest(unittest.TestCase):
    def test_valid_names(self) -> None:
        self.assertEqual(fetch_basis.basis_filename("cc-pVDZ"), "cc-pvdz.g94")
        self.assertEqual(fetch_basis.basis_filename("6-31G*"), "6-31gs.g94")
        self.assertEqual(fetch_basis.basis_filename("6-31G**"), "6-31gss.g94")
        self.assertEqual(fetch_basis.basis_filename("6-31+G*"), "6-31+gs.g94")
        self.assertEqual(fetch_basis.basis_filename("6-31G(d,p)"), "6-31g(d,p).g94")
        self.assertEqual(fetch_basis.basis_filename("def2-SV(P)"), "def2-sv(p).g94")
        self.assertEqual(fetch_basis.basis_filename("foo/bar"), "fooIbar.g94")

    def test_invalid_names(self) -> None:
        for bad in ["", "   ", ".", "..", "../cc-pvdz", "/etc/passwd", "a\\b", "a:b", "bad name"]:
            with self.subTest(name=bad):
                with self.assertRaises(ValueError):
                    fetch_basis.basis_filename(bad)

    def test_presets_have_valid_unique_filenames(self) -> None:
        for preset_name, bases in fetch_basis.PRESETS.items():
            with self.subTest(preset=preset_name):
                self.assertTrue(bases)
                filenames = [fetch_basis.basis_filename(b) for b in bases]
                self.assertEqual(len(filenames), len(set(filenames)))


class ElementSelectionTest(unittest.TestCase):
    def test_partition_and_default_selection_skips_ecp(self) -> None:
        payload = {
            "elements": {
                "1": {"electron_shells": [{}]},
                "8": {"electron_shells": [{}]},
                "37": {"electron_shells": [{}], "ecp_potentials": [{}]},
            }
        }
        selected, skipped = fetch_basis.select_elements("def2-svp", payload, None)
        self.assertEqual(selected, [1, 8])
        self.assertEqual(skipped, [37])

    def test_pure_ecp_basis_raises(self) -> None:
        payload = {
            "elements": {
                "37": {"electron_shells": [{}], "ecp_potentials": [{}]},
            }
        }
        with self.assertRaisesRegex(ValueError, "no all-electron elements"):
            fetch_basis.select_elements("ecp-only", payload, None)

    def test_explicit_elements_rejects_ecp_and_missing(self) -> None:
        payload = {
            "elements": {
                "1": {"electron_shells": [{}]},
                "8": {"electron_shells": [{}]},
                "37": {"electron_shells": [{}], "ecp_potentials": [{}]},
            }
        }
        selected, skipped = fetch_basis.select_elements("def2-svp", payload, [8, 1, 8])
        self.assertEqual(selected, [1, 8])
        self.assertEqual(skipped, [])

        with self.assertRaisesRegex(ValueError, "ECP"):
            fetch_basis.select_elements("def2-svp", payload, [1, 37])

        with self.assertRaisesRegex(ValueError, "not defined"):
            fetch_basis.select_elements("def2-svp", payload, [1, 10])

    def test_format_z_summary(self) -> None:
        self.assertEqual(fetch_basis.format_z_summary([8, 1]), "Z=1, Z=8")
        self.assertEqual(
            fetch_basis.format_z_summary([1, 2, 3, 4, 5], lambda z: {1: "H", 5: "B"}[z]),
            "H..B",
        )


class CliTest(unittest.TestCase):
    def test_list_presets(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fetch_basis.main(["--list-presets"])
        self.assertEqual(rc, 0)
        self.assertIn("minimal:", buf.getvalue())
        self.assertIn("standard:", buf.getvalue())

    def test_invalid_name_returns_2(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = fetch_basis.main(["../evil"])
        self.assertEqual(rc, 2)
        self.assertIn("invalid basis set name", err.getvalue())

    def test_missing_args_raises_system_exit(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                fetch_basis.main([])
        self.assertEqual(ctx.exception.code, 2)


@unittest.skipUnless(HAS_BSE, "basis_set_exchange not installed")
class LiveBseFetchTest(unittest.TestCase):
    def test_fetch_selected_elements_and_star_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = fetch_basis.main(["-o", str(out_dir), "--elements", "H,O", "6-31g*", "cc-pvdz"])
            self.assertEqual(rc, 0)
            p_631gs = out_dir / "6-31gs.g94"
            p_ccpvdz = out_dir / "cc-pvdz.g94"
            self.assertTrue(p_631gs.is_file())
            self.assertTrue(p_ccpvdz.is_file())
            text = p_631gs.read_text(encoding="utf-8")
            self.assertIn("H     0", text)
            self.assertIn("O     0", text)
            self.assertIn("****", text)

    def test_fetch_def2_skips_ecp_by_default_and_rejects_explicit_ecp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = fetch_basis.main(["-o", str(out_dir), "def2-svp"])
            self.assertEqual(rc, 0)
            self.assertIn("skipped 50 ECP elements", out.getvalue())
            text = (out_dir / "def2-svp.g94").read_text(encoding="utf-8")
            self.assertIn("Kr     0", text)
            self.assertNotIn("Rb-ECP", text)
            self.assertNotIn("RB-ECP", text)

            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc_ecp = fetch_basis.main(["-o", str(out_dir), "--elements", "H,Rb", "def2-svp"])
            self.assertEqual(rc_ecp, 1)
            self.assertIn("ECP", err.getvalue())

    def test_unknown_basis_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = fetch_basis.main(["-o", tmp, "definitely-not-a-basis-name"])
            self.assertEqual(rc, 1)
            self.assertIn("unknown basis set name", err.getvalue())


if __name__ == "__main__":
    unittest.main()
