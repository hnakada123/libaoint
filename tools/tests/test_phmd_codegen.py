# SPDX-License-Identifier: Apache-2.0
"""Unit tests for libaoint's PH+MD code generator and manifests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import codegen_common
from phmd_codegen import algebra, emit_cxx, manifest, sharding, verify


class CodegenCommonTest(unittest.TestCase):
    def test_wrap_translation_unit_with_include(self) -> None:
        src = '// comment\n#include "md_eri_simd.hpp"\n\nvoid foo() {}\n'
        wrapped = codegen_common.wrap_translation_unit(src)
        self.assertTrue(wrapped.startswith("// SPDX-License-Identifier: Apache-2.0\n"))
        self.assertIn('#include "md_eri_simd.hpp"\n\nnamespace libaoint::engine {', wrapped)
        self.assertIn("void foo() {}", wrapped)
        self.assertTrue(wrapped.endswith("}  // namespace libaoint::engine\n"))

    def test_wrap_translation_unit_without_include(self) -> None:
        src = "// banner\nint x = 1;\n"
        wrapped = codegen_common.wrap_translation_unit(src, namespace="custom::ns")
        self.assertIn("// banner\n\nnamespace custom::ns {", wrapped)
        self.assertTrue(wrapped.endswith("}  // namespace custom::ns\n"))


class AlgebraTest(unittest.TestCase):
    def test_cart_sizes(self) -> None:
        self.assertEqual(algebra.NF, len(algebra.ATOMS))
        for l, comps in algebra.CART.items():
            self.assertEqual(len(comps), (l + 1) * (l + 2) // 2)

    def test_accumulator_reconstruction(self) -> None:
        for quartet in [(0, 0, 0, 0), (1, 0, 0, 0), (1, 1, 1, 0), (2, 1, 1, 0)]:
            with self.subTest(quartet=quartet):
                tab = algebra.build_accumulator_table(*quartet)
                verify.verify_reconstruction(tab)

    def test_dpps_accumulator_count(self) -> None:
        tab = algebra.build_accumulator_table(2, 1, 1, 0)
        self.assertEqual(len(tab["acc_keys"]), 51)
        self.assertEqual(len(tab["groups"]), 54)


class EmitCxxTest(unittest.TestCase):
    def test_emit_small_single_and_coplanar_kernels(self) -> None:
        code_1000 = emit_cxx.gen_kernel_ph(1, 0, 0, 0, coplanar=False)
        self.assertIn("void compute_eri_1000_ph(", code_1000)
        self.assertEqual(code_1000.count("boys_func_maybe_lr_t<Real>("), 1)

        code_1100_cop = emit_cxx.gen_kernel_ph(1, 1, 0, 0, coplanar=True)
        self.assertIn("void compute_eri_1100_ph_coplanar(", code_1100_cop)
        self.assertEqual(code_1100_cop.count("boys_func_maybe_lr_t<Real>("), 1)

    def test_emit_small_and_large_pair_kernels(self) -> None:
        code_pair = emit_cxx.gen_kernel_ph_pair_batched(
            2, 0, 0, 0, 0, 0, 0, 0, shift_on_bra=True, slot=0, coplanar=False
        )
        self.assertIn("void compute_eri_pair_2000_s0_ph(", code_pair)
        self.assertEqual(code_pair.count("boys_func_maybe_lr_t<Real>("), 1)

        # Large L=6 derivative pair (>220 active reps) must emit TN-UV-Hybrid 4-ket SIMD.
        code_big_pair = emit_cxx.gen_kernel_ph_pair_batched(
            2, 2, 1, 1, 2, 0, 1, 1, shift_on_bra=True, slot=1, coplanar=False
        )
        self.assertIn("void compute_eri_pair_2211_s1_ph(", code_big_pair)
        self.assertIn("eval_ket4_uv_pair_2211_s1(", code_big_pair)
        self.assertIn("assemble_uv_out_pair_2211_s1(", code_big_pair)
        self.assertEqual(code_big_pair.count("boys_func_maybe_lr_t<Real>("), 1)


class ManifestTest(unittest.TestCase):
    def test_pair_dedup_invariants(self) -> None:
        pairs = manifest.build_pair_dedup_list()
        self.assertEqual(len(pairs), 60)
        self.assertEqual(len(set(pairs)), 60)
        for t1, slot, t2 in pairs:
            self.assertLessEqual(sum(t1), 8)
            self.assertGreaterEqual(t1[slot], 2)
            expected = list(t1)
            expected[slot] -= 2
            self.assertEqual(t2, tuple(expected))

    def test_checked_in_manifests_match_generator(self) -> None:
        gen_dir = ROOT_DIR / "src" / "engine" / "generated"
        cmake_ref = (gen_dir / "generated_sources.cmake").read_text(encoding="utf-8")
        self.assertEqual(manifest.gen_cmake_manifest(), cmake_ref)

        single_ref = (gen_dir / "phmd_single_dispatch.inc").read_text(encoding="utf-8")
        self.assertEqual(manifest.gen_single_dispatch_header(), single_ref)

        coplanar_ref = (gen_dir / "phmd_coplanar_dispatch.inc").read_text(encoding="utf-8")
        self.assertEqual(manifest.gen_coplanar_dispatch_header(), coplanar_ref)

        pair_ref = (gen_dir / "phmd_pair_dispatch.inc").read_text(encoding="utf-8")
        self.assertEqual(manifest.gen_pair_dispatch_header(), pair_ref)

    def test_all_generated_cpp_sources_exist(self) -> None:
        for rel in manifest.all_generated_cpp_sources():
            self.assertTrue((ROOT_DIR / rel).is_file(), f"Missing generated source: {rel}")

    def test_sharding_and_verify_bounds_validation(self) -> None:
        with self.assertRaises(ValueError):
            sharding.gen_pair_shard_files("/tmp/unused", n_shards=0)
        with self.assertRaises(ValueError):
            sharding.gen_pair_shard_files("/tmp/unused", n_shards=61)
        with self.assertRaises(SystemExit):
            orig_argv = sys.argv
            try:
                sys.argv = ["verify.py", "9999"]
                verify.main()
            finally:
                sys.argv = orig_argv


if __name__ == "__main__":
    unittest.main()
