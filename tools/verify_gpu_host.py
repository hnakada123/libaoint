#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Host-side compile & full ABI link verifier for `libaoint_gpu`.

Allows CI runners and developer machines without the NVIDIA CUDA Toolkit (`nvcc`)
to verify that:
  1. `LIBAOINT_GPU_SOURCES` in `CMakeLists.txt` matches `src/gpu/**/*.{cu,cpp}`,
  2. every `.cu` and `.cpp` translation unit in `src/gpu/` compiles cleanly
     with `-Wall -Wextra`,
  3. `tests/test_gpu.cpp` (`-std=c++17 -Werror`) and `tests/test_gpu_c_api.c`
     (`-std=c99 -Werror`) compile and link cleanly against `libaoint_gpu` +
     `libaoint` with zero missing or duplicate symbols.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOCK_INCLUDE = ROOT / "tools" / "gpu_host_mock"


def parse_cmake_gpu_sources(cmake_path: Path) -> list[Path]:
    text = cmake_path.read_text(encoding="utf-8")
    m = re.search(r"add_library\(\s*libaoint_gpu\b(.*?)\)", text, re.DOTALL)
    if not m:
        raise RuntimeError("Failed to locate add_library(libaoint_gpu ...) in CMakeLists.txt")
    rel_paths = [
        tok.strip()
        for tok in m.group(1).split()
        if tok.strip() and not tok.strip().startswith("#") and tok.strip() not in ("STATIC", "SHARED", "OBJECT")
    ]
    return [ROOT / p for p in rel_paths]


def rewrite_cuda_launches(src: str) -> str:
    """Rewrite `callee<<<g, b[, s[, st]]>>>(args)` to `((void)__cuda_verify_launch(g, b[, s[, st]]), callee(args))`
    while preserving exact line counts so `#line` diagnostics point to original `.cu`/`.cuh` lines.
    """
    out: list[str] = []
    i = 0
    n = len(src)
    while True:
        pos = src.find("<<<", i)
        if pos < 0:
            out.append(src[i:])
            break
        end_cfg = src.find(">>>", pos + 3)
        if end_cfg < 0:
            out.append(src[i:])
            break
        k = pos - 1
        while k >= i and src[k].isspace():
            k -= 1
        if k >= i and src[k] == ">":
            depth = 1
            k -= 1
            while k >= i and depth > 0:
                if src[k] == ">":
                    depth += 1
                elif src[k] == "<":
                    depth -= 1
                k -= 1
        while k >= i and (src[k].isalnum() or src[k] in "_:"):
            k -= 1
        callee_start = k + 1
        out.append(src[i:callee_start])
        callee = src[callee_start:pos]
        cfg = src[pos + 3:end_cfg]

        p = end_cfg + 3
        while p < n and src[p].isspace():
            p += 1
        if p >= n or src[p] != "(":
            out.append(src[callee_start:end_cfg + 3])
            i = end_cfg + 3
            continue
        depth = 1
        q = p + 1
        while q < n and depth > 0:
            ch = src[q]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            q += 1
        args_with_parens = src[p:q]
        orig_head_nl = src[callee_start:p].count("\n")
        callee_clean = " ".join(callee.split())
        cfg_clean = " ".join(cfg.split())
        pad_nl = "\n" * orig_head_nl
        out.append(f"((void)__cuda_verify_launch({cfg_clean}), {callee_clean}{pad_nl}{args_with_parens})")
        i = q
    return "".join(out)


def find_libaoint_artifact(build_dir: Path) -> Path:
    candidates = [
        build_dir / "libaoint.a",
        build_dir / "libaoint.so",
        build_dir / "libaoint.dylib",
        build_dir / "Release" / "aoint.lib",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not find built libaoint library in {build_dir} "
        f"(checked {', '.join(str(c.name) for c in candidates)})"
    )


def compile_one(
    src_path: Path,
    is_c: bool,
    work_dir: Path,
    cc: str,
    cxx: str,
) -> tuple[Path, int, str]:
    stem_hash = hashlib.sha256(str(src_path).encode()).hexdigest()[:10]
    obj_path = work_dir / f"{src_path.stem}_{stem_hash}.o"

    if src_path.suffix == ".cu":
        pp_cmd = [
            cxx, "-E", "-x", "c++", "-std=c++17",
            "-D__CUDACC__=1",
            "-DLIBAOINT_USE_CUDA_RUNTIME=1",
            f"-I{MOCK_INCLUDE}",
            f"-I{ROOT / 'include'}",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'src/gpu'}",
            str(src_path),
        ]
        pp_res = subprocess.run(pp_cmd, capture_output=True, text=True)
        if pp_res.returncode != 0:
            return obj_path, pp_res.returncode, (pp_res.stdout + pp_res.stderr).strip()
        rewritten = rewrite_cuda_launches(pp_res.stdout)
        gen_cpp = work_dir / f"{src_path.stem}_{stem_hash}.cpp"
        gen_cpp.write_text(rewritten, encoding="utf-8")
        cmd = [
            cxx, "-x", "c++", "-std=c++17", "-O1", "-Wall", "-Wextra",
            "-Wno-unused-parameter",
            "-c", str(gen_cpp), "-o", str(obj_path),
        ]
    elif is_c:
        cmd = [
            cc, "-std=c99", "-O1", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            f"-I{ROOT / 'include'}",
            "-c", str(src_path), "-o", str(obj_path),
        ]
    elif "tests" in src_path.parts:
        cmd = [
            cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            f"-I{MOCK_INCLUDE}",
            f"-I{ROOT / 'include'}",
            "-c", str(src_path), "-o", str(obj_path),
        ]
    else:
        cmd = [
            cxx, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            f"-I{MOCK_INCLUDE}",
            f"-I{ROOT / 'include'}",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'src/gpu'}",
            "-c", str(src_path), "-o", str(obj_path),
        ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    return obj_path, res.returncode, (res.stdout + res.stderr).strip()


def run_verification(build_dir: Path, work_dir: Path, cc: str, cxx: str, jobs: int) -> int:
    cmake_sources = parse_cmake_gpu_sources(ROOT / "CMakeLists.txt")
    gpu_dir = ROOT / "src" / "gpu"
    disk_sources = sorted([*gpu_dir.rglob("*.cu"), *gpu_dir.rglob("*.cpp")])
    if sorted(cmake_sources) != disk_sources:
        cmake_set = {p.relative_to(ROOT).as_posix() for p in cmake_sources}
        disk_set = {p.relative_to(ROOT).as_posix() for p in disk_sources}
        print(
            "FAIL: LIBAOINT_GPU_SOURCES in CMakeLists.txt does not match src/gpu/**/*.{cu,cpp}\n"
            f"  missing from CMakeLists.txt: {sorted(disk_set - cmake_set)}\n"
            f"  missing on disk: {sorted(cmake_set - disk_set)}",
            file=sys.stderr,
        )
        return 1

    libaoint_lib = find_libaoint_artifact(build_dir)
    test_cpp = ROOT / "tests" / "test_gpu.cpp"
    test_c = ROOT / "tests" / "test_gpu_c_api.c"
    tasks = [(p, False) for p in cmake_sources] + [(test_cpp, False), (test_c, True)]
    print(f"[verify_gpu_host] compiling {len(tasks)} GPU + test TUs with CXX={cxx}, CC={cc}...")

    lib_objs: list[Path] = []
    test_cpp_obj: Path | None = None
    test_c_obj: Path | None = None
    failed = False

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futures = {
            ex.submit(compile_one, src, is_c, work_dir, cc, cxx): src
            for src, is_c in tasks
        }
        for fut in concurrent.futures.as_completed(futures):
            src = futures[fut]
            obj, rc, msg = fut.result()
            if rc != 0:
                failed = True
                print(f"FAIL: {src}\n{msg}\n", file=sys.stderr)
            else:
                if msg:
                    print(f"WARN: {src}\n{msg}\n")
                if src == test_cpp:
                    test_cpp_obj = obj
                elif src == test_c:
                    test_c_obj = obj
                else:
                    lib_objs.append(obj)

    if failed or test_cpp_obj is None or test_c_obj is None:
        return 1

    libgpu_a = work_dir / "libaoint_gpu_verify.a"
    subprocess.run(["ar", "rcs", str(libgpu_a), *[str(o) for o in sorted(lib_objs)]], check=True)

    for name, tobj in (("test_gpu_verify", test_cpp_obj), ("test_gpu_c_api_verify", test_c_obj)):
        exe = work_dir / name
        res = subprocess.run(
            [cxx, str(tobj), str(libgpu_a), str(libaoint_lib), "-pthread", "-lm", "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(f"LINK FAIL ({name}):\n{res.stdout}{res.stderr}", file=sys.stderr)
            return 1

    print("[verify_gpu_host] SUCCESS: all GPU .cu/.cpp and test_gpu + test_gpu_c_api compiled & linked cleanly!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=ROOT / "build",
        help="CMake build directory containing libaoint.a / libaoint.so (default: ./build)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional scratch directory for object files (defaults to an auto-cleaned temporary dir)",
    )
    parser.add_argument(
        "-j", "--jobs",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of parallel compile workers",
    )
    parser.add_argument(
        "--cc",
        default=os.environ.get("CC", "gcc"),
        help="C compiler executable (default: $CC or gcc)",
    )
    parser.add_argument(
        "--cxx",
        default=os.environ.get("CXX", "g++"),
        help="C++ compiler executable (default: $CXX or g++)",
    )
    args = parser.parse_args()

    cc = args.cc
    cxx = args.cxx
    build_dir = args.build_dir.resolve()

    if args.work_dir is not None:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        return run_verification(build_dir, work_dir, cc, cxx, args.jobs)

    with tempfile.TemporaryDirectory(prefix="libaoint_gpu_verify_") as tmp:
        return run_verification(build_dir, Path(tmp), cc, cxx, args.jobs)


if __name__ == "__main__":
    sys.exit(main())
