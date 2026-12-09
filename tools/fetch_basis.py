#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch Gaussian94 (.g94) basis set files for libaoint from Basis Set Exchange.

libaoint does not bundle a basis set library; this helper uses the optional
`basis_set_exchange` Python package (https://www.basissetexchange.org/) to
generate `.g94` files with libaoint-compatible filenames and automatic
filtering of ECP-bearing elements (libaoint is an all-electron integral
library and does not parse Gaussian94 ECP blocks).

Examples:
    python3 tools/fetch_basis.py cc-pvdz 6-31g*
    python3 tools/fetch_basis.py --preset standard
    python3 tools/fetch_basis.py --elements H,O cc-pvdz def2-svp
    python3 tools/fetch_basis.py -o my_basis --preset minimal
    python3 tools/fetch_basis.py --list-presets

Requirement:
    pip install basis_set_exchange
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Mapping, Sequence

PRESETS: dict[str, tuple[str, ...]] = {
    "minimal": (
        "sto-3g",
        "6-31g",
        "6-31g*",
        "cc-pvdz",
    ),
    "standard": (
        "sto-3g",
        "3-21g",
        "6-31g",
        "6-31g*",
        "6-31g**",
        "6-31+g*",
        "6-311g**",
        "cc-pvdz",
        "cc-pvtz",
        "cc-pvqz",
        "aug-cc-pvdz",
        "aug-cc-pvtz",
        "def2-svp",
        "def2-tzvp",
        "def2-qzvp",
        "cc-pvtz-jkfit",
        "def2-universal-jkfit",
    ),
}

_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9._*+(),-]+$")


def basis_filename(name: str) -> str:
    """Return the libaoint-compatible .g94 filename for a basis set name.

    Matches `libaoint::BasisSet::canonicalize_name` (lowercase, `/` -> `I`) and
    maps `*` to `s` (e.g. `6-31G*` -> `6-31gs.g94`) so files stay portable across
    filesystems and shells while still being found by `BasisSet("6-31g*", ...)`.
    """
    stripped = name.strip()
    if not stripped:
        raise ValueError("basis set name must not be empty")
    if stripped.startswith(("/", ".")) or ".." in stripped or "\\" in stripped or ":" in stripped:
        raise ValueError(f"invalid basis set name: {name!r}")
    canonical = stripped.lower().replace("/", "I").replace("*", "s")
    if canonical.startswith(".") or ".." in canonical or not _SAFE_COMPONENT_RE.match(canonical):
        raise ValueError(f"basis set name contains unsupported characters for .g94 filename: {name!r}")
    return f"{canonical}.g94"


def partition_elements(basis_dict: Mapping[str, object]) -> tuple[list[int], list[int]]:
    """Split a BSE basis dict's elements into (all_electron_zs, ecp_zs)."""
    elements = basis_dict.get("elements")
    if not isinstance(elements, Mapping):
        raise ValueError("unexpected Basis Set Exchange payload: missing 'elements'")
    all_electron: list[int] = []
    ecp: list[int] = []
    for z_str, entry in elements.items():
        if not isinstance(entry, Mapping):
            continue
        z = int(z_str)
        if "ecp_potentials" in entry:
            ecp.append(z)
        elif "electron_shells" in entry:
            all_electron.append(z)
    all_electron.sort()
    ecp.sort()
    return all_electron, ecp


def select_elements(
    basis_name: str,
    basis_dict: Mapping[str, object],
    requested_zs: Sequence[int] | None,
) -> tuple[list[int], list[int]]:
    """Choose all-electron atomic numbers to export and report skipped ECP elements.

    When `requested_zs` is None, all all-electron elements in the basis set are
    selected and any ECP-bearing elements are returned as skipped.
    When `requested_zs` is given, missing or ECP-bearing elements raise ValueError.
    """
    all_electron, ecp = partition_elements(basis_dict)
    all_electron_set = set(all_electron)
    ecp_set = set(ecp)

    if requested_zs is None:
        if not all_electron:
            raise ValueError(
                f"{basis_name}: no all-electron elements available "
                "(libaoint does not support ECP blocks in .g94 files)"
            )
        return all_electron, ecp

    unique_requested = sorted(set(requested_zs))
    if not unique_requested:
        raise ValueError("--elements did not select any elements")

    requested_ecp = [z for z in unique_requested if z in ecp_set]
    if requested_ecp:
        z_list = ", ".join(str(z) for z in requested_ecp)
        raise ValueError(
            f"{basis_name}: requested element(s) Z={z_list} require an ECP, "
            "which libaoint's all-electron .g94 reader does not support"
        )

    missing = [z for z in unique_requested if z not in all_electron_set]
    if missing:
        z_list = ", ".join(str(z) for z in missing)
        raise ValueError(f"{basis_name}: element(s) Z={z_list} are not defined in this basis set")

    return unique_requested, []


def format_z_summary(zs: Iterable[int], sym_lookup=None) -> str:
    """Format a sorted list of atomic numbers concisely (e.g. 'H..Kr' or 'H, O')."""
    ordered = sorted(set(zs))
    if not ordered:
        return ""

    def label(z: int) -> str:
        if sym_lookup is not None:
            return sym_lookup(z)
        return f"Z={z}"

    if len(ordered) <= 4:
        return ", ".join(label(z) for z in ordered)
    return f"{label(ordered[0])}..{label(ordered[-1])}"


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _import_bse():
    try:
        import basis_set_exchange as bse  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        print(
            "error: Python package 'basis_set_exchange' is required.\n"
            "Install it with: pip install basis_set_exchange",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    return bse


def fetch_one(
    bse,
    basis_name: str,
    out_dir: Path,
    requested_zs: Sequence[int] | None,
    *,
    header: bool = True,
) -> tuple[Path, list[int], list[int]]:
    """Fetch a single basis set from BSE and write `<canonical>.g94` atomically."""
    filename = basis_filename(basis_name)
    try:
        basis_dict = bse.get_basis(basis_name)
    except KeyError as exc:
        raise ValueError(f"unknown basis set name in Basis Set Exchange: {basis_name!r}") from exc

    selected_zs, skipped_ecp = select_elements(basis_name, basis_dict, requested_zs)
    text = bse.get_basis(
        basis_name,
        elements=selected_zs,
        fmt="gaussian94",
        header=header,
    )
    if not text.endswith("\n"):
        text += "\n"
    target = out_dir / filename
    _atomic_write_text(target, text)
    return target, selected_zs, skipped_ecp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate libaoint-compatible Gaussian94 (.g94) basis files from "
            "the MolSSI Basis Set Exchange."
        ),
    )
    parser.add_argument(
        "bases",
        nargs="*",
        help="Basis set names to fetch (e.g. cc-pvdz 6-31g* def2-svp).",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        help="Fetch a predefined group of common basis sets.",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List available presets and exit.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("basis"),
        help="Directory to write .g94 files into (default: ./basis).",
    )
    parser.add_argument(
        "-e",
        "--elements",
        default=None,
        help="Restrict to specific elements (e.g. H,O or H-Ar or 1,6-8). "
        "Default: all all-electron elements in each basis set.",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="Omit the Basis Set Exchange header comment block.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        for preset_name in sorted(PRESETS):
            print(f"{preset_name}: {', '.join(PRESETS[preset_name])}")
        return 0

    requested_names: list[str] = []
    if args.preset:
        requested_names.extend(PRESETS[args.preset])
    requested_names.extend(args.bases)

    # Preserve order while deduplicating case-insensitively by output filename.
    deduped_names: list[str] = []
    seen_files: set[str] = set()
    for name in requested_names:
        try:
            fname = basis_filename(name)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if fname not in seen_files:
            seen_files.add(fname)
            deduped_names.append(name)

    if not deduped_names:
        parser.error("specify one or more basis set names or --preset NAME")

    bse = _import_bse()

    requested_zs: list[int] | None = None
    if args.elements is not None:
        try:
            requested_zs = [int(z) for z in bse.misc.expand_elements(args.elements)]
        except Exception as exc:
            print(f"error: invalid --elements specification {args.elements!r}: {exc}", file=sys.stderr)
            return 2

    def sym(z: int) -> str:
        return bse.lut.element_sym_from_Z(z, normalize=True)

    for name in deduped_names:
        try:
            target, selected_zs, skipped_ecp = fetch_one(
                bse,
                name,
                args.output_dir,
                requested_zs,
                header=not args.no_header,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        msg = f"wrote {target} ({len(selected_zs)} elements: {format_z_summary(selected_zs, sym)})"
        if skipped_ecp:
            msg += (
                f" [skipped {len(skipped_ecp)} ECP elements: "
                f"{format_z_summary(skipped_ecp, sym)}]"
            )
        print(msg)

    print(f"\nUse with libaoint: LIBAOINT_DATA_PATH={args.output_dir} ./your_program")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
