# SPDX-License-Identifier: Apache-2.0

"""Common output conventions of libaoint's code generators.

Every generated C++ translation unit starts with the SPDX licence line,
keeps its comment header and #include lines at file scope, and puts all
definitions in namespace libaoint::engine.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

SPDX_LINE = "// SPDX-License-Identifier: Apache-2.0"
ENGINE_NAMESPACE = "libaoint::engine"


def atomic_write_text(target: str | os.PathLike[str], content: str) -> Path:
    """Atomically write UTF-8 text (LF line endings) to `target` via temporary file."""
    dst = Path(target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst


def wrap_translation_unit(text, namespace=ENGINE_NAMESPACE):
    """Return `text` as a libaoint translation unit.

    The namespace is opened after the last top-level ``#include`` line, or
    after the leading ``//`` comment block when the text has no includes.
    """
    lines = text.rstrip("\n").split("\n")
    split = -1
    for i, line in enumerate(lines):
        if line.startswith("#include"):
            split = i
    if split < 0:
        split = -1
        for i, line in enumerate(lines):
            if line.startswith("//"):
                split = i
            else:
                break
    head = lines[: split + 1]
    body = lines[split + 1:]
    while body and body[0].strip() == "":
        body.pop(0)
    while body and body[-1].strip() == "":
        body.pop()
    out = [SPDX_LINE, ""] + head + ["", f"namespace {namespace} {{", ""] + body
    out += ["", f"}}  // namespace {namespace}", ""]
    return "\n".join(out)
