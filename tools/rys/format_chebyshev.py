#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Format chebyshev_table.txt into compact per-(N,alpha) transition tables.

Reads ./chebyshev_table.txt produced by `./rys_chebyshev`, extracts the
P(M) sweep for each (N, alpha) and emits a compact run-length table
(M-range -> P) plus a tabular summary at selected M values.
"""
import re
from pathlib import Path

txt = Path(__file__).parent.joinpath("chebyshev_table.txt").read_text()

# Parse blocks: "# Table for N=.., alpha=.., T_MAX=.." up to "# end"
blocks = re.findall(
    r"# Table for N=(\d+), alpha=(\d+), T_MAX=(\d+)\n\s*M\s+P\n((?:\s*\d+\s+\d+\n)+)# end",
    txt,
)

print("# Tables 6+: Chebyshev-interpolation degree P (machine precision)\n")
print("Each row gives the run-length transitions P(M) for the i=1 sub-interval ")
print("(largest required P).  M is the number of sub-intervals dividing [0, T_MAX].")
print()

# Per-(N, alpha) compact transitions
print("## Compact transitions per (N, alpha)\n")
for N, a, Tm, body in blocks:
    runs = []  # list of (M_start, M_end, P)
    for line in body.strip().split("\n"):
        M, P = [int(x) for x in line.split()]
        if runs and runs[-1][2] == P and runs[-1][1] == M - 1:
            runs[-1] = (runs[-1][0], M, P)
        else:
            runs.append((M, M, P))
    parts = [
        (f"M={s}: P={P}" if s == e else f"M={s}..{e}: P={P}")
        for s, e, P in runs
    ]
    print(f"- **N={N}, α={a}, T_MAX={Tm}** — {'; '.join(parts)}")
print()

# Summary tabular form at selected M values
print("\n## Summary table at selected M values\n")
ms_show = [10, 20, 50, 100, 150, 185, 200]
hdr = "| N | α | T_MAX | " + " | ".join(f"M={m}" for m in ms_show) + " |"
sep = "|---|---|-------|" + "|".join(["------"] * len(ms_show)) + "|"
print(hdr)
print(sep)
for N, a, Tm, body in blocks:
    row = {int(M): int(P) for line in body.strip().split("\n")
           for M, P in [line.split()]}
    cells = [str(row.get(m, "-")) for m in ms_show]
    print(f"| {N} | {a} | {Tm} | " + " | ".join(cells) + " |")
