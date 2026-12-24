#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the accuracy report, docs/accuracy.html in Japanese and
docs/en/accuracy.html in English, from the JSON lines that
benchmarks/accuracy_q128 and benchmarks/accuracy_cause print.

    python3 benchmarks/accuracy_report.py [results.jsonl [accuracy.html [cause.jsonl]]]

Defaults: docs/accuracy/results.jsonl, docs/accuracy.html and cause.jsonl next
to the results file.  The Japanese page is written to accuracy.html, the
English page to the file of the same name in the subdirectory en next to it
(docs/en/accuracy.html by default).

Every measured number of the report is read from results.jsonl and
cause.jsonl, except a few examples that were looked at with accuracy_q128
--inspect (marked "checked with" below).  The description of the machine and
of the build (ENV and ENV_TEXT below) is not: this script cannot know where
the measurement ran, so edit ENV and ENV_TEXT when the measurement is repeated
elsewhere.

The text of the report exists in English and in Japanese.  LANG names the
language of the page being built; T(en, ja) picks the text of an inline
string, the module-level constants have one entry per language, and the long
templates come in two versions with the same values, English first.  Keep the
two versions in step when the text changes.
"""

import html
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The language of the page being built, "en" or "ja"; main() sets it before
# building each page.
LANG = "en"


def T(en, ja):
    """The English or the Japanese text, whichever page is being built."""
    return en if LANG == "en" else ja


def cap(text):
    """text with its first letter capitalized, for the start of a table cell"""
    return text[:1].upper() + text[1:]


def paren(text, note):
    """text followed by a note in parentheses: 'text (note)' in English; in
    Japanese the parentheses are full-width (U+FF08, U+FF09) and follow the
    text without a space"""
    return T(f"{text} ({note})", f"{text}（{note}）")


def minutes(seconds):
    """a duration in whole minutes as English prose: '10 minutes', '1 minute'"""
    m = f"{seconds / 60:.0f}"
    return f"{m} minute" if m == "1" else f"{m} minutes"


# The machine and the build of the published run: the parts that read the
# same in both languages, then the prose parts in each language.
ENV = {
    "date": "2026-12-16",
    "memory": "31 GiB",
    "flags_lib": "/usr/bin/c++ -DLIBAOINT_DATADIR=\"/usr/share/libint/2.13.1\" -D_GLIBCXX_ASSERTIONS \\\n"
                 "    -Iinclude -Isrc -Isrc/engine \\\n"
                 "    -O3 -DNDEBUG -std=c++20 -fPIC -O3 -march=native -Wall -Wextra \\\n"
                 "    -fstack-protector-strong -fstack-clash-protection -fcf-protection=full \\\n"
                 "    -Wp,-U_FORTIFY_SOURCE,-D_FORTIFY_SOURCE=3",
    "flags_tool": "/usr/bin/c++ -Itests -Iinclude -O3 -DNDEBUG -std=gnu++20 \\\n"
                  "    benchmarks/accuracy_q128.cpp build/libaoint.a -lquadmath",
}
ENV_TEXT = {
    "en": {
        "cpu": "AMD Ryzen 7 2700X (8 cores, 16 threads, Zen+, AVX2 and FMA support)",
        "os": "EndeavourOS (a rolling release based on Arch Linux), Linux 7.3.7-arch1-1, glibc 2.44",
        "compiler": "GCC 16.2.1 20260810 (g++; libstdc++ and libquadmath are from the same GCC)",
        "build": "CMake 4.5.1, Ninja 1.13.2",
        "cmake": "CMAKE_BUILD_TYPE=Release, LIBAOINT_NATIVE=ON, LIBAOINT_ENABLE_HARDENING=ON, "
                 "LIBAOINT_ENABLE_WARNINGS=ON",
        "version": "1.0.0 (main branch, commit 51ba9fc)",
        "basis": "Basis set files in Gaussian94 format (the data shipped with the libint 2.13.1 package, "
                 "/usr/share/libint/2.13.1/basis)",
    },
    "ja": {
        "cpu": "AMD Ryzen 7 2700X（8 コア 16 スレッド、Zen+、AVX2・FMA 対応）",
        "os": "EndeavourOS（Arch Linux 系のローリングリリース）、Linux 7.3.7-arch1-1、glibc 2.44",
        "compiler": "GCC 16.2.1 20260810（g++、libstdc++・libquadmath は同じ GCC のもの）",
        "build": "CMake 4.5.1、Ninja 1.13.2",
        "cmake": "CMAKE_BUILD_TYPE=Release、LIBAOINT_NATIVE=ON、LIBAOINT_ENABLE_HARDENING=ON、"
                 "LIBAOINT_ENABLE_WARNINGS=ON",
        "version": "1.0.0（main ブランチ、コミット 51ba9fc）",
        "basis": "Gaussian94 形式の基底関数ファイル（libint 2.13.1 のパッケージに付属するデータ、"
                 "/usr/share/libint/2.13.1/basis）",
    },
}

# Derivative order 0, 1, 2: one hue, light to dark (an ordinal ramp, checked
# with the dataviz validator against the white chart surface).
RAMP = ["#4fb3a2", "#16796e", "#08403a"]
DERIV = {
    "en": ["Integral values", "First derivatives", "Second derivatives"],
    "ja": ["積分値", "1 次微分", "2 次微分"],
}
AM = "spdfghik"

# The names of the molecules as written inside a sentence; table cells
# capitalize them with cap().
MOL = {
    "en": {
        "water": "H₂O",
        "benzene": "benzene C₆H₆",
        "ethanol": "ethanol C₂H₅OH",
        "ticl4": "TiCl₄",
        "random": "random shells",
    },
    "ja": {
        "water": "H₂O",
        "benzene": "ベンゼン C₆H₆",
        "ethanol": "エタノール C₂H₅OH",
        "ticl4": "TiCl₄",
        "random": "ランダムなシェル",
    },
}
BASIS = {
    "cc-pvdz": "cc-pVDZ", "cc-pvtz": "cc-pVTZ", "cc-pvqz": "cc-pVQZ", "cc-pv5z": "cc-pV5Z",
    "cc-pv6z": "cc-pV6Z", "aug-cc-pvqz": "aug-cc-pVQZ", "def2-tzvp": "def2-TZVP",
    "cc-pvtz-jkfit": "cc-pVTZ-JKFIT", "cc-pv5z-jkfit": "cc-pV5Z-JKFIT",
    "def2-tzvp-jk": "def2-TZVP-JK", "random-shells": "—",
}
# The operators of the "ops" group: name and kernel g(r).
OPS = [
    ("erf_coulomb", "erf(ω<var>r</var>) / <var>r</var>"),
    ("erfc_coulomb", "erfc(ω<var>r</var>) / <var>r</var>"),
    ("erfx_coulomb", "[λ erf(ω<var>r</var>) + σ erfc(ω<var>r</var>)] / <var>r</var>"),
    ("cgtg", "Σ c<sub>i</sub> exp(−γ<sub>i</sub><var>r</var>²)"),
    ("cgtg_x_coulomb", "Σ c<sub>i</sub> exp(−γ<sub>i</sub><var>r</var>²) / <var>r</var>"),
    ("delcgtg2", "|∇ Σ c<sub>i</sub> exp(−γ<sub>i</sub><var>r</var>²)|²"),
    ("stg", "exp(−ζ<var>r</var>)"),
    ("stg_x_coulomb", "exp(−ζ<var>r</var>) / <var>r</var>"),
    ("delta", "δ³(<b>r</b>)"),
    ("r12", "<var>r</var>"),
]
# The parameters of each operator and the core integral G_n of the reference.
OPS_TEXT = {
    "en": {
        "erf_coulomb": ("ω = 0.4", "s<sup>n+1/2</sup> F<sub>n</sub>(sT), s = ω² / (ρ + ω²)"),
        "erfc_coulomb": ("ω = 0.4", "Difference of Coulomb and erf"),
        "erfx_coulomb": ("ω = 0.4, λ = 0.3, σ = 0.8", "Linear combination of Coulomb and erf"),
        "cgtg": ("Geminal G", "Closed form (exponential)"),
        "cgtg_x_coulomb": ("Geminal G", "Finite sum of Boys functions"),
        "delcgtg2": ("Geminal G", "Closed form (γ derivative of the Gaussian kernel)"),
        "stg": ("ζ = 1.2", "(ζ / 2ρ)(J<sub>n−1</sub> − J<sub>n</sub>), tanh-sinh quadrature"),
        "stg_x_coulomb": ("ζ = 1.2", "J<sub>n</sub>, tanh-sinh quadrature"),
        "delta": ("—", "(ρ / 2π) e<sup>−T</sup>"),
        "r12": ("—", "Combination of Boys functions"),
    },
    "ja": {
        "erf_coulomb": ("ω = 0.4", "s<sup>n+1/2</sup> F<sub>n</sub>(sT)、s = ω² / (ρ + ω²)"),
        "erfc_coulomb": ("ω = 0.4", "クーロンと erf の差"),
        "erfx_coulomb": ("ω = 0.4、λ = 0.3、σ = 0.8", "クーロンと erf の一次結合"),
        "cgtg": ("ジェミナル G", "閉じた式（指数関数）"),
        "cgtg_x_coulomb": ("ジェミナル G", "Boys 関数の有限和"),
        "delcgtg2": ("ジェミナル G", "閉じた式（ガウス核の γ 微分）"),
        "stg": ("ζ = 1.2", "(ζ / 2ρ)(J<sub>n−1</sub> − J<sub>n</sub>)、tanh-sinh 求積"),
        "stg_x_coulomb": ("ζ = 1.2", "J<sub>n</sub>、tanh-sinh 求積"),
        "delta": ("—", "(ρ / 2π) e<sup>−T</sup>"),
        "r12": ("—", "Boys 関数の組み合わせ"),
    },
}
OPNAME = {
    "en": {
        "coulomb": "Coulomb 1 / <var>r</var>", "erf_coulomb": "erf_coulomb", "erfc_coulomb": "erfc_coulomb",
        "erfx_coulomb": "erfx_coulomb", "cgtg": "cgtg", "cgtg_x_coulomb": "cgtg_x_coulomb",
        "delcgtg2": "delcgtg2", "stg": "stg", "stg_x_coulomb": "stg_x_coulomb", "delta": "delta",
        "r12": "r12", "overlap": "Overlap", "kinetic": "Kinetic energy",
        "nuclear": "Nuclear attraction (point charges)",
    },
    "ja": {
        "coulomb": "クーロン 1 / <var>r</var>", "erf_coulomb": "erf_coulomb", "erfc_coulomb": "erfc_coulomb",
        "erfx_coulomb": "erfx_coulomb", "cgtg": "cgtg", "cgtg_x_coulomb": "cgtg_x_coulomb",
        "delcgtg2": "delcgtg2", "stg": "stg", "stg_x_coulomb": "stg_x_coulomb", "delta": "delta",
        "r12": "r12", "overlap": "重なり", "kinetic": "運動エネルギー", "nuclear": "核引力（点電荷）",
    },
}


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

class Results:
    def __init__(self, path):
        self.basis, self.self_checks, self.runs, self.rec = {}, [], [], {}
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["type"] == "basis":
                self.basis[(r["mol"], r["basis"])] = r
            elif r["type"] == "self":
                self.self_checks.append(r)
            elif r["type"] == "run":
                self.runs.append(r)
            elif r["type"] == "record":
                key = (r["group"], r["mol"], r["basis"], r["oper"], r["braket"], r["cls"],
                       r["deriv"], r["L"])
                self.rec[key] = r

    def get(self, group, deriv, L=-1, cls="mix", oper="coulomb", braket="xx_xx", mol="*", basis="*"):
        return self.rec.get((group, mol, basis, oper, braket, cls, deriv, L))

    def both(self, group, deriv, L=-1, **kw):
        """mix and top together"""
        return combine([r for r in (self.get(group, deriv, L, "mix", **kw),
                                    self.get(group, deriv, L, "top", **kw)) if r])

    def leaves(self, group=None):
        """the records that are not sums of others"""
        return [r for k, r in self.rec.items()
                if k[1] != "*" and k[7] != -1 and (group is None or k[0] == group)]

    def systems(self, group):
        seen = []
        for k in self.rec:
            if k[0] == group and k[1] != "*" and (k[1], k[2]) not in seen:
                seen.append((k[1], k[2]))
        return seen


def combine(recs):
    """max and rms of several records as one (percentiles cannot be combined)"""
    if not recs:
        return None
    n = sum(r["samples"] for r in recs)
    out = {"samples": n, "tasks": sum(r["tasks"] for r in recs),
           "n_rel": sum(r["n_rel"] for r in recs),
           "ref_seconds": sum(r["ref_seconds"] for r in recs),
           "perm_n": sum(r["perm_n"] for r in recs),
           "def_screened_tasks": sum(r["def_screened_tasks"] for r in recs),
           "cons_screened_tasks": sum(r["cons_screened_tasks"] for r in recs),
           "hist": [sum(r["hist"][i] for r in recs) for i in range(len(recs[0]["hist"]))]}
    for key in ("max_value", "max_abs", "max_rel", "def_max_abs", "def_max_rel", "def_max_kept",
                "def_max_dropped", "cons_max_abs", "cons_max_rel", "cons_max_kept",
                "cons_max_dropped", "perm_max_abs", "perm_max_rel"):
        out[key] = max(r[key] for r in recs)
    for key in ("rms_abs", "def_rms_abs", "cons_rms_abs"):
        out[key] = math.sqrt(sum(r["samples"] * r[key] ** 2 for r in recs) / n) if n else 0.0
    for key in ("def_dropped_ge", "cons_dropped_ge"):
        out[key] = [sum(r[key][i] for r in recs) for i in range(4)]
    out["worst_abs"] = max(recs, key=lambda r: r["max_abs"])["worst_abs"]
    out["worst_rel"] = max(recs, key=lambda r: r["max_rel"])["worst_rel"]
    out["worst_dropped"] = max(recs, key=lambda r: r["def_max_dropped"])["worst_dropped"]
    out["worst_cons"] = max(recs, key=lambda r: r["cons_max_kept"])["worst_cons"]
    return out


def parse_worst(s):
    """'mol/basis (ab|cd) shells i,j,k,l deriv d set s idx i: libaoint X reference Y |err| E max|set| M'"""
    head, tail = s.split(": libaoint ")
    sysname, quartet = head.split(" ")[0], head.split(" ")[1]
    val, rest = tail.split(" reference ")
    ref, rest = rest.split(" |err| ")
    err, bmax = rest.split(" max|set| ")
    mol, basis = sysname.split("/")
    return {"mol": mol, "basis": basis, "quartet": quartet, "value": val, "ref": ref,
            "err": float(err), "bmax": float(bmax)}


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def e(x):
    """table cell: 2.8e-16"""
    if x is None:
        return "—"
    if x == 0:
        return "0"
    m, ex = f"{x:.1e}".split("e")
    return f"{m}e{int(ex):+03d}"


def sci(x):
    """prose: 2.8 × 10<sup>−16</sup>"""
    if x == 0:
        return "0"
    m, ex = f"{x:.1e}".split("e")
    return f"{m} × 10<sup>{str(int(ex)).replace('-', '−')}</sup>"


def usci(x):
    """plain text: 2.8×10⁻¹⁶"""
    if x == 0:
        return "0"
    m, ex = f"{x:.1e}".split("e")
    return f"{m}×10{str(int(ex)).translate(SUP)}"


def val(x):
    """magnitude of the integrals themselves"""
    if x == 0:
        return "0"
    if 1e-3 <= abs(x) < 1e7:
        s = f"{x:.3g}"
        if "e" in s or abs(x) >= 1000:
            s = f"{float(s):,.0f}"
        return s
    return e(x)


def num(n):
    return f"{n:,}"


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "—"


def share(a, b):
    """a / b as a percentage with two significant digits below 1%"""
    p = 100.0 * a / b
    if p >= 1:
        return f"{p:.1f}%"
    return f"{p:.{1 - math.floor(math.log10(p))}f}%"


def sysname(mol, basis):
    if mol == "random":
        return MOL[LANG][mol]
    m_name = MOL[LANG].get(mol, html.escape(mol))
    b_name = BASIS[basis] if basis in BASIS else html.escape(basis)
    return f"{m_name} / {b_name}"


def cell(c):
    """str -> td; ('th', text), ('num', text), ('nw', text: no line breaks), ('td', text, attrs)"""
    if isinstance(c, str):
        return f"<td>{c}</td>"
    kind = c[0]
    if kind == "th":
        return f'<th scope="row">{c[1]}</th>'
    if kind == "num":
        return f'<td class="num">{c[1]}</td>'
    if kind == "nw":
        return f'<td class="acc-nw">{c[1]}</td>'
    if kind == "td":
        return f"<td {c[2]}>{c[1]}</td>"
    raise ValueError(kind)


def table(head, rows, label, cls="acc-table", foot=None):
    """head: list of header rows, each a list of (text, attrs) or text"""
    out = [f'<div class="table-wrap"><table class="{cls}" aria-label="{html.escape(label)}">', "<thead>"]
    for hr in head:
        out.append("<tr>" + "".join(
            f'<th scope="col"{" " + h[1] if not isinstance(h, str) and h[1] else ""}>'
            f'{h if isinstance(h, str) else h[0]}</th>' for h in hr) + "</tr>")
    out.append("</thead><tbody>")
    for r in rows:
        if isinstance(r, tuple) and r[0] == "group":
            out.append(f'<tr class="acc-group"><th scope="rowgroup" colspan="{r[2]}">{r[1]}</th></tr>')
        else:
            out.append("<tr>" + "".join(cell(c) for c in r) + "</tr>")
    out.append("</tbody></table></div>")
    if foot:
        out.append(f'<div class="integral-notes">{foot}</div>')
    return "\n".join(out)


def N(text):
    return (text, 'class="num"')


# ---------------------------------------------------------------------------
# Charts (static SVG; the script at the end of the page adds the crosshair)
# ---------------------------------------------------------------------------

def pow10(x, y, k, anchor="middle", cls="acc-tick"):
    """the label 10^k as SVG text"""
    return (f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">10'
            f'<tspan dy="-5" font-size="9.5">{str(k).replace("-", "−")}</tspan></text>')


def marker(i, x, y):
    c = RAMP[i]
    ring = 'stroke="#ffffff" stroke-width="2"'
    if i == 0:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{c}" {ring}/>'
    if i == 1:
        return f'<rect x="{x - 3.8:.1f}" y="{y - 3.8:.1f}" width="7.6" height="7.6" fill="{c}" {ring}/>'
    return (f'<path d="M{x:.1f} {y - 5.2:.1f}L{x + 4.9:.1f} {y + 3.6:.1f}L{x - 4.9:.1f} {y + 3.6:.1f}Z" '
            f'fill="{c}" {ring}/>')


def legend():
    items = []
    for i, name in enumerate(DERIV[LANG]):
        items.append(
            '<span class="acc-key"><svg viewBox="0 0 34 12" aria-hidden="true">'
            f'<line x1="1" y1="6" x2="33" y2="6" stroke="{RAMP[i]}" stroke-width="2" stroke-linecap="round"/>'
            f'{marker(i, 17, 6)}</svg>{name}</span>')
    return '<div class="acc-legend">' + "".join(items) + "</div>"


def panel(title, xs, xlabels, xtitle, ytitle, series, ylo, yhi, ylabel, tips, tip_titles,
          refline=None, label_every=1):
    """One line chart on a log10 y axis.

    xs: x values (data units); series: three lists of log10(y) or None;
    ylabel(k): SVG label of the tick at 10^k; tips: three lists of tooltip
    strings; refline: (log10 y, text).
    """
    W, H = 470, 334
    left, right, top, bottom = 64, 18, 50, 48
    pw, ph = W - left - right, H - top - bottom
    x0, x1 = min(xs), max(xs)

    def X(x):
        return left + (x - x0) / (x1 - x0) * pw

    def Y(y):
        return top + (yhi - y) / (yhi - ylo) * ph

    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']
    s.append(f'<text class="acc-ptitle" x="0" y="14">{title}</text>')
    s.append(f'<text class="acc-atitle" x="0" y="34">{ytitle}</text>')
    for k in range(ylo, yhi + 1):
        s.append(f'<line class="acc-grid" x1="{left}" x2="{W - right}" y1="{Y(k):.1f}" y2="{Y(k):.1f}"/>')
        s.append(ylabel(left - 8, Y(k) + 4, k))
    for i, x in enumerate(xs):
        s.append(f'<line class="acc-grid" x1="{X(x):.1f}" x2="{X(x):.1f}" y1="{top}" y2="{top + ph}"/>')
        if i % label_every == 0:
            s.append(xlabels(X(x), top + ph + 18, i))
    s.append(f'<line class="acc-axis" x1="{left}" x2="{W - right}" y1="{top + ph}" y2="{top + ph}"/>')
    s.append(f'<text class="acc-atitle" x="{left + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">{xtitle}</text>')
    if refline:
        ry = Y(refline[0])
        s.append(f'<line class="acc-ref" x1="{left}" x2="{W - right}" y1="{ry:.1f}" y2="{ry:.1f}"/>')
        s.append(f'<text class="acc-reflabel" x="{W - right - 4}" y="{ry - 5:.1f}" text-anchor="end">{refline[1]}</text>')
    s.append(f'<line class="acc-hair" x1="0" x2="0" y1="{top}" y2="{top + ph}" visibility="hidden"/>')
    for i, ys in enumerate(series):
        pts = [(X(x), Y(y)) for x, y in zip(xs, ys) if y is not None]
        if len(pts) > 1:
            d = "M" + "L".join(f"{px:.1f} {py:.1f}" for px, py in pts)
            s.append(f'<path d="{d}" fill="none" stroke="{RAMP[i]}" stroke-width="2" '
                     'stroke-linejoin="round" stroke-linecap="round"/>')
    for i, ys in enumerate(series):
        for x, y in zip(xs, ys):
            if y is not None:
                s.append(marker(i, X(x), Y(y)))
    s.append("</svg>")
    tip = {"w": W, "top": top, "x": [round(X(x), 1) for x in xs], "title": tip_titles,
           "rows": [{"name": DERIV[LANG][i], "color": RAMP[i], "v": tips[i]} for i in range(len(series))]}
    return (f'<div class="acc-panel" data-tip="{html.escape(json.dumps(tip, ensure_ascii=False))}">'
            + "".join(s) + "</div>")


def ccdf_panels(panels):
    """Share of the samples with an error of at least 10^k, one panel per
    (title, [record of derivative order 0, 1, 2]); the panels share their axes."""
    ks = list(range(-20, -6))
    last = max(k for _, recs in panels for r in recs for k in ks if sum(r["hist"][k + 21:]))
    ks = [k for k in ks if k <= last + 1]
    ylo = math.floor(min(math.log10(1.0 / r["samples"]) for _, recs in panels for r in recs))
    labels = {0: "100%", -1: "10%", -2: "1%", -3: "0.1%", -4: "0.01%", -5: "0.001%", -6: "0.0001%",
              -7: "0.00001%", -8: "0.000001%"}
    out = []
    for title, recs in panels:
        series, tips = [], []
        for r in recs:
            n = r["samples"]
            counts = [sum(r["hist"][k + 21:]) for k in ks]
            series.append([math.log10(c / n) if c else None for c in counts])
            tips.append([T(f"{100.0 * c / n:.3g}% ({c:,} values)", f"{100.0 * c / n:.3g}%（{c:,} 個）")
                         if c else "0" for c in counts])
        out.append(panel(
            title, ks, lambda x, y, i: pow10(x, y, ks[i]), T("Absolute error", "絶対誤差"),
            T("Fraction of values with at least this error", "この誤差以上の値の割合"), series,
            ylo, 0,
            lambda x, y, k: f'<text class="acc-tick" x="{x:.1f}" y="{y:.1f}" text-anchor="end">{labels[k]}</text>',
            tips, [T("Error", "誤差") + f" ≥ 10{str(k).translate(SUP)}" for k in ks], label_every=2))
    return "".join(out)


def byl_panel(title, res, group, cls, ylo, yhi):
    """largest absolute error against the largest angular momentum of the tuple"""
    Ls = list(range(0, 7))
    series, tips = [], []
    for d in range(3):
        ys, ts = [], []
        for L in Ls:
            r = res.get(group, d, L, cls)
            ok = r is not None and r["max_abs"] > 0
            ys.append(math.log10(r["max_abs"]) if ok else None)
            ts.append(usci(r["max_abs"]) if ok else None)
        series.append(ys)
        tips.append(ts)
    return panel(
        title, Ls,
        lambda x, y, i: f'<text class="acc-tick" x="{x:.1f}" y="{y:.1f}" text-anchor="middle">{paren(i, AM[i])}</text>',
        T("Maximum angular momentum L in the tuple", "組の中で最大の角運動量 L"),
        T("Maximum absolute error", "最大絶対誤差"), series, ylo, yhi,
        lambda x, y, k: pow10(x, y, k, "end"), tips, [paren(f"L = {L}", AM[L]) for L in Ls],
        refline=(math.log10(2.220446049250313e-16),
                 T("Double-precision machine epsilon 2.2×10⁻¹⁶", "倍精度の計算機イプシロン 2.2×10⁻¹⁶")))


# The script that adds the crosshair and the tooltips to the line charts;
# @@COMMENT@@ is replaced by CHART_COMMENT in the language of the page.
CHART_COMMENT = {
    "en": "Crosshair and tooltips for the figures (all values also appear in the tables)",
    "ja": "図のクロスヘアとツールチップ（値はすべて表にもあります）",
}
CHART_SCRIPT = r"""
  <script>
  // @@COMMENT@@
  (() => {
    "use strict";
    for (const panel of document.querySelectorAll(".acc-panel[data-tip]")) {
      const tip = JSON.parse(panel.dataset.tip);
      const svg = panel.querySelector("svg");
      const hair = svg.querySelector(".acc-hair");
      const box = document.createElement("div");
      box.className = "acc-tip";
      box.setAttribute("role", "status");
      box.hidden = true;
      panel.append(box);
      let current = -1;
      const show = (i) => {
        current = i;
        hair.setAttribute("x1", tip.x[i]);
        hair.setAttribute("x2", tip.x[i]);
        hair.setAttribute("visibility", "visible");
        box.replaceChildren();
        const head = document.createElement("div");
        head.className = "acc-tip-title";
        head.textContent = tip.title[i];
        box.append(head);
        for (const row of tip.rows) {
          if (row.v[i] === null) continue;
          const line = document.createElement("div");
          line.className = "acc-tip-row";
          const key = document.createElement("span");
          key.className = "acc-tip-key";
          key.style.background = row.color;
          const value = document.createElement("strong");
          value.textContent = row.v[i];
          const name = document.createElement("span");
          name.textContent = row.name;
          line.append(key, value, name);
          box.append(line);
        }
        box.hidden = false;
        const scale = svg.getBoundingClientRect().width / tip.w;
        const x = tip.x[i] * scale;
        const right = x > svg.getBoundingClientRect().width * 0.55;
        box.style.top = `${tip.top * scale + 6}px`;
        box.style.left = right ? "" : `${x + 12}px`;
        box.style.right = right ? `${panel.getBoundingClientRect().width - x + 12}px` : "";
      };
      const hide = () => {
        box.hidden = true;
        hair.setAttribute("visibility", "hidden");
      };
      svg.addEventListener("pointermove", (event) => {
        const rect = svg.getBoundingClientRect();
        const x = (event.clientX - rect.left) * tip.w / rect.width;
        let best = 0;
        for (let i = 1; i < tip.x.length; ++i) {
          if (Math.abs(tip.x[i] - x) < Math.abs(tip.x[best] - x)) best = i;
        }
        if (best !== current || box.hidden) show(best);
      });
      svg.addEventListener("pointerleave", hide);
      svg.setAttribute("tabindex", "0");
      svg.addEventListener("focus", () => show(current < 0 ? tip.x.length - 1 : current));
      svg.addEventListener("blur", hide);
      svg.addEventListener("keydown", (event) => {
        const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
        if (step === 0) return;
        event.preventDefault();
        show(Math.min(tip.x.length - 1, Math.max(0, (current < 0 ? 0 : current) + step)));
      });
    }
  })();
  </script>"""


# ---------------------------------------------------------------------------
# Tables of the results
# ---------------------------------------------------------------------------

def byl_table(res, group, deriv, label):
    head = [
        [("L", 'rowspan="2"'),
         (T("Tuples with maximum angular momentum L (mix)", "最大の角運動量が L の組（mix）"),
          'colspan="6" class="acc-colgroup"'),
         (T("Tuples with all four shells of angular momentum L (top)", "4 つとも角運動量 L の組（top）"),
          'colspan="5" class="acc-colgroup"')],
        [N(T("Tuples", "組の数")), N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")),
         N(T("99th pct.", "99% 点")), N("RMS"), N(T("Rel. max", "相対・最大")),
         N(T("Tuples", "組の数")), N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")), N("RMS"),
         N(T("Rel. max", "相対・最大"))],
    ]
    rows = []
    for L in range(0, 7):
        m, t = res.get(group, deriv, L, "mix"), res.get(group, deriv, L, "top")
        if not m and not t:
            continue
        row = [("th", paren(L, AM[L]))]
        if m:
            row += [("num", num(m["tasks"])), ("num", num(m["samples"])), ("num", e(m["max_abs"])),
                    ("num", e(m["p99_abs"])), ("num", e(m["rms_abs"])), ("num", e(m["max_rel"]))]
        else:
            row += [("num", "—")] * 6
        if t:
            row += [("num", num(t["tasks"])), ("num", num(t["samples"])), ("num", e(t["max_abs"])),
                    ("num", e(t["rms_abs"])), ("num", e(t["max_rel"]))]
        else:
            row += [("num", "—")] * 5
        rows.append(row)
    m, t = res.get(group, deriv, -1, "mix"), res.get(group, deriv, -1, "top")
    rows.append([("th", T("All", "全体")), ("num", num(m["tasks"])), ("num", num(m["samples"])),
                 ("num", e(m["max_abs"])), ("num", e(m["p99_abs"])), ("num", e(m["rms_abs"])),
                 ("num", e(m["max_rel"])), ("num", num(t["tasks"])), ("num", num(t["samples"])),
                 ("num", e(t["max_abs"])), ("num", e(t["rms_abs"])), ("num", e(t["max_rel"]))])
    return table(head, rows, label, "acc-table acc-wide")


def hist_table(res):
    head = [[(T("Absolute error", "絶対誤差"), 'rowspan="2"'),
             (T("Real molecules and basis sets", "実在の分子と基底関数"), 'colspan="3" class="acc-colgroup"'),
             (T("Random shells", "ランダムなシェル"), 'colspan="3" class="acc-colgroup"')],
            [N(d) for d in DERIV[LANG]] * 2]
    recs = [res.both(g, d) for g in ("eri4", "rand") for d in range(3)]
    rows = []
    for b in range(15):
        if not any(r["hist"][b] for r in recs):
            continue
        if b == 0:
            name = T("Below 10<sup>−20</sup>", "10<sup>−20</sup> 未満")
        elif b == 14:
            name = T("10<sup>−7</sup> or more", "10<sup>−7</sup> 以上")
        else:
            name = T(f"10<sup>−{21 - b}</sup> to below 10<sup>−{20 - b}</sup>",
                     f"10<sup>−{21 - b}</sup> 以上 10<sup>−{20 - b}</sup> 未満")
        rows.append([("th", name)] + [
            ("num", paren(num(r["hist"][b]), share(r["hist"][b], r["samples"]))
             if r["hist"][b] else "0") for r in recs])
    rows.append([("th", T("Total", "合計"))] + [("num", num(r["samples"])) for r in recs])
    return table(head, rows, T("Distribution of the absolute error of four-center Coulomb integrals",
                               "4 中心クーロン積分の絶対誤差の分布"), "acc-table acc-wide acc-compact")


def system_table(res, group):
    head = [[(T("Molecule / basis set", "分子 / 基底関数"), 'rowspan="2"')]
            + [(d, 'colspan="3" class="acc-colgroup"') for d in DERIV[LANG]],
            [N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")), N(T("Rel. max", "相対・最大"))] * 3]
    rows = []
    for mol, basis in res.systems(group):
        row = [("th", cap(sysname(mol, basis)))]
        for d in range(3):
            r = res.both(group, d, mol=mol, basis=basis)
            row += [("num", num(r["samples"])), ("num", e(r["max_abs"])), ("num", e(r["max_rel"]))]
        rows.append(row)
    return table(head, rows, T("Errors by molecule and basis set", "分子と基底関数ごとの誤差"), "acc-table acc-wide")


def short_ref(s):
    """shorten a quadruple-precision scientific string while keeping its exponent"""
    if "e" in s:
        m, ex = s.split("e", 1)
        keep = 24 if m.startswith("-") else 23
        return html.escape(f"{m[:keep]}e{ex}")
    return html.escape(s[:26])


def worst_table(res, groups):
    head = [[T("Derivatives", "微分"), T("Molecule / basis set", "分子 / 基底関数"), T("Tuple", "組"),
             N(T("libaoint value", "libaoint の値")), N(T("Reference value (quadruple precision)", "参照値（4 倍精度）")),
             N(T("Absolute error", "絶対誤差")), N(T("Shell set maximum", "シェルセットの最大"))]]
    rows = []
    for group, gname in groups:
        for kind, kname in (("worst_abs", T("values with the largest absolute error", "絶対誤差が最大")),
                            ("worst_rel", T("values with the largest relative error", "相対誤差が最大"))):
            rows.append(("group", T(f"{gname}: {kname}", f"{gname}：{kname}の値"), 7))
            for d in range(3):
                w = parse_worst(res.both(group, d)[kind])
                rows.append([("th", DERIV[LANG][d]), ("nw", cap(sysname(w["mol"], w["basis"]))),
                             ("td", html.escape(w["quartet"]), 'class="acc-mono"'),
                             ("num", html.escape(w["value"])), ("num", short_ref(w["ref"])), ("num", e(w["err"])),
                             ("num", e(w["bmax"]))])
    return table(head, rows, T("Values with the largest errors", "誤差が最大だった値"), "acc-table acc-wide")


def screening_table(res):
    head = [[(T("Quantity", "対象"), 'rowspan="2"'), (T("Derivatives", "微分"), 'rowspan="2"'),
             (T("Tuples compared", "比べた組"), 'rowspan="2" class="num"'),
             (T("Default settings (Original)", "既定の設定（Original）"), 'colspan="4" class="acc-colgroup"'),
             ("Conservative", 'colspan="3" class="acc-colgroup"'),
             ("precision&nbsp;=&nbsp;0", 'class="acc-colgroup"')],
            [N(T("Tuples treated as 0", "0 とされた組")),
             N(T("Of which value<br>≥ 10<sup>−12</sup>", "うち値が<br>10<sup>−12</sup> 以上")),
             N(T("Largest<br>dropped value", "落とされた<br>値の最大")),
             N(T("Max error of<br>computed tuples", "計算した組の<br>誤差の最大")),
             N(T("Tuples treated as 0", "0 とされた組")), N(T("Largest<br>dropped value", "落とされた<br>値の最大")),
             N(T("Max error of<br>computed tuples", "計算した組の<br>誤差の最大")), N(T("Max error", "誤差の最大"))]]
    rows = []

    def add(name, recs_of):
        for d in range(3):
            r = recs_of(d)
            if not r:
                continue
            rows.append([("th", name), ("nw", DERIV[LANG][d]), ("num", num(r["tasks"])),
                         ("num", paren(num(r["def_screened_tasks"]), pct(r["def_screened_tasks"], r["tasks"]))),
                         ("num", num(r["def_dropped_ge"][2])),
                         ("num", e(r["def_max_dropped"])), ("num", e(r["def_max_kept"])),
                         ("num", paren(num(r["cons_screened_tasks"]), pct(r["cons_screened_tasks"], r["tasks"]))),
                         ("num", e(r["cons_max_dropped"])), ("num", e(r["cons_max_kept"])),
                         ("num", e(r["max_abs"]))])

    add(T("4-center (real molecules)", "4 中心（実在の分子）"), lambda d: res.both("eri4", d))
    add(T("4-center (random)", "4 中心（ランダム）"), lambda d: res.both("rand", d))
    add(T("3-center (P|cd)", "3 中心 (P|cd)"), lambda d: res.get("df", d, braket="xs_xx"))
    add(T("2-center (P|Q)", "2 中心 (P|Q)"), lambda d: res.get("df", d, braket="xs_xs"))
    add(T("10 other operators", "他の演算子 10 種"),
        lambda d: combine([res.get("ops", d, oper=o[0]) for o in OPS if res.get("ops", d, oper=o[0])]))
    return table(head, rows, T("Precision settings and quartet screening", "精度の設定と 4 つ組のスクリーニング"),
                 "acc-table acc-wide acc-compact")


def screening_l_table(res):
    """default settings, real molecules: by the largest angular momentum"""
    head = [[("L", 'rowspan="2"'), (T("Tuples compared", "比べた組"), 'rowspan="2" class="num"'),
             (T("Tuples treated as 0", "0 とされた組"), 'rowspan="2" class="num"'),
             (T("Of these, tuples whose largest compared value was at least",
                "そのうち、比べた値の最大が次の大きさ以上だった組"), 'colspan="4" class="acc-colgroup"'),
             (T("Largest dropped value", "落とされた値の最大"), 'rowspan="2" class="num"')],
            [N("10<sup>−16</sup>"), N("10<sup>−14</sup>"), N("10<sup>−12</sup>"), N("10<sup>−10</sup>")]]
    rows = []
    for d in range(3):
        rows.append(("group", DERIV[LANG][d], 8))
        for L in range(0, 7):
            r = res.both("eri4", d, L)
            if not r:
                continue
            rows.append([("th", paren(L, AM[L])), ("num", num(r["tasks"])),
                         ("num", paren(num(r["def_screened_tasks"]), pct(r["def_screened_tasks"], r["tasks"])))]
                        + [("num", num(n)) for n in r["def_dropped_ge"]]
                        + [("num", e(r["def_max_dropped"]))])
    return table(head, rows, T("Tuples treated as 0 with the default settings (by angular momentum)",
                               "既定の設定で 0 とされた組（角運動量ごと）"), "acc-table acc-wide")


def screening_system_table(res):
    head = [[T("Molecule / basis set", "分子 / 基底関数"), N(T("Tuples compared", "比べた組")),
             N(T("Treated as 0 by default", "既定で 0 とされた組")),
             N(T("Of which value ≥ 10<sup>−12</sup>", "うち値が 10<sup>−12</sup> 以上")),
             N(T("Largest value dropped by default", "既定で落とされた値の最大")),
             N(T("Largest value dropped by Conservative", "Conservative で落とされた値の最大"))]]
    rows = []
    for mol, basis in res.systems("eri4"):
        r = combine([x for d in range(3) for c in ("mix", "top")
                     for x in [res.get("eri4", d, -1, c, mol=mol, basis=basis)] if x])
        rows.append([("th", cap(sysname(mol, basis))), ("num", num(r["tasks"])),
                     ("num", paren(num(r["def_screened_tasks"]), pct(r["def_screened_tasks"], r["tasks"]))),
                     ("num", num(r["def_dropped_ge"][2])), ("num", e(r["def_max_dropped"])),
                     ("num", e(r["cons_max_dropped"]))])
    return table(head, rows, T("Quartet screening by molecule and basis set", "分子と基底関数ごとの 4 つ組のスクリーニング"),
                 "acc-table acc-wide")


def dropped_table(res):
    head = [[T("Derivatives", "微分"), T("Molecule / basis set", "分子 / 基底関数"), T("Tuple", "組"),
             N(T("Dropped value (reference value)", "落とされた値（参照値）")),
             N(T("libaoint value with precision = 0", "precision = 0 での libaoint の値"))]]
    rows = []
    for d in range(3):
        w = parse_worst(res.both("eri4", d)["worst_dropped"])
        rows.append([("th", DERIV[LANG][d]), ("nw", cap(sysname(w["mol"], w["basis"]))), ("td", html.escape(w["quartet"]), 'class="acc-mono"'),
                     ("num", short_ref(w["ref"])), ("num", html.escape(w["value"]))])
    return table(head, rows, T("Tuples with the largest values dropped by the default settings",
                               "既定の設定で落とされた値が最大だった組"), "acc-table acc-wide")


def range_table(res):
    """4-center Coulomb, real molecules: by groups of L"""
    groups = [(T("s, p and d only (L ≤ 2)", "s・p・d だけの組（L ≤ 2）"), 0, 2),
              (T("Containing f (L = 3)", "f を含む組（L = 3）"), 3, 3),
              (T("Containing g (L = 4)", "g を含む組（L = 4）"), 4, 4),
              (T("Containing h or i (L ≥ 5)", "h・i を含む組（L ≥ 5）"), 5, 6)]
    head = [[(T("Maximum angular momentum L in the tuple", "組の中で最大の角運動量 L"), 'rowspan="2"')] +
            [(d, 'colspan="3" class="acc-colgroup"') for d in DERIV[LANG]],
            [N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")), N(T("Rel. max", "相対・最大"))] * 3]
    rows = []
    for name, lo, hi in groups:
        row = [("th", name)]
        for d in range(3):
            r = combine([x for L in range(lo, hi + 1) for c in ("mix", "top")
                         for x in [res.get("eri4", d, L, c)] if x])
            row += ([("num", num(r["samples"])), ("num", e(r["max_abs"])), ("num", e(r["max_rel"]))]
                    if r else [("num", "—")] * 3)
        rows.append(row)
    row = [("th", T("All", "全体"))]
    for d in range(3):
        r = res.both("eri4", d)
        row += [("num", num(r["samples"])), ("num", e(r["max_abs"])), ("num", e(r["max_rel"]))]
    rows.append(row)
    return table(head, rows, T("Errors of four-center Coulomb integrals (by angular momentum range)",
                               "4 中心クーロン積分の誤差（角運動量の範囲ごと）"), "acc-table acc-wide")


def plain_table(rows_spec, label):
    """rows: (name, deriv text, record)"""
    head = [[T("Integral", "積分"), T("Derivatives", "微分"), N(T("Tuples", "組の数")), N(T("Values", "値の数")),
             N(T("Largest value", "値の最大")), N(T("Abs. max", "絶対・最大")), N(T("99th pct.", "99% 点")), N("RMS"),
             N(T("Rel. max", "相対・最大")), N(T("Rel. 99th pct.", "相対・99% 点"))]]
    rows = []
    for name, dname, r in rows_spec:
        if isinstance(name, tuple):
            rows.append(name)
            continue
        rows.append([("th", name), ("nw", dname), ("num", num(r["tasks"])), ("num", num(r["samples"])),
                     ("num", val(r["max_value"])), ("num", e(r["max_abs"])),
                     ("num", e(r.get("p99_abs"))), ("num", e(r["rms_abs"])),
                     ("num", e(r["max_rel"])), ("num", e(r.get("p99_rel")))])
    return table(head, rows, label, "acc-table acc-wide")


def generic_byl(res, group, kinds, label):
    """max absolute error by L: kinds = [(column name, kwargs)]"""
    head = [[("L", 'rowspan="2"')] + [(k[0], 'colspan="3" class="acc-colgroup"') for k in kinds],
            [N(d) for d in DERIV[LANG]] * len(kinds)]
    rows = []
    for L in range(0, 8):
        cells, any_ = [("th", paren(L, AM[L]))], False
        for _, kw in kinds:
            for d in range(3):
                r = res.get(group, d, L, **kw)
                any_ = any_ or r is not None
                cells.append(("num", e(r["max_abs"]) if r else "—"))
        if any_:
            rows.append(cells)
    return table(head, rows, label, "acc-table acc-wide")


# ---------------------------------------------------------------------------
# The cause of the growth of the error with the angular momentum
# (benchmarks/accuracy_cause, docs/accuracy/cause.jsonl)
# ---------------------------------------------------------------------------

EPS = 2.220446049250313e-16
# default path (Direct Rys) and general McMurchie-Davidson path: two
# categories (dataviz validator, white chart surface), also told apart by the
# shape of the mark
PATH_COLORS = ["#b4541f", "#0b8a7a"]
PATH_NAMES = {
    "en": ["Default path (Direct Rys)", "General MD path"],
    "ja": ["既定の経路（Direct Rys）", "一般 MD 経路"],
}


class Cause:
    """The output of benchmarks/accuracy_cause."""

    # the fields of one element of a "path" record
    ERR, EXACT, NOISY, GENERAL, DIFFUSE, TIGHT, SUM_ABS = 2, 3, 4, 5, 6, 7, 8

    def __init__(self, path):
        self.roots, self.paths, self.transfer, self.timing = [], [], [], []
        self.roots_reference, self.run = None, None
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["type"] == "roots":
                self.roots.append(r)
            elif r["type"] == "path":
                self.paths.append(r)
            elif r["type"] == "transfer":
                self.transfer.append(r)
            elif r["type"] == "timing":
                self.timing.append(r)
            elif r["type"] == "roots_reference":
                self.roots_reference = r
            elif r["type"] == "run":
                self.run = r

    def stratum(self, cls, L):
        return [r for r in self.paths if r["cls"] == cls and r["L"] == L]

    def cases(self, kind, deriv, l, ea, R):
        """the records of one case of the controlled test, order ab then ba"""
        out = [r for r in self.transfer
               if (r["kind"], r["deriv"], r["l"], r["ea"], r["R"]) == (kind, deriv, l, ea, R)]
        return sorted(out, key=lambda r: r["order"])


def rms(xs):
    xs = list(xs)
    return math.sqrt(sum(x * x for x in xs) / len(xs)) if xs else 0.0


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def mult(x):
    """a multiple of the machine epsilon"""
    if x is None:
        return "—"
    if x < 9.95:
        return f"{x:.1f}"
    if x < 999.5:
        return f"{x:.0f}"
    return e(x)


def mult_p(x):
    """the same in prose"""
    return mult(x) if x < 999.5 else sci(x)


def plain(x):
    """the same as plain text (tooltips)"""
    return mult(x) if x < 999.5 else usci(x)


def reorderable(r):
    """a pair of the quartet has two centres and two different exponents"""
    return ((r["dAB"] > 0 and r["e"][0] != r["e"][1]) or (r["dCD"] > 0 and r["e"][2] != r["e"][3]))


def quartet_rel(r, i):
    """largest error of the compared values of a quartet, relative to the largest value of the set"""
    return max(x[i] for x in r["elements"]) / r["bmax"]


def top_name(L):
    return f"({AM[L] * 2}|{AM[L] * 2})"


def cause_roots_table(c):
    head = [[(T("Number of roots N", "根の数 N"), 'rowspan="2"'),
             (T("Number of T values", "T の数"), 'rowspan="2" class="num"'),
             (T("Roots t²", "根 t²"), 'colspan="2" class="acc-colgroup"'),
             (T("Weights", "重み"), 'colspan="2" class="acc-colgroup"')],
            [N(T("Rel. error, max", "相対誤差・最大")), N("RMS"), N(T("Rel. error, max", "相対誤差・最大")), N("RMS")]]
    rows = [[("th", str(r["N"])), ("num", num(r["T_values"])), ("num", e(r["max_root"])),
             ("num", e(r["rms_root"])), ("num", e(r["max_weight"])), ("num", e(r["rms_weight"]))]
            for r in sorted(c.roots, key=lambda r: r["N"])]
    return table(head, rows, T("Errors of the Rys quadrature roots and weights", "Rys 求積の根と重みの誤差"), "acc-table")


def cause_paths_table(c):
    head = [[(T("Tuple", "組"), 'rowspan="2"'), (T("Tuples", "組の数"), 'rowspan="2" class="num"'),
             (T("Of which Rys", "うち Rys 求積"), 'rowspan="2" class="num"'),
             (T("Values", "値の数"), 'rowspan="2" class="num"'),
             (T("Default path", "既定の経路"), 'colspan="2" class="acc-colgroup"'),
             (T("Exact roots and weights", "根と重みを正確な値に"), 'colspan="2" class="acc-colgroup"'),
             (T("General MD path", "一般 MD 経路"), 'colspan="2" class="acc-colgroup"')],
            [N(T("Max", "最大")), N("RMS")] * 3]
    rows = []
    for cls, name in (("top", T("Tuples with all four shells of angular momentum L (top)", "4 つとも角運動量 L の組（top）")),
                      ("mix", T("Tuples with maximum angular momentum L (mix)", "最大の角運動量が L の組（mix）"))):
        rows.append(("group", name, 10))
        for L in range(2, 7):
            v = c.stratum(cls, L)
            if not v:
                continue
            els = [x for r in v for x in r["elements"]]
            row = [("th", top_name(L) if cls == "top" else paren(f"L = {L}", AM[L])), ("num", num(len(v))),
                   ("num", num(sum(1 for r in v if r["rys"] > 0))), ("num", num(len(els)))]
            for i in (Cause.ERR, Cause.EXACT, Cause.GENERAL):
                row += [("num", e(max(x[i] for x in els))), ("num", e(rms(x[i] for x in els)))]
            rows.append(row)
    return table(head, rows, T("Absolute errors when the same values are computed in three ways",
                               "同じ値を 3 通りに計算したときの絶対誤差"), "acc-table acc-wide acc-compact")


BMAX_MIN = 1e-10  # relative errors are compared for shell sets at least this large


def cause_distance_table(c):
    head = [[(T("Tuple", "組"), 'rowspan="2"'), (T("Pairs on different atoms", "別々の原子にある対"), 'rowspan="2"'),
             (T("Tuples", "組の数"), 'rowspan="2" class="num"'),
             (T("Default path", "既定の経路"), 'colspan="2" class="acc-colgroup"'),
             (T("General MD path", "一般 MD 経路"), 'colspan="2" class="acc-colgroup"')],
            [N(T("Median", "中央値")), N(T("Max", "最大"))] * 2]
    names = T(["None (each pair on a single atom)", "One pair only", "Both pairs"],
              ["なし（両方の対が 1 つの原子の上）", "片方の対だけ", "両方の対"])
    rows = []
    for L in range(2, 7):
        for ns in range(3):
            v = [r for r in c.stratum("top", L)
                 if (r["dAB"] > 0) + (r["dCD"] > 0) == ns and r["bmax"] >= BMAX_MIN]
            if not v:
                continue
            row = [("th", top_name(L)), names[ns], ("num", num(len(v)))]
            for i in (Cause.ERR, Cause.GENERAL):
                rel = [quartet_rel(r, i) for r in v]
                row += [("num", e(median(rel))), ("num", e(max(rel)))]
            rows.append(row)
    return table(head, rows, T("Relative error and whether the two centers of a pair are apart",
                               "対の 2 つの中心が離れているかどうかと相対誤差"), "acc-table")


def cause_order_table(c):
    head = [[(T("Tuple", "組"), 'rowspan="2"'), (T("Tuples", "組の数"), 'rowspan="2" class="num"'),
             (T("Values", "値の数"), 'rowspan="2" class="num"'),
             (T("Tight shell first", "鋭い方を先に"), 'colspan="2" class="acc-colgroup"'),
             (T("Diffuse shell first", "広がった方を先に"), 'colspan="2" class="acc-colgroup"'),
             (T("General MD path", "一般 MD 経路"), 'colspan="2" class="acc-colgroup"')],
            [N(T("Max", "最大")), N("RMS")] * 3]
    rows = []
    for L in range(2, 7):
        v = [r for r in c.stratum("top", L) if reorderable(r)]
        if not v:
            continue
        els = [x for r in v for x in r["elements"]]
        row = [("th", top_name(L)), ("num", num(len(v))), ("num", num(len(els)))]
        for i in (Cause.TIGHT, Cause.DIFFUSE, Cause.GENERAL):
            row += [("num", e(max(x[i] for x in els))), ("num", e(rms(x[i] for x in els)))]
        rows.append(row)
    return table(head, rows, T("Order within a pair and absolute error", "対の中の順序と絶対誤差"), "acc-table acc-compact")


TRANSFER_CASES = [(1, 0.0), (1, 0.5), (1, 1.0), (1, 2.0), (1, 3.0), (1, 4.0), (1, 6.0),
                  (3, 3.0), (9, 3.0), (27, 3.0)]


def transfer_rows(c, kind, deriv, l):
    """(exponent ratio, R, name of the first shell, records) of the controlled test: one row per
    case for equal exponents (the worse of the two orders), one per order otherwise"""
    out = []
    for ea, R in TRANSFER_CASES:
        recs = c.cases(kind, deriv, l, ea, R)
        if not recs:
            continue
        if ea == 1:
            out.append((ea, R, "—", [max(recs, key=lambda r: r["err"])]))
        else:
            for r in recs:
                out.append((ea, R, paren(T("Tight", "鋭い方"), "a") if r["order"] == "ab"
                            else paren(T("Diffuse", "広がった方"), "b"), [r]))
    return out


def in_eps(r, key="err"):
    if r[key] is None or r["ref_max"] == 0:
        return None
    return r[key] / r["ref_max"] / EPS


def cause_transfer_table(c):
    ls = [4, 5, 6]
    head = [[(T("Exponents a : b", "指数 a : b"), 'rowspan="2"'), (T("Distance R", "距離 R"), 'rowspan="2" class="num"'),
             (T("Shell placed first", "先に置くシェル"), 'rowspan="2"')]
            + [(paren(f"ℓ = {l}", AM[l]), 'colspan="3" class="acc-colgroup"') for l in ls],
            [N(T("Estimated K", "見積もり K")), N(T("Default path", "既定の経路")), N(T("General MD", "一般 MD"))] * len(ls)]
    per_l = [transfer_rows(c, "quad", 0, l) for l in ls]
    rows = []
    for k, (ea, R, first, _) in enumerate(per_l[0]):
        row = [("th", f"{ea:g} : 1"), ("num", f"{R:g}"), first]
        for rows_l in per_l:
            r = rows_l[k][3][0]
            row += [("num", e(r["K"])), ("num", mult(in_eps(r))), ("num", mult(in_eps(r, "err_general")))]
        rows.append(row)
    return table(head, rows, T("Control experiment: estimated amplification factor and actual error",
                               "対照実験：見積もった増幅率と実際の誤差"), "acc-table acc-wide acc-compact")


def cause_deriv_table(c):
    ls = [4, 5]
    head = [[(T("Exponents a : b", "指数 a : b"), 'rowspan="2"'), (T("Distance R", "距離 R"), 'rowspan="2" class="num"'),
             (T("Shell placed first", "先に置くシェル"), 'rowspan="2"')]
            + [(paren(f"ℓ = {l}", AM[l]), 'colspan="2" class="acc-colgroup"') for l in ls],
            [N(DERIV[LANG][0]), N(DERIV[LANG][1])] * len(ls)]
    per_l = [(transfer_rows(c, "quad", 0, l), transfer_rows(c, "quad", 1, l)) for l in ls]
    rows = []
    for k, (ea, R, first, _) in enumerate(per_l[0][0]):
        if R == 0:  # all four shells on one center: the first derivatives vanish
            continue
        row = [("th", f"{ea:g} : 1"), ("num", f"{R:g}"), first]
        for d0, d1 in per_l:
            row += [("num", mult(in_eps(d0[k][3][0]))), ("num", mult(in_eps(d1[k][3][0])))]
        rows.append(row)
    return table(head, rows, T("Control experiment: errors of the integral values and first derivatives",
                               "対照実験：積分値と 1 次微分の誤差"), "acc-table acc-compact")


def path_marker(i, x, y, r=3.5):
    ring = 'stroke="#ffffff" stroke-width="1"'
    if i == 0:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{PATH_COLORS[0]}" {ring}/>'
    return (f'<rect x="{x - r + 0.3:.1f}" y="{y - r + 0.3:.1f}" width="{2 * r - 0.6:.1f}" '
            f'height="{2 * r - 0.6:.1f}" fill="{PATH_COLORS[1]}" {ring}/>')


def cause_timing_table(c):
    head = [[T("Tuple", "組"), N(T("Tuples", "組の数")), N(PATH_NAMES[LANG][0]), N(PATH_NAMES[LANG][1]),
             N(T("Time ratio (general MD ÷ Direct Rys)", "時間比（一般 MD ÷ Direct Rys）"))]]
    rows = []
    for t in sorted(c.timing, key=lambda r: r["L"]):
        ratio = t["general_us"] / t["default_us"]
        rows.append([("th", top_name(t["L"])), ("num", num(t["quartets"])),
                     ("num", f'{t["default_us"]:,.1f} μs'), ("num", f'{t["general_us"]:,.1f} μs'),
                     ("num", T(f"{ratio:.1f}×", f"{ratio:.1f} 倍"))])
    return table(head, rows, T("Computation time per tuple (benzene / cc-pV6Z, one thread)",
                               "1 組あたりの計算時間（ベンゼン / cc-pV6Z、1 スレッド）"), "acc-table acc-compact")


def cause_transfer_figure(c):
    """Measured error against the estimated HRR amplification, every case of the controlled test
    that the default path computed by Rys quadrature (integrals)."""
    pts = [r for r in c.transfer if r["deriv"] == 0 and r["rys"] > 0 and r["ref_max"] > 0]
    W, H = 600, 404
    left, right, top, bottom = 52, 22, 40, 46
    pw, ph = W - left - right, H - top - bottom
    xhi = 3 * math.ceil(max(math.log10(r["K"]) for r in pts) / 3)
    max_measured = max(max(in_eps(r) or 0.0, in_eps(r, "err_general") or 0.0) for r in pts)
    yhi = max(9, 3 * math.ceil(math.log10(max(10.0, max_measured)) / 3))
    ylo = -1

    def X(k):
        return left + k / xhi * pw

    def Y(v):
        return top + (yhi - v) / (yhi - ylo) * ph

    def logy(v):
        return max(ylo, math.log10(v)) if v and v > 0 else ylo

    title = T("Amplification factor K if horizontal transfer were used, and the actual error (control experiment)",
              "水平移送を使った場合の増幅率 K と実際の誤差（対照実験）")
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">',
         f'<text class="acc-atitle" x="0" y="14">{T("Error ÷ machine epsilon", "誤差 ÷ 計算機イプシロン")}</text>']
    for k in range(0, yhi + 1, 3):
        s.append(f'<line class="acc-grid" x1="{left}" x2="{W - right}" y1="{Y(k):.1f}" y2="{Y(k):.1f}"/>')
        s.append(pow10(left - 8, Y(k) + 4, k, "end"))
    for k in range(0, xhi + 1, 3):
        s.append(f'<line class="acc-grid" x1="{X(k):.1f}" x2="{X(k):.1f}" y1="{top}" y2="{top + ph}"/>')
        s.append(pow10(X(k), top + ph + 18, k))
    s.append(f'<line class="acc-axis" x1="{left}" x2="{W - right}" y1="{top + ph}" y2="{top + ph}"/>')
    s.append(f'<text class="acc-atitle" x="{left + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">'
             + T("Estimated amplification factor K if horizontal transfer were used",
                 "水平移送を使った場合の見積もり増幅率 K") + "</text>")
    d = min(xhi, yhi)
    s.append(f'<line class="acc-ref" x1="{X(0):.1f}" y1="{Y(0):.1f}" x2="{X(d):.1f}" y2="{Y(d):.1f}"/>')
    s.append(f'<text class="acc-reflabel" x="{X(d) - 8:.1f}" y="{Y(d) + 4:.1f}" text-anchor="end">'
             + T("Error = K × epsilon", "誤差 = K × イプシロン") + "</text>")
    for i, key in ((1, "err_general"), (0, "err")):
        for r in pts:
            kind = {"pair": "({} {}|s s)", "quad": "({0} {1}|{0} {1})"}[r["kind"]].format(*r["order"])
            name = PATH_NAMES[LANG][i]
            # the two parts are separated by an em space (English) or an
            # ideographic space (Japanese)
            tip = T(f'{kind}, ℓ = {r["l"]}, exponents a : b = {r["ea"]:g} : {r["eb"]:g}, R = {r["R"]:g}\u2003'
                    f'{name[0].lower() + name[1:]}: estimated K = {plain(r["K"])}, '
                    f'error = {plain(in_eps(r, key))} × epsilon',
                    f'{kind}、ℓ = {r["l"]}、指数 a : b = {r["ea"]:g} : {r["eb"]:g}、R = {r["R"]:g}\u3000'
                    f'{name}：見積もり K = {plain(r["K"])}、誤差 = イプシロンの {plain(in_eps(r, key))} 倍')
            s.append(f'<g><title>{html.escape(tip)}</title>'
                     f'{path_marker(i, X(math.log10(r["K"])), Y(logy(in_eps(r, key))))}</g>')
    s.append("</svg>")
    keys = "".join(
        '<span class="acc-key"><svg viewBox="0 0 12 12" aria-hidden="true" style="width:0.75rem">'
        f'{path_marker(i, 6, 6, 4.5)}</svg>{name}</span>' for i, name in enumerate(PATH_NAMES[LANG]))
    caption = T(
        f"<strong>Figure 3. {title}.</strong> "
        f"These are the {len(pts)} cases of the control experiment that the default path computed by Rys quadrature (integral values). "
        "Each point is one shell set; the vertical axis is the maximum absolute error of the values compared, divided by the largest reference value "
        "and then by machine epsilon (2.2 × 10<sup>−16</sup>) (both axes are logarithmic). "
        "The diagonal dashed line shows the upper bound on the error estimated for the case where the subtraction of horizontal transfer is used (K × epsilon). "
        "Hover over a point to see its conditions. The main values are given in Table 6-5.",
        f"<strong>図 3　{title}。</strong>"
        f"対照実験のうち、既定の経路が Rys 求積で計算した {len(pts)} 通りです（積分値）。点 1 つが 1 つのシェルセットで、"
        "縦軸は、比べた値の絶対誤差の最大を参照値の最大で割り、さらに計算機イプシロン（2.2 × 10<sup>−16</sup>）で割った値です（両軸とも対数）。"
        "斜めの破線は、水平移送の引き算を使った場合に見積もられる誤差の上限（K × イプシロン）を表します。点にポインタを合わせると条件が表示されます。主な値は表 6-5 にあります。")
    return (
        '<figure class="acc-figure">'
        f'<figcaption>{caption}</figcaption>'
        f'<div class="acc-legend">{keys}</div>'
        '<div class="acc-panels acc-panels-single"><div class="acc-panel">' + "".join(s) + "</div></div></figure>")


def cause_section(c, res):
    C = Cause
    top6 = c.stratum("top", 6)
    els6 = [x for r in top6 for x in r["elements"]]
    def6, gen6 = max(x[C.ERR] for x in els6), max(x[C.GENERAL] for x in els6)
    all_els = [x for r in c.paths for x in r["elements"]]
    def_max = max(x[C.ERR] for x in all_els)
    gen_max = max(x[C.GENERAL] for x in all_els)
    rys_general = sum(1 for r in c.paths if r["rys_general"] > 0) + \
        sum(1 for r in c.transfer if r["rys_general"] > 0)
    n_rys = sum(1 for r in c.paths if r["rys"] > 0)
    g_all = [r for r in c.paths if max(r["l"]) >= 4]
    g_rys = sum(1 for r in g_all if r["rys"] > 0)
    low = [r for r in c.paths if max(r["l"]) <= 3]
    low_rys = sum(1 for r in low if r["rys"] > 0)

    # roots
    root_max = max(r["max_root"] for r in c.roots)
    weight_max = max(r["max_weight"] for r in c.roots)
    weight_rms = max(r["rms_weight"] for r in c.roots)
    root_rms = max(r["rms_root"] for r in c.roots)
    root_values = sum(r["values"] for r in c.roots)

    # noise in the roots: median relative error of the (ii|ii) quartets
    big6 = [r for r in top6 if r["bmax"] >= BMAX_MIN]
    med6 = [median(quartet_rel(r, i) for r in big6) for i in (C.ERR, C.EXACT, C.NOISY, C.GENERAL)]

    # cancellation in the Cartesian -> solid-harmonic transformation
    kappa = sorted(x[C.SUM_ABS] / r["bmax"] for r in top6 if r["bmax"] > 0 for x in r["elements"]
                   if x[C.SUM_ABS] > 0)
    rel6 = max(quartet_rel(r, C.ERR) for r in big6)
    rel6_general = max(quartet_rel(r, C.GENERAL) for r in big6)

    # distance
    def by_pairs(L, ns, i, f):
        v = [quartet_rel(r, i) for r in c.stratum("top", L)
             if (r["dAB"] > 0) + (r["dCD"] > 0) == ns and r["bmax"] >= BMAX_MIN]
        return f(v)

    # order
    ord_rows = {}
    for L in range(2, 7):
        els = [x for r in c.stratum("top", L) if reorderable(r) for x in r["elements"]]
        if els:
            ord_rows[L] = [rms(x[i] for x in els) for i in (C.TIGHT, C.DIFFUSE, C.GENERAL)]
    ord_ratio_max = max(max(v[0] / v[1], v[1] / v[0]) for v in ord_rows.values())

    # the controlled test
    def one(kind, deriv, l, ea, R, order=None):
        recs = c.cases(kind, deriv, l, ea, R)
        if order is None:
            return max(recs, key=lambda r: r["err"])
        return [r for r in recs if r["order"] == order][0]

    eq = {R: one("quad", 0, 6, 1, R) for R in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0)}
    eq_peak = max(eq.values(), key=in_eps)
    t9a, t9b = one("quad", 0, 6, 9, 3.0, "ab"), one("quad", 0, 6, 9, 3.0, "ba")
    t27a, t27b = one("quad", 0, 6, 27, 3.0, "ab"), one("quad", 0, 6, 27, 3.0, "ba")
    rys_pts = [r for r in c.transfer if r["deriv"] == 0 and r["rys"] > 0 and r["ref_max"] > 0]
    def_tr = max(in_eps(r) for r in rys_pts)
    quad_tr = max(in_eps(r) for r in rys_pts if r["kind"] == "quad")
    gen_tr = max(in_eps(r, "err_general") for r in rys_pts)
    exact_ratio = sorted(r["err_exact_roots"] / r["err"] for r in rys_pts if r["err"] > 0)
    d1 = [r for r in c.transfer if r["deriv"] == 1 and r["kind"] == "quad" and r["ref_max"] > 0]
    d1_eq = max(in_eps(r) for r in d1 if r["ea"] == 1 and r["l"] == 5)
    d1_uneq = max(in_eps(r) for r in d1 if r["ea"] != 1)
    d0_uneq = max(in_eps(r) for r in c.transfer
                  if r["deriv"] == 0 and r["kind"] == "quad" and r["ea"] != 1 and r["l"] <= 5)
    d1_pair = max((r for r in c.transfer if r["deriv"] == 1 and r["kind"] == "pair" and r["ea"] != 1
                   and r["ref_max"] > 0), key=in_eps)
    d1_first = (T("tight shell a", "鋭い a") if d1_pair["order"] == "ab"
                else T("diffuse shell b", "広がった b"))
    d1_all = [r for r in c.transfer if r["deriv"] == 1]
    d1_not_rys = sorted({(r["kind"], r["l"]) for r in d1_all if r["rys"] == 0})
    d1_not_rys_text = T(", ", "、").join(("({0} {0}|s s)" if k == "pair" else "({0} {0}|{0} {0})").format(AM[l])
                                         for k, l in d1_not_rys)
    slow = [t["general_us"] / t["default_us"] for t in c.timing]
    t6 = [t for t in c.timing if t["L"] == 6][0]
    k6 = 3.0 ** 12

    # checked with accuracy_q128 --inspect benzene/cc-pv6z 188,54,188,54 and 54,188,54,188
    hh_example = T(
        "For example, among the (hh|hh) tuples of benzene / cc-pV6Z, take the one whose bra and ket are both the pair "
        "of an h-type function on a hydrogen atom (exponent 2.653) and an h-type function on a carbon atom 4.07 bohr away "
        "(exponent 0.8511): the maximum absolute error was 5.5 × 10<sup>−19</sup> with the hydrogen function placed first "
        "and 1.1 × 10<sup>−18</sup> with the carbon function placed first (both at the level of rounding error relative to "
        "the largest value, 2.3 × 10<sup>−4</sup>) "
        "(<code>--inspect benzene/cc-pv6z 188,54,188,54</code> and <code>54,188,54,188</code>).",
        "たとえばベンゼン / cc-pV6Z の (hh|hh) のうち、水素原子の h 型関数（指数 2.653）と、そこから 4.07 bohr 離れた炭素原子の h 型関数（指数 0.8511）の対を"
        "ブラとケットの両方に持つ組では、水素の関数を先に置いたときの最大絶対誤差は 5.5 × 10<sup>−19</sup>、"
        "炭素の関数を先に置いたときは 1.1 × 10<sup>−18</sup>（最大値 2.3 × 10<sup>−4</sup> に対してどちらも丸め誤差の水準）でした"
        "（<code>--inspect benzene/cc-pv6z 188,54,188,54</code> と <code>54,188,54,188</code>）。")

    def li(*items):
        return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"

    # the section in English, then in Japanese
    return T(f"""
    <section class="wrap section" id="cause" aria-labelledby="cause-title">
      <h2 class="section-title" id="cause-title"><span class="sec-num">06</span>Verification of the Direct Rys path at high angular momentum</h2>
      <div class="prose acc-prose">
        <p>For the Direct Rys path, which is used for tuples containing shells of g type or higher and for some tuples up to f type, the diagnostic program <code>benchmarks/accuracy_cause.cpp</code> was used to examine the roots and weights of the Rys quadrature, the comparison with the independent general MD path, and the dependence on the distance between centers, the order of the shells, and extreme exponent ratios. The conclusions are as follows.</p>
        {li(
            "<strong>The Direct Rys path uses a direct four-center Obara–Saika vertical recurrence relation, without the subtraction of horizontal transfer.</strong> It does not use horizontal transfer (HRR), which first collects the angular momentum of a shell pair (ab| on one of its centers and then moves it by subtraction. "
            "Instead it raises the angular momentum on all four centers simultaneously, so cancellation is not amplified even for pairs whose centers are far apart.",
            f"<strong>The accuracy is equal to or better than that of the independent general MD path.</strong> For (ii|ii) of benzene and ethanol (cc-pV6Z), the maximum absolute error was {sci(gen6)} for the general MD path and {sci(def6)} for the default Direct Rys path (Table 6-2).",
            "<strong>The roots and weights of the Rys quadrature are accurate to the level of rounding error.</strong> Replacing them with roots and weights correctly rounded from quadruple precision does not change the level of the error, and the remaining error can be explained within the rounding error of the linear combination into real spherical harmonics.",
            f"<strong>The error does not depend on the distance between the two centers of a pair, on the exponent ratio, or on the order of the shells.</strong> Swapping the order of the shells in pairs with different exponents on different atoms changes the RMS error by a factor of at most {ord_ratio_max:.2f} (Table 6-4), and the path keeps to the level of rounding error even in the control experiment with an exponent ratio of 27 : 1, while computing {min(slow):.1f} to {max(slow):.1f} times faster than the general MD path.",
        )}
        <h3>Three computation paths</h3>
        <p>libaoint computes four-center Coulomb integrals by one of the following three paths, chosen for each shell tuple (<code>src/engine/eri_quartet.cpp</code>).</p>
        {li(
            "<strong>PH+MD:</strong> Kernels generated by symbolically expanding the formulas of the Ishimura–Nagase method, which combines the Pople–Hehre coordinate rotation with the McMurchie–Davidson method "
            "(<em>Theor. Chem. Acc.</em> <strong>120</strong>, 185–189 (2008), DOI: <a href=\"https://doi.org/10.1007/s00214-007-0295-5\">10.1007/s00214-007-0295-5</a>). "
            "Used for tuples of low angular momentum.",
            "<strong>Direct Rys:</strong> Rys quadrature. All tuples containing shells of g type or higher take this path; tuples up to f type are computed by whichever of PH+MD and Direct Rys has the smaller estimated cost (non-coplanar uncontracted tuples of p and d shells also take Direct Rys).",
            "<strong>General MD path:</strong> A general implementation of the McMurchie–Davidson method, intended for operators other than Coulomb.",
        )}
        <p>The general MD path can also compute Coulomb integrals: giving the operator <code>cgtg_x_coulomb</code> a single Gaussian with exponent 0 and coefficient 1 makes the kernel exp(−0·<var>r</var>²) / <var>r</var> = 1 / <var>r</var>.
          This makes it possible to compute the same integral with two double-precision implementations whose recurrences are entirely different, and to compare them.
          Which tuples were computed by Rys quadrature was determined from the number of calls to the function that finds the Rys quadrature roots. Of the {num(len(c.paths))} tuples examined, {num(n_rys)} were computed by Rys quadrature on the default path
          (all {num(g_rys)} of the {num(len(g_all))} tuples containing shells of g type or higher, and {num(low_rys)} of the {num(len(low))} tuples up to f type), and {"none" if rys_general == 0 else num(rys_general)} on the general MD path.</p>
        <h3>Check 1: the Rys quadrature roots and weights are accurate</h3>
        <p>The Rys quadrature roots t² and weights were computed in quadruple precision (<code>tests/reference_rys.hpp</code>; by a method different from the library's interpolation tables, agreeing with the moments of the Boys function to {sci(c.roots_reference["max_moment_error"])} in relative terms) and compared with the library's values.
          For each number of roots N = 1 to 13, {num(c.roots[0]["T_values"])} values of T were chosen, and {num(root_values)} roots and weights in total were compared; the relative error was at most {sci(root_max)} for the roots (RMS at most {sci(root_rms)})
          and at most {sci(weight_max)} for the weights (RMS at most {sci(weight_rms)}). This is within a few times to a few tens of times the limit of what double precision can represent ({sci(EPS / 2)}).</p>
      </div>
      <details class="acc-details">
        <summary>View the errors of the roots and weights by N as a table</summary>
        <h3 class="acc-caption">Table 6-1. Errors of the Rys quadrature roots and weights (relative difference from the quadruple-precision values)</h3>
        {cause_roots_table(c)}
      </details>
      <div class="prose acc-prose">
        <h3>Check 2: comparison of the default path, exact roots, and the general MD path</h3>
        <p>Shell tuples were selected from benzene and ethanol (cc-pV6Z) in the same way as in Section 05, and for each tuple four values (the value of largest magnitude and three chosen at random) were computed in the following three ways and compared with the reference values.</p>
        {li(
            "<strong>Default path:</strong> The path that the library selects, as is.",
            "<strong>Exact roots and weights:</strong> The default path is kept, and only the roots and weights of the Rys quadrature are replaced with values computed in quadruple precision and rounded to double precision (the functions are replaced at link time).",
            "<strong>General MD path:</strong> The Coulomb integrals are computed on the general MD path by the method described above.",
        )}
        <p>Over all the values examined, the absolute error was at most {sci(def_max)} for the default path and at most {sci(gen_max)} for the general MD path.
          Replacing the roots and weights with values rounded from quadruple precision does not change the level of the error, and for (ii|ii), against a maximum of {sci(gen6)} for the general MD path, the default path is in fact smaller, at a maximum of {sci(def6)}.</p>
      </div>
      <h3 class="acc-caption">Table 6-2. Absolute errors when the same values are computed in three ways (benzene and ethanol, cc-pV6Z)</h3>
      {cause_paths_table(c)}
      <div class="integral-notes">
        <p>“Of which Rys” is the number of tuples that the default path computed by Rys quadrature. The number of (ii|ii) tuples is small because each carbon and oxygen atom has only one i-type shell (hydrogen has none), which limits the tuples that can be selected.
          An experiment that randomly changes the roots and weights within the last bit was also carried out. The median relative error per (ii|ii) tuple was {sci(med6[0])} for the default path, {sci(med6[1])} with exact roots and weights, {sci(med6[2])} with the random changes, and {sci(med6[3])} for the general MD path.</p>
      </div>
      <div class="prose acc-prose">
        <h3>Check 3: the error is consistent with the condition number of the transformation to spherical harmonics</h3>
        <p>Shells of d type and higher are spherical-harmonic shells, whose values are formed as linear combinations of Cartesian components. Terms of opposite sign offset each other, so a slight cancellation occurs here as well.
          Measuring its size by how many times larger the sum of the absolute values of the terms is than the largest value in the shell set gives a median of {kappa[len(kappa) // 2]:.0f}× and a maximum of {kappa[-1]:.0f}× for (ii|ii).
          The rounding error estimated from this is roughly 10<sup>−16</sup> × {kappa[-1]:.0f} ≈ {sci(kappa[-1] * EPS / 2)}, and the maximum relative error of the default path for (ii|ii), {sci(rel6)} (at most {sci(rel6_general)} for the general MD path), is consistent with this level.</p>
        <h3>Check 4: accuracy is maintained even when the two centers of a pair are far apart</h3>
        <p>Tuples in which all four shells have the same angular momentum were classified, for the bra pair and the ket pair separately, by whether the two shells are on the same atom or on different atoms (Table 6-3).
          The relative error is, for each tuple, the maximum absolute error of the values compared divided by the largest value in the shell set (tuples whose shell set maximum is 10<sup>−10</sup> or more).
          The median relative error for (ii|ii) is {sci(by_pairs(6, 0, C.ERR, median))} for tuples in which each pair is on a single atom, {sci(by_pairs(6, 1, C.ERR, median))} for tuples with one pair on different atoms, and {sci(by_pairs(6, 2, C.ERR, median))} for tuples with both pairs on different atoms, so it stays at the level of rounding error even when the centers are far apart.</p>
      </div>
      <h3 class="acc-caption">Table 6-3. Relative error and whether the two shells of a pair are on different atoms (tuples with all four shells of the same angular momentum)</h3>
      {cause_distance_table(c)}
      <div class="prose acc-prose">
        <h3>Check 5: swapping the order within a pair does not change the error</h3>
        <p>(ab|cd) and (ba|cd) are the same integrals; only the order of the values differs.
          Of the same tuples as in Table 6-3, those having a pair on different atoms with different exponents were computed in two ways: with the shell of larger exponent (the tight one) placed first in each pair, and with the shell of smaller exponent (the diffuse one) placed first (Table 6-4).
          Whichever is placed first, both the maximum error and the RMS are nearly identical (the RMS ratio is at most {ord_ratio_max:.2f}), so the error does not depend on the order in which the caller passes the shells.</p>
        <p>{hh_example}</p>
      </div>
      <h3 class="acc-caption">Table 6-4. Order within a pair and absolute error (tuples having a pair on different atoms with different exponents)</h3>
      {cause_order_table(c)}
      <div class="integral-notes">
        <p>Pairs on the same atom and pairs with equal exponents keep their original order in both columns.</p>
      </div>
      <div class="prose acc-prose">
        <h3>Mechanism: a direct four-center Obara–Saika recurrence without horizontal transfer</h3>
        <p>In Rys quadrature, for each root t² the integral is obtained as a product of one-dimensional integrals I(l, k, j, i) for the x, y and z directions (i, j, k, l are the angular momentum components on the four centers A, B, C, D).
          If the angular momentum of the pair (ab| were instead first collected on center B and then moved to center A with the horizontal transfer identity</p>
        <p class="formula">I(i, j) = I(i − 1, j + 1) − (A − B) · I(i − 1, j)</p>
        <p>then, whenever the center of the Gaussian product, P = (αA + βB) / (α + β), is close to A and far from B (for α ≫ β, or at high angular momentum even with equal exponents), a small left-hand side would have to be obtained by subtracting two large terms on the right-hand side, and the rounding error would be amplified, per pair, by a factor of</p>
        <p class="formula">K = [(2α + β) / β]<sup>ℓ<sub>a</sub></sup></p>
        <p>(even with equal exponents, K = 3<sup>12</sup> ≈ {sci(k6)} for two i-type pairs).</p>
        <p>To avoid this, libaoint's Direct Rys implementation (in <code>src/engine/rys_direct_internal.hpp</code>, <code>build_direct_rys_axis_simd_seeded</code> and, for the X axis of the PH frame, <code>build_direct_rys_axis_3idx_ket_vrr</code>) uses no horizontal transfer at all. It builds the compact array <code>[ld + 1][lc + 1][lb + 1][la + 1]</code> directly with a four-center Obara–Saika vertical recurrence relation whose coefficients are the displacements relative to each center, PA = −(β / ζ)(A − B), PB = +(α / ζ)(A − B), QC = −(δ / η)(C − D) and QD = +(γ / η)(C − D).
          The first and second derivatives (<code>src/engine/rys_direct_deriv.cpp</code>, <code>src/engine/eri_dispatch.cpp</code>) work the same way: the center omitted by translational invariance is chosen so that the volume of this compact axis array is smallest, and the axis tables for the extended angular momenta are then obtained with the direct four-center recurrence.</p>
        <h3>Control experiment</h3>
        <p>To check the stability with respect to the distance between centers and the exponent ratio, spherical-harmonic shells a (exponent α, center A) and b (exponent β = 1, center B, |AB| = R), each consisting of a single primitive, were constructed, and (a b|a b) and (b a|b a),
          as well as (a b|s s) and (b a|s s), which combine them with two s-type shells (exponents 0.8 and 1.3, at one other point), were computed from d type to i type.</p>
      </div>
      {cause_transfer_figure(c)}
      <div class="prose acc-prose">
        <p>Up to conditions where K on the horizontal axis exceeds 10<sup>20</sup>, the error of the default path (Direct Rys) does not follow the diagonal dashed line (the estimate K × epsilon for the case where horizontal transfer is used) but stays flat: at most {mult_p(quad_tr)} times epsilon for (a b|a b), and at most {mult_p(def_tr)} times overall, including (a b|s s) (at most {mult_p(gen_tr)} times for the general MD path).
          Replacing the Rys quadrature roots and weights with the quadruple-precision values does not change the error (the median ratio to the error before the replacement is {exact_ratio[len(exact_ratio) // 2]:.2f}).</p>
        {li(
            f"<strong>Distance:</strong> For (ii|ii) with equal exponents, the error is at most {mult_p(in_eps(eq_peak))} times epsilon for every R from 0 to 6 bohr ({mult_p(in_eps(eq[0.0]))} times at R = 0, {mult_p(in_eps(eq[0.5]))} times at R = 0.5, {mult_p(in_eps(eq[2.0]))} times at R = 2, and the maximum, {mult_p(in_eps(eq_peak))} times, at R = {eq_peak['R']:g}).",
            f"<strong>Exponent ratio and order:</strong> For (ii|ii) with α : β = 9 : 1 and R = 3, the error is {mult_p(in_eps(t9a))} times epsilon (relative error {sci(t9a['err'] / t9a['ref_max'])}) with the tight shell a placed first and {mult_p(in_eps(t9b))} times with the diffuse shell b placed first. "
            f"At 27 : 1 the figures are {mult_p(in_eps(t27a))} times (relative error {sci(t27a['err'] / t27a['ref_max'])}) and {mult_p(in_eps(t27b))} times, respectively, so the values agree regardless of the order.",
        )}
      </div>
      <h3 class="acc-caption">Table 6-5. Control experiment: the horizontal transfer amplification factor K of (a b|a b) (for reference) and the actual error as a multiple of machine epsilon (integral values)</h3>
      {cause_transfer_table(c)}
      <div class="integral-notes">
        <p>“Estimated K” is the amplification factor [(2α + β) / β]<sup>2ℓ</sup> for the two pairs, bra and ket, that would arise if horizontal transfer were used (for reference). “Default path” and “General MD” are the maximum absolute error of the values compared, divided by the largest reference value and by machine epsilon (2.2 × 10<sup>−16</sup>).
          Rows with equal exponents show the larger of the errors of (a b|a b) and (b a|b a). A = (0.1, −0.2, 0.3), and B is the point R bohr from A in the direction (1, 2, 2) / 3.</p>
      </div>
      <div class="prose acc-prose">
        <h3>First derivatives and computation time</h3>
        <p>The same control experiment was also carried out for first derivatives (up to h type). All first derivatives{" except " + d1_not_rys_text if d1_not_rys else ""} are computed on the one-pass Direct Rys path.
          The error of the first derivatives of (a b|a b) was at most {mult_p(d1_eq)} times epsilon for (hh|hh) with equal exponents, and at most {mult_p(d1_uneq)} times for tuples with different exponents regardless of the order in which the shells are passed (at most {mult_p(d0_uneq)} times for integral values; Table 6-6).
          Even for the asymmetric (a b|s s), the maximum stays at {mult_p(in_eps(d1_pair))} times, for {AM[d1_pair['l']]} type with α : β = {d1_pair['ea']:g} : 1 ({d1_first} first).</p>
      </div>
      <h3 class="acc-caption">Table 6-6. Control experiment: errors of the integral values and first derivatives of (a b|a b) (as multiples of machine epsilon, default path)</h3>
      {cause_deriv_table(c)}
      <div class="prose acc-prose">
        <p>In addition, writing contiguously into the compact axis arrays also shrinks the working storage, so the computation is fast as well. For benzene / cc-pV6Z tuples of four shells with the same angular momentum (average over 40 tuples each, one thread), the default Direct Rys path takes between 1/{min(slow):.1f} and 1/{max(slow):.1f} of the time of the general MD path ({t6['default_us'] / 1000:.2f} ms per (ii|ii) tuple versus {t6['general_us'] / 1000:.2f} ms for the general MD path; Table 6-7).</p>
      </div>
      <h3 class="acc-caption">Table 6-7. Average computation time per tuple (benzene / cc-pV6Z, 40 tuples each, one thread)</h3>
      {cause_timing_table(c)}
    </section>""", f"""
    <section class="wrap section" id="cause" aria-labelledby="cause-title">
      <h2 class="section-title" id="cause-title"><span class="sec-num">06</span>高い角運動量での Direct Rys 経路の検証</h2>
      <div class="prose acc-prose">
        <p>g 型以上のシェルを含む組と、f 型までの一部で使われる Direct Rys 経路について、診断用のプログラム <code>benchmarks/accuracy_cause.cpp</code> を用いて、Rys 求積の根と重み、独立な一般 MD 経路との比較、中心間距離・シェルの並び順・極端な指数比への依存性を検証しました。結論は次のとおりです。</p>
        {li(
            "<strong>Direct Rys 経路は、水平移送の引き算を使わない直接 4 中心 Obara–Saika 垂直漸化式で計算しています。</strong>シェルの対 (ab| の片方の中心に角運動量をまとめてから引き算で移す水平移送（HRR）を使わず、4 つの中心の角運動量を同時に立ち上げるため、中心が離れた対でも桁落ちが増幅しません。",
            f"<strong>独立な一般 MD 経路と同等以上の精度が得られます。</strong>ベンゼンとエタノール（cc-pV6Z）の (ii|ii) では、一般 MD 経路の最大絶対誤差 {sci(gen6)} に対して、既定の Direct Rys 経路は最大 {sci(def6)} でした（表 6-2）。",
            "<strong>Rys 求積の根と重みは丸め誤差の水準で正確です。</strong>4 倍精度から正しく丸めた根と重みに置き換えても誤差の水準は変わらず、残る誤差は実球面調和関数への線形結合の丸め誤差の範囲で説明できます。",
            f"<strong>対の 2 つの中心の距離、指数の比、シェルの並び順に依存しません。</strong>別々の原子にある異指数の対でシェルの順序を入れ替えても誤差の RMS の比は最大 {ord_ratio_max:.2f} 倍にとどまり（表 6-4）、指数比 27 : 1 の対照実験でも丸め誤差の水準を維持しつつ、一般 MD 経路より {min(slow):.1f} 倍から {max(slow):.1f} 倍高速に計算できます。",
        )}
        <h3>3 つの計算経路</h3>
        <p>libaoint は 4 中心クーロン積分を、シェルの組ごとに次の 3 つの経路のどれかで計算します（<code>src/engine/eri_quartet.cpp</code>）。</p>
        {li(
            "<strong>PH+MD：</strong>Pople–Hehre の座標回転と McMurchie–Davidson 法を組み合わせた Ishimura–Nagase の方法（<em>Theor. Chem. Acc.</em> <strong>120</strong>, 185–189 (2008), DOI: <a href=\"https://doi.org/10.1007/s00214-007-0295-5\">10.1007/s00214-007-0295-5</a>）の式を記号展開して生成したカーネル。角運動量の低い組に使います。",
            "<strong>Direct Rys：</strong>Rys 求積。g 型以上を含む組はすべてこの経路で、f 型までの組は PH+MD と Direct Rys のうち計算費用の見積もりが小さい方で計算されます（非共面の非縮約 p・d 組も Direct Rys を使います）。",
            "<strong>一般 MD 経路：</strong>クーロン以外の演算子のための、McMurchie–Davidson 法の一般の実装。",
        )}
        <p>一般 MD 経路でも、演算子 <code>cgtg_x_coulomb</code> に指数 0・係数 1 のガウス関数を 1 つ与えると、核は exp(−0·<var>r</var>²) / <var>r</var> = 1 / <var>r</var> となり、クーロン積分を計算できます。
          これで、同じ積分を、漸化式がまったく違う 2 つの倍精度の実装で計算して比べられます。
          どの組が Rys 求積で計算されたかは、Rys 求積の根を求める関数が呼ばれた回数で確かめました。調べた {num(len(c.paths))} 組のうち、既定の経路では {num(n_rys)} 組が Rys 求積で計算され
          （g 型以上を含む {num(len(g_all))} 組は {num(g_rys)} 組すべて、f 型までの {num(len(low))} 組は {num(low_rys)} 組）、一般 MD 経路では {"1 組もありませんでした" if rys_general == 0 else f"{num(rys_general)} 組でした"}。</p>
        <h3>確かめたこと 1：Rys 求積の根と重みは正確</h3>
        <p>Rys 求積の根 t² と重みを 4 倍精度で求め（<code>tests/reference_rys.hpp</code>。ライブラリの補間表とは別の方法で、Boys 関数のモーメントと相対 {sci(c.roots_reference["max_moment_error"])} まで一致）、ライブラリの値と比べました。
          根の数 N = 1 から 13 のそれぞれについて T を {num(c.roots[0]["T_values"])} 通り選び、合わせて {num(root_values)} 個の根と重みを比べた結果、相対誤差は根で最大 {sci(root_max)}（RMS は {sci(root_rms)} 以下）、
          重みで最大 {sci(weight_max)}（RMS は {sci(weight_rms)} 以下）でした。倍精度で表せる限界（{sci(EPS / 2)}）の数倍から十数倍以内です。</p>
      </div>
      <details class="acc-details">
        <summary>根と重みの誤差を N ごとの表で見る</summary>
        <h3 class="acc-caption">表 6-1　Rys 求積の根と重みの誤差（4 倍精度の値との相対差）</h3>
        {cause_roots_table(c)}
      </details>
      <div class="prose acc-prose">
        <h3>確かめたこと 2：既定の経路・正確な根・一般 MD 経路の比較</h3>
        <p>ベンゼンとエタノール（cc-pV6Z）からシェルの組を 05 節と同じ方法で選び、1 つの組につき 4 つの値（絶対値が最大の値と、無作為に選んだ 3 つ）を、次の 3 通りに計算して参照値と比べました。</p>
        {li(
            "<strong>既定の経路：</strong>ライブラリが選ぶ経路そのまま。",
            "<strong>根と重みを正確な値に：</strong>既定の経路のまま、Rys 求積の根と重みだけを、4 倍精度で求めて倍精度に丸めた値に差し替えます（リンク時に関数を置き換えます）。",
            "<strong>一般 MD 経路：</strong>上の方法で、クーロン積分を一般 MD 経路で計算します。",
        )}
        <p>調べたすべての値で、既定の経路の絶対誤差は最大 {sci(def_max)}、一般 MD 経路は最大 {sci(gen_max)} でした。
          根と重みを 4 倍精度から丸めた値に差し替えても誤差の水準は変わらず、(ii|ii) では一般 MD 経路の最大 {sci(gen6)} に対して既定の経路は最大 {sci(def6)} と、むしろ小さく収まっています。</p>
      </div>
      <h3 class="acc-caption">表 6-2　同じ値を 3 通りに計算したときの絶対誤差（ベンゼンとエタノール、cc-pV6Z）</h3>
      {cause_paths_table(c)}
      <div class="integral-notes">
        <p>「うち Rys 求積」は、既定の経路が Rys 求積で計算した組の数です。(ii|ii) の組の数が少ないのは、i 型のシェルが炭素と酸素の原子に 1 つずつしかなく（水素にはありません）、選べる組が限られるためです。
          根と重みを最後の 1 ビットの範囲で無作為に変える実験もしました。(ii|ii) の組ごとの相対誤差の中央値は、既定の経路で {sci(med6[0])}、正確な根と重みで {sci(med6[1])}、無作為に変えた場合で {sci(med6[2])}、一般 MD 経路で {sci(med6[3])} でした。</p>
      </div>
      <div class="prose acc-prose">
        <h3>確かめたこと 3：球面調和関数への変換の条件数と整合する</h3>
        <p>d 型以上のシェルは球面調和関数型で、値は直交座標型の成分の一次結合として作られます。符号の違う項が打ち消し合うので、ここでもわずかな桁落ちが起こります。
          その大きさを、項の絶対値の和がシェルセットの最大値の何倍になるかで測ると、(ii|ii) で中央値 {kappa[len(kappa) // 2]:.0f} 倍、最大 {kappa[-1]:.0f} 倍でした。
          ここから見積もられる丸め誤差の目安は 10<sup>−16</sup> × {kappa[-1]:.0f} ≈ {sci(kappa[-1] * EPS / 2)} であり、既定の経路の (ii|ii) の最大相対誤差 {sci(rel6)}（一般 MD 経路では最大 {sci(rel6_general)}）はこの水準と整合しています。</p>
        <h3>確かめたこと 4：対の 2 つの中心が離れていても精度は保たれる</h3>
        <p>4 つとも同じ角運動量の組を、ブラの対とケットの対のそれぞれについて、2 つのシェルが同じ原子にあるか別々の原子にあるかで分けました（表 6-3）。
          相対誤差は、組ごとに、比べた値の絶対誤差の最大をシェルセットの最大値で割ったものです（シェルセットの最大値が 10<sup>−10</sup> 以上の組）。
          (ii|ii) の相対誤差の中央値は、両方の対が 1 つの原子の上にある組で {sci(by_pairs(6, 0, C.ERR, median))}、片方の対が別々の原子にある組で {sci(by_pairs(6, 1, C.ERR, median))}、両方の対が別々の原子にある組で {sci(by_pairs(6, 2, C.ERR, median))} と、中心が離れていても丸め誤差の水準に保たれています。</p>
      </div>
      <h3 class="acc-caption">表 6-3　対の 2 つのシェルが別々の原子にあるかどうかと相対誤差（4 つとも同じ角運動量の組）</h3>
      {cause_distance_table(c)}
      <div class="prose acc-prose">
        <h3>確かめたこと 5：対の中の順序を入れ替えても誤差は変わらない</h3>
        <p>(ab|cd) と (ba|cd) は、値の並び方が違うだけで同じ積分です。
          表 6-3 と同じ組のうち、別々の原子にあって指数も違う対を持つ組を、それぞれの対で指数の大きい（鋭い）シェルを先に置いた場合と、指数の小さい（広がった）シェルを先に置いた場合の 2 通りに計算しました（表 6-4）。
          どちらを先に置いても最大誤差・RMS ともにほぼ同一（RMS の比は最大 {ord_ratio_max:.2f} 倍）であり、呼び出し側のシェルの渡し順に依存しません。</p>
        <p>{hh_example}</p>
      </div>
      <h3 class="acc-caption">表 6-4　対の中の順序と絶対誤差（別々の原子にあって指数の違う対を持つ組）</h3>
      {cause_order_table(c)}
      <div class="integral-notes">
        <p>同じ原子の上にある対と、指数が等しい対は、どちらの列でも元の順序のままです。</p>
      </div>
      <div class="prose acc-prose">
        <h3>仕組み：水平移送を使わない直接 4 中心 Obara–Saika 漸化式</h3>
        <p>Rys 求積では、各根 t² について積分を x・y・z の方向ごとの 1 次元積分 I(l, k, j, i) の積として求めます（i, j, k, l は 4 つの中心 A, B, C, D の上の角運動量成分）。
          仮に対 (ab| の角運動量をいったん中心 B に集めてから、水平移送の恒等式</p>
        <p class="formula">I(i, j) = I(i − 1, j + 1) − (A − B) · I(i − 1, j)</p>
        <p>で中心 A へ移す方式を採ると、ガウス積の中心 P = (αA + βB) / (α + β) が A に近く B から遠いとき（α ≫ β や、等指数でも高角運動量のとき）、右辺の大きな 2 項の引き算から小さな左辺を求めることになり、対あたり</p>
        <p class="formula">K = [(2α + β) / β]<sup>ℓ<sub>a</sub></sup></p>
        <p>の倍率で丸め誤差が増幅します（等指数でも i 型 2 対で K = 3<sup>12</sup> ≈ {sci(k6)}）。</p>
        <p>これを避けるため、libaoint の Direct Rys 実装（<code>src/engine/rys_direct_internal.hpp</code> の <code>build_direct_rys_axis_simd_seeded</code> および PH 座標系 X 軸用の <code>build_direct_rys_axis_3idx_ket_vrr</code>）は、水平移送を一切使わず、各中心からの相対変位 PA = −(β / ζ)(A − B)、PB = +(α / ζ)(A − B)、QC = −(δ / η)(C − D)、QD = +(γ / η)(C − D) を係数とする 4 中心 Obara–Saika 垂直漸化式によって、コンパクトな配列 <code>[ld + 1][lc + 1][lb + 1][la + 1]</code> を直接構築します。
          1 次・2 次微分（<code>src/engine/rys_direct_deriv.cpp</code>、<code>src/engine/eri_dispatch.cpp</code>）でも同様に、並進不変性で省略する中心をこのコンパクト軸体積が最小になるよう選んだうえで、拡張した角運動量の軸テーブルを直接 4 中心漸化式で求めています。</p>
        <h3>対照実験</h3>
        <p>中心間距離と指数比に対する安定性を確かめるため、原始関数 1 つからなる球面調和関数型のシェル a（指数 α、中心 A）と b（指数 β = 1、中心 B、|AB| = R）を作り、(a b|a b) と (b a|b a)、
          および s 型のシェル 2 つ（指数 0.8 と 1.3、別の 1 点）と組み合わせた (a b|s s) と (b a|s s) を d 型から i 型まで計算しました。</p>
      </div>
      {cause_transfer_figure(c)}
      <div class="prose acc-prose">
        <p>横軸の K が 10<sup>20</sup> を超える条件まで、既定の経路（Direct Rys）の誤差は斜めの破線（水平移送を使った場合の見積もり K × イプシロン）には乗らず、(a b|a b) でイプシロンの最大 {mult_p(quad_tr)} 倍、(a b|s s) を含めた全体でも最大 {mult_p(def_tr)} 倍（一般 MD 経路は最大 {mult_p(gen_tr)} 倍）と平坦に保たれています。
          Rys 求積の根と重みを 4 倍精度の値に差し替えても誤差は変わりません（差し替え前に対する比の中央値は {exact_ratio[len(exact_ratio) // 2]:.2f} 倍）。</p>
        {li(
            f"<strong>距離：</strong>指数が等しい (ii|ii) では、R = 0 から 6 bohr までのすべてで誤差はイプシロンの {mult_p(in_eps(eq_peak))} 倍以下です（R = 0 で {mult_p(in_eps(eq[0.0]))} 倍、R = 0.5 で {mult_p(in_eps(eq[0.5]))} 倍、R = 2 で {mult_p(in_eps(eq[2.0]))} 倍、最大は R = {eq_peak['R']:g} の {mult_p(in_eps(eq_peak))} 倍）。",
            f"<strong>指数の比と順序：</strong>α : β = 9 : 1、R = 3 の (ii|ii) では、鋭い a を先に置いてもイプシロンの {mult_p(in_eps(t9a))} 倍（相対誤差 {sci(t9a['err'] / t9a['ref_max'])}）、広がった b を先に置いても {mult_p(in_eps(t9b))} 倍です。"
            f"27 : 1 でもそれぞれ {mult_p(in_eps(t27a))} 倍（相対誤差 {sci(t27a['err'] / t27a['ref_max'])}）と {mult_p(in_eps(t27b))} 倍で、並び順によらず一致しています。",
        )}
      </div>
      <h3 class="acc-caption">表 6-5　対照実験：(a b|a b) の水平移送増幅率 K（参考値）と、実際の誤差が計算機イプシロンの何倍か（積分値）</h3>
      {cause_transfer_table(c)}
      <div class="integral-notes">
        <p>「見積もり K」は、水平移送を使った場合に生じるブラとケット 2 対分の増幅率 [(2α + β) / β]<sup>2ℓ</sup>（参考値）です。「既定の経路」と「一般 MD」は、比べた値の絶対誤差の最大を、参照値の最大と計算機イプシロン（2.2 × 10<sup>−16</sup>）で割った値です。
          指数が等しい行は、(a b|a b) と (b a|b a) のうち誤差が大きい方です。A = (0.1, −0.2, 0.3)、B は A から (1, 2, 2) / 3 の向きに R bohr の点です。</p>
      </div>
      <div class="prose acc-prose">
        <h3>1 次微分と計算時間</h3>
        <p>同じ対照実験を 1 次微分でも行いました（h 型まで）。1 次微分は、{d1_not_rys_text + " を除いて" if d1_not_rys else ""}すべて 1 パスの Direct Rys 経路で計算されます。
          (a b|a b) の 1 次微分の誤差は、等指数の (hh|hh) でイプシロンの最大 {mult_p(d1_eq)} 倍、異指数の組でも渡した順序によらず最大 {mult_p(d1_uneq)} 倍（積分値では最大 {mult_p(d0_uneq)} 倍、表 6-6）でした。
          非対称な (a b|s s) でも最大は {AM[d1_pair['l']]} 型・α : β = {d1_pair['ea']:g} : 1（{d1_first} を先）の {mult_p(in_eps(d1_pair))} 倍に収まっています。</p>
      </div>
      <h3 class="acc-caption">表 6-6　対照実験：(a b|a b) の積分値と 1 次微分の誤差（計算機イプシロンの何倍か、既定の経路）</h3>
      {cause_deriv_table(c)}
      <div class="prose acc-prose">
        <p>また、コンパクトな軸配列への連続書き込みにより作業領域も縮小するため、計算時間も高速です。ベンゼン / cc-pV6Z の同じ角運動量 4 つの組（各 40 組の平均、1 スレッド）では、既定の Direct Rys 経路は一般 MD 経路の {min(slow):.1f} 分の 1 から {max(slow):.1f} 分の 1 の時間で計算できています（(ii|ii) 1 組あたり {t6['default_us'] / 1000:.2f} ms に対して一般 MD 経路は {t6['general_us'] / 1000:.2f} ms、表 6-7）。</p>
      </div>
      <h3 class="acc-caption">表 6-7　1 組あたりの平均計算時間（ベンゼン / cc-pV6Z、各 40 組、1 スレッド）</h3>
      {cause_timing_table(c)}
    </section>""")


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def build(res, cause):
    leaves = res.leaves()
    total_samples = sum(r["samples"] for r in leaves)
    total_tasks = sum(r["tasks"] for r in leaves)
    two_body = [r for r in leaves if r["braket"] != "x_x"]
    perm_n = sum(r["perm_n"] for r in two_body)
    perm_max = max(r["perm_max_rel"] for r in two_body)
    perm_abs = max(r["perm_max_abs"] for r in two_body)
    wall = sum(r["wall_seconds"] for r in res.runs)
    threads = res.runs[-1]["threads"]
    ref_cpu = sum(r["ref_seconds"] for r in leaves)

    eri = [res.both("eri4", d) for d in range(3)]
    rnd = [res.both("rand", d) for d in range(3)]

    def lmax(group, d, lo, hi):
        return max(res.get(group, d, L, c)["max_abs"]
                   for L in range(lo, hi + 1) for c in ("mix", "top") if res.get(group, d, L, c))

    def lrel(group, d, lo, hi):
        return max(res.get(group, d, L, c)["max_rel"]
                   for L in range(lo, hi + 1) for c in ("mix", "top") if res.get(group, d, L, c))

    top_l = [6, 5, 4]
    df3 = [res.get("df", d, braket="xs_xx") for d in range(3)]
    df2 = [res.get("df", d, braket="xs_xs") for d in range(3)]
    ops = [combine([res.get("ops", d, oper=o[0]) for o in OPS]) for d in range(3)]
    one = {o: [res.get("one", d, oper=o, braket="x_x") for d in range(3)]
           for o in ("overlap", "kinetic", "nuclear")}
    eri_all = combine(eri)
    scr_frac = pct(eri_all["def_screened_tasks"], eri_all["tasks"])
    drop_max = max(r["def_max_dropped"] for r in eri)
    cons_drop_max = max(r["cons_max_dropped"] for r in eri)

    # 01 summary -------------------------------------------------------------
    summary_rows = []

    def srow(name, recs):
        for d, r in enumerate(recs):
            summary_rows.append([("th", name), ("nw", DERIV[LANG][d]), ("num", num(r["samples"])),
                                 ("num", val(r["max_value"])), ("num", e(r["max_abs"])),
                                 ("num", e(r["rms_abs"])), ("num", e(r["max_rel"]))])

    summary_rows.append(("group", T("Two-electron integrals", "二電子積分"), 7))
    srow(T("4-center Coulomb (ab|cd), real molecules", "4 中心クーロン (ab|cd)、実在の分子"), eri)
    srow(T("4-center Coulomb (ab|cd), random shells", "4 中心クーロン (ab|cd)、ランダムなシェル"), rnd)
    srow(T("3-center Coulomb (P|cd)", "3 中心クーロン (P|cd)"), df3)
    srow(T("2-center Coulomb (P|Q)", "2 中心クーロン (P|Q)"), df2)
    srow(T("10 other operators (ab|W|cd)", "他の演算子 10 種 (ab|W|cd)"), ops)
    summary_rows.append(("group", T("One-electron integrals", "一電子積分"), 7))
    for o in ("overlap", "kinetic", "nuclear"):
        srow(OPNAME[LANG][o], one[o])
    summary = table(
        [[T("Integral", "積分"), T("Derivatives", "微分"), N(T("Values", "値の数")), N(T("Largest value", "値の最大")),
          N(T("Abs. error, max", "絶対誤差・最大")), N(T("Abs. error, RMS", "絶対誤差・RMS")),
          N(T("Rel. error, max", "相対誤差・最大"))]],
        summary_rows, T("Errors by type of integral", "積分の種類ごとの誤差"), "acc-table acc-wide",
        T("<p>“Values” is the number of integrals (derivatives) compared. "
          "The error is the absolute value of the difference between the value libaoint returned with screening turned off "
          "(<code>precision = 0</code>) and the reference value. "
          "“Largest value” is the value of largest magnitude among the shell sets compared, and serves as a guide for judging "
          "the size of the absolute error (atomic units). "
          "The relative error is the absolute error divided by the largest absolute value in the shell set the value belongs to, "
          "and is evaluated only for shell sets whose largest absolute value is 10<sup>−6</sup> or more "
          "(<a href=\"#sampling\">Section 04</a>).</p>",
          "<p>「値の数」は比べた積分（微分）の数です。誤差は、スクリーニングを使わない設定（<code>precision = 0</code>）で libaoint が返した値と参照値の差の絶対値です。"
          "「値の最大」は比べたシェルセットの中で絶対値が最大の値で、絶対誤差の大きさを読むための目安です（原子単位）。"
          "相対誤差は、絶対誤差をその値が属するシェルセットの最大の絶対値で割ったもので、最大の絶対値が 10<sup>−6</sup> 以上のシェルセットだけで求めています（<a href=\"#sampling\">04 節</a>）。</p>"))

    # 02 environment ---------------------------------------------------------
    env_text = ENV_TEXT[LANG]
    env_rows = [
        [("th", T("Date", "実施日")), ENV["date"]],
        [("th", "CPU"), env_text["cpu"]],
        [("th", T("Memory", "メモリ")), ENV["memory"]],
        [("th", "OS"), env_text["os"]],
        [("th", T("Compiler", "コンパイラ")), env_text["compiler"]],
        [("th", T("Build tools", "ビルドツール")), env_text["build"]],
        [("th", T("CMake settings", "CMake の設定")), env_text["cmake"]],
        [("th", "libaoint"), env_text["version"] + T(". The library itself (include/, src/) is exactly as in this commit",
                                                     "。ライブラリ本体（include/、src/）はこのコミットのままです")],
        [("th", T("Basis set", "基底関数")), env_text["basis"] + T(". Only the data files are used; no libint code is called",
                                                                "。使うのはデータファイルだけで、libint のコードは呼びません")],
        [("th", T("Parallel execution", "並列実行")),
         T(f"{threads} threads with std::thread. Each thread creates its own engine",
           f"std::thread で {threads} スレッド。スレッドごとにエンジンを作ります")],
        [("th", T("Run time", "所要時間")),
         T(f"{minutes(wall)} in total (elapsed time), of which computing the reference values took "
           f"{ref_cpu / 3600:.1f} hours of CPU time in total",
           f"全体で {wall / 60:.0f} 分（経過時間）。そのうち参照値の計算が CPU 時間で合計 {ref_cpu / 3600:.1f} 時間")],
    ]
    env = table([[T("Item", "項目"), T("Contents", "内容")]], env_rows, T("Test environment", "検証環境"),
                "acc-table acc-env")

    # 03 self checks ---------------------------------------------------------
    sc = {c["check"]: c for c in res.self_checks if c["check"] != "normalization"}
    norm = [c for c in res.self_checks if c["check"] == "normalization"]
    kernels = [("coulomb", T("Coulomb", "クーロン")), ("erf_coulomb", T("erf Coulomb", "erf クーロン")),
               ("gaussian", T("Gaussian", "ガウス")), ("gaussian_coulomb", T("Gaussian × Coulomb", "ガウス × クーロン")),
               ("r2_gaussian", T("<var>r</var>² × Gaussian", "<var>r</var>² × ガウス")),
               ("r12", "<var>r</var>"), ("yukawa", T("Yukawa", "湯川")), ("slater", T("Slater", "スレーター"))]
    self_rows = [
        [("th", T("Boys function: agreement between the series and the upward recurrence",
                  "Boys 関数：級数と上向き漸化式の一致")),
         T("Compare the two methods around T = 30 (n ≤ 28)", "T = 30 の前後で 2 つの計算方法を比べる（n ≤ 28）"),
         ("num", e(sc["boys_series_vs_upward"]["max_rel"]))],
        [("th", T("J<sub>k</sub>(T, U): satisfies the recurrence relation", "J<sub>k</sub>(T, U)：漸化式を満たすこと")),
         "2T J<sub>m</sub> = (2m − 1) J<sub>m−1</sub> + 2U J<sub>m−2</sub> − e<sup>−T</sup>", ("num", e(sc["tenno_recurrence"]["max_rel"]))],
        [("th", T("J<sub>0</sub>(T, U): agreement with the closed-form expression", "J<sub>0</sub>(T, U)：閉じた式との一致")),
         T("Compare the expression written with erfc against tanh-sinh quadrature", "erfc で書いた式と tanh-sinh 求積を比べる"),
         ("num", e(sc["tenno_J0_closed_form"]["max_rel"]))],
    ]
    for key, name in kernels:
        c = sc["kernel_" + key]
        self_rows.append([("th", T(f"{name} kernel: agreement between G<sub>0</sub> and radial quadrature",
                                   f"核 {name}：G<sub>0</sub> と動径方向の求積の一致")),
                          T("Reduce the defining three-dimensional integral to a one-dimensional radial integral "
                            "and evaluate it by tanh-sinh quadrature",
                            "定義の 3 次元積分を動径方向の 1 次元積分に直して tanh-sinh 求積する"),
                          ("num", e(c["g0_vs_radial_quadrature"]))])
    fd = max(sc["kernel_" + k]["gn_vs_finite_difference"] for k, _ in kernels)
    self_rows.append([("th", T("All kernels: G<sub>n+1</sub> = −dG<sub>n</sub>/dT", "すべての核：G<sub>n+1</sub> = −dG<sub>n</sub>/dT")),
                      T("Compare with a sixth-order central difference (the level of agreement is set by the "
                        "truncation error of the difference)",
                        "6 次の中心差分と比べる（一致の程度は差分の打ち切り誤差で決まる）"), ("num", "≤ " + e(fd))])
    self_rows.append([("th", T("Two-electron integrals: agreement between (ab|cd) and (cd|ab)", "二電子積分：(ab|cd) と (cd|ab) の一致")),
                      T(f"For one in eight of the tuples in the main measurement, recompute the reference value with "
                        f"bra and ket swapped ({num(perm_n)} values)",
                        f"本測定の組の 8 つに 1 つで、ブラとケットを入れ替えて参照値を計算し直す（{num(perm_n)} 個）"),
                      ("num", e(perm_max))])
    self_rows.append([("th", T("Normalization: ⟨shell|shell⟩ is the identity matrix", "規格化：⟨シェル|シェル⟩ が単位行列")),
                      T(f"Compute in quadruple precision the overlaps of all shells (spherical-harmonic shells and s and p "
                        f"shells) of all {len(norm)} basis sets",
                        f"全 {len(norm)} 種の基底関数の全シェル（球面調和関数型と s・p）の重なりを 4 倍精度で計算する"),
                      ("num", "≤ " + e(max(c["max_dev_from_unit_matrix"] for c in norm)))])
    selfcheck = table([[T("Check", "確かめたこと"), T("Method", "方法"), N(T("Largest deviation (relative)", "最大のずれ（相対）"))]],
                      self_rows, T("Checks of the reference values themselves", "参照値そのものの確認"), "acc-table")

    # 04 systems -------------------------------------------------------------
    used = {}
    for group, gname in (("eri4", T("4-center", "4 中心")), ("df", T("3- and 2-center", "3・2 中心")),
                         ("ops", T("other operators", "他の演算子")), ("one", T("one-electron", "一電子"))):
        for mol, basis in res.systems(group):
            used.setdefault((mol, basis), []).append(gname)
    aux = {("benzene", "cc-pvtz-jkfit"), ("ethanol", "cc-pv5z-jkfit"), ("ticl4", "def2-tzvp-jk")}
    sys_rows = []
    order = ["benzene", "ethanol", "water", "ticl4"]
    for (mol, basis), b in sorted(res.basis.items(), key=lambda kv: (
            order.index(kv[0][0]) if kv[0][0] in order else 9, kv[1]["functions"])):
        if mol == "random":
            continue
        role = (T("Auxiliary basis (3- and 2-center)", "補助基底（3・2 中心）") if (mol, basis) in aux
                else T(", ", "、").join(used.get((mol, basis), [])))
        sys_rows.append([
            ("th", cap(MOL[LANG].get(mol, html.escape(str(mol))))),
            BASIS.get(basis, html.escape(str(basis))), ("num", num(b["atoms"])),
            ("num", num(b["shells"])), ("num", num(b["functions"])),
            ("num", paren(b["max_l"], AM[b["max_l"]])), ("num", num(b["max_nprim"])), role,
        ])
    systems = table([[T("Molecule", "分子"), T("Basis set", "基底関数"), N(T("Atoms", "原子")), N(T("Shells", "シェル")),
                      N(T("Basis functions", "基底関数の数")), N(T("Maximum ℓ", "最大の ℓ")),
                      N(T("Maximum number of primitives", "原始関数の最大数")), T("Used in", "使った測定")]], sys_rows,
                    T("Molecules and basis sets used in the measurements", "測定に使った分子と基底関数"),
                    "acc-table acc-wide")

    # 05 figures -------------------------------------------------------------
    lo = math.floor(math.log10(min(r["max_abs"] for d in range(3) for L in range(7)
                                   for c in ("mix", "top")
                                   for r in [res.get("eri4", d, L, c)] if r and r["max_abs"] > 0)))
    hi = math.ceil(math.log10(max(r["max_abs"] for r in eri)))
    fig_dist = (
        '<figure class="acc-figure">'
        + T("<figcaption><strong>Figure 1. Distribution of the absolute error of four-center Coulomb integrals.</strong> "
            "The curves show the fraction of values whose error is at least the value on the horizontal axis "
            "(both axes are logarithmic). The faster a curve falls toward the lower right, the smaller the errors. "
            "This is the distribution of a sample in which tuples of high angular momentum are over-represented, "
            "not the distribution of the frequencies that occur in actual calculations.</figcaption>",
            "<figcaption><strong>図 1　4 中心クーロン積分の絶対誤差の分布。</strong>"
            "横軸の値以上の誤差を持つ値の割合です（両軸とも対数）。右下へ早く落ちるほど誤差が小さいことを表します。"
            "高い角運動量の組を多めに選んだ標本の分布であり、実際の計算に現れる頻度の分布ではありません。</figcaption>")
        + legend() + '<div class="acc-panels">'
        + ccdf_panels([(T("Real molecules and basis sets", "実在の分子と基底関数"), eri),
                       (T("Random shells", "ランダムなシェル"), rnd)])
        + "</div></figure>")
    fig_l = (
        '<figure class="acc-figure">'
        + T("<figcaption><strong>Figure 2. Angular momentum and maximum absolute error (real molecules and basis sets).</strong> "
            "The maximum absolute error for each value of L, the maximum angular momentum in the tuple "
            "(the vertical axis is logarithmic). The values are the same as in Tables 5-1 to 5-3.</figcaption>",
            "<figcaption><strong>図 2　角運動量と最大絶対誤差（実在の分子と基底関数）。</strong>"
            "組の中で最大の角運動量 L ごとの、絶対誤差の最大値です（縦軸は対数）。値は表 5-1 から 5-3 と同じです。</figcaption>")
        + legend() + '<div class="acc-panels">'
        + byl_panel(T("Tuples with maximum angular momentum L (mix)", "最大の角運動量が L の組（mix）"),
                    res, "eri4", "mix", lo, hi)
        + byl_panel(T("Tuples with all four shells of angular momentum L (top)", "4 つとも角運動量 L の組（top）"),
                    res, "eri4", "top", lo, hi)
        + "</div></figure>")

    ops_rows = []
    for o in OPS:
        row = [("th", f"<code>{o[0]}</code>")]
        for d in range(3):
            r = res.get("ops", d, oper=o[0])
            row += [("num", num(r["samples"])), ("num", e(r["max_abs"])), ("num", e(r["max_rel"]))]
        ops_rows.append(row)
    ops_table = table(
        [[(T("Operator", "演算子"), 'rowspan="2"')] + [(d, 'colspan="3" class="acc-colgroup"') for d in DERIV[LANG]],
         [N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")), N(T("Rel. max", "相対・最大"))] * 3], ops_rows,
        T("Errors of the other two-electron operators", "他の二電子演算子の誤差"), "acc-table acc-wide")
    ops_def = table(
        [[T("Operator", "演算子"), T("Kernel g(<var>r</var>)", "核 g(<var>r</var>)"), T("Parameters", "パラメータ"),
          T("Core integral G<sub>n</sub> of the reference", "参照値のコア積分 G<sub>n</sub>")]],
        [[("th", f"<code>{o[0]}</code>"), ("td", o[1], 'class="math"'), OPS_TEXT[LANG][o[0]][0],
          ("td", OPS_TEXT[LANG][o[0]][1], 'class="math"')]
         for o in OPS], T("Operators measured and their parameters", "測定した演算子とパラメータ"), "acc-table",
        T("<p>Geminal G consists of the three terms (γ, c) = (0.25, 0.30), (1.10, 0.35) and (4.50, 0.20). "
          "ρ = pq / (p + q), T = ρ|PQ|², J<sub>k</sub>(T, U) = ∫<sub>0</sub><sup>1</sup> t<sup>2k</sup> exp(−T t² + U(1 − 1/t²)) dt, "
          "U = ζ² / 4ρ.</p>",
          "<p>ジェミナル G は (γ, c) = (0.25, 0.30)、(1.10, 0.35)、(4.50, 0.20) の 3 項です。"
          "ρ = pq / (p + q)、T = ρ|PQ|²、J<sub>k</sub>(T, U) = ∫<sub>0</sub><sup>1</sup> t<sup>2k</sup> exp(−T t² + U(1 − 1/t²)) dt、U = ζ² / 4ρ。</p>"))

    one_rows = []
    for o in ("overlap", "kinetic", "nuclear"):
        for d in range(3):
            one_rows.append((OPNAME[LANG][o], DERIV[LANG][d], one[o][d]))
    df_rows = [(T("3-center (P|cd)", "3 中心 (P|cd)"), DERIV[LANG][d], df3[d]) for d in range(3)] + \
              [(T("2-center (P|Q)", "2 中心 (P|Q)"), DERIV[LANG][d], df2[d]) for d in range(3)]

    def li(*items):
        return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"

    def lgroup(d, lo, hi):
        return combine([x for L in range(lo, hi + 1) for c in ("mix", "top")
                        for x in [res.get("eri4", d, L, c)] if x])

    low = [lgroup(d, 0, 2) for d in range(3)]
    others = [df3, df2, ops] + list(one.values())
    n_drop12 = sum(r["def_dropped_ge"][2] for r in eri)
    wd = parse_worst(max(eri, key=lambda r: r["def_max_dropped"])["worst_dropped"])
    cons_kept = max(r["cons_max_kept"] for r in eri)
    wc = parse_worst(max(eri, key=lambda r: r["cons_max_kept"])["worst_cons"])
    example = ""
    if (wd["mol"], wd["basis"], wd["quartet"]) == ("benzene", "cc-pv6z", "(ii|ii)"):
        # checked with accuracy_q128 --inspect benzene/cc-pv6z 111,27,27,111
        example = T("The tuple with the largest dropped integral value is an (ii|ii) whose bra and ket are both the pair "
                    "of i-type functions (exponent 1.491) on two opposite carbon atoms of benzene (5.28 bohr apart). "
                    f"The Original estimate treats it as 0, but the true value is {sci(wd['bmax'])}, "
                    "and Conservative computes it correctly.",
                    "積分値で最大だった組は、ベンゼンの向かい合う 2 つの炭素原子（距離 5.28 bohr）にある i 型関数（指数 1.491）の対を、ブラとケットの両方に持つ (ii|ii) です。"
                    f"Original の見積もりでは 0 とされますが、本当の値は {sci(wd['bmax'])} で、Conservative では正しく計算されます。")
    max_rel = max(r["max_rel"] for r in eri)
    digits = math.floor(-math.log10(max_rel))
    ref_dev = max([perm_max, sc["boys_series_vs_upward"]["max_rel"], sc["tenno_recurrence"]["max_rel"],
                   sc["tenno_J0_closed_form"]["max_rel"]]
                  + [sc["kernel_" + k]["g0_vs_radial_quadrature"] for k, _ in kernels])
    margin = math.floor(math.log10(2.220446049250313e-16 / ref_dev))
    drop_sp = max(res.both("eri4", d, L)["def_max_dropped"] for d in range(3) for L in (0, 1))
    drop_hi = max(res.both("eri4", d, L)["def_max_dropped"]
                  for d in range(3) for L in (5, 6) if res.both("eri4", d, L))
    rnd_low = max(res.both("rand", d, L)["max_abs"] for d in range(3) for L in (0, 1, 2))
    rnd_drop = max(r["def_max_dropped"] for r in rnd)
    w20 = parse_worst(res.get("eri4", 2, 0, "mix")["worst_abs"])
    cause_els6 = [x for r in cause.stratum("top", 6) for x in r["elements"]]
    cause_def6 = max(x[Cause.ERR] for x in cause_els6)
    cause_gen6 = max(x[Cause.GENERAL] for x in cause_els6)
    # the sections of the page, each in English, then in Japanese
    S = []
    S.append(T(f"""
    <section class="wrap section" id="summary" aria-labelledby="summary-title">
      <h2 class="section-title" id="summary-title"><span class="sec-num">01</span>Overview</h2>
      <div class="prose acc-prose">
        <p>Each integral and derivative that libaoint returns in double precision was compared, value by value, with a reference value computed independently in quadruple precision (<code>__float128</code>, about 34 decimal digits).
          No comparison with other integral libraries is included. The comparison covers {num(total_samples)} values selected from {num(total_tasks)} shell tuples.</p>
      </div>
      <ul class="acc-stats">
        <li><span class="acc-stat-value">{sci(low[0]["max_abs"])}</span><span class="acc-stat-label">Maximum absolute error of four-center Coulomb integrals: tuples with only s-, p- and d-type shells (real molecules, integral values)</span></li>
        <li><span class="acc-stat-value">{sci(eri[0]["max_abs"])}</span><span class="acc-stat-label">The same for all tuples up to i type ({num(eri[0]["samples"])} values)</span></li>
        <li><span class="acc-stat-value">{sci(max(r["max_rel"] for r in eri))}</span><span class="acc-stat-label">Maximum relative error of four-center Coulomb integrals and derivatives (relative to the largest value in the shell set)</span></li>
        <li><span class="acc-stat-value">{sci(perm_max)}</span><span class="acc-stat-label">Maximum discrepancy between reference values (relative difference from the calculation with bra and ket swapped)</span></li>
      </ul>
      <div class="prose acc-prose">
        {li(
            f"<strong>The values agree to the level of rounding error, including high angular momenta up to i type.</strong> For four-center Coulomb integrals with real molecules and basis sets, the absolute error of tuples whose maximum angular momentum is d or lower was at most {sci(low[0]['max_abs'])} for integral values, {sci(low[1]['max_abs'])} for first derivatives, and {sci(low[2]['max_abs'])} for second derivatives (this includes tuples of tight core functions, whose values are themselves large). "
            f"Even for tuples containing h- or i-type shells, the maximum absolute error stays at {sci(lmax('eri4', 0, 5, 6))} for integral values and {sci(lmax('eri4', 1, 5, 5))} for first derivatives ({sci(lmax('eri4', 2, 4, 4))} for second derivatives up to g type).",
            f"<strong>The Direct Rys path for high angular momenta also uses a direct four-center recurrence, without the subtractive horizontal transfer.</strong> The relative error (the error relative to the largest value in the shell set) is at most {sci(max_rel)} overall, so even the worst-conditioned tuple is correct to about {digits} digits (Table 1-1). "
            f"When (ii|ii) of benzene and ethanol (cc-pV6Z) was checked against the independent general McMurchie–Davidson path and against substituted Rys roots, the maximum absolute error of the default path was likewise {sci(cause_def6)} ({sci(cause_gen6)} for the general MD path), and it does not depend on the order of the shells within a pair either (<a href=\"#cause\">Section 06</a>).",
            f"<strong>The other integrals are at the same level.</strong> The relative error of the three-center and two-center Coulomb integrals, the 10 other two-electron operators, and the overlap, kinetic energy and nuclear attraction one-electron integrals was at most {sci(max(r['max_rel'] for rs in others for r in rs))} (Table 1-2).",
            f"<strong>Accuracy is maintained even under harsh conditions that do not occur in practice.</strong> Even with randomly generated shells (including tuples, absent from real basis sets, in which tight h- and i-type functions lie close to diffuse functions), the absolute error was at most {sci(max(r['max_abs'] for r in rnd))} and the relative error at most {sci(max(r['max_rel'] for r in rnd))}, the same level as for real molecules (<a href=\"#eri\">Section 05</a>).",
            f"<strong>The default precision setting of <code class=\"libaoint-api\">Engine</code> requires care.</strong> With the default settings (<code>precision</code> = machine epsilon, <code>ScreeningMethod::Original</code>), {scr_frac} of the four-center Coulomb integral tuples are not computed and are treated as 0. "
            f"Among them, {num(n_drop12)} tuples have values of 10<sup>−12</sup> or more, the largest being {sci(drop_max)} ({html.escape(wd['quartet'])} of {sysname(wd['mol'], wd['basis'])}). "
            "This error is many orders of magnitude larger than rounding error. Specifying <code>precision = 0</code> removes this error (<a href=\"#screening\">Section 07</a>).",
            f"<strong>The reference values are accurate enough.</strong> The difference from reference values recomputed with bra and ket swapped was at most {sci(perm_max)} in relative terms. "
            f"This is more than {margin} orders of magnitude smaller than double-precision rounding error (10<sup>−16</sup>), so all of the errors above come from libaoint's double-precision computation (<a href=\"#reference\">Section 03</a>).",
        )}
      </div>
      <h3 class="acc-caption">Table 1-1. Errors of four-center Coulomb integrals (ab|cd) (real molecules and basis sets, <code>precision = 0</code>)</h3>
      {range_table(res)}
      <h3 class="acc-caption">Table 1-2. Errors by type of integral (<code>precision = 0</code>)</h3>
      {summary}
    </section>""", f"""
    <section class="wrap section" id="summary" aria-labelledby="summary-title">
      <h2 class="section-title" id="summary-title"><span class="sec-num">01</span>概要</h2>
      <div class="prose acc-prose">
        <p>libaoint が倍精度で返す積分と微分を、4 倍精度（<code>__float128</code>、10 進で約 34 桁）で独立に計算した参照値と 1 つずつ比べました。
          他の積分ライブラリとの比較は含みません。比べたのは、シェルの組 {num(total_tasks)} 個から選んだ {num(total_samples)} 個の値です。</p>
      </div>
      <ul class="acc-stats">
        <li><span class="acc-stat-value">{sci(low[0]["max_abs"])}</span><span class="acc-stat-label">4 中心クーロン積分の最大絶対誤差：s・p・d 型だけの組（実在の分子、積分値）</span></li>
        <li><span class="acc-stat-value">{sci(eri[0]["max_abs"])}</span><span class="acc-stat-label">同じく i 型までのすべての組（{num(eri[0]["samples"])} 個の値）</span></li>
        <li><span class="acc-stat-value">{sci(max(r["max_rel"] for r in eri))}</span><span class="acc-stat-label">4 中心クーロン積分と微分の最大相対誤差（シェルセットの最大値に対して）</span></li>
        <li><span class="acc-stat-value">{sci(perm_max)}</span><span class="acc-stat-label">参照値どうしの食い違いの最大（ブラとケットを入れ替えた計算との相対差）</span></li>
      </ul>
      <div class="prose acc-prose">
        {li(
            f"<strong>i 型までの高い角運動量を含め、丸め誤差の水準で一致します。</strong>実在の分子と基底関数の 4 中心クーロン積分では、最大の角運動量が d 以下の組の絶対誤差は、積分値で {sci(low[0]['max_abs'])} 以下、1 次微分で {sci(low[1]['max_abs'])} 以下、2 次微分で {sci(low[2]['max_abs'])} 以下でした（値そのものが大きい、内殻の鋭い関数の組を含みます）。"
            f"h 型・i 型を含む組でも、絶対誤差の最大は積分値で {sci(lmax('eri4', 0, 5, 6))}、1 次微分で {sci(lmax('eri4', 1, 5, 5))}（g 型までの 2 次微分で {sci(lmax('eri4', 2, 4, 4))}）に収まっています。",
            f"<strong>高い角運動量の Direct Rys 経路も、引き算の水平移送を使わない直接 4 中心漸化式で計算しています。</strong>相対誤差（シェルセットの最大値に対する誤差）は全体で {sci(max_rel)} 以下で、最も条件の悪い組でも {digits} 桁程度は正しい値が得られています（表 1-1）。"
            f"ベンゼンとエタノール（cc-pV6Z）の (ii|ii) を、独立な一般 McMurchie–Davidson 経路や Rys 根の差し替えと比べて検証した結果でも、既定の経路の最大絶対誤差は {sci(cause_def6)}（一般 MD 経路は {sci(cause_gen6)}）であり、対の中のシェルの順序にも依存しません（<a href=\"#cause\">06 節</a>）。",
            f"<strong>他の積分も同じ水準です。</strong>3 中心・2 中心のクーロン積分、他の 10 種の二電子演算子、重なり・運動エネルギー・核引力の一電子積分の相対誤差は、最大 {sci(max(r['max_rel'] for rs in others for r in rs))} でした（表 1-2）。",
            f"<strong>実在しない厳しい条件でも精度は保たれます。</strong>乱数で作ったシェル（実在の基底関数にはない、鋭い h 型・i 型の関数と広がった関数が近接する組を含む）でも、絶対誤差は最大 {sci(max(r['max_abs'] for r in rnd))}、相対誤差は最大 {sci(max(r['max_rel'] for r in rnd))} と、実在の分子と同じ水準に収まりました（<a href=\"#eri\">05 節</a>）。",
            f"<strong><code class=\"libaoint-api\">Engine</code> の既定の精度設定には注意が必要です。</strong>既定の設定（<code>precision</code> = 計算機イプシロン、<code>ScreeningMethod::Original</code>）では、4 中心クーロン積分の組の {scr_frac} が計算されずに 0 とされます。"
            f"その中に、10<sup>−12</sup> 以上の値を持つ組が {num(n_drop12)} 個あり、最大は {sci(drop_max)}（{sysname(wd['mol'], wd['basis'])} の {html.escape(wd['quartet'])}）でした。丸め誤差より何桁も大きい誤差です。"
            f"<code>precision = 0</code> を指定すれば、この誤差はありません（<a href=\"#screening\">07 節</a>）。",
            f"<strong>参照値は十分に正確です。</strong>ブラとケットを入れ替えて計算し直した参照値との差は、相対で {sci(perm_max)} 以下でした。倍精度の丸め誤差（10<sup>−16</sup>）より {margin} 桁以上小さく、上の誤差はすべて libaoint の倍精度の計算によるものです（<a href=\"#reference\">03 節</a>）。",
        )}
      </div>
      <h3 class="acc-caption">表 1-1　4 中心クーロン積分 (ab|cd) の誤差（実在の分子と基底関数、<code>precision = 0</code>）</h3>
      {range_table(res)}
      <h3 class="acc-caption">表 1-2　積分の種類ごとの誤差（<code>precision = 0</code>）</h3>
      {summary}
    </section>"""))

    S.append(T(f"""
    <section class="wrap section" id="environment" aria-labelledby="environment-title">
      <h2 class="section-title" id="environment-title"><span class="sec-num">02</span>Test environment</h2>
      <div class="prose acc-prose">
        <p>The measurements were made on a single PC, with libaoint compiled by the usual procedure (a Release build).</p>
      </div>
      {env}
      <div class="prose acc-prose">
        <h3>Compiler options for the library</h3>
        <p>This is the compile command for the library sources (103 files), as recorded in <code>build/compile_commands.json</code>. The include paths have been rewritten as relative paths.</p>
        <pre><code>{html.escape(ENV["flags_lib"])}</code></pre>
        {li(
            "On this CPU, <code>-march=native</code> resolves to <code>-march=znver1</code> and uses AVX2 and FMA instructions.",
            "<code>-ffp-contract=fast</code> is enabled by default in GCC. A multiply-add a × b + c is fused into a single FMA instruction and rounded once.",
            "<code>-ffast-math</code> and its components (such as <code>-fassociative-math</code> and <code>-ffinite-math-only</code>) are not used. "
            "The order of floating-point operations follows the IEEE 754 rules.",
            "<code>-O3</code> appears twice because the CMake default for Release and libaoint's own setting overlap.",
        )}
        <h3>Compiler options for the verification program</h3>
        <p>The verification program <code>benchmarks/accuracy_q128.cpp</code> is built as the CMake target <code>accuracy_q128</code>. Because <code>__float128</code> is a GCC extension, GNU extensions are enabled.
          Combining the compile and link steps that CMake runs into one gives the equivalent of the following command.</p>
        <pre><code>{html.escape(ENV["flags_tool"])}</code></pre>
        <p>Quadruple-precision arithmetic is carried out by the software implementations in libgcc and libquadmath, and is not affected by the CPU instruction set or the optimization options.</p>
      </div>
    </section>""", f"""
    <section class="wrap section" id="environment" aria-labelledby="environment-title">
      <h2 class="section-title" id="environment-title"><span class="sec-num">02</span>検証環境</h2>
      <div class="prose acc-prose">
        <p>1 台の PC で、libaoint を通常の手順（Release ビルド）でコンパイルして測りました。</p>
      </div>
      {env}
      <div class="prose acc-prose">
        <h3>ライブラリのコンパイルオプション</h3>
        <p><code>build/compile_commands.json</code> に記録された、ライブラリのソース（103 ファイル）のコンパイルコマンドです。インクルードパスは相対パスに書き直しています。</p>
        <pre><code>{html.escape(ENV["flags_lib"])}</code></pre>
        {li(
            "<code>-march=native</code> は、この CPU では <code>-march=znver1</code> になり、AVX2 と FMA の命令を使います。",
            "GCC の既定で <code>-ffp-contract=fast</code> が有効です。積和 a × b + c は FMA 命令 1 つにまとめられ、丸めは 1 回になります。",
            "<code>-ffast-math</code> やその一部（<code>-fassociative-math</code>、<code>-ffinite-math-only</code> など）は使っていません。浮動小数点演算の順序は IEEE 754 の規則のままです。",
            "<code>-O3</code> が 2 回現れるのは、CMake の Release の既定値と libaoint の設定が重なるためです。",
        )}
        <h3>検証プログラムのコンパイルオプション</h3>
        <p>検証プログラム <code>benchmarks/accuracy_q128.cpp</code> は、CMake のターゲット <code>accuracy_q128</code> としてビルドします。<code>__float128</code> は GCC の拡張なので、GNU 拡張を有効にしています。
          CMake が実行するコンパイルとリンクを 1 つにまとめると、次のコマンドに相当します。</p>
        <pre><code>{html.escape(ENV["flags_tool"])}</code></pre>
        <p>4 倍精度の演算は libgcc と libquadmath のソフトウェア実装で行われ、CPU の命令セットや最適化オプションには左右されません。</p>
      </div>
    </section>"""))

    S.append(T(f"""
    <section class="wrap section" id="reference" aria-labelledby="reference-title">
      <h2 class="section-title" id="reference-title"><span class="sec-num">03</span>How the reference values are computed</h2>
      <div class="prose acc-prose">
        <h3>Method</h3>
        <p>The reference values are computed with an implementation of the McMurchie–Davidson method written separately from the libaoint library itself
          (<code>tests/reference_eri.hpp</code>, <code>tests/reference_1e.hpp</code>, <code>tests/reference_kernels.hpp</code>).
          All arithmetic is done with GCC's <code>__float128</code> (IEEE 754 binary128, 113-bit significand, about 34 decimal digits) and libquadmath functions (<code>expq</code>, <code>erfq</code>, <code>sqrtq</code> and so on).
          This is not arbitrary precision, but it carries 18 more digits than double precision (about 16 digits), which is enough to measure the error of double-precision results.</p>
        <p>For each quartet of primitive Gaussians, the bra and ket products are expanded in Hermite Gaussians (expansion coefficients E) and combined with the Hermite integrals R<sub>tuv</sub>.</p>
        <p class="formula">(ab|cd) = 2π<sup>5/2</sup> / (pq√(p + q)) · Σ<sub>tuv</sub> E<sup>ab</sup><sub>tuv</sub> Σ<sub>τνφ</sub> (−1)<sup>τ+ν+φ</sup> E<sup>cd</sup><sub>τνφ</sub> R<sub>t+τ, u+ν, v+φ</sub>(ρ, <b>PQ</b>)</p>
        <p>Here p and q are the sums of the bra and ket exponents, ρ = pq / (p + q), and <b>PQ</b> is the vector connecting the centers of the two Gaussian products.
          R<sub>tuv</sub> is obtained from a recurrence that starts from the Boys function F<sub>n</sub>(T) (T = ρ|PQ|²).
          Contraction simply multiplies the values of the primitive quartets by the contraction coefficients and sums them, and spherical-harmonic shells are built as linear combinations of Cartesian components.
          The coordinate rotation, Rys quadrature, generated kernels, SIMD and interpolation tables that libaoint itself uses are not used.</p>
        <h3>Boys function</h3>
        <p>F<sub>n</sub>(T) = ∫<sub>0</sub><sup>1</sup> t<sup>2n</sup> exp(−T t²) dt is evaluated by one of two methods, depending on the size of T.</p>
        {li(
            "T &lt; 30: the series with only positive terms, F<sub>n</sub>(T) = e<sup>−T</sup> Σ<sub>k≥0</sub> (2T)<sup>k</sup> / [(2n + 1)(2n + 3) ⋯ (2n + 2k + 1)], is summed until a term falls below 10<sup>−36</sup> times the sum. "
            "There are no subtractions, so no cancellation occurs.",
            "T ≥ 30: starting from F<sub>0</sub>(T) = ½ √(π / T) erf(√T), the upward recurrence F<sub>n+1</sub> = [(2n + 1) F<sub>n</sub> − e<sup>−T</sup>] / 2T is used.",
        )}
        <h3>Derivatives</h3>
        <p>Derivatives with respect to nuclear coordinates are not obtained by numerical differentiation. They are built from integrals with the angular momentum raised by one and lowered by one, by applying the identity for the derivative of a Cartesian Gaussian with respect to its center once or twice.</p>
        <p class="formula">∂g<sub>a</sub> / ∂A<sub>i</sub> = 2α g<sub>a+1<sub>i</sub></sub> − a<sub>i</sub> g<sub>a−1<sub>i</sub></sub></p>
        <p>Each differentiated center is computed directly, without substitution by translational invariance. Derivatives with respect to the positions of the point charges (nuclear attraction integrals) are obtained by raising the indices of R<sub>tuv</sub>.</p>
        <h3>Operators other than Coulomb</h3>
        <p>Two-electron integrals with an isotropic kernel g(<var>r</var><sub>12</sub>) can be computed simply by replacing the Boys function in the formula above with the core integral G<sub>n</sub>(ρ, T) of each kernel.</p>
        <p class="formula">∫ exp(−ρ|<b>r</b> − <b>R</b>|²) g(<var>r</var>) d³<var>r</var> = (2π / ρ) G<sub>0</sub>(T), G<sub>n</sub>(T) = (−d/dT)<sup>n</sup> G<sub>0</sub>(T), T = ρR²</p>
        <p>Gaussian-type kernels have closed-form expressions, and kernels containing erf can be written with the Boys function. For Slater-type and Yukawa-type kernels, the integral J<sub>k</sub>(T, U) is computed by tanh-sinh quadrature (double-exponential numerical integration).
          The step size is halved repeatedly to confirm that the value no longer changes to within 10<sup>−29</sup> in relative terms. The formulas for each operator are in the table in <a href="#operators">Section 09</a>.</p>
        <h3>One-electron integrals</h3>
        <p>Overlap and kinetic energy integrals are computed with the same Hermite expansion, and nuclear attraction integrals with R<sub>tuv</sub>. The kinetic energy is evaluated directly in quadruple precision from the symmetric gradient form T = ½⟨∇a|∇b⟩, without the library's SIMD batching or shared tables.</p>
        <h3>What is shared with libaoint</h3>
        <p>The reference calculation takes the following three things from libaoint. An error in any of them would not be found by the comparison.</p>
        {li(
            "<strong>Shell data.</strong> Exponents, center coordinates, and normalized contraction coefficients (the double-precision values converted to quadruple precision as they are).",
            "<strong>Transformation coefficients to spherical harmonics.</strong> The coefficients that build real spherical-harmonic components from Cartesian components.",
            "<strong>Component order and normalization conventions.</strong> The same conventions as libint2.",
        )}
        <p>Of these, the normalization and the magnitudes of the transformation coefficients were checked in quadruple precision by confirming, for every shell, that the overlap integral of the shell with itself is the identity matrix (last row of the table below).
          Whether the component order and the sign conventions are correct is outside the scope of this verification.</p>
        <h3>Checks of the reference values themselves</h3>
        <p>That the reference calculation is correct and sufficiently precise was confirmed without using libaoint's integral code.
          In the checks that compare reference values with each other, the largest deviation is {sci(ref_dev)}, more than {margin} orders of magnitude smaller than double-precision rounding error (10<sup>−16</sup>).</p>
      </div>
      {selfcheck}
      <div class="integral-notes">
        <p>The comparison with central differences can confirm agreement only down to the truncation error of the difference (about 10<sup>−14</sup>). It serves as a check that the formulas for G<sub>n</sub> contain no mistakes.</p>
        <p>The deviation in the normalization (about 10<sup>−15</sup>) is the rounding of the normalization factors that libaoint computes in double precision. The reference values use the same factors, so this rounding is not included in the errors from Section 05 onward.</p>
      </div>
    </section>""", f"""
    <section class="wrap section" id="reference" aria-labelledby="reference-title">
      <h2 class="section-title" id="reference-title"><span class="sec-num">03</span>参照値の計算方法</h2>
      <div class="prose acc-prose">
        <h3>方法</h3>
        <p>参照値は、libaoint のライブラリ本体とは別に書いた McMurchie–Davidson 法の実装で計算します
          （<code>tests/reference_eri.hpp</code>、<code>tests/reference_1e.hpp</code>、<code>tests/reference_kernels.hpp</code>）。
          すべての演算を GCC の <code>__float128</code>（IEEE 754 binary128、仮数部 113 ビット、10 進で約 34 桁）と libquadmath の関数（<code>expq</code>、<code>erfq</code>、<code>sqrtq</code> など）で行います。
          任意精度ではありませんが、倍精度（約 16 桁）より 18 桁多く、倍精度の結果の誤差を測るには十分です。</p>
        <p>原始ガウス関数の 4 つ組ごとに、ブラとケットの積をエルミートガウス関数で展開し（展開係数 E）、エルミート積分 R<sub>tuv</sub> と組み合わせます。</p>
        <p class="formula">(ab|cd) = 2π<sup>5/2</sup> / (pq√(p + q)) · Σ<sub>tuv</sub> E<sup>ab</sup><sub>tuv</sub> Σ<sub>τνφ</sub> (−1)<sup>τ+ν+φ</sup> E<sup>cd</sup><sub>τνφ</sub> R<sub>t+τ, u+ν, v+φ</sub>(ρ, <b>PQ</b>)</p>
        <p>p、q はブラとケットの指数の和、ρ = pq / (p + q)、<b>PQ</b> は 2 つのガウス積の中心を結ぶベクトルです。
          R<sub>tuv</sub> は、Boys 関数 F<sub>n</sub>(T)（T = ρ|PQ|²）から始まる漸化式で求めます。
          縮約は、原始関数の 4 つ組の値に縮約係数を掛けて足すだけで、球面調和関数型のシェルは直交座標型の成分の一次結合として作ります。
          libaoint 本体が使う座標系の回転、Rys 求積、生成したカーネル、SIMD、補間表は使いません。</p>
        <h3>Boys 関数</h3>
        <p>F<sub>n</sub>(T) = ∫<sub>0</sub><sup>1</sup> t<sup>2n</sup> exp(−T t²) dt は、T の大きさで 2 つの方法を使い分けます。</p>
        {li(
            "T &lt; 30：正の項だけからなる級数 F<sub>n</sub>(T) = e<sup>−T</sup> Σ<sub>k≥0</sub> (2T)<sup>k</sup> / [(2n + 1)(2n + 3) ⋯ (2n + 2k + 1)] を、項が和の 10<sup>−36</sup> 倍未満になるまで足します。引き算がないので桁落ちは起こりません。",
            "T ≥ 30：F<sub>0</sub>(T) = ½ √(π / T) erf(√T) から、上向きの漸化式 F<sub>n+1</sub> = [(2n + 1) F<sub>n</sub> − e<sup>−T</sup>] / 2T で求めます。",
        )}
        <h3>微分</h3>
        <p>原子核座標についての微分は数値微分ではなく、直交座標型ガウス関数の中心についての微分の恒等式を 1 回または 2 回使って、角運動量を 1 つ上げた積分と 1 つ下げた積分から作ります。</p>
        <p class="formula">∂g<sub>a</sub> / ∂A<sub>i</sub> = 2α g<sub>a+1<sub>i</sub></sub> − a<sub>i</sub> g<sub>a−1<sub>i</sub></sub></p>
        <p>微分する中心ごとに直接計算し、並進不変性による置き換えは使いません。点電荷の位置についての微分（核引力積分）は、R<sub>tuv</sub> の添字を上げて求めます。</p>
        <h3>クーロン以外の演算子</h3>
        <p>等方的な核 g(<var>r</var><sub>12</sub>) を持つ二電子積分は、上の式の Boys 関数を、核ごとのコア積分 G<sub>n</sub>(ρ, T) に置き換えるだけで計算できます。</p>
        <p class="formula">∫ exp(−ρ|<b>r</b> − <b>R</b>|²) g(<var>r</var>) d³<var>r</var> = (2π / ρ) G<sub>0</sub>(T)、　G<sub>n</sub>(T) = (−d/dT)<sup>n</sup> G<sub>0</sub>(T)、　T = ρR²</p>
        <p>ガウス型の核は閉じた式で、erf を含む核は Boys 関数で書けます。スレーター型と湯川型の核は、積分 J<sub>k</sub>(T, U) を tanh-sinh 求積（二重指数関数型の数値積分）で計算します。
          刻みを半分にしながら、相対で 10<sup>−29</sup> まで値が変わらなくなることを確かめています。演算子ごとの式は <a href="#operators">09 節</a>の表にあります。</p>
        <h3>一電子積分</h3>
        <p>重なり積分と運動エネルギー積分は同じエルミート展開で、核引力積分は R<sub>tuv</sub> で計算します。運動エネルギーは対称な勾配形式 T = ½⟨∇a|∇b⟩ を、ライブラリの SIMD バッチ化や共有テーブルを使わず 4 倍精度で直接評価します。</p>
        <h3>libaoint と共有しているもの</h3>
        <p>参照値は次の 3 つを libaoint から受け取ります。この 3 つに誤りがあっても、比較では見つかりません。</p>
        {li(
            "<strong>シェルのデータ。</strong>指数、中心の座標、規格化した縮約係数（倍精度の値をそのまま 4 倍精度に直したもの）。",
            "<strong>球面調和関数への変換係数。</strong>直交座標型の成分から実球面調和関数型の成分を作る係数。",
            "<strong>成分の並び順と規格化の規約。</strong>libint2 と同じ規約です。",
        )}
        <p>このうち規格化と変換係数の大きさは、すべてのシェルについて、シェル自身との重なり積分が単位行列になることを 4 倍精度で確かめました（下の表の最後の行）。
          成分の並び順と符号の規約が正しいことは、この検証の対象ではありません。</p>
        <h3>参照値そのものの確認</h3>
        <p>参照値の計算が正しく、精度が十分であることを、libaoint の積分のコードを使わずに確かめました。
          参照値どうしを比べる確認では、ずれは最大 {sci(ref_dev)} で、倍精度の丸め誤差（10<sup>−16</sup>）より {margin} 桁以上小さい値です。</p>
      </div>
      {selfcheck}
      <div class="integral-notes">
        <p>中心差分との比較は、差分の打ち切り誤差（10<sup>−14</sup> 程度）までしか確かめられません。G<sub>n</sub> の式に誤りがないことの確認です。</p>
        <p>規格化のずれ（10<sup>−15</sup> 程度）は、libaoint が倍精度で求めた規格化係数の丸めです。参照値は同じ係数を使うので、この丸めは 05 節以降の誤差には含まれません。</p>
      </div>
    </section>"""))

    S.append(T(f"""
    <section class="wrap section" id="sampling" aria-labelledby="sampling-title">
      <h2 class="section-title" id="sampling-title"><span class="sec-num">04</span>Sample selection and definition of the error</h2>
      <div class="prose acc-prose">
        <h3>Why the measurement uses samples</h3>
        <p>Computing the quadruple-precision reference values is many orders of magnitude slower than libaoint's own computation (for a tuple of four i-type shells, a single value takes nearly one second).
          Because all the integrals of a whole molecule cannot be compared, shell tuples are selected at random and compared.
          The measurement centers on four-center two-electron integrals and their derivatives because they have the most computation paths and the largest total angular momentum, and are therefore the most prone to error.</p>
        <h3>Molecules and basis sets</h3>
        <p>The selection ranges from small basis sets to basis sets containing i-type functions (ℓ = 6), and includes ones with diffuse functions (aug-) and one containing a transition metal.
          Benzene is a planar molecule, so tuples with all four centers in the same plane occur. Ethanol is in a conformation without symmetry (gauche) and is placed tilted with respect to the coordinate axes.
          In these basis sets, shells of d type and higher are spherical-harmonic shells. Cartesian shells of d type and higher are measured with the random shells described below.</p>
      </div>
      {systems}
      <div class="prose acc-prose">
        <h3>How shell tuples are selected</h3>
        <p>Selecting uniformly from the shells of a basis set would yield almost nothing but s- and p-type shells, so tuples are selected separately for each value of L, the maximum angular momentum in the tuple (stratification).</p>
        {li(
            "<strong>mix:</strong> One shell has angular momentum L; for each remaining shell, an angular momentum from 0 to L is chosen uniformly, and one shell of that angular momentum is selected.",
            "<strong>top:</strong> Tuples in which every shell has angular momentum L. This guarantees that the tuples with the largest total angular momentum ((ii|ii) for i type) are included.",
            "Half of the tuples are built only from the shells of one atom and of the atoms within 4.5 bohr of it (integrals with large values). "
            "The other half is selected from the whole molecule.",
            "No tuple is selected twice. The random seed is fixed, so the same options give the same sample regardless of the number of threads.",
        )}
        <p>For each selected tuple, the values to compare are chosen from the shell sets that libaoint returns. Integral values have a single shell set.
          For derivatives, several shell sets are chosen at random from the shell sets for each set of differentiation coordinates (for four centers, 12 for first derivatives and 78 for second derivatives).
          In each shell set, the element with the largest absolute value and a few randomly chosen elements are compared with the reference values.</p>
        <h3>Definition of the error</h3>
        {li(
            "<strong>Absolute error</strong>: |libaoint value − reference value|, in atomic units.",
            "<strong>Relative error</strong>: the absolute error divided by the largest absolute value in the shell set the value belongs to. "
            "Dividing by the value of each element would give meaninglessly large numbers for elements that are nearly 0 by symmetry, so the magnitude of the shell set is used as the scale. "
            "It is evaluated only for shell sets whose largest absolute value is 10<sup>−6</sup> or more.",
            "<strong>99th percentile, RMS</strong>: the 99th percentile and the root mean square of the absolute errors of the samples in that row.",
        )}
        <h3>Engine settings</h3>
        <p>All values were computed with the shell-level API <code class="libaoint-api">Engine</code>::<code class="libaoint-api">compute</code>. For two-electron integrals, the same tuples were computed with the following three settings. The errors in Sections 05, 08 and 09 are those of the first setting.</p>
        {li(
            "<code>precision = 0</code>: no screening. Only the numerical error of the kernels appears.",
            "Default settings: <code>precision</code> = machine epsilon (2.2 × 10<sup>−16</sup>), <code>ScreeningMethod::Original</code>. "
            "These are the settings used when the arguments are omitted.",
            "<code>precision</code> = machine epsilon, <code>ScreeningMethod::Conservative</code>.",
        )}
        <p>One-electron integrals have no screening, so there is only one setting. <code class="libaoint-api">Evaluator</code>, which computes whole matrices at once, calls the same internal engine, but values obtained through <code class="libaoint-api">Evaluator</code> are not compared in this measurement.</p>
        <h3>Random shells</h3>
        <p>As a harsher condition than real basis sets, four-center Coulomb integrals were also measured with randomly generated shells.
          Each shell has one to three primitives, exponents 10<sup>u</sup> (u uniformly random from −1.2 to 1.3), contraction coefficients uniformly random from 0.2 to 1, and a center uniformly random inside a cube with 3 bohr edges.
          For each angular momentum from 0 to 6, 48 shells are generated; shells with ℓ ≥ 1 are made spherical-harmonic or Cartesian with probability 1/2 each.
          Tight and diffuse functions of high angular momentum sit about 1 bohr apart, so the conditions are worse than in actual calculations.</p>
      </div>
    </section>""", f"""
    <section class="wrap section" id="sampling" aria-labelledby="sampling-title">
      <h2 class="section-title" id="sampling-title"><span class="sec-num">04</span>標本の選び方と誤差の定義</h2>
      <div class="prose acc-prose">
        <h3>なぜ標本で測るか</h3>
        <p>4 倍精度の参照値の計算は、libaoint の計算より何桁も遅くなります（i 型のシェル 4 つの組では、1 つの値に 1 秒近くかかります）。
          分子全体の積分をすべて比べることはできないので、シェルの組を乱数で選んで比べます。
          4 中心の二電子積分とその微分を測定の中心にしたのは、計算の経路が最も多く、角運動量の合計が最も大きくなり、誤差が最も出やすいためです。</p>
        <h3>分子と基底関数</h3>
        <p>小さい基底関数から i 型（ℓ = 6）を含む基底関数まで、広がった関数を含むもの（aug-）、遷移金属を含むものを選びました。
          ベンゼンは平面分子で、4 つの中心が同じ平面にある組が現れます。エタノールは対称性のない配置（gauche 形）で、座標軸に対して傾けて置いています。
          これらの基底関数では、d 型以上のシェルは球面調和関数型です。直交座標型の d 型以上のシェルは、後で述べるランダムなシェルで測っています。</p>
      </div>
      {systems}
      <div class="prose acc-prose">
        <h3>シェルの組の選び方</h3>
        <p>基底関数のシェルから一様に選ぶと s 型と p 型ばかりになるので、組の中で最大の角運動量 L ごとに分けて選びます（層別）。</p>
        {li(
            "<strong>mix：</strong>1 つのシェルは角運動量 L、残りのシェルは 0 から L までの角運動量を一様に選び、その角運動量のシェルから 1 つを選びます。",
            "<strong>top：</strong>すべてのシェルが角運動量 L の組です。角運動量の合計が最大になる組（i 型なら (ii|ii)）を必ず含めるためのものです。",
            "組の半分は、1 つの原子とそこから 4.5 bohr 以内の原子のシェルだけで作ります（値の大きい積分）。残りの半分は分子全体から選びます。",
            "同じ組は 2 度選びません。乱数の種は固定で、同じオプションなら何スレッドで実行しても同じ標本になります。",
        )}
        <p>選んだ組ごとに、libaoint が返すシェルセットから比べる値を選びます。積分値はシェルセットが 1 つです。
          微分では、微分する座標の組ごとのシェルセット（4 中心なら 1 次微分で 12 個、2 次微分で 78 個）から乱数でいくつか選びます。
          それぞれのシェルセットで、絶対値が最大の要素と、乱数で選んだ数個の要素を参照値と比べます。</p>
        <h3>誤差の定義</h3>
        {li(
            "<strong>絶対誤差</strong>：|libaoint の値 − 参照値|。原子単位です。",
            "<strong>相対誤差</strong>：絶対誤差を、その値が属するシェルセットの最大の絶対値で割ったもの。要素ごとの値で割ると、対称性でほぼ 0 になる要素で意味のない大きな値になるので、シェルセットの大きさを基準にします。最大の絶対値が 10<sup>−6</sup> 以上のシェルセットだけで求めます。",
            "<strong>99% 点、RMS</strong>：その行の標本の絶対誤差の 99 パーセンタイルと二乗平均平方根。",
        )}
        <h3>エンジンの設定</h3>
        <p>値はすべて、シェル単位の API <code class="libaoint-api">Engine</code>::<code class="libaoint-api">compute</code> で計算しました。二電子積分は、同じ組を次の 3 つの設定で計算しています。05・08・09 節の誤差は 1 番目の設定のものです。</p>
        {li(
            "<code>precision = 0</code>：スクリーニングを使いません。カーネルの数値誤差だけが現れます。",
            "既定の設定：<code>precision</code> = 計算機イプシロン（2.2 × 10<sup>−16</sup>）、<code>ScreeningMethod::Original</code>。引数を省略したときの設定です。",
            "<code>precision</code> = 計算機イプシロン、<code>ScreeningMethod::Conservative</code>。",
        )}
        <p>一電子積分にはスクリーニングがないので、設定は 1 つです。行列をまとめて計算する <code class="libaoint-api">Evaluator</code> は同じ内部エンジンを呼びますが、<code class="libaoint-api">Evaluator</code> を通した値はこの測定では比べていません。</p>
        <h3>ランダムなシェル</h3>
        <p>実在の基底関数より厳しい条件として、乱数で作ったシェルでも 4 中心クーロン積分を測りました。
          原始関数は 1 個から 3 個、指数は 10<sup>u</sup>（u は −1.2 から 1.3 の一様乱数）、縮約係数は 0.2 から 1、中心は 1 辺 3 bohr の立方体の中の一様乱数です。
          角運動量 0 から 6 までのそれぞれに 48 個のシェルを作り、ℓ ≥ 1 のシェルは球面調和関数型と直交座標型を確率 1/2 ずつで選んでいます。
          鋭い関数と広がった関数が高い角運動量で 1 bohr ほどの距離に並ぶので、実際の計算より条件は悪くなります。</p>
      </div>
    </section>"""))

    S.append(T(f"""
    <section class="wrap section" id="eri" aria-labelledby="eri-title">
      <h2 class="section-title" id="eri-title"><span class="sec-num">05</span>Four-center Coulomb integrals (ab|cd)</h2>
      <div class="prose acc-prose">
        <p>For nine pairings of real molecules and basis sets, {num(eri[0]["samples"])} integral values, {num(eri[1]["samples"])} first derivatives and {num(eri[2]["samples"])} second derivatives were compared.
          The supported angular momenta are ℓ ≤ 6 for integral values, ℓ ≤ 5 for first derivatives and ℓ ≤ 4 for second derivatives (<a href="derivatives.html">Supported derivatives</a>).</p>
      </div>
      {fig_dist}
      <details class="acc-details">
        <summary>View the values of Figure 1 as a table</summary>
        {hist_table(res)}
      </details>
      {fig_l}
      <div class="prose acc-prose">
        <h3>Errors by angular momentum</h3>
        <p>Not only for tuples up to d type but also for tuples in which all four shells have a high angular momentum from f to i type (top), the absolute errors of the integral values, first derivatives and second derivatives all stay at the level of rounding error (on the order of 10<sup>−16</sup> to 10<sup>−15</sup>, and of 10<sup>−14</sup> for tuples with large values).
          Because the Direct Rys path used for tuples of high angular momentum does not use horizontal transfer (subtraction) and instead builds the angular momentum on the four centers directly with the vertical recurrence relation, cancellation is not amplified as the angular momentum increases (<a href="#cause">Section 06</a>).</p>
        <p>For second derivatives, the absolute error can reach {sci(w20["err"])} even for tuples of s-type shells only (L = 0). This happens for a tuple of tight core s-type functions in {sysname(w20["mol"], w20["basis"])}, where the second derivative itself is as large as {val(abs(float(w20["value"])))}.
          The relative error of this value is {sci(w20["err"] / abs(float(w20["value"])))}; the absolute error is proportional to the magnitude of the value.</p>
      </div>
      <h3 class="acc-caption">Table 5-1. Integral values (no derivatives)</h3>
      {byl_table(res, "eri4", 0, "Errors of the integral values of four-center Coulomb integrals")}
      <h3 class="acc-caption">Table 5-2. First derivatives</h3>
      {byl_table(res, "eri4", 1, "Errors of the first derivatives of four-center Coulomb integrals")}
      <h3 class="acc-caption">Table 5-3. Second derivatives</h3>
      {byl_table(res, "eri4", 2, "Errors of the second derivatives of four-center Coulomb integrals")}
      <div class="integral-notes">
        <p>“Tuples” is the number of shell tuples compared, and “Values” is the number of integrals (derivatives) compared. “Abs. max”, “99th pct.” and “RMS” refer to the absolute error, and “Rel. max” is the maximum relative error.</p>
      </div>
      <div class="prose acc-prose">
        <h3>Errors by molecule and basis set</h3>
        <p>There is no large difference between molecules or basis sets: cc-pV5Z and cc-pV6Z, which contain h- and i-type functions, aug-cc-pVQZ, which contains diffuse functions, and TiCl₄ / def2-TZVP, which contains a transition metal, all stay at the level of rounding error.</p>
      </div>
      <h3 class="acc-caption">Table 5-4. Maximum absolute and relative errors by molecule and basis set</h3>
      {system_table(res, "eri4")}
      <div class="prose acc-prose">
        <h3>Random shells</h3>
        <p>With randomly generated shells, the maximum absolute error was {sci(rnd[0]["max_abs"])} for integral values, {sci(rnd[1]["max_abs"])} for first derivatives and {sci(rnd[2]["max_abs"])} for second derivatives,
          and the maximum relative error was {sci(max(r["max_rel"] for r in rnd))}. The numbers of values are {num(rnd[0]["samples"])}, {num(rnd[1]["samples"])} and {num(rnd[2]["samples"])}, respectively.</p>
        <p>Under these conditions the exponents are widely scattered, and tight functions of high angular momentum that do not occur in real basis sets sit about 1 bohr from diffuse functions. Even so, no growth of the error is seen for tuples containing h- or i-type shells,
          and the errors stay at the same level of rounding error as for tuples up to d type (maximum absolute error {sci(rnd_low)}) (Tables 5-5 to 5-7).</p>
      </div>
      <details class="acc-details">
        <summary>View the tables by angular momentum for random shells</summary>
        <h3 class="acc-caption">Table 5-5. Random shells: integral values</h3>
        {byl_table(res, "rand", 0, "Errors of the integral values for random shells")}
        <h3 class="acc-caption">Table 5-6. Random shells: first derivatives</h3>
        {byl_table(res, "rand", 1, "Errors of the first derivatives for random shells")}
        <h3 class="acc-caption">Table 5-7. Random shells: second derivatives</h3>
        {byl_table(res, "rand", 2, "Errors of the second derivatives for random shells")}
      </details>
      <div class="prose acc-prose">
        <h3>Values with the largest errors</h3>
        <p>These are the values with the largest absolute error and the largest relative error in each measurement. Tuples are written with angular momentum symbols; (hh|hh) denotes a tuple of four h-type shells.</p>
      </div>
      <h3 class="acc-caption">Table 5-8. Values with the largest errors</h3>
      {worst_table(res, [("eri4", "Real molecules"), ("rand", "Random shells")])}
    </section>""", f"""
    <section class="wrap section" id="eri" aria-labelledby="eri-title">
      <h2 class="section-title" id="eri-title"><span class="sec-num">05</span>4 中心クーロン積分 (ab|cd)</h2>
      <div class="prose acc-prose">
        <p>実在の分子と基底関数 9 通りで、積分値 {num(eri[0]["samples"])} 個、1 次微分 {num(eri[1]["samples"])} 個、2 次微分 {num(eri[2]["samples"])} 個を比べました。
          使える角運動量は、積分値で ℓ ≤ 6、1 次微分で ℓ ≤ 5、2 次微分で ℓ ≤ 4 です（<a href="derivatives.html">計算できる微分</a>）。</p>
      </div>
      {fig_dist}
      <details class="acc-details">
        <summary>図 1 の値を表で見る</summary>
        {hist_table(res)}
      </details>
      {fig_l}
      <div class="prose acc-prose">
        <h3>角運動量ごとの誤差</h3>
        <p>d 型までの組だけでなく、f 型から i 型までの高い角運動量を 4 つとも含む組（top）でも、積分値・1 次微分・2 次微分の絶対誤差はすべて丸め誤差の水準（10<sup>−16</sup> から 10<sup>−15</sup> 台、値の大きい組で 10<sup>−14</sup> 台）に収まっています。
          高い角運動量の組に使われる Direct Rys 経路が水平移送（引き算）を使わず、4 つの中心の角運動量を垂直漸化式で直接組み立てているため、角運動量が上がっても桁落ちが増幅しません（<a href="#cause">06 節</a>）。</p>
        <p>2 次微分では、s 型だけの組（L = 0）でも絶対誤差が {sci(w20["err"])} になることがあります。{sysname(w20["mol"], w20["basis"])} の内殻の鋭い s 型関数の組で、2 次微分の値そのものが {val(abs(float(w20["value"])))} と大きいためです。
          この値の相対誤差は {sci(w20["err"] / abs(float(w20["value"])))} で、絶対誤差は値の大きさに比例しています。</p>
      </div>
      <h3 class="acc-caption">表 5-1　積分値（微分なし）</h3>
      {byl_table(res, "eri4", 0, "4 中心クーロン積分の積分値の誤差")}
      <h3 class="acc-caption">表 5-2　1 次微分</h3>
      {byl_table(res, "eri4", 1, "4 中心クーロン積分の 1 次微分の誤差")}
      <h3 class="acc-caption">表 5-3　2 次微分</h3>
      {byl_table(res, "eri4", 2, "4 中心クーロン積分の 2 次微分の誤差")}
      <div class="integral-notes">
        <p>「組の数」は比べたシェルの組の数、「値の数」は比べた積分（微分）の数です。「絶対・最大」「99% 点」「RMS」は絶対誤差、「相対・最大」は相対誤差の最大です。</p>
      </div>
      <div class="prose acc-prose">
        <h3>分子と基底関数ごとの誤差</h3>
        <p>分子や基底関数による大きな違いはなく、h 型と i 型を含む cc-pV5Z・cc-pV6Z、広がった関数を含む aug-cc-pVQZ、遷移金属を含む TiCl₄ / def2-TZVP のいずれも丸め誤差の水準に収まっています。</p>
      </div>
      <h3 class="acc-caption">表 5-4　分子と基底関数ごとの絶対誤差と相対誤差の最大</h3>
      {system_table(res, "eri4")}
      <div class="prose acc-prose">
        <h3>ランダムなシェル</h3>
        <p>乱数で作ったシェルでは、絶対誤差の最大は積分値で {sci(rnd[0]["max_abs"])}、1 次微分で {sci(rnd[1]["max_abs"])}、2 次微分で {sci(rnd[2]["max_abs"])}、
          相対誤差の最大は {sci(max(r["max_rel"] for r in rnd))} でした。値の数は順に {num(rnd[0]["samples"])}、{num(rnd[1]["samples"])}、{num(rnd[2]["samples"])} 個です。</p>
        <p>指数が広く散らばり、実在の基底関数にはない鋭い高角運動量の関数と広がった関数が 1 bohr ほどの距離に並ぶ条件ですが、h 型・i 型を含む組でも誤差の増大は見られず、
          d 型までの組（絶対誤差は最大 {sci(rnd_low)}）と同じ丸め誤差の水準に収まっています（表 5-5 から 5-7）。</p>
      </div>
      <details class="acc-details">
        <summary>ランダムなシェルの角運動量ごとの表を見る</summary>
        <h3 class="acc-caption">表 5-5　ランダムなシェル：積分値</h3>
        {byl_table(res, "rand", 0, "ランダムなシェルの積分値の誤差")}
        <h3 class="acc-caption">表 5-6　ランダムなシェル：1 次微分</h3>
        {byl_table(res, "rand", 1, "ランダムなシェルの 1 次微分の誤差")}
        <h3 class="acc-caption">表 5-7　ランダムなシェル：2 次微分</h3>
        {byl_table(res, "rand", 2, "ランダムなシェルの 2 次微分の誤差")}
      </details>
      <div class="prose acc-prose">
        <h3>誤差が最大だった値</h3>
        <p>それぞれの測定で、絶対誤差と相対誤差が最大だった値です。組の表記は角運動量の記号で、(hh|hh) は h 型のシェル 4 つの組を表します。</p>
      </div>
      <h3 class="acc-caption">表 5-8　誤差が最大だった値</h3>
      {worst_table(res, [("eri4", "実在の分子"), ("rand", "ランダムなシェル")])}
    </section>"""))

    S.append(cause_section(cause, res))

    S.append(T(f"""
    <section class="wrap section" id="screening" aria-labelledby="screening-title">
      <h2 class="section-title" id="screening-title"><span class="sec-num">07</span>Precision settings and quartet screening</h2>
      <div class="prose acc-prose">
        <p>The errors up to this point are for the setting without screening (<code>precision = 0</code>). With the default settings of <code class="libaoint-api">Engine</code>, a separate error is added.</p>
        <h3>Screening in Engine</h3>
        <p>When <code class="libaoint-api">Engine</code> estimates that a shell tuple of a two-electron integral is negligibly small, it returns “no result” (<code>results()[0] == nullptr</code>) without computing it. The caller treats that shell set as 0.
          It estimates the bra pair and the ket pair separately and drops the tuples for which the product falls short of <code>precision</code>. The default value of <code>precision</code> is machine epsilon (2.2 × 10<sup>−16</sup>). There are two ways of estimating a pair.</p>
        {li(
            "<strong><code>ScreeningMethod::Original</code> (default):</strong> The product of the largest contraction coefficient and exp(−μ|AB|²) (μ = αβ / (α + β)). "
            "This is the same definition as the libint2 default.",
            "<strong><code>ScreeningMethod::Conservative</code>:</strong> An estimate of the pair integral that also includes the prefactor, the polynomial part, and the number of primitive pairs.",
        )}
        <p>Separately from this, even within a tuple that is computed, primitive pairs for which |c<sub>a</sub> c<sub>b</sub>| exp(−μ|AB|²) is below <code>precision</code> are skipped. This test is common to both methods.</p>
        <h3>Comparison of the three settings</h3>
        <p>The same tuples were computed with the three settings. “Largest dropped value” is the largest absolute value of the true values (reference values) in the shell sets that were treated as 0, and it is the error as it stands. “Max error of computed tuples” is the maximum error of the tuples that were not treated as 0.</p>
      </div>
      <h3 class="acc-caption">Table 7-1. Tuples treated as 0 and errors, by setting</h3>
      {screening_table(res)}
      <div class="prose acc-prose">
        {li(
            f"<strong>With the default settings, non-negligible values are dropped.</strong> For the four-center Coulomb integrals of real molecules, {num(n_drop12)} of the tuples treated as 0 have values of 10<sup>−12</sup> or more, the largest being {sci(drop_max)}. "
            f"This is many orders of magnitude larger than the error of the computed tuples (at most {sci(max(r['def_max_kept'] for r in eri))}), so the error with the default settings is determined by this screening.",
            "<strong>The cause lies in the estimate.</strong> The Original estimate does not include the polynomial part r<sup>ℓ</sup> of the functions. "
            "For pairs with high angular momentum and distant centers, the polynomial part becomes large midway between the two centers, so the estimate is far smaller than the true value. "
            f"The dropped values grow with the angular momentum: they were at most {sci(drop_sp)} for tuples of s- and p-type shells only, and at most {sci(drop_hi)} for tuples containing h- or i-type shells (Table 7-2).",
            f"<strong>With Conservative, the values lost are smaller.</strong> The values in the tuples treated as 0 were at most {sci(cons_drop_max)}. "
            f"However, the maximum error of the computed tuples is {sci(cons_kept)}, larger than with <code>precision = 0</code> ({sci(max(r['max_abs'] for r in eri))}). "
            "Tuples that Original would have dropped entirely are now computed, but within those tuples the primitive-pair test, which has the same weakness as above, takes effect. "
            f"Examining the tuple with the largest error ({html.escape(wc['quartet'])} of {sysname(wc['mol'], wc['basis'])}) with <code>--inspect</code> shows that Conservative decides to compute it, yet all the returned values are 0, and the value {sci(wc['bmax'])} is lost outright.",
            f"<strong>For random shells and two-center integrals, the dropped values remain small.</strong> The values dropped for random shells were at most {sci(rnd_drop)}. "
            "This is presumably because the centers lie inside a cube with 3 bohr edges, so there are no distant pairs. "
            "No tuple was treated as 0 for two-center integrals.",
        )}
        <p><strong>When you need accuracy down to the level of rounding error, pass <code>precision = 0</code> to <code class="libaoint-api">Engine</code>.</strong> Use the fifth constructor argument or <code>set_precision(0)</code>.
          To skip the computation of small integrals, you can choose <code>ScreeningMethod::Conservative</code>. In this measurement, the error added by Conservative was at most {sci(max(cons_kept, cons_drop_max))}.
          For <code class="libaoint-api">Evaluator</code>, which computes whole matrices at once, <code>precision</code> defaults to 0, and the decision to skip quartets is made with the Schwarz bound and <code>cutoff</code> (<a href="eri/jk.html#screening">the guide to the J and K matrices</a>).</p>
      </div>
      <h3 class="acc-caption">Table 7-2. Tuples treated as 0 with the default settings (four-center Coulomb of real molecules, by angular momentum)</h3>
      {screening_l_table(res)}
      <div class="integral-notes">
        <p>The figures in parentheses under “Tuples treated as 0” are fractions of the tuples compared. The four columns to the right give the number of tuples treated as 0 whose compared values included a value of at least that magnitude (the 10<sup>−16</sup> column also includes the tuples of 10<sup>−14</sup> or more).</p>
      </div>
      <h3 class="acc-caption">Table 7-3. By molecule and basis set (four-center Coulomb, total over derivative orders 0 to 2)</h3>
      {screening_system_table(res)}
      <h3 class="acc-caption">Table 7-4. Tuples with the largest values dropped by the default settings</h3>
      {dropped_table(res)}
      <div class="integral-notes">
        <p>{example}</p>
      </div>
    </section>""", f"""
    <section class="wrap section" id="screening" aria-labelledby="screening-title">
      <h2 class="section-title" id="screening-title"><span class="sec-num">07</span>精度の設定と 4 つ組のスクリーニング</h2>
      <div class="prose acc-prose">
        <p>ここまでの誤差は、スクリーニングを使わない設定（<code>precision = 0</code>）のものです。<code class="libaoint-api">Engine</code> の既定の設定では、これとは別の誤差が加わります。</p>
        <h3>Engine のスクリーニング</h3>
        <p><code class="libaoint-api">Engine</code> は、二電子積分のシェルの組が無視できるほど小さいと見積もると、計算せずに「結果なし」（<code>results()[0] == nullptr</code>）を返します。呼び出し側はそのシェルセットを 0 として扱います。
          ブラの対とケットの対をそれぞれ見積もり、その積が <code>precision</code> に届かない組を落とします。<code>precision</code> の既定値は計算機イプシロン（2.2 × 10<sup>−16</sup>）です。対の見積もり方は 2 つあります。</p>
        {li(
            "<strong><code>ScreeningMethod::Original</code>（既定）：</strong>縮約係数の最大値と exp(−μ|AB|²) の積（μ = αβ / (α + β)）。libint2 の既定と同じ定義です。",
            "<strong><code>ScreeningMethod::Conservative</code>：</strong>前の係数、多項式の部分、原始関数の対の数も含めた、対の積分の見積もり。",
        )}
        <p>これとは別に、計算する組の中でも、|c<sub>a</sub> c<sub>b</sub>| exp(−μ|AB|²) が <code>precision</code> 未満の原始関数の対は省かれます。この判定は 2 つの方法に共通です。</p>
        <h3>3 つの設定の比較</h3>
        <p>同じ組を 3 つの設定で計算しました。「落とされた値の最大」は、0 とされたシェルセットにあった本当の値（参照値）の絶対値の最大で、そのまま誤差になります。「計算した組の誤差の最大」は、0 とされなかった組の誤差の最大です。</p>
      </div>
      <h3 class="acc-caption">表 7-1　設定ごとの、0 とされた組と誤差</h3>
      {screening_table(res)}
      <div class="prose acc-prose">
        {li(
            f"<strong>既定の設定では、無視できない値が落とされます。</strong>実在の分子の 4 中心クーロン積分では、0 とされた組のうち {num(n_drop12)} 個が 10<sup>−12</sup> 以上の値を持ち、最大は {sci(drop_max)} でした。"
            f"計算した組の誤差（最大 {sci(max(r['def_max_kept'] for r in eri))}）より何桁も大きく、既定の設定での誤差はこのスクリーニングで決まります。",
            "<strong>原因は見積もりにあります。</strong>Original の見積もりは、関数の多項式の部分 r<sup>ℓ</sup> を含みません。角運動量が高く中心が離れた対では、2 つの中心の中間で多項式の部分が大きくなるので、見積もりは本当の値よりずっと小さくなります。"
            f"落とされる値は角運動量とともに大きくなり、s・p 型だけの組では最大 {sci(drop_sp)}、h 型・i 型を含む組では最大 {sci(drop_hi)} でした（表 7-2）。",
            f"<strong>Conservative では、失われる値は小さくなります。</strong>0 とされた組にあった値は最大 {sci(cons_drop_max)} でした。ただし、計算した組の誤差の最大は {sci(cons_kept)} で、<code>precision = 0</code> のとき（{sci(max(r['max_abs'] for r in eri))}）より大きくなります。"
            "Original なら丸ごと落とされていた組が計算されるようになりますが、その組の中で、上と同じ弱点を持つ原始関数の対の判定が効くためです。"
            f"誤差が最大だった組（{sysname(wc['mol'], wc['basis'])} の {html.escape(wc['quartet'])}）を <code>--inspect</code> で調べると、Conservative は計算する組と判定しますが、返した値はすべて 0 で、値 {sci(wc['bmax'])} がそのまま失われていました。",
            f"<strong>ランダムなシェルと 2 中心積分では、落とされる値は小さいままです。</strong>ランダムなシェルで落とされた値は最大 {sci(rnd_drop)} でした。中心が 1 辺 3 bohr の立方体の中にあり、離れた対がないためと考えられます。2 中心積分で 0 とされた組はありませんでした。",
        )}
        <p><strong>丸め誤差の水準までの精度が必要なときは、<code class="libaoint-api">Engine</code> に <code>precision = 0</code> を渡してください。</strong>コンストラクタの第 5 引数、または <code>set_precision(0)</code> です。
          小さい積分の計算を省きたいときは <code>ScreeningMethod::Conservative</code> を選べます。この測定では、Conservative で加わった誤差は最大 {sci(max(cons_kept, cons_drop_max))} でした。
          行列をまとめて計算する <code class="libaoint-api">Evaluator</code> の <code>precision</code> は既定値が 0 で、4 つ組を省く判定は Schwarz の上限と <code>cutoff</code> で行います（<a href="eri/jk.html#screening">J・K 行列のガイド</a>）。</p>
      </div>
      <h3 class="acc-caption">表 7-2　既定の設定で 0 とされた組（実在の分子の 4 中心クーロン、角運動量ごと）</h3>
      {screening_l_table(res)}
      <div class="integral-notes">
        <p>「0 とされた組」の括弧内は、比べた組に対する割合です。右の 4 列は、0 とされた組のうち、比べた値の中にその大きさ以上の値があった組の数です（10<sup>−16</sup> の列は 10<sup>−14</sup> 以上の組も含みます）。</p>
      </div>
      <h3 class="acc-caption">表 7-3　分子と基底関数ごと（4 中心クーロン、微分次数 0 から 2 の合計）</h3>
      {screening_system_table(res)}
      <h3 class="acc-caption">表 7-4　既定の設定で落とされた値が最大だった組</h3>
      {dropped_table(res)}
      <div class="integral-notes">
        <p>{example}</p>
      </div>
    </section>"""))

    S.append(T(f"""
    <section class="wrap section" id="fitting" aria-labelledby="fitting-title">
      <h2 class="section-title" id="fitting-title"><span class="sec-num">08</span>Three-center and two-center Coulomb integrals</h2>
      <div class="prose acc-prose">
        <p>The three-center integrals (P|cd) and two-center integrals (P|Q) used in density fitting were measured for three pairings of an orbital basis and an auxiliary basis
          (benzene with cc-pVTZ and cc-pVTZ-JKFIT, ethanol with cc-pV5Z and cc-pV5Z-JKFIT, and TiCl₄ with def2-TZVP and def2-TZVP-JK). P and Q are auxiliary basis shells and go up to ℓ = 6.</p>
      </div>
      <h3 class="acc-caption">Table 8-1. Errors of three-center and two-center Coulomb integrals</h3>
      {plain_table(df_rows, "Errors of three-center and two-center Coulomb integrals")}
      <h3 class="acc-caption">Table 8-2. Maximum absolute error by angular momentum</h3>
      {generic_byl(res, "df", [("3-center (P|cd)", {"braket": "xs_xx"}), ("2-center (P|Q)", {"braket": "xs_xs"})], "Maximum absolute error of three-center and two-center Coulomb integrals by angular momentum")}
      <div class="integral-notes">
        <p>L is the maximum angular momentum in the tuple. Three-center derivatives are supported for orbital shells up to ℓ ≤ 5 (first) and ℓ ≤ 4 (second), and for auxiliary basis shells up to ℓ ≤ 6 and ℓ ≤ 5, respectively.</p>
      </div>
    </section>""", f"""
    <section class="wrap section" id="fitting" aria-labelledby="fitting-title">
      <h2 class="section-title" id="fitting-title"><span class="sec-num">08</span>3 中心・2 中心のクーロン積分</h2>
      <div class="prose acc-prose">
        <p>密度フィッティングで使う 3 中心積分 (P|cd) と 2 中心積分 (P|Q) を、軌道の基底関数と補助基底の 3 通りの組み合わせ
          （ベンゼン cc-pVTZ と cc-pVTZ-JKFIT、エタノール cc-pV5Z と cc-pV5Z-JKFIT、TiCl₄ def2-TZVP と def2-TZVP-JK）で測りました。P、Q は補助基底のシェルで、ℓ = 6 まで含みます。</p>
      </div>
      <h3 class="acc-caption">表 8-1　3 中心・2 中心クーロン積分の誤差</h3>
      {plain_table(df_rows, "3 中心・2 中心クーロン積分の誤差")}
      <h3 class="acc-caption">表 8-2　角運動量ごとの最大絶対誤差</h3>
      {generic_byl(res, "df", [("3 中心 (P|cd)", {"braket": "xs_xx"}), ("2 中心 (P|Q)", {"braket": "xs_xs"})], "3 中心・2 中心クーロン積分の角運動量ごとの最大絶対誤差")}
      <div class="integral-notes">
        <p>L は組の中で最大の角運動量です。3 中心の微分は軌道のシェルが ℓ ≤ 5（1 次）、ℓ ≤ 4（2 次）、補助基底のシェルが ℓ ≤ 6、ℓ ≤ 5 まで使えます。</p>
      </div>
    </section>"""))

    S.append(T(f"""
    <section class="wrap section" id="operators" aria-labelledby="operators-title">
      <h2 class="section-title" id="operators-title"><span class="sec-num">09</span>Other two-electron operators</h2>
      <div class="prose acc-prose">
        <p>The four-center integrals (ab|W|cd) of the 10 two-electron operators other than Coulomb were measured for ethanol with cc-pVTZ and H₂O with aug-cc-pVQZ. Tuples were selected with mix only, and the angular momentum goes up to g type.</p>
      </div>
      <h3 class="acc-caption">Table 9-1. Operators measured</h3>
      {ops_def}
      <h3 class="acc-caption">Table 9-2. Errors by operator</h3>
      {ops_table}
      <div class="integral-notes">
        <p>“Values” is the number of integrals (derivatives) compared, “Abs. max” is the maximum absolute error, and “Rel. max” is the maximum relative error.</p>
      </div>
    </section>""", f"""
    <section class="wrap section" id="operators" aria-labelledby="operators-title">
      <h2 class="section-title" id="operators-title"><span class="sec-num">09</span>他の二電子演算子</h2>
      <div class="prose acc-prose">
        <p>クーロン以外の 10 種の二電子演算子の 4 中心積分 (ab|W|cd) を、エタノール cc-pVTZ と H₂O aug-cc-pVQZ で測りました。組の選び方は mix だけで、角運動量は g 型までです。</p>
      </div>
      <h3 class="acc-caption">表 9-1　測定した演算子</h3>
      {ops_def}
      <h3 class="acc-caption">表 9-2　演算子ごとの誤差</h3>
      {ops_table}
      <div class="integral-notes">
        <p>「値の数」は比べた積分（微分）の数、「絶対・最大」は絶対誤差の最大、「相対・最大」は相対誤差の最大です。</p>
      </div>
    </section>"""))

    S.append(T(f"""
    <section class="wrap section" id="one-electron" aria-labelledby="one-electron-title">
      <h2 class="section-title" id="one-electron-title"><span class="sec-num">10</span>One-electron integrals</h2>
      <div class="prose acc-prose">
        <p>Overlap integrals, kinetic energy integrals and nuclear attraction integrals (the potential with all nuclei of the molecule as point charges) were measured for benzene with cc-pVTZ, ethanol with cc-pV6Z, H₂O with aug-cc-pVQZ and TiCl₄ with def2-TZVP.
          The derivatives of the nuclear attraction integrals include derivatives with respect to the positions of the point charges as well as derivatives with respect to the shell centers.</p>
      </div>
      <h3 class="acc-caption">Table 10-1. Errors of one-electron integrals</h3>
      {plain_table(one_rows, "Errors of one-electron integrals")}
      <div class="prose acc-prose">
        <p>For tight functions, the derivatives of the nuclear attraction and kinetic energy integrals are themselves large (the largest second-derivative value is {sci(one["kinetic"][2]["max_value"])} for kinetic energy and {sci(one["nuclear"][2]["max_value"])} for nuclear attraction).
          The absolute error grows in proportion, but the relative error is at the same level as for the other integrals.</p>
      </div>
      <h3 class="acc-caption">Table 10-2. Maximum absolute error by angular momentum</h3>
      {generic_byl(res, "one", [(OPNAME[LANG][o], {"oper": o, "braket": "x_x"}) for o in ("overlap", "kinetic", "nuclear")], "Maximum absolute error of one-electron integrals by angular momentum")}
    </section>""", f"""
    <section class="wrap section" id="one-electron" aria-labelledby="one-electron-title">
      <h2 class="section-title" id="one-electron-title"><span class="sec-num">10</span>一電子積分</h2>
      <div class="prose acc-prose">
        <p>重なり積分、運動エネルギー積分、核引力積分（分子の全原子核を点電荷とするポテンシャル）を、ベンゼン cc-pVTZ、エタノール cc-pV6Z、H₂O aug-cc-pVQZ、TiCl₄ def2-TZVP で測りました。
          核引力積分の微分には、シェルの中心についての微分のほかに、点電荷の位置についての微分を含みます。</p>
      </div>
      <h3 class="acc-caption">表 10-1　一電子積分の誤差</h3>
      {plain_table(one_rows, "一電子積分の誤差")}
      <div class="prose acc-prose">
        <p>核引力積分と運動エネルギー積分の微分は、鋭い関数で値そのものが大きくなります（2 次微分の値の最大は、運動エネルギーで {sci(one["kinetic"][2]["max_value"])}、核引力で {sci(one["nuclear"][2]["max_value"])}）。
          絶対誤差はそれに比例して大きくなりますが、相対誤差は他の積分と同じ水準です。</p>
      </div>
      <h3 class="acc-caption">表 10-2　角運動量ごとの最大絶対誤差</h3>
      {generic_byl(res, "one", [(OPNAME[LANG][o], {"oper": o, "braket": "x_x"}) for o in ("overlap", "kinetic", "nuclear")], "一電子積分の角運動量ごとの最大絶対誤差")}
    </section>"""))

    S.append(T(f"""
    <section class="wrap section" id="limits" aria-labelledby="limits-title">
      <h2 class="section-title" id="limits-title"><span class="sec-num">11</span>What was not measured, and caveats</h2>
      <div class="prose acc-prose">
        {li(
            "<strong>The measurement is based on samples.</strong> A “max” in the tables is the maximum among the values compared, not an upper bound over all integrals. "
            "A larger sample could reveal larger errors.",
            "<strong>The sample is stratified.</strong> Tuples of high angular momentum are selected more often than their actual share. "
            "The distributions in Figure 1 and the RMS values do not reflect the frequencies with which integrals occur in actual calculations.",
            "<strong>Integrals not measured.</strong> Electric multipoles (Cartesian and spherical), the relativistic nuclear potential term (opVop), the electrostatic potential at grid points, three-center overlap, finite Gaussian nuclei, and the three-center and two-center integrals of operators other than Coulomb. "
            "No quadruple-precision reference implementation exists for these yet.",
            "<strong>APIs not measured.</strong> Values obtained through <code class=\"libaoint-api\">Evaluator</code> (<code>compute_matrix</code>, <code>compute2</code>, <code>compute3c_batch</code>, <code>contract_fock</code>, <code>contract_2body_deriv{1,2}</code> and so on) and through the C and Fortran APIs. "
            "The internal engine is shared, but this measurement goes only through <code class=\"libaoint-api\">Engine</code>::<code class=\"libaoint-api\">compute</code>. "
            "Screening with the Schwarz bound is also out of scope.",
            "<strong>The results are from a single environment.</strong> With a different compiler, different optimization options or a different CPU (FMA, SIMD width), the order of operations and the rounding change, and so do the trailing digits. "
            "The order of magnitude of the error is unlikely to change, but this has not been checked.",
            "<strong>The errors are those of individual integrals.</strong> The errors of quantities that sum integrals, such as the Fock matrix, the energy or the gradient, were not measured.",
            "<strong>CUDA GPU backend.</strong> The errors of <code>libaoint::gpu</code> (<code>libaoint_gpu</code>)—including four-, three-, and two-center block evaluation, <code class=\"libaoint-api\">GridPotentialEngine</code>, <code class=\"libaoint-api\">ThreeCenterOverlapEngine</code>, all 22 operators, direct contractions such as <code>contract_fock</code> and <code>contract_2body_deriv{1,2}</code>, and DSchwarz <code>cutoff</code> screening—are measured separately in <a href=\"gpu-accuracy.html\">GPU accuracy verification</a>.",
            "<strong>Shared inputs.</strong> The reference values also use libaoint's normalized contraction coefficients and transformation coefficients to spherical harmonics (<a href=\"#reference\">Section 03</a>).",
        )}
      </div>
    </section>""", f"""
    <section class="wrap section" id="limits" aria-labelledby="limits-title">
      <h2 class="section-title" id="limits-title"><span class="sec-num">11</span>測定していない範囲と注意</h2>
      <div class="prose acc-prose">
        {li(
            "<strong>標本による測定です。</strong>表の「最大」は比べた値の中での最大で、すべての積分についての上限ではありません。標本を増やせば、より大きい誤差が見つかる可能性があります。",
            "<strong>層別した標本です。</strong>高い角運動量の組を実際の割合より多く選んでいます。図 1 の分布や RMS は、実際の計算で現れる積分の頻度を反映したものではありません。",
            "<strong>測定していない積分。</strong>電気多極子（直交座標・球面）、相対論的な核ポテンシャル項（opVop）、グリッド点の静電ポテンシャル、3 中心重なり、有限の大きさのガウス型の核、クーロン以外の演算子の 3 中心・2 中心積分。4 倍精度の参照実装がまだありません。",
            "<strong>測定していない API。</strong><code class=\"libaoint-api\">Evaluator</code>（<code>compute_matrix</code>、<code>compute2</code>、<code>compute3c_batch</code>、<code>contract_fock</code>、<code>contract_2body_deriv{1,2}</code> など）と C・Fortran の API を通した値。内部エンジンは共通ですが、この測定は <code class=\"libaoint-api\">Engine</code>::<code class=\"libaoint-api\">compute</code> だけを通しています。Schwarz の上限によるスクリーニングも対象外です。",
            "<strong>1 つの環境での結果です。</strong>コンパイラ、最適化オプション、CPU（FMA や SIMD の幅）が変わると、演算の順序と丸めが変わり、末尾の桁は変わります。誤差の桁が変わるとは考えにくいですが、確かめてはいません。",
            "<strong>個々の積分の誤差です。</strong>Fock 行列やエネルギー、勾配のような、積分を足し合わせた量の誤差は測っていません。",
            "<strong>CUDA GPU バックエンド。</strong><code>libaoint::gpu</code>（<code>libaoint_gpu</code>）の 4・3・2 中心ブロック評価、<code class=\"libaoint-api\">GridPotentialEngine</code>、<code class=\"libaoint-api\">ThreeCenterOverlapEngine</code>、全 22 演算子、<code>contract_fock</code> や <code>contract_2body_deriv{1,2}</code> などの直接縮約、および DSchwarz <code>cutoff</code> スクリーニングの誤差は、別途 <a href=\"gpu-accuracy.html\">GPU バックエンドの計算精度検証</a>で測っています。",
            "<strong>共有している入力。</strong>規格化した縮約係数と球面調和関数への変換係数は libaoint のものを参照値でも使っています（<a href=\"#reference\">03 節</a>）。",
        )}
      </div>
    </section>"""))

    S.append(T(f"""
    <section class="wrap section" id="reproduce" aria-labelledby="reproduce-title">
      <h2 class="section-title" id="reproduce-title"><span class="sec-num">12</span>How to reproduce</h2>
      <div class="prose acc-prose">
        <p>The verification program is <code>benchmarks/accuracy_q128.cpp</code>. It requires GCC (<code>__float128</code> and libquadmath) and needs no other integral library such as libint2.
          Specify the location of the basis set files in the usual libaoint way (<code>LIBAOINT_DATADIR</code>; see <a href="guide/basis-data.html">Preparing and passing basis set data</a>).</p>
        <pre><code>cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLIBAOINT_BUILD_BENCHMARKS=ON
cmake --build build --target accuracy_q128

# Measurements for this report (about {minutes(wall)} with 16 threads)
./build/benchmarks/accuracy_q128 --out docs/accuracy/results.jsonl

# Regenerate the HTML of the report
python3 benchmarks/accuracy_report.py</code></pre>
        {li(
            "<code>--groups eri4,rand,df,ops,one,self</code>: selects the kinds of measurement (four-center Coulomb, random shells, three- and two-center, other operators, one-electron, checks of the reference values themselves).",
            "<code>--scale 0.1</code>: multiplies the number of shell tuples by 0.1. Use it for a quick look.",
            "<code>--threads N</code>: the number of threads. The sample is determined by the random seed and does not depend on the number of threads.",
            "<code>--inspect molecule/basis i,j,k,l[,deriv]</code>: examines one tuple of Coulomb integrals in detail. "
            "It prints the exponents and coefficients of the four shells, the errors with the three settings, and the largest returned value. "
            "The shell numbers are those recorded in <code>worst_abs</code> and similar fields of the results file (for example, <code>--inspect benzene/cc-pv6z 139,111,139,111</code>).",
        )}
        <p>The measurement results are JSON with one record per line. The numbers in this report are generated by <code>benchmarks/accuracy_report.py</code> from <a href="../accuracy/results.jsonl"><code>docs/accuracy/results.jsonl</code></a> and from <a href="../accuracy/cause.jsonl"><code>docs/accuracy/cause.jsonl</code></a>, described next.
          Each record also stores the shell numbers, the libaoint value and the reference value (34 digits) of the value with the largest error.</p>
        <h3>Verification of the high angular momentum path (Section 06)</h3>
        <p>The investigation in Section 06 was carried out with <code>benchmarks/accuracy_cause.cpp</code>. The functions that compute the Rys quadrature roots and weights are replaced at link time by the functions in <code>benchmarks/accuracy_rys_override.cpp</code>.
          This file includes the library's <code>src/engine/rys_quad.cpp</code> with the same compiler options as the library and switches between calling it as is and substituting the quadruple-precision values (<code>tests/reference_rys.hpp</code>). A static library build is required.</p>
        <pre><code>cmake --build build --target accuracy_cause accuracy_q128_rys_override

# Measurements for Section 06 (about {minutes(cause.run["wall_seconds"])} with 16 threads)
./build/benchmarks/accuracy_cause --out docs/accuracy/cause.jsonl

# Check of the replacement mechanism itself: the next two outputs are identical except for the timing fields
./build/benchmarks/accuracy_q128 --groups eri4 --scale 0.1 --out plain.jsonl
./build/benchmarks/accuracy_q128_rys_override --groups eri4 --scale 0.1 --out override.jsonl</code></pre>
        <p>In the last check, the error statistics of all 322 records agreed. The only thing that changes from run to run is which value is recorded as the “value with the largest error” when several tuples have the same error.</p>
      </div>
    </section>""", f"""
    <section class="wrap section" id="reproduce" aria-labelledby="reproduce-title">
      <h2 class="section-title" id="reproduce-title"><span class="sec-num">12</span>再現方法</h2>
      <div class="prose acc-prose">
        <p>検証プログラムは <code>benchmarks/accuracy_q128.cpp</code> です。GCC（<code>__float128</code> と libquadmath）が必要で、libint2 などの他の積分ライブラリは要りません。
          基底関数ファイルの場所は、libaoint の通常の方法（<code>LIBAOINT_DATADIR</code>、<a href="guide/basis-data.html">基底関数データの作成と渡し方</a>）で指定します。</p>
        <pre><code>cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLIBAOINT_BUILD_BENCHMARKS=ON
cmake --build build --target accuracy_q128

# 本報告書の測定（16 スレッドで約 {wall / 60:.0f} 分）
./build/benchmarks/accuracy_q128 --out docs/accuracy/results.jsonl

# 報告書の HTML を作り直す
python3 benchmarks/accuracy_report.py</code></pre>
        {li(
            "<code>--groups eri4,rand,df,ops,one,self</code>：測定の種類を選びます（4 中心クーロン、ランダムなシェル、3・2 中心、他の演算子、一電子、参照値そのものの確認）。",
            "<code>--scale 0.1</code>：シェルの組の数を 0.1 倍にします。短時間で様子を見るときに使います。",
            "<code>--threads N</code>：スレッド数。標本は乱数の種で決まり、スレッド数によりません。",
            "<code>--inspect 分子/基底関数 i,j,k,l[,微分次数]</code>：クーロン積分の 1 つの組を詳しく調べます。4 つのシェルの指数と係数、3 つの設定での誤差と、返された値の最大を表示します。シェルの番号は結果ファイルの <code>worst_abs</code> などに記録されたものです（例：<code>--inspect benzene/cc-pv6z 139,111,139,111</code>）。",
        )}
        <p>測定結果は 1 行 1 レコードの JSON です。この報告書の数値は <a href="accuracy/results.jsonl"><code>docs/accuracy/results.jsonl</code></a> と、次の <a href="accuracy/cause.jsonl"><code>docs/accuracy/cause.jsonl</code></a> から、<code>benchmarks/accuracy_report.py</code> で作っています。
          レコードには、誤差が最大だった値のシェルの番号、libaoint の値、参照値（34 桁）も記録しています。</p>
        <h3>高角運動量経路の検証（06 節）</h3>
        <p>06 節の調査は <code>benchmarks/accuracy_cause.cpp</code> で行いました。Rys 求積の根と重みを求める関数は、リンク時に <code>benchmarks/accuracy_rys_override.cpp</code> の関数で置き換えています。
          このファイルは、ライブラリの <code>src/engine/rys_quad.cpp</code> をライブラリと同じコンパイルオプションで取り込み、そのまま呼ぶか、4 倍精度の値（<code>tests/reference_rys.hpp</code>）に差し替えるかを切り替えます。静的ライブラリのビルドが必要です。</p>
        <pre><code>cmake --build build --target accuracy_cause accuracy_q128_rys_override

# 06 節の測定（16 スレッドで約 {cause.run["wall_seconds"] / 60:.0f} 分）
./build/benchmarks/accuracy_cause --out docs/accuracy/cause.jsonl

# 置き換えの仕組みそのものの確認：次の 2 つの出力は、時間の項目のほかは同じになる
./build/benchmarks/accuracy_q128 --groups eri4 --scale 0.1 --out plain.jsonl
./build/benchmarks/accuracy_q128_rys_override --groups eri4 --scale 0.1 --out override.jsonl</code></pre>
        <p>最後の確認では、322 個のレコードの誤差の統計がすべて一致しました。誤差が同じ値の組が複数あるときに、どれを「誤差が最大だった値」として記録するかだけが、実行のたびに変わります。</p>
      </div>
    </section>"""))
    return "\n".join(S)


# The page around the report body (@@BODY@@) and the chart script (@@SCRIPT@@).
PAGE = {
    "en": """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Accuracy verification | libaoint</title>
  <meta name="theme-color" content="#0f1d24">
  <link rel="icon" href="../favicon.svg" type="image/svg+xml">
  <link rel="alternate" hreflang="ja" href="../accuracy.html">
  <link rel="alternate" hreflang="en" href="accuracy.html">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&amp;family=IBM+Plex+Sans+JP:wght@400;500;700&amp;family=STIX+Two+Text:ital,wght@0,400;0,500;1,400&amp;display=swap">
  <link rel="stylesheet" href="../style.css">
  <script src="../site.js" defer></script>
</head>
<body>
  <!-- This page is generated by benchmarks/accuracy_report.py from docs/accuracy/results.jsonl and cause.jsonl.
       Do not edit it directly; fix the script and regenerate the page. -->
  <header class="site-header">
    <div class="wrap">
      <nav class="site-nav" aria-label="Site">
        <a class="brand" href="index.html">
          <svg viewBox="0 0 30 30" aria-hidden="true"><circle cx="11" cy="15" r="8" fill="none" stroke="#6fd1bf" stroke-width="2"/><circle cx="19" cy="15" r="8" fill="none" stroke="#e8efec" stroke-width="2"/><path d="M15 8.07A8 8 0 0 1 15 21.93A8 8 0 0 1 15 8.07Z" fill="#6fd1bf"/></svg>
          libaoint
        </a>
        <ul class="nav-links">
          <li><a href="index.html#integrals">Supported integrals</a></li>
          <li><a href="overlap.html">Getting started</a></li>
          <li><a href="index.html#guides">Embedding guides</a></li>
          <li><a href="https://github.com/hnakada123/libaoint">GitHub</a></li>
          <li><a class="nav-lang" href="../accuracy.html" lang="ja" hreflang="ja">日本語</a></li>
        </ul>
      </nav>
    </div>
  </header>

  <div class="page-head">
    <div class="wrap">
      <div class="page-head-main">
        <nav class="breadcrumb" aria-label="Breadcrumb">
          <ol>
            <li><a href="index.html">Home</a></li>
            <li aria-current="page">Accuracy verification</li>
          </ol>
        </nav>
        <p class="eyebrow">REPORT · ACCURACY</p>
        <h1>Accuracy verification</h1>
        <p class="lead">This report measures the errors of the integrals that libaoint returns, and of their first and second derivatives with respect to nuclear coordinates, against reference values computed independently in quadruple precision.
          It centers on four-center two-electron integrals and also covers three-center and two-center integrals, operators other than Coulomb, and one-electron integrals.
          This page also describes the test environment, the compiler options, how the reference values are computed, and how the samples are selected.</p>
      </div>
      <div class="def-card">
        <p class="eyebrow">Definition of the error</p>
        <span class="math">ε = | I<sub>libaoint</sub> − I<sub>ref</sub> |</span>
        <p>I<sub>ref</sub> is the value computed by the McMurchie–Davidson method in <code>__float128</code> (quadruple precision, about 34 digits). All numbers are in atomic units.</p>
      </div>
    </div>
  </div>

  <nav class="toc-bar" aria-label="On this page">
    <div class="wrap">
      <ol>
        <li><a href="#summary"><span class="toc-num">01</span>Overview</a></li>
        <li><a href="#environment"><span class="toc-num">02</span>Test environment</a></li>
        <li><a href="#reference"><span class="toc-num">03</span>Reference values</a></li>
        <li><a href="#sampling"><span class="toc-num">04</span>Samples and errors</a></li>
        <li><a href="#eri"><span class="toc-num">05</span>4-center Coulomb</a></li>
        <li><a href="#cause"><span class="toc-num">06</span>High angular momentum path</a></li>
        <li><a href="#screening"><span class="toc-num">07</span>Precision settings</a></li>
        <li><a href="#fitting"><span class="toc-num">08</span>3- and 2-center</a></li>
        <li><a href="#operators"><span class="toc-num">09</span>Other operators</a></li>
        <li><a href="#one-electron"><span class="toc-num">10</span>One-electron</a></li>
        <li><a href="#limits"><span class="toc-num">11</span>Scope and caveats</a></li>
        <li><a href="#reproduce"><span class="toc-num">12</span>How to reproduce</a></li>
      </ol>
    </div>
  </nav>

  <main class="ref-page acc-page">
@@BODY@@

    <div class="wrap">
      <nav class="page-nav" aria-label="Previous and next pages">
        <a href="index.html"><span class="page-nav-label">← Back</span><span class="page-nav-title">Home page</span></a>
        <a class="page-nav-next" href="derivatives.html"><span class="page-nav-label">Related →</span><span class="page-nav-title">Supported derivatives</span></a>
      </nav>
    </div>
  </main>

  <footer class="site-footer">
    <div class="wrap">
      <span><span class="footer-brand">libaoint</span> — An integral library for Gaussian-type orbitals</span>
      <span>© 2026 Hiroshi Nakada · <a href="index.html#license">Apache License 2.0</a></span>
      <a href="https://github.com/hnakada123/libaoint">github.com/hnakada123/libaoint</a>
    </div>
  </footer>
@@SCRIPT@@
</body>
</html>
""",
    "ja": """<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>計算精度の検証 | libaoint</title>
  <meta name="theme-color" content="#0f1d24">
  <link rel="icon" href="favicon.svg" type="image/svg+xml">
  <link rel="alternate" hreflang="ja" href="accuracy.html">
  <link rel="alternate" hreflang="en" href="en/accuracy.html">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&amp;family=IBM+Plex+Sans+JP:wght@400;500;700&amp;family=STIX+Two+Text:ital,wght@0,400;0,500;1,400&amp;display=swap">
  <link rel="stylesheet" href="style.css">
  <script src="site.js" defer></script>
</head>
<body>
  <!-- このページは benchmarks/accuracy_report.py が docs/accuracy/results.jsonl と cause.jsonl から作ります。
       直接編集せず、スクリプトを直して作り直してください。 -->
  <header class="site-header">
    <div class="wrap">
      <nav class="site-nav" aria-label="サイト">
        <a class="brand" href="index.html">
          <svg viewBox="0 0 30 30" aria-hidden="true"><circle cx="11" cy="15" r="8" fill="none" stroke="#6fd1bf" stroke-width="2"/><circle cx="19" cy="15" r="8" fill="none" stroke="#e8efec" stroke-width="2"/><path d="M15 8.07A8 8 0 0 1 15 21.93A8 8 0 0 1 15 8.07Z" fill="#6fd1bf"/></svg>
          libaoint
        </a>
        <ul class="nav-links">
          <li><a href="index.html#integrals">計算できる積分</a></li>
          <li><a href="overlap.html">はじめに</a></li>
          <li><a href="index.html#guides">組み込みガイド</a></li>
          <li><a href="https://github.com/hnakada123/libaoint">GitHub</a></li>
          <li><a class="nav-lang" href="en/accuracy.html" lang="en" hreflang="en">English</a></li>
        </ul>
      </nav>
    </div>
  </header>

  <div class="page-head">
    <div class="wrap">
      <div class="page-head-main">
        <nav class="breadcrumb" aria-label="パンくずリスト">
          <ol>
            <li><a href="index.html">トップ</a></li>
            <li aria-current="page">計算精度の検証</li>
          </ol>
        </nav>
        <p class="eyebrow">REPORT · ACCURACY</p>
        <h1>計算精度の検証</h1>
        <p class="lead">libaoint が返す積分と、原子核座標についての 1 次微分・2 次微分の誤差を、4 倍精度で独立に計算した参照値と比べて測りました。
          4 中心の二電子積分を中心に、3 中心・2 中心の積分、クーロン以外の演算子、一電子積分を対象にしています。
          検証環境、コンパイルオプション、参照値の計算方法、標本の選び方もこのページにまとめます。</p>
      </div>
      <div class="def-card">
        <p class="eyebrow">誤差の定義</p>
        <span class="math">ε = | I<sub>libaoint</sub> − I<sub>参照</sub> |</span>
        <p>I<sub>参照</sub> は <code>__float128</code>（4 倍精度、約 34 桁）の McMurchie–Davidson 法で計算した値です。数値は原子単位です。</p>
      </div>
    </div>
  </div>

  <nav class="toc-bar" aria-label="このページの目次">
    <div class="wrap">
      <ol>
        <li><a href="#summary"><span class="toc-num">01</span>概要</a></li>
        <li><a href="#environment"><span class="toc-num">02</span>検証環境</a></li>
        <li><a href="#reference"><span class="toc-num">03</span>参照値</a></li>
        <li><a href="#sampling"><span class="toc-num">04</span>標本と誤差</a></li>
        <li><a href="#eri"><span class="toc-num">05</span>4 中心クーロン</a></li>
        <li><a href="#cause"><span class="toc-num">06</span>高角運動量経路</a></li>
        <li><a href="#screening"><span class="toc-num">07</span>精度の設定</a></li>
        <li><a href="#fitting"><span class="toc-num">08</span>3・2 中心</a></li>
        <li><a href="#operators"><span class="toc-num">09</span>他の演算子</a></li>
        <li><a href="#one-electron"><span class="toc-num">10</span>一電子</a></li>
        <li><a href="#limits"><span class="toc-num">11</span>範囲と注意</a></li>
        <li><a href="#reproduce"><span class="toc-num">12</span>再現方法</a></li>
      </ol>
    </div>
  </nav>

  <main class="ref-page acc-page">
@@BODY@@

    <div class="wrap">
      <nav class="page-nav" aria-label="前後のページ">
        <a href="index.html"><span class="page-nav-label">← 戻る</span><span class="page-nav-title">トップページ</span></a>
        <a class="page-nav-next" href="derivatives.html"><span class="page-nav-label">関連 →</span><span class="page-nav-title">計算できる微分</span></a>
      </nav>
    </div>
  </main>

  <footer class="site-footer">
    <div class="wrap">
      <span><span class="footer-brand">libaoint</span> — ガウス型軌道の積分ライブラリ</span>
      <span>© 2026 Hiroshi Nakada · <a href="index.html#license">Apache License 2.0</a></span>
      <a href="https://github.com/hnakada123/libaoint">github.com/hnakada123/libaoint</a>
    </div>
  </footer>
@@SCRIPT@@
</body>
</html>
""",
}


def main():
    global LANG
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "accuracy" / "results.jsonl"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "accuracy.html"
    cause_src = Path(sys.argv[3]) if len(sys.argv) > 3 else src.with_name("cause.jsonl")
    res = Results(src)
    cause = Cause(cause_src)
    # the English page goes to en/ next to the Japanese one, under the same name
    for LANG, out in (("en", dst.parent / "en" / dst.name), ("ja", dst)):
        page = (PAGE[LANG].replace("@@BODY@@", build(res, cause))
                .replace("@@SCRIPT@@", CHART_SCRIPT.replace("@@COMMENT@@", CHART_COMMENT[LANG])))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page)
        print(f"{out}: {len(page):,} characters from {len(res.rec)} records and "
              f"{len(cause.paths) + len(cause.transfer) + len(cause.roots)} records of the cause analysis")


if __name__ == "__main__":
    main()
