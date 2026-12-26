#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the GPU accuracy verification report, docs/gpu-accuracy.html in
Japanese and docs/en/gpu-accuracy.html in English, from the JSON lines
produced by benchmarks/accuracy_gpu_q128.

    python3 benchmarks/gpu_accuracy_report.py [gpu_results.jsonl [gpu-accuracy.html]]

Defaults: docs/accuracy/gpu_results.jsonl and docs/gpu-accuracy.html (with the
English counterpart written to docs/en/gpu-accuracy.html).

Every measured number in both pages comes directly from gpu_results.jsonl so
the Japanese and English reports stay strictly identical in data, figures,
tables, and section anchors.
"""

import html
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANG = "en"
EPS = 2.220446049250313e-16


def T(en, ja):
    return en if LANG == "en" else ja


def cap(text):
    return text[:1].upper() + text[1:]


def paren(text, note):
    return T(f"{text} ({note})", f"{text}（{note}）")


def minutes(seconds):
    m = max(1, round(seconds / 60))
    return f"{m} minute" if m == 1 else f"{m} minutes"


ENV = {
    "date": "2026-12-22",
    "memory": "31 GiB",
    "flags_cu": (
        "nvcc -DLIBAOINT_DATADIR=\"/usr/share/libint/2.13.1\" \\\n"
        "    -Iinclude -Isrc -Isrc/gpu \\\n"
        "    -O3 -DNDEBUG -std=c++17 \\\n"
        "    \"--generate-code=arch=compute_61,code=[compute_61,sm_61]\" \\\n"
        "    -Xcompiler=-fPIC --expt-relaxed-constexpr"
    ),
    "flags_cxx": (
        "/usr/bin/g++-13 -DLIBAOINT_DATADIR=\"/usr/share/libint/2.13.1\" \\\n"
        "    -Iinclude -Isrc -Isrc/engine \\\n"
        "    -O3 -DNDEBUG -std=c++20 -fPIC -march=native \\\n"
        "    -fstack-protector-strong -fstack-clash-protection -fcf-protection=full \\\n"
        "    -Wp,-U_FORTIFY_SOURCE,-D_FORTIFY_SOURCE=3"
    ),
    "flags_tool": (
        "/usr/bin/g++-13 -Itests -Iinclude -O3 -DNDEBUG -std=gnu++20 \\\n"
        "    benchmarks/accuracy_gpu_q128.cpp \\\n"
        "    build-cuda/libaoint_gpu.a build-cuda/libaoint.a -lcudart -lquadmath"
    ),
}

ENV_TEXT = {
    "en": {
        "gpu": "NVIDIA GeForce GTX 1060 6GB (Pascal architecture, sm_61, Compute Capability 6.1, 6,144 MiB GDDR5, NVIDIA driver 580.196.11)",
        "cpu": "AMD Ryzen 7 2700X (8 cores, 16 threads, Zen+, AVX2 and FMA support)",
        "os": "EndeavourOS (Arch Linux rolling release), Linux 7.3.9-arch1-1, glibc 2.44",
        "cuda": "CUDA Toolkit 12.9 (nvcc V12.9.86, cudart 12.9)",
        "compiler": "GCC 13.4.1 20250801 (g++-13; CUDA host compiler, libstdc++, and libquadmath)",
        "build": "CMake 4.5.2, Ninja 1.13.2",
        "cmake": "CMAKE_BUILD_TYPE=Release, LIBAOINT_ENABLE_CUDA=ON, CMAKE_CUDA_ARCHITECTURES=61, "
                 "LIBAOINT_NATIVE=ON, LIBAOINT_ENABLE_HARDENING=ON, LIBAOINT_BUILD_BENCHMARKS=ON",
        "version": "1.0.0 (main branch)",
        "basis": "Gaussian94 basis set files (/usr/share/libint/2.13.1/basis; only the data files are read, no external integral code is called)",
    },
    "ja": {
        "gpu": "NVIDIA GeForce GTX 1060 6GB（Pascal 世代、sm_61、Compute Capability 6.1、6,144 MiB GDDR5、NVIDIA ドライバ 580.196.11）",
        "cpu": "AMD Ryzen 7 2700X（8 コア 16 スレッド、Zen+、AVX2・FMA 対応）",
        "os": "EndeavourOS（Arch Linux 系ローリングリリース）、Linux 7.3.9-arch1-1、glibc 2.44",
        "cuda": "CUDA Toolkit 12.9（nvcc V12.9.86、cudart 12.9）",
        "compiler": "GCC 13.4.1 20250801（g++-13、CUDA ホストコンパイラ・libstdc++・libquadmath）",
        "build": "CMake 4.5.2、Ninja 1.13.2",
        "cmake": "CMAKE_BUILD_TYPE=Release、LIBAOINT_ENABLE_CUDA=ON、CMAKE_CUDA_ARCHITECTURES=61、"
                 "LIBAOINT_NATIVE=ON、LIBAOINT_ENABLE_HARDENING=ON、LIBAOINT_BUILD_BENCHMARKS=ON",
        "version": "1.0.0（main ブランチ）",
        "basis": "Gaussian94 形式の基底関数ファイル（/usr/share/libint/2.13.1/basis。データファイルを読むだけで外部の積分コードは呼びません）",
    },
}

RAMP = ["#4fb3a2", "#16796e", "#08403a"]
CUTOFF_RAMP = ["#0b8a7a", "#1f6fb2", "#b4541f", "#6a3d9a"]
DERIV = {
    "en": ["Integral values", "First derivatives", "Second derivatives"],
    "ja": ["積分値", "1 次微分", "2 次微分"],
}
AM = "spdfghik"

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
    "cc-pvdz": "cc-pVDZ", "cc-pvtz": "cc-pVTZ", "cc-pvqz": "cc-pVQZ",
    "cc-pv5z": "cc-pV5Z", "cc-pv6z": "cc-pV6Z", "aug-cc-pvqz": "aug-cc-pVQZ",
    "def2-tzvp": "def2-TZVP", "cc-pvtz-jkfit": "cc-pVTZ-JKFIT",
    "cc-pv5z-jkfit": "cc-pV5Z-JKFIT", "def2-tzvp-jk": "def2-TZVP-JK",
    "synth-aux-l7": "synth-aux-l7 (ℓ ≤ 7)", "random-shells": "—",
}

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

OPS_TEXT = {
    "en": {
        "erf_coulomb": ("ω = 0.4", "s<sup>n+1/2</sup> F<sub>n</sub>(sT), s = ω² / (ρ + ω²)"),
        "erfc_coulomb": ("ω = 0.4", "Difference of Coulomb and erf"),
        "erfx_coulomb": ("ω = 0.4, λ = 0.3, σ = 0.8", "Linear combination of Coulomb and erf"),
        "cgtg": ("Geminal G", "Closed form (exponential)"),
        "cgtg_x_coulomb": ("Geminal G", "Finite sum of Boys functions"),
        "delcgtg2": ("Geminal G", "Closed form (γ derivative of Gaussian kernel)"),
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

ONE_NAMES = {
    "en": {
        "overlap": "Overlap ⟨a|b⟩",
        "kinetic": "Kinetic energy ⟨a|−½∇²|b⟩",
        "nuclear": "Nuclear attraction (point charges)",
        "grid_coulomb": "Grid electrostatic potential (1 / |<b>r</b> − <b>R</b><sub>g</sub>|)",
        "grid_erfx": "Grid potential, range-separated (erfx)",
        "overlap_3c": "Three-center overlap ⟨a b c⟩",
    },
    "ja": {
        "overlap": "重なり積分 ⟨a|b⟩",
        "kinetic": "運動エネルギー積分 ⟨a|−½∇²|b⟩",
        "nuclear": "核引力積分（点電荷）",
        "grid_coulomb": "グリッド静電ポテンシャル（1 / |<b>r</b> − <b>R</b><sub>g</sub>|）",
        "grid_erfx": "グリッド静電ポテンシャル（距離分離 erfx）",
        "overlap_3c": "3 中心重なり積分 ⟨a b c⟩",
    },
}


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

class GpuResults:
    def __init__(self, path):
        self.device = {}
        self.basis = {}
        self.self_checks = []
        self.runs = []
        self.rec = {}
        self.op22 = []
        self.contract_q128 = []
        self.contract_real = []
        self.cutoffs = []
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tp = r["type"]
            if tp == "device":
                self.device = r
            elif tp == "basis":
                self.basis[(r["mol"], r["basis"])] = r
            elif tp == "self":
                self.self_checks.append(r)
            elif tp == "run":
                self.runs.append(r)
            elif tp == "record":
                key = (r["group"], r["mol"], r["basis"], r["oper"], r["braket"],
                       r["cls"], r["deriv"], r["L"])
                if key in self.rec:
                    merged = combine([self.rec[key], r])
                    merged.update({
                        "group": r["group"], "mol": r["mol"], "basis": r["basis"],
                        "oper": r["oper"], "braket": r["braket"], "cls": r["cls"],
                        "deriv": r["deriv"], "L": r["L"],
                        "p99_abs": max(self.rec[key].get("p99_abs", 0.0), r.get("p99_abs", 0.0)),
                        "p99_rel": max(self.rec[key].get("p99_rel", 0.0), r.get("p99_rel", 0.0)),
                    })
                    self.rec[key] = merged
                else:
                    self.rec[key] = r
                self.n_raw_records = getattr(self, "n_raw_records", 0) + 1
            elif tp == "op22":
                self.op22.append(r)
            elif tp == "contract_q128":
                self.contract_q128.append(r)
            elif tp == "contract_real":
                self.contract_real.append(r)
            elif tp == "cutoff":
                self.cutoffs.append(r)

    def get(self, group, deriv, L=-1, cls="mix", oper="coulomb", braket="xx_xx", mol="*", basis="*"):
        return self.rec.get((group, mol, basis, oper, braket, cls, deriv, L))

    def both(self, group, deriv, L=-1, **kw):
        return combine([r for r in (self.get(group, deriv, L, "mix", **kw),
                                    self.get(group, deriv, L, "top", **kw)) if r])

    def leaves(self, group=None):
        return [r for k, r in self.rec.items()
                if k[1] != "*" and k[7] != -1 and (group is None or k[0] == group)]

    def systems(self, group):
        seen = []
        for k in self.rec:
            if k[0] == group and k[1] != "*" and (k[1], k[2]) not in seen:
                seen.append((k[1], k[2]))
        return seen


def combine(recs):
    if not recs:
        return None
    n = sum(r["samples"] for r in recs)
    out = {
        "samples": n,
        "tasks": sum(r["tasks"] for r in recs),
        "n_rel": sum(r["n_rel"] for r in recs),
        "ref_seconds": sum(r["ref_seconds"] for r in recs),
        "perm_n": sum(r["perm_n"] for r in recs),
        "hist": [sum(r["hist"][i] for r in recs) for i in range(len(recs[0]["hist"]))],
    }
    for key in ("max_value", "max_abs", "max_rel", "cpu_diff_max_abs",
                "perm_max_abs", "perm_max_rel"):
        out[key] = max(r[key] for r in recs)
    for key in ("rms_abs", "cpu_diff_rms_abs"):
        out[key] = math.sqrt(sum(r["samples"] * r[key] ** 2 for r in recs) / n) if n else 0.0
    out["worst_abs"] = max(recs, key=lambda r: r["max_abs"])["worst_abs"]
    out["worst_rel"] = max(recs, key=lambda r: r["max_rel"])["worst_rel"]
    return out


def parse_worst(s):
    head, tail = s.split(": gpu ")
    parts = head.split(" ")
    sys_s, quartet = parts[0], parts[1]
    val_s, rest = tail.split(" reference ")
    ref_s, rest = rest.split(" |err| ")
    err_s, bmax_s = rest.split(" max|set| ")
    mol, basis = sys_s.split("/")
    return {
        "mol": mol, "basis": basis, "quartet": quartet,
        "value": val_s, "ref": ref_s, "err": float(err_s), "bmax": float(bmax_s),
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def e(x):
    if x is None:
        return "—"
    if x == 0:
        return "0"
    m, ex = f"{x:.1e}".split("e")
    return f"{m}e{int(ex):+03d}"


def sci(x):
    if x == 0:
        return "0"
    m, ex = f"{x:.1e}".split("e")
    return f"{m} × 10<sup>{str(int(ex)).replace('-', '−')}</sup>"


def usci(x):
    if x == 0:
        return "0"
    m, ex = f"{x:.1e}".split("e")
    return f"{m}×10{str(int(ex)).translate(SUP)}"


def val(x):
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


def share(a, b):
    p = 100.0 * a / b
    if p >= 1:
        return f"{p:.1f}%"
    return f"{p:.{1 - math.floor(math.log10(p))}f}%"


def sysname(mol, basis):
    if mol == "random":
        return MOL[LANG][mol]
    m_name = MOL[LANG].get(mol, html.escape(mol))
    b_name = BASIS.get(basis, html.escape(basis))
    return f"{m_name} / {b_name}"


def short_ref(s):
    if "e" in s:
        m, ex = s.split("e", 1)
        keep = 24 if m.startswith("-") else 23
        return html.escape(f"{m[:keep]}e{ex}")
    return html.escape(s[:26])


def cell(c):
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


def li(*items):
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


# ---------------------------------------------------------------------------
# SVG Charts (same accessible crosshair + data-tip design as accuracy.html)
# ---------------------------------------------------------------------------

def pow10(x, y, k, anchor="middle", cls="acc-tick"):
    return (f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">10'
            f'<tspan dy="-5" font-size="9.5">{str(k).replace("-", "−")}</tspan></text>')


def marker(i, x, y, colors=None):
    pal = colors or RAMP
    c = pal[i % len(pal)]
    ring = 'stroke="#ffffff" stroke-width="2"'
    if i % 4 == 0:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{c}" {ring}/>'
    if i % 4 == 1:
        return f'<rect x="{x - 3.8:.1f}" y="{y - 3.8:.1f}" width="7.6" height="7.6" fill="{c}" {ring}/>'
    if i % 4 == 2:
        return (f'<path d="M{x:.1f} {y - 5.2:.1f}L{x + 4.9:.1f} {y + 3.6:.1f}L{x - 4.9:.1f} {y + 3.6:.1f}Z" '
                f'fill="{c}" {ring}/>')
    return (f'<path d="M{x:.1f} {y - 5.0:.1f}L{x + 5.0:.1f} {y:.1f}L{x:.1f} {y + 5.0:.1f}L{x - 5.0:.1f} {y:.1f}Z" '
            f'fill="{c}" {ring}/>')


def legend(names=None, colors=None):
    nms = names or DERIV[LANG]
    pal = colors or RAMP
    items = []
    for i, name in enumerate(nms):
        items.append(
            '<span class="acc-key"><svg viewBox="0 0 34 12" aria-hidden="true">'
            f'<line x1="1" y1="6" x2="33" y2="6" stroke="{pal[i]}" stroke-width="2" stroke-linecap="round"/>'
            f'{marker(i, 17, 6, pal)}</svg>{name}</span>')
    return '<div class="acc-legend">' + "".join(items) + "</div>"


def panel(title, xs, xlabels, xtitle, ytitle, series, ylo, yhi, ylabel, tips, tip_titles,
          refline=None, label_every=1, series_names=None, colors=None):
    W, H = 470, 334
    left, right, top, bottom = 64, 18, 50, 48
    pw, ph = W - left - right, H - top - bottom
    x0, x1 = min(xs), max(xs)
    pal = colors or RAMP
    snames = series_names or DERIV[LANG]

    def X(x):
        return left + (x - x0) / (x1 - x0) * pw

    def Y(y):
        return top + (yhi - y) / (yhi - ylo) * ph

    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']
    s.append(f'<text class="acc-ptitle" x="0" y="14">{title}</text>')
    s.append(f'<text class="acc-atitle" x="0" y="34">{ytitle}</text>')
    step_y = 2 if (yhi - ylo) > 9 else 1
    for k in range(ylo, yhi + 1, step_y):
        s.append(f'<line class="acc-grid" x1="{left}" x2="{W - right}" y1="{Y(k):.1f}" y2="{Y(k):.1f}"/>')
        s.append(ylabel(left - 8, Y(k) + 4, k))
    for i, x in enumerate(xs):
        s.append(f'<line class="acc-grid" x1="{X(x):.1f}" x2="{X(x):.1f}" y1="{top}" y2="{top + ph}"/>')
        if i % label_every == 0:
            s.append(xlabels(X(x), top + ph + 18, i))
    s.append(f'<line class="acc-axis" x1="{left}" x2="{W - right}" y1="{top + ph}" y2="{top + ph}"/>')
    s.append(f'<text class="acc-atitle" x="{left + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">{xtitle}</text>')
    if refline:
        if len(refline) == 2:
            ry = Y(refline[0])
            s.append(f'<line class="acc-ref" x1="{left}" x2="{W - right}" y1="{ry:.1f}" y2="{ry:.1f}"/>')
            s.append(f'<text class="acc-reflabel" x="{W - right - 4}" y="{ry - 5:.1f}" text-anchor="end">{refline[1]}</text>')
        elif len(refline) == 3 and refline[0] == "diag":
            d0 = max(x0, ylo)
            d1 = min(x1, yhi)
            s.append(f'<line class="acc-ref" x1="{X(d0):.1f}" y1="{Y(d0):.1f}" x2="{X(d1):.1f}" y2="{Y(d1):.1f}"/>')
            s.append(f'<text class="acc-reflabel" x="{X(d1) - 6:.1f}" y="{Y(d1) - 6:.1f}" text-anchor="end">{refline[1]}</text>')
    s.append(f'<line class="acc-hair" x1="0" x2="0" y1="{top}" y2="{top + ph}" visibility="hidden"/>')
    for i, ys in enumerate(series):
        pts = [(X(x), Y(y)) for x, y in zip(xs, ys) if y is not None]
        if len(pts) > 1:
            d = "M" + "L".join(f"{px:.1f} {py:.1f}" for px, py in pts)
            s.append(f'<path d="{d}" fill="none" stroke="{pal[i]}" stroke-width="2" '
                     'stroke-linejoin="round" stroke-linecap="round"/>')
    for i, ys in enumerate(series):
        for x, y in zip(xs, ys):
            if y is not None:
                s.append(marker(i, X(x), Y(y), pal))
    s.append("</svg>")
    tip = {
        "w": W, "top": top, "x": [round(X(x), 1) for x in xs], "title": tip_titles,
        "rows": [{"name": snames[i], "color": pal[i], "v": tips[i]} for i in range(len(series))],
    }
    return (f'<div class="acc-panel" data-tip="{html.escape(json.dumps(tip, ensure_ascii=False))}">'
            + "".join(s) + "</div>")


def ccdf_panels(panels):
    ks = list(range(-20, -6))
    last = max(k for _, recs in panels for r in recs for k in ks if sum(r["hist"][k + 21:]))
    ks = [k for k in ks if k <= last + 1]
    ylo = math.floor(min(math.log10(1.0 / r["samples"]) for _, recs in panels for r in recs))
    labels = {0: "100%", -1: "10%", -2: "1%", -3: "0.1%", -4: "0.01%", -5: "0.001%",
              -6: "0.0001%", -7: "0.00001%", -8: "0.000001%"}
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
            title, ks, lambda x, y, i: pow10(x, y, ks[i]),
            T("Absolute error |I_gpu − I_ref|", "絶対誤差 |I_gpu − I_参照|"),
            T("Fraction of values with at least this error", "この誤差以上の値の割合"),
            series, ylo, 0,
            lambda x, y, k: f'<text class="acc-tick" x="{x:.1f}" y="{y:.1f}" text-anchor="end">{labels.get(k, f"10^{k}")}</text>',
            tips, [T("Error", "誤差") + f" ≥ 10{str(k).translate(SUP)}" for k in ks], label_every=2))
    return "".join(out)


def byl_panel(title, res, group, cls, ylo, yhi):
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
        T("Maximum absolute error", "最大絶対誤差"),
        series, ylo, yhi,
        lambda x, y, k: pow10(x, y, k, "end"),
        tips, [paren(f"L = {L}", AM[L]) for L in Ls],
        refline=(math.log10(EPS),
                 T("Double-precision machine epsilon 2.2×10⁻¹⁶", "倍精度の計算機イプシロン 2.2×10⁻¹⁶")))


def cutoff_figure(res):
    by_sys = {}
    for r in res.cutoffs:
        by_sys.setdefault((r["mol"], r["basis"]), []).append(r)
    selected = [k for k in (("benzene", "cc-pvtz"), ("ticl4", "def2-tzvp")) if k in by_sys]
    if not selected:
        selected = list(by_sys.keys())[:2]
    xs = [-14, -12, -10, -8]
    snames = T(["Coulomb J", "Exchange K", "Nuclear gradient (d1)", "3-center RI-J (v_P)"],
               ["クーロン J", "交換 K", "核座標勾配（1 次微分）", "3 中心 RI-J（v_P）"])
    keys = ["J_max_abs", "K_max_abs", "grad_max_abs", "rij_max_abs"]
    panels = []
    for mol, basis in selected:
        rmap = {round(math.log10(r["cutoff"])): r for r in by_sys[(mol, basis)]}
        series, tips = [], []
        for key in keys:
            ys, ts = [], []
            for x in xs:
                v = rmap.get(x, {}).get(key, 0.0)
                if v and v > 0:
                    ys.append(max(-16.0, math.log10(v)))
                    ts.append(usci(v))
                else:
                    ys.append(None)
                    ts.append(None)
            series.append(ys)
            tips.append(ts)
        panels.append(panel(
            cap(sysname(mol, basis)),
            xs,
            lambda x, y, i: pow10(x, y, xs[i]),
            T("Screening threshold cutoff", "スクリーニング閾値 cutoff"),
            T("Maximum difference from cutoff = 0", "cutoff = 0 との最大差"),
            series, -16, -6,
            lambda x, y, k: pow10(x, y, k, "end"),
            tips, [f"cutoff = 10{str(x).translate(SUP)}" for x in xs],
            refline=("diag", T("Error = cutoff", "誤差 = cutoff"), None),
            series_names=snames, colors=CUTOFF_RAMP))
    caption = T(
        "<strong>Figure 3. Density-weighted Schwarz <code>cutoff</code> threshold and maximum contraction error.</strong> "
        "Maximum elementwise difference |out(cutoff) − out(0)| when <code>SchwarzBounds</code> and <code>ShellBlockNorms</code> "
        "are supplied to <code>gpu::contract_fock</code>, <code>gpu::contract_2body_deriv1</code>, and <code>gpu::contract_3c_to_aux</code> "
        "(both axes are logarithmic; the dashed diagonal marks error = cutoff).",
        "<strong>図 3　密度重み付き Schwarz 閾値 <code>cutoff</code> と縮約結果の最大誤差。</strong>"
        "<code>SchwarzBounds</code> と <code>ShellBlockNorms</code> を渡して <code>gpu::contract_fock</code>、"
        "<code>gpu::contract_2body_deriv1</code>、<code>gpu::contract_3c_to_aux</code> を実行したときの、"
        "<code>cutoff = 0</code>（スクリーニングなし）との要素ごとの最大差です（両軸とも対数。斜めの破線は誤差 = cutoff）。")
    return ('<figure class="acc-figure">'
            f"<figcaption>{caption}</figcaption>"
            + legend(snames, CUTOFF_RAMP)
            + '<div class="acc-panels">' + "".join(panels) + "</div></figure>")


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
# Specialized tables
# ---------------------------------------------------------------------------

def range_table(res):
    groups = [
        (T("s, p and d only (L ≤ 2)", "s・p・d だけの組（L ≤ 2）"), 0, 2),
        (T("Containing f (L = 3)", "f を含む組（L = 3）"), 3, 3),
        (T("Containing g (L = 4)", "g を含む組（L = 4）"), 4, 4),
        (T("Containing h or i (L ≥ 5)", "h・i を含む組（L ≥ 5）"), 5, 6),
    ]
    head = [
        [(T("Maximum angular momentum L in the tuple", "組の中で最大の角運動量 L"), 'rowspan="2"')]
        + [(d, 'colspan="3" class="acc-colgroup"') for d in DERIV[LANG]],
        [N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")), N(T("Rel. max", "相対・最大"))] * 3,
    ]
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
    return table(head, rows,
                 T("GPU errors of four-center Coulomb integrals by angular momentum range",
                   "4 中心クーロン積分の GPU 誤差（角運動量の範囲ごと）"),
                 "acc-table acc-wide")


def byl_table(res, group, deriv, label):
    head = [
        [("L", 'rowspan="2"'),
         (T("Tuples with maximum angular momentum L (mix)", "最大の角運動量が L の組（mix）"),
          'colspan="6" class="acc-colgroup"'),
         (T("Tuples with all four shells of angular momentum L (top)", "4 つとも角運動量 L の組（top）"),
          'colspan="5" class="acc-colgroup"')],
        [N(T("Tuples", "組の数")), N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")),
         N(T("99th pct.", "99% 点")), N("RMS"), N(T("Rel. max", "相対・最大")),
         N(T("Tuples", "組の数")), N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")),
         N("RMS"), N(T("Rel. max", "相対・最大"))],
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
    head = [
        [(T("Absolute error", "絶対誤差"), 'rowspan="2"'),
         (T("Real molecules and basis sets", "実在の分子と基底関数"), 'colspan="3" class="acc-colgroup"'),
         (T("Random shells", "ランダムなシェル"), 'colspan="3" class="acc-colgroup"')],
        [N(d) for d in DERIV[LANG]] * 2,
    ]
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
    return table(head, rows,
                 T("Distribution of the absolute error of GPU four-center Coulomb integrals",
                   "GPU 4 中心クーロン積分の絶対誤差の分布"),
                 "acc-table acc-wide acc-compact")


def system_table(res, group):
    head = [
        [(T("Molecule / basis set", "分子 / 基底関数"), 'rowspan="2"')]
        + [(d, 'colspan="4" class="acc-colgroup"') for d in DERIV[LANG]],
        [N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")),
         N(T("Rel. max", "相対・最大")), N("|GPU−CPU|")] * 3,
    ]
    rows = []
    for mol, basis in res.systems(group):
        row = [("th", cap(sysname(mol, basis)))]
        for d in range(3):
            r = res.both(group, d, mol=mol, basis=basis)
            row += [("num", num(r["samples"])), ("num", e(r["max_abs"])),
                    ("num", e(r["max_rel"])), ("num", e(r["cpu_diff_max_abs"]))]
        rows.append(row)
    return table(head, rows,
                 T("GPU errors by molecule and basis set", "分子と基底関数ごとの GPU 誤差"),
                 "acc-table acc-wide acc-compact")


def worst_table(res, groups):
    head = [[T("Derivatives", "微分"), T("Molecule / basis set", "分子 / 基底関数"), T("Tuple", "組"),
             N(T("libaoint::gpu value", "libaoint::gpu の値")),
             N(T("Reference value (quadruple precision)", "参照値（4 倍精度）")),
             N(T("Absolute error", "絶対誤差")), N(T("Shell set maximum", "シェルセットの最大"))]]
    rows = []
    for group, gname in groups:
        for kind, kname in (("worst_abs", T("largest absolute error", "絶対誤差が最大")),
                            ("worst_rel", T("largest relative error", "相対誤差が最大"))):
            rows.append(("group", T(f"{gname}: {kname}", f"{gname}：{kname}の値"), 7))
            for d in range(3):
                w = parse_worst(res.both(group, d)[kind])
                rows.append([
                    ("th", DERIV[LANG][d]),
                    ("nw", cap(sysname(w["mol"], w["basis"]))),
                    ("td", html.escape(w["quartet"]), 'class="acc-mono"'),
                    ("num", html.escape(w["value"])),
                    ("num", short_ref(w["ref"])),
                    ("num", e(w["err"])),
                    ("num", e(w["bmax"])),
                ])
    return table(head, rows, T("Values with the largest errors on GPU", "GPU で誤差が最大だった値"),
                 "acc-table acc-wide")


def plain_table(rows_spec, label):
    head = [[T("Integral", "積分"), T("Derivatives", "微分"), N(T("Tuples", "組の数")),
             N(T("Values", "値の数")), N(T("Largest value", "値の最大")),
             N(T("Abs. max", "絶対・最大")), N("RMS"),
             N(T("Rel. max", "相対・最大")), N("|GPU−CPU|")]]
    rows = []
    for name, dname, r in rows_spec:
        if isinstance(name, tuple):
            rows.append(name)
            continue
        rows.append([
            ("th", name), ("nw", dname), ("num", num(r["tasks"])), ("num", num(r["samples"])),
            ("num", val(r["max_value"])), ("num", e(r["max_abs"])), ("num", e(r["rms_abs"])),
            ("num", e(r["max_rel"])), ("num", e(r["cpu_diff_max_abs"])),
        ])
    return table(head, rows, label, "acc-table acc-wide")


def generic_byl(res, group, kinds, label):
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
    return table(head, rows, label, "acc-table acc-wide acc-compact")


def op22_table(res):
    by_key = {(r["kind"], r["oper"], r["mode"], r["deriv"]): r for r in res.op22}
    one_order = [
        ("overlap", 1), ("kinetic", 1), ("nuclear", 1), ("erf_nuclear", 1),
        ("erfc_nuclear", 1), ("erfx_nuclear", 1), ("emultipole1", 4),
        ("emultipole2", 10), ("emultipole3", 20), ("sphemultipole", 25), ("opVop", 4),
    ]
    two_order = [
        "coulomb", "erf_coulomb", "erfc_coulomb", "erfx_coulomb",
        "cgtg", "cgtg_x_coulomb", "delcgtg2", "stg", "stg_x_coulomb", "delta", "r12",
    ]
    head = [
        [(T("Operator", "演算子"), 'rowspan="2"'),
         (T("1e: d0 matrix / 2e: Fock J, K", "一電子：d0 行列 / 二電子：Fock J・K"), 'colspan="2" class="acc-colgroup"'),
         (T("Block evaluation (d0)", "ブロック評価（d0）"), 'colspan="2" class="acc-colgroup"'),
         (T("First derivatives (d1)", "1 次微分（d1）"), 'colspan="2" class="acc-colgroup"'),
         (T("Second derivatives (d2)", "2 次微分（d2）"), 'colspan="2" class="acc-colgroup"')],
        [N(T("Abs. max", "絶対・最大")), N(T("Rel. max", "相対・最大"))] * 4,
    ]
    rows = [("group", T("11 one-electron operators (H₂O / cc-pVTZ, mixed point & finite Gaussian charges)",
                        "一電子演算子 11 種（H₂O / cc-pVTZ、点電荷＋有限ガウス電荷）"), 9)]
    for op, ncomp in one_order:
        m0 = by_key.get(("1e", op, "compute_matrix", 0))
        b1 = by_key.get(("1e", op, "compute1e_block", 1))
        g1 = by_key.get(("1e", op, "contract_1body_deriv1", 1))
        b2 = by_key.get(("1e", op, "compute1e_compact_block", 2))
        d1_abs = max(x["max_abs"] for x in (b1, g1) if x)
        d1_rel = max(x["max_rel"] for x in (b1, g1) if x)
        rows.append([
            ("th", f"<code>{op}</code>" + (f" ({ncomp})" if ncomp > 1 else "")),
            ("num", e(m0["max_abs"])), ("num", e(m0["max_rel"])),
            ("num", e(m0["max_abs"])), ("num", e(m0["max_rel"])),
            ("num", e(d1_abs)), ("num", e(d1_rel)),
            ("num", e(b2["max_abs"])), ("num", e(b2["max_rel"])),
        ])

    rows.append(("group", T("11 two-electron operators (H₂O / cc-pVTZ + cc-pVTZ-JKFIT: Fock J/K and max over 2c/3c/4c blocks)",
                            "二電子演算子 11 種（H₂O / cc-pVTZ + cc-pVTZ-JKFIT：Fock J/K と 2c・3c・4c ブロックの最大）"), 9))
    for op in two_order:
        fj = by_key.get(("2e", op, "contract_fock_J", 0))
        fk = by_key.get(("2e", op, "contract_fock_K", 0))
        f_abs = max(fj["max_abs"], fk["max_abs"])
        f_rel = max(fj["max_rel"], fk["max_rel"])
        cols = [("th", f"<code>{op}</code>"), ("num", e(f_abs)), ("num", e(f_rel))]
        for d in (0, 1, 2):
            blks = [by_key.get(("2e", op, m, d))
                    for m in ("compute2c_block", "compute3c_block", "compute4c_block")]
            blks = [x for x in blks if x]
            cols += [("num", e(max(x["max_abs"] for x in blks))),
                     ("num", e(max(x["max_rel"] for x in blks)))]
        rows.append(cols)
    return table(head, rows,
                 T("GPU vs CPU agreement across all 22 operators",
                   "全 22 演算子における GPU 版と CPU 版の一致"),
                 "acc-table acc-wide acc-compact")


CONTRACT_LABELS = {
    "contract_fock_J_sym": ("4c", "<code>contract_fock</code> (J, symmetric D)", "<code>contract_fock</code>（J、対称 D）"),
    "contract_fock_K_sym": ("4c", "<code>contract_fock</code> (K, symmetric D)", "<code>contract_fock</code>（K、対称 D）"),
    "contract_fock_J_nonsym": ("4c", "<code>contract_fock</code> (J, non-symmetric D)", "<code>contract_fock</code>（J、非対称 D）"),
    "contract_fock_K_nonsym": ("4c", "<code>contract_fock</code> (K, non-symmetric D)", "<code>contract_fock</code>（K、非対称 D）"),
    "contract_fock_batch_JK": ("4c", "<code>contract_fock_batch</code> (ndens = 2)", "<code>contract_fock_batch</code>（ndens = 2）"),
    "contract_4c_half_transform": ("4c", "<code>contract_4c_half_transform</code>", "<code>contract_4c_half_transform</code>"),
    "contract_4c_mo_transform": ("4c", "<code>contract_4c_mo_transform</code>", "<code>contract_4c_mo_transform</code>"),
    "contract_2body_deriv1": ("4c", "<code>contract_2body_deriv1</code> (RHF gradient)", "<code>contract_2body_deriv1</code>（RHF 勾配）"),
    "contract_2body_deriv1_uhf": ("4c", "<code>contract_2body_deriv1_uhf</code> (UHF gradient)", "<code>contract_2body_deriv1_uhf</code>（UHF 勾配）"),
    "contract_fock_deriv1_J": ("4c", "<code>contract_fock_deriv1</code> (skeleton J<sup>(x)</sup>)", "<code>contract_fock_deriv1</code>（骨格 J<sup>(x)</sup>）"),
    "contract_fock_deriv1_K": ("4c", "<code>contract_fock_deriv1</code> (skeleton K<sup>(x)</sup>)", "<code>contract_fock_deriv1</code>（骨格 K<sup>(x)</sup>）"),
    "contract_2body_deriv2": ("4c", "<code>contract_2body_deriv2</code> (RHF Hessian)", "<code>contract_2body_deriv2</code>（RHF ヘシアン）"),
    "contract_2body_deriv2_uhf": ("4c", "<code>contract_2body_deriv2_uhf</code> (UHF Hessian)", "<code>contract_2body_deriv2_uhf</code>（UHF ヘシアン）"),
    "compute_matrix_2c": ("df", "<code>compute_matrix</code> (2-center V<sub>PQ</sub>)", "<code>compute_matrix</code>（2 中心 V<sub>PQ</sub>）"),
    "contract_2c_deriv1": ("df", "<code>contract_2c_deriv1</code>", "<code>contract_2c_deriv1</code>"),
    "contract_2c_deriv2": ("df", "<code>contract_2c_deriv2</code>", "<code>contract_2c_deriv2</code>"),
    "contract_2c_deriv1_to_aux": ("df", "<code>contract_2c_deriv1_to_aux</code>", "<code>contract_2c_deriv1_to_aux</code>"),
    "contract_3c_to_aux": ("df", "<code>contract_3c_to_aux</code> (RI-J projection)", "<code>contract_3c_to_aux</code>（RI-J 射影）"),
    "contract_3c_from_aux": ("df", "<code>contract_3c_from_aux</code> (RI-J assembly)", "<code>contract_3c_from_aux</code>（RI-J 組み立て）"),
    "contract_3c_half_transform": ("df", "<code>contract_3c_half_transform</code>", "<code>contract_3c_half_transform</code>"),
    "contract_3c_mo_transform": ("df", "<code>contract_3c_mo_transform</code>", "<code>contract_3c_mo_transform</code>"),
    "contract_3c_ri_exchange": ("df", "<code>contract_3c_ri_exchange</code> (RI-K)", "<code>contract_3c_ri_exchange</code>（RI-K）"),
    "contract_3c_ri_exchange_asymmetric": ("df", "<code>contract_3c_ri_exchange_asymmetric</code>", "<code>contract_3c_ri_exchange_asymmetric</code>"),
    "contract_3c_deriv1": ("df", "<code>contract_3c_deriv1</code>", "<code>contract_3c_deriv1</code>"),
    "contract_3c_deriv2": ("df", "<code>contract_3c_deriv2</code>", "<code>contract_3c_deriv2</code>"),
    "contract_3c_mo_deriv1": ("df", "<code>contract_3c_mo_deriv1</code>", "<code>contract_3c_mo_deriv1</code>"),
    "contract_3c_mo_deriv2": ("df", "<code>contract_3c_mo_deriv2</code>", "<code>contract_3c_mo_deriv2</code>"),
    "contract_3c_deriv1_to_aux": ("df", "<code>contract_3c_deriv1_to_aux</code>", "<code>contract_3c_deriv1_to_aux</code>"),
    "contract_3c_deriv1_from_aux": ("df", "<code>contract_3c_deriv1_from_aux</code>", "<code>contract_3c_deriv1_from_aux</code>"),
    "contract_3c_ri_exchange_deriv1": ("df", "<code>contract_3c_ri_exchange_deriv1</code> (2c+3c)", "<code>contract_3c_ri_exchange_deriv1</code>（2c+3c）"),
    "compute_1body_deriv1_matrices_nuclear": ("1e", "<code>compute_1body_deriv1_matrices</code> (nuclear)", "<code>compute_1body_deriv1_matrices</code>（核引力）"),
    "contract_1body_deriv1_nuclear": ("1e", "<code>contract_1body_deriv1</code> (nuclear)", "<code>contract_1body_deriv1</code>（核引力）"),
    "contract_1body_deriv2_nuclear": ("1e", "<code>contract_1body_deriv2</code> (nuclear)", "<code>contract_1body_deriv2</code>（核引力）"),
    "contract_grid_potential_to_grids": ("1e", "<code>contract_grid_potential_to_grids</code>", "<code>contract_grid_potential_to_grids</code>"),
    "contract_grid_potential_from_grids": ("1e", "<code>contract_grid_potential_from_grids</code>", "<code>contract_grid_potential_from_grids</code>"),
    "contract_grid_potential_deriv1_atoms": ("1e", "<code>contract_grid_potential_deriv1</code> (QM atoms)", "<code>contract_grid_potential_deriv1</code>（QM 原子）"),
    "contract_grid_potential_deriv1_grids": ("1e", "<code>contract_grid_potential_deriv1</code> (grid sites)", "<code>contract_grid_potential_deriv1</code>（グリッド点）"),
    "contract_overlap_3c_to_aux": ("1e", "<code>contract_overlap_3c_to_aux</code>", "<code>contract_overlap_3c_to_aux</code>"),
    "contract_overlap_3c_from_aux": ("1e", "<code>contract_overlap_3c_from_aux</code>", "<code>contract_overlap_3c_from_aux</code>"),
    "contract_overlap_3c_deriv1": ("1e", "<code>contract_overlap_3c_deriv1</code>", "<code>contract_overlap_3c_deriv1</code>"),
}


def contract_q128_table(res):
    head = [[T("GPU function", "GPU 関数"), N(T("Order", "微分")), N(T("Elements", "要素数")),
             N(T("Max |ref|", "参照値の最大")), N(T("Abs. max", "絶対・最大")),
             N("RMS"), N(T("Rel. max", "相対・最大"))]]
    groups = [
        ("4c", T("Four-center Fock, derivatives, CPHF skeleton, and MO transformations",
                 "4 中心 Fock・勾配・ヘシアン・CPHF 骨格・分子軌道変換")),
        ("df", T("Two- and three-center density fitting (RI-J, RI-K, MO transforms, derivatives)",
                 "2・3 中心密度フィッティング（RI-J・RI-K・分子軌道変換・微分）")),
        ("1e", T("One-electron derivatives, grid electrostatic potential, and three-center overlap",
                 "一電子微分・グリッド静電ポテンシャル・3 中心重なり")),
    ]
    rmap = {r["name"]: r for r in res.contract_q128}
    rows = []
    for gcode, gtitle in groups:
        rows.append(("group", gtitle, 7))
        for key, meta in CONTRACT_LABELS.items():
            if meta[0] != gcode or key not in rmap:
                continue
            r = rmap[key]
            label = meta[1] if LANG == "en" else meta[2]
            rows.append([
                ("th", label), ("num", html.escape(str(r["deriv"]))), ("num", num(r["elements"])),
                ("num", val(r["max_val"])), ("num", e(r["max_abs"])),
                ("num", e(r["rms_abs"])), ("num", e(r["max_rel"])),
            ])
    return table(head, rows,
                 T("Direct GPU contractions compared against quadruple-precision contractions",
                   "4 倍精度で縮約した参照値と比べた GPU 直接縮約の誤差"),
                 "acc-table acc-wide acc-compact")


def contract_real_table(res):
    head = [
        [(T("System (nbf)", "分子 / 基底関数（nbf）"), 'rowspan="2"'),
         (T("Quantity", "計算項目"), 'rowspan="2"'),
         (T("Max |CPU|", "値の最大"), 'rowspan="2" class="num"'),
         (T("|GPU − CPU|", "|GPU − CPU|"), 'colspan="3" class="acc-colgroup"'),
         (T("Run-to-run atomicAdd", "再実行間の差（atomicAdd）"), 'colspan="2" class="acc-colgroup"'),
         (T("3-slice _range sum − full", "3 分割 _range の和 − 全体"), 'colspan="2" class="acc-colgroup"')],
        [N(T("Max", "最大")), N("RMS"), N(T("Rel.", "相対")),
         N(T("Max", "最大")), N("RMS"),
         N(T("Max", "最大")), N("RMS")],
    ]
    qnames = {
        "contract_fock_J": T("Coulomb J (d0)", "クーロン J（d0）"),
        "contract_fock_K": T("Exchange K (d0)", "交換 K（d0）"),
        "contract_2body_deriv1": T("2e gradient (d1)", "二電子勾配（d1）"),
        "contract_2body_deriv2": T("2e Hessian (d2)", "二電子ヘシアン（d2）"),
        "compute_pair_schwarz_norms": T("Pair Schwarz norms", "シェル対 Schwarz 上界"),
        "compute_aux_schwarz_norms": T("Aux Schwarz norms", "補助シェル Schwarz 上界"),
    }
    rows = []
    for r in res.contract_real:
        is_norm = "schwarz" in r["name"]
        rows.append([
            ("th", f"{cap(sysname(r['mol'], r['basis']))} ({num(r['nbf'])})"),
            ("nw", qnames.get(r["name"], html.escape(str(r["name"])))),
            ("num", val(r["max_val"])),
            ("num", e(r["max_abs"])), ("num", e(r["rms_abs"])), ("num", e(r["max_rel"])),
            ("num", "—" if is_norm else e(r["atomic_max_abs"])),
            ("num", "—" if is_norm else e(r["atomic_rms_abs"])),
            ("num", "—" if is_norm else e(r["range_max_abs"])),
            ("num", "—" if is_norm else e(r["range_rms_abs"])),
        ])
    return table(head, rows,
                 T("Real-molecule GPU contractions, atomicAdd reproducibility, and _range additivity",
                   "実分子での GPU 直接縮約、atomicAdd の再現性、および _range 分割の加法性"),
                 "acc-table acc-wide acc-compact")


def cutoff_table(res):
    head = [
        [(T("System", "分子 / 基底関数"), 'rowspan="2"'),
         ("<code>cutoff</code>", 'rowspan="2" class="num"'),
         (T("Coulomb J", "クーロン J"), 'colspan="2" class="acc-colgroup"'),
         (T("Exchange K", "交換 K"), 'colspan="2" class="acc-colgroup"'),
         (T("2e gradient (d1)", "二電子勾配（d1）"), 'colspan="2" class="acc-colgroup"'),
         (T("3c RI-J (v<sub>P</sub>)", "3 中心 RI-J（v<sub>P</sub>）"), 'colspan="2" class="acc-colgroup"')],
        [N(T("Max", "最大")), N("RMS")] * 4,
    ]
    rows = []
    for r in res.cutoffs:
        has_rij = r["rij_max_abs"] > 0 or (r["mol"], r["basis"]) != ("water", "aug-cc-pvqz")
        rows.append([
            ("th", cap(sysname(r["mol"], r["basis"]))),
            ("num", e(r["cutoff"])),
            ("num", e(r["J_max_abs"])), ("num", e(r["J_rms_abs"])),
            ("num", e(r["K_max_abs"])), ("num", e(r["K_rms_abs"])),
            ("num", e(r["grad_max_abs"])), ("num", e(r["grad_rms_abs"])),
            ("num", e(r["rij_max_abs"]) if has_rij else "—"),
            ("num", e(r["rij_rms_abs"]) if has_rij else "—"),
        ])
    return table(head, rows,
                 T("Contraction error vs unscreened GPU result by DSchwarz cutoff",
                   "DSchwarz 閾値 cutoff ごとのスクリーニングなし GPU 結果との差"),
                 "acc-table acc-wide acc-compact")


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

def build(res):
    leaves = res.leaves()
    total_samples = sum(r["samples"] for r in leaves)
    total_tasks = sum(r["tasks"] for r in leaves)
    two_body = [r for r in leaves if r["group"] in ("eri4", "multiblock", "rand", "df", "ops")]
    perm_n = sum(r["perm_n"] for r in two_body)
    perm_max = max(r["perm_max_rel"] for r in two_body)
    wall = sum(r["wall_seconds"] for r in res.runs)
    threads = res.runs[-1]["threads"]
    ref_cpu = sum(r["ref_seconds"] for r in leaves)

    eri = [res.both("eri4", d) for d in range(3)]
    mblk = [res.get("multiblock", d) for d in range(3)]
    rnd = [res.both("rand", d) for d in range(3)]
    df3 = [res.get("df", d, braket="xs_xx") for d in range(3)]
    df3_ket = [res.get("df", d, braket="xx_xs") for d in range(3)]
    df2 = [res.get("df", d, braket="xs_xs") for d in range(3)]
    ops = [combine([res.get("ops", d, oper=o[0]) for o in OPS]) for d in range(3)]
    one = {
        "overlap": [res.get("one", d, oper="overlap", braket="x_x") for d in range(3)],
        "kinetic": [res.get("one", d, oper="kinetic", braket="x_x") for d in range(3)],
        "nuclear": [res.get("one", d, oper="nuclear", braket="x_x") for d in range(3)],
        "grid_coulomb": [res.get("one", d, oper="grid_coulomb", braket="x_x") for d in range(3)],
        "grid_erfx": [res.get("one", d, oper="grid_erfx", braket="x_x") for d in range(3)],
        "overlap_3c": [res.get("one", d, oper="overlap_3c", braket="xxx") for d in range(3)],
    }

    def lgroup(d, lo, hi):
        return combine([x for L in range(lo, hi + 1) for c in ("mix", "top")
                        for x in [res.get("eri4", d, L, c)] if x])

    low = [lgroup(d, 0, 2) for d in range(3)]
    eri_max_rel = max(r["max_rel"] for r in eri)
    digits = math.floor(-math.log10(eri_max_rel))
    cq_max_rel = max(r["max_rel"] for r in res.contract_q128)
    op22_max_rel = max(r["max_rel"] for r in res.op22)
    atomic_max = max(r["atomic_max_abs"] for r in res.contract_real)
    range_max = max(r["range_max_abs"] for r in res.contract_real)

    # 01 Summary table
    summary_rows = [("group", T("Two-electron integrals (against __float128 reference)",
                                "二電子積分（__float128 参照値との比較）"), 8)]

    def srow(name, recs):
        for d, r in enumerate(recs):
            if not r:
                continue
            summary_rows.append([
                ("th", name), ("nw", DERIV[LANG][d]), ("num", num(r["samples"])),
                ("num", val(r["max_value"])), ("num", e(r["max_abs"])),
                ("num", e(r["rms_abs"])), ("num", e(r["max_rel"])),
                ("num", e(r["cpu_diff_max_abs"])),
            ])

    srow(T("4-center Coulomb (ab|cd), real molecules", "4 中心クーロン (ab|cd)、実在の分子"), eri)
    srow(T("4-center Coulomb, 2×2×2×2 multi-shell blocks", "4 中心クーロン、2×2×2×2 複数シェルブロック"), mblk)
    srow(T("4-center Coulomb (ab|cd), random shells", "4 中心クーロン (ab|cd)、ランダムなシェル"), rnd)
    srow(T("3-center Coulomb (P|cd) (xs_xx)", "3 中心クーロン (P|cd)（xs_xx）"), df3)
    srow(T("3-center Coulomb (cd|P) (xx_xs)", "3 中心クーロン (cd|P)（xx_xs）"), df3_ket)
    srow(T("2-center Coulomb (P|Q) (xs_xs)", "2 中心クーロン (P|Q)（xs_xs）"), df2)
    srow(T("10 other two-electron operators (ab|W|cd)", "他の二電子演算子 10 種 (ab|W|cd)"), ops)
    summary_rows.append(("group", T("One-electron integrals and extension engines (against __float128 reference)",
                                    "一電子積分と拡張エンジン（__float128 参照値との比較）"), 8))
    for k in ("overlap", "kinetic", "nuclear", "grid_coulomb", "grid_erfx", "overlap_3c"):
        srow(ONE_NAMES[LANG][k], one[k])

    summary_tbl = table(
        [[T("Integral", "積分"), T("Derivatives", "微分"), N(T("Values", "値の数")),
          N(T("Largest value", "値の最大")), N(T("Abs. error, max", "絶対誤差・最大")),
          N(T("Abs. error, RMS", "絶対誤差・RMS")), N(T("Rel. error, max", "相対誤差・最大")),
          N("|GPU−CPU|")]],
        summary_rows,
        T("GPU errors by type of integral", "積分の種類ごとの GPU 誤差"),
        "acc-table acc-wide acc-compact",
        T("<p>All GPU evaluations in this table run with screening disabled (<code>precision = 0</code>, <code>cutoff = 0</code>). "
          "“Abs. error” and “Rel. error” measure |I<sub>gpu</sub> − I<sub>ref</sub>| against the 34-digit <code>__float128</code> reference "
          "(relative to the largest |value| in the shell set, evaluated for shell sets with maximum ≥ 10<sup>−6</sup>). "
          "“|GPU−CPU|” is the largest absolute difference between <code>libaoint::gpu</code> and CPU <code>libaoint::Evaluator</code> on the same sampled elements.</p>",
          "<p>この表の GPU 評価はすべてスクリーニングなし（<code>precision = 0</code>、<code>cutoff = 0</code>）で実行しています。"
          "「絶対誤差」と「相対誤差」は 34 桁の <code>__float128</code> 参照値との差 |I<sub>gpu</sub> − I<sub>参照</sub>|（相対誤差はシェルセット内の最大絶対値が 10<sup>−6</sup> 以上の組に対する比）です。"
          "「|GPU−CPU|」は同じ標本要素における <code>libaoint::gpu</code> と CPU 版 <code>libaoint::Evaluator</code> の差の最大絶対値です。</p>"))

    # 02 Environment
    et = ENV_TEXT[LANG]
    env_tbl = table(
        [[T("Item", "項目"), T("Contents", "内容")]],
        [
            [("th", T("Date", "実施日")), ENV["date"]],
            [("th", "GPU"), et["gpu"]],
            [("th", "CUDA"), et["cuda"]],
            [("th", "CPU"), et["cpu"]],
            [("th", T("Host memory", "ホストメモリ")), ENV["memory"]],
            [("th", "OS"), et["os"]],
            [("th", T("Host compiler", "ホストコンパイラ")), et["compiler"]],
            [("th", T("Build tools", "ビルドツール")), et["build"]],
            [("th", T("CMake settings", "CMake の設定")), et["cmake"]],
            [("th", "libaoint"), et["version"]],
            [("th", T("Basis set data", "基底関数データ")), et["basis"]],
            [("th", T("Execution", "実行構成")),
             T(f"1 CUDA stream (gpu::Workspace on device {html.escape(str(res.device.get('device_id', 0)))}) + {html.escape(str(threads))} CPU threads for __float128 reference evaluation",
               f"1 CUDA ストリーム（デバイス {html.escape(str(res.device.get('device_id', 0)))} の gpu::Workspace）＋ __float128 参照値計算に CPU {html.escape(str(threads))} スレッド")],
            [("th", T("Elapsed time", "所要時間")),
             T(f"About {minutes(wall)} ({wall:.0f} s wall time; {ref_cpu / 60:.1f} CPU-minutes spent in __float128 reference evaluation)",
               f"約 {max(1, round(wall / 60))} 分（実時間 {wall:.0f} 秒、うち __float128 参照値の計算が CPU 時間合計 {ref_cpu / 60:.1f} 分）")],
        ],
        T("GPU accuracy test environment", "GPU 精度検証環境"),
        "acc-table acc-env")

    # 03 Self-checks
    sc_map = {c["check"]: c for c in res.self_checks if c["check"] != "normalization"}
    norms = [c for c in res.self_checks if c["check"] == "normalization"]
    self_tbl = table(
        [[T("Check", "確かめたこと"), T("Method", "方法"), N(T("Largest deviation", "最大のずれ"))]],
        [
            [("th", T("Two-electron reference: (ab|cd) vs (cd|ab)", "二電子参照値：(ab|cd) と (cd|ab) の一致")),
             T(f"Recompute the __float128 reference with bra and ket swapped on 1 in 8 sampled tuples ({num(perm_n)} values)",
               f"本測定の組の 8 つに 1 つでブラとケットを入れ替えて __float128 参照値を再計算（{num(perm_n)} 個、相対差）"),
             ("num", e(perm_max))],
            [("th", T("3-center overlap reference: ⟨a b 1⟩ = ⟨a|b⟩", "3 中心重なり参照値：⟨a b 1⟩ = ⟨a|b⟩")),
             T("Compare 3-Gaussian centroid-moment __float128 reference with zero-exponent 3rd shell against 2-center Hermite overlap (1st derivative)",
               "第 3 シェルを指数 0 の単位シェルとした 3 中心ガウス重心モーメント参照値と 2 中心 Hermite 重なりの 1 次微分を比較"),
             ("num", e(sc_map["overlap3c_reduces_to_2c"]["max_abs"]))],
            [("th", T("3-center overlap reference: cyclic permutation ⟨a b c⟩ = ⟨b c a⟩",
                      "3 中心重なり参照値：巡回置換 ⟨a b c⟩ = ⟨b c a⟩")),
             T("Compare mixed 2nd derivatives under cyclic permutation of the three centers in __float128",
               "3 つの中心を巡回置換したときの混合 2 次微分を __float128 で比較"),
             ("num", e(sc_map["overlap3c_cyclic_permutation"]["max_abs"]))],
            [("th", T("Grid potential reference: Coulomb v(r) = 1/r vs −nuclear(q = +1)",
                      "グリッド静電ポテンシャル参照値：v(r) = 1/r と −核引力（q = +1）の一致")),
             T("Compare GridPotentialRef and OneBodyEngine(nuclear) across 0th, 1st, and 2nd derivatives in __float128",
               "GridPotentialRef と OneBodyEngine(nuclear) を 0〜2 次微分にわたって __float128 で比較"),
             ("num", e(sc_map["grid_coulomb_vs_nuclear_q128"]["max_abs"]))],
            [("th", T("Shell normalization: ⟨shell|shell⟩ = I", "シェルの規格化：⟨シェル|シェル⟩ = 単位行列")),
             T(f"Verify diagonal overlap blocks in __float128 across all {len(norms)} loaded basis sets",
               f"読み込んだ全 {len(norms)} 種の基底関数の全シェルについて対角重なりブロックを __float128 で検証"),
             ("num", "≤ " + e(max(c["max_dev_from_unit_matrix"] for c in norms)))],
        ],
        T("Self-checks of the quadruple-precision reference implementations",
          "4 倍精度参照実装そのものの確認"),
        "acc-table")

    # 04 Systems table
    used = {}
    for g, gname in (("eri4", T("4c Coulomb", "4 中心")),
                     ("multiblock", T("4c multi-block", "複数シェルブロック")),
                     ("df", T("3c/2c DF", "3・2 中心 DF")),
                     ("ops", T("other 2e ops", "他の二電子演算子")),
                     ("one", T("1e / ESP / 3c-ovlp", "一電子・ESP・3c 重なり"))):
        for m, b in res.systems(g):
            if gname not in used.setdefault((m, b), []):
                used[(m, b)].append(gname)
    for r in res.op22:
        lst = used.setdefault((r["mol"], r["basis"]), [])
        tag = T("22-op sweep", "全 22 演算子")
        if tag not in lst:
            lst.append(tag)
    for r in res.contract_q128 + res.contract_real:
        lst = used.setdefault((r["mol"], r["basis"]), [])
        tag = T("contractions", "直接縮約")
        if tag not in lst:
            lst.append(tag)
    aux_set = {
        ("benzene", "cc-pvtz-jkfit"), ("ethanol", "cc-pv5z-jkfit"),
        ("ticl4", "def2-tzvp-jk"), ("water", "cc-pvtz-jkfit"),
        ("water", "def2-tzvp-jk"), ("ethanol", "synth-aux-l7"),
    }
    mol_order = ["benzene", "ethanol", "water", "ticl4"]
    sys_rows = []
    for (mol, basis), b in sorted(
            res.basis.items(),
            key=lambda kv: (mol_order.index(kv[0][0]) if kv[0][0] in mol_order else 9, kv[1]["functions"])):
        if mol == "random":
            continue
        role = (T("Auxiliary basis (DF / 3c overlap)", "補助基底（DF・3 中心重なり）")
                if (mol, basis) in aux_set else T(", ", "、").join(used.get((mol, basis), [])))
        sys_rows.append([
            ("th", cap(MOL[LANG].get(mol, html.escape(str(mol))))),
            BASIS.get(basis, html.escape(str(basis))),
            ("num", num(b["atoms"])), ("num", num(b["shells"])), ("num", num(b["functions"])),
            ("num", paren(b["max_l"], AM[b["max_l"]])), ("num", num(b["max_nprim"])), role,
        ])
    systems_tbl = table(
        [[T("Molecule", "分子"), T("Basis set", "基底関数"), N(T("Atoms", "原子")),
          N(T("Shells", "シェル")), N(T("Functions", "基底関数数")), N(T("Max ℓ", "最大の ℓ")),
          N(T("Max primitives", "最大原始関数数")), T("Used in", "用途")]],
        sys_rows,
        T("Molecules and basis sets used in the GPU accuracy verification",
          "GPU 精度検証に使った分子と基底関数"),
        "acc-table acc-wide acc-compact")

    # 05 Figures & multiblock table
    lo = math.floor(math.log10(min(
        r["max_abs"] for d in range(3) for L in range(7) for c in ("mix", "top")
        for r in [res.get("eri4", d, L, c)] if r and r["max_abs"] > 0)))
    hi = math.ceil(math.log10(max(r["max_abs"] for r in eri)))
    fig_dist = (
        '<figure class="acc-figure">'
        + T("<figcaption><strong>Figure 1. Distribution of the absolute error of GPU four-center Coulomb integrals.</strong> "
            "Fraction of sampled values with |I<sub>gpu</sub> − I<sub>ref</sub>| at least the horizontal-axis threshold "
            "(both axes logarithmic; stratified sample enriched in high angular momentum).</figcaption>",
            "<figcaption><strong>図 1　GPU 4 中心クーロン積分の絶対誤差の分布。</strong>"
            "横軸の値以上の絶対誤差 |I<sub>gpu</sub> − I<sub>参照</sub>| を持つ値の割合です（両軸とも対数。高角運動量の組を多めに選んだ層別標本の分布）。</figcaption>")
        + legend() + '<div class="acc-panels">'
        + ccdf_panels([(T("Real molecules and basis sets", "実在の分子と基底関数"), eri),
                       (T("Random shells", "ランダムなシェル"), rnd)])
        + "</div></figure>")
    fig_l = (
        '<figure class="acc-figure">'
        + T("<figcaption><strong>Figure 2. Angular momentum and maximum absolute error on GPU (real molecules and basis sets).</strong> "
            "Maximum absolute error |I<sub>gpu</sub> − I<sub>ref</sub>| for each maximum angular momentum L in the tuple "
            "(Tables 5-1 to 5-3).</figcaption>",
            "<figcaption><strong>図 2　GPU における角運動量と最大絶対誤差（実在の分子と基底関数）。</strong>"
            "組の中で最大の角運動量 L ごとの最大絶対誤差 |I<sub>gpu</sub> − I<sub>参照</sub>| です（値は表 5-1〜5-3 と同じ）。</figcaption>")
        + legend() + '<div class="acc-panels">'
        + byl_panel(T("Tuples with maximum angular momentum L (mix)", "最大の角運動量が L の組（mix）"),
                    res, "eri4", "mix", lo, hi)
        + byl_panel(T("Tuples with all four shells of angular momentum L (top)", "4 つとも角運動量 L の組（top）"),
                    res, "eri4", "top", lo, hi)
        + "</div></figure>")

    mblk_rows = []
    for mol, basis in res.systems("multiblock"):
        row = [("th", cap(sysname(mol, basis)))]
        for d in range(3):
            r = combine([x for x in res.leaves("multiblock")
                         if x["mol"] == mol and x["basis"] == basis and x["deriv"] == d])
            row += [("num", num(r["samples"])), ("num", e(r["max_abs"])),
                    ("num", e(r["max_rel"])), ("num", e(r["cpu_diff_max_abs"]))]
        mblk_rows.append(row)
    mblk_tbl = table(
        [[(T("Molecule / basis set", "分子 / 基底関数"), 'rowspan="2"')]
         + [(d, 'colspan="4" class="acc-colgroup"') for d in DERIV[LANG]],
         [N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")),
          N(T("Rel. max", "相対・最大")), N("|GPU−CPU|")] * 3],
        mblk_rows,
        T("Multi-shell 2x2x2x2 four-center block evaluation errors",
          "2×2×2×2 複数シェル 4 中心ブロック評価の誤差"),
        "acc-table acc-wide acc-compact")

    # 06 DF tables
    df_rows = (
        [(T("3-center (P|cd) (xs_xx)", "3 中心 (P|cd)（xs_xx）"), DERIV[LANG][d], df3[d]) for d in range(3)]
        + [(T("3-center (cd|P) (xx_xs)", "3 中心 (cd|P)（xx_xs）"), DERIV[LANG][d], df3_ket[d]) for d in range(3)]
        + [(T("2-center (P|Q) (xs_xs)", "2 中心 (P|Q)（xs_xs）"), DERIV[LANG][d], df2[d]) for d in range(3)]
    )

    # 07 Other 2e operators
    ops_def = table(
        [[T("Operator", "演算子"), T("Kernel g(<var>r</var>)", "核 g(<var>r</var>)"),
          T("Parameters", "パラメータ"), T("Core integral G<sub>n</sub> of reference", "参照値のコア積分 G<sub>n</sub>")]],
        [[("th", f"<code>{o[0]}</code>"), ("td", o[1], 'class="math"'),
          OPS_TEXT[LANG][o[0]][0], ("td", OPS_TEXT[LANG][o[0]][1], 'class="math"')]
         for o in OPS],
        T("Two-electron operators and parameters", "測定した二電子演算子とパラメータ"),
        "acc-table",
        T("<p>Geminal G has three terms: (γ, c) = (0.25, 0.30), (1.10, 0.35), and (4.50, 0.20).</p>",
          "<p>ジェミナル G は (γ, c) = (0.25, 0.30)、(1.10, 0.35)、(4.50, 0.20) の 3 項です。</p>"))
    ops_rows = []
    for o in OPS:
        row = [("th", f"<code>{o[0]}</code>")]
        for d in range(3):
            r = res.get("ops", d, oper=o[0])
            row += [("num", num(r["samples"])), ("num", e(r["max_abs"])),
                    ("num", e(r["max_rel"])), ("num", e(r["cpu_diff_max_abs"]))]
        ops_rows.append(row)
    ops_tbl = table(
        [[(T("Operator", "演算子"), 'rowspan="2"')]
         + [(d, 'colspan="4" class="acc-colgroup"') for d in DERIV[LANG]],
         [N(T("Values", "値の数")), N(T("Abs. max", "絶対・最大")),
          N(T("Rel. max", "相対・最大")), N("|GPU−CPU|")] * 3],
        ops_rows,
        T("GPU errors of the 10 non-Coulomb two-electron operators",
          "クーロン以外の二電子演算子 10 種の GPU 誤差"),
        "acc-table acc-wide acc-compact")

    # 08 One-electron & extension engines
    one_rows = []
    for k in ("overlap", "kinetic", "nuclear", "grid_coulomb", "grid_erfx", "overlap_3c"):
        for d in range(3):
            one_rows.append((ONE_NAMES[LANG][k], DERIV[LANG][d], one[k][d]))

    S = []

    # Section 01
    S.append(T(f"""
    <section class="wrap section" id="summary" aria-labelledby="summary-title">
      <h2 class="section-title" id="summary-title"><span class="sec-num">01</span>Overview</h2>
      <div class="prose acc-prose">
        <p>The integrals, derivatives, and contracted tensors returned in double precision by the CUDA backend <code>libaoint::gpu</code> (<code>libaoint_gpu</code>) were verified on an NVIDIA GPU against independent quadruple-precision (<code>__float128</code>, about 34 decimal digits) reference values, supplemented by full-operator and real-molecule consistency checks against the CPU backend.
          No comparison with external integral libraries is included. Direct quadruple-precision integral comparisons cover {num(total_samples)} values drawn from {num(total_tasks)} shell tuples.</p>
      </div>
      <ul class="acc-stats">
        <li><span class="acc-stat-value">{sci(low[0]["max_abs"])}</span><span class="acc-stat-label">Max absolute error of GPU 4-center Coulomb integrals on s, p, d tuples (real molecules, d0)</span></li>
        <li><span class="acc-stat-value">{sci(eri[0]["max_abs"])}</span><span class="acc-stat-label">Max absolute error across all 4-center Coulomb tuples up to i type ({num(eri[0]["samples"])} values, d0)</span></li>
        <li><span class="acc-stat-value">{sci(eri_max_rel)}</span><span class="acc-stat-label">Max relative error of GPU 4-center Coulomb integrals and 1st/2nd derivatives (relative to shell-set max)</span></li>
        <li><span class="acc-stat-value">{sci(cq_max_rel)}</span><span class="acc-stat-label">Max relative error across {len(res.contract_q128)} direct GPU contractions against exact <code>__float128</code> contractions</span></li>
      </ul>
      <div class="prose acc-prose">
        {li(
            f"<strong>GPU integral kernels match the quadruple-precision reference to double-precision rounding error up to i and k shells.</strong> "
            f"For real-molecule four-center Coulomb integrals (<code>gpu::compute4c_block</code>, <code>cutoff = 0</code>), the maximum relative error across orders 0, 1, and 2 is {sci(eri_max_rel)} (about {digits} significant decimal digits even for the worst-conditioned high-ℓ shell set; Table 1-1). "
            f"Multi-shell 2×2×2×2 blocks that trigger the <code>cuBLAS</code>-free two-pass Batched DGEMM and 32×32 shared-memory transpose symmetrization kernels show the same level of accuracy (Table 1-2).",
            "<strong>High-angular-momentum GPU paths avoid subtractive horizontal transfer (HRR).</strong> "
            "Medium-ℓ Coulomb blocks and contractions (ℓ ≤ 4, L ≤ 12) use AO-Hermite McMurchie–Davidson expansions with sparse constant-top-term CSR splitting, while ℓ ≥ 5 (or L &gt; 12) uses GPU PH-CYL Direct Rys quadrature and 1-pass Direct Rys vertical recurrences that raise angular momentum directly on all centers.",
            f"<strong>All 22 operators and all direct GPU contractions maintain machine-epsilon-level accuracy.</strong> "
            f"Across all 11 one-electron and 11 two-electron operators (including mixed point and finite Gaussian nuclear charges, 25-component spherical multipoles, and relativistic <code>opVop</code>), GPU and CPU outputs agree to at most {sci(op22_max_rel)} relative difference (<a href=\"#one-electron\">Section 08</a>). "
            f"Across {len(res.contract_q128)} direct contraction and MO transformation entry points compared against <code>__float128</code> tensor contractions, the largest relative error is {sci(cq_max_rel)} (<a href=\"#contractions\">Section 09</a>).",
            f"<strong>Parallel <code>atomicAdd</code> non-associativity and <code>_range</code> partitioning remain at the rounding-noise floor.</strong> "
            f"Repeated runs of <code>gpu::contract_fock</code> and <code>gpu::contract_2body_deriv{{1,2}}</code> differ by at most {sci(atomic_max)} in absolute terms, and summing three disjoint <code>_range</code> slices matches a single full-range GPU call to {sci(range_max)}.",
            "<strong>Unscreened by default; rigorous Schwarz bounds when <code>cutoff &gt; 0</code>.</strong> "
            "Unlike <code>libaoint::Engine</code> (whose default <code>ScreeningMethod::Original</code> can drop distant high-ℓ quartets; see <a href=\"accuracy.html#screening\">CPU Accuracy Verification, Section 07</a>), <code>Evaluator</code> and <code>libaoint::gpu</code> default to <code>precision = 0</code> (<code>cutoff ≤ 0</code> disables screening), and positive <code>cutoff</code> thresholds with <code>SchwarzBounds</code> obey strict Cauchy–Schwarz / density-weighted Schwarz upper bounds (<a href=\"#contractions\">Section 09</a>).",
        )}
      </div>
      <h3 class="acc-caption">Table 1-1. GPU errors of four-center Coulomb integrals (ab|cd) by angular momentum range (<code>cutoff = 0</code>)</h3>
      {range_table(res)}
      <h3 class="acc-caption">Table 1-2. Summary of GPU errors by integral and engine family (<code>cutoff = 0</code>)</h3>
      {summary_tbl}
    </section>""", f"""
    <section class="wrap section" id="summary" aria-labelledby="summary-title">
      <h2 class="section-title" id="summary-title"><span class="sec-num">01</span>概要</h2>
      <div class="prose acc-prose">
        <p>CUDA バックエンド <code>libaoint::gpu</code>（<code>libaoint_gpu</code>）が倍精度で返す積分、核座標微分、および直接縮約テンソルの誤差を、実機 NVIDIA GPU 上で独立な 4 倍精度（<code>__float128</code>、10 進で約 34 桁）の参照値と照合して測定しました。あわせて全 22 演算子と実分子の直接縮約について CPU 版との整合も確認しています。
          外部の積分ライブラリとの比較は含みません。4 倍精度参照値との直接比較は、シェルの組 {num(total_tasks)} 個から選んだ {num(total_samples)} 個の値を対象としています。</p>
      </div>
      <ul class="acc-stats">
        <li><span class="acc-stat-value">{sci(low[0]["max_abs"])}</span><span class="acc-stat-label">GPU 4 中心クーロン積分の最大絶対誤差：s・p・d 型だけの組（実在の分子、積分値）</span></li>
        <li><span class="acc-stat-value">{sci(eri[0]["max_abs"])}</span><span class="acc-stat-label">同じく i 型までのすべての組（{num(eri[0]["samples"])} 個の値、積分値）</span></li>
        <li><span class="acc-stat-value">{sci(eri_max_rel)}</span><span class="acc-stat-label">GPU 4 中心クーロン積分と 1 次・2 次微分の最大相対誤差（シェルセット最大値比）</span></li>
        <li><span class="acc-stat-value">{sci(cq_max_rel)}</span><span class="acc-stat-label">GPU 直接縮約・分子軌道変換 {len(res.contract_q128)} 種の最大相対誤差（4 倍精度縮約参照値比）</span></li>
      </ul>
      <div class="prose acc-prose">
        {li(
            f"<strong>i 型・k 型までの高角運動量を含め、GPU カーネルの出力は 4 倍精度参照値と倍精度丸め誤差の水準で一致します。</strong>"
            f"実在の分子の 4 中心クーロン積分（<code>gpu::compute4c_block</code>、<code>cutoff = 0</code>）では、微分 0〜2 次を通じた最大相対誤差は {sci(eri_max_rel)}（最も条件の厳しい高角運動量の組でも約 {digits} 桁の有効数字）でした（表 1-1）。"
            "<code>cuBLAS</code> 非依存の 2 パス Batched DGEMM と 32×32 共有メモリ転置対称化カーネルを通る 2×2×2×2 複数シェルブロックでも同じ精度が保たれています（表 1-2）。",
            "<strong>高角運動量の GPU カーネルも、引き算による水平移送（HRR）を使いません。</strong>"
            "中角運動量域（ℓ ≤ 4、L ≤ 12）では最高次定数項を疎 CSR 分離した AO-Hermite McMurchie–Davidson 法を、高角運動量域（ℓ ≥ 5 または L &gt; 12）では Pople–Hehre 軸対称性を利用する GPU PH-CYL Direct Rys 求積と 1 パス Direct Rys 垂直漸化式を用い、全中心の角運動量を直接立ち上げます。",
            f"<strong>全 22 演算子とすべての直接縮約・分子軌道変換で丸め誤差水準の精度を確認しました。</strong>"
            f"一電子 11 種・二電子 11 種の全 22 演算子（点電荷と有限ガウス核電荷の混在、25 成分球面多極子、相対論的 <code>opVop</code> を含む）における GPU 版と CPU 版の相対差は最大 {sci(op22_max_rel)}（<a href=\"#one-electron\">08 節</a>）、"
            f"4 倍精度で直接縮約した参照値と比べた {len(res.contract_q128)} 種の GPU 縮約・変換関数の最大相対誤差は {sci(cq_max_rel)} でした（<a href=\"#contractions\">09 節</a>）。",
            f"<strong>並列 <code>atomicAdd</code> の非結合性と <code>_range</code> 分割の誤差も丸め誤差の範囲に収まります。</strong>"
            f"<code>gpu::contract_fock</code> や <code>gpu::contract_2body_deriv{{1,2}}</code> の再実行間の差は絶対値で最大 {sci(atomic_max)}、3 分割した <code>_range</code> 呼び出しの和と一括実行との差も最大 {sci(range_max)} です。",
            "<strong>既定ではスクリーニングを行わず、<code>cutoff &gt; 0</code> 指定時は厳密な Schwarz 上界を使います。</strong>"
            "<code>libaoint::Engine</code> の既定（<code>ScreeningMethod::Original</code>）とは異なり（<a href=\"accuracy.html#screening\">CPU 版の計算精度検証 07 節</a>参照）、<code>Evaluator</code> と <code>libaoint::gpu</code> の既定値は <code>precision = 0</code>（<code>cutoff ≤ 0</code> でスクリーニングなし）であり、<code>SchwarzBounds</code> を設定して正の <code>cutoff</code> を渡した場合は Cauchy–Schwarz／密度重み付き Schwarz 上界に従って滑らかに誤差が制御されます（<a href=\"#contractions\">09 節</a>）。",
        )}
      </div>
      <h3 class="acc-caption">表 1-1　4 中心クーロン積分 (ab|cd) の GPU 誤差（角運動量の範囲ごと、<code>cutoff = 0</code>）</h3>
      {range_table(res)}
      <h3 class="acc-caption">表 1-2　積分の種類・エンジンごとの GPU 誤差の概要（<code>cutoff = 0</code>）</h3>
      {summary_tbl}
    </section>"""))

    # Section 02
    S.append(T(f"""
    <section class="wrap section" id="environment" aria-labelledby="environment-title">
      <h2 class="section-title" id="environment-title"><span class="sec-num">02</span>Test environment</h2>
      <div class="prose acc-prose">
        <p>All measurements were executed on a single workstation equipped with an NVIDIA Pascal GPU, built in Release mode.</p>
      </div>
      {env_tbl}
      <div class="prose acc-prose">
        <h3>CUDA kernel compiler options (<code>libaoint_gpu</code>)</h3>
        <pre><code>{html.escape(ENV["flags_cu"])}</code></pre>
        {li(
            "<code>--use_fast_math</code>, <code>--prec-div=false</code>, and <code>--prec-sqrt=false</code> are <strong>not</strong> used. "
            "Device double-precision arithmetic uses IEEE-754 round-to-nearest-even instructions (<code>dfma.rn.f64</code>, <code>ddiv.rn.f64</code>, <code>dsqrt.rn.f64</code>).",
            "<code>nvcc</code> enables floating-point multiply-add contraction (FMA) by default at <code>-O3</code>, rounding <code>a * b + c</code> once.",
            "<code>--generate-code=arch=compute_61,code=[compute_61,sm_61]</code> embeds both native Pascal SASS and PTX.",
        )}
        <h3>Host library and verification executable options</h3>
        <pre><code>{html.escape(ENV["flags_cxx"])}

{html.escape(ENV["flags_tool"])}</code></pre>
        <p>Note that <code>accuracy_gpu_q128.cpp</code> itself is compiled by <code>g++-13</code> without <code>nvcc</code> or <code>&lt;cuda_runtime.h&gt;</code>, because the public headers under <code>&lt;libaoint/gpu.hpp&gt;</code> are standard C++17.</p>
      </div>
    </section>""", f"""
    <section class="wrap section" id="environment" aria-labelledby="environment-title">
      <h2 class="section-title" id="environment-title"><span class="sec-num">02</span>検証環境</h2>
      <div class="prose acc-prose">
        <p>NVIDIA Pascal 世代の GPU を搭載した 1 台の PC 上で、通常の Release 構成によりビルドして測定しました。</p>
      </div>
      {env_tbl}
      <div class="prose acc-prose">
        <h3>CUDA カーネルのコンパイルオプション（<code>libaoint_gpu</code>）</h3>
        <pre><code>{html.escape(ENV["flags_cu"])}</code></pre>
        {li(
            "<code>--use_fast_math</code>、<code>--prec-div=false</code>、<code>--prec-sqrt=false</code> は<strong>使用していません</strong>。"
            "デバイス上の倍精度演算はすべて IEEE 754 最近接偶数丸め命令（<code>dfma.rn.f64</code>、<code>ddiv.rn.f64</code>、<code>dsqrt.rn.f64</code>）で実行されます。",
            "<code>nvcc</code> の <code>-O3</code> 既定により積和演算 <code>a * b + c</code> は 1 命令の FMA に融合され、丸めは 1 回になります。",
            "<code>--generate-code=arch=compute_61,code=[compute_61,sm_61]</code> により Pascal ネイティブ SASS と PTX の双方を含みます。",
        )}
        <h3>ホスト側ライブラリと検証プログラムのコンパイルオプション</h3>
        <pre><code>{html.escape(ENV["flags_cxx"])}

{html.escape(ENV["flags_tool"])}</code></pre>
        <p>公開ヘッダー <code>&lt;libaoint/gpu.hpp&gt;</code> は <code>&lt;cuda_runtime.h&gt;</code> を要求しない標準 C++17 ヘッダーであるため、検証プログラム <code>accuracy_gpu_q128.cpp</code> 自体は <code>nvcc</code> ではなく <code>g++-13</code>（<code>__float128</code> 用の GNU 拡張有効）で直接コンパイル・リンクしています。</p>
      </div>
    </section>"""))

    # Section 03
    S.append(T(f"""
    <section class="wrap section" id="reference" aria-labelledby="reference-title">
      <h2 class="section-title" id="reference-title"><span class="sec-num">03</span>Reference values and GPU kernel dispatch</h2>
      <div class="prose acc-prose">
        <h3>Quadruple-precision reference implementations</h3>
        <p>Two-electron integrals (all 11 operators across 4-, 3-, and 2-center bra-ket layouts, orders 0–2) and basic one-electron integrals (<code>overlap</code>, <code>kinetic</code>, point-charge <code>nuclear</code>, orders 0–2) use the exact same independent <code>__float128</code> McMurchie–Davidson reference as the <a href="accuracy.html#reference">CPU accuracy report (Section 03)</a> (<code>tests/reference_eri.hpp</code>, <code>tests/reference_1e.hpp</code>, <code>tests/reference_kernels.hpp</code>).
          For the GPU report, two additional independent <code>__float128</code> references are included in <code>benchmarks/accuracy_gpu_q128.cpp</code>:</p>
        {li(
            "<strong>Arbitrary-grid electrostatic potential (<code>GridPotentialRef</code>):</strong> Evaluates ⟨a | v(|<b>r</b> − <b>R</b><sub>g</sub>|) | b⟩ for bare Coulomb and range-separated <code>erfx</code> kernels in <code>__float128</code> via Hermite pair coefficients E<sub>tuv</sub> and attenuated Hermite integrals R<sub>tuv</sub> seeded by <code>__float128</code> Boys functions, differentiating shell centers by exact Gaussian power-shift identities and grid coordinates by raising R<sub>tuv</sub> indices.",
            "<strong>Three-center overlap (<code>Overlap3cRef</code>):</strong> Completes the square of three primitive Gaussians around their three-center centroid <b>G</b> = (α<b>A</b> + β<b>B</b> + γ<b>C</b>)/(α + β + γ) in <code>__float128</code>, expands (x − A<sub>x</sub>)<sup>i</sup>(x − B<sub>x</sub>)<sup>j</sup>(x − C<sub>x</sub>)<sup>k</sup> binomially about G<sub>x</sub>, and integrates against exact closed-form even Gaussian moments without using Obara–Saika recurrences.",
        )}
        <h3>GPU CUDA kernel paths exercised</h3>
        <p>Evaluating shell blocks and contractions through <code>libaoint::gpu</code> exercises distinct device kernels depending on operator, angular momentum, block size, and derivative order (<a href="gpu.html#gpu-algorithms">GPU Backend Guide, Section 9.3</a>):</p>
        {li(
            "<strong>AO-Hermite McMurchie–Davidson + 2-pass Batched DGEMM (3c/4c Coulomb &amp; RSH, d0, ℓ ≤ 4, L ≤ 12):</strong> Uses device-cached spherical/Cartesian-folded Hermite coefficients <code>E_tilde</code> and constant-top-term sparse CSR compression; small output blocks run on-chip, while larger shell sets (such as (fg|fg), (gg|gg), and multi-shell blocks) run through the built-in double-precision Batched DGEMM (<code>src/gpu/core/linalg.cuh</code>) and 32×32 diagonal transpose symmetrization.",
            "<strong>GPU PH-CYL Direct Rys &amp; 1-pass Direct Rys VRR (high-ℓ d0, and block/high-ℓ d1/d2):</strong> Tuples with ℓ ≥ 5 (or 4c L &gt; 12) at d0 use Pople–Hehre axial rotation with coplanar y-parity halving; derivative blocks and high-ℓ contractions use HRR-free 1-pass Direct Rys vertical recurrences.",
            "<strong>On-chip AO-Hermite MD derivative factorization (4c d1/d2 &amp; CPHF skeleton for ℓ ≤ 4, 3c d1 for ℓ<sub>aux</sub> ≤ 4, ℓ<sub>obs</sub> ≤ 3):</strong> Contracts density matrices into Hermite space on chip without global intermediate tensors, applying translational invariance and 1st/2nd Hermite derivative recurrences.",
            "<strong>General two-electron &amp; Obara–Saika one-electron kernels:</strong> Non-Coulomb two-electron operators (<code>delta</code>, Gaussian geminals, <code>r12</code>, Slater/Yukawa) use device radial-moment MD/Rys kernels; all 11 one-electron operators, grid potentials, and 3-center overlaps use device Obara–Saika / Hermite kernels.",
        )}
        <h3>Self-checks of the reference implementations</h3>
      </div>
      {self_tbl}
    </section>""", f"""
    <section class="wrap section" id="reference" aria-labelledby="reference-title">
      <h2 class="section-title" id="reference-title"><span class="sec-num">03</span>参照値の計算方法と GPU カーネルの経路</h2>
      <div class="prose acc-prose">
        <h3>4 倍精度（<code>__float128</code>）による独立参照実装</h3>
        <p>二電子積分（4・3・2 中心の全 11 演算子、微分 0〜2 次）と基本の一電子積分（<code>overlap</code>、<code>kinetic</code>、点電荷 <code>nuclear</code>、微分 0〜2 次）の参照値は、<a href="accuracy.html#reference">CPU 版の計算精度検証（03 節）</a>と同じく本体から独立した <code>__float128</code> McMurchie–Davidson 実装（<code>tests/reference_eri.hpp</code>、<code>tests/reference_1e.hpp</code>、<code>tests/reference_kernels.hpp</code>）で計算しています。
          本報告書ではさらに、GPU の拡張エンジンを直接 4 倍精度で検証するため、<code>benchmarks/accuracy_gpu_q128.cpp</code> に次の 2 つの独立な <code>__float128</code> 参照実装を追加しました。</p>
        {li(
            "<strong>グリッド点の静電ポテンシャル（<code>GridPotentialRef</code>）：</strong>クーロン核および距離分離 <code>erfx</code> 核に対する ⟨a | v(|<b>r</b> − <b>R</b><sub>g</sub>|) | b⟩ を、<code>__float128</code> の Hermite 展開係数 E<sub>tuv</sub> と減衰付き Hermite 積分 R<sub>tuv</sub>（<code>__float128</code> の Boys 関数から生成）で計算します。シェル中心の微分はガウス関数の厳密な次数シフト恒等式、グリッド座標の微分は R<sub>tuv</sub> の添字引き上げで求めます。",
            "<strong>3 中心重なり積分（<code>Overlap3cRef</code>）：</strong>Obara–Saika 漸化式を使わず、3 つの原始ガウス関数の積を 3 中心重心 <b>G</b> = (α<b>A</b> + β<b>B</b> + γ<b>C</b>)/(α + β + γ) のまわりに平方完成し、(x − A<sub>x</sub>)<sup>i</sup>(x − B<sub>x</sub>)<sup>j</sup>(x − C<sub>x</sub>)<sup>k</sup> を <code>__float128</code> の二項展開とガウス偶モーメントの閉じた式で直接積分します。",
        )}
        <h3>検証で通る GPU CUDA カーネル群</h3>
        <p><code>libaoint::gpu</code> のブロック評価と直接縮約は、演算子・角運動量・ブロック寸法・微分次数に応じて次の CUDA カーネル群を使い分けます（詳細は <a href="gpu.html#gpu-algorithms">GPU バックエンドガイド 9.3</a>）。</p>
        {li(
            "<strong>AO-Hermite McMurchie–Davidson 法＋2 パス Batched DGEMM（3・4 中心クーロン・距離分離、微分 0、ℓ ≤ 4、L ≤ 12）：</strong>直交↔実球面調和変換まで折り込んだ Hermite 係数キャッシュ <code>E_tilde</code> と最高次定数項の疎 CSR 分離を用い、小ブロックはオンチップ縮約、(fg|fg) や (gg|gg)・複数シェルブロックは自前の倍精度 Batched DGEMM（<code>src/gpu/core/linalg.cuh</code>）と 32×32 共有メモリ転置対称化カーネルで評価します。",
            "<strong>GPU PH-CYL Direct Rys 求積と 1 パス Direct Rys 垂直漸化式（高角運動量 d0、および微分ブロック・高角運動量微分）：</strong>ℓ ≥ 5（または 4 中心で L &gt; 12）の d0 は Pople–Hehre 軸対称回転と同一平面 y パリティ半減を併用する PH-CYL Direct Rys カーネル、微分のブロック評価と高角運動量縮約は HRR を使わない 1 パス Direct Rys 垂直漸化式で評価します。",
            "<strong>オンチップ AO-Hermite MD 微分因子分解（ℓ ≤ 4 の 4 中心勾配・ヘシアン・CPHF 骨格、および ℓ<sub>aux</sub> ≤ 4・ℓ<sub>obs</sub> ≤ 3 の 3 中心勾配）：</strong>密度行列を先に Hermite 基底へ折り込み、並進不変性と 1 階・2 階 Hermite 微分漸化式でスクラッチ領域を使わずに縮約します。",
            "<strong>一般二電子核カーネルと一電子 Obara–Saika / Hermite カーネル：</strong>接触・ガウス型ジェミナル・<code>r12</code>・スレーター／湯川の各二電子演算子は一般核 MD / Rys カーネルで、一電子演算子 11 種・グリッド静電ポテンシャル・3 中心重なりは Obara–Saika / Hermite カーネルで評価・縮約します。",
        )}
        <h3>参照実装そのものの確認</h3>
      </div>
      {self_tbl}
    </section>"""))

    # Section 04
    S.append(T(f"""
    <section class="wrap section" id="sampling" aria-labelledby="sampling-title">
      <h2 class="section-title" id="sampling-title"><span class="sec-num">04</span>Samples and definitions of the error</h2>
      <div class="prose acc-prose">
        <p>Shell tuples are drawn deterministically (seed <code>20261211</code>) with the same stratified scheme as <a href="accuracy.html#sampling">Section 04 of the CPU accuracy report</a>:</p>
        {li(
            "<strong><code>mix</code>:</strong> At least one shell in the tuple has angular momentum L, and the remaining shells are drawn uniformly from 0..L.",
            "<strong><code>top</code>:</strong> Every shell in a four-center tuple has angular momentum L — e.g. (dd|dd) through (ii|ii) — stressing high-order recurrences and solid-harmonic transformations.",
            "<strong>Nearby-atom weighting:</strong> Half of the tuples are drawn from atoms within 4.5 bohr of one another so non-negligible overlaps and multi-center nuclear derivatives are heavily represented.",
            "<strong>Elements compared per tuple:</strong> For each sampled derivative shell set, the element of largest magnitude and several uniformly drawn elements are compared against <code>__float128</code>.",
            "<strong>Relative error floor:</strong> Shell-set relative errors |I<sub>gpu</sub> − I<sub>ref</sub>| / max|shell set| are reported for shell sets with max|shell set| ≥ 10<sup>−6</sup>.",
        )}
      </div>
      <h3 class="acc-caption">Table 4-1. Molecules and basis sets</h3>
      {systems_tbl}
    </section>""", f"""
    <section class="wrap section" id="sampling" aria-labelledby="sampling-title">
      <h2 class="section-title" id="sampling-title"><span class="sec-num">04</span>標本の選び方と誤差の定義</h2>
      <div class="prose acc-prose">
        <p>シェルの組は乱数の種 <code>20261211</code> から決定論的に、<a href="accuracy.html#sampling">CPU 版の計算精度検証（04 節）</a>と同じ層別抽出で選んでいます。</p>
        {li(
            "<strong><code>mix</code>：</strong>組のうち少なくとも 1 つのシェルが角運動量 L を持ち、残りのシェルは 0..L から一様に選びます。",
            "<strong><code>top</code>：</strong>4 中心の 4 つのシェルすべてが角運動量 L を持つ組（(dd|dd)〜(ii|ii)）で、高次の漸化式と球面調和変換の条件が最も厳しい領域を重点的に調べます。",
            "<strong>近接原子の重み付け：</strong>組の半数は 4.5 bohr 以内の近接原子群から選び、重なりや多中心微分が有意な大きさを持つ組を多く含めています。",
            "<strong>組ごとに比べる要素：</strong>選ばれた微分シェルセットごとに、絶対値が最大の要素 1 つと無作為に選んだ複数の要素を <code>__float128</code> 参照値と照合します。",
            "<strong>相対誤差の下限：</strong>シェルセット最大値が極端に小さい組でのゼロ割りを避けるため、相対誤差 |I<sub>gpu</sub> − I<sub>参照</sub>| / max|シェルセット| は max|シェルセット| ≥ 10<sup>−6</sup> の組で集計しています。",
        )}
      </div>
      <h3 class="acc-caption">表 4-1　測定に使った分子と基底関数</h3>
      {systems_tbl}
    </section>"""))

    # Section 05
    S.append(T(f"""
    <section class="wrap section" id="eri" aria-labelledby="eri-title">
      <h2 class="section-title" id="eri-title"><span class="sec-num">05</span>Four-center Coulomb integrals (ab|cd)</h2>
      <div class="prose acc-prose">
        <p>Single-quartet and multi-shell blocks of four-center Coulomb integrals and their 1st and 2nd nuclear derivatives were evaluated on the GPU with <code>gpu::compute4c_block(..., /*cutoff=*/0.0)</code> across nine molecule/basis combinations up to cc-pV6Z (ℓ ≤ 6) and on randomly generated tight/diffuse Cartesian and spherical shells.</p>
      </div>
      {fig_dist}
      <details class="acc-details">
        <summary>View the error distribution of Figure 1 as a table</summary>
        <h3 class="acc-caption">Distribution of the absolute error of GPU four-center Coulomb integrals</h3>
        {hist_table(res)}
      </details>
      {fig_l}
      <h3 class="acc-caption">Table 5-1. Integral values (d0, real molecules, by angular momentum L)</h3>
      {byl_table(res, "eri4", 0, "GPU four-center Coulomb integral errors by L (d0)")}
      <h3 class="acc-caption">Table 5-2. First derivatives (d1, real molecules, by angular momentum L)</h3>
      {byl_table(res, "eri4", 1, "GPU four-center Coulomb first-derivative errors by L (d1)")}
      <h3 class="acc-caption">Table 5-3. Second derivatives (d2, real molecules, by angular momentum L)</h3>
      {byl_table(res, "eri4", 2, "GPU four-center Coulomb second-derivative errors by L (d2)")}
      <div class="prose acc-prose">
        <h3>Multi-shell 2×2×2×2 block evaluation (Batched DGEMM and diagonal transpose paths)</h3>
        <p>To verify multi-pair bucket batching, <code>use_braket_sym</code>, and the 32×32 shared-memory diagonal transpose symmetrization kernels in <code>gpu::compute4c_block</code>, contiguous 2-shell windows <code>[s, s+2)</code> (both symmetric <code>[s,s+2)<sup>4</sup></code> and general rectangular windows) were evaluated on the GPU and compared elementwise against <code>__float128</code> and CPU <code>Evaluator::compute2</code>.</p>
      </div>
      <h3 class="acc-caption">Table 5-4. Multi-shell 2×2×2×2 block errors</h3>
      {mblk_tbl}
      <h3 class="acc-caption">Table 5-5. Errors by molecule and basis set</h3>
      {system_table(res, "eri4")}
      <h3 class="acc-caption">Table 5-6. Random shells stress test (d0, by angular momentum L)</h3>
      {byl_table(res, "rand", 0, "GPU four-center Coulomb errors on random shells (d0)")}
      <h3 class="acc-caption">Table 5-7. Sampled values with the largest absolute and relative errors</h3>
      {worst_table(res, [("eri4", "Real molecules"), ("rand", "Random shells")])}
    </section>""", f"""
    <section class="wrap section" id="eri" aria-labelledby="eri-title">
      <h2 class="section-title" id="eri-title"><span class="sec-num">05</span>4 中心クーロン積分 (ab|cd)</h2>
      <div class="prose acc-prose">
        <p>実在の分子と基底関数 9 通りの組み合わせ（cc-pV6Z、ℓ ≤ 6 まで）および乱数生成シェル（鋭い関数と広がった関数、直交座標型と球面調和型の混在）について、<code>gpu::compute4c_block(..., /*cutoff=*/0.0)</code> が返す積分値・1 次微分・2 次微分を <code>__float128</code> 参照値と照合しました。</p>
      </div>
      {fig_dist}
      <details class="acc-details">
        <summary>図 1 の誤差分布を表で見る</summary>
        <h3 class="acc-caption">GPU 4 中心クーロン積分の絶対誤差の分布</h3>
        {hist_table(res)}
      </details>
      {fig_l}
      <h3 class="acc-caption">表 5-1　積分値（微分 0、実在の分子、角運動量 L ごと）</h3>
      {byl_table(res, "eri4", 0, "GPU 4 中心クーロン積分の角運動量ごとの誤差（微分 0）")}
      <h3 class="acc-caption">表 5-2　1 次微分（微分 1、実在の分子、角運動量 L ごと）</h3>
      {byl_table(res, "eri4", 1, "GPU 4 中心クーロン 1 次微分の角運動量ごとの誤差（微分 1）")}
      <h3 class="acc-caption">表 5-3　2 次微分（微分 2、実在の分子、角運動量 L ごと）</h3>
      {byl_table(res, "eri4", 2, "GPU 4 中心クーロン 2 次微分の角運動量ごとの誤差（微分 2）")}
      <div class="prose acc-prose">
        <h3>2×2×2×2 複数シェルブロックの評価（Batched DGEMM・対角転置対称化経路）</h3>
        <p><code>gpu::compute4c_block</code> における複数シェル対バケットの一括 2 パス Batched DGEMM、ブラ・ケット対称性の利用（<code>use_braket_sym</code>）、および 32×32 共有メモリ転置カーネルによる対角ブロック展開を検証するため、連続する 2 シェル窓 <code>[s, s+2)</code>（対称ブロック <code>[s,s+2)<sup>4</sup></code> と一般の直方ブロックの双方）を評価して <code>__float128</code> 参照値および CPU 版と照合しました。</p>
      </div>
      <h3 class="acc-caption">表 5-4　2×2×2×2 複数シェルブロックの誤差</h3>
      {mblk_tbl}
      <h3 class="acc-caption">表 5-5　分子と基底関数ごとの誤差</h3>
      {system_table(res, "eri4")}
      <h3 class="acc-caption">表 5-6　ランダムなシェルでのストレステスト（微分 0、角運動量 L ごと）</h3>
      {byl_table(res, "rand", 0, "ランダムなシェルでの GPU 4 中心クーロン積分の誤差（微分 0）")}
      <h3 class="acc-caption">表 5-7　誤差が最大だった標本値</h3>
      {worst_table(res, [("eri4", "実在の分子"), ("rand", "ランダムなシェル")])}
    </section>"""))

    # Section 06
    S.append(T(f"""
    <section class="wrap section" id="fitting" aria-labelledby="fitting-title">
      <h2 class="section-title" id="fitting-title"><span class="sec-num">06</span>Three-center and two-center DF Coulomb integrals</h2>
      <div class="prose acc-prose">
        <p>Three-center density-fitting integrals in both bra-auxiliary <code>(P|cd)</code> (<code>BraKet::xs_xx</code>) and ket-auxiliary <code>(cd|P)</code> (<code>BraKet::xx_xs</code>) layouts (<code>gpu::compute3c_block</code>) and two-center metric integrals <code>(P|Q)</code> (<code>BraKet::xs_xs</code>, <code>gpu::compute2c_block</code>) were verified across orders 0, 1, and 2 on benzene (cc-pVTZ / cc-pVTZ-JKFIT), ethanol (cc-pV5Z / cc-pV5Z-JKFIT, auxiliary ℓ ≤ 6), TiCl₄ (def2-TZVP / def2-TZVP-JK), and a synthetic auxiliary basis containing k-type shells (ℓ = 7) at order 0.</p>
      </div>
      <h3 class="acc-caption">Table 6-1. GPU errors of three-center and two-center Coulomb integrals</h3>
      {plain_table(df_rows, "GPU errors of three-center and two-center Coulomb integrals")}
      <h3 class="acc-caption">Table 6-2. Maximum absolute error by angular momentum L (up to k shells, L = 7)</h3>
      {generic_byl(res, "df", [("3c (P|cd)", {"braket": "xs_xx"}), ("3c (cd|P)", {"braket": "xx_xs"}), ("2c (P|Q)", {"braket": "xs_xs"})], "Maximum absolute error of GPU 3c and 2c Coulomb integrals by L")}
    </section>""", f"""
    <section class="wrap section" id="fitting" aria-labelledby="fitting-title">
      <h2 class="section-title" id="fitting-title"><span class="sec-num">06</span>3 中心・2 中心の密度フィッティング積分</h2>
      <div class="prose acc-prose">
        <p>密度フィッティングで用いる 3 中心クーロン積分の <code>(P|cd)</code>（<code>BraKet::xs_xx</code>）と <code>(cd|P)</code>（<code>BraKet::xx_xs</code>、ともに <code>gpu::compute3c_block</code>）、および 2 中心計量積分 <code>(P|Q)</code>（<code>BraKet::xs_xs</code>、<code>gpu::compute2c_block</code>）を、ベンゼン（cc-pVTZ / cc-pVTZ-JKFIT）、エタノール（cc-pV5Z / cc-pV5Z-JKFIT、補助基底 ℓ ≤ 6）、TiCl₄（def2-TZVP / def2-TZVP-JK）、さらに微分 0 での k 型補助シェル（ℓ = 7、<code>synth-aux-l7</code>）について測定しました。</p>
      </div>
      <h3 class="acc-caption">表 6-1　3 中心・2 中心クーロン積分の GPU 誤差</h3>
      {plain_table(df_rows, "3 中心・2 中心クーロン積分の GPU 誤差")}
      <h3 class="acc-caption">表 6-2　角運動量 L ごとの最大絶対誤差（k 型 L = 7 まで）</h3>
      {generic_byl(res, "df", [("3 中心 (P|cd)", {"braket": "xs_xx"}), ("3 中心 (cd|P)", {"braket": "xx_xs"}), ("2 中心 (P|Q)", {"braket": "xs_xs"})], "3 中心・2 中心クーロン積分の角運動量ごとの GPU 最大絶対誤差")}
    </section>"""))

    # Section 07
    S.append(T(f"""
    <section class="wrap section" id="operators" aria-labelledby="operators-title">
      <h2 class="section-title" id="operators-title"><span class="sec-num">07</span>Other two-electron operators</h2>
      <div class="prose acc-prose">
        <p>All 10 non-Coulomb two-electron operators were evaluated on the GPU with <code>gpu::compute4c_block</code> across derivative orders 0, 1, and 2 for ethanol / cc-pVTZ and H₂O / aug-cc-pVQZ (ℓ ≤ 4) and compared against <code>__float128</code> reference values.</p>
      </div>
      <h3 class="acc-caption">Table 7-1. Two-electron operators and parameters</h3>
      {ops_def}
      <h3 class="acc-caption">Table 7-2. GPU errors by operator</h3>
      {ops_tbl}
    </section>""", f"""
    <section class="wrap section" id="operators" aria-labelledby="operators-title">
      <h2 class="section-title" id="operators-title"><span class="sec-num">07</span>クーロン以外の二電子演算子</h2>
      <div class="prose acc-prose">
        <p>クーロン以外の 10 種の二電子演算子について、エタノール / cc-pVTZ と H₂O / aug-cc-pVQZ（ℓ ≤ 4）上で <code>gpu::compute4c_block</code>（微分 0〜2 次）を実行し、<code>__float128</code> 参照値および CPU 版と照合しました。</p>
      </div>
      <h3 class="acc-caption">表 7-1　測定した演算子とパラメータ</h3>
      {ops_def}
      <h3 class="acc-caption">表 7-2　演算子ごとの GPU 誤差</h3>
      {ops_tbl}
    </section>"""))

    # Section 08
    S.append(T(f"""
    <section class="wrap section" id="one-electron" aria-labelledby="one-electron-title">
      <h2 class="section-title" id="one-electron-title"><span class="sec-num">08</span>One-electron integrals, grid potential, and all 22 operators</h2>
      <div class="prose acc-prose">
        <p>Overlap, kinetic energy, and point-charge nuclear attraction integrals (<code>gpu::compute1e_block</code>, including nuclear charge-position derivatives), arbitrary-grid electrostatic potentials (<code>gpu::compute_grid_potential</code>, bare Coulomb and range-separated <code>erfx</code>), and three-center overlap integrals (<code>gpu::compute_overlap_3c_block</code>, up to ℓ = 7) were compared directly against <code>__float128</code> reference values across orders 0, 1, and 2.</p>
      </div>
      <h3 class="acc-caption">Table 8-1. GPU errors against <code>__float128</code> for one-electron and extension engines</h3>
      {plain_table(one_rows, "GPU errors of one-electron and extension engines")}
      <h3 class="acc-caption">Table 8-2. Maximum absolute error by angular momentum L</h3>
      {generic_byl(res, "one", [("overlap", {"oper": "overlap", "braket": "x_x"}), ("kinetic", {"oper": "kinetic", "braket": "x_x"}), ("nuclear", {"oper": "nuclear", "braket": "x_x"}), ("ESP (erfx)", {"oper": "grid_erfx", "braket": "x_x"}), ("3c overlap", {"oper": "overlap_3c", "braket": "xxx"})], "Maximum absolute error of one-electron and extension engines by L")}
      <div class="prose acc-prose">
        <h3>Complete 22-operator GPU vs CPU consistency check</h3>
        <p>In addition to the <code>__float128</code> comparisons above, all 22 <code>libaoint::Operator</code> enumerators — including attenuated nuclear potentials (<code>erf_nuclear</code>, <code>erfc_nuclear</code>, <code>erfx_nuclear</code>) with mixed bare point charges and finite Gaussian nuclear charge distributions (<code>GaussianCharge</code>, ζ = 18 bohr<sup>−2</sup> on oxygen), Cartesian and 25-component spherical electric multipoles (<code>emultipole1..3</code>, <code>sphemultipole</code>), and the 4-component relativistic nuclear potential operator <code>opVop</code> — were evaluated on H₂O / cc-pVTZ (+ cc-pVTZ-JKFIT) across matrices, derivative blocks, and Fock contractions and compared elementwise with the CPU backend.</p>
      </div>
      <h3 class="acc-caption">Table 8-3. GPU vs CPU agreement across all 22 operators (<code>cutoff = 0</code>)</h3>
      {op22_table(res)}
    </section>""", f"""
    <section class="wrap section" id="one-electron" aria-labelledby="one-electron-title">
      <h2 class="section-title" id="one-electron-title"><span class="sec-num">08</span>一電子積分・グリッド静電ポテンシャル・3 中心重なりと全 22 演算子</h2>
      <div class="prose acc-prose">
        <p>重なり・運動エネルギー・点電荷核引力（<code>gpu::compute1e_block</code>、点電荷位置の微分を含む）、任意グリッド点の静電ポテンシャル（<code>gpu::compute_grid_potential</code>、クーロン核と距離分離 <code>erfx</code> 核）、および 3 中心重なり積分（<code>gpu::compute_overlap_3c_block</code>、ℓ = 7 まで）を微分 0〜2 次にわたって <code>__float128</code> 参照値と直接照合しました。</p>
      </div>
      <h3 class="acc-caption">表 8-1　一電子積分と拡張エンジンの <code>__float128</code> 参照値に対する GPU 誤差</h3>
      {plain_table(one_rows, "一電子積分と拡張エンジンの GPU 誤差")}
      <h3 class="acc-caption">表 8-2　角運動量 L ごとの最大絶対誤差</h3>
      {generic_byl(res, "one", [("重なり", {"oper": "overlap", "braket": "x_x"}), ("運動", {"oper": "kinetic", "braket": "x_x"}), ("核引力", {"oper": "nuclear", "braket": "x_x"}), ("ESP (erfx)", {"oper": "grid_erfx", "braket": "x_x"}), ("3c 重なり", {"oper": "overlap_3c", "braket": "xxx"})], "一電子積分と拡張エンジンの角運動量ごとの GPU 最大絶対誤差")}
      <div class="prose acc-prose">
        <h3>全 22 演算子における GPU 版と CPU 版の一致確認</h3>
        <p>上の <code>__float128</code> 直接検証に加え、点電荷と有限ガウス核電荷（<code>GaussianCharge</code>、酸素原子で ζ = 18 bohr<sup>−2</sup>）を混在させた距離分離核引力（<code>erf_nuclear</code>、<code>erfc_nuclear</code>、<code>erfx_nuclear</code>）、直交座標・25 成分球面電気多極子（<code>emultipole1..3</code>、<code>sphemultipole</code>）、および 4 成分の相対論的核ポテンシャル項 <code>opVop</code> を含む全 22 種の <code>libaoint::Operator</code> について、H₂O / cc-pVTZ（＋cc-pVTZ-JKFIT）で行列評価・微分ブロック・Fock 縮約を実行し、CPU 版と全要素を比較しました。</p>
      </div>
      <h3 class="acc-caption">表 8-3　全 22 演算子における GPU 版と CPU 版の最大差（<code>cutoff = 0</code>）</h3>
      {op22_table(res)}
    </section>"""))

    cq_nbf = res.basis[("water", "cc-pvdz")]["functions"]
    cq_naux = res.basis[("water", "def2-tzvp-jk")]["functions"]

    # Section 09
    S.append(T(f"""
    <section class="wrap section" id="contractions" aria-labelledby="contractions-title">
      <h2 class="section-title" id="contractions-title"><span class="sec-num">09</span>Direct contractions, MO transformations, and screening</h2>
      <div class="prose acc-prose">
        <h3>9.1 Direct GPU contractions against exact <code>__float128</code> reference contractions</h3>
        <p>In production calculations, <code>libaoint::gpu</code> is used primarily through direct contraction drivers that accumulate Fock matrices, nuclear gradients, nuclear Hessians, CPHF skeleton derivative matrices, and AO→MO transformations on the device without materializing 4D AO tensors on the host.
          To measure the true total error of these drivers — including device Hermite folding, symmetry factors, and parallel <code>atomicAdd</code> accumulation — full four-center, three-center, two-center, one-electron, grid-potential, and three-center-overlap integral and derivative tensors were computed in <code>__float128</code> on H₂O / cc-pVDZ ({num(cq_nbf)} AOs, + def2-TZVP-JK, {num(cq_naux)} auxiliary functions) and contracted in <code>__float128</code> arithmetic against deterministic test densities and orbital coefficients.</p>
      </div>
      <h3 class="acc-caption">Table 9-1. Errors of {len(res.contract_q128)} direct GPU contractions against <code>__float128</code> contractions (H₂O / cc-pVDZ + def2-TZVP-JK, <code>cutoff = 0</code>)</h3>
      {contract_q128_table(res)}
      <div class="prose acc-prose">
        <h3>9.2 Real-molecule contractions (up to h and i shells), <code>atomicAdd</code> reproducibility, and <code>_range</code> additivity</h3>
        <p>On six basis-set systems — H₂O / cc-pVTZ (58 AOs, including 2nd-derivative nuclear Hessian), benzene / cc-pVTZ (264 AOs), H₂O / aug-cc-pVQZ (172 AOs, diffuse g shells), TiCl₄ / def2-TZVP (193 AOs), H₂O / cc-pV5Z (201 AOs, h shells), and H₂O / cc-pV6Z (322 AOs, i shells) — Table 9-2 reports three quantities with screening disabled (<code>cutoff = 0</code>):
          (1) the difference <code>|GPU − CPU|</code> against multi-threaded CPU <code>FockContractor</code> / <code>TwoBodyDerivContractor</code>,
          (2) the run-to-run difference between two identical GPU invocations caused by non-deterministic floating-point <code>atomicAdd</code> scheduling across thread blocks, and
          (3) the difference between summing three disjoint <code>_range</code> slices (the multi-GPU partitioning path; <a href="gpu.html#multi-gpu">GPU Guide, Section 07</a>) and a single full-range GPU call.
          Diagonal Cauchy–Schwarz upper bounds (<code>gpu::compute_pair_schwarz_norms</code> and <code>gpu::compute_aux_schwarz_norms</code>) are also checked against <code>SchwarzBounds</code>.</p>
      </div>
      <h3 class="acc-caption">Table 9-2. Real-molecule GPU contractions, run-to-run <code>atomicAdd</code> jitter, and 3-slice <code>_range</code> additivity (<code>cutoff = 0</code>)</h3>
      {contract_real_table(res)}
      <div class="prose acc-prose">
        <h3>9.3 Density-weighted Schwarz (<code>DSchwarz</code>) <code>cutoff</code> threshold behavior</h3>
        <p>When a positive <code>cutoff</code> and precomputed <code>SchwarzBounds</code> (+ <code>ShellBlockNorms</code>) are passed to <code>libaoint::gpu</code> contraction drivers, shell quartets and triplets whose rigorous density-weighted Cauchy–Schwarz upper bound falls below <code>cutoff</code> are skipped on the device.
          Figure 3 and Table 9-3 compare screened GPU outputs at <code>cutoff</code> = 10<sup>−14</sup>, 10<sup>−12</sup>, 10<sup>−10</sup>, and 10<sup>−8</sup> against the unscreened (<code>cutoff = 0</code>) GPU result: the maximum element error tracks <code>cutoff</code> smoothly, and <code>cutoff = 10<sup>−12</sup></code> keeps J, K, and RI-J errors near 10<sup>−12</sup> and nuclear gradients near 10<sup>−11</sup> a.u.</p>
      </div>
      {cutoff_figure(res)}
      <h3 class="acc-caption">Table 9-3. Maximum and RMS contraction differences against <code>cutoff = 0</code></h3>
      {cutoff_table(res)}
    </section>""", f"""
    <section class="wrap section" id="contractions" aria-labelledby="contractions-title">
      <h2 class="section-title" id="contractions-title"><span class="sec-num">09</span>直接縮約・分子軌道変換・分割実行・スクリーニングの精度</h2>
      <div class="prose acc-prose">
        <h3>9.1 4 倍精度で縮約した参照値との直接照合</h3>
        <p>実用計算では、4 次元 AO 積分テンソルをホストへ書き出さずにデバイス上で直接 Fock 行列、エネルギー勾配・ヘシアン、CPHF 骨格微分行列、分子軌道積分へ縮約するドライバ群が主たる入口になります。
          Hermite 基底への折り込み、置換対称性の重み、および並列 <code>atomicAdd</code> 集約まで含めた総誤差を確かめるため、H₂O / cc-pVDZ（{num(cq_nbf)} 基底、補助基底 def2-TZVP-JK は {num(cq_naux)} 関数）について全積分・微分テンソルを <code>__float128</code> で計算してそのまま <code>__float128</code> で縮約した参照値を作り、{len(res.contract_q128)} 種の GPU 直接縮約関数と照合しました。</p>
      </div>
      <h3 class="acc-caption">表 9-1　4 倍精度縮約参照値に対する GPU 直接縮約 {len(res.contract_q128)} 種の誤差（H₂O / cc-pVDZ + def2-TZVP-JK、<code>cutoff = 0</code>）</h3>
      {contract_q128_table(res)}
      <div class="prose acc-prose">
        <h3>9.2 実分子（h・i 型シェルを含む）での縮約、<code>atomicAdd</code> の再現性、<code>_range</code> 分割の加法性</h3>
        <p>6 つの分子・基底関数系 — H₂O / cc-pVTZ（58 基底、2 次微分ヘシアンを含む）、ベンゼン / cc-pVTZ（264 基底）、H₂O / aug-cc-pVQZ（172 基底、広がった g 型を含む）、TiCl₄ / def2-TZVP（193 基底）、H₂O / cc-pV5Z（201 基底、h 型を含む）、H₂O / cc-pV6Z（322 基底、i 型を含む）— について、スクリーニングなし（<code>cutoff = 0</code>）で次の 3 項目を測定しました（表 9-2）。
          （1）CPU 版（<code>FockContractor</code>・<code>TwoBodyDerivContractor</code>）との差 <code>|GPU − CPU|</code>、
          （2）スレッドブロック間の並列倍精度 <code>atomicAdd</code> の加算順の揺らぎによる同一 GPU 計算の再実行間の差、
          （3）複数 GPU 分割用の <code>_range</code> 関数（<a href="gpu.html#multi-gpu">GPU ガイド 07 節</a>）で仕事の範囲を 3 分割して足し合わせた値と一括実行との差。
          あわせて Schwarz 上界の対角要素（<code>gpu::compute_pair_schwarz_norms</code>・<code>gpu::compute_aux_schwarz_norms</code>）も <code>SchwarzBounds</code> と比較しています。</p>
      </div>
      <h3 class="acc-caption">表 9-2　実分子での GPU 直接縮約、<code>atomicAdd</code> 再実行間の揺らぎ、3 分割 <code>_range</code> の加法性（<code>cutoff = 0</code>）</h3>
      {contract_real_table(res)}
      <div class="prose acc-prose">
        <h3>9.3 密度重み付き Schwarz（<code>DSchwarz</code>）閾値 <code>cutoff</code> と縮約誤差</h3>
        <p><code>SchwarzBounds</code>（および <code>ShellBlockNorms</code>）を設定して正の <code>cutoff</code> を渡すと、密度重み付き Cauchy–Schwarz 上界が <code>cutoff</code> を下回るシェルの組がデバイス上で省かれます。
          図 3 と表 9-3 は <code>cutoff</code> = 10<sup>−14</sup>、10<sup>−12</sup>、10<sup>−10</sup>、10<sup>−8</sup> での出力をスクリーニングなし（<code>cutoff = 0</code>）の GPU 出力と比べた結果で、誤差は指定した <code>cutoff</code> に沿って滑らかに変化し、<code>cutoff = 10<sup>−12</sup></code> では J・K・RI-J の最大誤差が 10<sup>−12</sup> 台、核座標勾配で 10<sup>−11</sup> a.u. 台に保たれます。</p>
      </div>
      {cutoff_figure(res)}
      <h3 class="acc-caption">表 9-3　DSchwarz 閾値 <code>cutoff</code> ごとのスクリーニングなし（<code>cutoff = 0</code>）との差</h3>
      {cutoff_table(res)}
    </section>"""))

    # Section 10
    S.append(T(f"""
    <section class="wrap section" id="limits" aria-labelledby="limits-title">
      <h2 class="section-title" id="limits-title"><span class="sec-num">10</span>Scope, limitations, and caveats</h2>
      <div class="prose acc-prose">
        {li(
            "<strong>Sample-based and stratified integral statistics.</strong> As in the CPU report, “max” values in Sections 05–08 are maxima over stratified samples enriched in high angular momentum, not analytical bounds over every possible shell tuple.",
            "<strong>Measured on a Pascal (<code>sm_61</code>) GPU; Tensor Core <code>mma.sync</code> on <code>sm_80+</code> was not executed on this machine.</strong> "
            "On Ampere and newer GPUs (<code>sm_80+</code>), the double-precision Batched DGEMM and RI-K outer-product kernels in <code>src/gpu/core/linalg.cuh</code> dispatch <code>mma.sync.aligned.m8n8k4.f64</code> instructions. "
            "Because FP64 Tensor Cores execute IEEE-754 round-to-nearest fused multiply-adds, the error order of magnitude is expected to be comparable, with only trailing-ULP differences from summation order, but it was not measured directly here.",
            f"<strong>Non-deterministic trailing bits in parallel reductions.</strong> "
            f"Contraction drivers accumulate contributions from concurrent thread blocks with 64-bit floating-point <code>atomicAdd</code>. "
            f"Because floating-point addition is not associative, repeated runs on the same input can differ in the last few ULPs (at most {sci(atomic_max)} in Table 9-2). Single-tuple block evaluations have deterministic reduction order.",
            "<strong>Device-pointer (<code>*_device</code>), unified options (<code>*_ex</code>), and C ABI (<code>libaoint_gpu_*</code>) wrappers.</strong> "
            "These entry points forward directly to the same internal CUDA drivers (<code>rys_or_general_*_gpu</code>) measured here, omitting only host-device memory copies; their interface parity is covered by <code>tests/test_gpu.cpp</code>, <code>tests/test_gpu_c_api.c</code>, and <code>tests/test_gpu_device.cpp</code>.",
            "<strong>Shared basis normalization and solid-harmonic conventions.</strong> "
            "Both <code>libaoint::gpu</code> and the <code>__float128</code> references read libaoint's normalized contraction coefficients and Cartesian-to-spherical transformation coefficients (diagonal unit-matrix normalization verified in Table 3-1).",
        )}
      </div>
    </section>""", f"""
    <section class="wrap section" id="limits" aria-labelledby="limits-title">
      <h2 class="section-title" id="limits-title"><span class="sec-num">10</span>測定範囲と注意点</h2>
      <div class="prose acc-prose">
        {li(
            "<strong>層別標本による統計です。</strong>05〜08 節の「最大」は高角運動量の組を多めに抽出した標本中での最大値であり、起こり得るすべてのシェルの組に対する理論上限ではありません。",
            "<strong>Pascal 世代（<code>sm_61</code>）1 機種での実測であり、<code>sm_80+</code> の倍精度 Tensor Core 経路はこのマシンでは実行していません。</strong>"
            "Ampere 世代以降（<code>sm_80+</code>）では、<code>src/gpu/core/linalg.cuh</code> の Batched DGEMM と RI-K 外積集約が倍精度 Tensor Core 命令（<code>mma.sync.aligned.m8n8k4.f64</code>）を使います。"
            "FP64 Tensor Core も IEEE 754 最近接丸めの積和演算であるため、加算順序の違いによる末尾数 ULP の差にとどまると見込まれますが、本測定機（<code>sm_61</code>）では通常の FP64 FMA 経路のみが実行されています。",
            f"<strong>並列縮約における末尾ビットの非決定性。</strong>"
            f"直接縮約ドライバは複数スレッドブロックからの寄与を倍精度の <code>atomicAdd</code> で集約します。浮動小数点加算は結合法則を満たさないため、同じ入力でも実行のたびに末尾数 ULP（表 9-2 で最大 {sci(atomic_max)}）の揺らぎが生じます。単一組のブロック評価では加算順序は決定的です。",
            "<strong>デバイス配列版（<code>*_device</code>）・統合オプション API（<code>*_ex</code>）・C ABI（<code>libaoint_gpu_*</code>）。</strong>"
            "これらはホスト↔デバイス転送を省くか引数を詰め替える薄いラッパーで、内部では本測定と同じ CUDA ドライバ群（<code>rys_or_general_*_gpu</code>）を呼び出します。インターフェースの整合は <code>tests/test_gpu.cpp</code>、<code>tests/test_gpu_c_api.c</code>、<code>tests/test_gpu_device.cpp</code> で検査しています。",
            "<strong>共有している規格化・球面調和変換係数。</strong>"
            "規格化済みの縮約係数と実球面調和関数への変換係数は、CPU 版報告書と同じく libaoint の値を 4 倍精度参照側でも共有しています（対角重なりが単位行列になることは表 3-1 で 4 倍精度検証済み）。",
        )}
      </div>
    </section>"""))

    # Section 11
    S.append(T(f"""
    <section class="wrap section" id="reproduce" aria-labelledby="reproduce-title">
      <h2 class="section-title" id="reproduce-title"><span class="sec-num">11</span>How to reproduce</h2>
      <div class="prose acc-prose">
        <p>The GPU verification program is <code>benchmarks/accuracy_gpu_q128.cpp</code>. It requires an NVIDIA GPU with CUDA Toolkit and GCC (<code>__float128</code> / <code>libquadmath</code>), and needs no external integral library.</p>
        <pre><code>cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \\
      -DLIBAOINT_ENABLE_CUDA=ON -DLIBAOINT_BUILD_BENCHMARKS=ON
cmake --build build-cuda --target accuracy_gpu_q128

# Full measurement for this report (about {minutes(wall)} with 1 GPU + {threads} CPU threads)
./build-cuda/benchmarks/accuracy_gpu_q128 --out docs/accuracy/gpu_results.jsonl

# Regenerate docs/gpu-accuracy.html and docs/en/gpu-accuracy.html
python3 benchmarks/gpu_accuracy_report.py</code></pre>
        {li(
            "<code>--groups eri4,multiblock,rand,df,ops,one,op22,contractions,self</code>: selects which verification groups to run.",
            "<code>--scale 0.1</code>: scales down the number of sampled shell tuples for a quick smoke check.",
            "<code>--threads N</code>: number of CPU threads used for <code>__float128</code> reference evaluation (sampling is seed-deterministic and independent of <code>N</code>).",
            "<code>--device D</code>: selects the CUDA device index passed to <code>gpu::Workspace(D)</code> (default <code>0</code>).",
            "<code>--inspect molecule/basis i,j,k,l[,deriv]</code>: prints one four-center Coulomb quartet in detail, comparing <code>libaoint::gpu</code>, CPU <code>Evaluator</code>, and the 34-digit <code>__float128</code> reference.",
        )}
        <p>All numbers, figures, and tables on this page are generated deterministically by <code>benchmarks/gpu_accuracy_report.py</code> from <a href="../accuracy/gpu_results.jsonl"><code>docs/accuracy/gpu_results.jsonl</code></a>.</p>
      </div>
    </section>""", f"""
    <section class="wrap section" id="reproduce" aria-labelledby="reproduce-title">
      <h2 class="section-title" id="reproduce-title"><span class="sec-num">11</span>再現方法</h2>
      <div class="prose acc-prose">
        <p>GPU 精度検証プログラムは <code>benchmarks/accuracy_gpu_q128.cpp</code> です。CUDA デバイス・CUDA Toolkit と GCC（<code>__float128</code> と <code>libquadmath</code>）があればビルドでき、外部の積分ライブラリは不要です。</p>
        <pre><code>cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \\
      -DLIBAOINT_ENABLE_CUDA=ON -DLIBAOINT_BUILD_BENCHMARKS=ON
cmake --build build-cuda --target accuracy_gpu_q128

# 本報告書の測定（GPU 1 基＋CPU {threads} スレッドで約 {max(1, round(wall / 60))} 分）
./build-cuda/benchmarks/accuracy_gpu_q128 --out docs/accuracy/gpu_results.jsonl

# docs/gpu-accuracy.html と docs/en/gpu-accuracy.html を再生成する
python3 benchmarks/gpu_accuracy_report.py</code></pre>
        {li(
            "<code>--groups eri4,multiblock,rand,df,ops,one,op22,contractions,self</code>：実行する測定グループを選びます。",
            "<code>--scale 0.1</code>：シェルの組の数を縮小して短時間で動作確認するときに使います。",
            "<code>--threads N</code>：<code>__float128</code> 参照値の計算に使う CPU スレッド数です（標本は乱数の種で決まり、スレッド数に依存しません）。",
            "<code>--device D</code>：<code>gpu::Workspace(D)</code> に渡す CUDA デバイス番号です（既定は <code>0</code>）。",
            "<code>--inspect 分子/基底関数 i,j,k,l[,微分次数]</code>：指定した 4 中心クーロン四重項の <code>libaoint::gpu</code>・CPU 版・<code>__float128</code> 参照値を詳しく表示します。",
        )}
        <p>本ページのすべての数値・図表は、<a href="accuracy/gpu_results.jsonl"><code>docs/accuracy/gpu_results.jsonl</code></a> から <code>benchmarks/gpu_accuracy_report.py</code> によって自動生成されています。</p>
      </div>
    </section>"""))

    return "\n".join(S)


PAGE = {
    "en": """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GPU accuracy verification | libaoint</title>
  <meta name="description" content="Numerical accuracy verification of the CUDA GPU backend libaoint::gpu (libaoint_gpu) against independent quadruple-precision (__float128) reference values across 4-, 3-, and 2-center integrals, all 22 operators, derivative orders 0 to 2, and direct GPU contractions.">
  <meta name="theme-color" content="#0f1d24">
  <link rel="icon" href="../favicon.svg" type="image/svg+xml">
  <link rel="alternate" hreflang="ja" href="../gpu-accuracy.html">
  <link rel="alternate" hreflang="en" href="gpu-accuracy.html">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&amp;family=IBM+Plex+Sans+JP:wght@400;500;700&amp;family=STIX+Two+Text:ital,wght@0,400;0,500;1,400&amp;display=swap">
  <link rel="stylesheet" href="../style.css">
  <script src="../site.js" defer></script>
</head>
<body>
  <!-- This page is generated by benchmarks/gpu_accuracy_report.py from docs/accuracy/gpu_results.jsonl.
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
          <li><a href="build.html">Build</a></li>
          <li><a href="index.html#guides">Embedding guides</a></li>
          <li><a href="parallelization.html">Parallelization</a></li>
          <li><a href="gpu.html">GPU</a></li>
          <li><a href="api.html">API reference</a></li>
          <li><a class="nav-github" href="https://github.com/hnakada123/libaoint">GitHub</a></li>
          <li><a class="nav-lang" href="../gpu-accuracy.html" lang="ja" hreflang="ja">日本語</a></li>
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
            <li><a href="gpu.html">GPU (CUDA) backend</a></li>
            <li aria-current="page">GPU accuracy verification</li>
          </ol>
        </nav>
        <p class="eyebrow">REPORT · GPU ACCURACY</p>
        <h1>GPU accuracy verification</h1>
        <p class="lead">This report measures the numerical errors of integrals, nuclear derivatives (orders 0 to 2), and direct tensor contractions computed on an NVIDIA GPU by <code>libaoint::gpu</code> (<code>libaoint_gpu</code>) against reference values computed independently in quadruple precision (<code>__float128</code>), and checks agreement across all 22 operators and density-weighted Schwarz screening thresholds.</p>
      </div>
      <div class="def-card">
        <p class="eyebrow">Definition of the error</p>
        <span class="math">ε = | I<sub>gpu</sub> − I<sub>ref</sub> |</span>
        <p>I<sub>ref</sub> is computed independently in <code>__float128</code> (quadruple precision, ~34 decimal digits) without calling libaoint's CPU or GPU kernels. All values are in atomic units.</p>
      </div>
    </div>
  </div>

  <nav class="toc-bar" aria-label="On this page">
    <div class="wrap">
      <ol>
        <li><a href="#summary"><span class="toc-num">01</span>Overview</a></li>
        <li><a href="#environment"><span class="toc-num">02</span>Test environment</a></li>
        <li><a href="#reference"><span class="toc-num">03</span>Reference &amp; kernels</a></li>
        <li><a href="#sampling"><span class="toc-num">04</span>Samples and errors</a></li>
        <li><a href="#eri"><span class="toc-num">05</span>4-center Coulomb</a></li>
        <li><a href="#fitting"><span class="toc-num">06</span>3- and 2-center DF</a></li>
        <li><a href="#operators"><span class="toc-num">07</span>Other 2e operators</a></li>
        <li><a href="#one-electron"><span class="toc-num">08</span>1e &amp; all 22 ops</a></li>
        <li><a href="#contractions"><span class="toc-num">09</span>Direct contractions</a></li>
        <li><a href="#limits"><span class="toc-num">10</span>Scope and caveats</a></li>
        <li><a href="#reproduce"><span class="toc-num">11</span>How to reproduce</a></li>
      </ol>
    </div>
  </nav>

  <main class="ref-page acc-page">
@@BODY@@

    <div class="wrap">
      <nav class="page-nav" aria-label="Previous and next pages">
        <a href="gpu.html"><span class="page-nav-label">← Guide</span><span class="page-nav-title">GPU (CUDA) backend</span></a>
        <a class="page-nav-next" href="accuracy.html"><span class="page-nav-label">Related →</span><span class="page-nav-title">CPU accuracy verification</span></a>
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
  <title>GPU バックエンドの計算精度検証 | libaoint</title>
  <meta name="description" content="libaoint の CUDA GPU バックエンド libaoint::gpu（libaoint_gpu）が返す積分・微分（0〜2 次）・直接縮約テンソルの誤差を、独立な 4 倍精度（__float128）参照値および全 22 演算子にわたって実機検証した報告書。">
  <meta name="theme-color" content="#0f1d24">
  <link rel="icon" href="favicon.svg" type="image/svg+xml">
  <link rel="alternate" hreflang="ja" href="gpu-accuracy.html">
  <link rel="alternate" hreflang="en" href="en/gpu-accuracy.html">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&amp;family=IBM+Plex+Sans+JP:wght@400;500;700&amp;family=STIX+Two+Text:ital,wght@0,400;0,500;1,400&amp;display=swap">
  <link rel="stylesheet" href="style.css">
  <script src="site.js" defer></script>
</head>
<body>
  <!-- このページは benchmarks/gpu_accuracy_report.py が docs/accuracy/gpu_results.jsonl から作ります。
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
          <li><a href="build.html">ビルド</a></li>
          <li><a href="index.html#guides">組み込みガイド</a></li>
          <li><a href="parallelization.html">並列化</a></li>
          <li><a href="gpu.html">GPU</a></li>
          <li><a href="api.html">API リファレンス</a></li>
          <li><a class="nav-github" href="https://github.com/hnakada123/libaoint">GitHub</a></li>
          <li><a class="nav-lang" href="en/gpu-accuracy.html" lang="en" hreflang="en">English</a></li>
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
            <li><a href="gpu.html">GPU（CUDA）バックエンド</a></li>
            <li aria-current="page">GPU バックエンドの計算精度検証</li>
          </ol>
        </nav>
        <p class="eyebrow">REPORT · GPU ACCURACY</p>
        <h1>GPU バックエンドの計算精度検証</h1>
        <p class="lead">CUDA バックエンド <code>libaoint::gpu</code>（<code>libaoint_gpu</code>）が NVIDIA GPU 上で計算する積分、原子核座標についての 1 次・2 次微分、および直接縮約テンソルの誤差を、4 倍精度（<code>__float128</code>）で独立に計算した参照値と照合して測りました。あわせて全 22 演算子での一致と、密度重み付き Schwarz スクリーニング閾値 <code>cutoff</code> の挙動もまとめています。</p>
      </div>
      <div class="def-card">
        <p class="eyebrow">誤差の定義</p>
        <span class="math">ε = | I<sub>gpu</sub> − I<sub>参照</sub> |</span>
        <p>I<sub>参照</sub> は libaoint の CPU・GPU カーネルを呼ばずに <code>__float128</code>（4 倍精度、約 34 桁）で独立に計算した値です。数値はすべて原子単位です。</p>
      </div>
    </div>
  </div>

  <nav class="toc-bar" aria-label="このページの目次">
    <div class="wrap">
      <ol>
        <li><a href="#summary"><span class="toc-num">01</span>概要</a></li>
        <li><a href="#environment"><span class="toc-num">02</span>検証環境</a></li>
        <li><a href="#reference"><span class="toc-num">03</span>参照値とカーネル</a></li>
        <li><a href="#sampling"><span class="toc-num">04</span>標本と誤差</a></li>
        <li><a href="#eri"><span class="toc-num">05</span>4 中心クーロン</a></li>
        <li><a href="#fitting"><span class="toc-num">06</span>3・2 中心 DF</a></li>
        <li><a href="#operators"><span class="toc-num">07</span>他の二電子演算子</a></li>
        <li><a href="#one-electron"><span class="toc-num">08</span>一電子と全 22 演算子</a></li>
        <li><a href="#contractions"><span class="toc-num">09</span>直接縮約と閾値</a></li>
        <li><a href="#limits"><span class="toc-num">10</span>範囲と注意</a></li>
        <li><a href="#reproduce"><span class="toc-num">11</span>再現方法</a></li>
      </ol>
    </div>
  </nav>

  <main class="ref-page acc-page">
@@BODY@@

    <div class="wrap">
      <nav class="page-nav" aria-label="前後のページ">
        <a href="gpu.html"><span class="page-nav-label">← ガイド</span><span class="page-nav-title">GPU（CUDA）バックエンド</span></a>
        <a class="page-nav-next" href="accuracy.html"><span class="page-nav-label">関連 →</span><span class="page-nav-title">CPU 版の計算精度検証</span></a>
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
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "accuracy" / "gpu_results.jsonl"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs" / "gpu-accuracy.html"
    res = GpuResults(src)
    for LANG, out in (("en", dst.parent / "en" / dst.name), ("ja", dst)):
        page = (PAGE[LANG]
                .replace("@@BODY@@", build(res))
                .replace("@@SCRIPT@@", CHART_SCRIPT.replace("@@COMMENT@@", CHART_COMMENT[LANG])))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page)
        print(f"{out}: {len(page):,} characters from {getattr(res, 'n_raw_records', len(res.rec))} integral records, "
              f"{len(res.op22)} op22 checks, and {len(res.contract_q128) + len(res.contract_real)} contraction checks")


if __name__ == "__main__":
    main()
