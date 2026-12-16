# tools — 生成器と補助スクリプト

[English](README.md) | 日本語

`src/engine/generated/` のカーネル・Boys 関数表・Yukawa 表・Rys 係数表は、
ここにある生成器で作られたものです（手で編集しないでください）。

## 再生成

```bash
python3 tools/regenerate.py            # PH+MD カーネル・Boys 表・Yukawa 表（約 3 分）
python3 tools/regenerate.py --rys      # Rys 係数表も（4 倍精度、さらに約 10 分）
python3 tools/regenerate.py --check    # 一時ディレクトリに生成し、同梱のファイルと比較
python3 tools/regenerate.py --only kernels|boys|yukawa|rys
```

必要なもの：Python 3 と [`requirements.txt`](requirements.txt) に記載のパッケージ
（カーネル・Boys/Yukawa 表には sympy・mpmath、解説用スクリプトには numpy・scipy）、
および libquadmath を使える C++ コンパイラ（Rys 係数表。`CXX` 環境変数で選択）。

生成器本体の単体テストは次で実行できます：

```bash
python3 -m unittest discover -s tools/tests -v
```

再生成したら、ビルドしてテストを通してください。Rys 係数表を作り直した場合は特に
`ctest -R rys_quadrature_moments` で根・重みのモーメントを確認します。

| 生成されるファイル | 生成器とオプション |
|---|---|
| `src/engine/generated/md_d_kern_ph_L0..L8.cpp` | `gen_eri_kernels.py d_kern_ph_L<N>` |
| `src/engine/generated/md_f_kern_ph_L3..L7.cpp` | `gen_eri_kernels.py f_kern_ph_L<N>` |
| `src/engine/generated/md_d_kern_ph_coplanar_L0..L8.cpp`, `md_f_kern_ph_coplanar_L3..L7.cpp` | `gen_eri_kernels.py *_coplanar*` |
| `src/engine/generated/md_d_kern_ph_pairs_*.cpp`, `phmd_pair_dispatch.inc` | `gen_eri_kernels.py d_kern_ph_pairs_split DIR 16` |
| `src/engine/generated/md_d_kern_ph_pairs_coplanar_*.cpp` | `gen_eri_kernels.py d_kern_ph_pairs_coplanar_split DIR 16` |
| `src/engine/generated/phmd_{single,coplanar}_dispatch.inc`, `generated_sources.cmake` | `phmd_codegen/manifest.py`（`regenerate.py` から単一マニフェストで一括自動生成） |
| `src/engine/generated/boys_grid_cheb_data.cpp` | `gen_chebyshev_boys_grid.py --economize --order 7 --grid-step 0.125 --target-error 1e-17` |
| `src/engine/generated/fast_yukawa_tables.inc`, `simd_exp_poly.inc` | `gen_fast_yukawa_tables.py` |
| `src/engine/generated/rys_cheb_coeffs.cpp` | `rys/rys_chebyshev --codegen=cpp --Nmax=13 --Msub=154 --K=200` |

生成器はどれも、そのままビルドできる libaoint の翻訳単位（SPDX 行、`#include`、
`namespace libaoint::engine`）を出力します。共通の体裁は `codegen_common.py` にあります。

## 基底関数ファイル（.g94）の取得

libaoint 本体は基底関数データ一式を同梱していません。`basis_set_exchange` パッケージをインストールした環境では、
`fetch_basis.py` を使って Basis Set Exchange から libaoint 用の `.g94` ファイルを生成できます
（ファイル名の正規化と ECP 元素の自動除外を行います）。

```bash
pip install basis_set_exchange
python3 tools/fetch_basis.py --preset standard          # 定番 17 種を basis/ に生成
python3 tools/fetch_basis.py --elements H,O cc-pvdz "6-31g*"
python3 tools/fetch_basis.py --list-presets
```

## 各ファイル

| ファイル | 内容 |
|---|---|
| `phmd_codegen/` | PH+MD コード生成器本体：`algebra.py`（厳密整数多項式展開・アキュムレータ CSE）、`verify.py`（多項式再構成検証・SymPy 照合・診断レポート）、`ir.py`（`VarSpace` 型付き IR）、`optimize.py`（Brayton–McMullen CSE・別名畳み込み・TSP/2-opt・マルチターゲット TN-UV／実行モード計画）、`emit_common.py`（符号正規化 C++ 整形・テンプレート化 Stage-1・BM／TN-UV 共通部品）、`emit_cxx.py`（単一および raised+lowered ペア統合純粋エミッタ）、`sharding.py`（並列ペアシャーディング I/O）、`manifest.py`（四重項表・ディスパッチ `.inc`・`kPhmdMaxGeneratedQuartetSize`・CMake ソース一覧の単一マニフェスト）、`cli.py` |
| `codegen_common.py` | SPDX ヘッダ整形および全生成器共通のアトミックファイル書き出し `atomic_write_text()` |
| `gen_eri_kernels.py` | `phmd_codegen.cli` のコマンドライン入口 |
| `gen_chebyshev_boys_grid.py` | Boys 関数 F_m(T) の区間ごとの補間多項式表（mpmath による多倍長計算） |
| `gen_fast_yukawa_tables.py` | 湯川・Slater コア積分用の `erfcx` 表および `simd.hpp` と共有する `exp` Chebyshev 多項式表 `simd_exp_poly.inc`（mpmath による多倍長計算） |
| `rys/rys_chebyshev.cpp`, `rys/rys_quad_quadmath.hpp` | Rys 多項式の根・重みの Chebyshev 補間表（4 倍精度で計算） |
| `rys/rys_tmax.cpp` | Hermite 漸近式に切り替える T_MAX の表（`TMAX_TABLE.md`） |
| `rys/Makefile`, `rys/format_chebyshev.py`, `rys/chebyshev_table.txt` | 上 2 つのビルドと、次数表（`CHEBYSHEV_TABLE.md`）の整形 |
| `rys/M154_REGENERATION.md` | 現行の 154 区間の係数表を選んだ理由と検証の記録 |
| `fetch_basis.py` | MolSSI Basis Set Exchange（`basis_set_exchange`）から libaoint 向けの Gaussian94（`.g94`）基底ファイルを生成する補助スクリプト（`*`→`s` 正規化・ECP 元素の自動除外に対応） |
| `regenerate.py` | 上の生成器をまとめて実行する入口 |
| `requirements.txt` | Python 生成器・解説スクリプトの依存パッケージ一覧 |
| `tests/` | コード生成器（`phmd_codegen/`・`codegen_common.py`・マニフェスト整合）および `fetch_basis.py` の単体テスト |
| `doc_examples/` | (dp\|ps) 四重項の数値例を再現・照合するスクリプト：`dpps.py`（通常の MD と PH 回転 MD の比較）、`dpps_reorder_check.py`、`dpps_generator_order.py`、`rys_walkthrough.py`。numpy・scipy が必要 |

PH+MD 生成器は K. Ishimura, S. Nagase, *Theor. Chem. Acc.* **120**, 185–189 (2008)（[DOI: 10.1007/s00214-007-0295-5](https://doi.org/10.1007/s00214-007-0295-5)）の漸化式（Eq. 13, 14, 16, 17）に基づく独自実装です（詳細は [`../docs/phmd.html`](../docs/phmd.html)・[`../docs/phmd-codegen.html`](../docs/phmd-codegen.html) を参照）。
