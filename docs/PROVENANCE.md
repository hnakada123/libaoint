# libaoint のコードの由来

このページは、libaoint の各部分がどの資料に基づいて書かれたかをまとめます。
積分エンジン（`src/engine/`）のファイル構成は [`src/engine/README.md`](../src/engine/README.md)、
生成器（`tools/`）は [`tools/README.md`](../tools/README.md) を参照してください。

## PH+MD カーネル（clean-room 実装）

Pople–Hehre 回転と McMurchie–Davidson 法を組み合わせた PH+MD 法は、次の論文の方法です。

> K. Ishimura, S. Nagase, "A new algorithm of two-electron repulsion integral calculations:
> a combination of Pople–Hehre and McMurchie–Davidson methods",
> *Theor. Chem. Acc.* **120**, 185–189 (2008). DOI: 10.1007/s00214-007-0295-5

この論文の著者による実装は公開されていますが、libaoint の PH+MD カーネルとその生成器は、
**論文だけを入力とする clean-room 手順**で書かれています。開発記録によると手順は次のとおりです。

1. 論文の数式と概念だけを自然言語で書き起こしたノートを作成した。ノートは既存実装の
   ソースコード、変数名、関数名、配列構造に一切触れない
   （[`clean_room/phmd_paper_notes.md`](clean_room/phmd_paper_notes.md)）。
2. 生成器 [`tools/phmd_codegen/`](../tools/phmd_codegen/cli.py)（CLI 入口：[`tools/gen_eri_kernels.py`](../tools/gen_eri_kernels.py)）の整備は、論文 PDF・
   このノート・既存の clean-room 生成器だけを入力として行った。既存実装のソースコード、
   それを解説・移植した資料、他の量子化学プログラムのソースは参照禁止とし、
   開発環境のアクセス制限でも読めないようにした。
3. 生成されたカーネルの正しさは、別の方法による計算値との比較で確かめた。

公開に向けて生成器と生成ファイルを改めて点検し、既存実装の内部構造に依拠していた
未使用のコード（シェルの並べ替え用の補助関数）を削除しました。
円筒対称性による独立成分の削減（[`theory/cylindrical_symmetry_reduction.md`](theory/cylindrical_symmetry_reduction.md)）と
`PQy == 0` 鏡映パリティによる成分削減は PH 回転後の座標系の対称性から独自に導いたものであり、
実球面調和関数空間での直接 $SO(3)$ 逆回転は次の文献の $J_y$ 固有分解法に基づきます。

- D. Pinchon, P. E. Hoggan, *J. Phys. A: Math. Theor.* **40**, 1597–1610 (2007). DOI: 10.1088/1751-8113/40/7/011

生成カーネル（`src/engine/generated/`）はすべて `tools/regenerate.py` で再生成でき、
同梱のファイルと一致することを確認しています（`python3 tools/regenerate.py --check`）。

## Rys 求積

Rys 求積による ERI と、Rys 多項式の根・重みは次の文献の方法に基づきます。
根・重みの Chebyshev 補間表は、4 倍精度で計算する同梱の生成器
（[`tools/rys/rys_chebyshev.cpp`](../tools/rys/rys_chebyshev.cpp)）で作成しています。

- M. Dupuis, J. Rys, H. F. King, *J. Chem. Phys.* **65**, 111–116 (1976). DOI: 10.1063/1.432807
- J. Rys, M. Dupuis, H. F. King, *J. Comput. Chem.* **4**, 154–157 (1983). DOI: 10.1002/jcc.540040206
- H. F. King, M. Dupuis, *J. Comput. Phys.* **21**, 144–165 (1976). DOI: 10.1016/0021-9991(76)90008-5
- M. Head-Gordon, J. A. Pople, *J. Chem. Phys.* **89**, 5777–5786 (1988). DOI: 10.1063/1.455553（水平漸化式）
- R. Lindh, U. Ryu, B. Liu, *J. Chem. Phys.* **95**, 5889–5897 (1991). DOI: 10.1063/1.461610

## 一電子積分（McMurchie–Davidson）

重なり・運動エネルギー・点電荷による引力（核引力）の積分（`src/engine/md_1e.cpp`）は、
McMurchie–Davidson 法の標準的な式による実装です。Gaussian の積を Hermite Gaussian で展開する
係数 E^{ij}_t の漸化式、Hermite Coulomb 積分 R_tuv の漸化式、運動エネルギー演算子を右側の関数の
二階微分として表す式は、次の文献にあるとおりです。重なりと運動エネルギーで使う一次元の
重なり積分の 2 添字漸化式は、E^{ij}_t の漸化式から t ≥ 1 の係数を消去して得られます
（Obara–Saika の漸化式と同じ形）。

- L. E. McMurchie, E. R. Davidson, *J. Comput. Phys.* **26**, 218–231 (1978). DOI: 10.1016/0021-9991(78)90092-X
- S. Obara, A. Saika, *J. Chem. Phys.* **84**, 3963–3974 (1986). DOI: 10.1063/1.450106
- T. Helgaker, P. Jørgensen, J. Olsen, *Molecular Electronic-Structure Theory*, Wiley (2000), 第 9 章

微分は二電子積分と同じ shift-and-fold（下記）で、点電荷の位置での微分は並進不変性から求めます。
正しさは、独立に実装した 4 倍精度の参照値（`tests/reference_1e.hpp`：運動エネルギーは
対称形 ½⟨∇a|∇b⟩、電荷位置での微分は並進不変性を使わず R_tuv の添字を上げる式）、
有限差分、および libint2 との比較で確かめています。

## Boys 関数・湯川コア積分表

PH+MD カーネルと一電子積分が使う Boys 関数の補間表、および湯川・Slater コア積分の `erfcx` / `exp` Chebyshev 多項式表は、同梱の生成器
（[`tools/gen_chebyshev_boys_grid.py`](../tools/gen_chebyshev_boys_grid.py)、[`tools/gen_fast_yukawa_tables.py`](../tools/gen_fast_yukawa_tables.py)、いずれも mpmath による多倍長計算）で作成しています。

## 微分（shift-and-fold）

Gaussian の中心微分が角運動量を一つ上げた関数と下げた関数の組み合わせになる
（∂g/∂A = 2α g(l+1) − l g(l−1)）という標準的な関係に基づきます。二電子積分・一電子積分の
どちらの微分もこの関係で求めています。

## libint2 互換インターフェース

公開 API（`include/libaoint/`）と出力の規約は libint2（LGPL-3.0）に合わせていますが、
libint2 のソースコードは含みません。公開されている振る舞いから独自に実装し、libint2 は
テスト（`tests/test_vs_libint2.cpp`）での比較にだけ任意で使います。実球面調和関数の係数は、
立体調和関数の多項式から独自に構成しています（`src/solid_harmonics.cpp`）。
