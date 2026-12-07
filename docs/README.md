# libaoint ドキュメント

計算方法の解説です（日本語）。HTML のページは図や対話的な表を含むので、リポジトリを
手元に置いてブラウザで [`html/index.html`](html/index.html) から開いてください。

## 解説（HTML）

| ページ | 内容 |
|---|---|
| [eri_dispatch_matrix.html](html/eri_dispatch_matrix.html) | (ss\|ss) から (ii\|ii) までの各型を、どの経路（PH+MD・Rys PH-direct・Rys full-direct・Rys+HRR）で計算するか |
| [phmd_method.html](html/phmd_method.html) | PH 回転 + McMurchie–Davidson（PH+MD）法と生成カーネル |
| [dpps_example.html](html/dpps_example.html) | (dp\|ps) を回転なしの MD と PH 回転 MD で計算して比べる例 |
| [generator_reorder_example.html](html/generator_reorder_example.html) | 生成器が項をまとめて並べ替える仕組み |
| [rys_method.html](html/rys_method.html) | Rys 求積法の各経路 |
| [rys_polynomials_beginner.html](html/rys_polynomials_beginner.html) | Rys 多項式の根と重み（入門） |
| [rys_polynomials_implementation.html](html/rys_polynomials_implementation.html) | Rys 多項式の根と重み（実装：Chebyshev 補間表と Hermite 漸近式） |
| [eri_first_derivative.html](html/eri_first_derivative.html) | 一次・二次微分（shift-and-fold） |

## メモ（Markdown）

| ファイル | 内容 |
|---|---|
| [theory/cylindrical_symmetry_reduction.md](theory/cylindrical_symmetry_reduction.md) | PH 回転後の円筒対称性による独立成分の削減 |
| [clean_room/phmd_paper_notes.md](clean_room/phmd_paper_notes.md) | PH+MD 論文ノート（clean-room 手順の入力資料） |
| [PROVENANCE.md](PROVENANCE.md) | 各部分のコードの由来と参考文献 |
| [dev/derivative_eri_deadends.md](dev/derivative_eri_deadends.md) | 微分 ERI の高速化で効果がなかった方式 |
| [../benchmarks/benchmark_report.md](../benchmarks/benchmark_report.md) | libint2 2.14.1 との精度・計算時間ベンチマーク報告書 |
| [../tools/rys/M154_REGENERATION.md](../tools/rys/M154_REGENERATION.md) | Rys 係数表の 154 区間選定と精度・容量の記録（補助表：[CHEBYSHEV_TABLE.md](../tools/rys/CHEBYSHEV_TABLE.md)、[TMAX_TABLE.md](../tools/rys/TMAX_TABLE.md)） |

数値例を再現するスクリプトは [`../tools/doc_examples/`](../tools/doc_examples/)、
生成器と再生成の手順は [`../tools/README.md`](../tools/README.md) にあります。
上の解説は二電子積分（ERI）のものです。一電子積分（重なり・運動エネルギー・核引力）の計算方法は
[`../src/engine/README.md`](../src/engine/README.md) の「一電子積分」の節にまとめています。
