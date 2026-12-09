# libaoint ドキュメント

`libaoint` のアルゴリズム解説・手計算例・設計メモの一覧です（日本語・外部通信不要でオフライン閲覧可能）。
HTML 解説ページはブラウザで [`oldhtml/index.html`](oldhtml/index.html) から開いてください。

## アルゴリズム解説・数値例（HTML: [`oldhtml/`](oldhtml/index.html)）

| ファイル | 内容 |
|---|---|
| [oldhtml/index.html](oldhtml/index.html) | HTML 解説ページの目次 |
| [oldhtml/phmd_method.html](oldhtml/phmd_method.html) | Pople–Hehre 回転 + McMurchie–Davidson 法と生成カーネルの解説 |
| [oldhtml/rys_method.html](oldhtml/rys_method.html) | Direct Rys 求積法の各計算経路の解説 |
| [oldhtml/eri_first_derivative.html](oldhtml/eri_first_derivative.html) | 一次・二次微分（shift-and-fold）の解説 |
| [oldhtml/eri_dispatch_matrix.html](oldhtml/eri_dispatch_matrix.html) | 四重項の型別ディスパッチ表アーカイブ |
| [oldhtml/dpps_example.html](oldhtml/dpps_example.html) | `(dp\|ps)` を回転なし MD と PH 回転 MD の両方で最後まで手計算比較した数値例 |
| [oldhtml/generator_reorder_example.html](oldhtml/generator_reorder_example.html) | `(d_xx p_x\|p_x s)` の 8 項を生成カーネル形式（`h × ket`）へ恒等変形する全手順 |
| [oldhtml/rys_polynomials_beginner.html](oldhtml/rys_polynomials_beginner.html) | Rys 多項式の根と重み（入門・手計算と図解） |
| [oldhtml/rys_polynomials_implementation.html](oldhtml/rys_polynomials_implementation.html) | Rys 根・重みの算出理論と 154 区間 Chebyshev / Hermite 数表 |

## 設計・理論メモ（Markdown）

| ファイル | 内容 |
|---|---|
| [theory/cylindrical_symmetry_reduction.md](theory/cylindrical_symmetry_reduction.md) | PH 回転後の円筒対称性による独立成分の削減 |
| [clean_room/phmd_paper_notes.md](clean_room/phmd_paper_notes.md) | PH+MD 論文ノート（clean-room 手順の入力資料） |
| [PROVENANCE.md](PROVENANCE.md) | 各部分のコードの由来と参考文献 |
| [dev/derivative_eri_deadends.md](dev/derivative_eri_deadends.md) | 微分 ERI の高速化で効果がなかった方式 |
| [../benchmarks/benchmark_report.md](../benchmarks/benchmark_report.md) | libint2 2.14.1 / qcint 6.2.0 との精度・計算時間ベンチマーク報告書（HTML 版：[対 libint2](../benchmarks/benchmark_report.html)、[対 qcint](../benchmarks/benchmark_report_qcint.html)、[Schwarz 3 ライブラリ比較](../benchmarks/benchmark_report_schwarz.html)） |
| [../tools/rys/M154_REGENERATION.md](../tools/rys/M154_REGENERATION.md) | Rys 係数表の 154 区間選定と精度・容量の記録（補助表：[CHEBYSHEV_TABLE.md](../tools/rys/CHEBYSHEV_TABLE.md)、[TMAX_TABLE.md](../tools/rys/TMAX_TABLE.md)） |
