# libaoint ドキュメント

`libaoint` の公式ホームページ・利用マニュアル・理論解説ページ群です（日本語・外部通信不要でオフライン閲覧可能）。
ブラウザで [`index.html`](index.html) から開いてください。

## 新規ドキュメントサイト（HTML）

| ページ | 内容 |
|---|---|
| [index.html](index.html) | **ホームページ**：全体概要、3 方式クイックスタート（`Evaluator` / `Engine` / C99）、アーキテクチャ図、機能一覧と代表ベンチマーク |
| [manual.html](manual.html) | **利用マニュアル I**：ビルド・CMake 連携（省メモリ設定含む）、基底・出力配列・微分の並び順、添字駆動 `BasisContext` / `Workspace` / `Evaluator`、`libint2` 互換 `Engine` とシム、拡張一電子エンジン |
| [manual_screening_capi.html](manual_screening_capi.html) | **利用マニュアル II**：`SchwarzBounds` と `Deriv1Screener`（`Bilinear + BOUND` / 14 配置 `Class`）による Fock・DF・並列 2e 核勾配レシピ、および ISO C99 ABI（`<libaoint/c_api.h>`） |
| [theory_eri.html](theory_eri.html) | **理論と実装 I**：ガウス積・Boys 関数、Pople–Hehre 回転（対話 3D 図）・`PQy == 0` 鏡映パリティ特化生成カーネル、Direct Rys + Pinchon–Hoggan $SO(3)$ 回転、費用包絡線ディスパッチ、一般二体核（RSH・湯川・Slater）、8-way AVX2 GDSF 対キャッシュ |
| [theory_derivatives_1e.html](theory_derivatives_1e.html) | **理論と実装 II**：Shift-and-fold 恒等式、60+60 種 raised/lowered 同時計算ペアカーネル、1 パス Direct Rys 微分、機会費用による並進不変性省略、マスク／原子群微分、一電子 MD・4 電荷 SIMD 核引力・1 パス Hermite 微分・3c1e Obara–Saika |
| [theory_schwarz.html](theory_schwarz.html) | **理論と実装 III**：二体核の Fourier 定符号条件、出力基底折り返し厳密対角自己積分 $E, D^a, D^b, G$、14 配置 `CLASS` 修正理論（式 182〜197・表 21・拡散 $s$ 関数監査例）、`Bilinear + BOUND` と `skipped_group` 累積誤差ガード |

## 詳細付録・旧 HTML アーカイブ（[`oldhtml/`](oldhtml/index.html)）

| ファイル | 内容 |
|---|---|
| [oldhtml/dpps_example.html](oldhtml/dpps_example.html) | `(dp\|ps)` を回転なし MD と PH 回転 MD の両方で最後まで手計算比較した数値例 |
| [oldhtml/generator_reorder_example.html](oldhtml/generator_reorder_example.html) | `(d_xx p_x\|p_x s)` の 8 項を生成カーネル形式（`h × ket`）へ恒等変形する全手順 |
| [oldhtml/rys_polynomials_beginner.html](oldhtml/rys_polynomials_beginner.html) | Rys 多項式の根と重み（入門・手計算と図解） |
| [oldhtml/rys_polynomials_implementation.html](oldhtml/rys_polynomials_implementation.html) | Rys 根・重みの算出理論と 154 区間 Chebyshev / Hermite 数表 |
| [oldhtml/eri_dispatch_matrix.html](oldhtml/eri_dispatch_matrix.html) | 旧版の型別ディスパッチ表アーカイブ |

## 設計・理論メモ（Markdown）

| ファイル | 内容 |
|---|---|
| [theory/cylindrical_symmetry_reduction.md](theory/cylindrical_symmetry_reduction.md) | PH 回転後の円筒対称性による独立成分の削減 |
| [clean_room/phmd_paper_notes.md](clean_room/phmd_paper_notes.md) | PH+MD 論文ノート（clean-room 手順の入力資料） |
| [PROVENANCE.md](PROVENANCE.md) | 各部分のコードの由来と参考文献 |
| [dev/derivative_eri_deadends.md](dev/derivative_eri_deadends.md) | 微分 ERI の高速化で効果がなかった方式 |
| [../benchmarks/benchmark_report.md](../benchmarks/benchmark_report.md) | libint2 2.14.1 / qcint 6.2.0 との精度・計算時間ベンチマーク報告書（HTML 版：[対 libint2](../benchmarks/benchmark_report.html)、[対 qcint](../benchmarks/benchmark_report_qcint.html)） |
| [../tools/rys/M154_REGENERATION.md](../tools/rys/M154_REGENERATION.md) | Rys 係数表の 154 区間選定と精度・容量の記録（補助表：[CHEBYSHEV_TABLE.md](../tools/rys/CHEBYSHEV_TABLE.md)、[TMAX_TABLE.md](../tools/rys/TMAX_TABLE.md)） |
