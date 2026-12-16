# src/engine — 積分エンジン

[English](README.md) | 日本語

libaoint の内部エンジンです。4 つのシェルの二電子積分（Coulomb 型と、ジェミナル・
Slater・湯川・δ・r₁₂ などの一般の核）と、2 つのシェルの一電子積分（重なり・運動エネルギー・
Cartesian／球面多極子・点電荷のポテンシャル・opVop）、およびそれらの原子核座標での一次・二次微分を
計算します。カーネル本体は内部規約（成分ごとに規格化した Cartesian）で計算しつつ、
回転戻し・規格化・実球面調和関数変換・prescale・並進不変性による 1 中心復元までを
エンジン層内で完結させ、呼び出し側（`src/engine.cpp`・`src/engine_params.{hpp,cpp}`・
`src/engine_bridge.{hpp,cpp}`・`src/shell_screening_cache.{hpp,cpp}`）は公開 API 変換・
スクリーニング・結果ポインタ配列の組み立てのみを担います。すべての記号は `libaoint::engine`
名前空間にあり、上位の公開ヘッダ（`include/libaoint/`）への依存はありません。

## ファイル

| ファイル | 内容 |
|---|---|
| `engine_types.hpp` | エンジン共有の軽量リーフ型（`kEngineMaxL`, `kGeneralMaxL`, `ShellAxisMode`, `QuartetConfig`, 次元補助関数） |
| `math_tables.hpp` | 共通の `constexpr` 組合せ・定数・ハッシュ・回転判定・固調和行列宣言（`kPi`, `kTwoPi52`, `ncart`, `tri_index`, `odd_double_factorial(_d)`, `standard_to_gaussian_row`, `double_bits`, `hash_mix`, `rotation_is_identity`, `cartesian_component_corrections`, `cart2pure_standard`） |
| `simd.hpp`, `generated/simd_exp_poly.inc` | 統一 4 レーン SIMD 型 `Vec4d`（x86 AVX/FMA・ARM64 NEON・スカラー自動フォールバック）、`hsum` / `hsum4` / 水平加算ヘルパ、`gen_fast_yukawa_tables.py` と単一情報源を共有する IEEE 倍精度 Chebyshev `fast_exp_scalar` / `vec4_exp` |
| `simd512.hpp` | 純粋な 8 レーン SIMD 型 `Vec8d`（AVX-512F / `2 x Vec4d` フォールバック）、`vec8_exp`、スカラー/`Vec4d`/`Vec8d` 共通算術オーバロード |
| `boys_eval.hpp`, `boys_exact_simd.hpp` | スカラー・中間域厳密漸化式（40 ≤ T < 72）・4 レーン（`boys_func_vec4` / `boys_func_exact_vec4`）・8 レーン（`boys_func_vec8` / `boys_func_exact_vec8`）SIMD Boys 関数評価および RSH 減衰 Coulomb シード構築 `eval_rsh_boys_scaled(_vec4)` |
| `engine_scratch.{hpp,cpp}` | 全エンジン層スクラッチバッファ（PH+MD TN-UV・軸変換・1 電子・opVop・2/3 中心 DF・一般二体核を含む全スロット）と原始関数対キャッシュを統合管理する `EngineScratch`、および `Workspace` 束縛スコープ `ScratchScope`（`Workspace` 破棄および `finalize()` による完全解放対応） |
| `two_body_core.{hpp,cpp}`, `generated/fast_yukawa_tables.inc` | 一般二体核型 `TwoBodyKernel` とコア積分 G_n(ρ, T)（Boys、erf、Gaussian ジェミナル、δ、r₁₂、湯川、Slater）。単一スカラー・4 レーン `Vec4d` 実装、射影 BVP（T ≤ 30）＋ Thomas 三重対角 BVP（大 T／高次） |
| `hermite.hpp` | 3D 四面体 Hermite 漸化式テーブル・スカラー/SIMD 共通 `R_tuv` 評価・原始関数対 E 展開・3 段 ket sum-factorization（`md_1e`・`df_2center`・`df_3center`・`md_general` 共有） |
| `md_eri.hpp`, `md_eri_helpers.cpp` | シェルの型（`is_unit_shell`・事前ハッシュ UID メタデータを含む）、Cartesian 成分表、成分規格化係数 `cartesian_component_corrections`、実球面調和変換行列 `cart2pure_standard` |
| `md_eri_simd.hpp` | 生成カーネルの共通型・`PhRotation::core` 経由の明示的コア積分パラメータ・`EngineScratch` 上の TN-UV 作業領域・単一／共面／ペア自動生成ディスパッチ `.inc` の取り込み |
| `ph_frame.hpp` | Pople–Hehre（PH）座標系回転（縮退方位角整列を含む）、共面判定、正準順序化、テンソル並べ替え |
| `pair_cache.{hpp,cpp}` | 事前ハッシュ `Shell` UID + 8-way AVX2 GDSF 原始関数対キャッシュ（PH+MD 用と Rys 用、共通保守的ランク推定 `conservative_pair_rank`、アリーナ満杯時の安全な世代リセット対応） |
| `axis_transform.{hpp,cpp}` | 融合 4 軸／2 軸回転戻し・規格化・Cartesian↔球面調和変換（疎射影 `project_axis_sparse_cart2pure` を含む。作業領域は `EngineScratch` で一元管理） |
| `wigner_so3.{hpp,cpp}` | Pinchon–Hoggan 実 $SO(3)$ Wigner-$D$ 回転（Direct Rys から独立した純粋な表現論レイヤ） |
| `rys_direct.{hpp,cpp}`, `rys_direct_internal.hpp` | 4 中心無微分 Direct Rys バックエンド（Global Direct / PH-CYL Direct）、遅延初期化 2D 計画キャッシュ、疎方位角 CYL→球面調和展開（最終回転は `wigner_so3` へ委譲） |
| `rys_df_3center.{hpp,cpp}` | 3 中心 DF 積分（`BraKet::xs_xx` / `xx_xs`, deriv_order = 0）向けの 2..4 単プリミティブ補助殻 Direct Rys 4 レーン SIMD バッチ評価器 |
| `rys_direct_deriv.cpp` | Direct Rys の 1 パス SIMD 一次・二次微分評価器 |
| `df_hermite_internal.hpp`, `df_hermite_common.cpp` | 2 中心・3 中心 DF 評価器が共有する単中心疎 Hermite テーブル、プリミティブ抽出、および `EngineScratch` フォールバック管理 |
| `df_2center.{hpp,cpp}` | 2 中心 DF 積分（`BraKet::xs_xs`, deriv_order = 0..2）の専用 McMurchie–Davidson Hermite 評価器 |
| `df_3center.{hpp,cpp}` | 3 中心 DF 積分（`BraKet::xs_xx` / `xx_xs`, deriv_order = 0）の専用 McMurchie–Davidson Hermite 評価器および `rys_df_3center` バッチディスパッチ |
| `md_general.{hpp,cpp}` | 一般経路：任意の二体核 g(r₁₂) の McMurchie–Davidson 四重項（l ≤ 8）および δ 核 1D 因子分解経路 |
| `eri_dispatch.{hpp,cpp}` | ERI 経路選択ヒューリスティクスと費用包絡線モデル（PH+MD vs Global Direct Rys vs PH-CYL Direct Rys、1 パス Direct Rys 微分閾値、並進不変性で省略する中心の選択 `choose_derivative_dropped_center`） |
| `eri_quartet.{hpp,cpp}`, `eri_quartet_internal.hpp` | 四重項 ERI の入口 `compute_quartet`、PH+MD 単一／raised+lowered ペアドライバ、Rys ドライバ、`phmd_tn_scratch()` 定義 |
| `eri_deriv.cpp`, `eri_hermite_ss_deriv.{hpp,cpp}` | 四重項一次・二次微分オーケストレータ（`compute_quartet_deriv{1,2}`）：並進不変性による中心省略・復元、2 中心 DF、1 パス AVX2 Hermite `(a,b\|s,s)` / `(s,s\|c,d)` 微分、1 パス Direct Rys、shift-and-fold |
| `schwarz_diag.{hpp,cpp}` | Cauchy–Schwarz 上界用の対角自己四重項（無微分・一次微分・同一殻／異殻二次微分）の厳密最大値評価器（事前構築シフト殻の再利用とキャッシュ済み `ShellAxisMode` 変換行列の二次形式縮約をエンジン層内に隠蔽） |
| `contraction_kernels.{hpp,cpp}` | 上位 `contraction` ドライバ向けの低水準 SIMD 連続内積（`dot_contiguous_simd`）、8 重対称 Fock `J`/`K` 散布・折返し対称化、および並進不変性による省略原子勾配・ヘシアン復元カーネル |
| `rys_quad.{hpp,cpp}`, `rys_cheb_coeffs.hpp`, `generated/rys_cheb_coeffs.cpp` | Rys 多項式の根と重み（N = 1..13 テンプレート特化 Chebyshev 補間表と Hermite 漸近式、`roots_weights_builtin` リンク時差し替えフック付き）および Rys プリミティブ対型 |
| `derivative_shift.{hpp,cpp}` | 微分用にずらしたシェル（$x^l$ 規格化規約）の生成と成分対応表・係数 |
| `md_1e.hpp`, `md_1e_internal.hpp`, `md_1e.cpp` | 一電子積分の 1D 因数分解カーネル（重なり・運動エネルギー・Cartesian 多極子の解析的 1 パス d0〜d2 評価）および軽量共通 1 電子ヘルパ |
| `md_1e_coulomb_internal.hpp` | 一電子クーロン系（`md_1e_nuclear`・`md_1e_opvop`・`grid_potential_1e`）専用の 8 レーン `Vec8d` 電荷バッチ Hermite $R_{tuv}$ 評価と 3 段 sum-factorization 縮約テンプレート |
| `md_1e_nuclear.cpp` | 点電荷／原子別ガウス核の（erf 減衰つき）引力ポテンシャルおよび 3 段 Hermite sum-factorization による 1 パス一次・二次微分カーネル |
| `md_1e_opvop.cpp` | 相対論的核ポテンシャル項 `opVop` の解析的 1 パス評価器（d0〜d2、同一位置電荷縮約を含む） |
| `one_electron.{hpp,cpp}` | 一電子積分のシェル対ドライバ（`compute_one_body_pair`）：重なり・運動エネルギー・Cartesian／球面多極子（Perez–Jordá–Yang）・点電荷／ガウス核・opVop（0〜2 次微分）、`ShellAxisMode` 基底変換・prescale |
| `grid_potential_1e.{hpp,cpp}` | 任意グリッド点静電ポテンシャルエンジン（`compute_grid_potential_pair`、d0〜d2、8 レーン `Vec8d` バッチ Hermite 縮約、`ShellAxisMode` 基底変換・prescale） |
| `overlap_3c.{hpp,cpp}` | 3 中心 1 電子重なり積分エンジン（`compute_overlap_3c`、d0〜d2、Obara–Saika 3 中心 1D 漸化式 + 1 パス並進不変性、`l ≤ 7/6/5`、`ShellAxisMode` 基底変換・prescale） |
| `generated/boys_grid_cheb_data.cpp` | Boys 関数の補間表（単一 TU、`tools/gen_chebyshev_boys_grid.py` で生成） |
| `generated/md_d_kern_ph_*.cpp`, `md_f_kern_ph_*.cpp`, `phmd_{single,coplanar}_dispatch.inc`, `generated_sources.cmake` | PH+MD 生成カーネル（s・p・d の全型 L ≤ 8 と f 殻 L ≤ 7、および `PQy == 0` 共面鏡映パリティ特化版）と自動生成ディスパッチ・CMake マニフェスト |
| `generated/md_d_kern_ph_pairs_*.cpp`, `md_d_kern_ph_pairs_coplanar_*.cpp`, `phmd_pair_dispatch.inc` | raised/lowered 同時計算カーネル 60 種（一般配置 + `PQy == 0` 共面特化、各 16 分割） |

`generated/` のファイルはすべて `tools/` の生成器で作ったもので、
`python3 tools/regenerate.py` で再生成できます（[`tools/README.ja.md`](../../tools/README.ja.md)）。

## 設計上の要点

* **環境変数を読まない**：振り分けの経験則はすべてコンパイル時に固定している。
* **作業メモリの一元管理**（`engine_scratch.{hpp,cpp}`）：エンジン層内に個別の `thread_local` バッファは持たず、全カーネルの作業領域と原始関数対キャッシュを `EngineScratch` のスロットに集約している。`Workspace` 経由の呼び出しでは `ScratchScope` によりその `Workspace` 専有のスクラッチへ束縛され、破棄時および `finalize()` で完全に解放される。
* **原始関数対のスクリーニング**：係数を見ない固定閾値（μ|AB|² > 30 など）は、高角運動量の
  締まった原始関数で最大 1e-10 程度の絶対誤差を生む。そこで libint2 と同じく、Engine の
  `precision` に基づく判定 |c_a c_b| exp(−μ|AB|²) < precision で対を捨てる。
  四重項全体を捨てる判定（bra 対と ket 対の推定値の和が ln precision に届かなければ結果は null）は
  API 層（`src/engine.cpp`・`src/shell_screening_cache.{hpp,cpp}`）で libint2 の定義どおりに行う。
* **単位殻**（3・2 中心積分用の指数 0 の s 関数）を扱えるよう、指数 0 の原始関数の規格化定数を 1 とする。
* **PH+MD と Rys の振り分け**（`eri_dispatch.{hpp,cpp}`）：角運動量だけでなく、スクリーニング後の実効プリミティブ対数 `(K_bra, K_ket)` と共面性に対する線形費用包絡線（回転固定費 vs プリミティブ対限界費用）で比較優位な経路を選ぶ（詳細は [`docs/phmd.html`](../../docs/phmd.html)・[`docs/cylindrical-symmetry.html`](../../docs/cylindrical-symmetry.html)・[`docs/gauss-rys.html`](../../docs/gauss-rys.html)・[`docs/eri/jk.html`](../../docs/eri/jk.html#algorithm)）。球面調和出力の高角運動量殻（f〜i）では Pinchon–Hoggan $SO(3)$ Wigner-$D$ 回転と疎方位角射影を組み合わせた PH-direct CYL も利用する。
* **微分**（`eri_deriv.cpp`・`rys_direct_deriv.cpp`）：一次・二次微分のドライバは、四重項の全中心・全軸を一度に求める。ずらした殻は軸に
  依存しないので、ずらした通常 ERI は 1 回だけ計算して x・y・z へ fold する。同一中心の二次微分では
  raised→lowered と lowered→raised の四重項を共有する。fold の成分対応表と係数は (l, 軸) だけで
  決まるので一度だけ作ってキャッシュし、ずらした殻（$x^l$ 規格化係数を変換、l ± 1）は `BasisContext` 経路では遅延事前構築済みの殻を再利用する。
* **原始関数対データのキャッシュ**（`pair_cache.{hpp,cpp}`）：libint2 型の `Engine` はシェル番号を受け取らないので、
  `shell_screening_cache` で全フィールドから一意な事前ハッシュ `Shell` UID を付与（in-place 書き換えも検知）し、
  8-way セットアソシアティブ AVX2 タグ探索と GDSF（Greedy-Dual-Size-Frequency）スラブ再利用置換を備えた
  `EngineScratch` 内の対キャッシュ（PH+MD 用と Rys 用）で高速参照する。
* **raised/lowered 同時計算カーネル**：同じ中心の raised と lowered の四重項が同じ正準順序・PH 座標系を
  共有し、`L_raised ≤ 8` の対称性重複排除済み生成カーネル（一般配置 60 種 + `PQy == 0` 共面特化 60 種）が
  あるとき、2 つを 1 パスで計算する（Boys 関数と相手側対の計算を共有）。一次微分と、二次微分の 2 回目の
  ずらし（X≠Y と同一中心）の両方で使う。カーネルは 2 つの原始関数対の並びが同一であることを要求するので、
  この場合だけスクリーニングを raised・lowered の両方の大きさの最大値で判定する。
* **並進不変性**（`eri_deriv.cpp`・`eri_dispatch.cpp`）：すべての非単位中心が要求されているとき、
  角運動量・縮約プリミティブ数・Direct Rys 拡張軸サイズ・ペアカーネル有無から見積もった機会費用が
  最大の中心を `choose_derivative_dropped_center` で自動的に省き、他の中心の和の符号反転で復元する。

## 一電子積分

* **カーネル**（`md_1e.cpp`・`md_1e_nuclear.cpp`・`md_1e_opvop.cpp`）：原始関数対ごとに、重なり・運動エネルギー・Cartesian 多極子は共通の一次元重なり漸化式
  `compute_overlap_1d`（s[i][j] = E^{ij}_0）から、点電荷の引力および `opVop` は Hermite 展開係数 E^{ij}_t と
  Hermite Coulomb 積分 R_tuv（Boys 関数からの漸化式）から求める。スクリーニングはしない。
* **点電荷は 8 レーン `Vec8d` バッチに 1 個ずつ**載せる（`md_1e_coulomb_internal.hpp`）。R_tuv の漸化式の形は電荷によらないので、
  8 個の電荷を 1 回の `Vec8d` 漸化式で処理できる。積分そのもの（微分次数 0）では R_tuv を全電荷について
  足してから基底関数と縮約するので、縮約は電荷の数によらず 1 回で済む。一次・二次微分は
  `compute_nuclear_deriv{1,2}_1pass` および `compute_opvop_1pass` が 1 回の Boys + Hermite $R$ 評価を共有しつつ解析的 1 パスで計算する。
* **Boys 関数**は二電子積分と同じ補間表を使う。表の外（T ≥ 40）で使う漸近式は e^{−T} に比例する項を
  落としており、一電子積分で必要な次数（m ≤ 12）ではこの項が T ≈ 66 まで倍精度に効く
  （T = 40、m = 12 で相対 10⁻⁷）ので、40 ≤ T < 72 では e^{−T} を含む上向き漸化式を使う。
* **ドライバ・微分**（`one_electron.cpp`）：重なり・運動エネルギー・多極子（Cartesian／球面）は `md_1e.cpp` の解析的 1 パス微分（重なり・運動エネルギーは並進不変性により l の小さい方の中心のみ微分）を呼び出し、点電荷／ガウス核引力は `md_1e_nuclear.cpp`、`opVop` は `md_1e_opvop.cpp` の解析的 1 パス微分を呼び出し、球面多極子射影（Perez–Jordá–Yang）および出力 `ShellAxisMode`・`prescale` 変換まで完結させる。
  * 点電荷の引力・`opVop`：1 パス Hermite 微分により、シェル中心と全点電荷の微分をまとめて計算する。
    異なる 2 つの電荷についての二次微分は恒等的に 0 なので保持せず、API 層で共有ゼロブロックに割り当てる。
* 出力のシェルセットの並び（`one_electron.hpp`）は、一次微分までは libint2 と同じ
  （A, B, 電荷 0, 電荷 1, … の順に各 3 成分）。二次微分は (A, B) の 21 個に電荷ごとの 24 個が続く形で、
  libint2 の上三角の並びへの対応付けは API 層が行う。

対象外：RI／DF の行列演算、一般縮約・SP まとめ殻、高水準の四重項走査スケジューリング（上位 `src/contraction.cpp` が担当し、低水準 SIMD 内積・散布のみ `contraction_kernels.{hpp,cpp}` が提供）。
