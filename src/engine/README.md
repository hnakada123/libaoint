# src/engine — 二電子積分エンジン

gtoint の内部エンジンです。4 つのシェルの Cartesian 二電子積分と、その原子核座標での
一次・二次微分を計算します。libint2 の規約への変換（規格化・成分順・球面調和関数・
並進不変性による 1 中心分の省略）は API 層（`src/engine.cpp`）が行い、ここのコードは
エンジン内部の規約（成分ごとに規格化した Cartesian）だけを扱います。
すべての記号は `gtoint::engine` 名前空間にあります。

## ファイル

| ファイル | 内容 |
|---|---|
| `eri_quartet.{hpp,cpp}` | 四重項ドライバ。PH+MD と Rys の振り分け、PH 座標系と回転戻し、PH+MD 四重項ドライバ `compute_quartet_phmd_d`、Rys のバックエンド選択と direct 系バックエンド（full-direct / PH-direct CYL）、原始関数対キャッシュ、shift-and-fold による一次・二次微分 |
| `md_eri.hpp`, `md_eri_helpers.cpp` | シェルの型、Cartesian 成分の表、規格化定数などの補助関数 |
| `md_eri_simd.hpp`, `portable_simd.hpp` | 生成カーネルの宣言と型ごとの dispatcher、Boys 関数、SIMD 抽象化 |
| `boys_grid_cheb_data.inc` | Boys 関数の補間表（`tools/gen_chebyshev_boys_grid.py` で生成） |
| `generated/md_d_kern_ph_L0..L8.cpp`, `md_f_kern_ph_*.cpp` | PH+MD 生成カーネル（s・p・d の全型と選抜した f の型） |
| `generated/md_d_kern_ph_pairs.cpp` | raised/lowered 同時計算カーネル 10 種 |
| `generated/phmd_rotate_back_spd.cpp` | s・p・d・f の回転戻しの生成コード |
| `rys_eri.{hpp,cpp}` | Rys 求積による ERI（Rys+HRR、低 l 用テンプレート） |
| `rys_quad.{hpp,cpp}`, `rys_cheb_coeffs.hpp`, `generated/rys_cheb_coeffs.cpp` | Rys 多項式の根と重み（N = 1..13 の Chebyshev 補間表と Hermite 漸近式） |
| `derivative_shift.{hpp,cpp}` | 微分用にずらしたシェル（l ± 1）の成分対応表と係数 |
| `integral_validation.hpp` | 引数の検査 |

`generated/` のファイルと `boys_grid_cheb_data.inc` は `tools/` の生成器で作ったもので、
`python3 tools/regenerate.py` で再生成できます（[`tools/README.md`](../../tools/README.md)）。

## 設計上の要点

* **環境変数を読まない**：振り分けの経験則はすべてコンパイル時に固定している。
* **原始関数対のスクリーニング**：係数を見ない固定閾値（μ|AB|² > 30 など）は、高角運動量の
  締まった原始関数で最大 1e-10 程度の絶対誤差を生む。そこで libint2 と同じく、Engine の
  `precision` に基づく判定 |c_a c_b| exp(−μ|AB|²) < precision で対を捨てる。
* **単位殻**（3・2 中心積分用の指数 0 の s 関数）を扱えるよう、指数 0 の原始関数の規格化定数を 1 とする。
* **PH+MD と Rys の振り分け**：f を含む型に PH+MD カーネルを使う L ゲートは、Engine の `max_l`
  （基底の最大 l）が 2 以下 / 3 / 4 以上でそれぞれ L ≤ 9 / 8 / 7。PH-direct Rys は `max_l` ≤ 3 のとき有効。
  型ごとの経路の一覧は [`docs/html/eri_dispatch_matrix.html`](../../docs/html/eri_dispatch_matrix.html)。
* **微分**：一次・二次微分のドライバは、四重項の全中心・全軸を一度に求める。ずらした殻は軸に
  依存しないので、ずらした通常 ERI は 1 回だけ計算して x・y・z へ fold する。同一中心の二次微分では
  raised→lowered と lowered→raised の四重項を共有する。fold の成分対応表と係数は (l, 軸) だけで
  決まるので一度だけ作ってキャッシュし、ずらした殻（係数 × √α、l ± 1）は四重項ごとに 1 回だけ作る。
* **原始関数対データのキャッシュ**：libint2 型の `Engine` はシェル番号を受け取らないので、
  スレッドごとのキャッシュを 2 つのシェルの**内容**（l・中心・指数・係数）と precision をキーにして
  持つ（PH+MD 用と Rys 用）。ヒット時は全フィールドを照合するので、同じオブジェクトのシェルを
  書き換えても古いデータは使われない。原始関数対が 4 未満の対はキャッシュせず毎回作る。
  1 キャッシュ・1 スレッドあたり 32 MiB に達したら以後は追加せずその場で作る（全消去すると大きな
  基底で作り直しを繰り返すため）。実測の使用量はベンゼン cc-pVDZ の二次微分でも 9 MiB 程度。
* **raised/lowered 同時計算カーネル**：同じ中心の raised と lowered の四重項が同じ正準順序・PH 座標系を
  共有し、生成カーネル（bra 側 (ps|ss), (ds|ss), (dp|ss), (dp|ps), (dp|pp)、ket 側 (ds|ps), (dp|ps),
  (dd|ps), (dd|ds), (dd|dp) の微分）があるとき、2 つを 1 パスで計算する（Boys 関数と ket 側の計算を共有）。
  一次微分と、二次微分の 2 回目のずらし（X≠Y と同一中心）の両方で使う。カーネルは 2 つの原始関数対の
  並びが同一であることを要求するので、この場合だけスクリーニングを raised・lowered の両方の大きさの
  最大値で判定する。
* **並進不変性**で 1 中心分を省く処理（最も l の大きい中心を省き、他の中心の和の符号反転で埋める）は
  API 層（`src/engine.cpp`）で行う。ここのドライバは `center_mask` で指定された中心だけを計算する。

対象外：一電子積分、RI／DF、SP まとめ殻、Fock／密度行列との縮約。
