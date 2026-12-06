# src/engine — 積分エンジン

gtoint の内部エンジンです。4 つのシェルの Cartesian 二電子積分（Coulomb 型と、ジェミナル・
Slater・湯川・δ・r₁₂ などの一般の核）と、2 つのシェルの一電子積分（重なり・運動エネルギー・
多極子・点電荷のポテンシャル・opVop）、およびそれらの原子核座標での一次・二次微分を
計算します。libint2 の規約への変換（規格化・成分順・球面調和関数・シェルセットの並び、
二電子積分での並進不変性による 1 中心分の省略）は API 層（`src/engine.cpp`）が行い、ここのコードは
エンジン内部の規約（成分ごとに規格化した Cartesian）だけを扱います。
すべての記号は `gtoint::engine` 名前空間にあります。

## ファイル

| ファイル | 内容 |
|---|---|
| `eri_quartet.{hpp,cpp}` | 四重項ドライバ。PH+MD と Rys の振り分け、PH 座標系と回転戻し、PH+MD 四重項ドライバ `compute_quartet_phmd_d`、Rys のバックエンド選択と direct 系バックエンド（full-direct / PH-direct CYL）、原始関数対キャッシュ、shift-and-fold による一次・二次微分 |
| `md_general.{hpp,cpp}` | 一般経路：任意の二体核 g(r₁₂)（Gaussian ジェミナルとその 1/r₁₂ 倍・∇²、Slater、湯川、δ、r₁₂、erf 減衰 Coulomb）の McMurchie–Davidson 四重項（l ≤ 8）と、核ごとのコア積分 G_n(ρ, T)（湯川は境界値問題と Gauss–Legendre 求積）。最適化カーネルのない演算子と、max_am() を超えるフィッティング殻（3・2 中心）で使う。速度より一般性を優先 |
| `md_eri.hpp`, `md_eri_helpers.cpp` | シェルの型、Cartesian 成分の表、規格化定数などの補助関数 |
| `md_eri_simd.hpp`, `portable_simd.hpp` | 生成カーネルの宣言と型ごとの dispatcher、Boys 関数、SIMD 抽象化 |
| `boys_grid_cheb_data.inc` | Boys 関数の補間表（`tools/gen_chebyshev_boys_grid.py` で生成） |
| `generated/md_d_kern_ph_L0..L8.cpp`, `md_f_kern_ph_*.cpp` | PH+MD 生成カーネル（s・p・d の全型と選抜した f の型） |
| `generated/md_d_kern_ph_pairs_00..15.cpp`, `generated/phmd_pair_dispatch.inc` | raised/lowered 同時計算カーネル 60 種（対称性重複排除・16 分割） |
| `generated/phmd_rotate_back_spd.cpp` | s・p・d・f の回転戻しの生成コード |
| `rys_eri.{hpp,cpp}` | Rys 求積による ERI（Rys+HRR、低 l 用テンプレート） |
| `rys_quad.{hpp,cpp}`, `rys_cheb_coeffs.hpp`, `generated/rys_cheb_coeffs.cpp` | Rys 多項式の根と重み（N = 1..13 の Chebyshev 補間表と Hermite 漸近式） |
| `derivative_shift.{hpp,cpp}` | 微分用にずらしたシェル（l ± 1）の成分対応表と係数 |
| `md_1e.{hpp,cpp}` | 一電子積分のカーネル（McMurchie–Davidson）：重なり、運動エネルギー、Cartesian 多極子、点電荷の（erf 減衰つきの）ポテンシャル（全電荷の和／電荷ごと） |
| `one_electron.{hpp,cpp}` | 一電子積分のシェル対ドライバ：積分と、shift-and-fold による一次・二次微分（点電荷の位置での微分を含む）、opVop |
| `integral_validation.hpp` | 引数の検査 |

`generated/` のファイルと `boys_grid_cheb_data.inc` は `tools/` の生成器で作ったもので、
`python3 tools/regenerate.py` で再生成できます（[`tools/README.md`](../../tools/README.md)）。

## 設計上の要点

* **環境変数を読まない**：振り分けの経験則はすべてコンパイル時に固定している。
* **原始関数対のスクリーニング**：係数を見ない固定閾値（μ|AB|² > 30 など）は、高角運動量の
  締まった原始関数で最大 1e-10 程度の絶対誤差を生む。そこで libint2 と同じく、Engine の
  `precision` に基づく判定 |c_a c_b| exp(−μ|AB|²) < precision で対を捨てる。
  四重項全体を捨てる判定（bra 対と ket 対の推定値の和が ln precision に届かなければ結果は null）は
  API 層（`src/engine.cpp`）で libint2 の定義どおりに行う。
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

## 一電子積分

* **カーネル**（`md_1e.cpp`）：原始関数対ごとに、重なりと運動エネルギーは一次元の重なり積分
  s[i][j] = E^{ij}_0 の 2 添字漸化式から、点電荷の引力は Hermite 展開係数 E^{ij}_t と
  Hermite Coulomb 積分 R_tuv（Boys 関数からの漸化式）から求める。スクリーニングはしない。
* **点電荷は SIMD のレーンに 1 個ずつ**載せる。R_tuv の漸化式の形は電荷によらないので、
  4 個の電荷を 1 回の漸化式で処理できる。積分そのもの（微分次数 0）では R_tuv を全電荷について
  足してから基底関数と縮約するので、縮約は電荷の数によらず 1 回で済む。微分では電荷ごとの値が
  必要なので、縮約もレーンごとに行う（`compute_nuclear_attraction_many`）。
* **Boys 関数**は二電子積分と同じ補間表を使う。表の外（T ≥ 40）で使う漸近式は e^{−T} に比例する項を
  落としており、一電子積分で必要な次数（m ≤ 12）ではこの項が T ≈ 66 まで倍精度に効く
  （T = 40、m = 12 で相対 10⁻⁷）ので、40 ≤ T < 72 では e^{−T} を含む上向き漸化式を使う。
* **微分**（`one_electron.cpp`）は二電子積分と同じ shift-and-fold。ずらしたシェル（一次：係数 × √α で
  l ± 1、二次：係数 × α で l ± 2 と l）の積分を軸によらず 1 回ずつ計算し、成分対応表で fold する。
  対応表（一次と、2 回のずらしを合成した二次）は (l, 軸) だけで決まるので最初に 1 回だけ作る。
  * 重なり・運動エネルギー：並進不変性（∂/∂B = −∂/∂A）により、l の小さい方の中心だけを微分する
    （一次で 2 回、二次で 3 回のカーネル呼び出し）。
  * 点電荷の引力：シェル中心 A・B の微分は両方とも計算し、電荷 c の位置での微分は、その電荷の寄与
    V_c についての並進不変性 ∂V_c/∂C = −(∂/∂A + ∂/∂B)V_c から求める（libint2 と同じ）。
    二次微分では AA・BB・AB の各ブロックを電荷ごとに作り、AC = −(AA + AB)、CC = AA + AB + BA + BB
    とする。異なる 2 つの電荷についての二次微分は恒等的に 0 なので保持しない。
    遠方の電荷では CC が AA 等に比べて小さくなり、和で桁落ちする（絶対誤差は AA 等の 10⁻¹³ 程度のまま）。
* 出力のシェルセットの並び（`one_electron.hpp`）は、一次微分までは libint2 と同じ
  （A, B, 電荷 0, 電荷 1, … の順に各 3 成分）。二次微分は (A, B) の 21 個に電荷ごとの 24 個が続く形で、
  libint2 の上三角の並びへの対応付けは API 層が行う。

対象外：opVop の微分、RI／DF の行列演算、SP まとめ殻、Fock／密度行列との縮約（SOAD の Fock 行列は
`include/gtoint/soad_fock.h` が Engine を使って組む）。
