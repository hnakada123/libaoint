# src/engine — KAGAMI から抜き出した二電子積分エンジン

このディレクトリのコードは、開発を終了した量子化学プログラム KAGAMI（Apache-2.0）の
二電子積分計算部分を抜き出したものです。以下の「元ファイル」は KAGAMI のソースツリー内のパスです。
すべての記号は `gtoint::engine` 名前空間に移してあります（KAGAMI では `rhf`, `rhf::rys`,
`rhf::scf::detail`, `md_eri`, グローバル名前空間）。

## 出典ファイル

| gtoint | KAGAMI の元ファイル | 変更 |
|---|---|---|
| `md_eri.hpp`, `md_eri_helpers.cpp` | `include/rhf/md_eri.hpp`, `src/integrals/md/md_eri_helpers.cpp` | 名前空間のみ |
| `md_eri_simd.hpp`, `portable_simd.hpp`, `boys_grid_cheb_data.inc` | `include/rhf/detail/` の同名ファイル | 名前空間。対ペア／SP 用カーネル宣言と dispatcher を削除（それらの生成ソースは含めていない） |
| `generated/md_d_kern_ph_L0..L8.cpp`, `md_f_kern_ph_*.cpp`, `md_f_kern_ph_3122.cpp`, `md_f_kern_ph_3222_split_*.cpp`, `phmd_rotate_back_spd.cpp` | `src/integrals/md/generated/` | 名前空間のみ（生成コードは無改変） |
| `generated/md_d_kern_ph_pairs.cpp`（raised/lowered 同時計算カーネル 10 種） | `src/integrals/md/generated/md_d_kern_ph_pairs.cpp` | 名前空間のみ。宣言・`phmd_has_pair_kernel_bra/ket`・`dispatch_kernel_d_ph_pair_bra/ket` は `md_eri_simd.hpp` に戻した |
| `rys_eri.{hpp,cpp}`, `rys_quad.{hpp,cpp}`, `rys_cheb_coeffs.hpp`, `generated/rys_cheb_coeffs.cpp` | `include/rhf/detail/`, `src/integrals/rys/` | 名前空間のみ |
| `derivative_shift.{hpp,cpp}` | `include/rhf/detail/derivative_shift.hpp`, `src/integrals/derivative_shift.cpp` | 名前空間のみ |
| `integral_validation.hpp` | `src/integrals/integral_validation.cpp` | `InputData` 非依存の 2 関数だけ |
| `eri_quartet.{hpp,cpp}` | 下表 | 下記参照 |

`eri_quartet.cpp` の内訳：

| 部分 | KAGAMI の元 |
|---|---|
| PH 座標系（`compute_ph_rotation`）、殻回転行列、回転戻し（`apply_ph_rotation_back`）、成分規格化補正 | `src/scf/scf_fock_build.cpp` |
| PH+MD 四重項ドライバ `compute_quartet_phmd_d` | 同上（出力先を呼び出し側バッファに、SCF 用キャッシュと球面変換を削除） |
| Rys バックエンド選択（`use_full_direct_rys`, `select_ph_direct_rys_backend`）と direct 系バックエンド（full-direct / PH-direct full / PH-direct CYL）とその SIMD 累積カーネル、HRR ラッパ | `src/scf/scf_fock_build.cpp`（デバッグ用タイマ・自己検査を削除） |
| Rys 原始対プール | `src/scf/scf_shell_pair_cache.cpp` |
| 四重項ディスパッチ（`compute_quartet`, `compute_quartet_rys`, `contract_rys_cart_from_quartet`） | `src/scf/scf_eri_compute.cpp` |
| f 殻 PH+MD ゲート | `src/scf/scf_phmd_dispatch.cpp` |
| raised/lowered の一括評価（`compute_phmd_raised_lowered`） | `src/scf/scf_eri_derivative_quartets.cpp` の `try_accumulate_shifted_derivative_results_all_axes_pair` |
| shift-and-fold による一次微分（`accumulate_folded_shifted_components` の全軸版） | `src/scf/scf_eri_derivative_context.cpp` の `compute_cartesian_eri_quartet_derivatives_all_axes_into` |
| shift-and-fold による二次微分（`accumulate_second_derivative_term`、ずらした四重項の共有） | `src/integrals/eri/eri_second_derivatives.cpp` |

## gtoint での変更点

* **環境変数のつまみ**（`RHF_*`）はすべて KAGAMI の既定値に固定した。
* **原始関数対のスクリーニング**：KAGAMI は係数に関係なく μ|AB|² > 30 の対を捨てる。
  これは高角運動量の締まった原始関数で最大 1e-10 程度の絶対誤差を生むので、libint2 と同じく
  Engine の `precision` に基づく判定 |c_a c_b| exp(−μ|AB|²) < precision に置き換えた。
* **単位殻**（3・2 中心積分用の指数 0 の s 関数）を扱えるよう、指数 0 の原始関数の規格化定数を 1 とした。
* f 殻 PH+MD の基底サイズゲート（nbf ≤ 1024, nshell ≤ 256）は Fock 構築のキャッシュ挙動の
  ためのものなので、単一四重項評価では適用しない（L ゲートは KAGAMI と同じ）。
* PH-direct Rys は KAGAMI の SCF と同じく、基底の最大 l ≤ 3（Engine の `max_l` ≤ 3）のとき有効。
* 一次・二次微分は、KAGAMI では中心・軸ごとに呼ぶ API だったものを、四重項の全中心・全軸を
  一度に求める形にまとめた（ずらした殻は軸に依存しないので、ずらした通常 ERI は 1 回だけ計算し
  x・y・z へ fold する。同一中心の二次微分では raised→lowered と lowered→raised の四重項を共有）。
  fold の成分対応表・係数は (l, 軸) だけで決まるので一度だけ作ってキャッシュし、ずらした殻
  （係数 × √α、l ± 1）は四重項ごとに 1 回だけ作る。
* **原始関数対データのキャッシュ**：KAGAMI は SCF では `PhmdPrimPoolCache`、微分では
  `DerivativePhmdPairCache` にシェル番号をキーとして原始関数対データを保持する。libint2 型の
  `Engine` はシェル番号を受け取らないので、gtoint はスレッドごとのキャッシュを 2 つのシェルの
  **内容**（l・中心・指数・係数）と precision をキーにして持つ（PH+MD 用と Rys 用）。ヒット時は
  全フィールドを照合するので、同じオブジェクトのシェルを書き換えても古いデータは使われない。
  原始関数対が 4 未満の対はキャッシュせず毎回作る。1 キャッシュ・1 スレッドあたり 32 MiB に達したら
  以後は追加せずその場で作る（全消去すると大きな基底で作り直しを繰り返すため）。実測の使用量は
  ベンゼン cc-pVDZ の二次微分でも 9 MiB 程度。
* **raised/lowered 同時計算カーネル**：同じ中心の raised と lowered の四重項が同じ正準順序・PH 座標系を
  共有し、生成カーネル（bra 側 (ps|ss), (ds|ss), (dp|ss), (dp|ps), (dp|pp)、ket 側 (ds|ps), (dp|ps),
  (dd|ps), (dd|ds), (dd|dp) の微分）があるとき、2 つを 1 パスで計算する（Boys 関数と ket 側の計算を共有）。
  一次微分と、二次微分の 2 回目のずらし（X≠Y と同一中心）の両方で使う。カーネルは 2 つの原始関数対の
  並びが同一であることを要求するので、この場合だけスクリーニングを raised・lowered の両方の大きさの
  最大値で判定する（KAGAMI は係数に依らない固定閾値なので自動的に同一だった）。
* 並進不変性で 1 中心分を省く処理（最も l の大きい中心を省き、他の中心の和の符号反転で埋める）は
  gtoint の API 層（`src/engine.cpp`）で行う。ここのドライバは `center_mask` で指定された中心だけを計算する。

含めていないもの：Fock／密度縮約と融合した経路、SP まとめ殻専用カーネル、生成された直接微分
カーネル（KAGAMI でも既定では無効）、libcint／libint2 アダプター、RI／DF、一電子積分。
