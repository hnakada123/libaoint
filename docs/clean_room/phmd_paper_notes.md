# PH+MD 論文ノート (Ishimura & Nagase 2008) — clean-room 版

> libaoint での位置づけ：libaoint の PH+MD カーネル生成器
> （[`tools/gen_eri_kernels.py`](../../tools/gen_eri_kernels.py)）は、論文と本ノートだけを
> 入力とする clean-room 手順で整備されました。本ノートはその入力資料そのものであり、
> 記録として内容を変えずに収録しています（変更は、論文 PDF の個人の保存場所の行の削除と、
> 元のプロジェクトを指す語句 2 か所の一般化のみ）。手順の概要は [`../PROVENANCE.md`](../PROVENANCE.md) を参照。

## このドキュメントの位置づけ

本ノートは Ishimura & Nagase (2008) 論文の内容のみを扱い、
**特定の既存実装 (Fortran 参照実装、それを移植した C++ コード等) の
ソースコード、変数名、関数名、配列構造には一切言及しない**。

clean-room 実装 (= 既存実装を参照せずに論文だけから新規実装する場合)
の参考資料として利用できる。論文 PDF (Springer 著作権) と本ノート
(数式・概念の自然言語記述) のみを入力として、独自に C++ コードを
書き起こすことが想定される。

> K. Ishimura, S. Nagase,
> "A new algorithm of two-electron repulsion integral calculations:
> a combination of Pople–Hehre and McMurchie–Davidson methods"
> *Theor Chem Account* (2008) **120**:185–189
> DOI: 10.1007/s00214-007-0295-5

## 1. アルゴリズムの骨格 (論文 Section 2)

### 1.1 Pople-Hehre (PH) 軸回転

各 ERI `(ab|cd) = ∫∫ φ_a(r1)φ_b(r1) (1/r12) φ_c(r2)φ_d(r2) dr1dr2` の
4 中心 (A, B, C, D) に対し、計算前に直交座標を以下のように回転する
(論文 Fig. 1):

- **新 z 軸** = `AB` ベクトル方向
- **新 y 軸** = `AB` × `CD` の方向 (AB と CD に直交)
- **新 x 軸** = 残りの直交方向

primitive Gaussian の積で定義される **bra 中心 P** と **ket 中心 Q**
を:

```
P = (α_A A + α_B B) / α_P,    α_P = α_A + α_B
Q = (α_C C + α_D D) / α_Q,    α_Q = α_C + α_D
```

とすると、PH 回転後に **以下の成分がゼロまたは定数** になる:

| 量 | 値 | 影響 |
| --- | --- | --- |
| `PA_x, PA_y, PB_x, PB_y` | **0** | bra 側の x, y 漸化式が大幅に簡略化 |
| `PQ_y` | **0** | y-axis 上の `(Q_y - P_y)` 項が消える |
| `PQ_x` | const (any P, Q) | x-axis 上の項が定数になる |
| `QC_y, QD_y` | **0** | ket 側の y 漸化式が簡略化 |
| `QC_x, QD_x` | const | ket 側 x 項が定数 |

これが **PH+MD の x 係数 (K^4 項) が圧倒的に小さい理由** (Tables 1-3)。

## 2. 漸化式 (論文 Eqs. 13-22)

### 2.1 bra 側漸化式 (Eq. 13)

```
[(a + 1_i) b | p] = p_i · [a b (p - 1_i) |]
                  + (P_i - A_i) · [a b p |]
                  + (2 α_P)^(-1) · [a b (p + 1_i) |]
```

ここで `i ∈ {x, y, z}` は Cartesian 方向、`1_i` は方向 i の単位ベクトル。

PH 回転後:
- `i = x` または `y` のとき: `(P_i - A_i) = 0` で **2 項目が消える**
- `i = z` のとき: `(P_z - A_z)` のみ残る
- 結果: bra 側の z 方向漸化式だけが 3 項、x/y 方向は 2 項

### 2.2 ket 側漸化式 (Eq. 14)

```
| (c + 1_i) d ] = q_i · |c d (q - 1_i)] + (Q_i - C_i) · |c d q]
                + (2 α_Q)^(-1) · |c d (q + 1_i)]
```

PH 回転後:
- `y` 方向: `(Q_y - C_y) = 0` で 2 項目が消える
- `x, z` 方向: 3 項全部残る (定数であっても乗算は必要)

### 2.3 Hermite 漸化式 (Eq. 16)

```
[r]^(m) = (Q_i - P_i) · [r - 1_i]^(m+1) - (r_i - 1) · [r - 2_i]^(m+1)
```

PH 後 `(Q_y - P_y) = 0` なので **y 方向では 1 項目が消える**。
これにより、Hermite cascade で y 添字に関する依存性が極小になる。

### 2.4 ベース積分 (Eq. 17)

```
[0]^(m) = D_a D_b D_c D_d · L_P L_Q · 2^(m+1/2) π^(5/2)
        · α_P^(m-1) α_Q^(m-1) / (α_P + α_Q)^(m+1/2) · F_m(T)

T = α_P α_Q / (α_P + α_Q) · |PQ|^2
```

ここで:
- `D_a, D_b, D_c, D_d` = primitive Gaussian の contraction 係数
- `L_P, L_Q` = Eq. 6, 10 で定義される primitive pair の overlap factor
  - `L_P = exp(-α_A α_B (A-B)^2 / α_P)`
  - `L_Q = exp(-α_C α_D (C-D)^2 / α_Q)`
- `F_m(T)` = Boys 関数

実装上の注意: `(2 ρ)^m · F_m(T)` (ρ = α_P α_Q / (α_P + α_Q))
の形を主軸とすれば、各 m について `ρ` の累乗を一度ずつ掛ければ
`m=0..M_max` を生成できる。

### 2.5 Boys 関数 `F_m(T)` (論文 Eqs. 18, 20-22)

定義 (Eq. 18):
```
F_m(T) = ∫_0^1 t^(2m) e^(-T t^2) dt
```

実装手段:
- **小 T (≤ 閾値、例えば 30-40)**: Taylor または Chebyshev 多項式
  補間。論文では `F_max` のみを補間し、漸化式 (Eq. 20)
  ```
  F_m(T) = (2T · F_{m+1}(T) + e^(-T)) / (2m + 1)
  ```
  で下方 (m+1 → m) に降りる。
- **大 T (> 閾値)**: 漸近形 (Eq. 21, 22)
  ```
  F_0(T) = √(π / 4T)
  F_{m+1}(T) = (2m + 1) · F_m(T) / (2T)
  ```
  で上方 (0 → M_max) に上る。

clean-room 実装者は Chebyshev グリッド点数 / 多項式次数 / 閾値を独自
選択してよい。論文は具体的数値 (40 点 × 10 次など) を**指定しない**。

## 3. 全体アルゴリズム (論文 Fig. 2 = pseudocode)

```
rotate Cartesian axes (PH rotation)
do c shells                         ← OUTER (ket pair)
  do d shells                       ← (degenerate in pair-loop notation)
    do a shells                     ← INNER (bra pair)
      do b shells                   ← (degenerate)
        calculate F_m(T)
        calculate and accumulate
            [0]^(m) and related     ← inner accumulator (per outer iter)
      enddo b
    enddo a
    calculate and accumulate
        (r)^(m) and related         ← outer accumulator
  enddo d
enddo c
calculate (ab|cd)                   ← final ERI assembly
rotate (ab|cd) to original axes     ← inverse PH rotation
```

### 3.1 ループ構造の本質

- **外側ループ**: ket pair (c, d 軌道の primitive pair 全 K_C × K_D
  通り)
- **内側ループ**: bra pair (a, b 軌道の primitive pair 全 K_A × K_B
  通り)
- **内側ループ内**: 各 (primitive 4 つ組) で Boys 関数 `F_m(T)` を
  評価し、bra 側 Hermite 多項式の vertex `[0]^(m)` を計算、
  bra-side accumulator (a, b shell 関連量) を更新
- **外側ループ末尾**: bra-side accumulator を ket-side recurrence
  vertex `[r]^(m)` (Eq. 16) に接続して ket-side accumulator を更新
- **全ループ後**: 累積された量から最終的な ERI `(ab|cd)` を Eq. 13/14
  の vertex 評価で組み立て、PH 回転を逆向きに適用して原座標へ戻す

### 3.2 (ps|ss) 例 (論文本文)

論文 §2 末尾の `(ps|ss)` 生成例:

内側ループで `[0]^(0)` と `[0]^(1)` を各 primitive pair で計算し、
`(2α_P)^(-1)·[0]^(1)` および `(P_z - A_z)·[0]^(1)` を bra-side
accumulator に加える。外側ループ末尾で 3 つの量
```
[0]^(m), (2α_P)^(-1)·[0]^(m), (P_z - A_z)·[0]^(0)
```
が得られる。これらに Eq. 23-25 を適用して `(ps|ss)` を得る:
```
(p_x s|ss) = (2α_P)^(-1) · (x)
(p_y s|ss) = (2α_P)^(-1) · (y)
(p_z s|ss) = (P_z - A_z) · (0) + (2α_P)^(-1) · (z)
```

最後に `(ps|ss)` を原座標に逆回転して終了。

## 4. 軸別漸化式の零成分パターン (実装上の最重要知見)

PH 回転後、bra 側で `PA_x = PA_y = PB_x = PB_y = 0` となるため、
**実際に評価される漸化式項は次のように激減する**:

### bra side 漸化式項 (Eq. 13)

| dir | 項数 | 非零項 |
| --- | --- | --- |
| z   | 3 | `p_i · [..]`, `(P_z - A_z) · [..]`, `(2α_P)^-1 · [..]` |
| x   | 2 | `p_i · [..]`, `(2α_P)^-1 · [..]` |
| y   | 2 | `p_i · [..]`, `(2α_P)^-1 · [..]` |

### ket side 漸化式項 (Eq. 14)

| dir | 項数 | 非零項 |
| --- | --- | --- |
| z   | 3 | full 3 項 |
| x   | 3 | `q_i + (Q_x - C_x) · const + (2α_Q)^-1` |
| y   | 2 | `(Q_y - C_y) = 0` で 2 項目消去 |

### bra-ket coupling (Hermite 漸化式 Eq. 16)

| dir | 項数 | 非零項 |
| --- | --- | --- |
| x   | 2 | `(Q_x - P_x) · [r-1_x]^(m+1) - (r_x - 1) · [r-2_x]^(m+1)` |
| y   | 1 | `(Q_y - P_y) = 0` で 1 項目消去 → `-(r_y - 1) · [r-2_y]^(m+1)` のみ |
| z   | 2 | full 2 項 |

### 帰結 (clean-room 実装のヒント)

PH 回転の対称性から:
- **`(Q_y - P_y) = 0`** のため、d-shell の Cartesian 6 成分のうち
  `y` の **奇数次のみを含む成分は対称性で消える**。
  実装上、d-shell on ket 側の中間結果は 6 成分すべてではなく
  PH 対称性で生き残る独立成分のみを保持すれば良い。
- **`(Q_y - P_y)` は常に 0** なので、これを 1 次乗算因子として含む
  項は計算する必要がない。**ただし `(Q_y - P_y)^2` のような偶数次
  独立成分は非零の場合があり得る** (cross 項の 2 乗等)。実装者は
  PQ ベクトルの y 成分が消える性質を活用して、不要な乗算項を
  ループ展開時に除去できる。
- 実装者は ket-side 中間配列の次元を、各 angular momentum direction
  での生き残り独立成分数に合わせて設計すると、メモリと FLOP の両方を
  削減できる。

## 5. ベンチマーク結果 (論文 Tables 1-4)

### Table 1: (sp, sp | sp, sp) FLOP 係数 (FLOPs = x·K^4 + y·K^2 + z)

| Algorithm | x (K^4) | y (K^2) | z (const) |
| --- | --- | --- | --- |
| **PH + MD** | **180** | 1100 | 5330 |
| PH alone (1978) | 220 | 2300 | 4000 |
| MD alone (1978) | 1500 | 1700 | 0 |
| Dupuis-Rys-King (1976) | 1056 | 30 | 800 |
| Head-Gordon and Pople (1988) | 1400 | 30 | 800 |
| Gill et al. (1990) | 450 | 1300 | 1700 |
| Lindh et al. (1991) | 753 | 30 | 800 |
| ACE-RR (Kobayashi-Nakai 2004) | 155 | 774 | 4548 |

### Table 2: (dd | dd) FLOP 係数

| Algorithm | x (K^4) | y (K^2) | z (const) |
| --- | --- | --- | --- |
| **PH + MD** | **850** | 11860 | 173500 |
| MD alone | 27300 | 24000 | 0 |
| Dupuis-Rys-King | 30900 | 220 | 0 |
| Head-Gordon-Pople | 14600 | 30 | 11300 |
| Gill et al. | 2450 | 25800 | 28900 |
| Lindh et al. | 10255 | 30 | 11300 |
| ACE-b3k3 (Ishida 1998) | 327 | 2281 | 163000 |

→ K (contraction degree) が大きくなると x 項 (K^4) が支配的。
PH+MD は (dd|dd) で MD 単独の **1/32** の x 係数。
ACE-b3k3 はさらに小さい x 係数だが z 係数が PH+MD と同程度。

### Table 3: (sp, sp | sp, sp) FLOP 実数 (K=1, 2, 3, 6)

| Algorithm | K=1 | K=2 | K=3 | K=6 |
| --- | --- | --- | --- | --- |
| **PH + MD** | **6,610** | **12,610** | **29,810** | **278,210** |
| PH alone | 6,520 | 16,720 | 42,520 | 371,920 |
| MD alone | 3,200 | 30,800 | 136,800 | 2,005,200 |
| ACE-RR | 5,477 | 10,124 | 24,069 | 233,292 |

K=1 (uncontracted) では MD 単独が最速だが、K≥2 で PH+MD が勝る。

### Table 4: 実行時間 (Pentium 4 3.0GHz, 2008)

| Molecule / Basis | PH+MD | PH alone | PH-Rys |
| --- | --- | --- | --- |
| Taxol / STO-3G | 69.9 s | 85.7 s | — |
| Taxol / 6-31G | 379.4 s | 475.4 s | — |
| Taxol / 6-31G(d) | 1361.8 s | — | 2015.2 s (**32% slower**) |
| Luciferin / 6-31G | 8.6 s | 9.6 s | — |
| Luciferin / 6-31G(d) | 39.3 s | — | 62.2 s (**37% slower**) |
| Luciferin / aug-cc-pVDZ | 1154.5 s | — | 2014.9 s (**43% slower**) |

→ d-shell heavy basis での **PH+MD の優位性が明確**。

## 6. clean-room 実装上の一般的指針

### 6.1 入力 / 出力インターフェース

論文 Fig. 2 の擬似コードと Eq. 17 から、各 ERI 計算は以下を必要とする:

**入力**:
- bra primitive pair 群: 各 pair について `(α_a, D_a, A, α_b, D_b, B,
  α_P = α_a + α_b, P = (α_a A + α_b B)/α_P, L_P)`
- ket primitive pair 群: 同様に C, D, α_Q, Q, L_Q
- shell の角運動量 `(l_a, l_b | l_c, l_d)`

**出力**:
- 全 Cartesian (または spherical) 成分の `(ab|cd)` 行列

### 6.2 PH 回転の実装

1. 4 中心 A, B, C, D を入力として受け取る
2. 新 z 軸 = `(B - A) / |B - A|` を計算
3. 新 y 軸 = `((D - C) × (B - A))` を正規化
4. 新 x 軸 = 新 y × 新 z
5. 回転行列 R = [新 x | 新 y | 新 z] を構築
6. 全 4 中心、および P, Q を R で変換
7. 計算終了後、R^T で逆回転して原座標へ戻す

実装者は退化ケース (AB と CD が平行 / AB が原点 / 等) を独自に
扱う必要がある。論文の本文と Fig. 1 にヒントがある (sin φ ≃ 0
のときの x 軸選択)。

### 6.3 中間配列の設計

論文 Fig. 2 の "calculate and accumulate `[0]^(m)` and the related
integrals" の **`related integrals` の具体的内容は実装者の選択**。
PH 回転後の零成分パターン (§4) を活用して、独自の中間ベクトル
分解を設計する:

- **bra-side accumulator**: 内側ループ毎に bra-side recurrence
  vertex `[a b 0]^(m)` から導出される量を保持。`m = 0..M_max`、
  各方向 (x, y, z) について生き残り独立成分のみ。
- **ket-side accumulator**: 外側ループ毎に bra-side accumulator を
  Hermite 漸化式 (Eq. 16) を介して `[r]^(m)` 形式に変換し、`r` の
  Cartesian 多重添字を保持。

中間ベクトルの**次元数・並び順は論文で指定されておらず**、
実装者の最適化選択。clean-room 実装者は対称性 (xz ↔ zx 等) を
活用して可能な限り独立成分のみ保持するのが望ましい。

### 6.4 最終 ERI 組立

Eq. 13 (bra) と Eq. 14 (ket) の vertex 評価を、bra/ket それぞれの
角運動量について再帰的に展開する。対象 shell quartet `(l_a, l_b |
l_c, l_d)` について、最終的に `n_a × n_b × n_c × n_d` 個の
Cartesian ERI が得られる (`n_l = (l+1)(l+2)/2`)。

実装上のヒント:
- `l_a + l_b + l_c + l_d` が大きいほど、組立の式数は爆発的に増える
  ((dd|dd) で 1296 個)。
- Python ジェネレータで再帰的に式を展開して C++ コードを emit
  するのが現実的。
- 同じ vertex `[r]^(m)` が複数の Cartesian 成分で再利用されるため、
  共通部分式を一度だけ計算する設計が必要。

### 6.5 逆回転 (PH の戻し)

最終 ERI 行列 `(ab|cd)` を、PH 回転 R の **transpose** で逆方向に
変換する:

- **p shell** (3 成分): 単純に 3×3 R^T を適用
- **d shell** (6 Cartesian 成分): D 行列 `D(R^T)` を適用
  (角運動量 l=2 表現の rotation matrix)
- 4 軸独立に適用可能 (各 shell の rotation は disjoint)

D 行列の 6×6 要素は R 行列要素の 2 次多項式で書ける。Cartesian
順序 (xx, yy, zz, xy, xz, yz など) は実装者の選択。

### 6.6 性能最適化のヒント (論文 Tables からの示唆)

- **大 K (高 contraction)**: x 係数が支配的。PH+MD は他法と比べて
  有意に小さい x 係数を持つ (Tables 1, 2)。
- **小 K (uncontracted)**: z 係数が支配的。MD 単独が有利な場合あり。
- **(dd|dd) の本格的高速化**: PH+MD は MD 単独の **1/32** の x
  係数 (Table 2)。これが論文の主張する 30-43% 高速化 (Table 4)
  の根拠。
- **(dd|dd) は 4 中心の角運動量がすべて等しい (l_a=l_b=l_c=l_d=2)
  最も対称的なケース** — `(ab|cd)` permutation symmetry のため
  swap geometry の特殊扱いを考慮しなくて良い (PH 回転前後の軸対応
  が自然順)。
- **コア d (例: 6-31G(d), aug-cc-pVDZ) を含む基底関数で効果が顕著**
  (Table 4)。

## 7. 引用書式

clean-room 実装の生成物コメントヘッダで論文に言及する場合の推奨
書式:

```cpp
// Implementation of the PH+MD algorithm for two-electron
// repulsion integrals, derived from:
//   K. Ishimura & S. Nagase,
//   "A new algorithm of two-electron repulsion integral calculations:
//    a combination of Pople-Hehre and McMurchie-Davidson methods"
//   Theor Chem Account (2008) 120:185-189.
//   DOI: 10.1007/s00214-007-0295-5.
// Specifically, this code implements Eq. 13 (bra recurrence),
// Eq. 14 (ket recurrence), Eq. 16 (Hermite recurrence), and
// Eq. 17 ([0]^(m) base) per Fig. 2 pseudocode.
```

論文本体は Springer 著作権下にあり、本文の逐語コピーは避けること。
**数式は math fact として自由に利用可** (US copyright law: facts
are not copyrightable)。

## 8. 論文中の typo 注意

- **p.187 の `(p_z s|ss)` 計算式の右辺末尾 `(x)` は `(z)` の typo**。
  Eq. 13 で `i = z` のとき `[ab(p+1_z)|]` を読むべき。
  実装ではここで誤って x 成分を採らないよう注意。
- 該当箇所 (本ノート §3.2) では正しい `(z)` を記載済み。

## 9. clean-room 実装チェックリスト (論文ベース)

新規 shell quartet `(l_a, l_b | l_c, l_d)` の実装時:

- [ ] PH 回転 (Fig. 1 + 本ノート §1.1) を実装し、4 中心と P, Q を
      新座標に変換できるか
- [ ] Boys 関数 `F_m(T)` を `m = 0..L_total` で評価可能か
      (`L_total = l_a + l_b + l_c + l_d`)。
      Eq. 17/20-22 を独自実装。
- [ ] bra-side 漸化式 (Eq. 13) を実装。`(P_x - A_x) = (P_y - A_y) =
      (P_z - B_z) = ... = 0` の零成分削減を反映しているか
      (本ノート §4)
- [ ] ket-side 漸化式 (Eq. 14) を実装。`(Q_y - C_y) = 0` の削減を
      反映しているか
- [ ] Hermite 漸化式 (Eq. 16) を実装。`(Q_y - P_y) = 0` の削減を
      反映しているか
- [ ] 内側 / 外側ループ構造 (Fig. 2) で `[0]^(m)` 累積、`(r)^(m)`
      累積、ERI 組立の 3 段階を分離しているか
- [ ] 4 軸 (a, b, c, d それぞれの shell) に対する逆回転 (R^T 適用、
      および l ≥ 2 シェルでは D 行列適用) が実装されているか
- [ ] 出力 Cartesian 順序を呼び出し側 (ERI ドライバ) と整合させたか
- [ ] 既存の参照実装と **計算結果が数値的に等価** (同一桁レベル
      ではなく、相対誤差 < 1e-10 程度) か。bit-identical は期待
      しない (浮動小数点演算順が違うため)。
- [ ] 退化ケース (AB ∥ CD, |AB| = 0, |CD| = 0 等) を扱えるか

## 10. 本ノートで意図的に**省いた** 内容

clean-room 実装の独立性を確保するため、以下の情報は本ノートに
**含めていない**:

- 既存の参照実装 (Fortran ソース、それを移植した C++ コード等) の
  ファイルパス、変数名、関数名、配列構造、配列次元
- 既存実装が選択した中間ベクトル分解 (Hermite vertex を何段階の
  accumulator として何次元保持するか等)
- 既存実装が選択した accumulator weight column の構成 (どの primitive
  exponent / pair 量の積を weight とするか等)
- 既存実装が選択した primitive pair の入出力データ構造名
- 既存実装が選択した Boys 関数の Chebyshev グリッド点数 / 多項式次数
  / 閾値の具体値
- 既存実装が選択した swap geometry の helper 関数名や具体的な
  rotation matrix 公式
- 既存実装が選択した dispatch 環境変数の名前
- 既存実装が選択した shell quartet 順序 (どの shell を `new_ll`
  に置くか等)

clean-room 実装者はこれらを **論文の数式と Fig. 2 のみから独自に
設計** することが想定される。
