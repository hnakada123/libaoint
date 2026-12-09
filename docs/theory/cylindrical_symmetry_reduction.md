# Pople–Hehre 回転に由来する cylindrical symmetry を用いた二電子積分の独立成分削減

**対象実装:**
[`tools/gen_eri_kernels.py`](../../tools/gen_eri_kernels.py)（PH+MD 生成カーネルの等価成分の検出と代表成分化）、
[`tools/phmd_codegen/algebra.py`](../../tools/phmd_codegen/algebra.py)（成分ごとの多項式展開とアキュムレータ表）、
[`src/engine/eri_quartet.cpp`](../../src/engine/eri_quartet.cpp)（Rys PH-direct バックエンドの代表成分表 `build_direct_rys_plan`、クラス数 `cyl_class_count`）

関連ページ: [PH+MD 法](../oldhtml/phmd_method.html)、[Rys 求積法](../oldhtml/rys_method.html)、[旧ディスパッチ表アーカイブ](../oldhtml/eri_dispatch_matrix.html)

---

## 要旨 (Abstract)

Gaussian 基底による二電子反発積分 (electron repulsion integrals, ERI) は ab initio 量子化学計算で最も計算量の大きい部分である。Ishimura–Nagase [1] は Pople–Hehre (PH) の軸回転 [2] と McMurchie–Davidson (MD) の Hermite 展開 [3] を組み合わせ、回転後の座標系で E 係数に多数のゼロを作り出すことにより計算量を削減する手法を提案した。

本稿では PH 回転後の座標系で成立する **cylindrical symmetry (軸対称性)** に着目し、通常の 8-fold ERI 対称性とは**独立に**一定の Cartesian 成分が代数的に等価になることを示す。PH 回転により x 方向と y 方向は再帰の $P_A, P_B$ 項も種も同一になるため、1 次元 E 係数はべきの合計のみの関数 $f(i+j, t)$ となる。一方 z 方向は $PA_z \neq PB_z$ で個別のべきを保持する。その結果ブラ成分 `(lxa, lya, lza, lxb, lyb, lzb)` の ERI polynomial は**署名**

$$
s = \bigl(S_x,\; S_y,\; l_{za},\; l_{zb}\bigr), \qquad S_x = l_{xa}+l_{xb}, \quad S_y = l_{ya}+l_{yb}
$$

のみで決まり、署名の一致が (任意のケット成分に対する) 等価性の**必要十分条件**となる (定理 3.1)。この分類から独立成分削減率が

$$
r(l_a, l_b) = \frac{l_a \, l_b}{(l_a+2)(l_b+2)}
\qquad\xrightarrow{\;l_a = l_b = L\;}\qquad
r(L) = \left( \frac{L}{L+2} \right)^2
$$

という簡潔な閉形式で導出される。具体値は `L=1 (p)` で 11.1%、`L=2 (d)` で 25.0%、`L=3 (f)` で 36.0%、`L=4 (g)` で 44.4%、`L→∞` で 100% に漸近する。異種ブラ対では `(d,p)` で 16.7%、`(f,d)` で 30.0% 等となり、いずれか一方が s 殻なら削減はゼロである。

実装においてはジェネレータで Cartesian 成分の展開多項式を正規化ハッシュにより分類し、代表成分のみをカーネル内で計算して非代表成分を ket ループ後に一括コピーする。等価な成分は代数的に同一の式なので、コピーしても結果は変わらない。libaoint ではこの分類を、PH+MD 生成カーネル（s/p/d の全型と選抜した f 型）のコード生成と、f 四重項に使う Rys PH-direct バックエンドの代表成分表の両方に用いている。高角運動量ほど削減率が大きく、PH 回転を使う経路ほど効果が大きい。

本対称性は公開文献 [1] では明示的には利用されていない。

---

## 1. 序論

### 1.1 背景

ab initio 量子化学計算における二電子反発積分

$$
(ab\,|\,cd) = \iint \phi_a(\mathbf{r}_1) \phi_b(\mathbf{r}_1) \frac{1}{r_{12}} \phi_c(\mathbf{r}_2) \phi_d(\mathbf{r}_2) \, d\mathbf{r}_1 \, d\mathbf{r}_2
$$

の計算は、Hartree–Fock 法をはじめ多くの方法で全体時間の大部分を占める。Gaussian primitive 基底 $\phi_a(\mathbf{r}) = \mathcal{N} (x - A_x)^{l_x} (y - A_y)^{l_y} (z - A_z)^{l_z} \exp(-\alpha |\mathbf{r} - \mathbf{A}|^2)$ での解析的評価は、McMurchie–Davidson [3] の Hermite Gaussian 展開式により表現される。

### 1.2 Pople–Hehre (PH) 回転

Ishimura–Nagase [1] は、quartet ごとに局所的に座標軸を回転させることで、特定の中心座標成分をゼロにして E 係数の再帰計算を加速する手法を提案した。本稿の frame 設定:

- 原子 A (ブラ中心 1) を原点 $(0, 0, 0)$
- 原子 B (ブラ中心 2) を z 軸上 $(0, 0, r_{ij})$
- 原子 C (ケット中心 1) を x-z 平面内 $(C_x, 0, C_z)$
- 原子 D (ケット中心 2) はケットの中心 Q に従って位置づけ

この配置では以下の「PH-zero 条件」が成立する:

- $PA_x = PA_y = PB_x = PB_y = 0$ (ブラ中心 P は z 軸上)
- $QC_y = QD_y = 0$ (C, D は x-z 平面上)

libaoint では、この座標系を四重項ごとに `compute_ph_rotation`（`src/engine/ph_frame.hpp`）が作る。

### 1.3 既存文献での扱い

Ishimura–Nagase [1] は PH 回転を E 係数のゼロ化に利用しているが、回転後座標系に残る更なる対称性 (本稿で扱う cylindrical symmetry) は明示的には扱っていない。

---

## 2. 理論

### 2.1 Hermite Gaussian 展開と E 係数再帰

MD 法 [3] ではブラおよびケットの Gaussian 積がそれぞれ Hermite Gaussian の線形結合として表される:

$$
\phi_a(\mathbf{r}) \phi_b(\mathbf{r}) = \sum_{t=0}^{l_a+l_b} E^{l_a, l_b}_t \Lambda_t(\mathbf{r})
$$

ここで $E^{l_a, l_b}_t$ は 1 次元 E 係数であり、McMurchie–Davidson 再帰 [3] によって計算される:

$$
E^{i+1, j}_t = \sigma \cdot E^{i, j}_{t-1} + P_A \cdot E^{i, j}_t + (t+1) \cdot E^{i, j}_{t+1}
$$

$$
E^{i, j+1}_t = \sigma \cdot E^{i, j}_{t-1} + P_B \cdot E^{i, j}_t + (t+1) \cdot E^{i, j}_{t+1}
$$

初期値 $E^{0, 0}_0 = 1$ および境界で zero。$\sigma = 1/(2\zeta)$ ($\zeta$ は bra の合計指数)、$P_A, P_B$ は重心 P からの中心 A, B へのベクトル成分。

### 2.2 PH-zero 下での E 係数の縮退

PH 回転により $P_A^x = P_A^y = P_B^x = P_B^y = 0$ が成立するので、x 軸および y 軸の再帰は $P_A, P_B$ 項が消え、

$$
E^{i+1, j}_t \big|_{P_A=0} = \sigma \cdot E^{i, j}_{t-1} + (t+1) \cdot E^{i, j}_{t+1}
$$

$$
E^{i, j+1}_t \big|_{P_B=0} = \sigma \cdot E^{i, j}_{t-1} + (t+1) \cdot E^{i, j}_{t+1}
$$

となり、i 方向と j 方向の再帰が**完全に同一の形**を取る。

**定理 2.1** (PH-zero 下の E 係数の対称性)

$P_A = P_B = 0$ のとき、

$$
E^{a, b}_t = E^{b, a}_t = f(a+b, t, \sigma)
$$

すなわち個別の $a, b$ によらず合計 `a+b` のみの関数である。

**証明**: $a + b$ に関する帰納法。$a+b = 0$ のとき $E^{0,0}_0 = 1$ で自明。$a + b = n$ で成立すると仮定し $a+b = n+1$ を考える。$E^{a, b}_t$ を $E^{a-1, b}_t$ または $E^{a, b-1}_t$ から得る再帰が上記の通り同一であり、両入口から同じ中間値 $E^{n, 0}, E^{n-1, 1}, \ldots, E^{0, n}$ が得られる。以下同様。∎

具体例:

$$
E^{2,0}_t = E^{1,1}_t = E^{0,2}_t = (\sigma, 0, \sigma^2)_{t=0,1,2}
$$

この縮退は論文 [1] でも暗に使われているが、cylindrical symmetry の明示的な帰結は扱われていない。

### 2.3 ERI polynomial の構造

quartet ERI は MD の Hermite vertex $R^{(0)}_{t, u, v}$ [3, Eq. 16-17] を用いて

$$
\begin{aligned}
\text{ERI}_{ia, ib, ic, id} = &\sum_{t, u, v} \sum_{\tau, \mu, \nu} (-1)^{\tau+\mu+\nu} \\
&\quad \times E^{l_{xa}, l_{xb}}_t E^{l_{ya}, l_{yb}}_u E^{l_{za}, l_{zb}}_v \\
&\quad \times E^{l_{xc}, l_{xd}}_{\tau} E^{l_{yc}, l_{yd}}_{\mu} E^{l_{zc}, l_{zd}}_{\nu} \\
&\quad \times R^{(0)}_{t+\tau, u+\mu, v+\nu}
\end{aligned}
$$

と表される。$R^{(0)}$ は $PQ_x^\alpha PQ_y^\beta PQ_z^\gamma F_m(T)$ の多項式であり、インデックス $(t+\tau, u+\mu, v+\nu)$ に対応して異なる値を取る。

---

## 3. Cylindrical Symmetry

### 3.1 ブラ E 積の構造

ブラ成分 $(i_a, i_b)$ に対応する Cartesian power を $(l_{xa}, l_{ya}, l_{za})$ および $(l_{xb}, l_{yb}, l_{zb})$ と書く。

PH 回転後、**x 方向と y 方向はまったく同じ条件下にある**:

- 再帰の $P_A, P_B$ 項がゼロ ($PA_x = PA_y = PB_x = PB_y = 0$)
- 種もゼロ ($X_{AB} = Y_{AB} = 0$ なので $K^x_{AB} = K^y_{AB} = \exp(0) = 1$)

したがって x と y の 1 次元 E 係数は**同一の関数**であり、定理 2.1 より合計のみに依存する:

$$
E^{x}_{i, j, t} = E^{y}_{i, j, t} = f(i+j,\, t,\, \sigma_b)
$$

一方 **z 方向は $PA_z \neq 0$, $PB_z \neq 0$ かつ $PA_z \neq PB_z$** (符号が逆: $PA_z = \alpha_B r_{AB}/\zeta_b$, $PB_z = -\alpha_A r_{AB}/\zeta_b$) なので、$P_A$ 項が生き、E 係数は $l_{za}, l_{zb}$ を**個別に**保持する。以上より、ブラの 3 次元 E 積は

$$
E^{\text{bra}}_{t, u, v} = f(S_x,\, t,\, \sigma_b) \cdot f(S_y,\, u,\, \sigma_b) \cdot g(l_{za},\, l_{zb},\, v,\, \sigma_b)
$$

$$
S_x \equiv l_{xa} + l_{xb}, \qquad S_y \equiv l_{ya} + l_{yb}
$$

と書ける。**x, y のべきが「どちらの原子に何個ずつ乗っているか」の情報は失われ、合計 $S_x, S_y$ だけが残る** — これが cylindrical symmetry の実体である。A, B が z 軸上に乗ったことで、ブラから見た x と y の区別が (z 軸まわりの軸対称性により) 消えたことに対応する。

### 3.2 署名と等価性

**定義 3.1** (ブラ署名)

$$
s(i_a, i_b) \equiv \bigl(S_x,\; S_y,\; l_{za},\; l_{zb}\bigr)
$$

**定理 3.1** (等価性の必要十分条件)

PH-zero 条件下で、2 つのブラ成分 $(i_a, i_b)$, $(i_a', i_b')$ の ERI polynomial が (**任意のケット成分に対して**) 完全に一致する必要十分条件は

$$
s(i_a, i_b) = s(i_a', i_b')
$$

**証明**:

(⇐) 署名が一致すれば §3.1 の表式より $E^{\text{bra}}_{t,u,v}$ が関数として完全に一致する。ERI はこの $E^{\text{bra}}$ にケット因子 $E^{\text{ket}}_{\tau,\mu,\nu}$ と $R^{(0)}_{t+\tau, u+\mu, v+\nu}$ を掛けて和を取ったものであり、後者 2 つはブラ成分に依存しない。よって ERI polynomial も一致する。**$R$ の対称性は一切必要としない**点に注意。

(⇒) 対偶を示す。$f(S, \cdot)$ は $t \le S$ かつ $t \equiv S \pmod 2$ を台とする (定理 2.1 の再帰は $t$ を $\pm 1$ ずつしか動かさないため)。したがって $S_x \neq S_x'$ なら $f(S_x, \cdot)$ と $f(S_x', \cdot)$ は台または次数が異なり、積 $f(S_x, t) f(S_y, u)$ を $(t, u)$ の関数として一致させられない ($S_y$ についても同様)。また $PA_z \neq PB_z$ より $g(\cdot, \cdot, v)$ は $(l_{za}, l_{zb})$ を分離して決めるので、$z$ 成分が異なれば一致しない。∎

**系 3.2**: 署名はブラのみで決まるため、削減率はケット $(l_c, l_d)$ に依存しない (§4.4 の実測はこの系の確認である)。

### 3.3 標準例

| ブラ成分 | 署名 $(S_x, S_y, l_{za}, l_{zb})$ | 判定 |
|---|---|---|
| $(p_x^A p_y^B)$ | $(1, 1, 0, 0)$ | $(p_y^A p_x^B)$ と**同一署名 → 等価** |
| $(p_y^A p_x^B)$ | $(1, 1, 0, 0)$ | 同上 |
| $(d_{xx}^A s^B)$ | $(2, 0, 0, 0)$ | $(d_{yy}^A s^B)$ は $(0,2,0,0)$ で**別署名 → 非等価** |
| $(d_{xy}^A p_y^B)$ | $(1, 2, 0, 0)$ | $(d_{yy}^A p_x^B)$ と**同一署名 → 等価** |
| $(d_{yy}^A p_x^B)$ | $(1, 2, 0, 0)$ | 同上 |
| $(d_{xy}^A d_{xy}^B)$ | $(2, 2, 0, 0)$ | $(d_{xx}^A d_{yy}^B)$, $(d_{yy}^A d_{xx}^B)$ と**同一署名 → 3 成分が 1 クラス** |

4 行目の $(d_{xy}^A p_y^B) \equiv (d_{yy}^A p_x^B)$ は $S_x \neq S_y$ であり、後述の x↔y swap では**捉えられない**等価である。

### 3.4 x↔y swap との関係

等価性を x↔y swap

$$
\tau: (l_{xa}, l_{ya}, l_{za}, l_{xb}, l_{yb}, l_{zb}) \mapsto (l_{ya}, l_{xa}, l_{za}, l_{yb}, l_{xb}, l_{zb})
$$

で説明したくなるが、$\tau$ は署名を $(S_x, S_y, l_{za}, l_{zb}) \mapsto (S_y, S_x, l_{za}, l_{zb})$ に写すので

> $\tau$ が等価性を与える $\iff$ $S_x = S_y$

であり、**この条件は定理 3.1 (署名一致) の特殊ケースにすぎず、等価類を尽くさない。** 具体的に:

- $\tau$ のみで数えると $(dd|\ast\ast)$ 型ブラの削減は **2 組**しか得られない
- 実際の削減は **9 組** (36 ペア → 27 クラス, 25.0%) であり、§4 の閉形式および §5 の数値検証と一致する
- 取りこぼしの例: $(d_{xy}^A p_y^B) \equiv (d_{yy}^A p_x^B)$ (§3.3) は $\tau$ の像ではない

また「$R^{(0)}$ が $t \leftrightarrow u$ について非対称でも、$S_x = S_y$ の下では和が invariant になる」という説明も不要である。定理 3.1 の証明が示すとおり、等価な 2 成分は $E^{\text{bra}}$ が**関数として同一**であるため、$R$ の対称性は最初から要らない。

実装 (§6.2) は $\tau$ 条件ではなく**簡約後の polynomial 構造そのもの**を分類キーにしているため、署名同値をすべて捕捉している。

### 3.5 Generic 8-fold 対称性との関係

古典的 ERI 対称性 $(ab|cd) = (ba|cd) = (ab|dc) = (cd|ab) = \ldots$ (8 通り) は **原子ペアの入替え** に基づき global frame で常に成立する。

本稿の cylindrical symmetry は global frame では成立せず、PH 回転後の local frame でのみ成立する。すなわち:

$$
\text{ERI}^{\text{rot}}_{(p_x p_y|s s)} = \text{ERI}^{\text{rot}}_{(p_y p_x|s s)}
$$

しかし、

$$
\text{ERI}^{\text{global}}_{(p_x p_y|s s)} \neq \text{ERI}^{\text{global}}_{(p_y p_x|s s)}
$$

である (3x3 回転行列の適用により x, y 成分が混合されるため)。したがって本手法は **local frame 計算中の中間値レベルでの代数的冗長性** を除去するものであり、global frame での結果は保存される。

---

## 4. 独立成分数の閉形式

### 4.1 (L L | s s) 型の場合

ブラ両殻が同一角運動量 $L$ で、ケットが s s であるとする。Cartesian 成分数 $n_L = (L+1)(L+2)/2$、全ブラ成分 $n_L^2$。

**定理 4.1**

$(L L | s s)$ で署名の一致によって減る成分数 (全成分数 − 独立クラス数) は $[L(L+1)/2]^2$ に等しい。したがって独立クラス数は

$$
\text{classes}(LL | ss) = n_L^2 - \left(\frac{L(L+1)}{2}\right)^2 = \binom{L+2}{2}^2 - \binom{L+1}{2}^2
$$

**削減率**:

$$
r(L) = \frac{[L(L+1)/2]^2}{[(L+1)(L+2)/2]^2} = \left(\frac{L}{L+2}\right)^2
$$

**証明**: 定理 3.1 より、独立クラス数は署名 $(S_x, S_y, l_{za}, l_{zb})$ の異なり数に等しい。$(l_{za}, l_{zb})$ を固定し、x, y に配れるべきの残りを

$$
m_a \equiv l_a - l_{za}, \qquad m_b \equiv l_b - l_{zb}
$$

と置く。このとき:

- **ペア数**: $(l_{xa}, l_{ya})$ は $l_{xa}+l_{ya} = m_a$ を満たす $(m_a+1)$ 通り、同様に $(m_b+1)$ 通り。合計 $(m_a+1)(m_b+1)$。
- **クラス数**: $S_x + S_y = m_a + m_b$ は固定されるので、署名は $S_x \in \{0, 1, \ldots, m_a+m_b\}$ の $(m_a+m_b+1)$ 通り。
- **削減数**: $(m_a+1)(m_b+1) - (m_a+m_b+1) = m_a m_b$。

$(l_{za}, l_{zb})$ 全体で総和を取ると

$$
\sum_{l_{za}=0}^{l_a} \sum_{l_{zb}=0}^{l_b} (l_a - l_{za})(l_b - l_{zb})
= \left[\sum_{k=0}^{l_a} k\right]\left[\sum_{k=0}^{l_b} k\right]
= \frac{l_a(l_a+1)}{2} \cdot \frac{l_b(l_b+1)}{2}
$$

$l_a = l_b = L$ とすれば削減数 $= [L(L+1)/2]^2$。全ペア数 $n_L^2 = [(L+1)(L+2)/2]^2$ で割って $r(L) = (L/(L+2))^2$ を得る。∎

### 4.2 具体値

| $L$ | shell | $n_L$ | $n_L^2$ | 削減数 | classes | $r(L)$ |
|---|---|---|---|---|---|---|
| 1 | p | 3 | 9 | 1 | 8 | **11.1%** |
| 2 | d | 6 | 36 | 9 | 27 | **25.0%** |
| 3 | f | 10 | 100 | 36 | 64 | **36.0%** |
| 4 | g | 15 | 225 | 100 | 125 | **44.4%** |
| 5 | h | 21 | 441 | 225 | 216 | **51.0%** |
| 6 | i | 28 | 784 | 441 | 343 | **56.3%** |
| 10 | — | 66 | 4356 | 3025 | 1331 | **69.4%** |
| $\infty$ | — | — | — | — | — | **100%** |

### 4.3 異種ブラ対 (la ≠ lb) への拡張

定理 4.1 の証明は $l_a \neq l_b$ でもそのまま通り、削減数 $\frac{l_a(l_a+1)}{2}\cdot\frac{l_b(l_b+1)}{2}$ を全ペア数 $n_{l_a} n_{l_b}$ で割って**一般の閉形式**を得る:

$$
r(l_a, l_b) = \frac{l_a \, l_b}{(l_a+2)(l_b+2)}
$$

$l_a = l_b = L$ で $r(L) = (L/(L+2))^2$ に退化する。片方の殻が s $(l = 0)$ なら $r = 0$ で、ブラ両殻が nontrivial な角運動量を持つときにのみ削減が生じることも直ちに読み取れる。

独立クラス数そのものも閉形式で書ける。$n_{l_a} n_{l_b}$ から削減数を引くと

$$
\text{classes}(l_a, l_b)
= \frac{(l_a+1)(l_a+2)(l_b+1)(l_b+2)}{4} - \frac{l_a(l_a+1)\,l_b(l_b+1)}{4}
= \frac{(l_a+1)(l_b+1)(l_a+l_b+2)}{2}
$$

で、libaoint の `cyl_class_count(la, lb)`（`src/engine/eri_quartet.cpp`）はこの式そのものである（Rys PH-direct の採否判定 `select_ph_direct_rys_backend` で、代表化後の項数を見積もるのに使う）。

数値検証 (§5) の実測値は下表のとおりで、すべて上式と厳密に一致する:

| bra pair | $(l_a, l_b)$ | 削減率 (計測) | $r(l_a, l_b) = \dfrac{l_a l_b}{(l_a+2)(l_b+2)}$ |
|---|---|---|---|
| (p, s) | (1, 0) | 0% | $1 \cdot 0 / (3 \cdot 2) = 0\%$ |
| (d, s) | (2, 0) | 0% | $2 \cdot 0 / (4 \cdot 2) = 0\%$ |
| (f, s) | (3, 0) | 0% | $3 \cdot 0 / (5 \cdot 2) = 0\%$ |
| (p, p) | (1, 1) | 11.1% | $1 \cdot 1 / (3 \cdot 3) = 11.1\%$ |
| (d, p) | (2, 1) | 16.7% | $2 \cdot 1 / (4 \cdot 3) = 16.7\%$ |
| (d, d) | (2, 2) | 25.0% | $2 \cdot 2 / (4 \cdot 4) = 25.0\%$ |
| (f, d) | (3, 2) | 30.0% | $3 \cdot 2 / (5 \cdot 4) = 30.0\%$ |
| (f, f) | (3, 3) | 36.0% | $3 \cdot 3 / (5 \cdot 5) = 36.0\%$ |
| (g, d) | (4, 2) | 33.3% | $4 \cdot 2 / (6 \cdot 4) = 33.3\%$ |
| (g, f) | (4, 3) | 40.0% | $4 \cdot 3 / (6 \cdot 5) = 40.0\%$ |

削減率はブラ両殻の角運動量の積で決まり、どちらか一方が s 殻なら削減はゼロになる。

### 4.4 ケットに対する独立性

削減率は **ブラ (l_a, l_b) のみ** に依存し、ケット (l_c, l_d) の値には依存しない。実測確認:

| quartet | 削減率 |
|---|---|
| (dd\|ss) | 25.0% |
| (dd\|ps) | 25.0% |
| (dd\|pp) | 25.0% |
| (dd\|ds) | 25.0% |
| (dd\|dp) | 25.0% |
| (dd\|dd) | 25.0% |

これは署名 $s = (S_x, S_y, l_{za}, l_{zb})$ がブラのみで決まるためであり、系 3.2 の直接の確認である。

---

## 5. 数値検証

### 5.1 検証手順

等価クラスは以下の手順で検出・検証した。1–3 はジェネレータ自身（`tools/phmd_codegen/emit_cxx.py` の `gen_kernel_ph`）が行う分類と同じ処理で、4 は分類の正しさを確かめるために別途行った検算である。

1. `build_accumulator_table(la, lb, lc, ld)`（`tools/phmd_codegen/algebra.py`）で全 Cartesian 成分の polynomial 展開を生成
2. $(-2)^m$ の因子を吸収した `reduced_groups[idx] = {acc_key: {ket_tuple: coef}}` 辞書を構成
3. 辞書を deterministic に正規化ハッシュ (`_canonical_signature`) し、ハッシュが一致する成分を同一クラスに分類
4. SymPy による fully expanded polynomial の比較で、同一クラスの成分が代数的に等価であることを検証

### 5.2 検証結果

全 15 の d-containing 正準 quartet および 6 の p/s-only 正準 quartet について、すべての等価対が SymPy の代数等価性検証を通過した。false positive (誤って等価と判定) なし、false negative (削減漏れ) なし。

### 5.3 d-containing quartet の削減一覧

| quartet | 成分数 | 独立クラス | 削減率 |
|---|---|---|---|
| (ds\|ss), (ds\|ps), (ds\|pp), (ds\|ds) | 6-54 | 同左 | 0.0% |
| (dp\|ss), (dp\|ps), (dp\|pp), (dp\|ds), (dp\|dp) | 18-324 | 15-270 | 16.7% |
| (dd\|ss), (dd\|ps), (dd\|pp), (dd\|ds), (dd\|dp), (dd\|dd) | 36-1296 | 27-972 | 25.0% |
| **total (15 quartets)** | **3408** | **2640** | **22.5%** |

---

## 6. 実装

### 6.1 コード生成戦略

`tools/phmd_codegen/emit_cxx.py`（CLI 入口：`tools/gen_eri_kernels.py`）は各 quartet $(l_a, l_b, l_c, l_d)$ に対して次の構造のスカラーカーネルを生成する（`gen_kernel_ph`）:

```
for iket in [0, n_ket_prim):
    # Stage 1: bra accumulator h_i 更新 (代表・非代表問わず共通)
    for ibra in [0, n_bra_prim):
        h_i += ...  # 各 (m, j, bra_mono) per iteration
    # Stage 2: 代表成分のみ assemble
    result_rotated[rep_1] += ...
    result_rotated[rep_2] += ...
    ...
# ket ループ終了後、非代表 = 代表 のコピー
result_rotated[idx_1] = result_rotated[rep_1]
result_rotated[idx_2] = result_rotated[rep_1]
...
```

### 6.2 正規化ハッシュ

```python
def _canonical_signature(g):
    """成分 idx の assembly 式の canonical hash。"""
    if not g:
        return None
    return tuple(
        (acc_key, tuple(sorted(ket_factors.items())))
        for acc_key, ket_factors in sorted(g.items())
    )
```

dict の反復順序に依存しないよう tuple sort する。`ket_factors` 内の順序も sort し、同じ polynomial は必ず同じハッシュを返す。ハッシュが一致した成分のうち添字最小のものを代表とする。

### 6.3 コピーの位置

非代表成分のコピーは **ket ループの外** で 1 度だけ実行する。ket ループ内で毎回代入すると無駄な書き込みが発生するため。これは Stage 1 が bra 蓄積を行い、Stage 2 が ket 蓄積時に代表成分を build するという構造において正しい:

- ket ループ内: `result_rotated[rep] += partial_contribution`
- ket ループ後: `result_rotated[idx] = result_rotated[rep]` (idx ≠ rep, 同一クラス)

等価成分は同じ polynomial を持つので、全 ket primitive に対する total accumulation も等しい。

### 6.4 正当性の保証

- 初期化で `result_rotated[:] = 0`
- 代表成分のみ inner ループで更新
- 非代表成分は 0 のままで ket ループを抜ける
- 代表の最終値を非代表に代入
- 回転戻し (global frame 復帰、`apply_ph_transform_to_modes`) は全 $n_{\text{eri}}$ 成分を入力とするので、後続処理に変更不要

ジェネレータはこの代表成分化を、libaoint に同梱する PH+MD 生成カーネルのすべての生成モード（s/p/d の全型、選抜 f 型、raised/lowered 同時計算カーネル、17 ブロックに分割した (fd|dd) カーネル）で行う。ブラの一方が s 殻の型のように削減が生じない型では、コピーが出力されないだけである。

### 6.5 Rys PH-direct バックエンドでの利用

同じ対称性は Rys 求積でも成り立つ。PH 座標系では $AB_x = AB_y = 0$ なので、x・y 軸の 2 次元積分の transfer 関係

$$
I(a, b+1) = I(a+1, b) + AB_\lambda \, I(a, b)
$$

は $I(a, b) = I(a+b, 0)$ に退化し、x・y 方向のブラ因子はべきの合計 $S_x, S_y$ だけに依存する（定理 2.1 の Rys 版）。z 方向は $AB_z \neq 0$ なので個別のべきが残る。したがってブラ成分の分類キーはここでも署名 $(S_x, S_y, l_{za}, l_{zb})$ であり、独立クラス数は §4.3 の $(l_a+1)(l_b+1)(l_a+l_b+2)/2$ になる。

libaoint の f 四重項向け PH-direct バックエンド（`contract_rys_cart_from_pairs_full_direct_ph_cyl`、`src/engine/eri_quartet.cpp`）は:

- `build_direct_rys_plan` で各ブラ成分の署名 $(l_{xa}+l_{xb},\; l_{ya}+l_{yb},\; l_{za},\; l_{zb})$ をキーに代表成分表を作り、代表成分だけをプリミティブ対ループで組み立てる
- ループ後に `expand_cyl_representatives` で非代表成分へコピーし、最後に回転戻しする
- ケット側も $QC_y = QD_y = 0$ なので y 方向の 2 次元積分表は合計べきだけで引く。C, D が z 軸に平行な直線上に乗る特殊配置 ($CD_x = CD_y = 0$) ではケット成分にも同じ削減を適用する

この経路を使うかどうかは `select_ph_direct_rys_backend` が四重項ごとに判定する（全殻 l ≤ 3 で f を含み、総角運動量 L ≥ 8、`cyl_class_count` で見積もった代表化後の項数が全項数の 80% 以下）。(ff|ff) では 10000 → 6400 項（64%）になる。どの型がこの経路を通るかは [ディスパッチ表](../oldhtml/eri_dispatch_matrix.html) を参照。

---

## 7. 検証

代表成分化は結果を変えない変換なので、正しさは生成カーネル全体の検証に含まれる。libaoint の `tests/` では、PH+MD 生成カーネルと Rys PH-direct を含む全経路の積分を、libint2 2.13.1 との全要素比較と、独立に実装した 4 倍精度 (`__float128`) の McMurchie–Davidson 参照値との比較で確認している。

---

## 8. 高角運動量への外挿

### 8.1 wall clock 効果のモデル

PH+MD カーネルの wall-clock 時間 $T$ は大まかに

$$
T \approx T_{\text{setup}} + n_{\text{ket}} \cdot (T_{\text{Stage1}} + T_{\text{Stage2}}) + T_{\text{rotate-back}}
$$

で構成される。代表成分化が削減するのは $T_{\text{Stage2}}$ のみで、削減率は (4.1) の $r(L)$。

全体における $T_{\text{Stage2}}$ の割合を $\phi(L)$ とすると、wall-clock 短縮は

$$
\Delta T / T \approx \phi(L) \cdot r(L)
$$

### 8.2 $\phi(L)$ のスケーリング

Stage 2 の計算量は成分数 $n_L^4$ に `polynomial_size` を掛けたものに比例する一方、Stage 1 は accumulator 数 (ブラ primitive × shared accumulator) に比例する。成分数が $n_L^4 \sim L^8$ で爆発的に増えるのに対し、shared accumulator 数は polynomial の非ゼロ項数に関連し $\sim L^6$ 程度。したがって $\phi(L)$ は $L$ とともに 1 に近づく。

### 8.3 見積もり

dd では $r(2) = 25\%$ だが $\phi(2)$ が小さいため、効果は数 % にとどまる。ff, gg 以上では:

| shell | $r(L)$ | 推定 $\phi(L)$ | 予想 $\Delta T / T$ |
|---|---|---|---|
| dd | 25% | ~0.1 | ~2.5% |
| ff | 36% | ~0.3 | 5-10% |
| gg | 44.4% | ~0.5 | 15-20% |
| hh | 51% | ~0.7 | 25-35% |

これらは精密な測定ではなく定性的な見積もりだが、**高角運動量で効果が加速的に大きくなる** 傾向は確実である。

### 8.4 適用例

- cc-pVTZ: f 関数含む → $L=3$ まで
- cc-pVQZ: g 関数含む → $L=4$ まで
- cc-pV5Z: h 関数含む → $L=5$ まで

高精度計算 (correlation consistent 基底の Z ≥ T) では本手法の効果が顕著になると予想される。

### 8.5 libaoint での適用範囲と残る課題

- **PH+MD 生成カーネル**: s/p/d の全 21 型と選抜した f 型 25 型（`phmd_has_kernel`、`src/engine/md_eri_simd.hpp`）。f の回転戻しは 10×10 の殻回転（`build_f_rotation_matrix`）または生成コード、球面調和関数への変換は API 層（`src/engine.cpp`、`src/solid_harmonics.cpp`）が受け持つ。
- **Rys PH-direct**: PH+MD カーネルの無い f 四重項のうち、§6.5 の条件を満たすもの（Engine の `max_l` ≤ 3 のとき）。
- **g 以上**: 適用していない。実基底の g/h/i 分極関数はほぼ 1 プリミティブなので、四重項あたり 1 回の回転戻しのコスト（成分数とともに急増）を CYL の利得で償却できず、PH 回転を使わないグローバル座標系の Rys（full-direct）の方が速い（[ディスパッチ表](../oldhtml/eri_dispatch_matrix.html) の Q&A）。§8.3 の見積もりは Stage 2 だけの効果であり、回転戻しを含めた損益は縮約の深さで決まる。
- **PH+MD の全展開を高 L に広げること**は、生成コード量の爆発（(ff|ff) で 10000 成分 × polynomial terms、推定数十万行）のため現実的でない。libaoint では f 型 PH+MD も総角運動量 L ≤ 9 の選抜型に限っている。

---

## 9. 先行文献との位置づけ

### 9.1 Ishimura–Nagase (2008) [1]

本稿で用いた PH+MD フレームワークの原典。論文本体は E 係数のゼロ化と Hermite vertex $R^{(0)}$ の効率計算を主眼とする。回転後座標系に残る cylindrical symmetry (本稿の主題) は明示されていない。

### 9.2 PH 回転を用いない ERI 法

Obara–Saika 漸化式、Head-Gordon–Pople の HRR、Rys 求積などをグローバル座標系で用いる方法では、cylindrical symmetry は現れない。これは PH 回転後の frame に特有の性質であり、回転を使わない方法には原理的に適用できない（libaoint でも、回転しない full-direct / HRR の Rys 経路では使っていない）。

---

## 10. 結論

PH 回転後座標系の cylindrical symmetry により Cartesian ERI 成分の代数的冗長性を定量化し、閉形式 $r(L) = (L/(L+2))^2$（異種ブラ対では $r(l_a, l_b) = l_a l_b / ((l_a+2)(l_b+2))$）で削減率を、$(l_a+1)(l_b+1)(l_a+l_b+2)/2$ で独立クラス数を与えた。

- $L=2$ (d) で 25%, $L=3$ (f) で 36%, $L=4$ (g) で 44.4%
- 高角運動量ほど効果大、$L \to \infty$ で 100% に漸近
- libaoint では PH+MD 生成カーネル（s/p/d と選抜 f）と f 四重項の Rys PH-direct バックエンドで利用している
- g 以上では、1 プリミティブの分極関数に対して回転戻しのコストが利得を上回るため使っていない

本対称性は既存の 8-fold ERI 対称性とは独立であり、PH 回転に固有な現象として公開文献では利用されていない。libaoint の [`tools/phmd_codegen/`](../../tools/phmd_codegen/emit_cxx.py)（CLI 入口：[`tools/gen_eri_kernels.py`](../../tools/gen_eri_kernels.py)）に実装されたコード生成ロジックが本対称性の機械的検出と活用を可能にし、同じ署名による分類が Rys PH-direct バックエンド（[`src/engine/rys_direct.cpp`](../../src/engine/rys_direct.cpp)）でも使われている。

---

## 参考文献

[1] K. Ishimura and S. Nagase, "A new algorithm of two-electron repulsion integral calculations: a combination of Pople-Hehre and McMurchie-Davidson methods", *Theor. Chem. Account* **120**, 185–189 (2008). DOI: 10.1007/s00214-007-0295-5.

[2] J. A. Pople and W. J. Hehre, "Computation of electron repulsion integrals involving contracted Gaussian basis functions", *J. Comput. Phys.* **27**, 161–168 (1978).

[3] L. E. McMurchie and E. R. Davidson, "One- and two-electron integrals over Cartesian Gaussian functions", *J. Comput. Phys.* **26**, 218–231 (1978).

---

## 付録 A. 実装ファイル対応

| 本稿の章節 | 対応ファイル・関数 |
|---|---|
| §1.2 PH-zero 条件 | `src/engine/ph_frame.hpp` の `compute_ph_rotation` |
| §2 (MD 再帰の記号展開) | `tools/phmd_codegen/algebra.py` の `e1d_poly`（E 係数）、`r_poly_all`（Hermite vertex）、`build_accumulator_table` |
| §3, §6.2 等価性検出 | `tools/phmd_codegen/emit_cxx.py` の `gen_kernel_ph`（`_canonical_signature`） |
| §4.3 独立クラス数 | `src/engine/rys_direct.cpp` の `cyl_class_count` |
| §6.1, §6.3 コード生成とコピー | `tools/phmd_codegen/emit_cxx.py` の `gen_kernel_ph`、生成物は `src/engine/generated/md_*_kern_ph_*.cpp` |
| §6.5 Rys PH-direct | `src/engine/rys_direct.cpp` および `src/engine/wigner_so3.cpp` |
| §7 検証 | `tests/`（libint2 との比較、4 倍精度参照値との比較） |

## 付録 B. 再現手順

```bash
# 生成カーネルの再生成（PH+MD カーネル・Boys 表・Yukawa 表）
python3 tools/regenerate.py
# 同梱の生成ファイルと一致するかだけを確認する
python3 tools/regenerate.py --check

# 個別のカーネル（例：s/p/d で L_total = 8）
python3 tools/gen_eri_kernels.py d_kern_ph_L8 > src/engine/generated/md_d_kern_ph_L8.cpp

# ビルドとテスト
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -LE long
```

詳細は [`tools/regenerate.py`](../../tools/regenerate.py) を参照。
