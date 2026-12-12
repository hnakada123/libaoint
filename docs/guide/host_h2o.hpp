// SPDX-License-Identifier: Apache-2.0
//
// SCF プログラム側が持っている分子と基底関数のデータ（H2O / STO-3G）の例と、
// それを libaoint の BasisContext に変換する関数 make_context
#pragma once

#include <libaoint.hpp>

#include <array>
#include <utility>
#include <vector>

struct HostAtom {
    int Z;                        // 原子番号（核引力の点電荷に使う）
    std::array<double, 3> xyz;    // 原子核の座標 [bohr]
};

struct HostShell {
    int atom;                     // 属する原子の添字（0 .. atoms.size() - 1）
    int l;                        // 角運動量（0 = s, 1 = p, 2 = d, ...）
    bool pure;                    // false: 直交座標, true: 実球面調和関数
    std::vector<double> alpha;    // 原始関数の指数 [bohr^-2]
    std::vector<double> coeff;    // 縮約係数（未規格化のままでよい）
};

// H2O の原子核（yz 平面内、bohr）
inline std::vector<HostAtom> h2o_atoms()
{
    return {
        {8, {0.0,  0.0,    0.0}},     // 0: O
        {1, {0.0,  1.4305, 1.1072}},  // 1: H1
        {1, {0.0, -1.4305, 1.1072}},  // 2: H2
    };
}

// STO-3G 基底。O の SP 殻は s 成分（l = 0）と p 成分（l = 1）の 2 シェルに分けて持つ
// 指数と係数は Basis Set Exchange（https://www.basissetexchange.org）の STO-3G データ版 1 の値
// 原論文：W. J. Hehre, R. F. Stewart, J. A. Pople, J. Chem. Phys. 51, 2657 (1969)
inline std::vector<HostShell> h2o_sto3g_shells()
{
    const std::vector<double> o1s{130.7093214, 23.80886605, 6.443608313};
    const std::vector<double> o2sp{5.033151319, 1.169596125, 0.3803889600};
    const std::vector<double> h1s{3.425250914, 0.6239137298, 0.1688554040};
    const std::vector<double> c1s{0.1543289673, 0.5353281423, 0.4446345422};
    return {
        {0, 0, false, o1s, c1s},                                                  // O 1s
        {0, 0, false, o2sp, {-0.09996722919, 0.3995128261, 0.7001154689}},       // O 2s
        {0, 1, false, o2sp, {0.1559162750, 0.6076837186, 0.3919573931}},         // O 2p
        {1, 0, false, h1s, c1s},                                                  // H1 1s
        {2, 0, false, h1s, c1s},                                                  // H2 1s
    };
}

// ホスト側のデータから BasisContext を作る。シェルの中心は属する原子の座標
inline libaoint::BasisContext make_context(const std::vector<HostAtom>& atoms,
                                           const std::vector<HostShell>& host_shells)
{
    std::vector<libaoint::Shell> shells;
    std::vector<int> shell2atom;
    shells.reserve(host_shells.size());
    shell2atom.reserve(host_shells.size());
    for (const HostShell& hs : host_shells) {
        shells.emplace_back(hs.alpha,
                            std::vector<libaoint::Shell::Contraction>{{hs.l, hs.pure, hs.coeff}},
                            atoms[hs.atom].xyz);
        shell2atom.push_back(hs.atom);
    }
    return libaoint::BasisContext(shells, shell2atom);
}

// 核引力の点電荷（原子番号と原子核の座標）。i 番目の電荷は i 番目の原子
inline std::vector<std::pair<double, std::array<double, 3>>> point_charges(
    const std::vector<HostAtom>& atoms)
{
    std::vector<std::pair<double, std::array<double, 3>>> charges;
    for (const HostAtom& a : atoms) {
        charges.push_back({static_cast<double>(a.Z), a.xyz});
    }
    return charges;
}
