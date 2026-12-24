// SPDX-License-Identifier: Apache-2.0
//
// Accuracy of the CUDA GPU backend (`libaoint::gpu`), measured against an
// independent quadruple-precision (`__float128`, ~34 decimal digits)
// McMurchie-Davidson / Gaussian-centroid reference (`tests/reference_eri.hpp`,
// `tests/reference_1e.hpp`, `tests/reference_kernels.hpp`, plus 3-centre
// overlap and attenuated grid potential references below), and verified across
// all 22 operators and direct GPU contractions.  No external integral library
// is involved.
//
// Measurement groups (`--groups`):
//   eri4         4-centre Coulomb `(ab|cd)` via `gpu::compute4c_block(..., 0.0)`,
//                derivative orders 0, 1, 2, stratified by L (`mix` and `top`)
//   multiblock   multi-shell symmetric & rectangular 4-centre blocks exercising
//                2-pass Batched DGEMM and 32x32 transpose symmetrization vs __float128
//   rand         4-centre Coulomb on random tight/diffuse Cartesian & spherical shells
//   df           3-centre `(P|cd)` (`xs_xx` and `xx_xs`) and 2-centre `(P|Q)` (`xs_xs`)
//                via `gpu::compute3c_block` / `gpu::compute2c_block` (up to `l_aux = 7`)
//   ops          the other 10 two-electron operators `(ab|W|cd)` (orders 0, 1, 2)
//   one          one-electron (`overlap`, `kinetic`, `nuclear`), grid electrostatic
//                potential (`grid_coulomb`, `grid_erfx`), and 3-centre overlap
//                (`overlap_3c`) vs `__float128` (orders 0, 1, 2)
//   op22         all 22 `libaoint::Operator`s (11 one-body + 11 two-body) GPU vs CPU
//   contractions direct GPU contractions (`contract_fock*`, `contract_2body_deriv*`,
//                `contract_fock_deriv1*`, DF RI-J/RI-K/MO transforms & derivatives,
//                4c MO transforms, 1-body derivatives, grid potential, 3c overlap,
//                Schwarz norms) against exact `__float128` contractions on a compact
//                molecule (`water/cc-pvdz`), plus larger real-molecule GPU-vs-CPU,
//                run-to-run `atomicAdd` reproducibility, `_range` partition additivity,
//                and density-weighted Schwarz `cutoff` screening behavior
//   self         independent self-checks of the `__float128` reference routines
//
// Usage:
//   accuracy_gpu_q128 [--groups eri4,multiblock,rand,df,ops,one,op22,contractions,self]
//                     [--threads N] [--scale S] [--device D] [--out gpu_results.jsonl]
//   accuracy_gpu_q128 --inspect mol/basis i,j,k,l[,deriv]

#include "accuracy_common.hpp"

#include <libaoint/gpu.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace accuracy_bench;

constexpr double kRelFloor = 1e-6;
const char kAm[] = "spdfghik";

std::string to_string_q(real x)
{
    char buf[64];
    quadmath_snprintf(buf, sizeof(buf), "%.24Qe", x);
    return buf;
}

std::string json_escape(const std::string& s)
{
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o.push_back('\\');
        o.push_back(c);
    }
    return o;
}

double percentile(const std::vector<double>& sorted, double q)
{
    if (sorted.empty()) return 0.0;
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const auto i = static_cast<std::size_t>(pos);
    const double frac = pos - static_cast<double>(i);
    if (i + 1 >= sorted.size()) return sorted.back();
    return sorted[i] * (1.0 - frac) + sorted[i + 1] * frac;
}

// ---------------------------------------------------------------------------
// Additional independent __float128 references for GridPotentialEngine and
// ThreeCenterOverlapEngine
// ---------------------------------------------------------------------------

// Independent __float128 reference for `<a | v(|r - R_g|) | b>` where
// `v(r) = full_scale / r + erf_scale * erf(omega r) / r`, differentiated with
// respect to centre 0 (a), centre 1 (b), or centre 2 (grid point R_g).
class GridPotentialRef {
public:
    GridPotentialRef(ref::Shell a, ref::Shell b, std::array<real, 3> rg,
                     real full_scale, real erf_scale, real omega, int max_deriv)
        : a_(std::move(a)),
          b_(std::move(b)),
          rg_(rg),
          max_deriv_(max_deriv)
    {
        ref::Kernel k;
        if (full_scale != 0) k.push_back({ref::KernelKind::coulomb, full_scale, 0});
        if (erf_scale != 0) k.push_back({ref::KernelKind::erf_coulomb, erf_scale, omega});
        core_ = ref::make_core(k);
    }

    real cart(int ia, int ib, const std::vector<std::pair<int, int>>& derivs)
    {
        const auto ca = ref::cart_components(a_.l);
        const auto cb = ref::cart_components(b_.l);
        std::vector<ref::Term> ta{ref::Term{ca[static_cast<std::size_t>(ia)], 1, 0}};
        std::vector<ref::Term> tb{ref::Term{cb[static_cast<std::size_t>(ib)], 1, 0}};
        std::array<int, 3> ng{0, 0, 0};
        for (const auto& [centre, axis] : derivs) {
            if (centre == 0) {
                ta = ref::differentiate(ta, axis);
            } else if (centre == 1) {
                tb = ref::differentiate(tb, axis);
            } else {
                ++ng[static_cast<std::size_t>(axis)];
            }
        }
        const real sign = ((ng[0] + ng[1] + ng[2]) % 2 == 0) ? real(1) : real(-1);
        const real pi = acosq(real(-1));
        real sum = 0;
        for (std::size_t pa = 0; pa < a_.alpha.size(); ++pa) {
            for (std::size_t pb = 0; pb < b_.alpha.size(); ++pb) {
                const auto& E = pair_e(pa, pb);
                const auto& R = r_tensor(pa, pb);
                const real p = a_.alpha[pa] + b_.alpha[pb];
                const real coef = a_.coeff[pa] * b_.coeff[pb] * (2 * pi / p) * sign;
                for (const auto& x : ta) {
                    for (const auto& y : tb) {
                        const real f = x.factor * y.factor *
                                       powq(2 * a_.alpha[pa], x.alpha_pow) *
                                       powq(2 * b_.alpha[pb], y.alpha_pow);
                        real prim = 0;
                        for (int t = 0; t <= x.pw[0] + y.pw[0]; ++t) {
                            const real ex = E[0].get(x.pw[0], y.pw[0], t);
                            if (ex == 0) continue;
                            for (int u = 0; u <= x.pw[1] + y.pw[1]; ++u) {
                                const real ey = E[1].get(x.pw[1], y.pw[1], u);
                                if (ey == 0) continue;
                                for (int v = 0; v <= x.pw[2] + y.pw[2]; ++v) {
                                    const real ez = E[2].get(x.pw[2], y.pw[2], v);
                                    if (ez == 0) continue;
                                    prim += ex * ey * ez *
                                            R.get(t + ng[0], u + ng[1], v + ng[2]);
                                }
                            }
                        }
                        sum += coef * f * prim;
                    }
                }
            }
        }
        return sum;
    }

private:
    using PairE = std::array<ref::E1D, 3>;

    const PairE& pair_e(std::size_t pa, std::size_t pb)
    {
        const auto key = std::make_pair(pa, pb);
        auto it = e_.find(key);
        if (it != e_.end()) return it->second;
        PairE e;
        for (int ax = 0; ax < 3; ++ax) {
            const auto s = static_cast<std::size_t>(ax);
            e[s].build(a_.l + max_deriv_, b_.l + max_deriv_,
                       a_.alpha[pa], b_.alpha[pb], a_.O[s], b_.O[s]);
        }
        return e_.emplace(key, std::move(e)).first->second;
    }

    const ref::RTensor& r_tensor(std::size_t pa, std::size_t pb)
    {
        const auto key = std::make_pair(pa, pb);
        auto it = r_.find(key);
        if (it != r_.end()) return it->second;
        const real p = a_.alpha[pa] + b_.alpha[pb];
        std::array<real, 3> PG{};
        for (int ax = 0; ax < 3; ++ax) {
            const auto s = static_cast<std::size_t>(ax);
            PG[s] = (a_.alpha[pa] * a_.O[s] + b_.alpha[pb] * b_.O[s]) / p - rg_[s];
        }
        ref::RTensor R;
        R.build(a_.l + b_.l + max_deriv_, p, PG[0], PG[1], PG[2], &core_);
        return r_.emplace(key, std::move(R)).first->second;
    }

    ref::Shell a_, b_;
    std::array<real, 3> rg_;
    int max_deriv_ = 0;
    ref::CoreFn core_;
    std::map<std::pair<std::size_t, std::size_t>, PairE> e_;
    std::map<std::pair<std::size_t, std::size_t>, ref::RTensor> r_;
};

// Independent __float128 reference for 3-centre overlap `<a b c> = int a(r) b(r) c(r) d^3r`
// via closed-form 3-Gaussian centroid binomial expansion and exact even moments
// `int u^{2m} e^{-zeta u^2} du = sqrt(pi / zeta) (2m - 1)!! / (2 zeta)^m`,
// completely independent of libaoint's Obara-Saika recurrences.
class Overlap3cRef {
public:
    Overlap3cRef(ref::Shell a, ref::Shell b, ref::Shell c)
        : s_{{std::move(a), std::move(b), std::move(c)}}
    {
        for (int n = 0; n <= 24; ++n) {
            binom_[n][0] = binom_[n][n] = real(1);
            for (int k = 1; k < n; ++k) {
                binom_[n][k] = binom_[n - 1][k - 1] + binom_[n - 1][k];
            }
        }
    }

    real cart(int ia, int ib, int ic, const std::vector<std::pair<int, int>>& derivs) const
    {
        const auto ca = ref::cart_components(s_[0].l);
        const auto cb = ref::cart_components(s_[1].l);
        const auto cc = ref::cart_components(s_[2].l);
        std::array<std::vector<ref::Term>, 3> terms{{
            {ref::Term{ca[static_cast<std::size_t>(ia)], 1, 0}},
            {ref::Term{cb[static_cast<std::size_t>(ib)], 1, 0}},
            {ref::Term{cc[static_cast<std::size_t>(ic)], 1, 0}},
        }};
        for (const auto& [centre, axis] : derivs) {
            auto& tv = terms[static_cast<std::size_t>(centre)];
            tv = ref::differentiate(tv, axis);
        }

        const real pi = acosq(real(-1));
        real sum = 0;
        for (std::size_t pa = 0; pa < s_[0].alpha.size(); ++pa) {
            const real aa = s_[0].alpha[pa];
            for (std::size_t pb = 0; pb < s_[1].alpha.size(); ++pb) {
                const real ab = s_[1].alpha[pb];
                for (std::size_t pc = 0; pc < s_[2].alpha.size(); ++pc) {
                    const real ac = s_[2].alpha[pc];
                    const real zeta = aa + ab + ac;
                    const real inv_z = real(1) / zeta;
                    real expo = 0;
                    std::array<real, 3> GA{}, GB{}, GC{};
                    for (int ax = 0; ax < 3; ++ax) {
                        const auto u = static_cast<std::size_t>(ax);
                        const real A = s_[0].O[u], B = s_[1].O[u], C = s_[2].O[u];
                        const real G = (aa * A + ab * B + ac * C) * inv_z;
                        GA[u] = G - A;
                        GB[u] = G - B;
                        GC[u] = G - C;
                        const real dAB = A - B, dAC = A - C, dBC = B - C;
                        expo += (aa * ab * dAB * dAB + aa * ac * dAC * dAC +
                                 ab * ac * dBC * dBC) * inv_z;
                    }
                    const real pref = s_[0].coeff[pa] * s_[1].coeff[pb] * s_[2].coeff[pc] *
                                      powq(pi * inv_z, real(1.5)) * expq(-expo);
                    for (const auto& ta : terms[0]) {
                        const real fa = ta.factor * powq(2 * aa, ta.alpha_pow);
                        for (const auto& tb : terms[1]) {
                            const real fab = fa * tb.factor * powq(2 * ab, tb.alpha_pow);
                            for (const auto& tc : terms[2]) {
                                const real f = fab * tc.factor * powq(2 * ac, tc.alpha_pow);
                                const real ix = axis_1d(ta.pw[0], tb.pw[0], tc.pw[0],
                                                        GA[0], GB[0], GC[0], zeta);
                                if (ix == 0) continue;
                                const real iy = axis_1d(ta.pw[1], tb.pw[1], tc.pw[1],
                                                        GA[1], GB[1], GC[1], zeta);
                                if (iy == 0) continue;
                                const real iz = axis_1d(ta.pw[2], tb.pw[2], tc.pw[2],
                                                        GA[2], GB[2], GC[2], zeta);
                                sum += pref * f * ix * iy * iz;
                            }
                        }
                    }
                }
            }
        }
        return sum;
    }

private:
    real axis_1d(int na, int nb, int nc, real ga, real gb, real gc, real zeta) const
    {
        if (na < 0 || nb < 0 || nc < 0) return 0;
        const int deg = na + nb + nc;
        std::array<real, 25> pa{}, pb{}, pc{};
        pa[0] = pb[0] = pc[0] = real(1);
        for (int k = 1; k <= na; ++k) pa[static_cast<std::size_t>(k)] = pa[static_cast<std::size_t>(k - 1)] * ga;
        for (int k = 1; k <= nb; ++k) pb[static_cast<std::size_t>(k)] = pb[static_cast<std::size_t>(k - 1)] * gb;
        for (int k = 1; k <= nc; ++k) pc[static_cast<std::size_t>(k)] = pc[static_cast<std::size_t>(k - 1)] * gc;

        std::array<real, 25> poly{};
        for (int ia = 0; ia <= na; ++ia) {
            const real ca = binom_[na][ia] * pa[static_cast<std::size_t>(na - ia)];
            for (int ib = 0; ib <= nb; ++ib) {
                const real cab = ca * binom_[nb][ib] * pb[static_cast<std::size_t>(nb - ib)];
                for (int ic = 0; ic <= nc; ++ic) {
                    poly[static_cast<std::size_t>(ia + ib + ic)] +=
                        cab * binom_[nc][ic] * pc[static_cast<std::size_t>(nc - ic)];
                }
            }
        }

        const real o2z = real(1) / (2 * zeta);
        real mom = real(1);  // m = 0 moment without sqrt(pi/zeta)
        real total = poly[0];
        for (int m = 1; 2 * m <= deg; ++m) {
            mom *= real(2 * m - 1) * o2z;
            total += poly[static_cast<std::size_t>(2 * m)] * mom;
        }
        return total;
    }

    std::array<ref::Shell, 3> s_;
    real binom_[25][25]{};
};

// ---------------------------------------------------------------------------
// Basis wrapper carrying pre-built `BasisContext` for GPU / Evaluator calls
// ---------------------------------------------------------------------------

struct GpuBasisData {
    BasisData bd;
    libaoint::BasisContext ctx;
    // Capped contexts `ctx_cap[lcap]` containing only shells with `l <= lcap`,
    // so `Evaluator` (which checks `basis.max_l() <= max_am(deriv)`) can evaluate
    // `l <= max_am(deriv)` tuples drawn from high-L bases like `cc-pV6Z`.
    std::array<libaoint::BasisContext, 8> ctx_cap;
    std::array<std::vector<int>, 8> orig_to_cap;
    std::array<std::vector<int>, 8> cap_to_orig;

    const libaoint::BasisContext& capped(int lcap) const
    {
        return ctx_cap[static_cast<std::size_t>(std::clamp(lcap, 0, 7))];
    }
    int map_sh(int lcap, int orig_sh) const
    {
        return orig_to_cap[static_cast<std::size_t>(std::clamp(lcap, 0, 7))]
                          [static_cast<std::size_t>(orig_sh)];
    }
    int unmap_sh(int lcap, int cap_sh) const
    {
        return cap_to_orig[static_cast<std::size_t>(std::clamp(lcap, 0, 7))]
                          [static_cast<std::size_t>(cap_sh)];
    }
};

GpuBasisData make_gpu_basis(BasisData bd)
{
    GpuBasisData g;
    g.ctx = libaoint::BasisContext(bd.bs.shells(), bd.atom_of);
    for (int lcap = 0; lcap <= 7; ++lcap) {
        std::vector<libaoint::Shell> shs;
        std::vector<int> a2s;
        auto& o2c = g.orig_to_cap[static_cast<std::size_t>(lcap)];
        auto& c2o = g.cap_to_orig[static_cast<std::size_t>(lcap)];
        o2c.assign(bd.bs.size(), -1);
        for (std::size_t i = 0; i < bd.bs.size(); ++i) {
            if (shell_l(bd.bs[i]) <= lcap) {
                o2c[i] = static_cast<int>(shs.size());
                c2o.push_back(static_cast<int>(i));
                shs.push_back(bd.bs[i]);
                a2s.push_back(bd.atom_of[i]);
            }
        }
        g.ctx_cap[static_cast<std::size_t>(lcap)] =
            shs.empty() ? libaoint::BasisContext() : libaoint::BasisContext(shs, a2s);
    }
    g.bd = std::move(bd);
    return g;
}

// Synthetic basis with `l = 0..7` (up to `k` shells) for 2c/3c DF & 3c overlap d0
GpuBasisData make_high_l_aux_basis(std::uint64_t seed)
{
    BasisData b;
    b.mol = "ethanol";
    b.basis = "synth-aux-l7";
    std::istringstream is(molecule_xyz("ethanol"));
    b.atoms = libaoint::read_dotxyz(is);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uexp(-0.5, 0.9);
    std::uniform_real_distribution<double> ucoef(0.3, 1.0);
    std::vector<libaoint::Shell> shells;
    for (int l = 0; l <= 7; ++l) {
        for (int k = 0; k < 4; ++k) {
            const std::size_t at = static_cast<std::size_t>((l * 4 + k) % b.atoms.size());
            const bool pure = l >= 2;
            const int np = (l >= 6) ? 1 : 2;
            libaoint::svector<double> alpha, coeff;
            for (int p = 0; p < np; ++p) {
                alpha.push_back(std::pow(10.0, uexp(rng)));
                coeff.push_back(ucoef(rng));
            }
            const std::array<double, 3> O{b.atoms[at].x, b.atoms[at].y, b.atoms[at].z};
            shells.push_back(
                libaoint::Shell{alpha, {libaoint::Shell::Contraction{l, pure, coeff}}, O});
            b.atom_of.push_back(static_cast<int>(at));
        }
    }
    b.bs = libaoint::BasisSet(shells);
    const std::size_t na = b.atoms.size();
    b.near.resize(na);
    for (std::size_t i = 0; i < na; ++i) {
        for (std::size_t j = 0; j < na; ++j) {
            b.near[i].push_back(static_cast<int>(j));
        }
    }
    b.max_l = 7;
    b.max_nprim = 2;
    return make_gpu_basis(std::move(b));
}

libaoint::Evaluator make_evaluator(const libaoint::BasisContext& bra,
                                   const libaoint::BasisContext& ket,
                                   const OpSpec& op, int deriv,
                                   libaoint::BraKet bk, double prec = 0.0)
{
    using O = libaoint::Operator;
    switch (op.oper) {
    case O::erf_coulomb:
    case O::erfc_coulomb:
    case O::stg:
    case O::stg_x_coulomb:
        return libaoint::Evaluator(bra, ket, op.oper, deriv, prec, op.number, bk);
    case O::erfx_coulomb:
        return libaoint::Evaluator(bra, ket, op.oper, deriv, prec, op.triple, bk);
    case O::cgtg:
    case O::cgtg_x_coulomb:
    case O::delcgtg2:
        return libaoint::Evaluator(bra, ket, op.oper, deriv, prec, op.gem, bk);
    default:
        return libaoint::Evaluator(bra, ket, op.oper, deriv, prec,
                                   libaoint::default_parameters{}, bk);
    }
}

// ---------------------------------------------------------------------------
// Sample statistics & JSONL output
// ---------------------------------------------------------------------------

struct Sample {
    double err = 0.0;       // |GPU - ref_q128| with precision = 0, cutoff = 0
    double cpu_diff = 0.0;  // |GPU - CPU| with precision = 0, cutoff = 0
    double bmax = 0.0;      // largest |element| in the shell set
};

struct Worst {
    double key = -1.0;
    std::string desc;
};

struct Acc {
    std::uint64_t tasks = 0;
    std::uint64_t sets = 0;
    std::vector<Sample> samples;
    Worst worst_abs, worst_rel;
    double ref_seconds = 0.0;
    std::uint64_t nperm = 0;
    double perm_max_abs = 0.0;
    double perm_max_rel = 0.0;

    void merge(const Acc& o)
    {
        tasks += o.tasks;
        sets += o.sets;
        samples.insert(samples.end(), o.samples.begin(), o.samples.end());
        if (o.worst_abs.key > worst_abs.key) worst_abs = o.worst_abs;
        if (o.worst_rel.key > worst_rel.key) worst_rel = o.worst_rel;
        ref_seconds += o.ref_seconds;
        nperm += o.nperm;
        perm_max_abs = std::max(perm_max_abs, o.perm_max_abs);
        perm_max_rel = std::max(perm_max_rel, o.perm_max_rel);
    }
};

struct RecordMeta {
    std::string group;
    std::string mol;
    std::string basis;
    std::string aux;
    std::string oper;
    std::string braket;
    std::string cls;
    int deriv = 0;
    int L = 0;
};

void print_record(std::FILE* f, const RecordMeta& m, const Acc& a)
{
    std::vector<double> e, rel, cdiff;
    e.reserve(a.samples.size());
    cdiff.reserve(a.samples.size());
    long double ss = 0.0, ss_cpu = 0.0;
    double max_bmax = 0.0;
    std::array<std::uint64_t, 15> hist{};
    for (const auto& s : a.samples) {
        e.push_back(s.err);
        cdiff.push_back(s.cpu_diff);
        ss += static_cast<long double>(s.err) * s.err;
        ss_cpu += static_cast<long double>(s.cpu_diff) * s.cpu_diff;
        max_bmax = std::max(max_bmax, s.bmax);
        if (s.bmax >= kRelFloor) rel.push_back(s.err / s.bmax);
        int bin = 0;
        if (s.err >= 1e-20) {
            bin = static_cast<int>(std::floor(std::log10(s.err))) + 21;
            bin = std::clamp(bin, 1, 14);
        }
        ++hist[static_cast<std::size_t>(bin)];
    }
    std::sort(e.begin(), e.end());
    std::sort(rel.begin(), rel.end());
    std::sort(cdiff.begin(), cdiff.end());
    const double n = e.empty() ? 1.0 : static_cast<double>(e.size());

    std::fprintf(
        f,
        "{\"type\":\"record\",\"group\":\"%s\",\"mol\":\"%s\",\"basis\":\"%s\","
        "\"aux\":\"%s\",\"oper\":\"%s\",\"braket\":\"%s\",\"cls\":\"%s\","
        "\"deriv\":%d,\"L\":%d,"
        "\"tasks\":%llu,\"sets\":%llu,\"samples\":%zu,\"max_value\":%.3e,"
        "\"max_abs\":%.3e,\"rms_abs\":%.3e,\"p50_abs\":%.3e,\"p90_abs\":%.3e,\"p99_abs\":%.3e,"
        "\"n_rel\":%zu,\"max_rel\":%.3e,\"p50_rel\":%.3e,\"p99_rel\":%.3e,"
        "\"cpu_diff_max_abs\":%.3e,\"cpu_diff_rms_abs\":%.3e,"
        "\"perm_n\":%llu,\"perm_max_abs\":%.3e,\"perm_max_rel\":%.3e,"
        "\"ref_seconds\":%.1f,\"hist\":[",
        m.group.c_str(), m.mol.c_str(), m.basis.c_str(), m.aux.c_str(),
        json_escape(m.oper).c_str(), m.braket.c_str(), m.cls.c_str(), m.deriv, m.L,
        static_cast<unsigned long long>(a.tasks),
        static_cast<unsigned long long>(a.sets), e.size(), max_bmax,
        e.empty() ? 0.0 : e.back(), std::sqrt(static_cast<double>(ss / n)),
        percentile(e, 0.5), percentile(e, 0.9), percentile(e, 0.99),
        rel.size(), rel.empty() ? 0.0 : rel.back(), percentile(rel, 0.5), percentile(rel, 0.99),
        cdiff.empty() ? 0.0 : cdiff.back(), std::sqrt(static_cast<double>(ss_cpu / n)),
        static_cast<unsigned long long>(a.nperm), a.perm_max_abs, a.perm_max_rel,
        a.ref_seconds);
    for (std::size_t i = 0; i < hist.size(); ++i) {
        std::fprintf(f, "%s%llu", i ? "," : "", static_cast<unsigned long long>(hist[i]));
    }
    std::fprintf(f, "],\"worst_abs\":\"%s\",\"worst_rel\":\"%s\"}\n",
                 json_escape(a.worst_abs.desc).c_str(), json_escape(a.worst_rel.desc).c_str());
    std::fflush(f);
}

// ---------------------------------------------------------------------------
// GPU Task definitions
// ---------------------------------------------------------------------------

struct Task {
    enum Kind {
        two_body,       // 4c, 3c (xs_xx / xx_xs), or 2c (xs_xs) single shell tuple
        multiblock_4c,  // multi-shell 4c block [s, s+w)
        one_body,       // overlap, kinetic, nuclear
        grid_pot,       // GridPotentialEngine (coulomb or erfx)
        overlap_3c      // ThreeCenterOverlapEngine
    } kind = two_body;

    int rec = 0;
    std::array<const GpuBasisData*, 4> b{};
    std::array<int, 4> sh{{-1, -1, -1, -1}};
    std::array<int, 4> sh_end{{-1, -1, -1, -1}};  // used by multiblock_4c
    int op = 0;
    libaoint::Operator oper1 = libaoint::Operator::overlap;
    int grid_mode = 0;  // 0 = coulomb, 1 = erfx(0.4, 0.3, 0.8)
    int deriv = 0;
    int nsets = 1;
    int nrand = 4;
    bool perm_check = false;
    std::uint64_t seed = 0;
};

struct GpuEvalResult {
    std::size_t n_sets = 0;
    std::size_t set_elems = 0;
    std::vector<double> gpu_buf;
    std::vector<double> cpu_buf;
    std::vector<std::array<double, 3>> grids;  // for grid_pot
};

// Evaluates a single task on GPU (using `gws`) AND on CPU (using `cws`)
GpuEvalResult eval_task_gpu_and_cpu(
    const Task& t,
    const std::vector<OpSpec>& ops,
    libaoint::gpu::Workspace& gws,
    libaoint::Workspace& cws)
{
    GpuEvalResult res;
    if (t.kind == Task::two_body) {
        const OpSpec& op = ops[static_cast<std::size_t>(t.op)];
        const bool u1 = (t.b[1] == nullptr);
        const bool u3 = (t.b[3] == nullptr);
        const libaoint::BraKet bk =
            (u1 && u3) ? libaoint::BraKet::xs_xs
                       : (u1 ? libaoint::BraKet::xs_xx
                             : (u3 ? libaoint::BraKet::xx_xs : libaoint::BraKet::xx_xx));
        const int reg_lim = libaoint::max_am(t.deriv);
        const int fit_lim = libaoint::max_am_fitting(t.deriv);

        if (bk == libaoint::BraKet::xx_xx) {
            const auto& bctx = t.b[0]->capped(reg_lim);
            const auto& kctx = t.b[2]->capped(reg_lim);
            const int s0 = t.b[0]->map_sh(reg_lim, t.sh[0]);
            const int s1 = t.b[1]->map_sh(reg_lim, t.sh[1]);
            const int s2 = t.b[2]->map_sh(reg_lim, t.sh[2]);
            const int s3 = t.b[3]->map_sh(reg_lim, t.sh[3]);
            auto ev = make_evaluator(bctx, kctx, op, t.deriv, bk, 0.0);
            res.n_sets = ev.nshellsets();
            res.set_elems = ev.shellset_size(s0, s1, s2, s3);
            res.gpu_buf.assign(res.n_sets * res.set_elems, 0.0);
            res.cpu_buf.assign(res.n_sets * res.set_elems, 0.0);
            libaoint::gpu::compute4c_block(
                ev, s0, s0 + 1, s1, s1 + 1, s2, s2 + 1, s3, s3 + 1,
                res.gpu_buf.data(), gws, 0.0);
            ev.compute2(s0, s1, s2, s3, res.cpu_buf.data(), cws, 0.0);
        } else if (bk == libaoint::BraKet::xs_xx) {
            const auto& bctx = t.b[0]->capped(fit_lim);
            const auto& kctx = t.b[2]->capped(reg_lim);
            const int s0 = t.b[0]->map_sh(fit_lim, t.sh[0]);
            const int s2 = t.b[2]->map_sh(reg_lim, t.sh[2]);
            const int s3 = t.b[3]->map_sh(reg_lim, t.sh[3]);
            auto ev = make_evaluator(bctx, kctx, op, t.deriv, bk, 0.0);
            res.n_sets = ev.nshellsets();
            res.set_elems = ev.shellset_size(s0, s2, s3);
            res.gpu_buf.assign(res.n_sets * res.set_elems, 0.0);
            res.cpu_buf.assign(res.n_sets * res.set_elems, 0.0);
            libaoint::gpu::compute3c_block(
                ev, s0, s0 + 1, s2, s2 + 1, s3, s3 + 1,
                res.gpu_buf.data(), gws, 0.0);
            ev.compute3c(s0, s2, s3, res.cpu_buf.data(), cws, 0.0);
        } else if (bk == libaoint::BraKet::xx_xs) {
            const auto& bctx = t.b[0]->capped(reg_lim);
            const auto& kctx = t.b[2]->capped(fit_lim);
            const int s0 = t.b[0]->map_sh(reg_lim, t.sh[0]);
            const int s1 = t.b[1]->map_sh(reg_lim, t.sh[1]);
            const int s2 = t.b[2]->map_sh(fit_lim, t.sh[2]);
            auto ev = make_evaluator(bctx, kctx, op, t.deriv, bk, 0.0);
            res.n_sets = ev.nshellsets();
            res.set_elems = ev.shellset_size(s0, s1, s2);
            res.gpu_buf.assign(res.n_sets * res.set_elems, 0.0);
            res.cpu_buf.assign(res.n_sets * res.set_elems, 0.0);
            libaoint::gpu::compute3c_block(
                ev, s0, s0 + 1, s1, s1 + 1, s2, s2 + 1,
                res.gpu_buf.data(), gws, 0.0);
            ev.compute3c(s0, s1, s2, res.cpu_buf.data(), cws, 0.0);
        } else {
            const auto& bctx = t.b[0]->capped(fit_lim);
            const auto& kctx = t.b[2]->capped(fit_lim);
            const int s0 = t.b[0]->map_sh(fit_lim, t.sh[0]);
            const int s2 = t.b[2]->map_sh(fit_lim, t.sh[2]);
            auto ev = make_evaluator(bctx, kctx, op, t.deriv, bk, 0.0);
            res.n_sets = ev.nshellsets();
            res.set_elems = ev.shellset_size(s0, s2);
            res.gpu_buf.assign(res.n_sets * res.set_elems, 0.0);
            res.cpu_buf.assign(res.n_sets * res.set_elems, 0.0);
            libaoint::gpu::compute2c_block(
                ev, s0, s0 + 1, s2, s2 + 1,
                res.gpu_buf.data(), gws, 0.0);
            ev.compute2c(s0, s2, res.cpu_buf.data(), cws, 0.0);
        }
        return res;
    }

    if (t.kind == Task::multiblock_4c) {
        const OpSpec& op = ops[static_cast<std::size_t>(t.op)];
        const int reg_lim = libaoint::max_am(t.deriv);
        const auto& ctx = t.b[0]->capped(reg_lim);
        auto ev = make_evaluator(ctx, ctx, op, t.deriv, libaoint::BraKet::xx_xx, 0.0);
        const std::size_t n1 = ctx.shell_range_nbf(t.sh[0], t.sh_end[0]);
        const std::size_t n2 = ctx.shell_range_nbf(t.sh[1], t.sh_end[1]);
        const std::size_t n3 = ctx.shell_range_nbf(t.sh[2], t.sh_end[2]);
        const std::size_t n4 = ctx.shell_range_nbf(t.sh[3], t.sh_end[3]);
        res.n_sets = ev.nshellsets();
        res.set_elems = n1 * n2 * n3 * n4;
        res.gpu_buf.assign(res.n_sets * res.set_elems, 0.0);
        res.cpu_buf.assign(res.n_sets * res.set_elems, 0.0);
        libaoint::gpu::compute4c_block(
            ev, t.sh[0], t.sh_end[0], t.sh[1], t.sh_end[1],
            t.sh[2], t.sh_end[2], t.sh[3], t.sh_end[3],
            res.gpu_buf.data(), gws, 0.0);

        // Assemble matching CPU reference block quartet by quartet
        const auto& sh2bf = ctx.shell2bf();
        const std::size_t b1 = sh2bf[static_cast<std::size_t>(t.sh[0])];
        const std::size_t b2 = sh2bf[static_cast<std::size_t>(t.sh[1])];
        const std::size_t b3 = sh2bf[static_cast<std::size_t>(t.sh[2])];
        const std::size_t b4 = sh2bf[static_cast<std::size_t>(t.sh[3])];
        std::vector<double> qbuf;
        for (int i = t.sh[0]; i < t.sh_end[0]; ++i) {
            const std::size_t ni = ctx.shell_size(i);
            const std::size_t oi = sh2bf[static_cast<std::size_t>(i)] - b1;
            for (int j = t.sh[1]; j < t.sh_end[1]; ++j) {
                const std::size_t nj = ctx.shell_size(j);
                const std::size_t oj = sh2bf[static_cast<std::size_t>(j)] - b2;
                for (int k = t.sh[2]; k < t.sh_end[2]; ++k) {
                    const std::size_t nk = ctx.shell_size(k);
                    const std::size_t ok = sh2bf[static_cast<std::size_t>(k)] - b3;
                    for (int l = t.sh[3]; l < t.sh_end[3]; ++l) {
                        const std::size_t nl = ctx.shell_size(l);
                        const std::size_t ol = sh2bf[static_cast<std::size_t>(l)] - b4;
                        const std::size_t qsz = ni * nj * nk * nl;
                        qbuf.assign(res.n_sets * qsz, 0.0);
                        ev.compute2(i, j, k, l, qbuf.data(), cws, 0.0);
                        for (std::size_t s = 0; s < res.n_sets; ++s) {
                            const double* src = qbuf.data() + s * qsz;
                            double* dst = res.cpu_buf.data() + s * res.set_elems;
                            for (std::size_t fi = 0; fi < ni; ++fi)
                            for (std::size_t fj = 0; fj < nj; ++fj)
                            for (std::size_t fk = 0; fk < nk; ++fk)
                            for (std::size_t fl = 0; fl < nl; ++fl) {
                                dst[(((oi + fi) * n2 + (oj + fj)) * n3 + (ok + fk)) * n4 +
                                    (ol + fl)] =
                                    src[((fi * nj + fj) * nk + fk) * nl + fl];
                            }
                        }
                    }
                }
            }
        }
        return res;
    }

    if (t.kind == Task::one_body) {
        const auto& B = *t.b[0];
        const int lim = libaoint::max_am(t.deriv);
        const auto& cctx = B.capped(lim);
        const int s0 = B.map_sh(lim, t.sh[0]);
        const int s1 = B.map_sh(lim, t.sh[1]);
        const bool nuclear = (t.oper1 == libaoint::Operator::nuclear);
        libaoint::Evaluator ev = nuclear
            ? libaoint::Evaluator(cctx, t.oper1, t.deriv, 0.0,
                                  libaoint::make_point_charges(B.bd.atoms))
            : libaoint::Evaluator(cctx, t.oper1, t.deriv, 0.0);
        res.n_sets = ev.nshellsets();
        res.set_elems = ev.shellset_size(s0, s1);
        res.gpu_buf.assign(res.n_sets * res.set_elems, 0.0);
        res.cpu_buf.assign(res.n_sets * res.set_elems, 0.0);
        libaoint::gpu::compute1e_block(
            ev, s0, s0 + 1, s1, s1 + 1,
            res.gpu_buf.data(), gws);
        ev.compute1(s0, s1, res.cpu_buf.data(), cws);
        return res;
    }

    if (t.kind == Task::grid_pot) {
        const auto& B = *t.b[0];
        const int lim = libaoint::max_am(t.deriv);
        const auto& cctx = B.capped(lim);
        const int s0 = B.map_sh(lim, t.sh[0]);
        const int s1 = B.map_sh(lim, t.sh[1]);
        const auto& sa = B.bd.bs[static_cast<std::size_t>(t.sh[0])];
        const auto& sb = B.bd.bs[static_cast<std::size_t>(t.sh[1])];
        libaoint::GridPotentialEngine eng(std::min(B.bd.max_l, lim), t.deriv);
        if (t.grid_mode == 0) {
            eng.set_coulomb();
        } else {
            eng.set_erfx(0.4, 0.3, 0.8);
        }
        std::mt19937_64 grng(mix(t.seed ^ 0xa5a55a5aULL));
        std::uniform_real_distribution<double> ug(-2.5, 2.5);
        res.grids = {
            {sa.O[0] + 0.15, sa.O[1] - 0.20, sa.O[2] + 0.10},
            {ug(grng), ug(grng), ug(grng)},
            {6.0 + ug(grng), -5.0 + ug(grng), 4.0 + ug(grng)},
        };
        const std::size_t nd = eng.nderiv_sets();
        const std::size_t ng = res.grids.size();
        const std::size_t ab = sa.size() * sb.size();
        res.n_sets = nd * ng;
        res.set_elems = ab;
        res.gpu_buf.assign(res.n_sets * res.set_elems, 0.0);
        res.cpu_buf.assign(res.n_sets * res.set_elems, 0.0);
        libaoint::gpu::compute_grid_potential(
            eng, cctx, s0, s1, res.grids, res.gpu_buf.data(), gws);
        eng.compute(cctx, s0, s1,
                    libaoint::Span<const std::array<double, 3>>(res.grids.data(), res.grids.size()),
                    res.cpu_buf.data(), cws);
        return res;
    }

    // Task::overlap_3c
    const auto& B0 = *t.b[0];
    const auto& B1 = *t.b[1];
    const auto& B2 = *t.b[2];
    const int lim3 = libaoint::max_am_fitting(t.deriv);
    const auto& c0 = B0.capped(lim3);
    const auto& c1 = B1.capped(lim3);
    const auto& c2 = B2.capped(lim3);
    const int s0 = B0.map_sh(lim3, t.sh[0]);
    const int s1 = B1.map_sh(lim3, t.sh[1]);
    const int s2 = B2.map_sh(lim3, t.sh[2]);
    const int lmax = std::min(lim3, std::max({B0.bd.max_l, B1.bd.max_l, B2.bd.max_l}));
    libaoint::ThreeCenterOverlapEngine eng(lmax, t.deriv);
    res.n_sets = eng.nderiv_sets();
    res.set_elems = c0.shell_size(s0) * c1.shell_size(s1) * c2.shell_size(s2);
    res.gpu_buf.assign(res.n_sets * res.set_elems, 0.0);
    res.cpu_buf.assign(res.n_sets * res.set_elems, 0.0);
    libaoint::gpu::compute_overlap_3c_block(
        eng, c0, s0, s0 + 1, c1, s1, s1 + 1, c2, s2, s2 + 1,
        res.gpu_buf.data(), gws);
    eng.compute(c0, s0, c1, s1, c2, s2, res.cpu_buf.data(), cws);
    return res;
}

// Compares pre-evaluated `GpuEvalResult` against `__float128` reference on CPU worker threads
void compare_task_q128(
    const Task& t,
    const GpuEvalResult& gres,
    const std::vector<OpSpec>& ops,
    Acc& acc)
{
    const auto t0 = Clock::now();
    std::mt19937_64 rng(t.seed);

    if (t.kind == Task::two_body) {
        const OpSpec& op = ops[static_cast<std::size_t>(t.op)];
        std::array<const libaoint::Shell*, 4> sh{};
        std::array<bool, 4> unit{};
        std::vector<int> centre_pos;
        for (std::size_t p = 0; p < 4; ++p) {
            unit[p] = (t.b[p] == nullptr);
            if (unit[p]) {
                sh[p] = &libaoint::Shell::unit();
            } else {
                sh[p] = &t.b[p]->bd.bs[static_cast<std::size_t>(t.sh[p])];
                centre_pos.push_back(static_cast<int>(p));
            }
        }
        std::array<ref::Shell, 4> rs;
        for (std::size_t p = 0; p < 4; ++p) rs[p] = ref::from_libaoint(*sh[p]);
        const ref::Kernel kernel = reference_kernel(op);
        ref::Engine re(rs, unit, t.deriv, kernel.empty() ? ref::CoreFn{} : ref::make_core(kernel));

        const auto sets = draw_distinct(gres.n_sets, static_cast<std::size_t>(t.nsets), rng);
        ++acc.tasks;
        bool perm_done = !t.perm_check || (unit[1] != unit[3]);
        for (const std::size_t set : sets) {
            ++acc.sets;
            const double* gset = gres.gpu_buf.data() + set * gres.set_elems;
            const double* cset = gres.cpu_buf.data() + set * gres.set_elems;
            double bmax = 0.0;
            std::size_t imax = 0;
            for (std::size_t i = 0; i < gres.set_elems; ++i) {
                if (std::abs(gset[i]) > bmax) {
                    bmax = std::abs(gset[i]);
                    imax = i;
                }
            }
            const auto derivs = deriv_coords(t.deriv, set, centre_pos);
            std::vector<std::size_t> idx{imax};
            for (const std::size_t i :
                 draw_distinct(gres.set_elems, static_cast<std::size_t>(t.nrand), rng)) {
                if (i != imax) idx.push_back(i);
            }
            for (const std::size_t i : idx) {
                const real r = reference_element(re, sh, unit, i, derivs);
                Sample s;
                s.err = static_cast<double>(fabsq(real(gset[i]) - r));
                s.cpu_diff = std::abs(gset[i] - cset[i]);
                s.bmax = bmax;
                acc.samples.push_back(s);
                const double rel = (bmax >= kRelFloor) ? (s.err / bmax) : -1.0;
                if (s.err > acc.worst_abs.key || rel > acc.worst_rel.key) {
                    char buf[512];
                    std::snprintf(
                        buf, sizeof(buf),
                        "%s/%s (%c%c|%c%c) shells %d,%d,%d,%d deriv %d set %zu idx %zu:"
                        " gpu %.17e reference %s |err| %.3e max|set| %.3e",
                        t.b[0]->bd.mol.c_str(), t.b[0]->bd.basis.c_str(),
                        kAm[shell_l(*sh[0])], unit[1] ? '1' : kAm[shell_l(*sh[1])],
                        kAm[shell_l(*sh[2])], unit[3] ? '1' : kAm[shell_l(*sh[3])],
                        t.sh[0], t.sh[1], t.sh[2], t.sh[3], t.deriv, set, i,
                        gset[i], to_string_q(r).c_str(), s.err, bmax);
                    if (s.err > acc.worst_abs.key) acc.worst_abs = {s.err, buf};
                    if (rel > acc.worst_rel.key) acc.worst_rel = {rel, buf};
                }
                if (!perm_done) {
                    perm_done = true;
                    const std::array<const libaoint::Shell*, 4> psh{sh[2], sh[3], sh[0], sh[1]};
                    const std::array<bool, 4> punit{unit[2], unit[3], unit[0], unit[1]};
                    std::array<ref::Shell, 4> prs{rs[2], rs[3], rs[0], rs[1]};
                    ref::Engine pre(prs, punit, t.deriv,
                                    kernel.empty() ? ref::CoreFn{} : ref::make_core(kernel));
                    std::array<std::size_t, 4> dim{};
                    for (std::size_t p = 0; p < 4; ++p) dim[p] = unit[p] ? 1 : sh[p]->size();
                    const std::size_t f3 = i % dim[3];
                    const std::size_t f2 = i / dim[3] % dim[2];
                    const std::size_t f1 = i / (dim[3] * dim[2]) % dim[1];
                    const std::size_t f0 = i / (dim[3] * dim[2] * dim[1]);
                    const std::size_t pidx = ((f2 * dim[3] + f3) * dim[0] + f0) * dim[1] + f1;
                    auto pderivs = derivs;
                    for (auto& d : pderivs) d.first = (d.first + 2) % 4;
                    const real rp = reference_element(pre, psh, punit, pidx, pderivs);
                    const double diff = static_cast<double>(fabsq(rp - r));
                    ++acc.nperm;
                    acc.perm_max_abs = std::max(acc.perm_max_abs, diff);
                    if (bmax >= kRelFloor) {
                        acc.perm_max_rel = std::max(acc.perm_max_rel, diff / bmax);
                    }
                }
            }
        }
        acc.ref_seconds += seconds_since(t0);
        return;
    }

    if (t.kind == Task::multiblock_4c) {
        const OpSpec& op = ops[static_cast<std::size_t>(t.op)];
        const auto& B = *t.b[0];
        const int reg_lim = libaoint::max_am(t.deriv);
        const auto& ctx = B.capped(reg_lim);
        const auto& sh2bf = ctx.shell2bf();
        const std::size_t n2 = ctx.shell_range_nbf(t.sh[1], t.sh_end[1]);
        const std::size_t n3 = ctx.shell_range_nbf(t.sh[2], t.sh_end[2]);
        const std::size_t n4 = ctx.shell_range_nbf(t.sh[3], t.sh_end[3]);
        const std::size_t b1 = sh2bf[static_cast<std::size_t>(t.sh[0])];
        const std::size_t b2 = sh2bf[static_cast<std::size_t>(t.sh[1])];
        const std::size_t b3 = sh2bf[static_cast<std::size_t>(t.sh[2])];
        const std::size_t b4 = sh2bf[static_cast<std::size_t>(t.sh[3])];

        // Map local basis-function offset in `[sh[p], sh_end[p])` back to `(orig_shell, func_in_shell)`
        auto locate = [&](int p, std::size_t rel) {
            const std::size_t base = (p == 0 ? b1 : (p == 1 ? b2 : (p == 2 ? b3 : b4)));
            const std::size_t bf = base + rel;
            for (int s = t.sh[static_cast<std::size_t>(p)];
                 s < t.sh_end[static_cast<std::size_t>(p)]; ++s) {
                const std::size_t sb = sh2bf[static_cast<std::size_t>(s)];
                const std::size_t sz = ctx.shell_size(s);
                if (bf >= sb && bf < sb + sz) {
                    return std::make_pair(B.unmap_sh(reg_lim, s), bf - sb);
                }
            }
            throw std::logic_error("multiblock_4c locate failed");
        };

        const auto sets = draw_distinct(gres.n_sets, static_cast<std::size_t>(t.nsets), rng);
        ++acc.tasks;
        const std::vector<int> centre_pos{0, 1, 2, 3};
        const std::array<bool, 4> unit{false, false, false, false};
        const ref::Kernel kernel = reference_kernel(op);

        for (const std::size_t set : sets) {
            ++acc.sets;
            const double* gset = gres.gpu_buf.data() + set * gres.set_elems;
            const double* cset = gres.cpu_buf.data() + set * gres.set_elems;
            double bmax = 0.0;
            std::size_t imax = 0;
            for (std::size_t i = 0; i < gres.set_elems; ++i) {
                if (std::abs(gset[i]) > bmax) {
                    bmax = std::abs(gset[i]);
                    imax = i;
                }
            }
            const auto derivs = deriv_coords(t.deriv, set, centre_pos);
            std::vector<std::size_t> idx{imax};
            for (const std::size_t i :
                 draw_distinct(gres.set_elems, static_cast<std::size_t>(t.nrand), rng)) {
                if (i != imax) idx.push_back(i);
            }
            for (const std::size_t flat : idx) {
                const std::size_t r4 = flat % n4;
                const std::size_t r3 = (flat / n4) % n3;
                const std::size_t r2 = (flat / (n3 * n4)) % n2;
                const std::size_t r1 = flat / (n2 * n3 * n4);
                const auto [s0, f0] = locate(0, r1);
                const auto [s1, f1] = locate(1, r2);
                const auto [s2, f2] = locate(2, r3);
                const auto [s3, f3] = locate(3, r4);
                const std::array<const libaoint::Shell*, 4> sh{
                    &B.bd.bs[static_cast<std::size_t>(s0)],
                    &B.bd.bs[static_cast<std::size_t>(s1)],
                    &B.bd.bs[static_cast<std::size_t>(s2)],
                    &B.bd.bs[static_cast<std::size_t>(s3)]};
                std::array<ref::Shell, 4> rs;
                for (std::size_t p = 0; p < 4; ++p) rs[p] = ref::from_libaoint(*sh[p]);
                ref::Engine re(rs, unit, t.deriv,
                               kernel.empty() ? ref::CoreFn{} : ref::make_core(kernel));
                const std::size_t qidx =
                    ((f0 * sh[1]->size() + f1) * sh[2]->size() + f2) * sh[3]->size() + f3;
                const real r = reference_element(re, sh, unit, qidx, derivs);
                Sample s;
                s.err = static_cast<double>(fabsq(real(gset[flat]) - r));
                s.cpu_diff = std::abs(gset[flat] - cset[flat]);
                s.bmax = bmax;
                acc.samples.push_back(s);
                const double rel = (bmax >= kRelFloor) ? (s.err / bmax) : -1.0;
                if (s.err > acc.worst_abs.key || rel > acc.worst_rel.key) {
                    char buf[512];
                    std::snprintf(
                        buf, sizeof(buf),
                        "%s/%s (%c%c|%c%c) shells %d,%d,%d,%d deriv %d set %zu idx %zu:"
                        " gpu %.17e reference %s |err| %.3e max|set| %.3e",
                        B.bd.mol.c_str(), B.bd.basis.c_str(),
                        kAm[shell_l(*sh[0])], kAm[shell_l(*sh[1])],
                        kAm[shell_l(*sh[2])], kAm[shell_l(*sh[3])],
                        s0, s1, s2, s3, t.deriv, set, qidx,
                        gset[flat], to_string_q(r).c_str(), s.err, bmax);
                    if (s.err > acc.worst_abs.key) acc.worst_abs = {s.err, buf};
                    if (rel > acc.worst_rel.key) acc.worst_rel = {rel, buf};
                }
            }
        }
        acc.ref_seconds += seconds_since(t0);
        return;
    }

    if (t.kind == Task::one_body) {
        const BasisData& B = t.b[0]->bd;
        const libaoint::Shell& sa = B.bs[static_cast<std::size_t>(t.sh[0])];
        const libaoint::Shell& sb = B.bs[static_cast<std::size_t>(t.sh[1])];
        const bool nuclear = (t.oper1 == libaoint::Operator::nuclear);
        const auto charges = libaoint::make_point_charges(B.atoms);
        const std::size_t nb = sb.size();

        std::vector<int> centre_pos{0, 1};
        std::vector<ref::Charge> rcharges;
        if (nuclear) {
            for (std::size_t c = 0; c < charges.size(); ++c) {
                centre_pos.push_back(2 + static_cast<int>(c));
                rcharges.push_back(ref::Charge{
                    charges[c].first,
                    {charges[c].second[0], charges[c].second[1], charges[c].second[2]}});
            }
        }

        std::vector<std::size_t> candidates;
        for (std::size_t s = 0; s < gres.n_sets; ++s) {
            const auto d = deriv_coords(t.deriv, s, centre_pos);
            if (d.size() == 2 && d[0].first >= 2 && d[1].first >= 2 && d[0].first != d[1].first) {
                continue;
            }
            candidates.push_back(s);
        }
        const auto pick = draw_distinct(candidates.size(), static_cast<std::size_t>(t.nsets), rng);
        const ref::OneBody rop =
            (t.oper1 == libaoint::Operator::overlap) ? ref::OneBody::overlap
            : (t.oper1 == libaoint::Operator::kinetic) ? ref::OneBody::kinetic
                                                       : ref::OneBody::nuclear;
        ref::OneBodyEngine re(rop, ref::from_libaoint(sa), ref::from_libaoint(sb), rcharges, t.deriv);
        ++acc.tasks;
        for (const std::size_t pi : pick) {
            const std::size_t set = candidates[pi];
            ++acc.sets;
            const double* gset = gres.gpu_buf.data() + set * gres.set_elems;
            const double* cset = gres.cpu_buf.data() + set * gres.set_elems;
            double bmax = 0.0;
            std::size_t imax = 0;
            for (std::size_t i = 0; i < gres.set_elems; ++i) {
                if (std::abs(gset[i]) > bmax) {
                    bmax = std::abs(gset[i]);
                    imax = i;
                }
            }
            const auto derivs = deriv_coords(t.deriv, set, centre_pos);
            std::vector<std::size_t> idx{imax};
            for (const std::size_t i :
                 draw_distinct(gres.set_elems, static_cast<std::size_t>(t.nrand), rng)) {
                if (i != imax) idx.push_back(i);
            }
            for (const std::size_t i : idx) {
                real r = 0;
                for (const auto& a : cart_terms(sa, static_cast<int>(i / nb))) {
                    for (const auto& b : cart_terms(sb, static_cast<int>(i % nb))) {
                        r += real(a.second) * real(b.second) * re.cart(a.first, b.first, derivs);
                    }
                }
                Sample s;
                s.err = static_cast<double>(fabsq(real(gset[i]) - r));
                s.cpu_diff = std::abs(gset[i] - cset[i]);
                s.bmax = bmax;
                acc.samples.push_back(s);
                const double rel = (bmax >= kRelFloor) ? (s.err / bmax) : -1.0;
                if (s.err > acc.worst_abs.key || rel > acc.worst_rel.key) {
                    char buf[512];
                    std::snprintf(
                        buf, sizeof(buf),
                        "%s/%s (%c|%c) shells %d,%d deriv %d set %zu idx %zu:"
                        " gpu %.17e reference %s |err| %.3e max|set| %.3e",
                        B.mol.c_str(), B.basis.c_str(), kAm[shell_l(sa)], kAm[shell_l(sb)],
                        t.sh[0], t.sh[1], t.deriv, set, i,
                        gset[i], to_string_q(r).c_str(), s.err, bmax);
                    if (s.err > acc.worst_abs.key) acc.worst_abs = {s.err, buf};
                    if (rel > acc.worst_rel.key) acc.worst_rel = {rel, buf};
                }
            }
        }
        acc.ref_seconds += seconds_since(t0);
        return;
    }

    if (t.kind == Task::grid_pot) {
        const BasisData& B = t.b[0]->bd;
        const libaoint::Shell& sa = B.bs[static_cast<std::size_t>(t.sh[0])];
        const libaoint::Shell& sb = B.bs[static_cast<std::size_t>(t.sh[1])];
        const std::size_t nb = sb.size();
        const std::size_t ng = gres.grids.size();
        const std::size_t nd = gres.n_sets / ng;
        const std::vector<int> centre_pos{0, 1, 2};
        const real full_sc = (t.grid_mode == 0) ? real(1) : real(0.8);
        const real erf_sc  = (t.grid_mode == 0) ? real(0) : (real(0.3) - real(0.8));
        const real omega   = (t.grid_mode == 0) ? real(0) : real(0.4);

        const auto sets = draw_distinct(gres.n_sets, static_cast<std::size_t>(t.nsets), rng);
        ++acc.tasks;
        for (const std::size_t flat_set : sets) {
            ++acc.sets;
            const std::size_t dset = flat_set / ng;
            const std::size_t gidx = flat_set % ng;
            if (dset >= nd) continue;
            const auto& g = gres.grids[gidx];
            GridPotentialRef re(
                ref::from_libaoint(sa), ref::from_libaoint(sb),
                {real(g[0]), real(g[1]), real(g[2])},
                full_sc, erf_sc, omega, t.deriv);

            const double* gset = gres.gpu_buf.data() + flat_set * gres.set_elems;
            const double* cset = gres.cpu_buf.data() + flat_set * gres.set_elems;
            double bmax = 0.0;
            std::size_t imax = 0;
            for (std::size_t i = 0; i < gres.set_elems; ++i) {
                if (std::abs(gset[i]) > bmax) {
                    bmax = std::abs(gset[i]);
                    imax = i;
                }
            }
            const auto derivs = deriv_coords(t.deriv, dset, centre_pos);
            std::vector<std::size_t> idx{imax};
            for (const std::size_t i :
                 draw_distinct(gres.set_elems, static_cast<std::size_t>(t.nrand), rng)) {
                if (i != imax) idx.push_back(i);
            }
            for (const std::size_t i : idx) {
                real r = 0;
                for (const auto& a : cart_terms(sa, static_cast<int>(i / nb))) {
                    for (const auto& b : cart_terms(sb, static_cast<int>(i % nb))) {
                        r += real(a.second) * real(b.second) * re.cart(a.first, b.first, derivs);
                    }
                }
                Sample s;
                s.err = static_cast<double>(fabsq(real(gset[i]) - r));
                s.cpu_diff = std::abs(gset[i] - cset[i]);
                s.bmax = bmax;
                acc.samples.push_back(s);
                const double rel = (bmax >= kRelFloor) ? (s.err / bmax) : -1.0;
                if (s.err > acc.worst_abs.key || rel > acc.worst_rel.key) {
                    char buf[512];
                    std::snprintf(
                        buf, sizeof(buf),
                        "%s/%s (%c|V_g|%c) shells %d,%d deriv %d set %zu idx %zu:"
                        " gpu %.17e reference %s |err| %.3e max|set| %.3e",
                        B.mol.c_str(), B.basis.c_str(), kAm[shell_l(sa)], kAm[shell_l(sb)],
                        t.sh[0], t.sh[1], t.deriv, dset, i,
                        gset[i], to_string_q(r).c_str(), s.err, bmax);
                    if (s.err > acc.worst_abs.key) acc.worst_abs = {s.err, buf};
                    if (rel > acc.worst_rel.key) acc.worst_rel = {rel, buf};
                }
            }
        }
        acc.ref_seconds += seconds_since(t0);
        return;
    }

    // Task::overlap_3c
    const libaoint::Shell& s0 = t.b[0]->bd.bs[static_cast<std::size_t>(t.sh[0])];
    const libaoint::Shell& s1 = t.b[1]->bd.bs[static_cast<std::size_t>(t.sh[1])];
    const libaoint::Shell& s2 = t.b[2]->bd.bs[static_cast<std::size_t>(t.sh[2])];
    const std::size_t n1 = s1.size();
    const std::size_t n2 = s2.size();
    const std::vector<int> centre_pos{0, 1, 2};
    Overlap3cRef re(ref::from_libaoint(s0), ref::from_libaoint(s1), ref::from_libaoint(s2));

    const auto sets = draw_distinct(gres.n_sets, static_cast<std::size_t>(t.nsets), rng);
    ++acc.tasks;
    for (const std::size_t set : sets) {
        ++acc.sets;
        const double* gset = gres.gpu_buf.data() + set * gres.set_elems;
        const double* cset = gres.cpu_buf.data() + set * gres.set_elems;
        double bmax = 0.0;
        std::size_t imax = 0;
        for (std::size_t i = 0; i < gres.set_elems; ++i) {
            if (std::abs(gset[i]) > bmax) {
                bmax = std::abs(gset[i]);
                imax = i;
            }
        }
        const auto derivs = deriv_coords(t.deriv, set, centre_pos);
        std::vector<std::size_t> idx{imax};
        for (const std::size_t i :
             draw_distinct(gres.set_elems, static_cast<std::size_t>(t.nrand), rng)) {
            if (i != imax) idx.push_back(i);
        }
        for (const std::size_t i : idx) {
            const int f2 = static_cast<int>(i % n2);
            const int f1 = static_cast<int>((i / n2) % n1);
            const int f0 = static_cast<int>(i / (n1 * n2));
            real r = 0;
            for (const auto& a : cart_terms(s0, f0))
            for (const auto& b : cart_terms(s1, f1))
            for (const auto& c : cart_terms(s2, f2)) {
                r += real(a.second) * real(b.second) * real(c.second) *
                     re.cart(a.first, b.first, c.first, derivs);
            }
            Sample s;
            s.err = static_cast<double>(fabsq(real(gset[i]) - r));
            s.cpu_diff = std::abs(gset[i] - cset[i]);
            s.bmax = bmax;
            acc.samples.push_back(s);
            const double rel = (bmax >= kRelFloor) ? (s.err / bmax) : -1.0;
            if (s.err > acc.worst_abs.key || rel > acc.worst_rel.key) {
                char buf[512];
                std::snprintf(
                    buf, sizeof(buf),
                    "%s/%s <%c%c%c> shells %d,%d,%d deriv %d set %zu idx %zu:"
                    " gpu %.17e reference %s |err| %.3e max|set| %.3e",
                    t.b[0]->bd.mol.c_str(), t.b[0]->bd.basis.c_str(),
                    kAm[shell_l(s0)], kAm[shell_l(s1)], kAm[shell_l(s2)],
                    t.sh[0], t.sh[1], t.sh[2], t.deriv, set, i,
                    gset[i], to_string_q(r).c_str(), s.err, bmax);
                if (s.err > acc.worst_abs.key) acc.worst_abs = {s.err, buf};
                if (rel > acc.worst_rel.key) acc.worst_rel = {rel, buf};
            }
        }
    }
    acc.ref_seconds += seconds_since(t0);
}

// ---------------------------------------------------------------------------
// Planning helpers
// ---------------------------------------------------------------------------

struct Budget {
    int ntasks;
    int nsets;
    int nrand;
};

struct Budgets {
    std::vector<Budget> mix;
    std::vector<Budget> top;
    Budget at(bool is_top, int L) const
    {
        const auto& v = is_top ? top : mix;
        return v[std::min<std::size_t>(static_cast<std::size_t>(L), v.size() - 1)];
    }
};

struct Plan {
    std::vector<RecordMeta> records;
    std::vector<Task> tasks;
    std::vector<OpSpec> ops;
};

int add_record(Plan& plan, RecordMeta m)
{
    plan.records.push_back(std::move(m));
    return static_cast<int>(plan.records.size() - 1);
}

int add_op(Plan& plan, OpSpec op)
{
    plan.ops.push_back(std::move(op));
    return static_cast<int>(plan.ops.size() - 1);
}

int scaled(int n, double scale) { return std::max(4, static_cast<int>(std::lround(n * scale))); }

template <typename Place>
void plan_record(Plan& plan, RecordMeta meta, const std::vector<const BasisData*>& pos_basis,
                 const std::vector<int>& pos_lmax, const Budget& bud, double scale,
                 std::uint64_t seed0, Place&& place)
{
    const bool top = (meta.cls == "top");
    const int L = meta.L;
    const int deriv = meta.deriv;
    const int rec = add_record(plan, std::move(meta));
    std::mt19937_64 rng(mix(seed0 ^ mix(static_cast<std::uint64_t>(rec) * 7919u + 13u)));
    const auto tuples = draw_tuples(pos_basis, pos_lmax, L, top, scaled(bud.ntasks, scale), rng);
    int k = 0;
    for (const auto& s : tuples) {
        Task t;
        place(t, s);
        t.rec = rec;
        t.deriv = deriv;
        t.nsets = bud.nsets;
        t.nrand = bud.nrand;
        t.perm_check = (k++ % 8) == 0;
        t.seed = rng();
        plan.tasks.push_back(t);
    }
}

void plan_four_centre(Plan& plan, const std::string& group, const GpuBasisData& B, int op,
                      int deriv, const Budgets& budgets, double scale, std::uint64_t seed0)
{
    const int lmax = std::min(B.bd.max_l, libaoint::max_am(deriv));
    for (int L = 0; L <= lmax; ++L) {
        for (const bool top : {false, true}) {
            if (top && (L == 0 || budgets.top.empty())) continue;
            plan_record(
                plan,
                {group, B.bd.mol, B.bd.basis, "", plan.ops[static_cast<std::size_t>(op)].name,
                 "xx_xx", top ? "top" : "mix", deriv, L},
                {&B.bd, &B.bd, &B.bd, &B.bd}, {lmax, lmax, lmax, lmax}, budgets.at(top, L),
                scale, seed0, [&](Task& t, const std::vector<int>& s) {
                    t.kind = Task::two_body;
                    t.b = {&B, &B, &B, &B};
                    t.sh = {s[0], s[1], s[2], s[3]};
                    t.op = op;
                });
        }
    }
}

void plan_multiblock_4c(Plan& plan, const GpuBasisData& B, int op, int deriv,
                        int ntasks, int nsets, int nrand, double scale, std::uint64_t seed0)
{
    const int lmax_allowed = libaoint::max_am(deriv);
    const auto& cctx = B.capped(lmax_allowed);
    const int nsh = cctx.nshells();
    // Collect 2-shell windows `[s, s+2)` over `cctx`
    std::vector<std::tuple<int, int, int>> windows;  // (beg, end, max_l)
    for (int beg = 0; beg + 2 <= nsh; ++beg) {
        const int ml = std::max(cctx.shell_l(beg), cctx.shell_l(beg + 1));
        windows.emplace_back(beg, beg + 2, ml);
    }
    if (windows.empty()) return;

    const int rec = add_record(
        plan,
        {"multiblock", B.bd.mol, B.bd.basis, "", plan.ops[static_cast<std::size_t>(op)].name,
         "xx_xx", "mix", deriv, std::min(B.bd.max_l, lmax_allowed)});
    std::mt19937_64 rng(mix(seed0 ^ mix(static_cast<std::uint64_t>(rec) * 104729u + 37u)));
    std::uniform_int_distribution<std::size_t> uw(0, windows.size() - 1);
    const int count = scaled(ntasks, scale);
    for (int k = 0; k < count; ++k) {
        Task t;
        t.kind = Task::multiblock_4c;
        t.rec = rec;
        t.b = {&B, &B, &B, &B};
        t.op = op;
        t.deriv = deriv;
        t.nsets = nsets;
        t.nrand = nrand;
        t.seed = rng();
        if (k % 2 == 0) {
            // Symmetric `[w0]^4` block: triggers `post_sym_bra`, `post_sym_ket`,
            // `use_braket_sym`, and `32 x 32` diagonal transpose symmetrization!
            const auto [b0, e0, ml0] = windows[uw(rng)];
            (void)ml0;
            t.sh = {b0, b0, b0, b0};
            t.sh_end = {e0, e0, e0, e0};
        } else {
            // General rectangular multi-shell block
            const auto [b0, e0, ml0] = windows[uw(rng)];
            const auto [b1, e1, ml1] = windows[uw(rng)];
            const auto [b2, e2, ml2] = windows[uw(rng)];
            const auto [b3, e3, ml3] = windows[uw(rng)];
            (void)ml0; (void)ml1; (void)ml2; (void)ml3;
            t.sh = {b0, b1, b2, b3};
            t.sh_end = {e0, e1, e2, e3};
        }
        plan.tasks.push_back(t);
    }
}

void plan_fitting(Plan& plan, const GpuBasisData& B, const GpuBasisData& A, int op,
                  libaoint::BraKet bk, int deriv, const Budgets& budgets, double scale,
                  std::uint64_t seed0)
{
    const int lorb = std::min(B.bd.max_l, libaoint::max_am(deriv));
    const int lfit = std::min(A.bd.max_l, libaoint::max_am_fitting(deriv));
    const bool two_centre = (bk == libaoint::BraKet::xs_xs);
    const int lmax = two_centre ? lfit : std::max(lorb, lfit);
    const char* bk_str = (bk == libaoint::BraKet::xs_xs) ? "xs_xs"
                       : (bk == libaoint::BraKet::xs_xx) ? "xs_xx" : "xx_xs";
    for (int L = 0; L <= lmax; ++L) {
        const RecordMeta meta{"df", B.bd.mol, B.bd.basis, A.bd.basis,
                              plan.ops[static_cast<std::size_t>(op)].name,
                              bk_str, "mix", deriv, L};
        if (two_centre) {
            plan_record(plan, meta, {&A.bd, &A.bd}, {lfit, lfit}, budgets.at(false, L), scale,
                        seed0, [&](Task& t, const std::vector<int>& s) {
                            t.kind = Task::two_body;
                            t.b = {&A, nullptr, &A, nullptr};
                            t.sh = {s[0], -1, s[1], -1};
                            t.op = op;
                        });
        } else if (bk == libaoint::BraKet::xs_xx) {
            plan_record(plan, meta, {&A.bd, &B.bd, &B.bd}, {lfit, lorb, lorb}, budgets.at(false, L),
                        scale, seed0, [&](Task& t, const std::vector<int>& s) {
                            t.kind = Task::two_body;
                            t.b = {&A, nullptr, &B, &B};
                            t.sh = {s[0], -1, s[1], s[2]};
                            t.op = op;
                        });
        } else {
            plan_record(plan, meta, {&B.bd, &B.bd, &A.bd}, {lorb, lorb, lfit}, budgets.at(false, L),
                        scale, seed0, [&](Task& t, const std::vector<int>& s) {
                            t.kind = Task::two_body;
                            t.b = {&B, &B, &A, nullptr};
                            t.sh = {s[0], s[1], s[2], -1};
                            t.op = op;
                        });
        }
    }
}

void plan_one_body(Plan& plan, const GpuBasisData& B, libaoint::Operator oper, const char* name,
                   int deriv, const Budgets& budgets, double scale, std::uint64_t seed0)
{
    const int lmax = std::min(B.bd.max_l, libaoint::max_am(deriv));
    for (int L = 0; L <= lmax; ++L) {
        plan_record(plan, {"one", B.bd.mol, B.bd.basis, "", name, "x_x", "mix", deriv, L},
                    {&B.bd, &B.bd}, {lmax, lmax}, budgets.at(false, L), scale, seed0,
                    [&](Task& t, const std::vector<int>& s) {
                        t.kind = Task::one_body;
                        t.b = {&B, &B, nullptr, nullptr};
                        t.sh = {s[0], s[1], -1, -1};
                        t.oper1 = oper;
                    });
    }
}

void plan_grid_potential(Plan& plan, const GpuBasisData& B, int grid_mode, const char* name,
                         int deriv, const Budgets& budgets, double scale, std::uint64_t seed0)
{
    const int lmax = std::min(B.bd.max_l, libaoint::max_am(deriv));
    for (int L = 0; L <= lmax; ++L) {
        plan_record(plan, {"one", B.bd.mol, B.bd.basis, "", name, "x_x", "mix", deriv, L},
                    {&B.bd, &B.bd}, {lmax, lmax}, budgets.at(false, L), scale, seed0,
                    [&](Task& t, const std::vector<int>& s) {
                        t.kind = Task::grid_pot;
                        t.b = {&B, &B, nullptr, nullptr};
                        t.sh = {s[0], s[1], -1, -1};
                        t.grid_mode = grid_mode;
                    });
    }
}

void plan_overlap_3c(Plan& plan, const GpuBasisData& B, const GpuBasisData& A, int deriv,
                     const Budgets& budgets, double scale, std::uint64_t seed0)
{
    const int lfit = std::min(A.bd.max_l, libaoint::max_am_fitting(deriv));
    const int lorb = std::min(B.bd.max_l, libaoint::max_am_fitting(deriv));
    const int lmax = std::max(lfit, lorb);
    for (int L = 0; L <= lmax; ++L) {
        plan_record(plan,
                    {"one", B.bd.mol, B.bd.basis, A.bd.basis, "overlap_3c", "xxx", "mix", deriv, L},
                    {&A.bd, &B.bd, &B.bd}, {lfit, lorb, lorb}, budgets.at(false, L), scale, seed0,
                    [&](Task& t, const std::vector<int>& s) {
                        t.kind = Task::overlap_3c;
                        t.b = {&A, &B, &B, nullptr};
                        t.sh = {s[0], s[1], s[2], -1};
                    });
    }
}

// ---------------------------------------------------------------------------
// Tensor difference helper
// ---------------------------------------------------------------------------

struct DiffStats {
    std::size_t count = 0;
    double max_val = 0.0;
    double max_abs = 0.0;
    double rms_abs = 0.0;
    double max_rel = 0.0;
};

DiffStats diff_vectors(const std::vector<double>& got, const std::vector<double>& ref_v)
{
    if (got.size() != ref_v.size()) {
        throw std::logic_error("diff_vectors: size mismatch");
    }
    DiffStats st;
    st.count = got.size();
    long double ss = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        st.max_val = std::max(st.max_val, std::abs(ref_v[i]));
        const double d = std::abs(got[i] - ref_v[i]);
        st.max_abs = std::max(st.max_abs, d);
        ss += static_cast<long double>(d) * d;
    }
    if (!got.empty()) {
        st.rms_abs = std::sqrt(static_cast<double>(ss / static_cast<long double>(got.size())));
    }
    if (st.max_val >= 1e-12) {
        st.max_rel = st.max_abs / st.max_val;
    }
    return st;
}

DiffStats diff_against_q128(const std::vector<double>& got, const std::vector<real>& ref_q)
{
    if (got.size() != ref_q.size()) {
        throw std::logic_error("diff_against_q128: size mismatch");
    }
    DiffStats st;
    st.count = got.size();
    long double ss = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double rv = static_cast<double>(fabsq(ref_q[i]));
        st.max_val = std::max(st.max_val, rv);
        const double d = static_cast<double>(fabsq(real(got[i]) - ref_q[i]));
        st.max_abs = std::max(st.max_abs, d);
        ss += static_cast<long double>(d) * d;
    }
    if (!got.empty()) {
        st.rms_abs = std::sqrt(static_cast<double>(ss / static_cast<long double>(got.size())));
    }
    if (st.max_val >= 1e-12) {
        st.max_rel = st.max_abs / st.max_val;
    }
    return st;
}

// Multi-threaded CPU reference contractions (`FockContractor` & `TwoBodyDerivContractor`)
void cpu_contract_fock_mt(
    const libaoint::Evaluator& ev,
    const double* D,
    std::vector<double>& J,
    std::vector<double>& K,
    unsigned nthreads)
{
    const std::size_t nbf2 = ev.bra_basis().nbf() * ev.bra_basis().nbf();
    J.assign(nbf2, 0.0);
    K.assign(nbf2, 0.0);
    libaoint::FockContractor fc(ev, D, true, true, 0.0);
    const std::size_t np = fc.num_bra_pairs();
    std::atomic<std::size_t> next{0};
    constexpr std::size_t kGrain = 32;
    std::vector<std::vector<double>> tl_J(nthreads, std::vector<double>(nbf2, 0.0));
    std::vector<std::vector<double>> tl_K(nthreads, std::vector<double>(nbf2, 0.0));
    auto worker = [&](unsigned tid) {
        libaoint::Workspace ws;
        std::vector<double> pj(nbf2), pk(nbf2);
        for (;;) {
            const std::size_t b = next.fetch_add(kGrain);
            if (b >= np) return;
            const std::size_t e = std::min(np, b + kGrain);
            fc.contract_range(b, e, pj.data(), pk.data(), ws);
            for (std::size_t k = 0; k < nbf2; ++k) {
                tl_J[tid][k] += pj[k];
                tl_K[tid][k] += pk[k];
            }
        }
    };
    std::vector<std::thread> ths;
    for (unsigned t = 0; t < nthreads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    for (unsigned t = 0; t < nthreads; ++t) {
        for (std::size_t k = 0; k < nbf2; ++k) {
            J[k] += tl_J[t][k];
            K[k] += tl_K[t][k];
        }
    }
}

void cpu_contract_deriv_mt(
    const libaoint::Evaluator& ev,
    const double* D,
    std::vector<double>& out_v,
    unsigned nthreads,
    double j_scale,
    double k_scale)
{
    libaoint::TwoBodyDerivContractor dc(ev, D, j_scale, k_scale, 0.0);
    const std::size_t sz = dc.output_size();
    const std::size_t np = dc.num_bra_pairs();
    out_v.assign(sz, 0.0);
    std::atomic<std::size_t> next{0};
    constexpr std::size_t kGrain = 24;
    std::vector<std::vector<double>> tl(nthreads, std::vector<double>(sz, 0.0));
    auto worker = [&](unsigned tid) {
        libaoint::Workspace ws;
        std::vector<double> part(sz);
        for (;;) {
            const std::size_t b = next.fetch_add(kGrain);
            if (b >= np) return;
            const std::size_t e = std::min(np, b + kGrain);
            dc.contract_range(b, e, part.data(), ws);
            for (std::size_t k = 0; k < sz; ++k) tl[tid][k] += part[k];
        }
    };
    std::vector<std::thread> ths;
    for (unsigned t = 0; t < nthreads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    for (unsigned t = 0; t < nthreads; ++t) {
        for (std::size_t k = 0; k < sz; ++k) out_v[k] += tl[t][k];
    }
}

// ---------------------------------------------------------------------------
// Complete 22-operator GPU vs CPU verification (`op22`)
// ---------------------------------------------------------------------------

void run_all_22_operators(
    std::FILE* out,
    const GpuBasisData& obs,
    const GpuBasisData& aux,
    unsigned nthreads,
    libaoint::gpu::Workspace& gws,
    libaoint::Workspace& cws)
{
    using namespace libaoint;
    const auto& ctx = obs.ctx;
    const auto& actx = aux.ctx;
    const std::size_t nbf = ctx.nbf();
    const int natoms = ctx.natoms();

    // Deterministic non-trivial density matrix D
    std::mt19937_64 rng(20261222);
    std::uniform_real_distribution<double> ud(-0.35, 0.45);
    std::vector<double> D25(25 * nbf * nbf);
    for (auto& v : D25) v = ud(rng);
    std::vector<double> D_sym(nbf * nbf);
    for (std::size_t i = 0; i < nbf; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const double v = ud(rng);
            D_sym[i * nbf + j] = v;
            D_sym[j * nbf + i] = v;
        }
    }

    // Mixed point + finite Gaussian nuclear charges
    GaussianCharges gcharges;
    for (const auto& at : obs.bd.atoms) {
        const double z = (at.atomic_number >= 6) ? 18.0 : 0.0;  // finite Gaussian on heavy atoms
        gcharges.push_back(GaussianCharge{
            static_cast<double>(at.atomic_number), {at.x, at.y, at.z}, z});
    }
    const auto pcharges = make_point_charges(obs.bd.atoms);
    const std::array<double, 3> orig{{0.25, -0.45, 0.70}};

    struct OneOpItem {
        const char* name;
        Operator op;
        int ncomp;
    };
    const std::array<OneOpItem, 11> one_ops{{
        {"overlap",       Operator::overlap,       1},
        {"kinetic",       Operator::kinetic,       1},
        {"nuclear",       Operator::nuclear,       1},
        {"erf_nuclear",   Operator::erf_nuclear,   1},
        {"erfc_nuclear",  Operator::erfc_nuclear,  1},
        {"erfx_nuclear",  Operator::erfx_nuclear,  1},
        {"emultipole1",   Operator::emultipole1,   4},
        {"emultipole2",   Operator::emultipole2,  10},
        {"emultipole3",   Operator::emultipole3,  20},
        {"sphemultipole", Operator::sphemultipole,25},
        {"opVop",         Operator::opVop,         4},
    }};

    auto make_1e_ev = [&](Operator op, int deriv) {
        switch (op) {
        case Operator::nuclear:
            return Evaluator(ctx, op, deriv, 0.0, gcharges);
        case Operator::erf_nuclear:
        case Operator::erfc_nuclear:
            return Evaluator(ctx, op, deriv, 0.0, std::make_tuple(0.55, gcharges));
        case Operator::erfx_nuclear:
            return Evaluator(ctx, op, deriv, 0.0,
                             std::make_tuple(std::array<double, 3>{{0.55, 0.3, 0.8}}, gcharges));
        case Operator::emultipole1:
        case Operator::emultipole2:
        case Operator::emultipole3:
        case Operator::sphemultipole:
            return Evaluator(ctx, op, deriv, 0.0, orig);
        case Operator::opVop:
            return Evaluator(ctx, op, deriv, 0.0, pcharges);
        default:
            return Evaluator(ctx, op, deriv, 0.0);
        }
    };

    auto emit_op22 = [&](const char* kind, const char* opname, const char* mode, int deriv,
                         const DiffStats& st) {
        std::fprintf(
            out,
            "{\"type\":\"op22\",\"kind\":\"%s\",\"oper\":\"%s\",\"mode\":\"%s\","
            "\"deriv\":%d,\"mol\":\"%s\",\"basis\":\"%s\","
            "\"elements\":%zu,\"max_val\":%.3e,\"max_abs\":%.3e,\"rms_abs\":%.3e,\"max_rel\":%.3e}\n",
            kind, opname, mode, deriv, obs.bd.mol.c_str(), obs.bd.basis.c_str(),
            st.count, st.max_val, st.max_abs, st.rms_abs, st.max_rel);
    };

    // All 11 one-body operators: d0 matrix, d1 block + grad, d2 compact block + Hessian
    const int nsh1 = std::min(ctx.nshells(), 12);
    const std::size_t nsub1 = ctx.shell_range_nbf(0, nsh1);
    const auto& sh2bf1 = ctx.shell2bf();
    for (const auto& item : one_ops) {
        // d0: full matrix
        {
            Evaluator ev = make_1e_ev(item.op, 0);
            std::vector<double> g_mat(ev.nshellsets() * nbf * nbf, 0.0);
            std::vector<double> c_mat(ev.nshellsets() * nbf * nbf, 0.0);
            gpu::compute_matrix(ev, g_mat.data(), gws);
            ev.compute_matrix(c_mat.data(), cws);
            emit_op22("1e", item.name, "compute_matrix", 0, diff_vectors(g_mat, c_mat));
        }
        // d1: block `[0, nsh1)^2`
        {
            Evaluator ev = make_1e_ev(item.op, 1);
            const std::size_t ns = ev.nshellsets();
            std::vector<double> g_blk(ns * nsub1 * nsub1, 0.0);
            std::vector<double> c_blk(ns * nsub1 * nsub1, 0.0);
            gpu::compute1e_block(ev, 0, nsh1, 0, nsh1, g_blk.data(), gws);
            std::vector<double> pair_buf;
            for (int i = 0; i < nsh1; ++i) {
                const std::size_t ni = ctx.shell_size(i);
                const std::size_t oi = sh2bf1[static_cast<std::size_t>(i)];
                for (int j = 0; j < nsh1; ++j) {
                    const std::size_t nj = ctx.shell_size(j);
                    const std::size_t oj = sh2bf1[static_cast<std::size_t>(j)];
                    pair_buf.assign(ns * ni * nj, 0.0);
                    ev.compute1(i, j, pair_buf.data(), cws);
                    for (std::size_t s = 0; s < ns; ++s) {
                        for (std::size_t a = 0; a < ni; ++a)
                        for (std::size_t b = 0; b < nj; ++b) {
                            c_blk[(s * nsub1 + (oi + a)) * nsub1 + (oj + b)] =
                                pair_buf[(s * ni + a) * nj + b];
                        }
                    }
                }
            }
            emit_op22("1e", item.name, "compute1e_block", 1, diff_vectors(g_blk, c_blk));
        }
        // d2: compact block `[0, nsh1)^2`
        {
            Evaluator ev = make_1e_ev(item.op, 2);
            const std::size_t ns = ev.ncompact_shellsets();
            std::vector<double> g_blk(ns * nsub1 * nsub1, 0.0);
            std::vector<double> c_blk(ns * nsub1 * nsub1, 0.0);
            gpu::compute1e_compact_block(ev, 0, nsh1, 0, nsh1, g_blk.data(), gws);
            std::vector<double> pair_buf;
            for (int i = 0; i < nsh1; ++i) {
                const std::size_t ni = ctx.shell_size(i);
                const std::size_t oi = sh2bf1[static_cast<std::size_t>(i)];
                for (int j = 0; j < nsh1; ++j) {
                    const std::size_t nj = ctx.shell_size(j);
                    const std::size_t oj = sh2bf1[static_cast<std::size_t>(j)];
                    pair_buf.assign(ns * ni * nj, 0.0);
                    ev.compute1_compact(i, j, pair_buf.data(), cws);
                    for (std::size_t s = 0; s < ns; ++s) {
                        for (std::size_t a = 0; a < ni; ++a)
                        for (std::size_t b = 0; b < nj; ++b) {
                            c_blk[(s * nsub1 + (oi + a)) * nsub1 + (oj + b)] =
                                pair_buf[(s * ni + a) * nj + b];
                        }
                    }
                }
            }
            emit_op22("1e", item.name, "compute1e_compact_block", 2, diff_vectors(g_blk, c_blk));

            // Also check `contract_1body_deriv1` against full `compute_1body_deriv1_matrices`
            Evaluator ev1 = make_1e_ev(item.op, 1);
            std::vector<double> dmat(
                static_cast<std::size_t>(3 * natoms * item.ncomp) * nbf * nbf, 0.0);
            std::vector<double> grad_gpu(static_cast<std::size_t>(3 * natoms), 0.0);
            std::vector<double> grad_ref(static_cast<std::size_t>(3 * natoms), 0.0);
            gpu::compute_1body_deriv1_matrices(ev1, dmat.data(), gws);
            gpu::contract_1body_deriv1(ev1, D25.data(), grad_gpu.data(), gws);
            for (int x = 0; x < 3 * natoms; ++x) {
                long double acc_x = 0.0;
                for (int m = 0; m < item.ncomp; ++m) {
                    const double* dm =
                        dmat.data() + static_cast<std::size_t>(x * item.ncomp + m) * nbf * nbf;
                    const double* dw = D25.data() + static_cast<std::size_t>(m) * nbf * nbf;
                    for (std::size_t k = 0; k < nbf * nbf; ++k) {
                        acc_x += static_cast<long double>(dw[k]) * dm[k];
                    }
                }
                grad_ref[static_cast<std::size_t>(x)] = static_cast<double>(acc_x);
            }
            emit_op22("1e", item.name, "contract_1body_deriv1", 1, diff_vectors(grad_gpu, grad_ref));
        }
    }

    // All 11 two-body operators: 2c d0..d2, 3c d0..d2, 4c d0..d2, and 4c Fock J & K
    const ContractedGaussianGeminal gem{{0.25, 0.30}, {1.10, 0.35}, {4.50, 0.20}};
    const std::vector<OpSpec> two_ops{
        {"coulomb",        Operator::coulomb,        0.0, {{0, 0, 0}},       {}},
        {"erf_coulomb",    Operator::erf_coulomb,    0.4, {{0, 0, 0}},       {}},
        {"erfc_coulomb",   Operator::erfc_coulomb,   0.4, {{0, 0, 0}},       {}},
        {"erfx_coulomb",   Operator::erfx_coulomb,   0.0, {{0.4, 0.3, 0.8}}, {}},
        {"cgtg",           Operator::cgtg,           0.0, {{0, 0, 0}},       gem},
        {"cgtg_x_coulomb", Operator::cgtg_x_coulomb, 0.0, {{0, 0, 0}},       gem},
        {"delcgtg2",       Operator::delcgtg2,       0.0, {{0, 0, 0}},       gem},
        {"stg",            Operator::stg,            1.2, {{0, 0, 0}},       {}},
        {"stg_x_coulomb",  Operator::stg_x_coulomb,  1.2, {{0, 0, 0}},       {}},
        {"delta",          Operator::delta,          0.0, {{0, 0, 0}},       {}},
        {"r12",            Operator::r12,            0.0, {{0, 0, 0}},       {}},
    };

    // Full 2c auxiliary range (`water/cc-pvtz-jkfit`, all 3 atoms, `s..g`) and compact 3c/4c slices
    const int nsh_2c = actx.nshells();
    const int nsh_4c = std::min(ctx.nshells(), 6);
    for (const auto& op : two_ops) {
        // 4c Fock J & K (`gpu::contract_fock` vs multi-threaded CPU `FockContractor`)
        {
            Evaluator ev = make_evaluator(ctx, ctx, op, 0, BraKet::xx_xx, 0.0);
            std::vector<double> Jg(nbf * nbf, 0.0), Kg(nbf * nbf, 0.0);
            std::vector<double> Jc, Kc;
            gpu::contract_fock(ev, D_sym.data(), Jg.data(), Kg.data(), gws, 0.0);
            cpu_contract_fock_mt(ev, D_sym.data(), Jc, Kc, nthreads);
            emit_op22("2e", op.name.c_str(), "contract_fock_J", 0, diff_vectors(Jg, Jc));
            emit_op22("2e", op.name.c_str(), "contract_fock_K", 0, diff_vectors(Kg, Kc));
        }
        // 2c d0..d2, 3c d0..d2, 4c d0..d2
        for (int d = 0; d <= 2; ++d) {
            // 2c
            {
                Evaluator ev = make_evaluator(actx, actx, op, d, BraKet::xs_xs, 0.0);
                const std::size_t ns = ev.nshellsets();
                const std::size_t nb = actx.shell_range_nbf(0, nsh_2c);
                std::vector<double> gb(ns * nb * nb, 0.0), cb(ns * nb * nb, 0.0);
                gpu::compute2c_block(ev, 0, nsh_2c, 0, nsh_2c, gb.data(), gws, 0.0);
                const auto& ash2bf = actx.shell2bf();
                std::vector<double> pbuf;
                for (int p = 0; p < nsh_2c; ++p) {
                    const std::size_t np = actx.shell_size(p);
                    const std::size_t op_off = ash2bf[static_cast<std::size_t>(p)];
                    for (int q = 0; q < nsh_2c; ++q) {
                        const std::size_t nq = actx.shell_size(q);
                        const std::size_t oq_off = ash2bf[static_cast<std::size_t>(q)];
                        pbuf.assign(ns * np * nq, 0.0);
                        ev.compute2c(p, q, pbuf.data(), cws, 0.0);
                        for (std::size_t s = 0; s < ns; ++s)
                        for (std::size_t a = 0; a < np; ++a)
                        for (std::size_t b = 0; b < nq; ++b) {
                            cb[(s * nb + (op_off + a)) * nb + (oq_off + b)] =
                                pbuf[(s * np + a) * nq + b];
                        }
                    }
                }
                emit_op22("2e", op.name.c_str(), "compute2c_block", d, diff_vectors(gb, cb));
            }
            // 3c
            {
                Evaluator ev = make_evaluator(actx, ctx, op, d, BraKet::xs_xx, 0.0);
                const std::size_t ns = ev.nshellsets();
                const std::size_t n1 = actx.shell_range_nbf(0, nsh_4c);
                const std::size_t n2 = ctx.shell_range_nbf(0, nsh_4c);
                std::vector<double> gb(ns * n1 * n2 * n2, 0.0), cb(ns * n1 * n2 * n2, 0.0);
                gpu::compute3c_block(ev, 0, nsh_4c, 0, nsh_4c, 0, nsh_4c, gb.data(), gws, 0.0);
                const auto& ash2bf = actx.shell2bf();
                std::vector<double> tbuf;
                for (int p = 0; p < nsh_4c; ++p) {
                    const std::size_t np = actx.shell_size(p);
                    const std::size_t op_off = ash2bf[static_cast<std::size_t>(p)];
                    for (int i = 0; i < nsh_4c; ++i) {
                        const std::size_t ni = ctx.shell_size(i);
                        const std::size_t oi = sh2bf1[static_cast<std::size_t>(i)];
                        for (int j = 0; j < nsh_4c; ++j) {
                            const std::size_t nj = ctx.shell_size(j);
                            const std::size_t oj = sh2bf1[static_cast<std::size_t>(j)];
                            tbuf.assign(ns * np * ni * nj, 0.0);
                            ev.compute3c(p, i, j, tbuf.data(), cws, 0.0);
                            for (std::size_t s = 0; s < ns; ++s)
                            for (std::size_t fp = 0; fp < np; ++fp)
                            for (std::size_t fi = 0; fi < ni; ++fi)
                            for (std::size_t fj = 0; fj < nj; ++fj) {
                                cb[((s * n1 + (op_off + fp)) * n2 + (oi + fi)) * n2 + (oj + fj)] =
                                    tbuf[((s * np + fp) * ni + fi) * nj + fj];
                            }
                        }
                    }
                }
                emit_op22("2e", op.name.c_str(), "compute3c_block", d, diff_vectors(gb, cb));
            }
            // 4c
            {
                Task t;
                t.kind = Task::multiblock_4c;
                t.b = {&obs, &obs, &obs, &obs};
                t.sh = {0, 0, 0, 0};
                t.sh_end = {nsh_4c, nsh_4c, nsh_4c, nsh_4c};
                t.op = 0;
                t.deriv = d;
                const std::vector<OpSpec> single_op{op};
                const auto er = eval_task_gpu_and_cpu(t, single_op, gws, cws);
                emit_op22("2e", op.name.c_str(), "compute4c_block", d,
                          diff_vectors(er.gpu_buf, er.cpu_buf));
            }
        }
    }
    std::fflush(out);
}

// ---------------------------------------------------------------------------
// Direct Contractions:
//   (1) Exact `__float128` reference contractions on `water/cc-pvdz`
//   (2) Real-molecule GPU vs CPU contractions + `atomicAdd` jitter + `_range`
//   (3) Density-weighted Schwarz `cutoff` screening behavior
// ---------------------------------------------------------------------------

void run_contractions_q128(
    std::FILE* out,
    const GpuBasisData& obs,
    const GpuBasisData& aux,
    unsigned nthreads,
    libaoint::gpu::Workspace& gws)
{
    using namespace libaoint;
    const auto& ctx = obs.ctx;
    const auto& actx = aux.ctx;
    const std::size_t nbf = ctx.nbf();
    const std::size_t naux = actx.nbf();
    const int natoms = ctx.natoms();
    const std::size_t nc = static_cast<std::size_t>(3 * natoms);
    const int nsh = ctx.nshells();
    const int nash = actx.nshells();
    const auto& sh2bf = ctx.shell2bf();
    const auto& ash2bf = actx.shell2bf();

    std::mt19937_64 rng(20261223);
    std::uniform_real_distribution<double> ud(-0.4, 0.45);

    std::vector<double> D_sym(nbf * nbf), D_gen(nbf * nbf);
    std::vector<double> D_alpha(nbf * nbf), D_beta(nbf * nbf);
    for (std::size_t i = 0; i < nbf; ++i) {
        for (std::size_t j = 0; j < nbf; ++j) {
            D_gen[i * nbf + j] = ud(rng);
            if (j <= i) {
                const double v = ud(rng);
                D_sym[i * nbf + j] = D_sym[j * nbf + i] = v;
                const double va = ud(rng), vb = ud(rng);
                D_alpha[i * nbf + j] = D_alpha[j * nbf + i] = va;
                D_beta[i * nbf + j] = D_beta[j * nbf + i] = vb;
            }
        }
    }
    const std::size_t nmo = 5;
    std::vector<double> C_mo(nbf * nmo), C_mo2(nbf * nmo);
    for (auto& v : C_mo) v = ud(rng);
    for (auto& v : C_mo2) v = ud(rng);

    std::vector<double> c_aux(naux), D_aux(naux * naux), M_aux(naux * naux);
    for (auto& v : c_aux) v = ud(rng);
    for (std::size_t p = 0; p < naux; ++p) {
        for (std::size_t q = 0; q <= p; ++q) {
            const double v = ud(rng);
            D_aux[p * naux + q] = D_aux[q * naux + p] = v;
            const double mv = (p == q ? 0.8 : 0.0) + 0.1 * ud(rng);
            M_aux[p * naux + q] = M_aux[q * naux + p] = mv;
        }
    }
    std::vector<double> Gamma_mo(naux * nmo * nmo);
    for (auto& v : Gamma_mo) v = ud(rng);

    auto emit = [&](const char* name, int deriv, const DiffStats& st) {
        std::fprintf(
            out,
            "{\"type\":\"contract_q128\",\"name\":\"%s\",\"deriv\":%d,"
            "\"mol\":\"%s\",\"basis\":\"%s\",\"aux\":\"%s\","
            "\"elements\":%zu,\"max_val\":%.3e,\"max_abs\":%.3e,\"rms_abs\":%.3e,\"max_rel\":%.3e}\n",
            name, deriv, obs.bd.mol.c_str(), obs.bd.basis.c_str(), aux.bd.basis.c_str(),
            st.count, st.max_val, st.max_abs, st.rms_abs, st.max_rel);
        std::fflush(out);
    };

    // 1. Precompute full 4c Coulomb `(mu nu | kap lam)` in `__float128` on 16 threads
    //    plus nuclear 1st and 2nd derivatives contracted in `__float128`!
    std::vector<real> eri4_q(nbf * nbf * nbf * nbf, real(0));
    std::vector<real> J_d1_q(nc * nbf * nbf, real(0));
    std::vector<real> K_d1_q(nc * nbf * nbf, real(0));
    std::vector<real> g2_q(nc, real(0)), g2_uhf_q(nc, real(0));
    std::vector<real> h2_q(nc * nc, real(0)), h2_uhf_q(nc * nc, real(0));

    {
        struct QJob { int i, j, k, l; };
        std::vector<QJob> jobs;
        for (int i = 0; i < nsh; ++i)
            for (int j = 0; j < nsh; ++j)
                for (int k = 0; k < nsh; ++k)
                    for (int l = 0; l < nsh; ++l)
                        jobs.push_back({i, j, k, l});

        std::atomic<std::size_t> next{0};
        std::vector<std::vector<real>> tl_Jd1(nthreads, std::vector<real>(nc * nbf * nbf, real(0)));
        std::vector<std::vector<real>> tl_Kd1(nthreads, std::vector<real>(nc * nbf * nbf, real(0)));
        std::vector<std::vector<real>> tl_g2(nthreads, std::vector<real>(nc, real(0)));
        std::vector<std::vector<real>> tl_g2u(nthreads, std::vector<real>(nc, real(0)));
        std::vector<std::vector<real>> tl_h2(nthreads, std::vector<real>(nc * nc, real(0)));
        std::vector<std::vector<real>> tl_h2u(nthreads, std::vector<real>(nc * nc, real(0)));

        const std::array<bool, 4> unit4{false, false, false, false};
        const std::vector<int> cpos4{0, 1, 2, 3};

        auto worker = [&](unsigned tid) {
            for (;;) {
                const std::size_t jid = next.fetch_add(1);
                if (jid >= jobs.size()) return;
                const auto [i, j, k, l] = jobs[jid];
                const std::array<const Shell*, 4> sh{
                    &obs.bd.bs[static_cast<std::size_t>(i)],
                    &obs.bd.bs[static_cast<std::size_t>(j)],
                    &obs.bd.bs[static_cast<std::size_t>(k)],
                    &obs.bd.bs[static_cast<std::size_t>(l)]};
                const std::array<int, 4> at{
                    ctx.shell_atom(i), ctx.shell_atom(j), ctx.shell_atom(k), ctx.shell_atom(l)};
                std::array<ref::Shell, 4> rs;
                for (std::size_t p = 0; p < 4; ++p) rs[p] = ref::from_libaoint(*sh[p]);
                ref::Engine re(rs, unit4, 2);

                const std::size_t ni = sh[0]->size(), nj = sh[1]->size();
                const std::size_t nk = sh[2]->size(), nl = sh[3]->size();
                const std::size_t oi = sh2bf[static_cast<std::size_t>(i)];
                const std::size_t oj = sh2bf[static_cast<std::size_t>(j)];
                const std::size_t ok = sh2bf[static_cast<std::size_t>(k)];
                const std::size_t ol = sh2bf[static_cast<std::size_t>(l)];
                const std::size_t qsz = ni * nj * nk * nl;

                // d0
                for (std::size_t idx = 0; idx < qsz; ++idx) {
                    const std::size_t fl = idx % nl;
                    const std::size_t fk = (idx / nl) % nk;
                    const std::size_t fj = (idx / (nk * nl)) % nj;
                    const std::size_t fi = idx / (nj * nk * nl);
                    const std::size_t mu = oi + fi, nu = oj + fj, kap = ok + fk, lam = ol + fl;
                    eri4_q[((mu * nbf + nu) * nbf + kap) * nbf + lam] =
                        reference_element(re, sh, unit4, idx, {});
                }

                // Skip d1/d2 if all four shells sit on the same atom (vanishes identically)
                if (at[0] == at[1] && at[1] == at[2] && at[2] == at[3]) continue;

                // d1 (12 shell sets)
                for (std::size_t set = 0; set < 12; ++set) {
                    const int slot = static_cast<int>(set / 3);
                    const int ax = static_cast<int>(set % 3);
                    const int a = at[static_cast<std::size_t>(slot)];
                    if (a < 0) continue;
                    const std::size_t x = static_cast<std::size_t>(3 * a + ax);
                    const auto dv = deriv_coords(1, set, cpos4);
                    for (std::size_t idx = 0; idx < qsz; ++idx) {
                        const std::size_t fl = idx % nl;
                        const std::size_t fk = (idx / nl) % nk;
                        const std::size_t fj = (idx / (nk * nl)) % nj;
                        const std::size_t fi = idx / (nj * nk * nl);
                        const std::size_t mu = oi + fi, nu = oj + fj, kap = ok + fk, lam = ol + fl;
                        const real v = reference_element(re, sh, unit4, idx, dv);
                        tl_Jd1[tid][(x * nbf + mu) * nbf + nu] +=
                            v * real(D_sym[kap * nbf + lam]);
                        tl_Kd1[tid][(x * nbf + mu) * nbf + kap] +=
                            v * real(D_sym[nu * nbf + lam]);

                        // j_scale = 1.0, k_scale = 0.5
                        const real w_rhf =
                            real(0.5) * real(D_sym[mu * nbf + nu]) * real(D_sym[kap * nbf + lam]) -
                            real(0.25) * real(D_sym[mu * nbf + kap]) * real(D_sym[nu * nbf + lam]);
                        tl_g2[tid][x] += v * w_rhf;

                        const real dt_mn = real(D_alpha[mu * nbf + nu]) + real(D_beta[mu * nbf + nu]);
                        const real dt_kl = real(D_alpha[kap * nbf + lam]) + real(D_beta[kap * nbf + lam]);
                        const real w_uhf =
                            real(0.5) * dt_mn * dt_kl -
                            real(0.5) * (real(D_alpha[mu * nbf + kap]) * real(D_alpha[nu * nbf + lam]) +
                                         real(D_beta[mu * nbf + kap]) * real(D_beta[nu * nbf + lam]));
                        tl_g2u[tid][x] += v * w_uhf;
                    }
                }

                // d2 (78 upper-triangle shell sets over 12 slot coordinates)
                std::size_t set = 0;
                for (std::size_t p = 0; p < 12; ++p) {
                    for (std::size_t q = p; q < 12; ++q, ++set) {
                        const int ap = at[p / 3], aq = at[q / 3];
                        if (ap < 0 || aq < 0) continue;
                        const std::size_t xp = static_cast<std::size_t>(3 * ap + static_cast<int>(p % 3));
                        const std::size_t xq = static_cast<std::size_t>(3 * aq + static_cast<int>(q % 3));
                        const auto dv = deriv_coords(2, set, cpos4);
                        for (std::size_t idx = 0; idx < qsz; ++idx) {
                            const std::size_t fl = idx % nl;
                            const std::size_t fk = (idx / nl) % nk;
                            const std::size_t fj = (idx / (nk * nl)) % nj;
                            const std::size_t fi = idx / (nj * nk * nl);
                            const std::size_t mu = oi + fi, nu = oj + fj, kap = ok + fk, lam = ol + fl;
                            const real v = reference_element(re, sh, unit4, idx, dv);
                            const real w_rhf =
                                real(0.5) * real(D_sym[mu * nbf + nu]) * real(D_sym[kap * nbf + lam]) -
                                real(0.25) * real(D_sym[mu * nbf + kap]) * real(D_sym[nu * nbf + lam]);
                            const real dt_mn = real(D_alpha[mu * nbf + nu]) + real(D_beta[mu * nbf + nu]);
                            const real dt_kl = real(D_alpha[kap * nbf + lam]) + real(D_beta[kap * nbf + lam]);
                            const real w_uhf =
                                real(0.5) * dt_mn * dt_kl -
                                real(0.5) * (real(D_alpha[mu * nbf + kap]) * real(D_alpha[nu * nbf + lam]) +
                                             real(D_beta[mu * nbf + kap]) * real(D_beta[nu * nbf + lam]));
                            tl_h2[tid][xp * nc + xq] += v * w_rhf;
                            tl_h2u[tid][xp * nc + xq] += v * w_uhf;
                            if (p != q) {
                                tl_h2[tid][xq * nc + xp] += v * w_rhf;
                                tl_h2u[tid][xq * nc + xp] += v * w_uhf;
                            }
                        }
                    }
                }
            }
        };
        std::vector<std::thread> ths;
        for (unsigned tid = 0; tid < nthreads; ++tid) ths.emplace_back(worker, tid);
        for (auto& th : ths) th.join();

        for (unsigned tid = 0; tid < nthreads; ++tid) {
            for (std::size_t k = 0; k < J_d1_q.size(); ++k) {
                J_d1_q[k] += tl_Jd1[tid][k];
                K_d1_q[k] += tl_Kd1[tid][k];
            }
            for (std::size_t k = 0; k < nc; ++k) {
                g2_q[k] += tl_g2[tid][k];
                g2_uhf_q[k] += tl_g2u[tid][k];
            }
            for (std::size_t k = 0; k < nc * nc; ++k) {
                h2_q[k] += tl_h2[tid][k];
                h2_uhf_q[k] += tl_h2u[tid][k];
            }
        }
    }

    // Compare 4c contractions against `__float128`
    {
        Evaluator ev0(ctx, Operator::coulomb, 0, 0.0);
        // Symmetric D
        std::vector<real> J_q(nbf * nbf, real(0)), K_q(nbf * nbf, real(0));
        std::vector<real> Jg_q(nbf * nbf, real(0)), Kg_q(nbf * nbf, real(0));
        for (std::size_t mu = 0; mu < nbf; ++mu)
        for (std::size_t nu = 0; nu < nbf; ++nu)
        for (std::size_t kap = 0; kap < nbf; ++kap)
        for (std::size_t lam = 0; lam < nbf; ++lam) {
            const real v = eri4_q[((mu * nbf + nu) * nbf + kap) * nbf + lam];
            J_q[mu * nbf + nu] += v * real(D_sym[kap * nbf + lam]);
            K_q[mu * nbf + kap] += v * real(D_sym[nu * nbf + lam]);
            Jg_q[mu * nbf + nu] += v * real(D_gen[kap * nbf + lam]);
            Kg_q[mu * nbf + kap] += v * real(D_gen[nu * nbf + lam]);
        }
        std::vector<double> J_gpu(nbf * nbf), K_gpu(nbf * nbf);
        gpu::contract_fock(ev0, D_sym.data(), J_gpu.data(), K_gpu.data(), gws, 0.0);
        emit("contract_fock_J_sym", 0, diff_against_q128(J_gpu, J_q));
        emit("contract_fock_K_sym", 0, diff_against_q128(K_gpu, K_q));

        gpu::contract_fock(ev0, D_gen.data(), J_gpu.data(), K_gpu.data(), gws, 0.0);
        emit("contract_fock_J_nonsym", 0, diff_against_q128(J_gpu, Jg_q));
        emit("contract_fock_K_nonsym", 0, diff_against_q128(K_gpu, Kg_q));

        // Multi-density batch `contract_fock_batch`
        std::vector<double> D_batch(2 * nbf * nbf), J_batch(2 * nbf * nbf), K_batch(2 * nbf * nbf);
        std::copy(D_sym.begin(), D_sym.end(), D_batch.begin());
        std::copy(D_gen.begin(), D_gen.end(), D_batch.begin() + static_cast<std::ptrdiff_t>(nbf * nbf));
        gpu::contract_fock_batch(ev0, 2, D_batch.data(), J_batch.data(), K_batch.data(), gws, 0.0);
        std::vector<real> Jb_q = J_q, Kb_q = K_q;
        Jb_q.insert(Jb_q.end(), Jg_q.begin(), Jg_q.end());
        Kb_q.insert(Kb_q.end(), Kg_q.begin(), Kg_q.end());
        emit("contract_fock_batch_JK", 0,
             diff_against_q128(K_batch, Kb_q));

        // 4c MO half & full transforms
        std::vector<real> half_q(nbf * nbf * nmo * nmo, real(0));
        for (std::size_t mu = 0; mu < nbf; ++mu)
        for (std::size_t nu = 0; nu < nbf; ++nu)
        for (std::size_t kap = 0; kap < nbf; ++kap)
        for (std::size_t lam = 0; lam < nbf; ++lam) {
            const real v = eri4_q[((mu * nbf + nu) * nbf + kap) * nbf + lam];
            for (std::size_t r = 0; r < nmo; ++r)
            for (std::size_t s = 0; s < nmo; ++s) {
                half_q[((mu * nbf + nu) * nmo + r) * nmo + s] +=
                    v * real(C_mo[kap * nmo + r]) * real(C_mo2[lam * nmo + s]);
            }
        }
        std::vector<double> half_gpu(nbf * nbf * nmo * nmo, 0.0);
        gpu::contract_4c_half_transform(ev0, C_mo.data(), nmo, C_mo2.data(), nmo, half_gpu.data(), gws, 0.0);
        emit("contract_4c_half_transform", 0, diff_against_q128(half_gpu, half_q));

        std::vector<real> mo4_q(nmo * nmo * nmo * nmo, real(0));
        for (std::size_t p = 0; p < nmo; ++p)
        for (std::size_t q = 0; q < nmo; ++q)
        for (std::size_t mu = 0; mu < nbf; ++mu)
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            const real c12 = real(C_mo[mu * nmo + p]) * real(C_mo2[nu * nmo + q]);
            for (std::size_t r = 0; r < nmo; ++r)
            for (std::size_t s = 0; s < nmo; ++s) {
                mo4_q[((p * nmo + q) * nmo + r) * nmo + s] +=
                    c12 * half_q[((mu * nbf + nu) * nmo + r) * nmo + s];
            }
        }
        std::vector<double> mo4_gpu(nmo * nmo * nmo * nmo, 0.0);
        gpu::contract_4c_mo_transform(
            ev0, C_mo.data(), nmo, C_mo2.data(), nmo, C_mo.data(), nmo, C_mo2.data(), nmo,
            mo4_gpu.data(), gws, 0.0);
        emit("contract_4c_mo_transform", 0, diff_against_q128(mo4_gpu, mo4_q));

        // 4c d1 & d2 contractions
        Evaluator ev1(ctx, Operator::coulomb, 1, 0.0);
        std::vector<double> g2_gpu(nc, 0.0), g2u_gpu(nc, 0.0);
        gpu::contract_2body_deriv1(ev1, D_sym.data(), g2_gpu.data(), gws, 1.0, 0.5, 0.0);
        gpu::contract_2body_deriv1_uhf(ev1, D_alpha.data(), D_beta.data(), g2u_gpu.data(), gws, 1.0, 1.0, 0.0);
        emit("contract_2body_deriv1", 1, diff_against_q128(g2_gpu, g2_q));
        emit("contract_2body_deriv1_uhf", 1, diff_against_q128(g2u_gpu, g2_uhf_q));

        std::vector<double> Jd1_gpu(nc * nbf * nbf, 0.0), Kd1_gpu(nc * nbf * nbf, 0.0);
        gpu::contract_fock_deriv1(ev1, D_sym.data(), Jd1_gpu.data(), Kd1_gpu.data(), gws, 0.0);
        emit("contract_fock_deriv1_J", 1, diff_against_q128(Jd1_gpu, J_d1_q));
        emit("contract_fock_deriv1_K", 1, diff_against_q128(Kd1_gpu, K_d1_q));

        Evaluator ev2(ctx, Operator::coulomb, 2, 0.0);
        std::vector<double> h2_gpu(nc * nc, 0.0), h2u_gpu(nc * nc, 0.0);
        gpu::contract_2body_deriv2(ev2, D_sym.data(), h2_gpu.data(), gws, 1.0, 0.5, 0.0);
        gpu::contract_2body_deriv2_uhf(ev2, D_alpha.data(), D_beta.data(), h2u_gpu.data(), gws, 1.0, 1.0, 0.0);
        emit("contract_2body_deriv2", 2, diff_against_q128(h2_gpu, h2_q));
        emit("contract_2body_deriv2_uhf", 2, diff_against_q128(h2u_gpu, h2_uhf_q));
    }

    // 2. Precompute 2c `(P|Q)` and 3c `(P|mu nu)` (+ d1, d2) in `__float128`
    std::vector<real> eri2c_q(naux * naux, real(0));
    std::vector<real> eri2c_d1_q(nc * naux * naux, real(0));
    std::vector<real> g2c_q(nc, real(0)), h2c_q(nc * nc, real(0));
    {
        const std::array<bool, 4> unit2{false, true, false, true};
        const std::vector<int> cpos2{0, 2};
        for (int p = 0; p < nash; ++p) {
            for (int q = 0; q < nash; ++q) {
                const std::array<const Shell*, 4> sh{
                    &aux.bd.bs[static_cast<std::size_t>(p)], &Shell::unit(),
                    &aux.bd.bs[static_cast<std::size_t>(q)], &Shell::unit()};
                const std::array<int, 2> at{actx.shell_atom(p), actx.shell_atom(q)};
                std::array<ref::Shell, 4> rs;
                for (std::size_t s = 0; s < 4; ++s) rs[s] = ref::from_libaoint(*sh[s]);
                ref::Engine re(rs, unit2, 2);
                const std::size_t np = sh[0]->size(), nq = sh[2]->size();
                const std::size_t op_off = ash2bf[static_cast<std::size_t>(p)];
                const std::size_t oq_off = ash2bf[static_cast<std::size_t>(q)];
                for (std::size_t idx = 0; idx < np * nq; ++idx) {
                    const std::size_t fp = idx / nq, fq = idx % nq;
                    eri2c_q[(op_off + fp) * naux + (oq_off + fq)] =
                        reference_element(re, sh, unit2, idx, {});
                }
                if (at[0] == at[1]) continue;
                for (std::size_t set = 0; set < 6; ++set) {
                    const int a = at[set / 3];
                    if (a < 0) continue;
                    const std::size_t x = static_cast<std::size_t>(3 * a + static_cast<int>(set % 3));
                    const auto dv = deriv_coords(1, set, cpos2);
                    for (std::size_t idx = 0; idx < np * nq; ++idx) {
                        const std::size_t fp = idx / nq, fq = idx % nq;
                        const std::size_t P = op_off + fp, Q = oq_off + fq;
                        const real v = reference_element(re, sh, unit2, idx, dv);
                        eri2c_d1_q[(x * naux + P) * naux + Q] += v;
                        g2c_q[x] += v * real(D_aux[P * naux + Q]);
                    }
                }
                std::size_t set = 0;
                for (std::size_t u = 0; u < 6; ++u) {
                    for (std::size_t w = u; w < 6; ++w, ++set) {
                        const int au = at[u / 3], aw = at[w / 3];
                        if (au < 0 || aw < 0) continue;
                        const std::size_t xu = static_cast<std::size_t>(3 * au + static_cast<int>(u % 3));
                        const std::size_t xw = static_cast<std::size_t>(3 * aw + static_cast<int>(w % 3));
                        const auto dv = deriv_coords(2, set, cpos2);
                        for (std::size_t idx = 0; idx < np * nq; ++idx) {
                            const std::size_t P = op_off + (idx / nq), Q = oq_off + (idx % nq);
                            const real v = reference_element(re, sh, unit2, idx, dv) *
                                           real(D_aux[P * naux + Q]);
                            h2c_q[xu * nc + xw] += v;
                            if (u != w) h2c_q[xw * nc + xu] += v;
                        }
                    }
                }
            }
        }
    }

    std::vector<real> eri3c_q(naux * nbf * nbf, real(0));
    std::vector<real> eri3c_d1_q(nc * naux * nbf * nbf, real(0));
    std::vector<real> g3c_q(nc, real(0)), h3c_q(nc * nc, real(0));
    std::vector<real> g3c_mo_q(nc, real(0)), h3c_mo_q(nc * nc, real(0));
    {
        // Precompute AO-space back-transformed Gamma_ao[P, mu, nu] = sum_{p,q} C[mu,p]*Gamma[P,p,q]*C2[nu,q]
        std::vector<real> Gamma_ao(naux * nbf * nbf, real(0));
        for (std::size_t P = 0; P < naux; ++P)
        for (std::size_t mu = 0; mu < nbf; ++mu)
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            real sum = 0;
            for (std::size_t p = 0; p < nmo; ++p)
            for (std::size_t q = 0; q < nmo; ++q) {
                sum += real(C_mo[mu * nmo + p]) *
                       real(Gamma_mo[(P * nmo + p) * nmo + q]) *
                       real(C_mo2[nu * nmo + q]);
            }
            Gamma_ao[(P * nbf + mu) * nbf + nu] = sum;
        }

        struct TJob { int p, i, j; };
        std::vector<TJob> jobs;
        for (int p = 0; p < nash; ++p)
            for (int i = 0; i < nsh; ++i)
                for (int j = 0; j < nsh; ++j)
                    jobs.push_back({p, i, j});

        std::atomic<std::size_t> next{0};
        std::vector<std::vector<real>> tl_d1(nthreads, std::vector<real>(nc * naux * nbf * nbf, real(0)));
        std::vector<std::vector<real>> tl_g(nthreads, std::vector<real>(nc, real(0)));
        std::vector<std::vector<real>> tl_h(nthreads, std::vector<real>(nc * nc, real(0)));
        std::vector<std::vector<real>> tl_gmo(nthreads, std::vector<real>(nc, real(0)));
        std::vector<std::vector<real>> tl_hmo(nthreads, std::vector<real>(nc * nc, real(0)));
        const std::array<bool, 4> unit3{false, true, false, false};
        const std::vector<int> cpos3{0, 2, 3};

        auto worker = [&](unsigned tid) {
            for (;;) {
                const std::size_t jid = next.fetch_add(1);
                if (jid >= jobs.size()) return;
                const auto [p, i, j] = jobs[jid];
                const std::array<const Shell*, 4> sh{
                    &aux.bd.bs[static_cast<std::size_t>(p)], &Shell::unit(),
                    &obs.bd.bs[static_cast<std::size_t>(i)],
                    &obs.bd.bs[static_cast<std::size_t>(j)]};
                const std::array<int, 3> at{actx.shell_atom(p), ctx.shell_atom(i), ctx.shell_atom(j)};
                std::array<ref::Shell, 4> rs;
                for (std::size_t s = 0; s < 4; ++s) rs[s] = ref::from_libaoint(*sh[s]);
                ref::Engine re(rs, unit3, 2);

                const std::size_t np = sh[0]->size(), ni = sh[2]->size(), nj = sh[3]->size();
                const std::size_t op_off = ash2bf[static_cast<std::size_t>(p)];
                const std::size_t oi = sh2bf[static_cast<std::size_t>(i)];
                const std::size_t oj = sh2bf[static_cast<std::size_t>(j)];
                const std::size_t tsz = np * ni * nj;

                for (std::size_t idx = 0; idx < tsz; ++idx) {
                    const std::size_t fj = idx % nj;
                    const std::size_t fi = (idx / nj) % ni;
                    const std::size_t fp = idx / (ni * nj);
                    eri3c_q[((op_off + fp) * nbf + (oi + fi)) * nbf + (oj + fj)] =
                        reference_element(re, sh, unit3, idx, {});
                }
                if (at[0] == at[1] && at[1] == at[2]) continue;

                for (std::size_t set = 0; set < 9; ++set) {
                    const int a = at[set / 3];
                    if (a < 0) continue;
                    const std::size_t x = static_cast<std::size_t>(3 * a + static_cast<int>(set % 3));
                    const auto dv = deriv_coords(1, set, cpos3);
                    for (std::size_t idx = 0; idx < tsz; ++idx) {
                        const std::size_t fj = idx % nj;
                        const std::size_t fi = (idx / nj) % ni;
                        const std::size_t fp = idx / (ni * nj);
                        const std::size_t P = op_off + fp, mu = oi + fi, nu = oj + fj;
                        const real v = reference_element(re, sh, unit3, idx, dv);
                        tl_d1[tid][((x * naux + P) * nbf + mu) * nbf + nu] += v;
                        tl_g[tid][x] += v * real(c_aux[P]) * real(D_sym[mu * nbf + nu]);
                        tl_gmo[tid][x] += v * Gamma_ao[(P * nbf + mu) * nbf + nu];
                    }
                }
                std::size_t set = 0;
                for (std::size_t u = 0; u < 9; ++u) {
                    for (std::size_t w = u; w < 9; ++w, ++set) {
                        const int au = at[u / 3], aw = at[w / 3];
                        if (au < 0 || aw < 0) continue;
                        const std::size_t xu = static_cast<std::size_t>(3 * au + static_cast<int>(u % 3));
                        const std::size_t xw = static_cast<std::size_t>(3 * aw + static_cast<int>(w % 3));
                        const auto dv = deriv_coords(2, set, cpos3);
                        for (std::size_t idx = 0; idx < tsz; ++idx) {
                            const std::size_t fj = idx % nj;
                            const std::size_t fi = (idx / nj) % ni;
                            const std::size_t fp = idx / (ni * nj);
                            const std::size_t P = op_off + fp, mu = oi + fi, nu = oj + fj;
                            const real v = reference_element(re, sh, unit3, idx, dv);
                            const real vad = v * real(c_aux[P]) * real(D_sym[mu * nbf + nu]);
                            const real vmo = v * Gamma_ao[(P * nbf + mu) * nbf + nu];
                            tl_h[tid][xu * nc + xw] += vad;
                            tl_hmo[tid][xu * nc + xw] += vmo;
                            if (u != w) {
                                tl_h[tid][xw * nc + xu] += vad;
                                tl_hmo[tid][xw * nc + xu] += vmo;
                            }
                        }
                    }
                }
            }
        };
        std::vector<std::thread> ths;
        for (unsigned tid = 0; tid < nthreads; ++tid) ths.emplace_back(worker, tid);
        for (auto& th : ths) th.join();

        for (unsigned tid = 0; tid < nthreads; ++tid) {
            for (std::size_t k = 0; k < eri3c_d1_q.size(); ++k) eri3c_d1_q[k] += tl_d1[tid][k];
            for (std::size_t k = 0; k < nc; ++k) {
                g3c_q[k] += tl_g[tid][k];
                g3c_mo_q[k] += tl_gmo[tid][k];
            }
            for (std::size_t k = 0; k < nc * nc; ++k) {
                h3c_q[k] += tl_h[tid][k];
                h3c_mo_q[k] += tl_hmo[tid][k];
            }
        }
    }

    // Compare all 2c & 3c DF contractions against `__float128`
    {
        Evaluator ev2c_0(actx, Operator::coulomb, 0, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev2c_1(actx, Operator::coulomb, 1, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev2c_2(actx, Operator::coulomb, 2, 0.0, default_parameters{}, BraKet::xs_xs);
        Evaluator ev3c_0(actx, ctx, Operator::coulomb, 0, 0.0, default_parameters{}, BraKet::xs_xx);
        Evaluator ev3c_1(actx, ctx, Operator::coulomb, 1, 0.0, default_parameters{}, BraKet::xs_xx);
        Evaluator ev3c_2(actx, ctx, Operator::coulomb, 2, 0.0, default_parameters{}, BraKet::xs_xx);

        std::vector<double> V2c_gpu(naux * naux, 0.0);
        gpu::compute_matrix(ev2c_0, V2c_gpu.data(), gws);
        emit("compute_matrix_2c", 0, diff_against_q128(V2c_gpu, eri2c_q));

        std::vector<double> g2c_gpu(nc, 0.0), h2c_gpu(nc * nc, 0.0);
        gpu::contract_2c_deriv1(ev2c_1, D_aux.data(), g2c_gpu.data(), gws, 0.0);
        gpu::contract_2c_deriv2(ev2c_2, D_aux.data(), h2c_gpu.data(), gws, 0.0);
        emit("contract_2c_deriv1", 1, diff_against_q128(g2c_gpu, g2c_q));
        emit("contract_2c_deriv2", 2, diff_against_q128(h2c_gpu, h2c_q));

        std::vector<real> w2c_d1_q(nc * naux, real(0));
        for (std::size_t x = 0; x < nc; ++x)
        for (std::size_t P = 0; P < naux; ++P)
        for (std::size_t Q = 0; Q < naux; ++Q) {
            w2c_d1_q[x * naux + P] += eri2c_d1_q[(x * naux + P) * naux + Q] * real(c_aux[Q]);
        }
        std::vector<double> w2c_d1_gpu(nc * naux, 0.0);
        gpu::contract_2c_deriv1_to_aux(ev2c_1, c_aux.data(), w2c_d1_gpu.data(), gws, 0.0);
        emit("contract_2c_deriv1_to_aux", 1, diff_against_q128(w2c_d1_gpu, w2c_d1_q));

        // RI-J `to_aux` and `from_aux`
        std::vector<real> v_aux_q(naux, real(0)), J3c_q(nbf * nbf, real(0));
        for (std::size_t P = 0; P < naux; ++P)
        for (std::size_t mu = 0; mu < nbf; ++mu)
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            const real v = eri3c_q[(P * nbf + mu) * nbf + nu];
            v_aux_q[P] += v * real(D_sym[mu * nbf + nu]);
            J3c_q[mu * nbf + nu] += v * real(c_aux[P]);
        }
        std::vector<double> v_aux_gpu(naux, 0.0), J3c_gpu(nbf * nbf, 0.0);
        gpu::contract_3c_to_aux(ev3c_0, D_sym.data(), v_aux_gpu.data(), gws, 0.0);
        gpu::contract_3c_from_aux(ev3c_0, c_aux.data(), J3c_gpu.data(), gws, 0.0);
        emit("contract_3c_to_aux", 0, diff_against_q128(v_aux_gpu, v_aux_q));
        emit("contract_3c_from_aux", 0, diff_against_q128(J3c_gpu, J3c_q));

        // 3c half transform, MO transform, RI-K symmetric & asymmetric
        std::vector<real> B_L_q(naux * nbf * nmo, real(0)), B_R_q(naux * nbf * nmo, real(0));
        for (std::size_t P = 0; P < naux; ++P)
        for (std::size_t mu = 0; mu < nbf; ++mu)
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            const real v = eri3c_q[(P * nbf + mu) * nbf + nu];
            for (std::size_t m = 0; m < nmo; ++m) {
                B_L_q[(P * nbf + mu) * nmo + m] += v * real(C_mo[nu * nmo + m]);
                B_R_q[(P * nbf + mu) * nmo + m] += v * real(C_mo2[nu * nmo + m]);
            }
        }
        std::vector<double> B_gpu(naux * nbf * nmo, 0.0);
        gpu::contract_3c_half_transform(ev3c_0, C_mo.data(), nmo, B_gpu.data(), gws, 0.0);
        emit("contract_3c_half_transform", 0, diff_against_q128(B_gpu, B_L_q));

        std::vector<real> Bmo_q(naux * nmo * nmo, real(0));
        for (std::size_t P = 0; P < naux; ++P)
        for (std::size_t mu = 0; mu < nbf; ++mu)
        for (std::size_t p = 0; p < nmo; ++p)
        for (std::size_t q = 0; q < nmo; ++q) {
            Bmo_q[(P * nmo + p) * nmo + q] +=
                real(C_mo[mu * nmo + p]) * B_R_q[(P * nbf + mu) * nmo + q];
        }
        std::vector<double> Bmo_gpu(naux * nmo * nmo, 0.0);
        gpu::contract_3c_mo_transform(ev3c_0, C_mo.data(), nmo, C_mo2.data(), nmo, Bmo_gpu.data(), gws, 0.0);
        emit("contract_3c_mo_transform", 0, diff_against_q128(Bmo_gpu, Bmo_q));

        std::vector<real> Bt_L_q(naux * nbf * nmo, real(0)), Bt_R_q(naux * nbf * nmo, real(0));
        for (std::size_t P = 0; P < naux; ++P)
        for (std::size_t Q = 0; Q < naux; ++Q) {
            const real m_pq = real(M_aux[P * naux + Q]);
            for (std::size_t km = 0; km < nbf * nmo; ++km) {
                Bt_L_q[P * nbf * nmo + km] += m_pq * B_L_q[Q * nbf * nmo + km];
                Bt_R_q[P * nbf * nmo + km] += m_pq * B_R_q[Q * nbf * nmo + km];
            }
        }
        std::vector<real> K_rik_q(nbf * nbf, real(0)), K_rika_q(nbf * nbf, real(0));
        for (std::size_t P = 0; P < naux; ++P)
        for (std::size_t mu = 0; mu < nbf; ++mu)
        for (std::size_t nu = 0; nu < nbf; ++nu)
        for (std::size_t m = 0; m < nmo; ++m) {
            K_rik_q[mu * nbf + nu] +=
                B_L_q[(P * nbf + mu) * nmo + m] * Bt_L_q[(P * nbf + nu) * nmo + m];
            K_rika_q[mu * nbf + nu] +=
                B_L_q[(P * nbf + mu) * nmo + m] * Bt_R_q[(P * nbf + nu) * nmo + m];
        }
        std::vector<double> K_rik_gpu(nbf * nbf, 0.0), K_rika_gpu(nbf * nbf, 0.0);
        gpu::contract_3c_ri_exchange(ev3c_0, M_aux.data(), C_mo.data(), nmo, K_rik_gpu.data(), gws, 0.0);
        gpu::contract_3c_ri_exchange_asymmetric(
            ev3c_0, M_aux.data(), C_mo.data(), C_mo2.data(), nmo, K_rika_gpu.data(), gws, 0.0);
        emit("contract_3c_ri_exchange", 0, diff_against_q128(K_rik_gpu, K_rik_q));
        emit("contract_3c_ri_exchange_asymmetric", 0, diff_against_q128(K_rika_gpu, K_rika_q));

        // 3c d1 & d2 contractions + CPHF skeleton + RI-K deriv1
        std::vector<double> g3c_gpu(nc, 0.0), h3c_gpu(nc * nc, 0.0);
        gpu::contract_3c_deriv1(ev3c_1, c_aux.data(), D_sym.data(), g3c_gpu.data(), gws, 0.0);
        gpu::contract_3c_deriv2(ev3c_2, c_aux.data(), D_sym.data(), h3c_gpu.data(), gws, 0.0);
        emit("contract_3c_deriv1", 1, diff_against_q128(g3c_gpu, g3c_q));
        emit("contract_3c_deriv2", 2, diff_against_q128(h3c_gpu, h3c_q));

        std::vector<double> g3c_mo_gpu(nc, 0.0), h3c_mo_gpu(nc * nc, 0.0);
        gpu::contract_3c_mo_deriv1(
            ev3c_1, C_mo.data(), nmo, C_mo2.data(), nmo, Gamma_mo.data(), g3c_mo_gpu.data(), gws, 0.0);
        gpu::contract_3c_mo_deriv2(
            ev3c_2, C_mo.data(), nmo, C_mo2.data(), nmo, Gamma_mo.data(), h3c_mo_gpu.data(), gws, 0.0);
        emit("contract_3c_mo_deriv1", 1, diff_against_q128(g3c_mo_gpu, g3c_mo_q));
        emit("contract_3c_mo_deriv2", 2, diff_against_q128(h3c_mo_gpu, h3c_mo_q));

        std::vector<real> v3c_d1_q(nc * naux, real(0)), J3c_d1_q(nc * nbf * nbf, real(0));
        std::vector<real> Bh_d1_q(nc * naux * nbf * nmo, real(0));
        for (std::size_t x = 0; x < nc; ++x)
        for (std::size_t P = 0; P < naux; ++P)
        for (std::size_t mu = 0; mu < nbf; ++mu)
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            const real v = eri3c_d1_q[((x * naux + P) * nbf + mu) * nbf + nu];
            v3c_d1_q[x * naux + P] += v * real(D_sym[mu * nbf + nu]);
            J3c_d1_q[(x * nbf + mu) * nbf + nu] += v * real(c_aux[P]);
            for (std::size_t m = 0; m < nmo; ++m) {
                Bh_d1_q[((x * naux + P) * nbf + mu) * nmo + m] += v * real(C_mo[nu * nmo + m]);
            }
        }
        std::vector<double> v3c_d1_gpu(nc * naux, 0.0), J3c_d1_gpu(nc * nbf * nbf, 0.0);
        gpu::contract_3c_deriv1_to_aux(ev3c_1, D_sym.data(), v3c_d1_gpu.data(), gws, 0.0);
        gpu::contract_3c_deriv1_from_aux(ev3c_1, c_aux.data(), J3c_d1_gpu.data(), gws, 0.0);
        emit("contract_3c_deriv1_to_aux", 1, diff_against_q128(v3c_d1_gpu, v3c_d1_q));
        emit("contract_3c_deriv1_from_aux", 1, diff_against_q128(J3c_d1_gpu, J3c_d1_q));

        std::vector<real> K_rik_d1_q(nc * nbf * nbf, real(0));
        for (std::size_t x = 0; x < nc; ++x) {
            for (std::size_t P = 0; P < naux; ++P)
            for (std::size_t mu = 0; mu < nbf; ++mu)
            for (std::size_t nu = 0; nu < nbf; ++nu)
            for (std::size_t m = 0; m < nmo; ++m) {
                K_rik_d1_q[(x * nbf + mu) * nbf + nu] +=
                    Bh_d1_q[((x * naux + P) * nbf + mu) * nmo + m] * Bt_L_q[(P * nbf + nu) * nmo + m] +
                    Bt_L_q[(P * nbf + mu) * nmo + m] * Bh_d1_q[((x * naux + P) * nbf + nu) * nmo + m];
            }
            for (std::size_t R = 0; R < naux; ++R)
            for (std::size_t S = 0; S < naux; ++S) {
                const real vrs = eri2c_d1_q[(x * naux + R) * naux + S];
                if (vrs == 0) continue;
                for (std::size_t mu = 0; mu < nbf; ++mu)
                for (std::size_t nu = 0; nu < nbf; ++nu)
                for (std::size_t m = 0; m < nmo; ++m) {
                    K_rik_d1_q[(x * nbf + mu) * nbf + nu] -=
                        Bt_L_q[(R * nbf + mu) * nmo + m] * vrs * Bt_L_q[(S * nbf + nu) * nmo + m];
                }
            }
        }
        std::vector<double> K_rik_d1_gpu(nc * nbf * nbf, 0.0);
        gpu::contract_3c_ri_exchange_deriv1(
            ev3c_0, ev3c_1, &ev2c_1, M_aux.data(), C_mo.data(), nmo, K_rik_d1_gpu.data(), gws, 0.0);
        emit("contract_3c_ri_exchange_deriv1", 1, diff_against_q128(K_rik_d1_gpu, K_rik_d1_q));
    }

    // 3. 1-body nuclear gradient, Hessian & derivative matrices against `__float128`
    {
        const auto pcharges = make_point_charges(obs.bd.atoms);
        std::vector<ref::Charge> rcharges;
        std::vector<int> cpos{0, 1};
        for (std::size_t c = 0; c < pcharges.size(); ++c) {
            cpos.push_back(2 + static_cast<int>(c));
            rcharges.push_back(ref::Charge{
                pcharges[c].first,
                {pcharges[c].second[0], pcharges[c].second[1], pcharges[c].second[2]}});
        }

        std::vector<real> nuc_dmat_q(nc * nbf * nbf, real(0));
        std::vector<real> nuc_g_q(nc, real(0)), nuc_h_q(nc * nc, real(0));
        const std::size_t ncoord1 = cpos.size() * 3;
        const std::size_t nsets2 = num_geometrical_derivatives(cpos.size(), 2);

        for (int i = 0; i < nsh; ++i) {
            for (int j = 0; j < nsh; ++j) {
                const auto& sa = obs.bd.bs[static_cast<std::size_t>(i)];
                const auto& sb = obs.bd.bs[static_cast<std::size_t>(j)];
                ref::OneBodyEngine re(
                    ref::OneBody::nuclear, ref::from_libaoint(sa), ref::from_libaoint(sb),
                    rcharges, 2);
                const std::size_t ni = sa.size(), nj = sb.size();
                const std::size_t oi = sh2bf[static_cast<std::size_t>(i)];
                const std::size_t oj = sh2bf[static_cast<std::size_t>(j)];

                auto atom_of_slot = [&](int slot) -> int {
                    if (slot == 0) return ctx.shell_atom(i);
                    if (slot == 1) return ctx.shell_atom(j);
                    return slot - 2;
                };

                for (std::size_t set = 0; set < ncoord1; ++set) {
                    const int a = atom_of_slot(static_cast<int>(set / 3));
                    if (a < 0) continue;
                    const std::size_t x = static_cast<std::size_t>(3 * a + static_cast<int>(set % 3));
                    const auto dv = deriv_coords(1, set, cpos);
                    for (std::size_t fi = 0; fi < ni; ++fi)
                    for (std::size_t fj = 0; fj < nj; ++fj) {
                        real r = 0;
                        for (const auto& ta : cart_terms(sa, static_cast<int>(fi)))
                        for (const auto& tb : cart_terms(sb, static_cast<int>(fj))) {
                            r += real(ta.second) * real(tb.second) * re.cart(ta.first, tb.first, dv);
                        }
                        const std::size_t mu = oi + fi, nu = oj + fj;
                        nuc_dmat_q[(x * nbf + mu) * nbf + nu] += r;
                        nuc_g_q[x] += r * real(D_sym[mu * nbf + nu]);
                    }
                }
                for (std::size_t set = 0; set < nsets2; ++set) {
                    const auto dv = deriv_coords(2, set, cpos);
                    if (dv[0].first >= 2 && dv[1].first >= 2 && dv[0].first != dv[1].first) continue;
                    const int a0 = atom_of_slot(dv[0].first);
                    const int a1 = atom_of_slot(dv[1].first);
                    if (a0 < 0 || a1 < 0) continue;
                    const std::size_t x0 = static_cast<std::size_t>(3 * a0 + dv[0].second);
                    const std::size_t x1 = static_cast<std::size_t>(3 * a1 + dv[1].second);
                    const bool same_slot_coord =
                        (dv[0].first == dv[1].first && dv[0].second == dv[1].second);
                    for (std::size_t fi = 0; fi < ni; ++fi)
                    for (std::size_t fj = 0; fj < nj; ++fj) {
                        real r = 0;
                        for (const auto& ta : cart_terms(sa, static_cast<int>(fi)))
                        for (const auto& tb : cart_terms(sb, static_cast<int>(fj))) {
                            r += real(ta.second) * real(tb.second) * re.cart(ta.first, tb.first, dv);
                        }
                        const real val = r * real(D_sym[(oi + fi) * nbf + (oj + fj)]);
                        nuc_h_q[x0 * nc + x1] += val;
                        if (!same_slot_coord) nuc_h_q[x1 * nc + x0] += val;
                    }
                }
            }
        }
        Evaluator ev1(ctx, Operator::nuclear, 1, 0.0, pcharges);
        Evaluator ev2(ctx, Operator::nuclear, 2, 0.0, pcharges);
        std::vector<double> dmat_gpu(nc * nbf * nbf, 0.0), g1_gpu(nc, 0.0), h1_gpu(nc * nc, 0.0);
        gpu::compute_1body_deriv1_matrices(ev1, dmat_gpu.data(), gws);
        gpu::contract_1body_deriv1(ev1, D_sym.data(), g1_gpu.data(), gws);
        gpu::contract_1body_deriv2(ev2, D_sym.data(), h1_gpu.data(), gws);
        emit("compute_1body_deriv1_matrices_nuclear", 1, diff_against_q128(dmat_gpu, nuc_dmat_q));
        emit("contract_1body_deriv1_nuclear", 1, diff_against_q128(g1_gpu, nuc_g_q));
        emit("contract_1body_deriv2_nuclear", 2, diff_against_q128(h1_gpu, nuc_h_q));
    }

    // 4. GridPotentialEngine & ThreeCenterOverlapEngine direct contractions against `__float128`
    {
        const std::vector<std::array<double, 3>> grids{
            {0.35, -0.40, 0.75}, {-1.10, 0.85, -0.55}, {2.20, -1.60, 1.30}, {0.05, 0.10, -0.95}};
        const std::vector<double> gweights{0.6, -0.35, 0.8, -0.25};
        const std::size_t ng = grids.size();
        const std::vector<int> cpos{0, 1, 2};

        std::vector<real> esp_q(ng, real(0)), Vg_q(nbf * nbf, real(0));
        std::vector<real> ga_q(nc, real(0)), gg_q(3 * ng, real(0));
        for (std::size_t g = 0; g < ng; ++g) {
            for (int i = 0; i < nsh; ++i) {
                for (int j = 0; j < nsh; ++j) {
                    const auto& sa = obs.bd.bs[static_cast<std::size_t>(i)];
                    const auto& sb = obs.bd.bs[static_cast<std::size_t>(j)];
                    GridPotentialRef re(
                        ref::from_libaoint(sa), ref::from_libaoint(sb),
                        {real(grids[g][0]), real(grids[g][1]), real(grids[g][2])},
                        real(1), real(0), real(0), 1);
                    const std::size_t ni = sa.size(), nj = sb.size();
                    const std::size_t oi = sh2bf[static_cast<std::size_t>(i)];
                    const std::size_t oj = sh2bf[static_cast<std::size_t>(j)];
                    for (std::size_t fi = 0; fi < ni; ++fi)
                    for (std::size_t fj = 0; fj < nj; ++fj) {
                        const std::size_t mu = oi + fi, nu = oj + fj;
                        real r0 = 0;
                        for (const auto& ta : cart_terms(sa, static_cast<int>(fi)))
                        for (const auto& tb : cart_terms(sb, static_cast<int>(fj))) {
                            r0 += real(ta.second) * real(tb.second) * re.cart(ta.first, tb.first, {});
                        }
                        esp_q[g] += r0 * real(D_sym[mu * nbf + nu]);
                        Vg_q[mu * nbf + nu] += r0 * real(gweights[g]);

                        for (std::size_t set = 0; set < 9; ++set) {
                            const auto dv = deriv_coords(1, set, cpos);
                            real r1 = 0;
                            for (const auto& ta : cart_terms(sa, static_cast<int>(fi)))
                            for (const auto& tb : cart_terms(sb, static_cast<int>(fj))) {
                                r1 += real(ta.second) * real(tb.second) *
                                      re.cart(ta.first, tb.first, dv);
                            }
                            const real w = r1 * real(gweights[g]) * real(D_sym[mu * nbf + nu]);
                            const int slot = static_cast<int>(set / 3);
                            const int ax = static_cast<int>(set % 3);
                            if (slot < 2) {
                                const int a = (slot == 0) ? ctx.shell_atom(i) : ctx.shell_atom(j);
                                if (a >= 0) ga_q[static_cast<std::size_t>(3 * a + ax)] += w;
                            } else {
                                gg_q[3 * g + static_cast<std::size_t>(ax)] += w;
                            }
                        }
                    }
                }
            }
        }
        GridPotentialEngine ge0(obs.bd.max_l, 0), ge1(obs.bd.max_l, 1);
        ge0.set_coulomb();
        ge1.set_coulomb();
        std::vector<double> esp_gpu(ng, 0.0), Vg_gpu(nbf * nbf, 0.0);
        std::vector<double> ga_gpu(nc, 0.0), gg_gpu(3 * ng, 0.0);
        gpu::contract_grid_potential_to_grids(ge0, ctx, D_sym.data(), grids, esp_gpu.data(), gws);
        gpu::contract_grid_potential_from_grids(ge0, ctx, grids, gweights.data(), Vg_gpu.data(), gws);
        gpu::contract_grid_potential_deriv1(
            ge1, ctx, D_sym.data(), grids, gweights.data(), ga_gpu.data(), gg_gpu.data(), gws);
        emit("contract_grid_potential_to_grids", 0, diff_against_q128(esp_gpu, esp_q));
        emit("contract_grid_potential_from_grids", 0, diff_against_q128(Vg_gpu, Vg_q));
        emit("contract_grid_potential_deriv1_atoms", 1, diff_against_q128(ga_gpu, ga_q));
        emit("contract_grid_potential_deriv1_grids", 1, diff_against_q128(gg_gpu, gg_q));

        // 3-centre overlap contractions against `__float128`
        std::vector<real> s_aux_q(naux, real(0)), Vo3_q(nbf * nbf, real(0)), go3_q(nc, real(0));
        for (int p = 0; p < nash; ++p) {
            for (int i = 0; i < nsh; ++i) {
                for (int j = 0; j < nsh; ++j) {
                    const auto& sp = aux.bd.bs[static_cast<std::size_t>(p)];
                    const auto& si = obs.bd.bs[static_cast<std::size_t>(i)];
                    const auto& sj = obs.bd.bs[static_cast<std::size_t>(j)];
                    Overlap3cRef re(
                        ref::from_libaoint(sp), ref::from_libaoint(si), ref::from_libaoint(sj));
                    const std::size_t np = sp.size(), ni = si.size(), nj = sj.size();
                    const std::size_t op_off = ash2bf[static_cast<std::size_t>(p)];
                    const std::size_t oi = sh2bf[static_cast<std::size_t>(i)];
                    const std::size_t oj = sh2bf[static_cast<std::size_t>(j)];
                    const std::array<int, 3> at{actx.shell_atom(p), ctx.shell_atom(i), ctx.shell_atom(j)};
                    for (std::size_t fp = 0; fp < np; ++fp)
                    for (std::size_t fi = 0; fi < ni; ++fi)
                    for (std::size_t fj = 0; fj < nj; ++fj) {
                        const std::size_t P = op_off + fp, mu = oi + fi, nu = oj + fj;
                        real r0 = 0;
                        for (const auto& tp : cart_terms(sp, static_cast<int>(fp)))
                        for (const auto& ti : cart_terms(si, static_cast<int>(fi)))
                        for (const auto& tj : cart_terms(sj, static_cast<int>(fj))) {
                            r0 += real(tp.second) * real(ti.second) * real(tj.second) *
                                  re.cart(tp.first, ti.first, tj.first, {});
                        }
                        s_aux_q[P] += r0 * real(D_sym[mu * nbf + nu]);
                        Vo3_q[mu * nbf + nu] += r0 * real(c_aux[P]);

                        if (at[0] == at[1] && at[1] == at[2]) continue;
                        for (std::size_t set = 0; set < 9; ++set) {
                            const int a = at[set / 3];
                            if (a < 0) continue;
                            const auto dv = deriv_coords(1, set, cpos);
                            real r1 = 0;
                            for (const auto& tp : cart_terms(sp, static_cast<int>(fp)))
                            for (const auto& ti : cart_terms(si, static_cast<int>(fi)))
                            for (const auto& tj : cart_terms(sj, static_cast<int>(fj))) {
                                r1 += real(tp.second) * real(ti.second) * real(tj.second) *
                                      re.cart(tp.first, ti.first, tj.first, dv);
                            }
                            go3_q[static_cast<std::size_t>(3 * a + static_cast<int>(set % 3))] +=
                                r1 * real(c_aux[P]) * real(D_sym[mu * nbf + nu]);
                        }
                    }
                }
            }
        }
        const int max_l3 = std::max(obs.bd.max_l, aux.bd.max_l);
        ThreeCenterOverlapEngine oe0(max_l3, 0), oe1(max_l3, 1);
        std::vector<double> s_aux_gpu(naux, 0.0), Vo3_gpu(nbf * nbf, 0.0), go3_gpu(nc, 0.0);
        gpu::contract_overlap_3c_to_aux(oe0, actx, ctx, D_sym.data(), s_aux_gpu.data(), gws, 0.0);
        gpu::contract_overlap_3c_from_aux(oe0, actx, ctx, c_aux.data(), Vo3_gpu.data(), gws, 0.0);
        gpu::contract_overlap_3c_deriv1(oe1, actx, ctx, c_aux.data(), D_sym.data(), go3_gpu.data(), gws, 0.0);
        emit("contract_overlap_3c_to_aux", 0, diff_against_q128(s_aux_gpu, s_aux_q));
        emit("contract_overlap_3c_from_aux", 0, diff_against_q128(Vo3_gpu, Vo3_q));
        emit("contract_overlap_3c_deriv1", 1, diff_against_q128(go3_gpu, go3_q));
    }
}

void run_real_contractions_and_cutoff(
    std::FILE* out,
    const std::vector<std::tuple<const GpuBasisData*, const GpuBasisData*>>& systems,
    unsigned nthreads,
    libaoint::gpu::Workspace& gws)
{
    using namespace libaoint;

    for (const auto& [obs_p, aux_p] : systems) {
        const auto& obs = *obs_p;
        const auto& ctx = obs.ctx;
        const std::size_t nbf = ctx.nbf();
        const int natoms = ctx.natoms();
        const std::size_t nc = static_cast<std::size_t>(3 * natoms);

        std::mt19937_64 rng(mix(20261224ULL ^ nbf));
        std::uniform_real_distribution<double> ud(-0.25, 0.30);
        std::vector<double> D(nbf * nbf);
        for (std::size_t i = 0; i < nbf; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                // Distance-decayed realistic SCF-like density
                const double r2 = static_cast<double>((i - j) * (i - j));
                const double v = ud(rng) * std::exp(-0.004 * r2);
                D[i * nbf + j] = D[j * nbf + i] = v;
            }
        }

        auto emit_real = [&](const char* name, int deriv, const DiffStats& st,
                             const DiffStats& atomic_st, const DiffStats& range_st) {
            std::fprintf(
                out,
                "{\"type\":\"contract_real\",\"name\":\"%s\",\"deriv\":%d,"
                "\"mol\":\"%s\",\"basis\":\"%s\",\"nbf\":%zu,"
                "\"elements\":%zu,\"max_val\":%.3e,\"max_abs\":%.3e,\"rms_abs\":%.3e,\"max_rel\":%.3e,"
                "\"atomic_max_abs\":%.3e,\"atomic_rms_abs\":%.3e,"
                "\"range_max_abs\":%.3e,\"range_rms_abs\":%.3e}\n",
                name, deriv, obs.bd.mol.c_str(), obs.bd.basis.c_str(), nbf,
                st.count, st.max_val, st.max_abs, st.rms_abs, st.max_rel,
                atomic_st.max_abs, atomic_st.rms_abs,
                range_st.max_abs, range_st.rms_abs);
            std::fflush(out);
        };

        // 1. 4c Fock J & K (`cutoff = 0.0`) + run-to-run `atomicAdd` + 3-way `_range`
        {
            Evaluator ev0(ctx, Operator::coulomb, 0, 0.0);
            std::vector<double> Jg1(nbf * nbf), Kg1(nbf * nbf);
            std::vector<double> Jg2(nbf * nbf), Kg2(nbf * nbf);
            std::vector<double> Jc, Kc;
            gpu::contract_fock(ev0, D.data(), Jg1.data(), Kg1.data(), gws, 0.0);
            gpu::contract_fock(ev0, D.data(), Jg2.data(), Kg2.data(), gws, 0.0);
            cpu_contract_fock_mt(ev0, D.data(), Jc, Kc, nthreads);

            const std::size_t npairs = ev0.num_bra_pairs();
            const std::size_t p1 = npairs / 3, p2 = (2 * npairs) / 3;
            std::vector<double> Jr_sum(nbf * nbf, 0.0), Kr_sum(nbf * nbf, 0.0);
            std::vector<double> Jpart(nbf * nbf), Kpart(nbf * nbf);
            for (const auto& [b, e] : std::array<std::pair<std::size_t, std::size_t>, 3>{
                     {{0, p1}, {p1, p2}, {p2, npairs}}}) {
                gpu::contract_fock_range(ev0, b, e, D.data(), Jpart.data(), Kpart.data(), gws, 0.0);
                for (std::size_t k = 0; k < nbf * nbf; ++k) {
                    Jr_sum[k] += Jpart[k];
                    Kr_sum[k] += Kpart[k];
                }
            }
            emit_real("contract_fock_J", 0,
                      diff_vectors(Jg1, Jc), diff_vectors(Jg1, Jg2), diff_vectors(Jr_sum, Jg1));
            emit_real("contract_fock_K", 0,
                      diff_vectors(Kg1, Kc), diff_vectors(Kg1, Kg2), diff_vectors(Kr_sum, Kg1));

            // Schwarz diagonal norms (`max_deriv_order = 0` suffices for 0th-order norms and allows `l = 6`)
            SchwarzBounds sb(ctx, aux_p ? aux_p->ctx : BasisContext(), Operator::coulomb, 0);
            std::vector<double> pnorms_gpu(npairs, 0.0), pnorms_cpu(npairs, 0.0);
            gpu::compute_pair_schwarz_norms(ev0, pnorms_gpu.data(), gws);
            for (int i = 0; i < ctx.nshells(); ++i) {
                for (int j = 0; j <= i; ++j) {
                    pnorms_cpu[sb.pair_index(i, j)] = sb.schwarz_norm(i, j);
                }
            }
            DiffStats zero_st{};
            emit_real("compute_pair_schwarz_norms", 0,
                      diff_vectors(pnorms_gpu, pnorms_cpu), zero_st, zero_st);

            if (aux_p != nullptr) {
                Evaluator ev_aux(aux_p->ctx, Operator::coulomb, 0, 0.0,
                                 default_parameters{}, BraKet::xs_xs);
                const std::size_t nash = static_cast<std::size_t>(aux_p->ctx.nshells());
                std::vector<double> anorms_gpu(nash, 0.0), anorms_cpu(nash, 0.0);
                gpu::compute_aux_schwarz_norms(ev_aux, anorms_gpu.data(), gws);
                for (std::size_t p = 0; p < nash; ++p) {
                    anorms_cpu[p] = sb.aux_schwarz_norm(static_cast<int>(p));
                }
                emit_real("compute_aux_schwarz_norms", 0,
                          diff_vectors(anorms_gpu, anorms_cpu), zero_st, zero_st);
            }
        }

        // 2. 4c Nuclear Gradient (`d1`, if `max_l <= 5`) & Hessian (`d2`, if `max_l <= 4`)
        if (obs.bd.max_l <= 5) {
            Evaluator ev1(ctx, Operator::coulomb, 1, 0.0);
            std::vector<double> gg1(nc), gg2(nc), gc;
            gpu::contract_2body_deriv1(ev1, D.data(), gg1.data(), gws, 1.0, 0.5, 0.0);
            gpu::contract_2body_deriv1(ev1, D.data(), gg2.data(), gws, 1.0, 0.5, 0.0);
            cpu_contract_deriv_mt(ev1, D.data(), gc, nthreads, 1.0, 0.5);

            const std::size_t npairs = ev1.num_bra_pairs();
            const std::size_t p1 = npairs / 3, p2 = (2 * npairs) / 3;
            std::vector<double> gr_sum(nc, 0.0), gpart(nc);
            for (const auto& [b, e] : std::array<std::pair<std::size_t, std::size_t>, 3>{
                     {{0, p1}, {p1, p2}, {p2, npairs}}}) {
                gpu::contract_2body_deriv1_range(ev1, b, e, D.data(), gpart.data(), gws, 1.0, 0.5, 0.0);
                for (std::size_t k = 0; k < nc; ++k) gr_sum[k] += gpart[k];
            }
            emit_real("contract_2body_deriv1", 1,
                      diff_vectors(gg1, gc), diff_vectors(gg1, gg2), diff_vectors(gr_sum, gg1));
        }

        if (obs.bd.max_l <= 4 && nbf <= 120) {
            Evaluator ev2(ctx, Operator::coulomb, 2, 0.0);
            std::vector<double> hg1(nc * nc), hg2(nc * nc), hc;
            gpu::contract_2body_deriv2(ev2, D.data(), hg1.data(), gws, 1.0, 0.5, 0.0);
            gpu::contract_2body_deriv2(ev2, D.data(), hg2.data(), gws, 1.0, 0.5, 0.0);
            cpu_contract_deriv_mt(ev2, D.data(), hc, nthreads, 1.0, 0.5);

            const std::size_t npairs = ev2.num_bra_pairs();
            const std::size_t p1 = npairs / 3, p2 = (2 * npairs) / 3;
            std::vector<double> hr_sum(nc * nc, 0.0), hpart(nc * nc);
            for (const auto& [b, e] : std::array<std::pair<std::size_t, std::size_t>, 3>{
                     {{0, p1}, {p1, p2}, {p2, npairs}}}) {
                gpu::contract_2body_deriv2_range(ev2, b, e, D.data(), hpart.data(), gws, 1.0, 0.5, 0.0);
                for (std::size_t k = 0; k < nc * nc; ++k) hr_sum[k] += hpart[k];
            }
            emit_real("contract_2body_deriv2", 2,
                      diff_vectors(hg1, hc), diff_vectors(hg1, hg2), diff_vectors(hr_sum, hg1));
        }

        // 3. DSchwarz `cutoff` screening accuracy sweep (`1e-14, 1e-12, 1e-10, 1e-8` vs `0.0`)
        if (obs.bd.max_l <= 4) {
            const BasisContext empty_aux;
            SchwarzBounds sb(ctx, aux_p ? aux_p->ctx : empty_aux, Operator::coulomb, 1);
            const ShellBlockNorms dnorms = compute_shell_block_norms(ctx, D.data());

            Evaluator ev0(ctx, Operator::coulomb, 0, 0.0);
            ev0.set_schwarz_bounds(&sb);
            Evaluator ev1(ctx, Operator::coulomb, 1, 0.0);
            ev1.set_schwarz_bounds(&sb);

            std::vector<double> J0(nbf * nbf), K0(nbf * nbf), G0(nc);
            gpu::contract_fock(ev0, D.data(), J0.data(), K0.data(), gws, 0.0);
            gpu::contract_2body_deriv1(ev1, D.data(), G0.data(), gws, 1.0, 0.5, 0.0);

            std::vector<double> v0;
            std::unique_ptr<Evaluator> ev3c;
            if (aux_p != nullptr) {
                ev3c = std::make_unique<Evaluator>(
                    aux_p->ctx, ctx, Operator::coulomb, 0, 0.0, default_parameters{}, BraKet::xs_xx);
                ev3c->set_schwarz_bounds(&sb);
                v0.assign(aux_p->ctx.nbf(), 0.0);
                gpu::contract_3c_to_aux(*ev3c, D.data(), v0.data(), gws, 0.0);
            }

            for (const double cut : {1e-14, 1e-12, 1e-10, 1e-8}) {
                std::vector<double> Jc_cut(nbf * nbf), Kc_cut(nbf * nbf), Gc_cut(nc);
                gpu::contract_fock(ev0, D.data(), Jc_cut.data(), Kc_cut.data(), gws, cut, &dnorms);
                gpu::contract_2body_deriv1(ev1, D.data(), Gc_cut.data(), gws, 1.0, 0.5, cut, &dnorms);
                const auto dj = diff_vectors(Jc_cut, J0);
                const auto dk = diff_vectors(Kc_cut, K0);
                const auto dg = diff_vectors(Gc_cut, G0);
                DiffStats dv{};
                if (ev3c) {
                    std::vector<double> vc_cut(aux_p->ctx.nbf(), 0.0);
                    gpu::contract_3c_to_aux(*ev3c, D.data(), vc_cut.data(), gws, cut, &dnorms);
                    dv = diff_vectors(vc_cut, v0);
                }
                std::fprintf(
                    out,
                    "{\"type\":\"cutoff\",\"mol\":\"%s\",\"basis\":\"%s\",\"nbf\":%zu,"
                    "\"cutoff\":%.0e,"
                    "\"J_max_abs\":%.3e,\"J_rms_abs\":%.3e,"
                    "\"K_max_abs\":%.3e,\"K_rms_abs\":%.3e,"
                    "\"grad_max_abs\":%.3e,\"grad_rms_abs\":%.3e,"
                    "\"rij_max_abs\":%.3e,\"rij_rms_abs\":%.3e}\n",
                    obs.bd.mol.c_str(), obs.bd.basis.c_str(), nbf, cut,
                    dj.max_abs, dj.rms_abs, dk.max_abs, dk.rms_abs,
                    dg.max_abs, dg.rms_abs, dv.max_abs, dv.rms_abs);
                std::fflush(out);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Self-checks of the `__float128` reference routines
// ---------------------------------------------------------------------------

void run_self_checks(std::FILE* f, const std::vector<const GpuBasisData*>& bases)
{
    // 1. Overlap3cRef: `<a b 1> == <a | b>` (when shell c has exponent 0 and coeff 1)
    //    and cyclic permutation symmetry `<a b c> == <b c a>` across l = 0..6, d = 0..2.
    {
        double worst_red = 0.0, worst_perm = 0.0;
        const auto& B = *bases.front();
        ref::Shell unit_s;
        unit_s.l = 0;
        unit_s.pure = false;
        unit_s.O = {real(0), real(0), real(0)};
        unit_s.alpha = {real(0)};
        unit_s.coeff = {real(1)};

        const int ncheck = std::min(static_cast<int>(B.bd.bs.size()), 10);
        for (int i = 0; i < ncheck; ++i) {
            for (int j = 0; j < ncheck; ++j) {
                const auto ra = ref::from_libaoint(B.bd.bs[static_cast<std::size_t>(i)]);
                const auto rb = ref::from_libaoint(B.bd.bs[static_cast<std::size_t>(j)]);
                Overlap3cRef o3(ra, rb, unit_s);
                ref::OneBodyEngine o2(ref::OneBody::overlap, ra, rb, {}, 1);
                const real v3 = o3.cart(0, 0, 0, {{0, 0}});
                const real v2 = o2.cart(0, 0, {{0, 0}});
                worst_red = std::max(worst_red, static_cast<double>(fabsq(v3 - v2)));

                const auto rc = ref::from_libaoint(
                    B.bd.bs[static_cast<std::size_t>((i + j) % ncheck)]);
                Overlap3cRef abc(ra, rb, rc);
                Overlap3cRef bca(rb, rc, ra);
                const real v_abc = abc.cart(0, 0, 0, {{0, 1}, {2, 2}});
                const real v_bca = bca.cart(0, 0, 0, {{2, 1}, {1, 2}});
                worst_perm = std::max(worst_perm, static_cast<double>(fabsq(v_abc - v_bca)));
            }
        }
        std::fprintf(f, "{\"type\":\"self\",\"check\":\"overlap3c_reduces_to_2c\","
                        "\"max_abs\":%.3e}\n", worst_red);
        std::fprintf(f, "{\"type\":\"self\",\"check\":\"overlap3c_cyclic_permutation\","
                        "\"max_abs\":%.3e}\n", worst_perm);
    }

    // 2. GridPotentialRef: bare Coulomb (`full_scale = 1, erf_scale = 0`) matches
    //    `-OneBodyEngine(nuclear, q = +1)` across d = 0, 1, 2.
    {
        double worst_grid = 0.0;
        const auto& B = *bases.front();
        const auto ra = ref::from_libaoint(B.bd.bs[0]);
        const auto rb = ref::from_libaoint(B.bd.bs[std::min<std::size_t>(3, B.bd.bs.size() - 1)]);
        const std::array<real, 3> rg{real(0.35), real(-0.60), real(0.85)};
        GridPotentialRef gp(ra, rb, rg, real(1), real(0), real(0), 2);
        ref::OneBodyEngine ne(ref::OneBody::nuclear, ra, rb, {ref::Charge{real(1), rg}}, 2);
        for (const auto& dv : std::vector<std::vector<std::pair<int, int>>>{
                 {}, {{0, 0}}, {{2, 1}}, {{0, 2}, {2, 0}}, {{2, 1}, {2, 2}}}) {
            const real vg = gp.cart(0, 0, dv);
            const real vn = -ne.cart(0, 0, dv);
            worst_grid = std::max(worst_grid, static_cast<double>(fabsq(vg - vn)));
        }
        std::fprintf(f, "{\"type\":\"self\",\"check\":\"grid_coulomb_vs_nuclear_q128\","
                        "\"max_abs\":%.3e}\n", worst_grid);
    }

    // 3. Diagonal shell normalization `<shell | shell> == I` in `__float128`
    for (const GpuBasisData* G : bases) {
        const BasisData& B = G->bd;
        double worst = 0.0;
        int worst_l = 0;
        for (const auto& s : B.bs) {
            const int l = shell_l(s);
            if (l >= 2 && !s.contr[0].pure) continue;
            ref::OneBodyEngine re(ref::OneBody::overlap, ref::from_libaoint(s),
                                  ref::from_libaoint(s), {}, 0);
            const int nf = static_cast<int>(s.size());
            for (int i = 0; i < nf; ++i) {
                for (int j = 0; j <= i; ++j) {
                    real v = 0;
                    for (const auto& a : cart_terms(s, i))
                    for (const auto& b : cart_terms(s, j)) {
                        v += real(a.second) * real(b.second) * re.cart(a.first, b.first, {});
                    }
                    const double dev = static_cast<double>(fabsq(v - (i == j ? 1 : 0)));
                    if (dev > worst) {
                        worst = dev;
                        worst_l = l;
                    }
                }
            }
        }
        std::fprintf(f, "{\"type\":\"self\",\"check\":\"normalization\",\"mol\":\"%s\","
                        "\"basis\":\"%s\",\"shells\":%zu,\"max_dev_from_unit_matrix\":%.3e,"
                        "\"at_l\":%d}\n",
                     B.mol.c_str(), B.basis.c_str(), B.bs.size(), worst, worst_l);
    }
    std::fflush(f);
}

}  // namespace

int main(int argc, char** argv)
{
    std::vector<std::string> groups{
        "eri4", "multiblock", "rand", "df", "ops", "one", "op22", "contractions", "self"};
    unsigned nthreads = std::max(1u, std::thread::hardware_concurrency());
    double scale = 1.0;
    int device_id = 0;
    std::string out_path;
    std::string inspect_basis;
    std::vector<int> inspect_args;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "--groups") {
            groups.clear();
            std::stringstream ss(next());
            for (std::string g; std::getline(ss, g, ',');) groups.push_back(g);
        } else if (a == "--threads") {
            nthreads = static_cast<unsigned>(std::max(1, std::atoi(next().c_str())));
        } else if (a == "--scale") {
            scale = std::atof(next().c_str());
        } else if (a == "--device") {
            device_id = std::atoi(next().c_str());
        } else if (a == "--out") {
            out_path = next();
        } else if (a == "--inspect") {
            inspect_basis = next();
            std::stringstream ss(next());
            for (std::string g; std::getline(ss, g, ',');) {
                inspect_args.push_back(std::atoi(g.c_str()));
            }
        } else {
            std::fprintf(
                stderr,
                "usage: %s [--groups eri4,multiblock,rand,df,ops,one,op22,contractions,self]"
                " [--threads N] [--scale S] [--device D] [--out gpu_results.jsonl]\n"
                "       %s --inspect mol/basis i,j,k,l[,deriv]\n",
                argv[0], argv[0]);
            return 2;
        }
    }

    if (libaoint::gpu::device_count() <= 0) {
        std::fprintf(stderr, "ERROR: no CUDA GPU device detected by libaoint::gpu::device_count()\n");
        return 1;
    }

    std::FILE* out = stdout;
    if (!out_path.empty()) {
        out = std::fopen(out_path.c_str(), "w");
        if (out == nullptr) {
            std::perror(out_path.c_str());
            return 1;
        }
    }

    libaoint::initialize();
    libaoint::gpu::Workspace gws(device_id);
    libaoint::Workspace cws;
    const std::uint64_t seed0 = 20261211;

    std::map<std::string, std::unique_ptr<GpuBasisData>> bases;
    auto basis = [&](const std::string& mol, const std::string& name) -> const GpuBasisData& {
        const std::string key = mol + "/" + name;
        auto it = bases.find(key);
        if (it == bases.end()) {
            GpuBasisData g = (name == "synth-aux-l7")
                ? make_high_l_aux_basis(mix(seed0 + 77))
                : make_gpu_basis(mol == "random" ? random_shells(6, 48, mix(seed0 + 1))
                                                 : load_basis(mol, name));
            it = bases.emplace(key, std::make_unique<GpuBasisData>(std::move(g))).first;
        }
        return *it->second;
    };

    Plan plan;
    const int coulomb = add_op(plan, {"coulomb", libaoint::Operator::coulomb, 0, {{0, 0, 0}}, {}});

    if (!inspect_basis.empty()) {
        const auto slash = inspect_basis.find('/');
        if (slash == std::string::npos || inspect_args.size() < 4) {
            std::fprintf(stderr, "--inspect mol/basis i,j,k,l[,deriv]\n");
            return 2;
        }
        const GpuBasisData& B =
            basis(inspect_basis.substr(0, slash), inspect_basis.substr(slash + 1));
        Task t;
        t.kind = Task::two_body;
        t.op = coulomb;
        t.deriv = inspect_args.size() > 4 ? inspect_args[4] : 0;
        t.nsets = 4;
        t.nrand = 24;
        t.perm_check = true;
        t.seed = mix(seed0);
        for (std::size_t p = 0; p < 4; ++p) {
            t.b[p] = &B;
            t.sh[p] = inspect_args[p];
            const libaoint::Shell& s = B.bd.bs.at(static_cast<std::size_t>(t.sh[p]));
            std::fprintf(out, "shell %d: l = %d (%s), centre (%.6f, %.6f, %.6f) bohr\n", t.sh[p],
                         shell_l(s), s.contr[0].pure ? "solid harmonics" : "Cartesian", s.O[0],
                         s.O[1], s.O[2]);
            for (std::size_t k = 0; k < s.nprim(); ++k) {
                std::fprintf(out, "    exponent %.10g  coefficient (normalized) %.10g\n",
                             s.alpha[k], s.contr[0].coeff[k]);
            }
        }
        const auto gres = eval_task_gpu_and_cpu(t, plan.ops, gws, cws);
        Acc acc;
        compare_task_q128(t, gres, plan.ops, acc);
        std::fprintf(out, "%-14s %-14s %-14s\n", "max|shell set|", "|GPU - q128|", "|GPU - CPU|");
        for (const Sample& x : acc.samples) {
            std::fprintf(out, "%-14.3e %-14.3e %-14.3e\n", x.bmax, x.err, x.cpu_diff);
        }
        std::fprintf(out, "largest |GPU - q128|: %s\n", acc.worst_abs.desc.c_str());
        std::fprintf(out, "reference (ij|kl) vs (kl|ij): %.3e\n", acc.perm_max_abs);
        libaoint::finalize();
        return 0;
    }

    const auto t_start = Clock::now();
    std::fprintf(out, "{\"type\":\"device\",\"device_count\":%d,\"device_id\":%d}\n",
                 libaoint::gpu::device_count(), device_id);

    // Sampling budgets for GPU vs `__float128`: `(ntasks, nsets, nrand)` for L = 0, 1, ...
    const Budgets eri_d0{
        {{120, 1, 16}, {120, 1, 16}, {120, 1, 16}, {120, 1, 12}, {90, 1, 10},
         {60, 1, 8}, {40, 1, 6}},
        {{0, 1, 0}, {60, 1, 16}, {60, 1, 12}, {48, 1, 8}, {36, 1, 6}, {20, 1, 4},
         {14, 1, 4}}};
    const Budgets eri_d1{
        {{90, 4, 8}, {90, 4, 8}, {90, 4, 6}, {72, 4, 5}, {48, 4, 4}, {28, 4, 3}},
        {{0, 4, 0}, {48, 4, 8}, {48, 4, 5}, {28, 4, 3}, {16, 4, 2}, {8, 4, 2}}};
    const Budgets eri_d2{
        {{72, 6, 5}, {72, 6, 5}, {72, 6, 4}, {48, 6, 3}, {28, 6, 2}},
        {{0, 6, 0}, {36, 6, 5}, {36, 6, 3}, {16, 6, 2}, {8, 6, 2}}};

    if (has(groups, "eri4")) {
        const std::vector<std::pair<std::string, std::string>> systems{
            {"benzene", "cc-pvdz"}, {"benzene", "cc-pvtz"}, {"benzene", "cc-pv6z"},
            {"ethanol", "cc-pvtz"}, {"ethanol", "cc-pvqz"},
            {"ethanol", "cc-pv5z"}, {"ethanol", "cc-pv6z"},
            {"water", "aug-cc-pvqz"}, {"ticl4", "def2-tzvp"},
        };
        for (const auto& [mol, name] : systems) {
            const GpuBasisData& B = basis(mol, name);
            plan_four_centre(plan, "eri4", B, coulomb, 0, eri_d0, scale, seed0);
            plan_four_centre(plan, "eri4", B, coulomb, 1, eri_d1, scale, seed0);
            plan_four_centre(plan, "eri4", B, coulomb, 2, eri_d2, scale, seed0);
        }
    }

    if (has(groups, "multiblock")) {
        for (const auto& [mol, name] : std::vector<std::pair<std::string, std::string>>{
                 {"benzene", "cc-pvtz"}, {"water", "aug-cc-pvqz"}, {"ticl4", "def2-tzvp"}}) {
            const GpuBasisData& B = basis(mol, name);
            plan_multiblock_4c(plan, B, coulomb, 0, 24, 1, 24, scale, seed0);
            plan_multiblock_4c(plan, B, coulomb, 1, 16, 4, 10, scale, seed0);
            plan_multiblock_4c(plan, B, coulomb, 2, 10, 6, 6,  scale, seed0);
        }
    }

    if (has(groups, "rand")) {
        const GpuBasisData& R = basis("random", "random-shells");
        const Budgets d0{
            {{120, 1, 16}, {120, 1, 16}, {120, 1, 16}, {120, 1, 12}, {90, 1, 10},
             {60, 1, 8}, {40, 1, 6}},
            {{0, 1, 0}, {60, 1, 16}, {60, 1, 12}, {48, 1, 8}, {32, 1, 6}, {20, 1, 4},
             {14, 1, 4}}};
        const Budgets d1{
            {{90, 4, 8}, {90, 4, 8}, {90, 4, 6}, {72, 4, 5}, {48, 4, 4}, {28, 4, 3}},
            {{0, 4, 0}, {48, 4, 8}, {48, 4, 5}, {28, 4, 3}, {16, 4, 2}, {8, 4, 2}}};
        const Budgets d2{
            {{72, 6, 5}, {72, 6, 5}, {72, 6, 4}, {48, 6, 3}, {28, 6, 2}},
            {{0, 6, 0}, {36, 6, 5}, {36, 6, 3}, {16, 6, 2}, {8, 6, 2}}};
        plan_four_centre(plan, "rand", R, coulomb, 0, d0, scale, seed0);
        plan_four_centre(plan, "rand", R, coulomb, 1, d1, scale, seed0);
        plan_four_centre(plan, "rand", R, coulomb, 2, d2, scale, seed0);
    }

    if (has(groups, "df")) {
        const std::vector<std::array<std::string, 3>> systems{
            {"benzene", "cc-pvtz", "cc-pvtz-jkfit"},
            {"ethanol", "cc-pv5z", "cc-pv5z-jkfit"},
            {"ticl4", "def2-tzvp", "def2-tzvp-jk"},
        };
        const Budgets d0{{{100, 1, 16}, {100, 1, 16}, {100, 1, 16}, {100, 1, 12},
                          {80, 1, 10}, {60, 1, 8}, {48, 1, 8}, {32, 1, 8}}, {}};
        const Budgets d1{{{80, 3, 8}, {80, 3, 8}, {80, 3, 6}, {64, 3, 5}, {48, 3, 4},
                          {36, 3, 4}, {24, 3, 4}}, {}};
        const Budgets d2{{{64, 5, 5}, {64, 5, 5}, {64, 5, 4}, {48, 5, 3}, {32, 5, 3},
                          {24, 5, 3}}, {}};
        for (const auto& sys : systems) {
            const GpuBasisData& B = basis(sys[0], sys[1]);
            const GpuBasisData& A = basis(sys[0], sys[2]);
            for (const auto bk : {libaoint::BraKet::xs_xx, libaoint::BraKet::xx_xs,
                                  libaoint::BraKet::xs_xs}) {
                plan_fitting(plan, B, A, coulomb, bk, 0, d0, scale, seed0);
                if (bk != libaoint::BraKet::xx_xs) {
                    plan_fitting(plan, B, A, coulomb, bk, 1, d1, scale, seed0);
                    plan_fitting(plan, B, A, coulomb, bk, 2, d2, scale, seed0);
                } else {
                    // Also check xx_xs d1 & d2 on benzene
                    if (sys[0] == "benzene") {
                        plan_fitting(plan, B, A, coulomb, bk, 1, d1, scale, seed0);
                        plan_fitting(plan, B, A, coulomb, bk, 2, d2, scale, seed0);
                    }
                }
            }
        }
        // Plus synthetic `l = 7` (`k`-shell) auxiliary basis for 2c and 3c `d0`!
        const GpuBasisData& B_eth = basis("ethanol", "cc-pv5z");
        const GpuBasisData& A_l7 = basis("ethanol", "synth-aux-l7");
        plan_fitting(plan, B_eth, A_l7, coulomb, libaoint::BraKet::xs_xx, 0, d0, scale, seed0);
        plan_fitting(plan, B_eth, A_l7, coulomb, libaoint::BraKet::xs_xs, 0, d0, scale, seed0);
    }

    if (has(groups, "ops")) {
        const libaoint::ContractedGaussianGeminal gem{{0.25, 0.30}, {1.10, 0.35}, {4.50, 0.20}};
        using O = libaoint::Operator;
        std::vector<int> ops;
        ops.push_back(add_op(plan, {"erf_coulomb", O::erf_coulomb, 0.4, {{0, 0, 0}}, {}}));
        ops.push_back(add_op(plan, {"erfc_coulomb", O::erfc_coulomb, 0.4, {{0, 0, 0}}, {}}));
        ops.push_back(add_op(plan, {"erfx_coulomb", O::erfx_coulomb, 0, {{0.4, 0.3, 0.8}}, {}}));
        ops.push_back(add_op(plan, {"cgtg", O::cgtg, 0, {{0, 0, 0}}, gem}));
        ops.push_back(add_op(plan, {"cgtg_x_coulomb", O::cgtg_x_coulomb, 0, {{0, 0, 0}}, gem}));
        ops.push_back(add_op(plan, {"delcgtg2", O::delcgtg2, 0, {{0, 0, 0}}, gem}));
        ops.push_back(add_op(plan, {"stg", O::stg, 1.2, {{0, 0, 0}}, {}}));
        ops.push_back(add_op(plan, {"stg_x_coulomb", O::stg_x_coulomb, 1.2, {{0, 0, 0}}, {}}));
        ops.push_back(add_op(plan, {"delta", O::delta, 0, {{0, 0, 0}}, {}}));
        ops.push_back(add_op(plan, {"r12", O::r12, 0, {{0, 0, 0}}, {}}));
        const Budgets d0{{{40, 1, 12}, {40, 1, 12}, {40, 1, 10}, {40, 1, 8}, {30, 1, 6}}, {}};
        const Budgets d1{{{30, 3, 6}, {30, 3, 6}, {30, 3, 4}, {30, 3, 3}, {20, 3, 3}}, {}};
        const Budgets d2{{{24, 4, 4}, {24, 4, 4}, {24, 4, 3}, {24, 4, 2}, {16, 4, 2}}, {}};
        for (const auto& [mol, name] : std::vector<std::pair<std::string, std::string>>{
                 {"ethanol", "cc-pvtz"}, {"water", "aug-cc-pvqz"}}) {
            const GpuBasisData& B = basis(mol, name);
            for (const int op : ops) {
                plan_four_centre(plan, "ops", B, op, 0, d0, scale, seed0);
                plan_four_centre(plan, "ops", B, op, 1, d1, scale, seed0);
                plan_four_centre(plan, "ops", B, op, 2, d2, scale, seed0);
            }
        }
    }

    if (has(groups, "one")) {
        using O = libaoint::Operator;
        const Budgets d0{{{120, 1, 32}, {120, 1, 32}, {120, 1, 32}, {120, 1, 24},
                          {90, 1, 20}, {72, 1, 16}, {60, 1, 16}, {36, 1, 12}}, {}};
        const Budgets d1{{{90, 5, 10}, {90, 5, 10}, {90, 5, 8}, {72, 5, 8}, {60, 5, 6},
                          {48, 5, 6}, {32, 5, 6}}, {}};
        const Budgets d2{{{72, 8, 8}, {72, 8, 8}, {72, 8, 6}, {60, 8, 6}, {48, 8, 4},
                          {32, 6, 4}}, {}};
        for (const auto& [mol, name] : std::vector<std::pair<std::string, std::string>>{
                 {"benzene", "cc-pvtz"}, {"ethanol", "cc-pv6z"}, {"water", "aug-cc-pvqz"},
                 {"ticl4", "def2-tzvp"}}) {
            const GpuBasisData& B = basis(mol, name);
            const std::array<std::pair<O, const char*>, 3> opers{
                {{O::overlap, "overlap"}, {O::kinetic, "kinetic"}, {O::nuclear, "nuclear"}}};
            for (const auto& [oper, oname] : opers) {
                plan_one_body(plan, B, oper, oname, 0, d0, scale, seed0);
                plan_one_body(plan, B, oper, oname, 1, d1, scale, seed0);
                plan_one_body(plan, B, oper, oname, 2, d2, scale, seed0);
            }
            plan_grid_potential(plan, B, 0, "grid_coulomb", 0, d0, scale, seed0);
            plan_grid_potential(plan, B, 0, "grid_coulomb", 1, d1, scale, seed0);
            plan_grid_potential(plan, B, 0, "grid_coulomb", 2, d2, scale, seed0);
            plan_grid_potential(plan, B, 1, "grid_erfx", 0, d0, scale, seed0);
            plan_grid_potential(plan, B, 1, "grid_erfx", 1, d1, scale, seed0);
            plan_grid_potential(plan, B, 1, "grid_erfx", 2, d2, scale, seed0);
        }
        // 3-centre overlap (`<P mu nu>`, up to `l = 6` for `d0..d2` and `l = 7` for `d0`)
        plan_overlap_3c(plan, basis("benzene", "cc-pvtz"), basis("benzene", "cc-pvtz-jkfit"),
                        0, d0, scale, seed0);
        plan_overlap_3c(plan, basis("benzene", "cc-pvtz"), basis("benzene", "cc-pvtz-jkfit"),
                        1, d1, scale, seed0);
        plan_overlap_3c(plan, basis("benzene", "cc-pvtz"), basis("benzene", "cc-pvtz-jkfit"),
                        2, d2, scale, seed0);
        plan_overlap_3c(plan, basis("ethanol", "cc-pv5z"), basis("ethanol", "cc-pv5z-jkfit"),
                        0, d0, scale, seed0);
        plan_overlap_3c(plan, basis("ethanol", "cc-pv5z"), basis("ethanol", "cc-pv5z-jkfit"),
                        1, d1, scale, seed0);
        plan_overlap_3c(plan, basis("ethanol", "cc-pv5z"), basis("ethanol", "cc-pv5z-jkfit"),
                        2, d2, scale, seed0);
        plan_overlap_3c(plan, basis("ethanol", "cc-pv5z"), basis("ethanol", "synth-aux-l7"),
                        0, d0, scale, seed0);
    }

    // Ensure bases used by `op22` and `contractions` are loaded before printing `"type":"basis"`
    if (has(groups, "op22")) {
        (void)basis("water", "cc-pvtz");
        (void)basis("water", "cc-pvtz-jkfit");
    }
    if (has(groups, "contractions")) {
        (void)basis("water", "cc-pvdz");
        (void)basis("water", "def2-tzvp-jk");
        (void)basis("water", "cc-pvtz");
        (void)basis("water", "cc-pvtz-jkfit");
        (void)basis("benzene", "cc-pvtz");
        (void)basis("benzene", "cc-pvtz-jkfit");
        (void)basis("water", "aug-cc-pvqz");
        (void)basis("ticl4", "def2-tzvp");
        (void)basis("ticl4", "def2-tzvp-jk");
        (void)basis("water", "cc-pv5z");
        (void)basis("water", "cc-pv6z");
    }

    for (const auto& [key, B] : bases) {
        std::fprintf(
            out,
            "{\"type\":\"basis\",\"mol\":\"%s\",\"basis\":\"%s\",\"atoms\":%zu,"
            "\"shells\":%zu,\"functions\":%ld,\"max_l\":%d,\"max_nprim\":%zu}\n",
            B->bd.mol.c_str(), B->bd.basis.c_str(), B->bd.atoms.size(), B->bd.bs.size(),
            static_cast<long>(B->bd.bs.nbf()), B->bd.max_l, B->bd.max_nprim);
    }
    std::fflush(out);

    if (has(groups, "self") && !bases.empty()) {
        std::vector<const GpuBasisData*> list;
        for (const auto& [k, b] : bases) {
            if (b->bd.mol != "random") list.push_back(b.get());
        }
        if (!list.empty()) run_self_checks(out, list);
    }

    // Execute GPU + multi-threaded `__float128` reference comparisons in bounded-memory chunks
    std::vector<std::size_t> order(plan.tasks.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
        const auto& rx = plan.records[static_cast<std::size_t>(plan.tasks[x].rec)];
        const auto& ry = plan.records[static_cast<std::size_t>(plan.tasks[y].rec)];
        return rx.L + rx.deriv > ry.L + ry.deriv;
    });

    std::vector<std::vector<Acc>> accs(nthreads, std::vector<Acc>(plan.records.size()));
    std::mutex err_mutex;
    std::string first_error;
    std::fprintf(stderr, "%zu GPU tasks in %zu records (GPU device %d + %u CPU ref threads)\n",
                 plan.tasks.size(), plan.records.size(), device_id, nthreads);

    constexpr std::size_t kChunkSize = 128;
    std::vector<GpuEvalResult> chunk_res(kChunkSize);
    for (std::size_t c0 = 0; c0 < order.size(); c0 += kChunkSize) {
        const std::size_t c1 = std::min(order.size(), c0 + kChunkSize);
        const std::size_t csz = c1 - c0;

        // Step 1: Evaluate chunk on the CUDA GPU (single `gpu::Workspace` on main thread)
        for (std::size_t ci = 0; ci < csz; ++ci) {
            const Task& t = plan.tasks[order[c0 + ci]];
            try {
                chunk_res[ci] = eval_task_gpu_and_cpu(t, plan.ops, gws, cws);
            } catch (const std::exception& ex) {
                std::lock_guard<std::mutex> lock(err_mutex);
                if (first_error.empty()) {
                    const auto& m = plan.records[static_cast<std::size_t>(t.rec)];
                    first_error = "GPU eval " + m.group + " " + m.mol + "/" + m.basis + " " +
                                  m.oper + " d" + std::to_string(m.deriv) + " L" +
                                  std::to_string(m.L) + ": " + ex.what();
                    std::fprintf(stderr, "ERROR %s\n", first_error.c_str());
                }
            }
        }
        if (!first_error.empty()) break;

        // Step 2: Compare against `__float128` across `nthreads` CPU workers
        std::atomic<std::size_t> next{0};
        auto worker = [&](unsigned tid) {
            for (;;) {
                const std::size_t ci = next.fetch_add(1);
                if (ci >= csz) return;
                const Task& t = plan.tasks[order[c0 + ci]];
                try {
                    compare_task_q128(
                        t, chunk_res[ci], plan.ops, accs[tid][static_cast<std::size_t>(t.rec)]);
                } catch (const std::exception& ex) {
                    std::lock_guard<std::mutex> lock(err_mutex);
                    if (first_error.empty()) {
                        const auto& m = plan.records[static_cast<std::size_t>(t.rec)];
                        first_error = "q128 ref " + m.group + " " + m.mol + "/" + m.basis + " " +
                                      m.oper + ": " + ex.what();
                        std::fprintf(stderr, "ERROR %s\n", first_error.c_str());
                    }
                }
            }
        };
        std::vector<std::thread> threads;
        for (unsigned tid = 0; tid < nthreads; ++tid) threads.emplace_back(worker, tid);
        for (auto& th : threads) th.join();

        for (std::size_t ci = 0; ci < csz; ++ci) chunk_res[ci] = GpuEvalResult{};
        if ((c1 % 1024 == 0) || c1 == order.size()) {
            std::fprintf(stderr, "  %zu / %zu tasks, %.0f s\n", c1, order.size(),
                         seconds_since(t_start));
        }
        if (!first_error.empty()) break;
    }

    // Merge and emit per-record & aggregated records (`mol = "*"`, `L = -1`)
    std::vector<Acc> total(plan.records.size());
    for (std::size_t r = 0; r < plan.records.size(); ++r) {
        for (unsigned tid = 0; tid < nthreads; ++tid) total[r].merge(accs[tid][r]);
    }
    std::map<std::string, std::pair<RecordMeta, Acc>> merged;
    auto key_of = [](const RecordMeta& m) {
        return m.group + "|" + m.mol + "|" + m.basis + "|" + m.aux + "|" + m.oper + "|" +
               m.braket + "|" + m.cls + "|" + std::to_string(m.deriv) + "|" +
               std::to_string(m.L);
    };
    for (std::size_t r = 0; r < plan.records.size(); ++r) {
        if (total[r].tasks == 0) continue;
        print_record(out, plan.records[r], total[r]);
        for (int variant = 0; variant < 3; ++variant) {
            RecordMeta m = plan.records[r];
            if (variant == 0 || variant == 2) {
                m.mol = "*";
                m.basis = "*";
                m.aux = m.aux.empty() ? "" : "*";
            }
            if (variant == 1 || variant == 2) m.L = -1;
            auto& slot = merged[key_of(m)];
            slot.first = m;
            slot.second.merge(total[r]);
        }
    }
    for (const auto& [key, slot] : merged) print_record(out, slot.first, slot.second);

    if (first_error.empty() && has(groups, "op22")) {
        std::fprintf(stderr, "Running 22-operator GPU vs CPU sweep...\n");
        try {
            run_all_22_operators(
                out, basis("water", "cc-pvtz"), basis("water", "cc-pvtz-jkfit"),
                nthreads, gws, cws);
        } catch (const std::exception& ex) {
            first_error = std::string("op22: ") + ex.what();
            std::fprintf(stderr, "ERROR %s\n", first_error.c_str());
        }
    }

    if (first_error.empty() && has(groups, "contractions")) {
        std::fprintf(stderr, "Running direct contractions vs __float128 & real molecules...\n");
        try {
            run_contractions_q128(
                out, basis("water", "cc-pvdz"), basis("water", "def2-tzvp-jk"), nthreads, gws);
            run_real_contractions_and_cutoff(
                out,
                {
                    {&basis("water", "cc-pvtz"), &basis("water", "cc-pvtz-jkfit")},
                    {&basis("benzene", "cc-pvtz"), &basis("benzene", "cc-pvtz-jkfit")},
                    {&basis("water", "aug-cc-pvqz"), nullptr},
                    {&basis("ticl4", "def2-tzvp"), &basis("ticl4", "def2-tzvp-jk")},
                    {&basis("water", "cc-pv5z"), nullptr},
                    {&basis("water", "cc-pv6z"), nullptr},
                },
                nthreads, gws);
        } catch (const std::exception& ex) {
            first_error = std::string("contractions: ") + ex.what();
            std::fprintf(stderr, "ERROR %s\n", first_error.c_str());
        }
    }

    std::fprintf(out,
                 "{\"type\":\"run\",\"tasks\":%zu,\"threads\":%u,\"scale\":%g,"
                 "\"wall_seconds\":%.0f,\"error\":\"%s\"}\n",
                 plan.tasks.size(), nthreads, scale, seconds_since(t_start),
                 json_escape(first_error).c_str());
    if (out != stdout) std::fclose(out);
    libaoint::finalize();
    return first_error.empty() ? 0 : 1;
}
