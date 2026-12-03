// SPDX-License-Identifier: Apache-2.0
//
// gtoint::Engine: libint2-style front end over the internal ERI engine
// (src/engine/).
//
// Pipeline of one compute call:
//   1. libint2 shells -> engine md_eri::Shell (coefficients divided by the
//      x^l primitive normalization, which the engine re-applies);
//   2. the engine evaluates Cartesian integrals (PH+MD or Rys dispatch) or their
//      first / second derivatives (shift-and-fold) in its per-component
//      normalized Cartesian convention;
//   3. every shell axis is converted to libint2's convention: Cartesian
//      components rescaled to the common x^l normalization, and solid
//      harmonics formed for pure shells;
//   4. shell sets are ordered as libint2 orders geometrical derivatives.

#include "gtoint/engine.h"

#include "engine/eri_quartet.hpp"
#include "engine/md_eri.hpp"
#include "solid_harmonics.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <utility>

namespace gtoint {

namespace km = engine::md_eri;

namespace {

std::atomic<bool> g_initialized{false};

bool is_supported_operator(Operator oper)
{
    return oper == Operator::coulomb || oper == Operator::erf_coulomb ||
           oper == Operator::erfc_coulomb;
}

bool is_2body_braket(BraKet b)
{
    return b == BraKet::xx_xx || b == BraKet::xs_xx || b == BraKet::xx_xs ||
           b == BraKet::xs_xs;
}

// which of the four positions hold the unit shell
std::array<bool, 4> unit_positions(BraKet b)
{
    switch (b) {
    case BraKet::xs_xx: return {false, true, false, false};
    case BraKet::xx_xs: return {false, false, false, true};
    case BraKet::xs_xs: return {false, true, false, true};
    default: return {false, false, false, false};
    }
}

void to_engine_shell(const Shell& s, km::Shell& out)
{
    if (s.contr.size() != 1) {
        throw std::invalid_argument(
            "gtoint::Engine: generally contracted shells are not supported "
            "(split them into one contraction per shell)");
    }
    const auto& c = s.contr[0];
    out.l = c.l;
    out.center = s.O;
    out.is_sp = false;
    out.primitives.resize(s.alpha.size());
    for (std::size_t p = 0; p < s.alpha.size(); ++p) {
        const double a = s.alpha[p];
        out.primitives[p].exponent = a;
        // divide by the x^l primitive norm that the engine applies
        out.primitives[p].coefficient =
            (a == 0.0) ? c.coeff[p]
                       : c.coeff[p] / km::primitive_cartesian_normalization(a, {c.l, 0, 0});
    }
}

void make_unit_shell(const std::array<double, 3>& center, km::Shell& out)
{
    out.l = 0;
    out.center = center;
    out.is_sp = false;
    out.primitives.resize(1);
    out.primitives[0].exponent = 0.0;
    out.primitives[0].coefficient = 1.0;
}

// Conversion of one shell axis from the engine's Cartesian convention to the
// libint2 output convention, as a sparse operator out[j] += coef * in[k]:
//   Cartesian l >= 2 : out[k] = in[k] / corr[k]   (common x^l normalization)
//   solid harmonics  : out[m] = sum_k C[m][k] / corr[k] * in[k]
//   s, p Cartesian   : identity
struct SparseEntry {
    int out;
    int in;
    double coef;
};

struct AxisOp {
    bool identity = true;
    const SparseEntry* entries = nullptr;
    std::size_t nentries = 0;
    int n_in = 1;
    int n_out = 1;
};

struct AxisTables {
    std::vector<SparseEntry> cart;
    std::vector<SparseEntry> pure;
};

const AxisTables& axis_tables(int l)
{
    constexpr int kMaxTableL = engine::kEngineMaxL;
    static std::array<AxisTables, kMaxTableL + 1> tables;
    static std::array<std::once_flag, kMaxTableL + 1> once;
    std::call_once(once[static_cast<std::size_t>(l)], [l] {
        auto& t = tables[static_cast<std::size_t>(l)];
        const int nc = static_cast<int>(ncart(l));
        const double* corr = engine::cartesian_component_corrections(l);
        for (int c = 0; c < nc; ++c) t.cart.push_back({c, c, 1.0 / corr[c]});
        const auto& C = detail::cart2pure(l);
        const int np = 2 * l + 1;
        for (int m = 0; m < np; ++m) {
            for (int c = 0; c < nc; ++c) {
                const double v = C[static_cast<std::size_t>(m * nc + c)];
                if (v != 0.0) t.pure.push_back({m, c, v / corr[c]});
            }
        }
    });
    return tables[static_cast<std::size_t>(l)];
}

AxisOp make_axis_op(int l, bool pure)
{
    AxisOp op;
    op.n_in = static_cast<int>(ncart(l));
    op.n_out = op.n_in;
    if (pure && l >= 1) {
        const auto& e = axis_tables(l).pure;
        op.identity = false;
        op.entries = e.data();
        op.nentries = e.size();
        op.n_out = 2 * l + 1;
    } else if (l >= 2) {
        const auto& e = axis_tables(l).cart;
        op.identity = false;
        op.entries = e.data();
        op.nentries = e.size();
    }
    return op;
}

// dst[o, j, i] = sum_{(j, k, c)} c * src[o, k, i]
void apply_axis(const double* __restrict__ src, double* __restrict__ dst, int outer,
                int inner, const AxisOp& op)
{
    const std::size_t in_block = static_cast<std::size_t>(op.n_in) * inner;
    const std::size_t out_block = static_cast<std::size_t>(op.n_out) * inner;
    for (int o = 0; o < outer; ++o) {
        const double* s = src + static_cast<std::size_t>(o) * in_block;
        double* d = dst + static_cast<std::size_t>(o) * out_block;
        std::fill(d, d + out_block, 0.0);
        for (std::size_t e = 0; e < op.nentries; ++e) {
            const SparseEntry& en = op.entries[e];
            const double c = en.coef;
            const double* sr = s + static_cast<std::size_t>(en.in) * inner;
            double* dr = d + static_cast<std::size_t>(en.out) * inner;
            for (int i = 0; i < inner; ++i) dr[i] += c * sr[i];
        }
    }
}

// Convert one engine Cartesian shell set into the output convention.
void convert_shellset(const std::array<AxisOp, 4>& ops, const double* src,
                      double* dst, double prescale, std::vector<double>& tmp_a,
                      std::vector<double>& tmp_b)
{
    std::array<int, 4> dims{ops[0].n_in, ops[1].n_in, ops[2].n_in, ops[3].n_in};
    int nops = 0;
    for (const auto& op : ops) nops += op.identity ? 0 : 1;
    const double* cur = src;
    int done = 0;
    for (int axis = 0; axis < 4; ++axis) {
        const AxisOp& op = ops[static_cast<std::size_t>(axis)];
        if (op.identity) continue;
        ++done;
        int outer = 1, inner = 1;
        for (int a = 0; a < axis; ++a) outer *= dims[static_cast<std::size_t>(a)];
        for (int a = axis + 1; a < 4; ++a) inner *= dims[static_cast<std::size_t>(a)];
        double* target = dst;
        if (done < nops) {
            auto& buf = (cur == tmp_a.data()) ? tmp_b : tmp_a;
            buf.resize(static_cast<std::size_t>(outer) * op.n_out * inner);
            target = buf.data();
        }
        apply_axis(cur, target, outer, inner, op);
        dims[static_cast<std::size_t>(axis)] = op.n_out;
        cur = target;
    }
    const std::size_t n_out_total =
        static_cast<std::size_t>(dims[0]) * dims[1] * dims[2] * dims[3];
    if (nops == 0) {
        if (prescale == 1.0) {
            std::copy(src, src + n_out_total, dst);
        } else {
            for (std::size_t i = 0; i < n_out_total; ++i) dst[i] = prescale * src[i];
        }
    } else if (prescale != 1.0) {
        for (std::size_t i = 0; i < n_out_total; ++i) dst[i] *= prescale;
    }
}

struct ThreadScratch {
    std::array<km::Shell, 4> shells;
    std::vector<double> cart;
    std::vector<double> cart_erf;
    std::vector<double> tmp_a;
    std::vector<double> tmp_b;
};

ThreadScratch& thread_scratch()
{
    static thread_local ThreadScratch scratch;
    return scratch;
}

// Evaluate the engine's Cartesian shell sets.  Layout of `cart`:
//   deriv 0: one set; deriv 1: 12 sets indexed 3*pos+axis; deriv 2: one set
//   per (p <= q) slot, slot index from `slot_of`.
void compute_engine_sets(int deriv_order, const engine::QuartetConfig& config,
                         const std::array<const km::Shell*, 4>& shells,
                         unsigned center_mask, std::size_t set_size,
                         const std::array<int, 144>& slot_of, int nslots,
                         std::vector<double>& cart)
{
    if (deriv_order == 0) {
        cart.resize(set_size);
        engine::compute_cartesian_quartet(config, *shells[0], *shells[1], *shells[2],
                                          *shells[3], cart.data());
    } else if (deriv_order == 1) {
        cart.resize(12 * set_size);
        std::array<double*, 12> out{};
        for (int k = 0; k < 12; ++k) {
            out[static_cast<std::size_t>(k)] = cart.data() + static_cast<std::size_t>(k) * set_size;
        }
        engine::compute_cartesian_quartet_deriv1(config, shells, center_mask, out);
    } else {
        cart.resize(static_cast<std::size_t>(nslots) * set_size);
        std::array<double*, 144> out{};
        for (int k = 0; k < 144; ++k) {
            const int slot = slot_of[static_cast<std::size_t>(k)];
            out[static_cast<std::size_t>(k)] =
                slot >= 0 ? cart.data() + static_cast<std::size_t>(slot) * set_size : nullptr;
        }
        engine::compute_cartesian_quartet_deriv2(config, shells, center_mask, out);
    }
}

// Fill the shell sets of centre `dropped` from those of the centres in
// `eval_mask` (engine Cartesian layout of compute_engine_sets).
void fill_by_translational_invariance(int deriv_order, unsigned eval_mask, int dropped,
                                      std::size_t set_size, const std::array<int, 144>& slot_of,
                                      std::vector<double>& cart)
{
    auto set = [&](std::size_t index) { return cart.data() + index * set_size; };
    if (deriv_order == 1) {
        for (int axis = 0; axis < 3; ++axis) {
            double* dst = set(static_cast<std::size_t>(3 * dropped + axis));
            std::fill(dst, dst + set_size, 0.0);
            for (int c = 0; c < 4; ++c) {
                if ((eval_mask & (1u << c)) == 0) continue;
                const double* src = set(static_cast<std::size_t>(3 * c + axis));
                for (std::size_t i = 0; i < set_size; ++i) dst[i] -= src[i];
            }
        }
        return;
    }
    // second derivatives: H is symmetric, slots hold p <= q
    auto slot = [&](int p, int q) {
        if (p > q) std::swap(p, q);
        return set(static_cast<std::size_t>(slot_of[static_cast<std::size_t>(p * 12 + q)]));
    };
    // H(Xi, Dj) = -sum_{Y evaluated} H(Xi, Yj)
    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double* dst = slot(3 * X + i, 3 * dropped + j);
                std::fill(dst, dst + set_size, 0.0);
                for (int Y = 0; Y < 4; ++Y) {
                    if ((eval_mask & (1u << Y)) == 0) continue;
                    const double* src = slot(3 * X + i, 3 * Y + j);
                    for (std::size_t k = 0; k < set_size; ++k) dst[k] -= src[k];
                }
            }
        }
    }
    // H(Di, Dj) = -sum_{X evaluated} H(Xi, Dj)
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* dst = slot(3 * dropped + i, 3 * dropped + j);
            std::fill(dst, dst + set_size, 0.0);
            for (int X = 0; X < 4; ++X) {
                if ((eval_mask & (1u << X)) == 0) continue;
                const double* src = slot(3 * X + i, 3 * dropped + j);
                for (std::size_t k = 0; k < set_size; ++k) dst[k] -= src[k];
            }
        }
    }
}

}  // namespace

void initialize(bool) { g_initialized = true; }
void finalize() { g_initialized = false; }
bool initialized() { return g_initialized; }

Engine::Engine() = default;
Engine::~Engine() = default;

Engine::Engine(const Engine& other)
    : oper_(other.oper_),
      braket_(other.braket_),
      deriv_order_(other.deriv_order_),
      max_nprim_(other.max_nprim_),
      max_l_(other.max_l_),
      precision_(other.precision_),
      omega_(other.omega_),
      prescale_(other.prescale_),
      rys_mode_(other.rys_mode_)
{
}

Engine::Engine(Engine&& other) noexcept = default;

Engine& Engine::operator=(const Engine& other)
{
    if (this != &other) {
        oper_ = other.oper_;
        braket_ = other.braket_;
        deriv_order_ = other.deriv_order_;
        max_nprim_ = other.max_nprim_;
        max_l_ = other.max_l_;
        precision_ = other.precision_;
        omega_ = other.omega_;
        prescale_ = other.prescale_;
        rys_mode_ = other.rys_mode_;
        storage_.clear();
        targets_.clear();
    }
    return *this;
}

Engine& Engine::operator=(Engine&& other) noexcept = default;

void Engine::validate_configuration() const
{
    if (!is_supported_operator(oper_)) {
        throw std::invalid_argument(
            "gtoint::Engine: only Operator::coulomb, erf_coulomb and erfc_coulomb "
            "are implemented");
    }
    if (!is_2body_braket(braket_)) {
        throw std::invalid_argument("gtoint::Engine: invalid braket for a two-body operator");
    }
    if (deriv_order_ < 0 || deriv_order_ > GTOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument(
            "gtoint::Engine: deriv_order must be 0, 1 or 2");
    }
    if (max_l_ < 0) {
        throw std::invalid_argument("gtoint::Engine: max_l must be non-negative");
    }
    if (max_l_ > max_am(deriv_order_)) {
        throw lmax_exceeded("ERI", static_cast<std::size_t>(max_am(deriv_order_)),
                            static_cast<std::size_t>(max_l_));
    }
}

unsigned int Engine::nshellsets() const
{
    if (oper_ == Operator::invalid) return 0;
    // for two-body brakets rank() counts the real (non-unit) shells
    const auto ncenter = static_cast<std::size_t>(rank(braket_));
    return static_cast<unsigned int>(
        num_geometrical_derivatives(ncenter, static_cast<std::size_t>(deriv_order_)));
}

Engine& Engine::set(Operator oper)
{
    oper_ = oper;
    if (!is_2body_braket(braket_)) braket_ = default_braket(oper);
    validate_configuration();
    return *this;
}

Engine& Engine::set(BraKet braket)
{
    braket_ = braket;
    validate_configuration();
    return *this;
}

Engine& Engine::set_precision(scalar_type prec)
{
    precision_ = prec;
    return *this;
}

Engine& Engine::prescale_by(scalar_type factor)
{
    prescale_ = factor;
    return *this;
}

Engine& Engine::set_max_nprim(std::size_t n)
{
    max_nprim_ = n;
    return *this;
}

const Engine::target_ptr_vec& Engine::compute1(const Shell&, const Shell&)
{
    throw std::logic_error("gtoint::Engine: one-body integrals are not provided by gtoint");
}

const Engine::target_ptr_vec& Engine::compute_n(std::size_t nargs, const Shell* const* shells)
{
    if (oper_ == Operator::invalid) throw using_default_initialized();
    const Shell& unit = Shell::unit();
    if (nargs == 4) {
        return compute2_impl(*shells[0], *shells[1], *shells[2], *shells[3], nullptr, nullptr);
    }
    if (nargs == 3) {
        if (braket_ == BraKet::xs_xx) {
            return compute2_impl(*shells[0], unit, *shells[1], *shells[2], nullptr, nullptr);
        }
        if (braket_ == BraKet::xx_xs) {
            return compute2_impl(*shells[0], *shells[1], *shells[2], unit, nullptr, nullptr);
        }
        throw std::invalid_argument(
            "gtoint::Engine::compute: 3 shells require BraKet::xs_xx or BraKet::xx_xs");
    }
    if (nargs == 2) {
        if (braket_ == BraKet::xs_xs) {
            return compute2_impl(*shells[0], unit, *shells[1], unit, nullptr, nullptr);
        }
        throw std::invalid_argument(
            "gtoint::Engine::compute: 2 shells require BraKet::xs_xs "
            "(one-body integrals are not provided)");
    }
    throw std::invalid_argument("gtoint::Engine::compute: wrong number of shells");
}

const Engine::target_ptr_vec& Engine::compute2_impl(const Shell& bra1, const Shell& bra2,
                                                    const Shell& ket1, const Shell& ket2,
                                                    const ShellPair* spbra,
                                                    const ShellPair* spket)
{
    if (oper_ == Operator::invalid) throw using_default_initialized();

    const std::array<const Shell*, 4> in{&bra1, &bra2, &ket1, &ket2};
    const auto unit = unit_positions(braket_);
    const unsigned nsets = nshellsets();

    // fully screened shell pairs: report "no integrals" like libint2
    if ((spbra != nullptr && spbra->primpairs.empty()) ||
        (spket != nullptr && spket->primpairs.empty())) {
        targets_.assign(nsets, nullptr);
        return targets_;
    }

    ThreadScratch& scr = thread_scratch();
    std::array<const km::Shell*, 4> kshells{};
    std::array<AxisOp, 4> ops{};
    std::array<int, 4> center_of_pos{-1, -1, -1, -1};
    unsigned center_mask = 0;
    int ncenter = 0;
    std::size_t out_size = 1;
    std::size_t cart_size = 1;
    for (int pos = 0; pos < 4; ++pos) {
        const auto p = static_cast<std::size_t>(pos);
        if (unit[p]) continue;
        const Shell& s = *in[p];
        if (s.contr.size() != 1) {
            throw std::invalid_argument(
                "gtoint::Engine: generally contracted shells are not supported");
        }
        const int l = s.contr[0].l;
        if (l > max_l_) {
            throw lmax_exceeded("ERI", static_cast<std::size_t>(max_l_),
                                static_cast<std::size_t>(l));
        }
        to_engine_shell(s, scr.shells[p]);
        kshells[p] = &scr.shells[p];
        ops[p] = make_axis_op(l, s.contr[0].pure);
        center_of_pos[p] = ncenter++;
        center_mask |= 1u << pos;
        out_size *= static_cast<std::size_t>(ops[p].n_out);
        cart_size *= static_cast<std::size_t>(ops[p].n_in);
    }
    for (int pos = 0; pos < 4; ++pos) {
        const auto p = static_cast<std::size_t>(pos);
        if (!unit[p]) continue;
        // the unit shell is the constant 1; put it on its partner's centre
        const std::size_t partner = (pos == 1) ? 0 : 2;
        make_unit_shell(in[partner]->O, scr.shells[p]);
        kshells[p] = &scr.shells[p];
        ops[p] = AxisOp{};
    }

    // deriv-2 slots: (p, q), p <= q, both on real centres
    std::array<int, 144> slot_of{};
    slot_of.fill(-1);
    int nslots = 0;
    if (deriv_order_ == 2) {
        for (int p = 0; p < 12; ++p) {
            if ((center_mask & (1u << (p / 3))) == 0) continue;
            for (int q = p; q < 12; ++q) {
                if ((center_mask & (1u << (q / 3))) == 0) continue;
                slot_of[static_cast<std::size_t>(p * 12 + q)] = nslots++;
            }
        }
    }

    // integrals in the engine's Cartesian convention
    engine::QuartetConfig config;
    config.basis_lmax = std::min(max_l_, engine::kEngineMaxL);
    config.rys_hrr_only = (rys_mode_ == RysMode::hrr);
    config.precision = precision_;
    const bool zero_operator = (oper_ == Operator::erf_coulomb && omega_ == 0.0);
    if (oper_ == Operator::erf_coulomb) config.omega = omega_;
    // Translational invariance (as in libint2): the derivatives with respect
    // to one centre follow from the others, d/dD = -(d/dA + d/dB + d/dC).
    // The centre with the highest l is the one not evaluated, since its
    // raised (l+1, l+2) quartets are the most expensive.
    int dropped = -1;
    if (deriv_order_ >= 1 && ncenter >= 2) {
        for (int pos = 0; pos < 4; ++pos) {
            if ((center_mask & (1u << pos)) == 0) continue;
            if (dropped < 0 || scr.shells[static_cast<std::size_t>(pos)].l >
                                   scr.shells[static_cast<std::size_t>(dropped)].l) {
                dropped = pos;
            }
        }
    }
    const unsigned eval_mask = dropped >= 0 ? (center_mask & ~(1u << dropped)) : center_mask;
    if (!zero_operator) {
        compute_engine_sets(deriv_order_, config, kshells, eval_mask, cart_size,
                            slot_of, nslots, scr.cart);
        if (oper_ == Operator::erfc_coulomb && omega_ != 0.0) {
            engine::QuartetConfig lr = config;
            lr.omega = omega_;
            compute_engine_sets(deriv_order_, lr, kshells, eval_mask, cart_size,
                                slot_of, nslots, scr.cart_erf);
            for (std::size_t i = 0; i < scr.cart.size(); ++i) scr.cart[i] -= scr.cart_erf[i];
        }
        if (dropped >= 0) {
            fill_by_translational_invariance(deriv_order_, eval_mask, dropped, cart_size,
                                             slot_of, scr.cart);
        }
    }

    // assemble the libint2-ordered output
    storage_.resize(static_cast<std::size_t>(nsets) * out_size);
    targets_.resize(nsets);
    std::array<int, 12> pos_of_coord{};  // libint2 coordinate index -> 3*pos+axis
    for (int pos = 0; pos < 4; ++pos) {
        const int c = center_of_pos[static_cast<std::size_t>(pos)];
        if (c < 0) continue;
        for (int axis = 0; axis < 3; ++axis) {
            pos_of_coord[static_cast<std::size_t>(3 * c + axis)] = 3 * pos + axis;
        }
    }
    const int ncoord = 3 * ncenter;
    for (unsigned t = 0; t < nsets; ++t) {
        double* dst = storage_.data() + static_cast<std::size_t>(t) * out_size;
        targets_[t] = dst;
        if (zero_operator) {
            std::fill(dst, dst + out_size, 0.0);
            continue;
        }
        std::size_t src_set = 0;
        if (deriv_order_ == 1) {
            src_set = static_cast<std::size_t>(pos_of_coord[t]);
        } else if (deriv_order_ == 2) {
            // t -> (P, Q), P <= Q, row-major upper triangle over ncoord
            int P = 0;
            unsigned rem = t;
            while (rem >= static_cast<unsigned>(ncoord - P)) {
                rem -= static_cast<unsigned>(ncoord - P);
                ++P;
            }
            const int Q = P + static_cast<int>(rem);
            const int p = pos_of_coord[static_cast<std::size_t>(P)];
            const int q = pos_of_coord[static_cast<std::size_t>(Q)];
            src_set = static_cast<std::size_t>(slot_of[static_cast<std::size_t>(p * 12 + q)]);
        }
        convert_shellset(ops, scr.cart.data() + src_set * cart_size, dst, prescale_,
                         scr.tmp_a, scr.tmp_b);
    }
    return targets_;
}

}  // namespace gtoint
