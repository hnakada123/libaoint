// SPDX-License-Identifier: Apache-2.0
//
// gtoint::Engine: libint2-style front end over the internal integral
// engine (src/engine/).
//
// Pipeline of one compute call:
//   1. libint2 shells -> engine md_eri::Shell (coefficients divided by the
//      x^l primitive normalization, which the engine re-applies);
//   2. the engine evaluates Cartesian integrals -- two-electron (PH+MD or
//      Rys dispatch, eri_quartet.hpp) or one-electron (McMurchie-Davidson,
//      one_electron.hpp) -- or their first / second derivatives
//      (shift-and-fold) in its per-component normalized Cartesian convention;
//   3. every shell axis is converted to libint2's convention: Cartesian
//      components rescaled to the common x^l normalization, and solid
//      harmonics formed for pure shells;
//   4. shell sets are ordered as libint2 orders geometrical derivatives.

#include "gtoint/engine.h"

#include "engine/eri_quartet.hpp"
#include "engine/md_eri.hpp"
#include "engine/one_electron.hpp"
#include "solid_harmonics.hpp"

#include <algorithm>
#include <any>
#include <mutex>
#include <string>
#include <typeinfo>
#include <utility>

namespace gtoint {

namespace km = engine::md_eri;

namespace {

bool is_supported_operator(Operator oper)
{
    return oper == Operator::coulomb || oper == Operator::erf_coulomb ||
           oper == Operator::erfc_coulomb;
}

bool is_supported_1body_operator(Operator oper)
{
    return oper == Operator::overlap || oper == Operator::kinetic ||
           oper == Operator::nuclear;
}

engine::OneBodyOperator to_engine_operator(Operator oper)
{
    switch (oper) {
    case Operator::overlap: return engine::OneBodyOperator::overlap;
    case Operator::kinetic: return engine::OneBodyOperator::kinetic;
    default: return engine::OneBodyOperator::nuclear;
    }
}

bool is_2body_braket(BraKet b)
{
    return b == BraKet::xx_xx || b == BraKet::xs_xx || b == BraKet::xx_xs ||
           b == BraKet::xs_xs;
}

// libint2's name of the class of integrals ("task"): what client code
// reads from Engine::lmax_exceeded::task_name()
std::string task_name(Operator oper, BraKet braket, int deriv_order)
{
    std::string name;
    switch (oper) {
    case Operator::overlap: name = "overlap"; break;
    case Operator::kinetic: name = "kinetic"; break;
    case Operator::nuclear: name = "elecpot"; break;
    default:
        name = braket == BraKet::xs_xs ? "2eri"
             : (braket == BraKet::xs_xx || braket == BraKet::xx_xs) ? "3eri"
                                                                    : "eri";
        break;
    }
    if (deriv_order > 0) name += std::to_string(deriv_order);
    return name;
}

[[noreturn]] void throw_lmax_exceeded(Operator oper, BraKet braket, int deriv_order,
                                      std::size_t largest_supported, std::size_t requested)
{
    // libint2 reports the first unsupported angular momentum as the limit
    throw Engine::lmax_exceeded(task_name(oper, braket, deriv_order).c_str(),
                                largest_supported + 1, requested);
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
    std::vector<engine::PointCharge> charges;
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

Engine::Engine() = default;
Engine::~Engine() = default;

Engine::Engine(const Engine& other)
    : oper_(other.oper_),
      braket_(other.braket_),
      deriv_order_(other.deriv_order_),
      max_nprim_(other.max_nprim_),
      max_l_(other.max_l_),
      precision_(other.precision_),
      prescale_(other.prescale_),
      screening_method_(other.screening_method_),
      rys_mode_(other.rys_mode_),
      params_kind_(other.params_kind_),
      omega_(other.omega_),
      charges_(other.charges_),
      targets_(other.targets_.size(), nullptr)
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
        prescale_ = other.prescale_;
        screening_method_ = other.screening_method_;
        rys_mode_ = other.rys_mode_;
        params_kind_ = other.params_kind_;
        omega_ = other.omega_;
        charges_ = other.charges_;
        storage_.clear();
        targets_.assign(other.targets_.size(), nullptr);
    }
    return *this;
}

Engine& Engine::operator=(Engine&& other) noexcept = default;

void Engine::validate(Operator oper, BraKet braket, int deriv_order, int max_l)
{
    const bool one_body = is_supported_1body_operator(oper);
    if (!one_body && !is_supported_operator(oper)) {
        throw std::invalid_argument(
            "gtoint::Engine: only Operator::overlap, kinetic, nuclear, coulomb, "
            "erf_coulomb and erfc_coulomb are implemented");
    }
    if (one_body) {
        if (braket != BraKet::x_x) {
            throw std::invalid_argument(
                "gtoint::Engine: invalid braket for a one-body operator");
        }
    } else if (!is_2body_braket(braket)) {
        throw std::invalid_argument("gtoint::Engine: invalid braket for a two-body operator");
    }
    if (deriv_order < 0 || deriv_order > GTOINT_MAX_DERIV_ORDER) {
        throw std::invalid_argument(
            "gtoint::Engine: deriv_order must be 0, 1 or 2");
    }
    if (max_l < 0) {
        throw std::invalid_argument("gtoint::Engine: max_l must be non-negative");
    }
    if (max_l > max_am(deriv_order)) {
        throw_lmax_exceeded(oper, braket, deriv_order,
                            static_cast<std::size_t>(max_am(deriv_order)),
                            static_cast<std::size_t>(max_l));
    }
}

void Engine::finish_construction(bool default_params)
{
    const BraKet braket =
        braket_ != BraKet::invalid ? braket_
        : is_supported_1body_operator(oper_) ? BraKet::x_x
                                             : BraKet::xx_xx;
    validate(oper_, braket, deriv_order_, max_l_);
    braket_ = braket;
    // no parameters given: those of the operator's operator_traits
    if (default_params && params_kind_ == ParamsKind::none &&
        (oper_ == Operator::erf_coulomb || oper_ == Operator::erfc_coulomb)) {
        store_number(operator_traits<Operator::erf_coulomb>::default_params());
    }
    check_params(false);
    targets_.assign(nshellsets(), nullptr);
}

void Engine::store_any(const any& params)
{
    if (const auto* number = any_cast<scalar_type>(&params)) {
        store_number(*number);
    } else if (const auto* charges = any_cast<point_charges_type>(&params)) {
        store_charges(*charges);
    } else if (params.has_value() &&
               (params.type() == typeid(detail::default_operator_traits::oper_params_type) ||
                params.type() == typeid(empty_pod))) {
        store_kind(ParamsKind::none);
    } else {
        store_kind(ParamsKind::other);  // an empty `any` included
    }
}

void Engine::store_number(scalar_type omega)
{
    params_kind_ = ParamsKind::number;
    omega_ = omega;
    charges_.clear();
}

void Engine::store_charges(point_charges_type charges)
{
    params_kind_ = ParamsKind::charges;
    omega_ = 0;
    charges_ = std::move(charges);
}

void Engine::store_kind(ParamsKind kind)
{
    params_kind_ = kind;
    omega_ = 0;
    charges_.clear();
}

void Engine::params_changed()
{
    // the number of shell sets of the nuclear operator depends on the charges
    targets_.assign(nshellsets(), nullptr);
}

void Engine::check_params(bool for_compute) const
{
    const char* held = params_kind_ == ParamsKind::none ? "no parameters"
                     : params_kind_ == ParamsKind::number ? "a number"
                     : params_kind_ == ParamsKind::charges ? "point charges"
                                                           : "a value of another type";
    if (oper_ == Operator::erf_coulomb || oper_ == Operator::erfc_coulomb) {
        if (params_kind_ != ParamsKind::number) {
            throw bad_params(
                std::string("gtoint::Engine: Operator::erf_coulomb / erfc_coulomb take a "
                            "number, the range-separation parameter omega, but were given ") +
                held + "; call set_params(omega)");
        }
    } else if (oper_ == Operator::nuclear) {
        if (params_kind_ == ParamsKind::number || params_kind_ == ParamsKind::other) {
            throw bad_params(
                std::string("gtoint::Engine: Operator::nuclear takes point charges "
                            "(Engine::point_charges_type), but was given ") +
                held + "; call set_params(make_point_charges(atoms))");
        }
        if (for_compute && charges_.empty()) {
            throw std::logic_error(
                "gtoint::Engine: Operator::nuclear requires point charges, but none "
                "were given; forgot to call set_params()?");
        }
    }
}

unsigned int Engine::nshellsets() const
{
    if (oper_ == Operator::invalid || braket_ == BraKet::invalid) return 0;
    // for two-body brakets rank() counts the real (non-unit) shells
    auto ncenter = static_cast<std::size_t>(rank(braket_));
    // the positions of the point charges are differentiated as well
    if (oper_ == Operator::nuclear) ncenter += charges_.size();
    return static_cast<unsigned int>(
        num_geometrical_derivatives(ncenter, static_cast<std::size_t>(deriv_order_)));
}

Engine& Engine::set(Operator new_oper)
{
    if (new_oper == oper_) return *this;
    const BraKet braket = is_supported_1body_operator(new_oper) ? BraKet::x_x : BraKet::xx_xx;
    validate(new_oper, braket, deriv_order_, max_l_);
    oper_ = new_oper;
    braket_ = braket;
    targets_.assign(nshellsets(), nullptr);
    return *this;
}

Engine& Engine::set(BraKet new_braket)
{
    if (new_braket == braket_) return *this;
    validate(oper_, new_braket, deriv_order_, max_l_);
    braket_ = new_braket;
    targets_.assign(nshellsets(), nullptr);
    return *this;
}

Engine& Engine::set(CartesianShellNormalization norm)
{
    if (norm != CartesianShellNormalization::standard) {
        throw std::invalid_argument(
            "gtoint::Engine: CartesianShellNormalization::uniform is not implemented");
    }
    return *this;
}

Engine& Engine::set_precision(scalar_type prec)
{
    precision_ = prec > 0 ? prec : 0;
    return *this;
}

Engine& Engine::prescale_by(scalar_type sc)
{
    prescale_ = sc;
    return *this;
}

Engine& Engine::set_max_nprim(std::size_t n)
{
    if (n > max_nprim_) max_nprim_ = n;
    return *this;
}

Engine& Engine::set_max_l(std::size_t L)
{
    if (L > static_cast<std::size_t>(max_l_)) {
        const auto limit = static_cast<std::size_t>(max_am(deriv_order_));
        if (L > limit) throw_lmax_exceeded(oper_, braket_, deriv_order_, limit, L);
        max_l_ = static_cast<int>(L);
    }
    return *this;
}

const std::vector<Engine::compute2_ptr_type>& Engine::compute2_ptrs() const
{
    static const std::vector<compute2_ptr_type> table = [] {
        std::vector<compute2_ptr_type> t(nopers_2body * nbrakets_2body * nderivorders_2body,
                                         nullptr);
        for (std::size_t o = 0; o < nopers_2body; ++o) {
            const auto oper = static_cast<Operator>(
                static_cast<int>(Operator::first_2body_oper) + static_cast<int>(o));
            if (!is_supported_operator(oper)) continue;
            for (std::size_t k = 0; k < nbrakets_2body * nderivorders_2body; ++k) {
                t[o * nbrakets_2body * nderivorders_2body + k] = &Engine::compute2_impl;
            }
        }
        return t;
    }();
    return table;
}

const Engine::target_ptr_vec& Engine::compute1(const Shell& s1, const Shell& s2)
{
    if (oper_ == Operator::invalid) throw using_default_initialized();
    if (!is_supported_1body_operator(oper_)) {
        throw std::logic_error(
            "gtoint::Engine::compute1: the engine holds a two-body operator");
    }
    const bool nuclear = oper_ == Operator::nuclear;
    check_params(true);

    ThreadScratch& scr = thread_scratch();
    const std::array<const Shell*, 2> in{&s1, &s2};
    std::array<AxisOp, 4> ops{};
    std::size_t out_size = 1;
    std::size_t cart_size = 1;
    for (std::size_t p = 0; p < 2; ++p) {
        const Shell& s = *in[p];
        to_engine_shell(s, scr.shells[p]);  // rejects general contractions
        const int l = s.contr[0].l;
        if (l > max_l_) {
            throw_lmax_exceeded(oper_, braket_, deriv_order_, static_cast<std::size_t>(max_l_),
                                static_cast<std::size_t>(l));
        }
        for (const double exponent : s.alpha) {
            if (!(exponent > 0.0)) {
                throw std::invalid_argument(
                    "gtoint::Engine: one-body integrals need shells with positive "
                    "exponents (the unit shell is not one)");
            }
        }
        ops[p] = make_axis_op(l, s.contr[0].pure);
        out_size *= static_cast<std::size_t>(ops[p].n_out);
        cart_size *= static_cast<std::size_t>(ops[p].n_in);
    }

    std::size_t ncharges = 0;
    if (nuclear) {
        ncharges = charges_.size();
        scr.charges.resize(ncharges);
        for (std::size_t c = 0; c < ncharges; ++c) {
            scr.charges[c].charge = charges_[c].first;
            scr.charges[c].center = charges_[c].second;
        }
    }

    // integrals in the engine's Cartesian convention
    const engine::OneBodyOperator oper = to_engine_operator(oper_);
    const std::size_t ncart_sets =
        engine::cartesian_pair_set_count(oper, deriv_order_, ncharges);
    scr.cart.resize(ncart_sets * cart_size);
    engine::compute_cartesian_pair(oper, deriv_order_, scr.shells[0], scr.shells[1],
                                   scr.charges.data(), ncharges, scr.cart.data());

    const unsigned nsets = nshellsets();
    targets_.resize(nsets);
    if (!(nuclear && deriv_order_ == 2)) {
        // the engine's shell sets are already in libint2's order
        storage_.resize(static_cast<std::size_t>(nsets) * out_size);
        for (unsigned t = 0; t < nsets; ++t) {
            double* dst = storage_.data() + static_cast<std::size_t>(t) * out_size;
            targets_[t] = dst;
            convert_shellset(ops, scr.cart.data() + static_cast<std::size_t>(t) * cart_size,
                             dst, prescale_, scr.tmp_a, scr.tmp_b);
        }
        return targets_;
    }

    // Second derivatives of the nuclear operator: the engine stores the
    // shell block (21 sets) and 24 sets per charge; libint2's layout is the
    // upper triangle over the coordinates of (bra, ket, charge 0, ...), in
    // which the sets of two different charges are zero.  Block 0 of the
    // storage is that shared zero set.
    storage_.resize((1 + ncart_sets) * out_size);
    std::fill(storage_.begin(), storage_.begin() + static_cast<std::ptrdiff_t>(out_size), 0.0);
    for (std::size_t k = 0; k < ncart_sets; ++k) {
        convert_shellset(ops, scr.cart.data() + k * cart_size,
                         storage_.data() + (1 + k) * out_size, prescale_, scr.tmp_a,
                         scr.tmp_b);
    }
    const double* const zero = storage_.data();
    auto engine_set = [&](std::size_t k) -> const double* {
        return storage_.data() + (1 + k) * out_size;
    };
    const std::size_t ncoord = 6 + 3 * ncharges;
    std::size_t t = 0;
    for (std::size_t P = 0; P < ncoord; ++P) {
        for (std::size_t Q = P; Q < ncoord; ++Q, ++t) {
            const double* ptr = zero;
            if (Q < 6) {
                ptr = engine_set(P * 6 - P * (P - 1) / 2 + (Q - P));
            } else {
                const std::size_t cq = (Q - 6) / 3;
                const std::size_t j = (Q - 6) % 3;
                if (P < 6) {
                    // d2/dA_i dC_j at 3*i + j, d2/dB_i dC_j at 9 + 3*i + j
                    ptr = engine_set(21 + 24 * cq + 3 * P + j);
                } else if ((P - 6) / 3 == cq) {
                    const std::size_t i = (P - 6) % 3;
                    ptr = engine_set(21 + 24 * cq + 18 + (i * 3 - i * (i - 1) / 2 + (j - i)));
                }
            }
            targets_[t] = ptr;
        }
    }
    return targets_;
}

const Engine::target_ptr_vec& Engine::compute_n(std::size_t nargs, const Shell* const* shells)
{
    if (oper_ == Operator::invalid) throw using_default_initialized();
    if (is_supported_1body_operator(oper_)) {
        if (nargs == 2) return compute1(*shells[0], *shells[1]);
        throw std::invalid_argument(
            "gtoint::Engine::compute: one-body operators take 2 shells");
    }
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
            "(or a one-body operator)");
    }
    throw std::invalid_argument("gtoint::Engine::compute: wrong number of shells");
}

const Engine::target_ptr_vec& Engine::compute2_impl(const Shell& bra1, const Shell& bra2,
                                                    const Shell& ket1, const Shell& ket2,
                                                    const ShellPair* spbra,
                                                    const ShellPair* spket)
{
    if (oper_ == Operator::invalid) throw using_default_initialized();
    if (!is_supported_operator(oper_)) {
        throw std::logic_error(
            "gtoint::Engine::compute2: the engine holds a one-body operator");
    }
    check_params(true);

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
            throw_lmax_exceeded(oper_, braket_, deriv_order_, static_cast<std::size_t>(max_l_),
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
