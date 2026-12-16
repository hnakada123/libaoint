// SPDX-License-Identifier: Apache-2.0

#include "one_electron.hpp"

#include "axis_transform.hpp"
#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::engine {

namespace {

constexpr int kMaxL = md_eri::kMaxAngularMomentum;

// ---------------------------------------------------------------------------
// Real spherical multipole projection table (Perez-Jorda & Yang, 1996)
// ---------------------------------------------------------------------------

struct SpheMultipoleCsr {
    std::array<int, 26> row_ptr{};
    std::array<int, 128> moment{};
    std::array<double, 128> coef{};
};

const SpheMultipoleCsr& spherical_multipole_csr()
{
    static const SpheMultipoleCsr csr = [] {
        SpheMultipoleCsr c{};
        constexpr double factorial[9] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320};
        int oper = 0;
        int first_moment = 0;
        int nnz = 0;
        c.row_ptr[0] = 0;
        for (int l = 0; l <= md_1e::kMaxMultipoleOrder; ++l) {
            const int nc = ncart(l);
            const auto& C = cart2pure_standard(l);
            const double racah = 1.0 / C[static_cast<std::size_t>(l * nc + nc - 1)];
            for (int m = -l; m <= l; ++m, ++oper) {
                const int am = m < 0 ? -m : m;
                const double norm = std::sqrt((m == 0 ? 1.0 : 2.0) * factorial[l + am] *
                                              factorial[l - am]);
                const double scale = (am % 2 == 0 ? 1.0 : -1.0) * racah / norm;
                for (int col = 0; col < nc; ++col) {
                    const double v = C[static_cast<std::size_t>((m + l) * nc + col)];
                    if (v != 0.0) {
                        c.moment[static_cast<std::size_t>(nnz)] = first_moment + col;
                        c.coef[static_cast<std::size_t>(nnz)] = scale * v;
                        ++nnz;
                    }
                }
                c.row_ptr[static_cast<std::size_t>(oper + 1)] = nnz;
            }
            first_moment += nc;
        }
        return c;
    }();
    return csr;
}

inline void combine_spherical_multipoles(
    const double* __restrict__ src_base,
    double* __restrict__ dst_base,
    std::size_t ncart_comp,
    std::size_t nsphe_comp,
    std::size_t nderiv,
    std::size_t cart_size,
    double extra_scale = 1.0) noexcept
{
    const auto& csr = spherical_multipole_csr();
    for (std::size_t d = 0; d < nderiv; ++d) {
        const double* src = src_base + d * ncart_comp * cart_size;
        double* dst = dst_base + d * nsphe_comp * cart_size;
        for (std::size_t op = 0; op < nsphe_comp; ++op) {
            double* __restrict__ t = dst + op * cart_size;
            const int p0 = csr.row_ptr[op];
            const int p1 = csr.row_ptr[op + 1];
            if (p0 >= p1) {
                std::fill_n(t, cart_size, 0.0);
                continue;
            }
            {
                const double c0 = extra_scale * csr.coef[static_cast<std::size_t>(p0)];
                const double* __restrict__ s0 =
                    src + static_cast<std::size_t>(csr.moment[static_cast<std::size_t>(p0)]) * cart_size;
                if (c0 == 1.0) {
                    std::memcpy(t, s0, cart_size * sizeof(double));
                } else {
                    const Vec4d vc0(c0);
                    std::size_t i = 0;
                    for (; i + 4 <= cart_size; i += 4) {
                        (vc0 * Vec4d::loadu(s0 + i)).storeu(t + i);
                    }
                    for (; i < cart_size; ++i) t[i] = c0 * s0[i];
                }
            }
            for (int p = p0 + 1; p < p1; ++p) {
                const double ck = extra_scale * csr.coef[static_cast<std::size_t>(p)];
                const double* __restrict__ sk =
                    src + static_cast<std::size_t>(csr.moment[static_cast<std::size_t>(p)]) * cart_size;
                const Vec4d vck(ck);
                std::size_t i = 0;
                for (; i + 4 <= cart_size; i += 4) {
                    vec4_fmadd(vck, Vec4d::loadu(sk + i), Vec4d::loadu(t + i)).storeu(t + i);
                }
                for (; i < cart_size; ++i) t[i] += ck * sk[i];
            }
        }
    }
}

void require_valid_shell_l(int l)
{
    if (l < 0 || l > kMaxL) {
        throw std::invalid_argument(
            "one-electron angular momentum " + std::to_string(l) +
            " is outside [0, " + std::to_string(kMaxL) + "]");
    }
}

void require_shiftable(int l, int deriv_order)
{
    require_valid_shell_l(l);
    if (l + deriv_order > kMaxL) {
        throw am_limit_exceeded(
            "one-electron derivative of order " + std::to_string(deriv_order) +
            " of angular momentum " + std::to_string(l) +
            " requires shells beyond the integral engine limit " +
            std::to_string(kMaxL));
    }
}

void require_multipole_order(int order)
{
    if (order < 0 || order > md_1e::kMaxMultipoleOrder) {
        throw std::invalid_argument(
            "multipole order " + std::to_string(order) +
            " is outside [0, " + std::to_string(md_1e::kMaxMultipoleOrder) + "]");
    }
}

struct PairScratch {
    std::vector<double> cart;
    std::vector<double> sphe;
};

inline std::size_t checked_mul_1e(std::size_t a, std::size_t b)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error("compute_one_body_pair: buffer size overflow");
    }
    return a * b;
}

PairScratch& pair_scratch()
{
    return engine_scratch_slot<ScratchSlot::OneElectronPair, PairScratch>();
}

inline void permute_sp_sets_to_modes(
    int la, int lb,
    ShellAxisMode mode_a, ShellAxisMode mode_b,
    bool a_id, bool b_id,
    std::size_t nsets,
    std::size_t cart_size,
    double prescale,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const std::size_t total = nsets * cart_size;
    if (a_id && b_id) {
        for (std::size_t k = 0; k < total; ++k) dst[k] = prescale * src[k];
        return;
    }
    auto p_perm = [](ShellAxisMode m) noexcept -> std::array<int, 3> {
        if (m == ShellAxisMode::pure_standard) return {1, 2, 0};  // (y, z, x)
        if (m == ShellAxisMode::pure_gaussian) return {2, 0, 1};  // (z, x, y)
        return {0, 1, 2};
    };
    const auto pa = p_perm(mode_a);
    const auto pb = p_perm(mode_b);
    const int da = (la == 0) ? 1 : 3;
    const int db = (lb == 0) ? 1 : 3;
    for (std::size_t s = 0; s < nsets; ++s) {
        const double* src_s = src + s * cart_size;
        double* dst_s = dst + s * cart_size;
        for (int i = 0; i < da; ++i) {
            const int si = (la == 0) ? 0 : pa[static_cast<std::size_t>(i)];
            for (int j = 0; j < db; ++j) {
                const int sj = (lb == 0) ? 0 : pb[static_cast<std::size_t>(j)];
                dst_s[i * db + j] = prescale * src_s[si * db + sj];
            }
        }
    }
}

void compute_cartesian_pair_raw(
    OneBodyOperator oper,
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const OneBodyParams& params,
    double* out,
    bool apply_norm = true)
{
    if (oper == OneBodyOperator::nuclear) {
        switch (deriv_order) {
        case 0:
            md_1e::compute_nuclear_attraction_sum(
                a, b, params.charges, params.ncharges, params.potential, out, apply_norm);
            break;
        case 1:
            require_shiftable(a.l, 1);
            require_shiftable(b.l, 1);
            md_1e::compute_nuclear_deriv1_1pass(
                a, b, params.charges, params.ncharges, params.potential, out, apply_norm);
            break;
        default:
            require_shiftable(a.l, 2);
            require_shiftable(b.l, 2);
            md_1e::compute_nuclear_deriv2_1pass(
                a, b, params.charges, params.ncharges, params.potential, out, apply_norm);
            break;
        }
        return;
    }
    if (oper == OneBodyOperator::multipole) {
        require_valid_shell_l(a.l);
        require_valid_shell_l(b.l);
        require_multipole_order(params.multipole_order);
        const std::size_t set =
            static_cast<std::size_t>(ncart(a.l)) * static_cast<std::size_t>(ncart(b.l));
        switch (deriv_order) {
        case 0:
            md_1e::compute_multipoles(
                a, b, params.origin, params.multipole_order, out, set, apply_norm);
            break;
        case 1:
            require_shiftable(a.l, 1);
            require_shiftable(b.l, 1);
            md_1e::compute_multipoles_deriv1(
                a, b, params.origin, params.multipole_order, out, apply_norm);
            break;
        default:
            require_shiftable(a.l, 2);
            require_shiftable(b.l, 2);
            md_1e::compute_multipoles_deriv2(
                a, b, params.origin, params.multipole_order, out, apply_norm);
            break;
        }
        return;
    }
    if (oper == OneBodyOperator::opVop) {
        require_shiftable(a.l, 1 + deriv_order);
        require_shiftable(b.l, 1 + deriv_order);
        md_1e::compute_opvop_1pass(
            deriv_order, a, b, params.charges, params.ncharges, params.potential, out, apply_norm);
        return;
    }
    switch (deriv_order) {
    case 0:
        if (oper == OneBodyOperator::overlap) {
            md_1e::compute_overlap(a, b, out, apply_norm);
        } else {
            md_1e::compute_kinetic(a, b, out, apply_norm);
        }
        break;
    case 1:
        require_valid_shell_l(a.l);
        require_valid_shell_l(b.l);
        require_shiftable(std::min(a.l, b.l), 1);
        if (oper == OneBodyOperator::overlap) {
            md_1e::compute_overlap_deriv1(a, b, out, apply_norm);
        } else {
            md_1e::compute_kinetic_deriv1(a, b, out, apply_norm);
        }
        break;
    default:
        require_valid_shell_l(a.l);
        require_valid_shell_l(b.l);
        require_shiftable(std::min(a.l, b.l), 2);
        if (oper == OneBodyOperator::overlap) {
            md_1e::compute_overlap_deriv2(a, b, out, apply_norm);
        } else {
            md_1e::compute_kinetic_deriv2(a, b, out, apply_norm);
        }
        break;
    }
}

std::size_t one_body_pair_component_count(OneBodyOperator oper, const OneBodyParams& params)
{
    switch (oper) {
    case OneBodyOperator::multipole:
        require_multipole_order(params.multipole_order);
        return static_cast<std::size_t>(md_1e::num_multipoles(params.multipole_order));
    case OneBodyOperator::sphemultipole: {
        require_multipole_order(params.multipole_order);
        const auto d = static_cast<std::size_t>(params.multipole_order + 1);
        return d * d;
    }
    case OneBodyOperator::opVop:
        return 4;
    default:
        return 1;
    }
}

}  // namespace

std::size_t one_body_pair_set_count(
    OneBodyOperator oper,
    int deriv_order,
    const OneBodyParams& params)
{
    const std::size_t nc =
        (oper == OneBodyOperator::nuclear || oper == OneBodyOperator::opVop)
            ? params.ncharges
            : 0;
    const std::size_t n = one_body_pair_component_count(oper, params);
    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    std::size_t factor = 1;
    switch (deriv_order) {
    case 0:
        factor = 1;
        break;
    case 1:
        if (nc > (kMaxSz - 6) / 3) {
            throw std::overflow_error("one_body_pair_set_count: charge count overflow");
        }
        factor = 6 + 3 * nc;
        break;
    case 2:
        if (nc > (kMaxSz - 21) / 24) {
            throw std::overflow_error("one_body_pair_set_count: charge count overflow");
        }
        factor = 21 + 24 * nc;
        break;
    default:
        throw std::invalid_argument("one-electron derivative order must be 0, 1 or 2");
    }
    if (n != 0 && factor > kMaxSz / n) {
        throw std::overflow_error("one_body_pair_set_count: set count overflow");
    }
    return n * factor;
}

void compute_one_body_pair(
    OneBodyOperator oper,
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const OneBodyParams& params,
    double* out)
{
    if (deriv_order < 0 || deriv_order > 2) {
        throw std::invalid_argument("one-electron derivative order must be 0, 1 or 2");
    }
    require_valid_shell_l(a.l);
    require_valid_shell_l(b.l);
    if (out == nullptr) {
        throw std::invalid_argument("compute_one_body_pair: output pointer must not be null");
    }
    const bool a_id =
        a.l == 0 || params.axis_modes[0] == ShellAxisMode::uniform_cartesian ||
        (a.l == 1 && params.axis_modes[0] == ShellAxisMode::xl_cartesian);
    const bool b_id =
        b.l == 0 || params.axis_modes[1] == ShellAxisMode::uniform_cartesian ||
        (b.l == 1 && params.axis_modes[1] == ShellAxisMode::xl_cartesian);
    const bool direct_out = a_id && b_id && params.prescale == 1.0;

    if (oper != OneBodyOperator::sphemultipole && direct_out) {
        compute_cartesian_pair_raw(oper, deriv_order, a, b, params, out, /*apply_norm=*/true);
        return;
    }

    const std::size_t cart_size =
        static_cast<std::size_t>(ncart(a.l)) * static_cast<std::size_t>(ncart(b.l));
    const std::size_t out_size =
        static_cast<std::size_t>(axis_output_dim(a.l, params.axis_modes[0])) *
        static_cast<std::size_t>(axis_output_dim(b.l, params.axis_modes[1]));

    // Fast stack-allocated path for s/p shell pairs (`corr == 1`, simple axis permutation).
    if (oper != OneBodyOperator::sphemultipole && a.l <= 1 && b.l <= 1) {
        const std::size_t nsets = one_body_pair_set_count(oper, deriv_order, params);
        const std::size_t total_cart = checked_mul_1e(nsets, cart_size);
        alignas(64) double stk_buf[512];
        double* raw = stk_buf;
        if (total_cart > 512) [[unlikely]] {
            PairScratch& scr_sp = pair_scratch();
            scr_sp.cart.resize(total_cart);
            raw = scr_sp.cart.data();
        }
        compute_cartesian_pair_raw(oper, deriv_order, a, b, params, raw, /*apply_norm=*/false);
        permute_sp_sets_to_modes(
            a.l, b.l, params.axis_modes[0], params.axis_modes[1], a_id, b_id,
            nsets, cart_size, params.prescale, raw, out);
        return;
    }

    if (oper == OneBodyOperator::sphemultipole) {
        const std::size_t ncart_comp =
            one_body_pair_component_count(OneBodyOperator::multipole, params);
        const std::size_t ncart_sets =
            one_body_pair_set_count(OneBodyOperator::multipole, deriv_order, params);
        const std::size_t nsphe_comp = one_body_pair_component_count(oper, params);
        const std::size_t nderiv = ncart_sets / ncart_comp;
        const std::size_t nout_sets = nderiv * nsphe_comp;

        alignas(64) double stk_cart[35 * 36];
        alignas(64) double stk_sphe[25 * 36];
        double* cart_buf = stk_cart;
        const std::size_t total_m_cart = checked_mul_1e(ncart_sets, cart_size);
        if (total_m_cart > 35 * 36) {
            PairScratch& scr_m = pair_scratch();
            scr_m.cart.resize(total_m_cart);
            cart_buf = scr_m.cart.data();
        }
        compute_cartesian_pair_raw(
            OneBodyOperator::multipole, deriv_order, a, b, params, cart_buf,
            /*apply_norm=*/(a_id && b_id));

        if (a_id && b_id) {
            combine_spherical_multipoles(
                cart_buf, out, ncart_comp, nsphe_comp, nderiv, cart_size, params.prescale);
            return;
        }

        double* sphe_buf = stk_sphe;
        const std::size_t total_m_sphe = checked_mul_1e(nout_sets, cart_size);
        if (total_m_sphe > 25 * 36) {
            PairScratch& scr_m = pair_scratch();
            scr_m.sphe.resize(total_m_sphe);
            sphe_buf = scr_m.sphe.data();
        }
        combine_spherical_multipoles(
            cart_buf, sphe_buf, ncart_comp, nsphe_comp, nderiv, cart_size, 1.0);

        if (a.l <= 1 && b.l <= 1) {
            permute_sp_sets_to_modes(
                a.l, b.l, params.axis_modes[0], params.axis_modes[1], a_id, b_id,
                nout_sets, cart_size, params.prescale, sphe_buf, out);
            return;
        }

        constexpr std::size_t kBatchLimit = 32768;
        for (std::size_t t0 = 0; t0 < nout_sets; t0 += kBatchLimit) {
            const int batch = static_cast<int>(std::min(kBatchLimit, nout_sets - t0));
            apply_global_xl_pair_batch_to_modes(
                a.l, b.l, params.axis_modes[0], params.axis_modes[1], batch, 1, params.prescale,
                sphe_buf + t0 * cart_size, out + t0 * out_size);
        }
        return;
    }

    const std::size_t nsets = one_body_pair_set_count(oper, deriv_order, params);
    const std::size_t total_cart = checked_mul_1e(nsets, cart_size);
    alignas(64) double stk_cart[2048];
    double* cart_ptr = stk_cart;
    if (total_cart > 2048) {
        PairScratch& scr = pair_scratch();
        scr.cart.resize(total_cart);
        cart_ptr = scr.cart.data();
    }
    compute_cartesian_pair_raw(oper, deriv_order, a, b, params, cart_ptr, /*apply_norm=*/false);
    constexpr std::size_t kBatchLimit = 32768;
    for (std::size_t t0 = 0; t0 < nsets; t0 += kBatchLimit) {
        const int batch = static_cast<int>(std::min(kBatchLimit, nsets - t0));
        apply_global_xl_pair_batch_to_modes(
            a.l, b.l, params.axis_modes[0], params.axis_modes[1], batch, 1, params.prescale,
            cart_ptr + t0 * cart_size, out + t0 * out_size);
    }
}

}  // namespace libaoint::engine
