// SPDX-License-Identifier: Apache-2.0
//
// Top-level GPU whole-matrix & matrix-block evaluation dispatchers
// (`libaoint::gpu::compute_matrix`, `libaoint::gpu::compute_matrix_block`),
// routing one-electron (`BraKet::x_x`) requests to `one_body.cu` and
// two-centre (`BraKet::xs_xs`) requests to `df_2c.cu` / `general_2body_2c.cu`.

#include "libaoint/gpu/evaluator.h"

#include "one_body/one_body_kernels.cuh"
#include "df/df_drivers.hpp"
#include "one_body/one_body_drivers.hpp"

#include <cmath>
#include <stdexcept>

namespace libaoint::gpu {

void compute_matrix(
    const Evaluator& ev,
    double* out,
    Workspace& ws)
{
    (void)ev.nshellsets();
    compute_matrix_block(
        ev,
        0, ev.bra_basis().nshells(),
        0, ev.ket_basis().nshells(),
        out, ws, -1.0);
}

void compute_matrix_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws,
    double cutoff)
{
    (void)ev.nshellsets();
    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            "libaoint::gpu::compute_matrix_block: only deriv_order == 0 is supported");
    }
    if (ev.braket() != BraKet::x_x && ev.braket() != BraKet::xs_xs) {
        throw std::logic_error(
            "libaoint::gpu::compute_matrix_block: requires BraKet::x_x or BraKet::xs_xs");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_matrix_block: cutoff must be finite");
    }
    if (ev.braket() == BraKet::x_x) {
        detail::compute_one_body_matrix_block(
            ev, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end, out, ws);
        return;
    }
    detail::rys_or_general_compute2c_block_gpu(
        ev, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end,
        out, /*out_is_device=*/false, ws, cutoff);
}

}  // namespace libaoint::gpu
