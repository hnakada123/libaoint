// SPDX-License-Identifier: Apache-2.0

// Auto-generated PH+MD single-quartet declarations, availability query,
// and unified dispatcher (generated from tools/phmd_codegen/manifest.py).

void compute_eri_0000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1010_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1100_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1110_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1111_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2010_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2011_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2020_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2100_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2110_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2111_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2120_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2121_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2200_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2210_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2211_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2220_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2221_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2222_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3010_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3100_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3011_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3020_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3110_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3200_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3021_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3030_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3111_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3120_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3210_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3300_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2230_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3121_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3130_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3211_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3220_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3310_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3221_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3230_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3311_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3320_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3122_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3131_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3222_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);

inline bool phmd_has_kernel(int la, int lb, int lc, int ld) noexcept
{
    if ((la | lb | lc | ld) < 0 || la > 3 || lb > 3 || lc > 3 || ld > 3) {
        return false;
    }
    const int type = ((la * 4 + lb) * 4 + lc) * 4 + ld;
    switch (type) {
      case 0: case 64: case 68: case 80: case 84: case 85: case 128: case 132:
      case 133: case 136: case 144: case 148: case 149: case 152: case 153: case 160:
      case 164: case 165: case 168: case 169: case 170: case 192: case 196: case 208:
      case 197: case 200: case 212: case 224: case 201: case 204: case 213: case 216:
      case 228: case 240: case 172: case 217: case 220: case 229: case 232: case 244:
      case 233: case 236: case 245: case 248: case 218: case 221: case 234:
        return true;
      default:
        return false;
    }
}

inline void dispatch_kernel_d_ph(
    const PrimPairD* bra, int n_bra,
    const PrimPairD* ket, int n_ket,
    int la, int lb, int lc, int ld,
    const PhRotation& ph,
    double* result_rotated)
{
    if (ph_is_coplanar(ph)) {
        dispatch_kernel_d_ph_coplanar(
            bra, n_bra, ket, n_ket, la, lb, lc, ld, ph, result_rotated);
        return;
    }
    if ((la | lb | lc | ld) < 0 || la > 3 || lb > 3 || lc > 3 || ld > 3) {
        throw std::invalid_argument("phmd: invalid angular momentum quartet");
    }
    const int type = ((la * 4 + lb) * 4 + lc) * 4 + ld;
    switch (type) {
      case 0: compute_eri_0000_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 64: compute_eri_1000_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 68: compute_eri_1010_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 80: compute_eri_1100_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 84: compute_eri_1110_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 85: compute_eri_1111_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 128: compute_eri_2000_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 132: compute_eri_2010_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 133: compute_eri_2011_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 136: compute_eri_2020_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 144: compute_eri_2100_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 148: compute_eri_2110_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 149: compute_eri_2111_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 152: compute_eri_2120_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 153: compute_eri_2121_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 160: compute_eri_2200_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 164: compute_eri_2210_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 165: compute_eri_2211_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 168: compute_eri_2220_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 169: compute_eri_2221_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 170: compute_eri_2222_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 192: compute_eri_3000_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 196: compute_eri_3010_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 208: compute_eri_3100_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 197: compute_eri_3011_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 200: compute_eri_3020_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 212: compute_eri_3110_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 224: compute_eri_3200_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 201: compute_eri_3021_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 204: compute_eri_3030_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 213: compute_eri_3111_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 216: compute_eri_3120_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 228: compute_eri_3210_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 240: compute_eri_3300_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 172: compute_eri_2230_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 217: compute_eri_3121_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 220: compute_eri_3130_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 229: compute_eri_3211_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 232: compute_eri_3220_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 244: compute_eri_3310_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 233: compute_eri_3221_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 236: compute_eri_3230_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 245: compute_eri_3311_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 248: compute_eri_3320_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 218: compute_eri_3122_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 221: compute_eri_3131_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      case 234: compute_eri_3222_ph(bra, n_bra, ket, n_ket, ph, result_rotated); break;
      default:
        throw std::logic_error("phmd: unsupported angular momentum quartet");
    }
}
