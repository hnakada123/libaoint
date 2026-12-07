// SPDX-License-Identifier: Apache-2.0

// Auto-generated BM-Cube-CSE + TSP + DP-Affinity PH+MD split Stage-2 block.
// (32|22) affinity block 007 (58 active reps).

namespace libaoint::engine {

void compute_eri_3222_ph_block_007(
    const double* __restrict__ h,
    const double* __restrict__ k,
    const double* __restrict__ hc,
    const double* __restrict__ hb,
    const double* __restrict__ kc,
    const double* __restrict__ kh,
    double* __restrict__ result_rotated)
{
    (void)h; (void)k; (void)hc; (void)hb; (void)kc; (void)kh; (void)result_rotated;
    result_rotated[1915] += hb[479] * k[885] + hb[11] * kh[18] + hb[67] * kh[307] + hb[330] * kc[2500] + hb[160] * kh[1869];
    result_rotated[1911] += hb[479] * k[885] + hb[11] * kh[19] + hb[67] * kh[308] - hb[330] * kc[2561] + hb[160] * kh[1870];
    result_rotated[1279] += hb[479] * k[885] + 3.0 * (hb[67] * kh[291]) + 3.0 * (hb[160] * kh[2276]) - hb[330] * kc[2346];
    result_rotated[1269] += hb[479] * k[885] + 3.0 * (hb[67] * kh[293]) + 3.0 * (hb[160] * kh[2277]) - hb[330] * kc[2347];
    result_rotated[1266] += hb[479] * k[887] - hb[330] * kc[3403] + hb[67] * kh[301] + hb[160] * kc[3788];
    result_rotated[1261] += hb[479] * k[887] - hb[330] * kc[3417] + hb[67] * kh[302] + hb[160] * kc[3787];
    result_rotated[1908] += hb[479] * k[887] + 2.0 * (hb[330] * kc[3290]) + hb[11] * kh[21] + hb[160] * kc[3798] - hb[67] * kc[3731];
    result_rotated[2088] += hb[480] * k[887] + 2.0 * (hb[335] * kc[3290]) + hb[13] * kh[21] + hb[166] * kc[3798] - hb[74] * kc[3731];
    result_rotated[2022] += hb[480] * k[887] - hb[335] * kc[3403] + hb[74] * kh[301] + hb[166] * kc[3788];
    result_rotated[2017] += hb[480] * k[887] - hb[335] * kc[3417] + hb[74] * kh[302] + hb[166] * kc[3787];
    result_rotated[2043] += 3.0 * (hb[236] * k[92]) + 3.0 * (hb[390] * k[218]) + hb[526] * k[613] - 3.0 * (hb[74] * k[107]) - 3.0 * (hb[166] * k[239]) - hb[335] * k[646];
    result_rotated[2038] += 3.0 * (hb[236] * k[92]) + 3.0 * (hb[390] * k[218]) + hb[526] * k[613] - 3.0 * (hb[74] * k[97]) - 3.0 * (hb[166] * k[225]) - hb[335] * k[624];
    result_rotated[2108] += hb[526] * k[613] - hb[335] * k[624] - hb[109] * k[42] + hb[13] * k[45] + hb[236] * kh[1128] + hb[390] * kc[476] - hb[74] * kh[1552] - hb[166] * kh[2816];
    result_rotated[2113] += hb[526] * k[613] - hb[335] * k[646] - hb[109] * k[42] + hb[13] * k[48] + hb[236] * kh[1128] + hb[390] * kc[476] - hb[74] * kh[1700] - hb[166] * kh[2937];
    result_rotated[2103] += hb[526] * k[613] - hb[335] * k[646] - hb[109] * k[59] + hb[13] * k[66] + hb[236] * kh[1131] + hb[390] * kc[477] - hb[74] * kh[1703] - hb[166] * kh[2938];
    result_rotated[2098] += hb[526] * k[613] - hb[335] * k[624] - hb[109] * k[59] + hb[13] * k[62] + hb[236] * kh[1131] + hb[390] * kc[477] - hb[74] * kh[1554] - hb[166] * kh[2818];
    result_rotated[2112] += hb[526] * k[614] - hb[335] * k[647] + hb[109] * kh[37] - hb[13] * kh[70] - hb[390] * kc[2357] + hb[166] * kc[3324] + hb[236] * kh[850] - hb[74] * kh[1670];
    result_rotated[2101] += hb[526] * k[614] - hb[335] * k[647] + hb[109] * kh[38] - hb[13] * kh[72] + hb[390] * kc[2327] - hb[166] * kh[2927] + hb[236] * kh[851] - hb[74] * kh[1671];
    result_rotated[2096] += hb[526] * k[614] - hb[335] * k[625] + hb[109] * kh[38] - hb[13] * kh[63] + hb[390] * kc[2327] - hb[166] * kh[2786] + hb[236] * kh[851] - hb[74] * kh[1452];
    result_rotated[2092] += hb[526] * k[614] - hb[335] * k[625] + hb[109] * kh[39] - hb[13] * kh[64] - hb[390] * kc[2358] + hb[166] * kc[3341] + hb[236] * kh[852] - hb[74] * kh[1453];
    result_rotated[2036] += hb[526] * k[614] - hb[335] * k[625] + hb[109] * kc[240] - hb[13] * kh[62] + hb[236] * kh[1351] - hb[390] * kc[2272] - hb[74] * kh[1593] - hb[166] * kh[2785];
    result_rotated[2041] += hb[526] * k[614] - hb[335] * k[647] + hb[109] * kc[240] - hb[13] * kh[69] + hb[236] * kh[1351] - hb[390] * kc[2272] - hb[74] * kh[1717] - hb[166] * kh[2926];
    result_rotated[2031] += hb[526] * k[614] - hb[335] * k[647] + hb[109] * kc[241] - hb[13] * kh[71] + hb[236] * kh[1352] - hb[390] * kc[2273] - hb[74] * kh[1718] - hb[166] * kh[2928];
    result_rotated[2026] += hb[526] * k[614] - hb[335] * k[625] + hb[109] * kc[241] - hb[13] * kc[2073] + hb[236] * kh[1352] - hb[390] * kc[2273] - hb[74] * kh[1594] - hb[166] * kh[2787];
    result_rotated[2028] += hb[526] * k[616] - hb[335] * k[649] - hb[390] * kc[3317] + hb[166] * kc[3327] + hb[109] * kh[46] + hb[236] * kc[3920] - hb[13] * kh[73] - hb[74] * kh[1726];
    result_rotated[2018] += hb[526] * k[616] - hb[335] * k[627] - hb[390] * kc[3339] + hb[166] * kc[3344] + hb[109] * kh[47] + hb[236] * kc[3919] - hb[13] * kh[68] - hb[74] * kh[1621];
    result_rotated[2110] += 3.0 * (hb[109] * k[3]) + 6.0 * (hb[390] * k[217]) + hb[526] * k[612] - 3.0 * (hb[13] * k[4]) - 6.0 * (hb[166] * k[224]) - hb[335] * k[623] + 3.0 * (hb[236] * kc[42]) - 3.0 * (hb[74] * kc[445]);
    result_rotated[2115] += 3.0 * (hb[109] * k[3]) + 6.0 * (hb[390] * k[217]) + hb[526] * k[612] - 3.0 * (hb[13] * k[6]) - 6.0 * (hb[166] * k[238]) - hb[335] * k[645] + 3.0 * (hb[236] * kc[42]) - 3.0 * (hb[74] * kc[446]);
    result_rotated[1935] += 3.0 * (hb[110] * k[3]) + 6.0 * (hb[394] * k[217]) + hb[528] * k[612] - 3.0 * (hb[11] * k[6]) - 6.0 * (hb[160] * k[238]) - hb[330] * k[645] + 3.0 * (hb[238] * kc[42]) - 3.0 * (hb[67] * kc[446]);
    result_rotated[1930] += 3.0 * (hb[110] * k[3]) + 6.0 * (hb[394] * k[217]) + hb[528] * k[612] - 3.0 * (hb[11] * k[4]) - 6.0 * (hb[160] * k[224]) - hb[330] * k[623] + 3.0 * (hb[238] * kc[42]) - 3.0 * (hb[67] * kc[445]);
    result_rotated[1932] += hb[528] * k[614] - hb[330] * k[647] + hb[110] * kh[37] - hb[11] * kh[70] - hb[394] * kc[2357] + hb[160] * kc[3324] + hb[238] * kh[850] - hb[67] * kh[1670];
    result_rotated[1921] += hb[528] * k[614] - hb[330] * k[647] + hb[110] * kh[38] - hb[11] * kh[72] + hb[394] * kc[2327] - hb[160] * kh[2927] + hb[238] * kh[851] - hb[67] * kh[1671];
    result_rotated[1916] += hb[528] * k[614] - hb[330] * k[625] + hb[110] * kh[38] - hb[11] * kh[63] + hb[394] * kc[2327] - hb[160] * kh[2786] + hb[238] * kh[851] - hb[67] * kh[1452];
    result_rotated[1912] += hb[528] * k[614] - hb[330] * k[625] + hb[110] * kh[39] - hb[11] * kh[64] - hb[394] * kc[2358] + hb[160] * kc[3341] + hb[238] * kh[852] - hb[67] * kh[1453];
    result_rotated[1280] += hb[528] * k[614] - hb[330] * k[625] + hb[110] * kc[240] - hb[11] * kh[62] + hb[238] * kh[1351] - hb[394] * kc[2272] - hb[67] * kh[1593] - hb[160] * kh[2785];
    result_rotated[1285] += hb[528] * k[614] - hb[330] * k[647] + hb[110] * kc[240] - hb[11] * kh[69] + hb[238] * kh[1351] - hb[394] * kc[2272] - hb[67] * kh[1717] - hb[160] * kh[2926];
    result_rotated[1275] += hb[528] * k[614] - hb[330] * k[647] + hb[110] * kc[241] - hb[11] * kh[71] + hb[238] * kh[1352] - hb[394] * kc[2273] - hb[67] * kh[1718] - hb[160] * kh[2928];
    result_rotated[1270] += hb[528] * k[614] - hb[330] * k[625] + hb[110] * kc[241] - hb[11] * kc[2073] + hb[238] * kh[1352] - hb[394] * kc[2273] - hb[67] * kh[1594] - hb[160] * kh[2787];
    result_rotated[1272] += hb[528] * k[616] - hb[330] * k[649] - hb[394] * kc[3317] + hb[160] * kc[3327] + hb[110] * kh[46] + hb[238] * kc[3920] - hb[11] * kh[73] - hb[67] * kh[1726];
    result_rotated[1262] += hb[528] * k[616] - hb[330] * k[627] - hb[394] * kc[3339] + hb[160] * kc[3344] + hb[110] * kh[47] + hb[238] * kc[3919] - hb[11] * kh[68] - hb[67] * kh[1621];
    result_rotated[1933] += hb[528] * k[613] - hb[330] * k[646] - hb[110] * k[42] + hb[11] * k[48] + hb[238] * kh[1128] + hb[394] * kc[476] - hb[67] * kh[1700] - hb[160] * kh[2937];
    result_rotated[1928] += hb[528] * k[613] - hb[330] * k[624] - hb[110] * k[42] + hb[11] * k[45] + hb[238] * kh[1128] + hb[394] * kc[476] - hb[67] * kh[1552] - hb[160] * kh[2816];
    result_rotated[1918] += hb[528] * k[613] - hb[330] * k[624] - hb[110] * k[59] + hb[11] * k[62] + hb[238] * kh[1131] + hb[394] * kc[477] - hb[67] * kh[1554] - hb[160] * kh[2818];
    result_rotated[1923] += hb[528] * k[613] - hb[330] * k[646] - hb[110] * k[59] + hb[11] * k[66] + hb[238] * kh[1131] + hb[394] * kc[477] - hb[67] * kh[1703] - hb[160] * kh[2938];
    result_rotated[1287] += 3.0 * (hb[238] * k[92]) + 3.0 * (hb[394] * k[218]) + hb[528] * k[613] - 3.0 * (hb[67] * k[107]) - 3.0 * (hb[160] * k[239]) - hb[330] * k[646];
    result_rotated[1282] += 3.0 * (hb[238] * k[92]) + 3.0 * (hb[394] * k[218]) + hb[528] * k[613] - 3.0 * (hb[67] * k[97]) - 3.0 * (hb[160] * k[225]) - hb[330] * k[624];
    result_rotated[1284] += hb[528] * k[615] - hb[330] * k[648] + hb[394] * kc[327] - hb[160] * kc[1026] + hb[238] * kh[1129] - hb[67] * kh[1701];
    result_rotated[1264] += hb[528] * k[615] - hb[330] * k[626] + hb[394] * kc[328] - hb[160] * kc[1024] + hb[238] * kh[1132] - hb[67] * kh[1555];
    result_rotated[1268] += hb[528] * k[615] - hb[330] * k[626] - hb[394] * kc[2345] + hb[160] * kc[2823] + hb[238] * kh[1130] - hb[67] * kh[1553];
    result_rotated[1273] += hb[528] * k[615] - hb[330] * k[648] - hb[394] * kc[2345] + hb[160] * kc[2819] + hb[238] * kh[1130] - hb[67] * kh[1702];
    result_rotated[1920] += hb[528] * k[615] - hb[330] * k[648] - hb[394] * kc[2550] + hb[160] * kc[3325] - hb[110] * kh[692] + hb[11] * kh[697] - hb[238] * kc[3730] - hb[67] * kc[3744];
    result_rotated[1910] += hb[528] * k[615] - hb[330] * k[626] - hb[394] * kc[2553] + hb[160] * kc[3342] - hb[110] * kh[689] + hb[11] * kh[695] - hb[238] * kc[3734] - hb[67] * kc[3745];
    result_rotated[2090] += hb[526] * k[615] - hb[335] * k[626] - hb[390] * kc[2553] + hb[166] * kc[3342] - hb[109] * kh[689] + hb[13] * kh[695] - hb[236] * kc[3734] - hb[74] * kc[3745];
    result_rotated[2100] += hb[526] * k[615] - hb[335] * k[648] - hb[390] * kc[2550] + hb[166] * kc[3325] - hb[109] * kh[692] + hb[13] * kh[697] - hb[236] * kc[3730] - hb[74] * kc[3744];
    result_rotated[2040] += hb[526] * k[615] - hb[335] * k[648] + hb[390] * kc[327] - hb[166] * kc[1026] + hb[236] * kh[1129] - hb[74] * kh[1701];
    result_rotated[2029] += hb[526] * k[615] - hb[335] * k[648] - hb[390] * kc[2345] + hb[166] * kc[2819] + hb[236] * kh[1130] - hb[74] * kh[1702];
    result_rotated[2024] += hb[526] * k[615] - hb[335] * k[626] - hb[390] * kc[2345] + hb[166] * kc[2823] + hb[236] * kh[1130] - hb[74] * kh[1553];
    result_rotated[2020] += hb[526] * k[615] - hb[335] * k[626] + hb[390] * kc[328] - hb[166] * kc[1024] + hb[236] * kh[1132] - hb[74] * kh[1555];
}

}  // namespace libaoint::engine
