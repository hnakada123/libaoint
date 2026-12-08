// SPDX-License-Identifier: Apache-2.0
//
// Security regression tests covering integer overflow/truncation, floating-point
// edge cases (NaN/Inf/huge exponents), negative angular momentum, parser DoS
// and path validation, utility-header bounds checks, fitting safeguards, and
// concurrent diagnostic logging.

#include <libaoint.hpp>
#include <libaoint/solidharmonics.h>
#include <libaoint/tensor.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;

void expect(bool cond, const std::string& what)
{
    std::printf("  [%s] %s\n", cond ? " ok " : "FAIL", what.c_str());
    if (!cond) ++g_failed;
}

template <class E>
bool throws(const std::function<void()>& f)
{
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

void set_env(const char* name, const std::string& value)
{
#if defined(_WIN32)
    _putenv_s(name, value.c_str());
#else
    if (value.empty()) {
        unsetenv(name);
    } else {
        setenv(name, value.c_str(), 1);
    }
#endif
}

struct EnvGuard {
    std::string name;
    bool had = false;
    std::string old_val;

    explicit EnvGuard(const char* n) : name(n)
    {
        if (const char* v = std::getenv(n)) {
            had = true;
            old_val = v;
        }
    }
    ~EnvGuard()
    {
        if (had) {
            set_env(name.c_str(), old_val);
        } else {
            set_env(name.c_str(), "");
        }
    }
};

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::string& tag)
        : dir(std::filesystem::temp_directory_path() / tag)
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir);
    }
    ~TempDirGuard()
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void write_text(const std::filesystem::path& p, const std::string& content)
{
    std::filesystem::create_directories(p.parent_path());
    std::ofstream os(p);
    os << content;
}

void test_nshellsets_overflow()
{
    std::printf("== #1 Engine::nshellsets() overflow/truncation ==\n");
    using namespace libaoint;
    // 30,893 point charges: ncenter = 30,895, ncoord = 92,685,
    // ncoord * (ncoord + 1) / 2 = 4,295,300,955 > UINT_MAX.
    Engine::point_charges_type huge_charges(30893, {1.0, {{0.0, 0.0, 0.0}}});

    Engine e0(Operator::nuclear, 1, 0, 0, 1e-12, huge_charges);
    expect(e0.nshellsets() == 1u, "nuclear deriv0 accepts 30,893 charges");

    Engine e1(Operator::nuclear, 1, 0, 1, 1e-12, huge_charges);
    expect(e1.nshellsets() == 6u + 3u * 30893u, "nuclear deriv1 accepts 30,893 charges");

    expect(throws<std::overflow_error>([&] {
               Engine e2(Operator::nuclear, 1, 0, 2, 1e-12, huge_charges);
               (void)e2;
           }),
           "nuclear deriv2 constructor rejects shell-set count > UINT_MAX");

    Engine e2(Operator::nuclear, 1, 0, 2);
    expect(throws<std::overflow_error>([&] { e2.set_params(huge_charges); }),
           "nuclear deriv2 set_params rejects shell-set count > UINT_MAX");

    Engine e_switch(Operator::coulomb, 1, 0, 2);
    e_switch.set_params(huge_charges);
    expect(throws<std::overflow_error>([&] { e_switch.set(Operator::nuclear); }) &&
               e_switch.oper() == Operator::coulomb,
           "Engine::set(Operator::nuclear) rejects overflow and keeps previous operator");
}

void test_yukawa_large_u()
{
    std::printf("== #2 Yukawa/Slater double->int cast safety for huge U ==\n");
    using namespace libaoint;

    // Through Engine::compute with Operator::stg and Operator::stg_x_coulomb
    const Shell diffuse{{1.0e-6}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
    Engine e_yuk(Operator::stg_x_coulomb, 1, 0, 0, 0.0, 1.0e4);
    e_yuk.compute(diffuse, diffuse, diffuse, diffuse);
    Engine e_stg(Operator::stg, 1, 0, 0, 0.0, 1.0e4);
    e_stg.compute(diffuse, diffuse, diffuse, diffuse);
    expect(e_yuk.results()[0] != nullptr && std::isfinite(e_yuk.results()[0][0]) &&
               e_stg.results()[0] != nullptr && std::isfinite(e_stg.results()[0][0]),
           "Engine stg/stg_x_coulomb with huge U completes safely with finite results");

    Engine e_yuk_inf(Operator::stg_x_coulomb, 1, 0, 0, 0.0, 1.0e200);
    e_yuk_inf.compute(diffuse, diffuse, diffuse, diffuse);
    Engine e_stg_inf(Operator::stg, 1, 0, 0, 0.0, 1.0e200);
    e_stg_inf.compute(diffuse, diffuse, diffuse, diffuse);
    expect(e_yuk_inf.results()[0] != nullptr && e_yuk_inf.results()[0][0] == 0.0 &&
               e_stg_inf.results()[0] != nullptr && e_stg_inf.results()[0][0] == 0.0,
           "Engine stg/stg_x_coulomb handles U overflow to +Inf cleanly as 0");
}

void test_negative_angular_momentum()
{
    std::printf("== #3 Negative angular momentum rejection ==\n");
    using namespace libaoint;
    Shell s_ok{{1.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
    Shell s_d{{1.0}, {{2, false, {1.0}}}, {{0.0, 0.0, 0.0}}};

    Shell s_neg1 = s_ok;
    s_neg1.contr[0].l = -1;
    Shell s_neg4 = s_ok;
    s_neg4.contr[0].l = -4;
    Shell s_neg100 = s_ok;
    s_neg100.contr[0].l = -100;

    Engine e1(Operator::overlap, 1, 2);
    expect(throws<std::invalid_argument>([&] { e1.compute(s_neg1, s_ok); }) &&
               throws<std::invalid_argument>([&] { e1.compute(s_ok, s_neg100); }),
           "Engine::compute1 rejects mutated l < 0");

    Engine e2(Operator::coulomb, 1, 3);
    expect(throws<std::invalid_argument>([&] { e2.compute(s_neg1, s_ok, s_ok, s_ok); }) &&
               throws<std::invalid_argument>([&] { e2.compute(s_neg100, s_neg100, s_neg100, s_neg100); }) &&
               throws<std::invalid_argument>([&] { e2.compute(s_d, s_d, s_d, s_neg4); }),
           "Engine::compute2 rejects mutated l < 0 (including -1, -100, and type-collision quartet)");

    expect(throws<std::invalid_argument>([&] {
               Shell bad({1.0}, {{-1, false, {1.0}}}, {{0.0, 0.0, 0.0}});
               (void)bad;
           }),
           "Shell constructor rejects l < 0");

    std::ostringstream os;
    os << s_neg1;
    expect(!os.str().empty(), "Shell operator<< prints mutated l < 0 safely");
}

void test_nan_inf_and_extreme_floats()
{
    std::printf("== #4 NaN/Inf/overflow safety ==\n");
    using namespace libaoint;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // Shell constructor with embed=false
    expect(throws<std::invalid_argument>([&] { Shell s({nan}, {{0, false, {1.0}}}, {{0, 0, 0}}, false); }) &&
               throws<std::invalid_argument>([&] { Shell s({inf}, {{0, false, {1.0}}}, {{0, 0, 0}}, false); }) &&
               throws<std::invalid_argument>([&] { Shell s({-1.0}, {{0, false, {1.0}}}, {{0, 0, 0}}, false); }) &&
               throws<std::invalid_argument>([&] { Shell s({1.0}, {{0, false, {nan}}}, {{0, 0, 0}}, false); }) &&
               throws<std::invalid_argument>([&] { Shell s({1.0}, {{0, false, {1.0}}}, {{nan, 0, 0}}, false); }),
           "Shell(..., false) rejects NaN/Inf/negative exponents, NaN coeff, and NaN center");

    Shell valid{{1.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
    Shell mut_inf_exp = valid;
    mut_inf_exp.alpha[0] = inf;
    Shell mut_nan_exp = valid;
    mut_nan_exp.alpha[0] = nan;
    Shell mut_zero_exp = valid;
    mut_zero_exp.alpha[0] = 0.0;
    Shell mut_nan_o = valid;
    mut_nan_o.O[0] = nan;
    Shell mut_inf_c = valid;
    mut_inf_c.contr[0].coeff[0] = inf;

    Engine e1(Operator::nuclear, 1, 2);
    e1.set_params(Engine::point_charges_type{{1.0, {{0.0, 0.0, 1.0}}}});
    expect(throws<std::invalid_argument>([&] { e1.compute(mut_inf_exp, valid); }) &&
               throws<std::invalid_argument>([&] { e1.compute(mut_nan_exp, valid); }) &&
               throws<std::invalid_argument>([&] { e1.compute(mut_nan_o, valid); }) &&
               throws<std::invalid_argument>([&] { e1.compute(mut_inf_c, valid); }),
           "Engine::compute1 rejects mutated Inf/NaN exponents, centers, and coefficients");

    Engine e1_badq(Operator::nuclear, 1, 2);
    e1_badq.set_params(Engine::point_charges_type{{nan, {{0.0, 0.0, 1.0}}}});
    Engine e1_badqo(Operator::nuclear, 1, 2);
    e1_badqo.set_params(Engine::point_charges_type{{1.0, {{inf, 0.0, 1.0}}}});
    expect(throws<std::invalid_argument>([&] { e1_badq.compute(valid, valid); }) &&
               throws<std::invalid_argument>([&] { e1_badqo.compute(valid, valid); }),
           "Engine::compute1 rejects non-finite point charges and coordinates");

    Engine e2(Operator::coulomb, 1, 4);
    expect(throws<std::invalid_argument>([&] { e2.compute(mut_inf_exp, valid, valid, valid); }) &&
               throws<std::invalid_argument>([&] { e2.compute(mut_nan_exp, valid, valid, valid); }) &&
               throws<std::invalid_argument>([&] { e2.compute(mut_zero_exp, valid, valid, valid); }) &&
               throws<std::invalid_argument>([&] { e2.compute(mut_nan_o, valid, valid, valid); }) &&
               throws<std::invalid_argument>([&] { e2.compute(mut_inf_c, valid, valid, valid); }),
           "Engine::compute2 rejects mutated zero/Inf/NaN exponents, centers, and coefficients");

    Engine e2_nan_w(Operator::erf_coulomb, 1, 0, 0, 1e-12, nan);
    Engine e2_inf_z(Operator::stg_x_coulomb, 1, 0, 0, 1e-12, inf);
    Engine e2_nan_prescale(Operator::coulomb, 1, 0);
    e2_nan_prescale.prescale_by(nan);
    expect(throws<std::invalid_argument>([&] { e2_nan_w.compute(valid, valid, valid, valid); }) &&
               throws<std::invalid_argument>([&] { e2_inf_z.compute(valid, valid, valid, valid); }) &&
               throws<std::invalid_argument>([&] { e2_nan_prescale.compute(valid, valid, valid, valid); }),
           "Engine rejects NaN omega, Inf zeta, and NaN prescale");

    // Finite extreme exponent where alpha + beta overflows to +Inf -> internal T/rho may become NaN.
    // Must never OOB-read Boys / erfcx / Rys tables (either completes safely or throws invalid_argument).
    Shell huge_s({1.0e308}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}, false);
    Shell huge_s2({1.0e308}, {{0, false, {1.0}}}, {{0.0, 0.0, 1.0}}, false);
    Shell huge_s4({1.0e308, 1.0e308, 1.0e308, 1.0e308},
                  {{0, false, {1.0, 1.0, 1.0, 1.0}}}, {{0.0, 0.0, 0.0}}, false);
    Shell huge_g({1.0e308}, {{4, false, {1.0}}}, {{0.0, 0.0, 0.0}}, false);
    auto run_no_crash = [](const std::function<void()>& fn) {
        try {
            fn();
        } catch (const std::invalid_argument&) {
            // cleanly rejected internal NaN/Inf is safe
        }
    };
    run_no_crash([&] { e1.compute(huge_s, huge_s2); });
    run_no_crash([&] { e2.compute(huge_s, huge_s2, huge_s, huge_s2); });
    run_no_crash([&] { e2.compute(huge_s4, huge_s2, huge_s, huge_s2); });  // 4-lane SIMD Boys path
    run_no_crash([&] { e2.compute(huge_g, huge_s2, huge_s, huge_s2); });   // Rys quadrature path
    Engine e2_yuk(Operator::stg_x_coulomb, 4, 0, 0, 0.0, 1.0);
    run_no_crash([&] { e2_yuk.compute(huge_s, huge_s2, huge_s, huge_s2); });   // scalar Yukawa path
    run_no_crash([&] { e2_yuk.compute(huge_s4, huge_s2, huge_s, huge_s2); });  // 4-lane SIMD Yukawa path
    expect(true, "Extreme finite exponents overflowing alpha+beta do not crash or OOB-read tables");

    // .xyz parser rejects nan, inf, and overflow during Angstrom -> Bohr conversion
    std::istringstream xyz_nan("1\nc\nH nan 0.0 0.0\n");
    std::istringstream xyz_inf("1\nc\nH inf 0.0 0.0\n");
    std::istringstream xyz_ovf("1\nc\nH 1e308 0.0 0.0\n");
    expect(throws<std::logic_error>([&] { (void)read_dotxyz(xyz_nan); }) &&
               throws<std::logic_error>([&] { (void)read_dotxyz(xyz_inf); }) &&
               throws<std::logic_error>([&] { (void)read_dotxyz(xyz_ovf); }),
           "read_dotxyz rejects nan, inf, and coordinate conversion overflow");
}

void test_parser_oom_and_basis_path()
{
    std::printf("== #5 & #6 Parser OOM DoS, path traversal, NUL byte, error sanitization ==\n");
    using namespace libaoint;

    // #5: Huge declared counts with tiny streams must fail fast without OOM
    std::istringstream huge_xyz("9000000000000000000\ncomment\n");
    expect(throws<std::logic_error>([&] { (void)read_dotxyz(huge_xyz); }),
           "read_dotxyz rejects huge atom count without upfront OOM allocation");

    TempDirGuard tmp("libaoint_test_security_basis");
    write_text(tmp.dir / "oom.g94", "****\nH 0\nS 9000000000000000000 1.00\n****\n");
    write_text(tmp.dir / "nan.g94", "****\nH 0\nS 1 1.00\n NaN 1.0\n****\n");
    write_text(tmp.dir / "inf.g94", "****\nH 0\nS 1 1.00\n Inf 1.0\n****\n");
    write_text(tmp.dir / "scale_ovf.g94", "****\nH 0\nS 1 1e200\n 1.0 1.0\n****\n");
    write_text(tmp.dir / "secret_bad.g94", "****\nTOPSECRETTOKEN 0\nS 1 1.00\n 1.0 1.0\n****\n");
    write_text(tmp.dir / "probe.g94", "****\nH 0\nS 1 1.00\n 1.0 1.0\n****\n");
    write_text(tmp.dir / "def2Ij.g94", "****\nH 0\nS 1 1.00\n 1.5 1.0\n****\n");

    expect(throws<std::logic_error>([&] {
               (void)BasisSet::read_g94_basis_library((tmp.dir / "oom.g94").string());
           }),
           "read_g94_basis_library rejects huge nprim without upfront OOM allocation");
    expect(throws<std::logic_error>([&] {
               (void)BasisSet::read_g94_basis_library((tmp.dir / "nan.g94").string());
           }) &&
               throws<std::logic_error>([&] {
                   (void)BasisSet::read_g94_basis_library((tmp.dir / "inf.g94").string());
               }) &&
               throws<std::logic_error>([&] {
                   (void)BasisSet::read_g94_basis_library((tmp.dir / "scale_ovf.g94").string());
               }),
           "read_g94_basis_library rejects NaN, Inf, and overflowing scale factor");

    // #6: Error message does not leak full directory path or raw unknown token
    bool sanitized = false;
    try {
        (void)BasisSet::read_g94_basis_library((tmp.dir / "secret_bad.g94").string());
    } catch (const std::logic_error& ex) {
        const std::string msg = ex.what();
        sanitized = msg.find("TOPSECRETTOKEN") == std::string::npos &&
                    msg.find(tmp.dir.string()) == std::string::npos &&
                    msg.find("secret_bad.g94") != std::string::npos;
    }
    expect(sanitized, "g94 parse error omits full directory path and raw element token");

    // #6: NUL byte rejected in direct file path
    const std::string nul_path = (tmp.dir / "probe.g94").string() + std::string("\0extra", 6);
    expect(throws<std::invalid_argument>([&] {
               (void)BasisSet::read_g94_basis_library(nul_path);
           }),
           "read_g94_basis_library rejects embedded NUL byte");

    // #6: Path traversal / NUL / invalid characters in BasisSet(name, ...)
    EnvGuard g1("LIBAOINT_DATA_PATH");
    EnvGuard g2("LIBINT_DATA_PATH");
    set_env("LIBAOINT_DATA_PATH", tmp.dir.string() + "/");  // trailing slash must still work
    set_env("LIBINT_DATA_PATH", "");
    const std::vector<Atom> h{{1, 0.0, 0.0, 0.0}};

    expect(BasisSet("probe", h).size() == 1 && BasisSet("def2/j", h).size() == 1,
           "BasisSet loads valid names (including trailing slash dir and '/' -> 'I')");

    const std::vector<std::string> bad_names{
        "",
        "../../etc/passwd",
        "..\\..\\secret",
        "C:probe",
        "/etc/passwd",
        ".hidden",
        "probe\n",
        std::string("probe\0.txt", 10),
    };
    bool all_rejected = true;
    for (const auto& bn : bad_names) {
        all_rejected = all_rejected &&
                       throws<std::invalid_argument>([&] { BasisSet b(bn, h, false); }) &&
                       throws<std::invalid_argument>([&] { BasisSet b(bn, h, true); });
    }
    expect(all_rejected, "BasisSet rejects traversal, backslashes, drive prefixes, NUL, and control chars");
}

void test_shell_array_mismatch()
{
    std::printf("== #7 Shell mismatched array lengths ==\n");
    using namespace libaoint;
    Shell s{{3.0, 1.0, 0.5}, {{0, false, {0.2, 0.5, 0.3}}}, {{0.0, 0.0, 0.0}}};
    Shell short_coeff = s;
    short_coeff.contr[0].coeff.pop_back();

    Engine e1(Operator::overlap, 3, 0);
    Engine e2(Operator::coulomb, 3, 0);
    expect(throws<std::invalid_argument>([&] { e1.compute(short_coeff, s); }) &&
               throws<std::invalid_argument>([&] { e2.compute(short_coeff, s, s, s); }),
           "Engine::compute1 and compute2 reject coeff.size() != alpha.size()");

    std::ostringstream os;
    os << short_coeff;
    expect(os.str().find("<missing>") != std::string::npos,
           "Shell operator<< handles short coeff vector without OOB");

    Shell short_ln = s;
    short_ln.max_ln_coeff.resize(1);
    const ShellPair sp(short_ln, s, -100.0);
    e2.set_precision(1e-12);
    e2.compute(short_ln, s, short_ln, s);
    expect(sp.primpairs.size() <= 9 && e2.results()[0] != nullptr,
           "ShellPair and Engine screening handle short max_ln_coeff safely");
}

void test_utility_bounds()
{
    std::printf("== #8 Utility headers bounds/overflow ==\n");
    using namespace libaoint;

    // Tensor
    expect(throws<std::invalid_argument>([] { Tensor<int> t(-1, 2); }) &&
               throws<std::overflow_error>([] {
                   Tensor<int> t(std::size_t(1) << 40, std::size_t(1) << 40);
               }),
           "Tensor rejects negative dimensions and dimension product overflow");
    Tensor<int> t(2, 3);
    expect(throws<std::out_of_range>([&] { (void)t(0, 0, 0); }) &&
               throws<std::out_of_range>([&] { (void)t(-1, 0); }) &&
               throws<std::out_of_range>([&] { (void)t(2, 0); }) &&
               throws<std::out_of_range>([&] { (void)t(0, 3); }),
           "Tensor rejects too many indices, negative indices, and out-of-range indices");

    // solidharmonics
    double buf[16]{};
    expect(throws<std::out_of_range>([&] { solidharmonics::transform_first2(-1, 0, 1, buf, buf); }) &&
               throws<std::out_of_range>([&] { solidharmonics::tform_last2(1, 0, -1, buf, buf); }) &&
               throws<std::out_of_range>([&] { solidharmonics::tform_cols(1, -1, buf, buf); }) &&
               throws<std::out_of_range>([&] { solidharmonics::tform_rows(-1, 1, buf, buf); }) &&
               throws<std::out_of_range>([&] {
                   solidharmonics::transform_first(std::size_t(1) << 32, 1, buf, buf);
               }),
           "solidharmonics rejects negative l and uint32-truncating l before buffer allocation");
}

void test_concurrent_verbose_logging()
{
    std::printf("== #10 Thread-safe verbose logging ==\n");
    using namespace libaoint;
    TempDirGuard tmp("libaoint_test_security_verbose");
    const std::string g94_path = (tmp.dir / "tiny.g94").string();
    write_text(g94_path, "****\nH 0\nS 1 1.00\n 1.0 1.0\n****\n");

    std::ostringstream log;
    finalize();
    initialize(log);

    constexpr int kThreads = 8;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int i = 0; i < kThreads; ++i) {
        threads.emplace_back([&] {
            for (int r = 0; r < 5; ++r) {
                (void)BasisSet::read_g94_basis_library(g94_path);
            }
        });
    }
    for (auto& th : threads) th.join();
    finalize();

    const std::string out = log.str();
    std::size_t lines = 0;
    std::istringstream iss(out);
    for (std::string line; std::getline(iss, line);) {
        if (line.rfind("libaoint: reading basis set from ", 0) == 0) ++lines;
    }
    expect(lines == static_cast<std::size_t>(kThreads * 5),
           "concurrent read_g94_basis_library writes 40 intact verbose lines without races");
}

}  // namespace

int main()
{
    libaoint::initialize();
    test_nshellsets_overflow();
    test_yukawa_large_u();
    test_negative_angular_momentum();
    test_nan_inf_and_extreme_floats();
    test_parser_oom_and_basis_path();
    test_shell_array_mismatch();
    test_utility_bounds();
    test_concurrent_verbose_logging();
    libaoint::finalize();
    std::printf("%s\n", g_failed == 0 ? "ALL PASSED" : "FAILURES");
    return g_failed == 0 ? 0 : 1;
}
