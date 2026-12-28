// SPDX-License-Identifier: Apache-2.0
//
// Security regression tests covering integer overflow/truncation, floating-point
// edge cases (NaN/Inf/huge exponents), negative angular momentum, parser DoS
// and path validation, utility-header bounds checks, fitting safeguards, and
// concurrent diagnostic logging.

#include <libaoint.hpp>
#include <libaoint/compat/libint2/cgshell_ordering.h>
#include <libaoint/compat/libint2/cgshellinfo.h>
#include <libaoint/compat/libint2/math.h>
#include <libaoint/compat/libint2/shgshell_ordering.h>
#include <libaoint/solidharmonics.h>
#include <libaoint/tensor.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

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
    {
#if !defined(_WIN32)
        std::string tmpl = (std::filesystem::temp_directory_path() / (tag + "_XXXXXX")).string();
        if (::mkdtemp(tmpl.data()) == nullptr) {
            throw std::runtime_error("mkdtemp failed for " + tag);
        }
        dir = tmpl;
#else
        dir = std::filesystem::temp_directory_path() /
              (tag + "_" + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())));
        std::filesystem::create_directories(dir);
#endif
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
               throws<std::invalid_argument>([&] { e1.compute(mut_zero_exp, valid); }) &&
               throws<std::invalid_argument>([&] { e1.compute(valid, mut_zero_exp); }) &&
               throws<std::invalid_argument>([&] { e1.compute(mut_nan_o, valid); }) &&
               throws<std::invalid_argument>([&] { e1.compute(mut_inf_c, valid); }),
           "Engine::compute1 rejects mutated zero/Inf/NaN exponents, centers, and coefficients");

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

    // Exponent 0 is for the unit shell only: s type, one primitive, coefficient 1.
    {
        std::vector<Shell> bad(6, Shell::unit());
        bad[0].alpha[0] = -1.0;
        bad[1].alpha[0] = nan;
        bad[2].contr[0].coeff[0] = 2.0;
        bad[3].contr[0].l = 1;
        bad[4].O[1] = nan;
        bad[5].alpha.push_back(0.0);
        bad[5].contr[0].coeff.push_back(1.0);
        bool rejected = true;
        for (const Shell& s : bad) {
            rejected = rejected &&
                       throws<std::invalid_argument>([&] { e1.compute(valid, s); }) &&
                       throws<std::invalid_argument>([&] { e1.compute(s, valid); }) &&
                       throws<std::invalid_argument>([&] { e2.compute(valid, s, valid, valid); }) &&
                       throws<std::invalid_argument>([&] { e2.compute(valid, valid, s, valid); });
        }
        expect(rejected, "Engine rejects shells that differ from the unit shell in one property");
    }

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

void test_atom_plan_and_schwarz_bounds_validation()
{
    std::printf("== #11 Atom-group derivative plans & SchwarzBounds validation ([H-01], [H-02], [M-05]) ==\n");
    using namespace libaoint;

    const std::vector<Atom> atoms{
        {1, 0.0, 0.0, 0.0},
        {1, 0.0, 0.0, 1.4},
        {1, 1.4, 0.0, 0.0},
        {1, 0.0, 20.0, 0.0},
    };
    std::vector<Shell> shells;
    for (const auto& a : atoms) {
        shells.push_back(Shell{{1.2}, {{0, false, {1.0}}}, {{a.x, a.y, a.z}}});
    }
    const BasisContext ctx4(shells, atoms);
    const BasisContext ctx1(std::vector<Shell>{shells[0]});
    const SchwarzBounds small_bounds(ctx1, Operator::coulomb, 2);

    Evaluator ev_d1(ctx4, Operator::coulomb, 1);
    Evaluator ev_d2(ctx4, Operator::coulomb, 2);
    Workspace ws;

    // [H-01]: Malformed overlapping group masks must be rejected without stack OOB write.
    QuartetAtomPlan bad_d1{};
    bad_d1.group_count = 4;
    bad_d1.skipped_group = -1;
    bad_d1.active_axes = 0x7u;
    bad_d1.center_mask_of_group = {0xFu, 0xFu, 0xFu, 0xFu};
    bad_d1.axis_mask_of_group = {0x7u, 0x7u, 0x7u, 0x7u};
    std::array<double, 12> buf12{};
    std::array<double*, 12> ptr12{};
    for (int i = 0; i < 12; ++i) ptr12[static_cast<std::size_t>(i)] = &buf12[static_cast<std::size_t>(i)];
    expect(throws<std::invalid_argument>([&] {
               (void)ev_d1.compute_deriv1_atoms(0, 1, 2, 3, bad_d1, ptr12.data(), ws);
           }),
           "compute_deriv1_atoms rejects overlapping center_mask_of_group");

    QuartetAtomHessianPlan bad_d2{};
    bad_d2.group_count = 4;
    bad_d2.skipped_group = -1;
    bad_d2.center_mask_of_group = {0xFu, 0xFu, 0xFu, 0xFu};
    bad_d2.any_active = true;
    for (auto& m : bad_d2.active_row_mask) m = 0xFFFu;
    std::array<double, 144> buf144{};
    std::array<double*, 144> ptr144{};
    for (int i = 0; i < 144; ++i) ptr144[static_cast<std::size_t>(i)] = &buf144[static_cast<std::size_t>(i)];
    expect(throws<std::invalid_argument>([&] {
               (void)ev_d2.compute_deriv2_atoms(0, 1, 2, 3, bad_d2, ptr144, ws);
           }),
           "compute_deriv2_atoms rejects overlapping center_mask_of_group");

    // [H-02]: Mismatched smaller-basis SchwarzBounds in plan_deriv1_atoms / plan_deriv2_atoms
    expect(throws<std::invalid_argument>([&] {
               (void)ev_d1.plan_deriv1_atoms(0, 1, 2, 3, 0x7u, &small_bounds, 1e-10, 1.0);
           }) &&
               throws<std::invalid_argument>([&] {
                   (void)ev_d2.plan_deriv2_atoms(0, 1, 2, 3, &small_bounds, 1e-10, 1.0);
               }),
           "plan_deriv1_atoms and plan_deriv2_atoms reject mismatched smaller-basis SchwarzBounds");

    // [M-05]: Evaluator retains SchwarzBounds copy (no UAF), rejects mismatched omega/norm,
    // and respects prescale_by during Schwarz screening.
    Evaluator ev_d0(ctx4, Operator::erf_coulomb, 0, 1e-3, 0.5);
    {
        SchwarzBounds temp_bounds(ctx4, Operator::erf_coulomb, 0, 0.5,
                                  CartesianShellNormalization::standard);
        ev_d0.set_schwarz_bounds(&temp_bounds);
    }
    double val = -1.0;
    expect(!ev_d0.compute2(3, 0, 3, 0, &val, ws, 1e-3) &&
               ev_d0.compute2(0, 0, 0, 0, &val, ws, 1e-3) && val > 0.1,
           "Evaluator::set_schwarz_bounds retains internal copy after temporary is destroyed");

    SchwarzBounds wrong_omega(ctx4, Operator::erf_coulomb, 0, 2.0,
                              CartesianShellNormalization::standard);
    SchwarzBounds wrong_norm(ctx4, Operator::erf_coulomb, 0, 0.5,
                             CartesianShellNormalization::uniform);
    expect(throws<std::invalid_argument>([&] { ev_d0.set_schwarz_bounds(&wrong_omega); }) &&
               throws<std::invalid_argument>([&] { ev_d0.set_schwarz_bounds(&wrong_norm); }),
           "Evaluator::set_schwarz_bounds rejects mismatched omega and Cartesian normalization");

    Evaluator ev_scaled(ctx4, Operator::coulomb, 0);
    SchwarzBounds coul_bounds(ctx4, Operator::coulomb, 2);
    ev_scaled.set_schwarz_bounds(&coul_bounds);
    const double raw_bound = coul_bounds.quartet_bound_d0(0, 1, 0, 1);
    ev_scaled.prescale_by(1.0e6);
    double scaled_out = 0.0;
    expect(ev_scaled.compute2(0, 1, 0, 1, &scaled_out, ws, raw_bound * 10.0) &&
               std::abs(scaled_out) > raw_bound * 10.0,
           "Evaluator Schwarz cutoff accounts for |prescale| without false omission");

    // [M-05]: Deriv1ScreenerScratch / Deriv2ScreenerScratch partial traversal + reset to smaller screener
    Deriv1Screener scr1_big(coul_bounds, 1e-14, 1.0);
    Deriv1Screener scr1_small(small_bounds, 1e-14, 1.0);
    Deriv1ScreenerScratch scratch1;
    std::size_t cur1 = 0;
    Deriv1QuartetCandidate cand1[1]{};
    (void)scr1_big.next_batch(&cur1, scratch1, cand1, 1);  // leaves pending_row populated
    cur1 = 0;
    const std::size_t n_small1 = scr1_small.next_batch(&cur1, scratch1, cand1, 1);
    expect(n_small1 == 0 || (cand1[0].i == 0 && cand1[0].j == 0 && cand1[0].k == 0 && cand1[0].l == 0),
           "Deriv1ScreenerScratch discards stale candidates when switched to another screener");

    Deriv2Screener scr2_big(coul_bounds, 1e-14, 1.0);
    Deriv2Screener scr2_small(small_bounds, 1e-14, 1.0);
    Deriv2ScreenerScratch scratch2;
    std::size_t cur2 = 0;
    Deriv2QuartetCandidate cand2[1]{};
    (void)scr2_big.next_batch(&cur2, scratch2, cand2, 1);
    cur2 = 0;
    const std::size_t n_small2 = scr2_small.next_batch(&cur2, scratch2, cand2, 1);
    expect(n_small2 == 0 || (cand2[0].i == 0 && cand2[0].j == 0 && cand2[0].k == 0 && cand2[0].l == 0),
           "Deriv2ScreenerScratch discards stale candidates when switched to another screener");
}

void test_rsh_omega_overflow_and_df_boys()
{
    std::printf("== #12 Range-separated omega^2 overflow & high-AM DF Boys ([H-03]) ==\n");
    using namespace libaoint;

    const Shell k_fit{{1.3}, {{7, true, {1.0}}}, {{0.0, 0.0, 0.0}}};
    const Shell i_ao1{{0.9}, {{6, true, {1.0}}}, {{0.2, -0.1, 0.4}}};
    const Shell i_ao2{{1.1}, {{6, true, {1.0}}}, {{-0.3, 0.2, 0.7}}};
    const Shell k_fit2{{1.1}, {{7, true, {1.0}}}, {{0.1, 0.3, 0.8}}};

    // 3c DF (k | i i): L = 7 + 6 + 6 = 19 (> 15) with omega = 1e200 (omega^2 = +Inf)
    Engine e3_coul(Operator::coulomb, 1, 7, 0, 0.0, {}, BraKet::xs_xx);
    Engine e3_erf(Operator::erf_coulomb, 1, 7, 0, 0.0, 1.0e200, BraKet::xs_xx);
    Engine e3_erfc(Operator::erfc_coulomb, 1, 7, 0, 0.0, 1.0e200, BraKet::xs_xx);
    e3_coul.compute(k_fit, i_ao1, i_ao2);
    e3_erf.compute(k_fit, i_ao1, i_ao2);
    e3_erfc.compute(k_fit, i_ao1, i_ao2);
    const std::size_t n3 = k_fit.size() * i_ao1.size() * i_ao2.size();
    double max_3c_diff = 0.0, max_3c_erfc = 0.0;
    bool finite_3c = true;
    for (std::size_t idx = 0; idx < n3; ++idx) {
        const double vc = e3_coul.results()[0][idx];
        const double ve = e3_erf.results()[0][idx];
        const double vr = e3_erfc.results()[0][idx];
        finite_3c = finite_3c && std::isfinite(vc) && std::isfinite(ve) && std::isfinite(vr);
        max_3c_diff = std::max(max_3c_diff, std::abs(ve - vc));
        max_3c_erfc = std::max(max_3c_erfc, std::abs(vr));
    }
    expect(finite_3c && max_3c_diff < 1e-13 && max_3c_erfc == 0.0,
           "3c DF (k|ii) L=19 with omega=1e200 matches Coulomb limit without NaN or terminate");

    // 2c DF deriv=2 (h | h): max_am_fitting(2) == 5, exercises df_2center deriv=2 with omega = 1e200,
    // plus 2c DF deriv=0 (k | k) L=14 with omega = 1e200.
    const Shell h_fit1{{1.3}, {{5, true, {1.0}}}, {{0.0, 0.0, 0.0}}};
    const Shell h_fit2{{1.1}, {{5, true, {1.0}}}, {{0.1, 0.3, 0.8}}};
    Engine e2_coul(Operator::coulomb, 1, 5, 2, 0.0, {}, BraKet::xs_xs);
    Engine e2_erf(Operator::erf_coulomb, 1, 5, 2, 0.0, 1.0e200, BraKet::xs_xs);
    e2_coul.compute(h_fit1, h_fit2);
    e2_erf.compute(h_fit1, h_fit2);
    const std::size_t n2 = h_fit1.size() * h_fit2.size();
    double max_2c_diff = 0.0;
    bool finite_2c = true;
    for (std::size_t s = 0; s < e2_erf.nshellsets(); ++s) {
        for (std::size_t idx = 0; idx < n2; ++idx) {
            const double vc = e2_coul.results()[s][idx];
            const double ve = e2_erf.results()[s][idx];
            finite_2c = finite_2c && std::isfinite(vc) && std::isfinite(ve);
            max_2c_diff = std::max(max_2c_diff, std::abs(ve - vc));
        }
    }
    Engine e2_k0_coul(Operator::coulomb, 1, 7, 0, 0.0, {}, BraKet::xs_xs);
    Engine e2_k0_erf(Operator::erf_coulomb, 1, 7, 0, 0.0, 1.0e200, BraKet::xs_xs);
    e2_k0_coul.compute(k_fit, k_fit2);
    e2_k0_erf.compute(k_fit, k_fit2);
    for (std::size_t idx = 0; idx < k_fit.size() * k_fit2.size(); ++idx) {
        const double vc = e2_k0_coul.results()[0][idx];
        const double ve = e2_k0_erf.results()[0][idx];
        finite_2c = finite_2c && std::isfinite(vc) && std::isfinite(ve);
        max_2c_diff = std::max(max_2c_diff, std::abs(ve - vc));
    }
    expect(finite_2c && max_2c_diff < 1e-12,
           "2c DF deriv2 (h|h) and deriv0 (k|k) with omega=1e200 match Coulomb limit without terminate");
}

void test_shell_am_and_renorm_guards()
{
    std::printf("== #13 Shell AM cap, renorm overflow, and Direct Rys d2 nAB<8 ([H-04], [H-05]) ==\n");
    using namespace libaoint;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    expect(ncart(-5) == 0 && npure(-5) == 0 &&
               ncart(std::numeric_limits<int>::max()) > 0 &&
               npure(std::numeric_limits<int>::max()) > 0,
           "ncart and npure handle negative and INT_MAX inputs without signed overflow");

    expect(throws<std::invalid_argument>([] {
               Shell bad({1.0}, {{33, false, {1.0}}}, {{0.0, 0.0, 0.0}});
               (void)bad;
           }),
           "Shell constructor rejects angular momentum l > 32");

    Shell movable{{1.0}, {{1, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
    expect(throws<std::invalid_argument>([&] { movable.move({{nan, 0.0, 0.0}}); }) &&
               throws<std::invalid_argument>([&] { movable.move({{0.0, inf, 0.0}}); }),
           "Shell::move rejects non-finite coordinates");

    expect(throws<std::invalid_argument>([] {
               Shell bad({1.0e200}, {{20, false, {0.0}}}, {{0.0, 0.0, 0.0}}, true);
               (void)bad;
           }) &&
               throws<std::invalid_argument>([] {
                   Shell bad({1.0e-300}, {{20, false, {1.0}}}, {{0.0, 0.0, 0.0}}, true);
                   (void)bad;
               }),
           "Shell::renorm rejects overflowing/underflowing primitive norms (including 0 * Inf)");

    // [H-05]: Uncontracted (s, d | g, g) 2nd derivative -> nAB = 1 * 6 = 6 < 8,
    // total_cart = 1 * 6 * 15 * 15 * 78 = 105,300 > 32,768 triggers ab_step std::clamp path.
    const Shell s_sh{{0.9}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
    const Shell d_sh{{1.1}, {{2, false, {1.0}}}, {{0.3, -0.2, 0.5}}};
    const Shell g_sh{{0.8}, {{4, false, {1.0}}}, {{-0.4, 0.6, 0.1}}};
    const Shell g_sh2{{1.0}, {{4, false, {1.0}}}, {{0.2, 0.4, -0.7}}};
    Engine e_d2(Operator::coulomb, 1, 4, 2, 0.0);
    e_d2.compute(s_sh, d_sh, g_sh, g_sh2);
    bool all_finite = (e_d2.results()[0] != nullptr);
    for (std::size_t s = 0; s < e_d2.nshellsets() && all_finite; ++s) {
        all_finite = e_d2.results()[s] != nullptr && std::isfinite(e_d2.results()[s][0]);
    }
    expect(all_finite, "Direct Rys deriv2 (s,d|g,g) with nAB=6 < 8 completes cleanly");
}

void test_header_compat_and_moved_from_pimpl()
{
    std::printf("== #14 Header bounds, moved-from PIMPLs, SIMD Yukawa, fail-fast setters ([M-01]..[M-06], [L-01]) ==\n");
    using namespace libaoint;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // [M-01]: Empty / zero-extent Tensor, SolidHarmonicsCoefficients, CGShellInfo, Molden/SHG macros
    Tensor<double> empty_t;
    Tensor<double> zero_ext_t(3, 0);
    expect(throws<std::out_of_range>([&] { (void)empty_t(); }) &&
               throws<std::out_of_range>([&] { (void)zero_ext_t(1, 0); }),
           "Tensor::operator() rejects indexing empty and zero-extent tensors");

    solidharmonics::SolidHarmonicsCoefficients<double> default_shg;
    expect(solidharmonics::SolidHarmonicsCoefficients<double>::coeff(-1, 0, 0, 0, 0) == 0.0 &&
               throws<std::out_of_range>([] {
                   (void)solidharmonics::SolidHarmonicsCoefficients<double>::coeff(
                       50000, 0, 50000, 50000, 0);
               }) &&
               throws<std::out_of_range>([&] { (void)default_shg.nnz(0); }),
           "SolidHarmonicsCoefficients rejects l > 8 / uninitialized row queries without overflow");

    int molden_h_count = 0;
    bool molden_h_ok = true;
    int lx = 0, ly = 0, lz = 0;
    FOR_CART_MOLDEN(lx, ly, lz, 5)
        molden_h_ok = molden_h_ok && (libint2::INT_CARTINDEX_MOLDEN(5, lx, ly) == molden_h_count);
        ++molden_h_count;
    END_FOR_CART_MOLDEN
    int neg_shg_iters = 0;
    int m_val = 0;
    FOR_SOLIDHARM_GAUSSIAN(-2, m_val)
        (void)m_val;
        ++neg_shg_iters;
    END_FOR_SOLIDHARM
    expect(molden_h_ok && molden_h_count == 21 && neg_shg_iters == 0 &&
               throws<std::out_of_range>([] {
                   (void)libint2::CGShellInfo<libint2::CGShellOrderingData<
                       libint2::CGShellOrdering_Standard, 6>>::cartindex(2, 5, 0);
               }),
           "CGShellInfo, Molden h-shell ordering, and negative-l SHG macro guard");

    // [M-02]: Moved-from PIMPL classes remain valid and copyable
    const Shell s0{{1.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}};
    BasisContext ctx_a(std::vector<Shell>{s0});
    SchwarzBounds sb_a(ctx_a, Operator::coulomb, 2);
    Deriv1Screener d1s_a(sb_a, 1e-10);
    Deriv2Screener d2s_a(sb_a, 1e-10);
    Deriv1ScreenerScratch d1w_a;
    Deriv2ScreenerScratch d2w_a;
    Workspace ws_a;
    Evaluator ev_a(ctx_a, Operator::overlap);

    BasisContext ctx_b(std::move(ctx_a));
    SchwarzBounds sb_b(std::move(sb_a));
    Deriv1Screener d1s_b(std::move(d1s_a));
    Deriv2Screener d2s_b(std::move(d2s_a));
    Deriv1ScreenerScratch d1w_b(std::move(d1w_a));
    Deriv2ScreenerScratch d2w_b(std::move(d2w_a));
    Workspace ws_b(std::move(ws_a));
    Evaluator ev_b(std::move(ev_a));
    (void)ctx_b;
    (void)sb_b;
    (void)d1s_b;
    (void)d2s_b;

    Workspace ws_copy_from_moved(ws_a);
    Deriv1ScreenerScratch d1w_copy(d1w_a);
    Deriv2ScreenerScratch d2w_copy(d2w_a);
    expect(ctx_a.nshells() == 0 && sb_a.nshells() == 0 &&
               d1s_a.num_bra_pairs() == 0 && d2s_a.num_bra_pairs() == 0 &&
               ev_a.oper() == Operator::invalid &&
               throws<std::logic_error>([&] { (void)ev_a.nshellsets(); }),
           "Moved-from BasisContext, SchwarzBounds, Screeners, Scratch, Workspace, Evaluator are null-safe");

    // [M-03]: GridPotentialEngine attenuation overflow, null grids guard, & const compute overflow
    GridPotentialEngine gpe(1, 1);  // deriv_order = 1 -> nderiv_sets() = 9
    const GridPotentialEngine& cgpe = gpe;
    const std::array<double, 3> one_grid{{0.0, 0.0, 0.0}};
    double g_dummy = 0.0;
    expect(throws<std::invalid_argument>([&] { gpe.set_attenuation(1.0e308, 1.0e308, inf); }) &&
               throws<std::invalid_argument>([&] { cgpe.compute(s0, s0, nullptr, 1, &g_dummy); }) &&
               throws<std::overflow_error>([&] {
                   cgpe.compute(s0, s0, &one_grid,
                                std::numeric_limits<std::size_t>::max() / 4, &g_dummy);
               }),
           "GridPotentialEngine rejects overflowing attenuation fold, null grids, and const compute size overflow");

    // [M-04]: Multi-primitive (SIMD 4-lane) Yukawa/Slater U == 0 and U == +Inf consistency
    const Shell s_multi{{0.5, 1.2, 2.5}, {{0, false, {0.3, 0.5, 0.2}}}, {{0.0, 0.0, 0.0}}};
    const Shell s_multi2{{0.6, 1.1, 2.0}, {{0, false, {0.4, 0.4, 0.2}}}, {{0.0, 0.0, 0.8}}};
    Engine e_ovlp_ref(Operator::overlap, 3, 0, 0, 0.0);
    Engine e_coul_ref(Operator::coulomb, 3, 0, 0, 0.0);
    Engine e_yuk_tiny(Operator::stg_x_coulomb, 3, 0, 0, 0.0, 1.0e-200);
    Engine e_stg_tiny(Operator::stg, 3, 0, 0, 0.0, 1.0e-200);
    Engine e_yuk_huge(Operator::stg_x_coulomb, 3, 0, 0, 0.0, 1.0e200);
    Engine e_stg_huge(Operator::stg, 3, 0, 0, 0.0, 1.0e200);
    e_ovlp_ref.compute(s_multi, s_multi2);
    e_coul_ref.compute(s_multi, s_multi2, s_multi, s_multi2);
    e_yuk_tiny.compute(s_multi, s_multi2, s_multi, s_multi2);
    e_stg_tiny.compute(s_multi, s_multi2, s_multi, s_multi2);
    e_yuk_huge.compute(s_multi, s_multi2, s_multi, s_multi2);
    e_stg_huge.compute(s_multi, s_multi2, s_multi, s_multi2);
    const double s12 = e_ovlp_ref.results()[0][0];
    const double v_coul = e_coul_ref.results()[0][0];
    const double v_yt = e_yuk_tiny.results()[0][0];
    const double v_st = e_stg_tiny.results()[0][0];
    const double v_yh = e_yuk_huge.results()[0][0];
    const double v_sh = e_stg_huge.results()[0][0];
    expect(std::isfinite(v_yt) && std::abs(v_yt - v_coul) < 1e-13 &&
               std::isfinite(v_st) && std::abs(v_st - s12 * s12) < 1e-13 &&
               v_yh == 0.0 && v_sh == 0.0,
           "Multi-primitive SIMD Yukawa/Slater handles U->0 and U->+Inf without NaN");

    // [M-06] & [L-01]: Strong exception safety, fail-fast Evaluator setters, directory g94, xyz sanitization
    Engine::point_charges_type one_charge{{1.0, {{0.0, 0.0, 0.5}}}};
    Engine::point_charges_type huge_charges(30893, {1.0, {{0.0, 0.0, 0.0}}});
    Engine e_nuc2(Operator::nuclear, 1, 0, 2, 0.0, one_charge);
    expect(throws<std::overflow_error>([&] { e_nuc2.set_params(huge_charges); }) &&
               e_nuc2.nshellsets() == 45u,
           "Engine::set_params preserves previous charges when shell-set count overflows");

    Evaluator ev_erf(ctx_b, Operator::erf_coulomb, 0, 0.0, 0.5);
    expect(throws<Engine::bad_params>([&] { ev_erf.set_params(ContractedGaussianGeminal{}); }) &&
               throws<std::invalid_argument>([&] { ev_erf.set_params(nan); }) &&
               throws<std::invalid_argument>([&] { ev_erf.prescale_by(nan); }) &&
               ev_erf.prescaled_by() == 1.0,
           "Evaluator::set_params and prescale_by fail fast with strong exception safety");

    expect(throws<std::invalid_argument>([&] {
               BasisContext bad_ctx(std::vector<Shell>{s0}, std::vector<int>{});
               (void)bad_ctx;
           }),
           "BasisContext rejects shell_to_atom size mismatch");

    TempDirGuard tmp("libaoint_test_security_dir");
    expect(throws<std::ios_base::failure>([&] {
               (void)BasisSet::read_g94_basis_library(tmp.dir.string(), false, true);
           }) &&
               BasisSet::read_g94_basis_library(tmp.dir.string(), false, false).size() == 119,
           "BasisSet::read_g94_basis_library rejects directory path cleanly");

    std::istringstream bad_xyz("1\ncomment\nSECRET_XYZ_TOKEN 0.0 0.0 0.0\n");
    bool xyz_sanitized = false;
    try {
        (void)read_dotxyz(bad_xyz);
    } catch (const std::logic_error& ex) {
        xyz_sanitized = std::string(ex.what()).find("SECRET_XYZ_TOKEN") == std::string::npos;
    }
    expect(xyz_sanitized &&
               throws<std::invalid_argument>([] {
                   (void)gaussian_nuclear_exponent_from_rms_radius(
                       std::numeric_limits<double>::infinity());
               }) &&
               throws<std::invalid_argument>([] {
                   (void)gaussian_nuclear_exponent_from_rms_radius(1.0e200);
               }),
           "read_dotxyz sanitizes unknown symbol and gaussian_nuclear_exponent_from_rms_radius rejects Inf/underflow");
}

void test_batch_audit_remediations()
{
    std::printf("== #13 Full-audit remediations (H-01..H-05, M-01..M-05, L-01..L-04) ==\n");
    using namespace libaoint;

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // [H-01]: Interleaved TwoBodyCore scratch usage (4-lane phmd4 fallback <-> scalar nmax > 37)
    {
        Shell s_i4({0.4, 0.8, 1.5, 2.5}, {{6, true, {0.25, 0.25, 0.25, 0.25}}}, {{0.0, 0.0, 0.0}});
        Shell s_i1({0.7}, {{6, true, {1.0}}}, {{0.1, -0.2, 0.6}});
        Shell s_s4({0.3, 0.6, 1.2, 2.4}, {{0, false, {0.25, 0.25, 0.25, 0.25}}}, {{0.0, 0.0, 0.0}});
        ContractedGaussianGeminal gem_40{{0.5, 1.0}};
        // Note: L_tot up to 6+6+6+6+2 = 26 exercises nmax >= 24 fallback in phmd4;
        // high-AM Yukawa + geminal exercises TwoBodyCoreScratch across both vector members.
        Engine e_yuk_d0(Operator::stg_x_coulomb, 4, 6, 0, 0.0, 1.1);
        Engine e_cgtg_d2(Operator::cgtg_x_coulomb, 4, 4, 2, 0.0, gem_40);
        Shell s_g4({0.4, 0.8, 1.5, 2.5}, {{4, true, {0.25, 0.25, 0.25, 0.25}}}, {{0.0, 0.2, 0.0}});
        e_yuk_d0.compute(s_s4, s_s4, s_s4, s_s4);
        const double v_first = e_yuk_d0.results()[0][0];
        e_yuk_d0.compute(s_i4, s_i1, s_i4, s_i1);
        e_cgtg_d2.compute(s_g4, s_g4, s_g4, s_g4);
        e_yuk_d0.compute(s_s4, s_s4, s_s4, s_s4);
        const double v_second = e_yuk_d0.results()[0][0];
        expect(std::isfinite(v_first) && v_first == v_second &&
                   std::isfinite(e_cgtg_d2.results()[0][0]),
               "[H-01] Interleaved TwoBodyCore scratch paths preserve state without type confusion");
    }

    // [H-02]: ThreeCenterOverlapEngine dynamic SoA spill (>64 prims) & exponent-sum overflow rejection
    {
        svector<double> exps70(70, 0.75);
        svector<double> coefs70(70, 1.0 / 70.0);
        for (std::size_t k = 0; k < 70; ++k) exps70[k] = 0.25 + 0.05 * static_cast<double>(k);
        Shell sh70_a(exps70, {{1, false, coefs70}}, {{0.0, 0.0, 0.0}});
        Shell sh70_b(exps70, {{1, false, coefs70}}, {{0.2, -0.1, 0.3}});
        Shell sh70_c(exps70, {{1, false, coefs70}}, {{-0.1, 0.4, 0.2}});
        ThreeCenterOverlapEngine ov3(1, 1);
        const auto& r70 = ov3.compute(sh70_a, sh70_b, sh70_c);
        bool all_fin = (r70.size() == 9 && r70[0] != nullptr);
        for (int s = 0; all_fin && s < 9; ++s) {
            for (int idx = 0; all_fin && idx < 27; ++idx) {
                all_fin = std::isfinite(r70[static_cast<std::size_t>(s)][idx]);
            }
        }
        // Translational invariance across all 27 p-p-p components verifies all 13 SoA columns
        for (int ax = 0; all_fin && ax < 3; ++ax) {
            for (int idx = 0; all_fin && idx < 27; ++idx) {
                const double ti = r70[static_cast<std::size_t>(ax)][idx] +
                                  r70[static_cast<std::size_t>(3 + ax)][idx] +
                                  r70[static_cast<std::size_t>(6 + ax)][idx];
                if (std::abs(ti) > 1e-13) all_fin = false;
            }
        }
        // Second call with smaller spill (5^3 = 125 > 64) reuses existing scratch capacity safely
        svector<double> exps5{0.4, 0.7, 1.1, 1.8, 2.9};
        svector<double> coefs5{0.2, 0.2, 0.2, 0.2, 0.2};
        Shell sh5_a(exps5, {{1, false, coefs5}}, {{0.0, 0.0, 0.0}});
        Shell sh5_b(exps5, {{1, false, coefs5}}, {{0.2, -0.1, 0.3}});
        Shell sh5_c(exps5, {{1, false, coefs5}}, {{-0.1, 0.4, 0.2}});
        const auto& r5 = ov3.compute(sh5_a, sh5_b, sh5_c);
        for (int ax = 0; all_fin && ax < 3; ++ax) {
            for (int idx = 0; all_fin && idx < 27; ++idx) {
                const double ti = r5[static_cast<std::size_t>(ax)][idx] +
                                  r5[static_cast<std::size_t>(3 + ax)][idx] +
                                  r5[static_cast<std::size_t>(6 + ax)][idx];
                if (std::abs(ti) > 1e-13) all_fin = false;
            }
        }

        Shell huge_s({1.0e308}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}, false);
        Shell huge_s_sep({1.0e308}, {{0, false, {1.0}}}, {{0.0, 0.0, 1.0}}, false);
        Shell normal_s({1.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.5}});
        expect(all_fin &&
                   throws<std::invalid_argument>([&] { (void)ov3.compute(huge_s, huge_s, normal_s); }) &&
                   throws<std::invalid_argument>([&] { (void)ov3.compute(huge_s, huge_s_sep, huge_s); }),
               "[H-02] ThreeCenterOverlapEngine dynamic SoA growth works and overflowing exponent sum throws");
    }

    // [H-03]: BasisContext rejects atom index >= INT_MAX / 3
    {
        Shell s0({1.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}});
        const int bad_atom = std::numeric_limits<int>::max() / 3;
        expect(throws<std::overflow_error>([&] {
                   BasisContext ctx(std::vector<Shell>{s0}, std::vector<int>{bad_atom});
                   (void)ctx;
               }) &&
                   throws<std::overflow_error>([&] {
                       BasisContext ctx(std::vector<Shell>{s0},
                                        std::vector<long>{static_cast<long>(bad_atom)});
                       (void)ctx;
                   }),
               "[H-03] BasisContext rejects sparse atom index >= INT_MAX / 3");
    }

    // [H-04] & [M-01]: No std::terminate() across general MD, (ss|ss) deriv1/2, 2c/3c DF, and Rys sort
    {
        Shell huge_s({1.0e308}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}}, false);
        Shell huge_s2({1.0e308}, {{0, false, {1.0}}}, {{0.0, 0.0, 1.0}}, false);
        Shell huge_g2({1.0e308, 0.9e308}, {{4, false, {1.0, 1.0}}}, {{0.0, 0.0, 0.0}}, false);

        Engine e_yuk_g(Operator::stg_x_coulomb, 2, 4, 0, 1e-12, 1.0);
        Engine e_yuk_d1(Operator::stg_x_coulomb, 2, 4, 1, 1e-12, 1.0);
        Engine e_yuk_d2(Operator::stg_x_coulomb, 2, 4, 2, 1e-12, 1.0);
        Engine e_yuk_3c(Operator::stg_x_coulomb, 2, 0, 0, 0.0, 1.0, BraKet::xs_xx);
        Engine e_yuk_2c(Operator::stg_x_coulomb, 2, 0, 0, 0.0, 1.0, BraKet::xs_xs);
        Engine e_rys_d1(Operator::coulomb, 2, 4, 1, 1e-12);

        expect(throws<std::invalid_argument>([&] {
                   e_yuk_g.compute(huge_g2, huge_s, huge_g2, huge_s);
               }) &&
                   throws<std::invalid_argument>([&] {
                       e_yuk_d1.compute(huge_s, huge_s, huge_s, huge_s);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       e_yuk_d2.compute(huge_s, huge_s, huge_s, huge_s);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       e_yuk_3c.compute(huge_s, huge_s, huge_s);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       e_yuk_2c.compute(huge_s, huge_s);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       e_rys_d1.compute(huge_g2, huge_g2, huge_s, huge_s);
                   }),
               "[H-04/M-01] Overflowing exponents unwind cleanly via invalid_argument across MD, ss-deriv, DF, and Rys");
    }

    // [H-05]: max_shell_nprim = 16384 enforced across Shell, .g94, from_flat, and mutated Shell
    {
        const std::size_t over_np = max_shell_nprim + 1u;
        svector<double> big_a(over_np, 1.0);
        svector<double> big_c(over_np, 1.0);
        Shell valid_s({1.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}});
        Shell mut_big = valid_s;
        mut_big.alpha.assign(over_np, 1.0);
        mut_big.contr[0].coeff.assign(over_np, 1.0);

        const int am_flat = 0, pure_flat = 0;
        const double orig_flat[3] = {0.0, 0.0, 0.0};
        std::istringstream over_g94(
            "****\nH 0\nS " + std::to_string(over_np) + " 1.00\n****\n");

        Engine e1_ov(Operator::overlap, 1, 0);
        Engine e2_co(Operator::coulomb, 1, 0);
        expect(throws<std::invalid_argument>([&] {
                   Shell sh(big_a, {{0, false, big_c}}, {{0.0, 0.0, 0.0}}, true);
                   (void)sh;
               }) &&
                   throws<std::invalid_argument>([&] {
                       Shell sh(big_a, {{0, false, big_c}}, {{0.0, 0.0, 0.0}}, false);
                       (void)sh;
                   }) &&
                   throws<std::logic_error>([&] {
                       (void)BasisSet::read_g94_basis_stream(over_g94);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       (void)BasisContext::from_flat(
                           1, &am_flat, &pure_flat, &over_np,
                           big_a.data(), big_c.data(), orig_flat, true, true, nullptr);
                   }) &&
                   throws<std::invalid_argument>([&] { e1_ov.compute(mut_big, valid_s); }) &&
                   throws<std::invalid_argument>([&] {
                       e2_co.compute(mut_big, valid_s, valid_s, valid_s);
                   }),
               "[H-05] max_shell_nprim cap enforced across Shell, g94 parser, BasisContext::from_flat, and Engine");
    }

    // [M-02]: ThreeCenterOverlapEngine & GridPotentialEngine reject l > max_l before allocating storage
    {
        Shell s_l32({1.0}, {{32, false, {1.0}}}, {{0.0, 0.0, 0.0}});
        const std::array<double, 3> pt{{0.0, 0.0, 0.0}};
        ThreeCenterOverlapEngine ov3_lim(1, 2);
        GridPotentialEngine gpe_lim(1, 2);
        expect(throws<lmax_exceeded>([&] { (void)ov3_lim.compute(s_l32, s_l32, s_l32); }) &&
                   throws<lmax_exceeded>([&] { (void)gpe_lim.compute(s_l32, s_l32, &pt, 1000); }),
               "[M-02] ThreeCenterOverlapEngine and GridPotentialEngine validate shells/lmax before buffer resize");
    }

    // [M-03], [M-04], [M-05]: Schwarz deriv/atom validation, NaN cutoffs/norms, buffer aliasing & in-place SHG
    {
        Shell sh_a({1.1}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}});
        Shell sh_b({0.9}, {{1, false, {1.0}}}, {{0.0, 0.0, 1.4}});
        BasisContext ctx_01(std::vector<Shell>{sh_a, sh_b}, std::vector<int>{0, 1});
        BasisContext ctx_10(std::vector<Shell>{sh_a, sh_b}, std::vector<int>{1, 0});
        SchwarzBounds sb_d0(ctx_01, Operator::coulomb, 0);
        SchwarzBounds sb_d1(ctx_01, Operator::coulomb, 1);
        SchwarzBounds sb_d1_10(ctx_10, Operator::coulomb, 1);
        SchwarzBounds sb_df_d0(ctx_01, ctx_01, Operator::coulomb, 0);

        Evaluator ev_d0(ctx_01, Operator::coulomb, 0);
        Evaluator ev_d1(ctx_01, Operator::coulomb, 1);
        Evaluator ev_d2(ctx_01, Operator::coulomb, 2);
        Evaluator ev_3c_d1(ctx_01, ctx_01, Operator::coulomb, 1, 0.0,
                           default_parameters{}, BraKet::xs_xx);
        Evaluator ev_mis_d1(ctx_01, ctx_10, Operator::coulomb, 1);
        Workspace ws;

        expect(throws<std::invalid_argument>([&] { ev_d1.set_schwarz_bounds(&sb_d0); }) &&
                   throws<std::invalid_argument>([&] { ev_d2.set_schwarz_bounds(&sb_d1); }) &&
                   throws<std::invalid_argument>([&] { ev_3c_d1.set_schwarz_bounds(&sb_df_d0); }) &&
                   throws<std::invalid_argument>([&] { ev_d1.set_schwarz_bounds(&sb_d1_10); }) &&
                   throws<std::invalid_argument>([&] {
                       (void)ev_d0.plan_deriv1_atoms(0, 1, 0, 1, 0x7u, &sb_d0, 1e-8, 1.0);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       (void)ev_d1.plan_deriv2_atoms(0, 1, 0, 1, &sb_d1, 1e-8, 1.0);
                   }),
               "[M-03] Evaluator rejects SchwarzBounds with insufficient derivative order or mismatched shell2atom");

        std::vector<double> D(16, 0.1), J(16, 0.0), K(16, 0.0), grad(6, 0.0), hess(36, 0.0);
        expect(throws<std::logic_error>([&] {
                   contract_2body_deriv1(ev_mis_d1, D.data(), grad.data(), ws);
               }),
               "[M-03] contract_2body_deriv1 rejects mismatched bra/ket shell2atom");

        // [M-04]: NaN / -Inf cutoffs & non-finite D / ShellBlockNorms & huge prescale d2 & param==0 kernels
        double qbuf[81]{};
        expect(throws<std::invalid_argument>([&] {
                   contract_fock(ev_d0, D.data(), J.data(), K.data(), ws, nan);
               }) &&
                   throws<std::invalid_argument>([&] {
                       contract_fock(ev_d0, D.data(), J.data(), K.data(), ws, -inf);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       contract_2body_deriv1(ev_d1, D.data(), grad.data(), ws, 1.0, 0.5, nan);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       contract_2body_deriv2(ev_d2, D.data(), hess.data(), ws, 1.0, 0.5, nan);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       (void)ev_d0.compute2(0, 0, 0, 0, qbuf, ws, nan);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       (void)sb_d0.significant_pairs_d0(nan);
                   }),
               "[M-04] Contraction drivers, Evaluator, and SchwarzBounds reject NaN/-Inf cutoffs");

        std::vector<double> D_nan = D;
        D_nan[0] = nan;
        std::vector<double> D_huge(16, 1.0e308);
        ShellBlockNorms bad_dn = compute_shell_block_norms(ctx_01, D.data());
        bad_dn.pair_l1[0] = nan;
        expect(throws<std::invalid_argument>([&] {
                   (void)compute_shell_block_norms(ctx_01, D_nan.data());
               }) &&
                   throws<std::overflow_error>([&] {
                       (void)compute_shell_block_norms(ctx_01, D_huge.data());
                   }) &&
                   throws<std::invalid_argument>([&] {
                       contract_fock(ev_d0, D.data(), J.data(), K.data(), ws, 1e-10, &bad_dn);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       Deriv1Screener scr(sb_d1, 1e-10, bad_dn);
                       (void)scr;
                   }),
               "[M-04] compute_shell_block_norms and screeners reject non-finite/overflowing D and ShellBlockNorms");

        SchwarzBounds sb_d2(ctx_01, Operator::coulomb, 2);
        Evaluator ev_d2_huge(ctx_01, Operator::coulomb, 2);
        ev_d2_huge.set_schwarz_bounds(&sb_d2);
        ev_d2_huge.prescale_by(1.0e308);
        std::vector<double> D_tiny(16, 1.0e-300);
        contract_2body_deriv2(ev_d2_huge, D_tiny.data(), hess.data(), ws, 1.0, 0.5, 1e-10);
        expect(std::isfinite(hess[0]),
               "[M-04] contract_2body_deriv2 handles 16*abs(prescale) overflow without crashing");

        ContractedGaussianGeminal zero_exp_gem{{0.0, 1.0}};
        Engine e_cgtg0(Operator::cgtg, 1, 1, 0, 0.0, zero_exp_gem);
        Engine e_cgtgc0(Operator::cgtg_x_coulomb, 1, 1, 0, 0.0, zero_exp_gem);
        Engine e_erftiny(Operator::erf_coulomb, 1, 1, 0, 0.0, 1.0e-200);
        GaussianCharges subnorm_chg{{1.0, {{0.0, 0.0, 0.2}}, 1.0e-315}};
        Engine e_gnuc(Operator::nuclear, 1, 1, 0, 0.0, subnorm_chg);
        e_cgtg0.compute(sh_b, sh_a, sh_b, sh_a);
        e_cgtgc0.compute(sh_b, sh_a, sh_b, sh_a);
        e_erftiny.compute(sh_b, sh_a, sh_b, sh_a);
        e_gnuc.compute(sh_a, sh_b);
        expect(std::isfinite(e_cgtg0.results()[0][0]) &&
                   std::isfinite(e_cgtgc0.results()[0][0]) &&
                   e_erftiny.results()[0][0] == 0.0 &&
                   std::isfinite(e_gnuc.results()[0][0]),
               "[M-04] Geminal gamma=0, erf omega^2 underflow, and subnormal nuclear zeta avoid 0*Inf NaN");

        // [M-05]: Caller buffer aliasing in contractions, derivative evaluators, and in-place solidharmonics
        const double d0_orig = D[0];
        expect(throws<std::invalid_argument>([&] {
                   contract_fock(ev_d0, D.data(), D.data(), K.data(), ws);
               }) &&
                   D[0] == d0_orig &&
                   throws<std::invalid_argument>([&] {
                       contract_fock(ev_d0, D.data(), J.data(), J.data(), ws);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       contract_fock(ev_d0, D.data(), D.data() + 1, nullptr, ws);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       contract_2body_deriv1(ev_d1, D.data(), D.data(), ws);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       contract_2body_deriv2(ev_d2, D.data(), D.data(), ws);
                   }),
               "[M-05] Contraction drivers reject overlapping D/J/K/grad/hess buffers without clobbering D");

        std::array<double, 16> shared_blk{};
        std::array<double*, 12> alias_d1_masked{};
        alias_d1_masked[0] = shared_blk.data();
        alias_d1_masked[3] = shared_blk.data();
        const QuartetAtomPlan pl1 = ev_d1.plan_deriv1_atoms(0, 1, 0, 1);
        const int act_g1 = (pl1.skipped_group == 0) ? 1 : 0;
        std::array<double*, 12> alias_d1_atoms{};
        alias_d1_atoms[static_cast<std::size_t>(3 * act_g1 + 0)] = shared_blk.data();
        alias_d1_atoms[static_cast<std::size_t>(3 * act_g1 + 1)] = shared_blk.data();

        std::array<double*, 144> alias_d2_masked{};
        alias_d2_masked[0] = shared_blk.data();
        alias_d2_masked[1] = shared_blk.data();
        const QuartetAtomHessianPlan pl2 = ev_d2.plan_deriv2_atoms(0, 1, 0, 1);
        const int act_c2 = 3 * ((pl2.skipped_group == 0) ? 1 : 0);
        std::array<double*, 144> alias_d2_atoms{};
        alias_d2_atoms[static_cast<std::size_t>(act_c2 * 12 + act_c2)] = shared_blk.data();
        alias_d2_atoms[static_cast<std::size_t>(act_c2 * 12 + act_c2 + 1)] = shared_blk.data();

        expect(throws<std::invalid_argument>([&] {
                   (void)ev_d1.compute_deriv1_masked(0, 1, 0, 1, 0x3u, alias_d1_masked, ws);
               }) &&
                   throws<std::invalid_argument>([&] {
                       (void)ev_d1.compute_deriv1_atoms(0, 1, 0, 1, pl1, alias_d1_atoms.data(), ws);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       (void)ev_d2.compute_deriv2_masked(0, 1, 0, 1, 0x3u, alias_d2_masked, ws);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       (void)ev_d2.compute_deriv2_atoms(0, 1, 0, 1, pl2, alias_d2_atoms, ws);
                   }),
               "[M-05] Evaluator masked and atom-grouped derivative methods reject aliased output buffers");

        // In-place & partially overlapping solidharmonics transforms
        std::vector<double> cart_in(2 * 6 * 3);
        for (std::size_t idx = 0; idx < cart_in.size(); ++idx) {
            cart_in[idx] = 0.1 * static_cast<double>(idx + 1);
        }
        std::vector<double> shg_ref(2 * 5 * 3, 0.0);
        solidharmonics::transform_inner(2, 2, 3, cart_in.data(), shg_ref.data());

        std::vector<double> shg_inplace = cart_in;
        solidharmonics::transform_inner(2, 2, 3, shg_inplace.data(), shg_inplace.data());

        std::vector<double> shg_shift(cart_in.size() + 4, 0.0);
        std::copy(cart_in.begin(), cart_in.end(), shg_shift.begin());
        solidharmonics::transform_inner(2, 2, 3, shg_shift.data(), shg_shift.data() + 1);

        bool shg_ok = true;
        for (std::size_t idx = 0; idx < shg_ref.size(); ++idx) {
            if (std::abs(shg_inplace[idx] - shg_ref[idx]) > 1e-15 ||
                std::abs(shg_shift[idx + 1] - shg_ref[idx]) > 1e-15) {
                shg_ok = false;
            }
        }
        expect(shg_ok &&
                   throws<std::invalid_argument>([] {
                       double tmp = 0.0;
                       solidharmonics::transform_first<double>(2, 1, nullptr, &tmp);
                   }),
               "[M-05] solidharmonics supports exact in-place and partially overlapping buffers and rejects nullptr");
    }

    // [L-01]..[L-04]: FIFO rejection, data_path sanitization, 0-prim shells, enum/compat/math/verbose guards
    {
        TempDirGuard tmp("libaoint_test_security_fifo");
#if !defined(_WIN32)
        const auto fifo_path = tmp.dir / "hang.g94";
        if (::mkfifo(fifo_path.c_str(), 0600) == 0) {
            expect(throws<std::ios_base::failure>([&] {
                       (void)BasisSet::read_g94_basis_library(fifo_path.string(), false, true);
                   }) &&
                       BasisSet::read_g94_basis_library(fifo_path.string(), false, false).size() == 119,
                   "[L-01] read_g94_basis_library rejects FIFO special file without blocking");
        }
#endif
        {
            EnvGuard g1("LIBAOINT_DATA_PATH");
            EnvGuard g2("LIBINT_DATA_PATH");
            const std::string secret_dir = (tmp.dir / "SECRET_BASIS_DIR_TOKEN_42").string();
            set_env("LIBAOINT_DATA_PATH", secret_dir);
            set_env("LIBINT_DATA_PATH", "");
            bool dp_sanitized = false;
            try {
                (void)BasisSet::data_path();
            } catch (const std::system_error& ex) {
                dp_sanitized =
                    std::string(ex.what()).find("SECRET_BASIS_DIR_TOKEN_42") == std::string::npos;
            }
            expect(dp_sanitized, "[L-01] BasisSet::data_path error message does not echo raw filesystem path");
        }

        Shell valid_s({1.0}, {{0, false, {1.0}}}, {{0.0, 0.0, 0.0}});
        Shell empty_prim = valid_s;
        empty_prim.alpha.clear();
        empty_prim.contr[0].coeff.clear();
        empty_prim.max_ln_coeff.clear();

        Engine e1_ov(Operator::overlap, 1, 0);
        Engine e2_co(Operator::coulomb, 1, 0);
        GridPotentialEngine gpe(1, 0);
        ThreeCenterOverlapEngine ov3(1, 0);
        const std::array<double, 3> pt{{0.0, 0.0, 0.0}};
        double out1 = 0.0;
        expect(throws<std::invalid_argument>([&] { e1_ov.compute(empty_prim, valid_s); }) &&
                   throws<std::invalid_argument>([&] {
                       e2_co.compute(empty_prim, valid_s, valid_s, valid_s);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       gpe.compute(empty_prim, valid_s, &pt, 1, &out1);
                   }) &&
                   throws<std::invalid_argument>([&] {
                       ov3.compute(empty_prim, valid_s, valid_s, &out1);
                   }),
               "[L-02] Zero-primitive non-unit shells are rejected consistently across all engines");

        Shell bad_cn = valid_s;
        bad_cn.contr[0].l = -1;
        Shell zero_cn = valid_s;
        zero_cn.alpha[0] = 0.0;
        const auto bad_norm = static_cast<CartesianShellNormalization>(99);
        const auto bad_scr = static_cast<ScreeningMethod>(0x9999);
        BasisContext ctx1(std::vector<Shell>{valid_s});
        Evaluator ev1(ctx1, Operator::coulomb, 0);
        expect(throws<std::invalid_argument>([&] { (void)bad_cn.coeff_normalized(0, 0); }) &&
                   throws<std::invalid_argument>([&] { (void)zero_cn.coeff_normalized(0, 0); }) &&
                   throws<std::invalid_argument>([&] { gpe.prescale_by(nan); }) &&
                   throws<std::invalid_argument>([&] { ov3.prescale_by(inf); }) &&
                   throws<std::invalid_argument>([&] { e1_ov.set(bad_norm); }) &&
                   throws<std::invalid_argument>([&] { gpe.set(bad_norm); }) &&
                   throws<std::invalid_argument>([&] { ov3.set(bad_norm); }) &&
                   throws<std::invalid_argument>([&] { e2_co.set(bad_scr); }) &&
                   throws<std::invalid_argument>([&] { ev1.set(bad_scr); }) &&
                   throws<std::invalid_argument>([&] { default_screening_method(bad_scr); }) &&
                   throws<std::invalid_argument>([&] {
                       ShellPair sp(valid_s, valid_s, nan);
                       (void)sp;
                   }),
               "[L-02] coeff_normalized, extension prescale_by, enum setters, and ShellPair validate inputs");

        int ci = 0, cj = 0, ck = 0;
        using MoldenInfo = libint2::CGShellInfo<
            libint2::CGShellOrderingData<libint2::CGShellOrdering_MOLDEN, 4>>;
        const float bc40_20 = libint2::math::bc_real<float>(40, 20);
        expect(libint2::INT_NCART(-3) == 0 &&
                   throws<std::out_of_range>([&] {
                       MoldenInfo::cartindex_to_ijk((std::uint64_t(1) << 32) + 1u, 0, ci, cj, ck);
                   }) &&
                   throws<std::out_of_range>([] { (void)libint2::math::fac_int(-1); }) &&
                   throws<std::out_of_range>([] { (void)libint2::math::bc_int(5, -1); }) &&
                   std::isfinite(bc40_20) && bc40_20 > 1.0e11f &&
                   throws<std::overflow_error>([] {
                       (void)num_geometrical_derivatives(
                           std::numeric_limits<std::size_t>::max(), 2);
                   }),
               "[L-04] Compat INT_NCART, CGShellInfo 64-bit bounds, libint2::math, and num_geometrical_derivatives guards");
    }
}

void test_audit_2026_remediations()
{
    using namespace libaoint;
    std::printf("test_audit_2026_remediations\n");

    const Shell s0({1.5, 0.4}, {{0, false, {0.6, 0.5}}}, {{0.0, 0.0, 0.0}});
    const Shell s1({1.1, 0.3}, {{1, false, {0.7, 0.4}}}, {{0.5, -0.4, 0.3}});

    // [M-1] Moved-from Engine (and copies of moved-from Engine) throw instead of null-dereferencing baked_
    {
        Engine e1(Operator::overlap, 4, 2);
        Engine e1_dst(std::move(e1));
        Engine e1_copy(e1);

        Engine e2(Operator::coulomb, 4, 2);
        Engine e2_dst(std::move(e2));
        Engine e2_copy(e2);

        Engine e3(Operator::overlap, 4, 2);
        Engine e4(Operator::kinetic, 4, 2);
        e4 = std::move(e3);

        const auto& r1 = e1_dst.compute(s0, s1);
        const auto& r2 = e2_dst.compute(s0, s1, s0, s1);
        const auto& r4 = e4.compute(s0, s1);
        const bool dst_ok =
            (!r1.empty() && r1[0] != nullptr && std::isfinite(r1[0][0])) &&
            (!r2.empty() && r2[0] != nullptr && std::isfinite(r2[0][0])) &&
            (!r4.empty() && r4[0] != nullptr && std::isfinite(r4[0][0]));

        const bool moved_throws =
            throws<Engine::using_default_initialized>([&] { (void)e1.compute(s0, s1); }) &&
            throws<Engine::using_default_initialized>([&] { (void)e1.compute1(s0, s1); }) &&
            throws<Engine::using_default_initialized>([&] { (void)e1_copy.compute(s0, s1); }) &&
            throws<Engine::using_default_initialized>([&] { (void)e2.compute(s0, s1, s0, s1); }) &&
            throws<Engine::using_default_initialized>([&] { (void)e2_copy.compute(s0, s1, s0, s1); }) &&
            throws<Engine::using_default_initialized>([&] { (void)e3.compute(s0, s1); });

        // Reviving a moved-from Engine via set(Operator) works cleanly
        e1.set(Operator::overlap);
        e1.set_max_l(2);
        const auto& r_revived = e1.compute(s0, s1);
        const bool revived_ok =
            (!r_revived.empty() && r_revived[0] != nullptr &&
             std::abs(r_revived[0][0] - r1[0][0]) <= 1e-15);

        expect(dst_ok && moved_throws && revived_ok,
               "[M-1] Moved-from Engine resets state cleanly and throws using_default_initialized");
    }

    // [M-2] High-L d2/d1/d0 md_1e (emultipole3, kinetic, overlap with npairs >= 8) fits in a 256 KiB thread stack
    {
        const Shell g_shell_a(
            {3.1, 1.4, 0.65, 0.28},
            {{4, false, {0.25, 0.35, 0.30, 0.20}}},
            {{0.0, 0.0, 0.0}});
        const Shell g_shell_b(
            {2.9, 1.3, 0.60, 0.25},
            {{4, false, {0.20, 0.35, 0.25, 0.20}}},
            {{0.6, -0.35, 0.45}});
        const Shell h_shell(
            {2.7, 1.2, 0.55, 0.24},
            {{5, false, {0.20, 0.30, 0.30, 0.20}}},
            {{-0.4, 0.5, -0.3}});
        const Shell i_shell(
            {2.8, 1.2, 0.55, 0.22},
            {{6, false, {0.20, 0.30, 0.35, 0.25}}},
            {{0.6, -0.35, 0.45}});

        // Reference values computed on main thread (all hit MaxDim > 2 && npairs = 16 >= 8)
        Engine ref_mp2(Operator::emultipole3, 4, 4, 2);
        Engine ref_kin2(Operator::kinetic, 4, 4, 2);
        Engine ref_kin1(Operator::kinetic, 4, 5, 1);
        Engine ref_ov0(Operator::overlap, 4, 6, 0);
        const double mp2_ref = ref_mp2.compute(g_shell_a, g_shell_b)[0][0];
        const double kin2_ref = ref_kin2.compute(g_shell_a, g_shell_b)[0][0];
        const double kin1_ref = ref_kin1.compute(h_shell, g_shell_b)[0][0];
        const double ov0_ref = ref_ov0.compute(i_shell, g_shell_a)[0][0];

        bool stack_ok = std::isfinite(mp2_ref) && std::isfinite(kin2_ref) &&
                        std::isfinite(kin1_ref) && std::isfinite(ov0_ref);
#if !defined(_WIN32)
        struct StackTestCtx {
            const Shell* ga;
            const Shell* gb;
            const Shell* h;
            const Shell* i;
            double mp2_ref;
            double kin2_ref;
            double kin1_ref;
            double ov0_ref;
            bool ok;
        };
        StackTestCtx sctx{
            &g_shell_a, &g_shell_b, &h_shell, &i_shell,
            mp2_ref, kin2_ref, kin1_ref, ov0_ref, false};
        auto worker = [](void* arg) -> void* {
            auto* c = static_cast<StackTestCtx*>(arg);
            try {
                Engine e_mp2(Operator::emultipole3, 4, 4, 2);
                Engine e_kin2(Operator::kinetic, 4, 4, 2);
                Engine e_kin1(Operator::kinetic, 4, 5, 1);
                Engine e_ov0(Operator::overlap, 4, 6, 0);
                const auto& r_mp2 = e_mp2.compute(*c->ga, *c->gb);
                const auto& r_kin2 = e_kin2.compute(*c->ga, *c->gb);
                const auto& r_kin1 = e_kin1.compute(*c->h, *c->gb);
                const auto& r_ov0 = e_ov0.compute(*c->i, *c->ga);
                c->ok = (!r_mp2.empty() && r_mp2[0] != nullptr &&
                         std::abs(r_mp2[0][0] - c->mp2_ref) <= 1e-13) &&
                        (!r_kin2.empty() && r_kin2[0] != nullptr &&
                         std::abs(r_kin2[0][0] - c->kin2_ref) <= 1e-13) &&
                        (!r_kin1.empty() && r_kin1[0] != nullptr &&
                         std::abs(r_kin1[0][0] - c->kin1_ref) <= 1e-13) &&
                        (!r_ov0.empty() && r_ov0[0] != nullptr &&
                         std::abs(r_ov0[0][0] - c->ov0_ref) <= 1e-13);
            } catch (...) {
                c->ok = false;
            }
            return nullptr;
        };

        pthread_attr_t attr;
        if (::pthread_attr_init(&attr) == 0) {
            const long min_st = ::sysconf(_SC_THREAD_STACK_MIN);
            const std::size_t stack_sz = std::max<std::size_t>(
                256u * 1024u,
                (min_st > 0) ? (2u * static_cast<std::size_t>(min_st)) : 0u);
            if (::pthread_attr_setstacksize(&attr, stack_sz) == 0) {
                pthread_t tid{};
                if (::pthread_create(&tid, &attr, worker, &sctx) == 0) {
                    ::pthread_join(tid, nullptr);
                    stack_ok = stack_ok && sctx.ok;
                } else {
                    stack_ok = false;
                }
            }
            ::pthread_attr_destroy(&attr);
        }
#endif
        expect(stack_ok,
               "[M-2] High-L d2 emultipole3/kinetic/overlap (npairs >= 8) run safely on a 256 KiB thread stack");
    }

    // [Low] solidharmonics::tform Cartesian-Cartesian nullptr and overlapping buffer safety
    {
        const Shell::Contraction c_cart{2, false, {1.0}};  // 6 Cartesian functions
        const std::size_t n = c_cart.cartesian_size() * c_cart.cartesian_size();  // 36
        std::vector<double> orig(n);
        for (std::size_t k = 0; k < n; ++k) orig[k] = 1.5 + 0.25 * static_cast<double>(k);

        std::vector<double> inplace = orig;
        solidharmonics::tform(c_cart, c_cart, inplace.data(), inplace.data());

        std::vector<double> fwd_overlap(n + 5, -1.0);
        std::copy(orig.begin(), orig.end(), fwd_overlap.begin());
        solidharmonics::tform(c_cart, c_cart, fwd_overlap.data(), fwd_overlap.data() + 3);

        std::vector<double> bwd_overlap(n + 5, -1.0);
        std::copy(orig.begin(), orig.end(), bwd_overlap.begin() + 3);
        solidharmonics::tform(c_cart, c_cart, bwd_overlap.data() + 3, bwd_overlap.data());

        bool cart_ok = (inplace == orig);
        for (std::size_t k = 0; k < n; ++k) {
            if (fwd_overlap[k + 3] != orig[k] || bwd_overlap[k] != orig[k]) cart_ok = false;
        }
        const bool null_rejected =
            throws<std::invalid_argument>([&] {
                solidharmonics::tform<double>(c_cart, c_cart, nullptr, inplace.data());
            }) &&
            throws<std::invalid_argument>([&] {
                solidharmonics::tform<double>(c_cart, c_cart, orig.data(), nullptr);
            });
        expect(cart_ok && null_rejected,
               "[Low] solidharmonics::tform Cartesian-Cartesian handles in-place/overlap and rejects nullptr");
    }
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
    test_atom_plan_and_schwarz_bounds_validation();
    test_rsh_omega_overflow_and_df_boys();
    test_shell_am_and_renorm_guards();
    test_header_compat_and_moved_from_pimpl();
    test_batch_audit_remediations();
    test_audit_2026_remediations();
    libaoint::finalize();
    expect(&libaoint::verbose_stream() == &std::clog,
           "[L-04] verbose_stream() returns std::clog when finalized");
    std::printf("%s\n", g_failed == 0 ? "ALL PASSED" : "FAILURES");
    return g_failed == 0 ? 0 : 1;
}
