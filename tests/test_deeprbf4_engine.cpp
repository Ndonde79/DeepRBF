// Integration test: DeepRBF 4.0 core on the DeepRBF 3.5 engine.
#include "deeprbf4/deeprbf4_engine.hpp"
#include <chrono>
#include <cstdio>
using namespace deeprbf4;
static bool ok_all = true;
static void check(const char* n, bool c, double v) { ok_all = ok_all && c; std::printf("[%s] %s (%.3g)\n", c ? "PASS" : "FAIL", n, v); }
static std::vector<Pt> holes(int nh, int ns, double L, double D, uint64_t seed) {
  std::mt19937_64 g(seed); std::uniform_real_distribution<double> U(0, L);
  std::vector<Pt> X;
  for (int h = 0; h < nh; ++h) { double x = U(g), y = U(g);
    for (int s = 0; s < ns; ++s) X.push_back({x + 0.15 * s, y - 0.1 * s, -D * s / (ns - 1)}); }
  return X;
}
static double field(const Pt& p) { return p.z + 60 - 15 * std::sin(kTwoPi * p.x / 150) + 5 * std::cos(kTwoPi * p.y / 110); }
int main(int argc, char** argv) { std::setvbuf(stdout, nullptr, _IONBF, 0); const bool large = argc > 1;
  auto secs = [](auto t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  // 1. convention: engine fit == 4.0 dense solve (sign of lambda flipped), with nugget
  {
    auto X = holes(30, 12, 200, 120, 1); Vec f(X.size()); for (size_t i = 0; i < X.size(); ++i) f[i] = field(X[i]);
    const double tau = 0.3;
    DenseSaddle B(X, tau); DenseLU lu(B); Vec c_ref = fit(B, lu, f);
    engine::EngineRefitSolver es(X, tau); Vec c_eng = fit(B, es, f);
    double mx = 0, sc = 0; for (size_t i = 0; i < c_ref.size(); ++i) { mx = std::max(mx, std::abs(c_ref[i] - c_eng[i])); sc = std::max(sc, std::abs(c_ref[i])); }
    check("Engine 'linear' fit == 4.0 system (lambda sign flipped, drift [1,x,y,z]) rel.", mx / sc < 1e-8, mx / sc);
    std::printf("   engine backend: %s\n", es.last_backend.c_str());
    // operator
    engine::EngineSaddle EB(X, tau); Vec v(B.size()), y1(B.size()), y2(B.size());
    std::mt19937_64 g(3); std::normal_distribution<double> N01; for (auto& a : v) a = N01(g);
    B.apply(v.data(), y1.data()); EB.apply(v.data(), y2.data());
    mx = 0; for (size_t i = 0; i < v.size(); ++i) mx = std::max(mx, std::abs(y1[i] - y2[i]));
    check("EngineSaddle (direct) == DenseSaddle", mx < 1e-8, mx);
    // LOO probing through the engine vs exact
    LOOResult ex = loo_exact(B, lu, f);
    auto t0 = std::chrono::steady_clock::now();
    LOOResult pr = loo_probing(B, es, f, 60.0);
    Vec rel(f.size()); for (size_t i = 0; i < f.size(); ++i) rel[i] = std::abs(pr.dinv[i] - ex.dinv[i]) / ex.dinv[i];
    std::nth_element(rel.begin(), rel.begin() + rel.size() / 2, rel.end());
    check("Probing LOO via engine solver: median rel. diag error < 1%", rel[rel.size() / 2] < 0.01, rel[rel.size() / 2]);
    std::printf("   %ld engine solves in %.2fs\n", pr.nsolves, secs(t0));
    // realisations through the engine solver honour data
    DirectEvaluator E; RealisationOptions o; o.nreal = 20; o.keep_fields = true;
    std::vector<Pt> G(X.begin(), X.begin() + 25);
    DenseSaddle B0(X, 0.0); engine::EngineRefitSolver es0(X, 0.0);
    Realisations R = conditional_realisations(B0, es0, E, f, G, ex.b_hat, o);
    mx = 0; for (auto& F : R.fields) for (int k = 0; k < 25; ++k) mx = std::max(mx, std::abs(F[k] - f[k]));
    check("Realisations via engine solver honour data", mx < 1e-6, mx);
    // factor-once Eigen solver == reference, and its speed for many solves
    auto ch = engine::choose_solver(X, tau);
    Vec c_f = fit(B, *ch.solver, f);
    double m2 = 0; for (size_t i = 0; i < c_ref.size(); ++i) m2 = std::max(m2, std::abs(c_ref[i] - c_f[i]));
    check("Factor-once Eigen solver == reference", m2 / sc < 1e-9, m2 / sc);
  }
  if (large) { // 2. large problem: engine iterative path (DDM preconditioner + H-matrix) vs engine dense path
    auto X = holes(200, 22, 600, 300, 7); Vec f(X.size()); for (size_t i = 0; i < X.size(); ++i) f[i] = field(X[i]);
    std::printf("   large case n=%zu\n", X.size());
    DenseSaddle B(X, 0.1); DirectEvaluator E;
    std::vector<Pt> T; std::mt19937_64 g(5); std::uniform_real_distribution<double> U(0, 600), Uz(-300, 0);
    for (int k = 0; k < 400; ++k) T.push_back({U(g), U(g), Uz(g)});
    auto t0 = std::chrono::steady_clock::now();
    engine::EngineRefitSolver ed(X, 0.1); Vec c_d = fit(B, ed, f); double td = secs(t0);
    deeprbf::NativeExactRBFImplicitModel::force_iterative_solver(true);
    deeprbf::NativeExactRBFImplicitModel::set_iterative_solver(60, 3000, 1e-10);
    t0 = std::chrono::steady_clock::now();
    engine::EngineRefitSolver ei(X, 0.1); Vec c_i = fit(B, ei, f); double ti = secs(t0);
    Vec s1(T.size()), s2(T.size()); E.eval(X, c_d.data(), 1.0, T, s1.data()); E.eval(X, c_i.data(), 1.0, T, s2.data());
    double mx = 0, sc = 0; for (size_t k = 0; k < T.size(); ++k) { mx = std::max(mx, std::abs(s1[k] - s2[k])); sc = std::max(sc, std::abs(s1[k])); }
    check("Engine iterative (DDM + H-matrix) interpolant == engine dense interpolant (rel. max)", mx / sc < 1e-5, mx / sc);
    std::printf("   dense: %s %.1fs | iterative: %s %.1fs\n", ed.last_backend.c_str(), td, ei.last_backend.c_str(), ti);
    deeprbf::NativeExactRBFImplicitModel::force_iterative_solver(false);
    t0 = std::chrono::steady_clock::now(); engine::EigenFactorSolver fs(X, 0.1); double tf = secs(t0);
    Vec rhs(B.size(), 0.0), xx(B.size(), 0.0); std::copy(f.begin(), f.end(), rhs.begin());
    t0 = std::chrono::steady_clock::now(); for (int r = 0; r < 20; ++r) fs.solve(B, rhs.data(), xx.data()); double t20 = secs(t0);
    std::printf("   factor-once: factorise %.1fs, then %.3fs per solve (20 solves %.2fs)\n", tf, t20 / 20, t20);
    deeprbf::NativeExactRBFImplicitModel::force_iterative_solver(false);
  }
  { // 4.0.1: invalid conditioning is rejected before thresholding; query nodes do not change the model
    auto X = holes(6, 5, 100, 60, 9); Vec f(X.size()); for (size_t i = 0; i < X.size(); ++i) f[i] = field(X[i]);
    auto Xd = X; Xd[7] = Xd[3];
    bool threw = false; try { validate_conditioning(Xd, f, 0.0); } catch (const std::invalid_argument&) { threw = true; }
    check("Collocated data with tau = 0 rejected", threw, threw);
    bool ok_nugget = true; try { validate_conditioning(Xd, f, 0.1); } catch (...) { ok_nugget = false; }
    check("Collocated data with a nugget accepted (replicate model)", ok_nugget, ok_nugget);
    auto Xp = X; for (auto& p : Xp) p.z = 3.0;
    threw = false; try { validate_conditioning(Xp, f, 0.0); } catch (const std::invalid_argument&) { threw = true; }
    check("Coplanar data rejected (drift not identifiable)", threw, threw);
    DenseSaddle B(X, 0.0); DenseLU lu(B); DirectEvaluator E; std::vector<Pt> G{{50, 50, -30}, {20, 70, -10}};
    RealisationOptions o; o.nreal = 20; o.keep_masks = true; o.seed = 5;
    auto R1 = conditional_realisations(B, lu, E, f, G, 1.0, o);
    auto G2 = G; G2.push_back({1000, 1000, 1000});
    auto R2 = conditional_realisations(B, lu, E, f, G2, 1.0, o);
    bool same = true; for (int r = 0; r < o.nreal; ++r) for (int k = 0; k < 2; ++k) same = same && R1.masks[r][k] == R2.masks[r][k];
    check("Adding a remote node leaves original masks unchanged", same && R1.spectral_range == R2.spectral_range, R1.spectral_range);
  }
  std::printf("\n%s\n", ok_all ? "ALL PASS" : "SOME TESTS FAILED");
  return ok_all ? 0 : 1;
}
