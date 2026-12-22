// C++ core tests and cross-check against the Python reference.
// Build: g++ -O3 -march=native -fopenmp -std=c++17 -I../cpp test_core.cpp -o test_core
// Run:   ./test_core case.txt
#include "deeprbf4.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
using namespace deeprbf4;

static bool ok_all = true;
static void check(const char* name, bool c, const std::string& info = "") {
  ok_all = ok_all && c;
  std::printf("[%s] %s %s\n", c ? "PASS" : "FAIL", name, info.c_str());
}
static std::string fmt(const char* f, double v) { char b[128]; std::snprintf(b, 128, f, v); return b; }

int main(int argc, char** argv) {
  if (argc < 2) { std::cerr << "usage: test_core case.txt\n"; return 2; }
  std::ifstream in(argv[1]);
  std::size_t n; in >> n;
  std::vector<Pt> X(n); Vec f(n);
  for (std::size_t i = 0; i < n; ++i) in >> X[i].x >> X[i].y >> X[i].z >> f[i];
  Vec e_py(n); for (auto& v : e_py) in >> v;
  double b_py; in >> b_py;
  int nf; in >> nf;
  Vec Om(3 * nf), ph(nf), th(6 * nf); Pt c;
  for (auto& v : Om) in >> v;
  for (auto& v : ph) in >> v;
  for (auto& v : th) in >> v;
  in >> c.x >> c.y >> c.z;
  std::vector<Pt> U_py(20); for (auto& u : U_py) in >> u.x >> u.y >> u.z;
  Vec det_py(20); for (auto& v : det_py) in >> v;

  // 1. LOO exact (LU) vs Python
  DenseSaddle B(X, 0.2, 1.0);
  DenseLU lu(B);
  LOOResult ex = loo_exact(B, lu, f);
  double mx = 0; for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, std::abs(ex.e[i] - e_py[i]));
  check("C++ exact LOO == Python reference", mx < 1e-6, fmt("max|diff|=%.2e", mx));
  check("C++ REML slope == Python", std::abs(ex.b_hat - b_py) < 1e-8 * std::max(1.0, std::abs(b_py)),
        fmt("b_hat=%.6f", ex.b_hat));

  // 2. GMRES (fallback solver) == LU
  GMRES gm(300, 20000, 1e-13);
  Vec c_lu = fit(B, lu, f), c_gm = fit(B, gm, f);
  mx = 0; for (std::size_t i = 0; i < c_lu.size(); ++i) mx = std::max(mx, std::abs(c_lu[i] - c_gm[i]));
  check("GMRES == LU", mx < 1e-6, fmt("max|diff|=%.2e", mx));

  // 3. probing LOO vs exact
  for (double rad : {15.0, 30.0, 45.0}) {
    LOOResult pr = loo_probing(B, lu, f, rad);
    Vec rel(n); for (std::size_t i = 0; i < n; ++i) rel[i] = std::abs(pr.dinv[i] - ex.dinv[i]) / ex.dinv[i];
    std::nth_element(rel.begin(), rel.begin() + n / 2, rel.end());
    std::printf("   probing radius=%.0f: solves=%ld median rel err diag=%.3f%%\n", rad, pr.nsolves, 100 * rel[n / 2]);
    if (rad == 45.0) check("Probing (r=45) median rel. err < 1%", rel[n / 2] < 0.01);
  }

  // 4. realisations honour data, and timing
  DirectEvaluator E;
  RealisationOptions o; o.nreal = 100; o.keep_fields = true; o.seed = 3;
  DenseSaddle B0(X, 0.0, 1.0); DenseLU lu0(B0);
  std::vector<Pt> grid(X.begin(), X.begin() + 30);
  for (int k = 0; k < 2000; ++k) grid.push_back({ (k * 37 % 100) * 1.0, (k * 53 % 100) * 1.0, -(k * 11 % 80) * 1.0 });
  auto t0 = std::chrono::steady_clock::now();
  Realisations R = conditional_realisations(B0, lu0, E, f, grid, 1.0, o);
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  mx = 0; for (auto& F : R.fields) for (int k = 0; k < 30; ++k) mx = std::max(mx, std::abs(F[k] - f[k]));
  check("Realisations honour data (tau=0)", mx < 1e-6, fmt("max dev=%.1e", mx));
  std::printf("   100 realisations on %zu nodes: %.2fs (direct evaluator; FMM in production)\n", grid.size(), secs);

  // 5. warp reproduces Python exactly; det J > 0
  VelocityWarp W(Om, ph, th, c);
  mx = 0;
  for (int i = 0; i < 20; ++i) { Pt u = W(X[i]); mx = std::max({mx, std::abs(u.x - U_py[i].x), std::abs(u.y - U_py[i].y), std::abs(u.z - U_py[i].z)}); }
  check("C++ warp == Python warp", mx < 1e-9, fmt("max|diff|=%.2e", mx));
  std::vector<Pt> X20(X.begin(), X.begin() + 20);
  Vec d = W.jacobian_det(X20);
  mx = 0; double mn = 1e300; for (int i = 0; i < 20; ++i) { mx = std::max(mx, std::abs(d[i] - det_py[i])); mn = std::min(mn, d[i]); }
  check("C++ det J == Python, and > 0", mx < 1e-6 && mn > 0, fmt("min det=%.3f", mn));

  std::printf("\n%s\n", ok_all ? "ALL PASS" : "SOME TESTS FAILED");
  return ok_all ? 0 : 1;
}
