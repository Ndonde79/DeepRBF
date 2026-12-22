// deeprbf4.hpp - DeepRBF 4.0 core: fast LOO, conditional shell realisations,
// learned diffeomorphic warp. Header-only, C++17, OpenMP.
//
// Integration contract with the existing DeepRBF engine
// ------------------------------------------------------
//   * SaddleOperator  : y = B x for B = [[K + b*tau*I, P],[P^T, 0]].
//                       Production: wrap the ScalFMM mat-vec (DenseSaddle is
//                       the O(n^2) reference used in tests).
//   * Solver          : solve(B, rhs, x). Production: the engine's existing
//                       preconditioned Krylov solver. GMRES here is a fallback.
//   * Evaluator       : s(Y) for coefficients at X. Production: FMM evaluation.
// Everything else in this file is independent of how those three are built.
//
// Kernel: generalised covariance K(r) = -b r with linear drift (IRF-k, k>=1).
// Sign convention: s(x) < 0 is INSIDE.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace deeprbf4 {

constexpr double kTwoPi = 6.283185307179586476925286766559;
using Vec = std::vector<double>;
constexpr int kDrift = 4;  // 1, x, y, z

struct Pt { double x, y, z; };
inline double dist(const Pt& a, const Pt& b) {
  const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}
inline double kernel(double r, double b) { return -b * r; }

// ---------------------------------------------------------------------------
// Operators, solvers, evaluators
// ---------------------------------------------------------------------------
struct SaddleOperator {
  virtual ~SaddleOperator() = default;
  virtual std::size_t n() const = 0;                      // data count
  std::size_t size() const { return n() + kDrift; }
  virtual void apply(const double* x, double* y) const = 0;  // y = B x
  virtual const std::vector<Pt>& points() const = 0;
  virtual double slope() const = 0;
  virtual double tau() const = 0;
};

// O(n^2) reference operator. Replace by the ScalFMM operator in production.
class DenseSaddle final : public SaddleOperator {
 public:
  DenseSaddle(std::vector<Pt> X, double tau = 0.0, double b = 1.0)
      : X_(std::move(X)), tau_(tau), b_(b) {}
  std::size_t n() const override { return X_.size(); }
  const std::vector<Pt>& points() const override { return X_; }
  double slope() const override { return b_; }
  double tau() const override { return tau_; }
  void apply(const double* x, double* y) const override {
    const std::size_t N = X_.size();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)N; ++i) {
      double acc = b_ * tau_ * x[i];
      for (std::size_t j = 0; j < N; ++j) acc += kernel(dist(X_[i], X_[j]), b_) * x[j];
      acc += x[N] + X_[i].x * x[N + 1] + X_[i].y * x[N + 2] + X_[i].z * x[N + 3];
      y[i] = acc;
    }
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (std::size_t j = 0; j < N; ++j) {
      s0 += x[j]; s1 += X_[j].x * x[j]; s2 += X_[j].y * x[j]; s3 += X_[j].z * x[j];
    }
    y[N] = s0; y[N + 1] = s1; y[N + 2] = s2; y[N + 3] = s3;
  }
  // dense matrix (tests / small problems)
  std::vector<double> dense() const {
    const std::size_t M = size();
    std::vector<double> A(M * M, 0.0);
    Vec e(M, 0.0), col(M);
    for (std::size_t j = 0; j < M; ++j) {
      e[j] = 1.0; apply(e.data(), col.data()); e[j] = 0.0;
      for (std::size_t i = 0; i < M; ++i) A[i * M + j] = col[i];
    }
    return A;
  }
 private:
  std::vector<Pt> X_;
  double tau_, b_;
};

// Solver interface. Production: adapter to the engine's preconditioned solver.
struct Solver {
  virtual ~Solver() = default;
  // solve B x = rhs; x holds the initial guess on entry
  virtual void solve(const SaddleOperator& B, const double* rhs, double* x) = 0;
  long nsolves = 0;
};

// Restarted GMRES with an optional right preconditioner M^-1 (fallback solver).
class GMRES final : public Solver {
 public:
  using Precond = std::function<void(const double*, double*)>;
  GMRES(int restart = 200, int maxit = 5000, double rtol = 1e-12,
        Precond Minv = nullptr)
      : m_(restart), maxit_(maxit), rtol_(rtol), Minv_(std::move(Minv)) {}
  void solve(const SaddleOperator& B, const double* rhs, double* x) override {
    ++nsolves;
    const std::size_t N = B.size();
    auto dot = [&](const Vec& a, const Vec& b) {
      double s = 0; for (std::size_t i = 0; i < N; ++i) s += a[i] * b[i]; return s; };
    auto precond = [&](const Vec& v, Vec& z) {
      if (Minv_) Minv_(v.data(), z.data()); else z = v; };
    double bn = 0; for (std::size_t i = 0; i < N; ++i) bn += rhs[i] * rhs[i];
    bn = std::sqrt(bn); if (bn == 0) { std::fill(x, x + N, 0.0); return; }
    Vec r(N), w(N), z(N), tmp(N);
    int it = 0;
    while (it < maxit_) {
      B.apply(x, tmp.data());
      for (std::size_t i = 0; i < N; ++i) r[i] = rhs[i] - tmp[i];
      double beta = std::sqrt(dot(r, r));
      if (beta / bn < rtol_) return;
      std::vector<Vec> V(m_ + 1, Vec(N)), Z(m_, Vec(N));
      std::vector<Vec> H(m_ + 1, Vec(m_, 0.0));
      Vec cs(m_), sn(m_), g(m_ + 1, 0.0);
      for (std::size_t i = 0; i < N; ++i) V[0][i] = r[i] / beta;
      g[0] = beta;
      int k = 0;
      for (; k < m_ && it < maxit_; ++k, ++it) {
        precond(V[k], Z[k]);
        B.apply(Z[k].data(), w.data());
        for (int j = 0; j <= k; ++j) {  // modified Gram-Schmidt
          H[j][k] = dot(w, V[j]);
          for (std::size_t i = 0; i < N; ++i) w[i] -= H[j][k] * V[j][i];
        }
        H[k + 1][k] = std::sqrt(dot(w, w));
        if (H[k + 1][k] > 0)
          for (std::size_t i = 0; i < N; ++i) V[k + 1][i] = w[i] / H[k + 1][k];
        for (int j = 0; j < k; ++j) {
          const double t = cs[j] * H[j][k] + sn[j] * H[j + 1][k];
          H[j + 1][k] = -sn[j] * H[j][k] + cs[j] * H[j + 1][k];
          H[j][k] = t;
        }
        const double den = std::hypot(H[k][k], H[k + 1][k]);
        cs[k] = H[k][k] / den; sn[k] = H[k + 1][k] / den;
        H[k][k] = den; H[k + 1][k] = 0.0;
        g[k + 1] = -sn[k] * g[k]; g[k] = cs[k] * g[k];
        if (std::abs(g[k + 1]) / bn < rtol_) { ++k; break; }
      }
      Vec yk(k, 0.0);  // back substitution
      for (int i = k - 1; i >= 0; --i) {
        double s = g[i];
        for (int j = i + 1; j < k; ++j) s -= H[i][j] * yk[j];
        yk[i] = s / H[i][i];
      }
      for (int j = 0; j < k; ++j)
        for (std::size_t i = 0; i < N; ++i) x[i] += yk[j] * Z[j][i];
    }
    throw std::runtime_error("GMRES did not converge");
  }
 private:
  int m_, maxit_; double rtol_; Precond Minv_;
};

// Dense LU with partial pivoting (tests, n up to a few thousand).
class DenseLU final : public Solver {
 public:
  explicit DenseLU(const DenseSaddle& B) : N_(B.size()), A_(B.dense()), piv_(N_) {
    for (std::size_t k = 0; k < N_; ++k) {
      std::size_t p = k;
      for (std::size_t i = k + 1; i < N_; ++i)
        if (std::abs(A_[i * N_ + k]) > std::abs(A_[p * N_ + k])) p = i;
      piv_[k] = p;
      if (p != k) for (std::size_t j = 0; j < N_; ++j) std::swap(A_[k * N_ + j], A_[p * N_ + j]);
      const double d = A_[k * N_ + k];
      if (d == 0) throw std::runtime_error("singular saddle matrix");
#pragma omp parallel for schedule(static)
      for (long i = (long)k + 1; i < (long)N_; ++i) {
        const double l = A_[i * N_ + k] / d; A_[i * N_ + k] = l;
        for (std::size_t j = k + 1; j < N_; ++j) A_[i * N_ + j] -= l * A_[k * N_ + j];
      }
    }
  }
  void solve(const SaddleOperator&, const double* rhs, double* x) override {
    ++nsolves;
    std::copy(rhs, rhs + N_, x);
    for (std::size_t k = 0; k < N_; ++k) if (piv_[k] != k) std::swap(x[k], x[piv_[k]]);
    for (std::size_t i = 0; i < N_; ++i)
      for (std::size_t j = 0; j < i; ++j) x[i] -= A_[i * N_ + j] * x[j];
    for (long i = (long)N_ - 1; i >= 0; --i) {
      for (std::size_t j = i + 1; j < N_; ++j) x[i] -= A_[i * N_ + j] * x[j];
      x[i] /= A_[i * N_ + i];
    }
  }
 private:
  std::size_t N_; std::vector<double> A_; std::vector<std::size_t> piv_;
};

// Evaluator: s(Y) = sum lambda_i K(|Y - X_i|) + c0 + c.Y  (production: FMM)
struct Evaluator {
  virtual ~Evaluator() = default;
  virtual void eval(const std::vector<Pt>& X, const double* coef, double b,
                    const std::vector<Pt>& Y, double* out) const = 0;
};
class DirectEvaluator final : public Evaluator {
 public:
  void eval(const std::vector<Pt>& X, const double* coef, double b,
            const std::vector<Pt>& Y, double* out) const override {
    const std::size_t n = X.size();
#pragma omp parallel for schedule(static)
    for (long k = 0; k < (long)Y.size(); ++k) {
      double s = coef[n] + coef[n + 1] * Y[k].x + coef[n + 2] * Y[k].y + coef[n + 3] * Y[k].z;
      for (std::size_t i = 0; i < n; ++i) s += coef[i] * kernel(dist(Y[k], X[i]), b);
      out[k] = s;
    }
  }
};

// ---------------------------------------------------------------------------
// 0. Conditioning checks (4.0.1). A failed solve must never reach thresholding: a non-finite field
//    compared with zero is "outside" and silently becomes zero probability and zero tonnes.
// ---------------------------------------------------------------------------
inline double extent_diagonal(const std::vector<Pt>& X) {
  if (X.empty()) return 0.0;
  Pt lo = X[0], hi = X[0];
  for (const auto& p : X) {
    lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
    hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
  }
  return dist(lo, hi);
}
// Default distance below which two locations are one location: 1e-9 of the data extent.
inline double default_coincide_tol(const std::vector<Pt>& X) { return 1e-9 * std::max(1.0, extent_diagonal(X)); }

// Pairs of data closer than tol (sweep on x). Returns (i, j) with i < j.
inline std::vector<std::pair<std::size_t, std::size_t>> collocated_pairs(const std::vector<Pt>& X, double tol) {
  std::vector<std::size_t> o(X.size()); std::iota(o.begin(), o.end(), 0);
  std::sort(o.begin(), o.end(), [&](std::size_t a, std::size_t b) { return X[a].x < X[b].x; });
  std::vector<std::pair<std::size_t, std::size_t>> out;
  for (std::size_t a = 0; a < o.size(); ++a)
    for (std::size_t c = a + 1; c < o.size() && X[o[c]].x - X[o[a]].x <= tol; ++c)
      if (dist(X[o[a]], X[o[c]]) <= tol) out.emplace_back(std::min(o[a], o[c]), std::max(o[a], o[c]));
  return out;
}

struct ConditioningReport { std::size_t n = 0, collocated_pairs = 0; double drift_min_pivot = 0.0; };

// Finite inputs; the affine drift (1, x, y, z) must be identifiable (data not coplanar); with tau = 0
// (exact interpolation) collocated data make the system singular whether their values agree or not.
inline ConditioningReport validate_conditioning(const std::vector<Pt>& X, const Vec& f, double tau, double coincide_tol = -1.0) {
  ConditioningReport rep; rep.n = X.size();
  if (f.size() != X.size()) throw std::invalid_argument("DeepRBF4: X and f sizes differ");
  if (X.size() <= (std::size_t)kDrift) throw std::invalid_argument("DeepRBF4: need more than 4 data for the linear drift");
  if (!std::isfinite(tau) || tau < 0) throw std::invalid_argument("DeepRBF4: nugget ratio tau must be finite and >= 0");
  for (std::size_t i = 0; i < X.size(); ++i)
    if (!std::isfinite(X[i].x) || !std::isfinite(X[i].y) || !std::isfinite(X[i].z) || !std::isfinite(f[i]))
      throw std::invalid_argument("DeepRBF4: non-finite coordinate or value at datum " + std::to_string(i));
  // drift rank: Cholesky of the 4x4 Gram matrix of centred, scaled (1, x, y, z)
  double m[3] = {0, 0, 0}, sc = 0;
  for (const auto& p : X) { m[0] += p.x; m[1] += p.y; m[2] += p.z; }
  for (double& v : m) v /= X.size();
  for (const auto& p : X) sc = std::max({sc, std::abs(p.x - m[0]), std::abs(p.y - m[1]), std::abs(p.z - m[2])});
  if (!(sc > 0)) throw std::invalid_argument("DeepRBF4: all data at one location");
  double G[4][4] = {};
  for (const auto& p : X) {
    const double v[4] = {1.0, (p.x - m[0]) / sc, (p.y - m[1]) / sc, (p.z - m[2]) / sc};
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) G[a][b] += v[a] * v[b] / X.size();
  }
  double minpiv = 1e300;
  for (int k = 0; k < 4; ++k) {
    for (int j = 0; j < k; ++j) G[k][k] -= G[k][j] * G[k][j];
    minpiv = std::min(minpiv, G[k][k]);
    if (!(G[k][k] > 1e-12)) throw std::invalid_argument("DeepRBF4: data are coplanar or collinear; the affine drift is not identifiable");
    G[k][k] = std::sqrt(G[k][k]);
    for (int i = k + 1; i < 4; ++i) { for (int j = 0; j < k; ++j) G[i][k] -= G[i][j] * G[k][j]; G[i][k] /= G[k][k]; }
  }
  rep.drift_min_pivot = minpiv;
  const double tol = coincide_tol >= 0 ? coincide_tol : default_coincide_tol(X);
  const auto pairs = collocated_pairs(X, tol);
  rep.collocated_pairs = pairs.size();
  if (!pairs.empty() && tau == 0.0) {
    const auto& q = pairs.front();
    throw std::invalid_argument("DeepRBF4: " + std::to_string(pairs.size()) + " collocated data pair(s) (first: " + std::to_string(q.first) +
                                ", " + std::to_string(q.second) + ") with tau = 0. Resolve them by support and provenance "
                                "(deeprbf.uncertainty.resolve_collocated) or model replicates with a nugget (tau > 0).");
  }
  return rep;
}

inline double relative_residual(const SaddleOperator& B, const double* rhs, const double* x) {
  const std::size_t M = B.size(); Vec y(M); B.apply(x, y.data());
  double num = 0, den = 0;
  for (std::size_t i = 0; i < M; ++i) { num += (y[i] - rhs[i]) * (y[i] - rhs[i]); den += rhs[i] * rhs[i]; }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// Solve and verify: finite solution and relative residual below max_residual, or throw.
inline void checked_solve(const SaddleOperator& B, Solver& S, const double* rhs, double* x, double max_residual = 1e-6) {
  S.solve(B, rhs, x);
  for (std::size_t i = 0; i < B.size(); ++i)
    if (!std::isfinite(x[i])) throw std::runtime_error("DeepRBF4: solve returned non-finite coefficients (singular system: collocated or coplanar data?)");
  const double r = relative_residual(B, rhs, x);
  if (!(r <= max_residual))
    throw std::runtime_error("DeepRBF4: solve failed, relative residual " + std::to_string(r) + " (near-singular system: collocated or coplanar data?)");
}

inline Vec fit(const SaddleOperator& B, Solver& S, const Vec& f) {
  Vec rhs(B.size(), 0.0), x(B.size(), 0.0);
  std::copy(f.begin(), f.end(), rhs.begin());
  checked_solve(B, S, rhs.data(), x.data());
  return x;
}

// Counter-based random numbers (splitmix64): a draw depends only on (seed, realisation, stream, id), so
// adding query nodes, tiling a grid or reordering blocks never changes another node's draw, and results are
// identical across compilers (std::*_distribution are implementation-defined).
inline uint64_t splitmix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
inline uint64_t rng_key(uint64_t seed, uint64_t r, uint64_t stream, uint64_t id) {
  return splitmix64(splitmix64(splitmix64(splitmix64(seed) ^ r) ^ stream) ^ id);
}
inline double rng_u01(uint64_t h) { return ((double)(h >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
inline double keyed_normal(uint64_t seed, uint64_t r, uint64_t stream, uint64_t id) {
  const uint64_t h = rng_key(seed, r, stream, id);
  return std::sqrt(-2.0 * std::log(rng_u01(h))) * std::cos(kTwoPi * rng_u01(splitmix64(h)));
}

// ---------------------------------------------------------------------------
// 1. Fast leave-one-out
// ---------------------------------------------------------------------------
struct LOOResult { Vec e, dinv; double b_hat = 0; long nsolves = 0; };

// REML slope: b_hat = b_used * lambda^T f / (n - 4)
inline double slope_reml(const Vec& coef, const Vec& f, double b_used) {
  double s = 0; for (std::size_t i = 0; i < f.size(); ++i) s += coef[i] * f[i];
  return b_used * s / double(f.size() - kDrift);
}

// Greedy distance colouring on a uniform hash grid (cell = radius).
inline std::vector<int> distance_colours(const std::vector<Pt>& X, double radius) {
  const std::size_t n = X.size();
  auto key = [&](long i, long j, long k) {
    return (uint64_t(i + (1 << 20)) << 42) | (uint64_t(j + (1 << 20)) << 21) | uint64_t(k + (1 << 20)); };
  std::unordered_map<uint64_t, std::vector<int>> cells;
  std::vector<long> ci(n), cj(n), ck(n);
  for (std::size_t p = 0; p < n; ++p) {
    ci[p] = (long)std::floor(X[p].x / radius); cj[p] = (long)std::floor(X[p].y / radius);
    ck[p] = (long)std::floor(X[p].z / radius);
    cells[key(ci[p], cj[p], ck[p])].push_back((int)p);
  }
  std::vector<std::vector<int>> nb(n);
  for (std::size_t p = 0; p < n; ++p)
    for (long a = -1; a <= 1; ++a) for (long b2 = -1; b2 <= 1; ++b2) for (long c = -1; c <= 1; ++c) {
      auto it = cells.find(key(ci[p] + a, cj[p] + b2, ck[p] + c));
      if (it == cells.end()) continue;
      for (int q : it->second) if (q != (int)p && dist(X[p], X[q]) < radius) nb[p].push_back(q);
    }
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b2) { return nb[a].size() > nb[b2].size(); });
  std::vector<int> col(n, -1);
  for (std::size_t k : order) {
    std::vector<char> taken(nb[k].size() + 1, 0);
    for (int q : nb[k]) if (col[q] >= 0 && col[q] <= (int)nb[k].size()) taken[col[q]] = 1;
    int c = 0; while (taken[c]) ++c;
    col[k] = c;
  }
  return col;
}

// Diagonal of B^-1 by distance-coloured probing: one solve per colour.
inline LOOResult loo_probing(const SaddleOperator& B, Solver& S, const Vec& f,
                             double radius) {
  const std::size_t n = B.n(), M = B.size();
  const auto& X = B.points();
  const std::vector<int> col = distance_colours(X, radius);
  const int ncol = *std::max_element(col.begin(), col.end()) + 1;
  std::vector<std::vector<int>> members(ncol);
  for (std::size_t i = 0; i < n; ++i) members[col[i]].push_back((int)i);
  LOOResult R; R.dinv.assign(n, 0.0);
  const long s0 = S.nsolves;
  Vec z(M), y(M);
  for (int c = 0; c < ncol; ++c) {
    std::fill(z.begin(), z.end(), 0.0); std::fill(y.begin(), y.end(), 0.0);
    for (int i : members[c]) z[i] = 1.0;
    S.solve(B, z.data(), y.data());
    for (int i : members[c]) R.dinv[i] = y[i];
  }
  const Vec coef = fit(B, S, f);
  R.e.resize(n);
  for (std::size_t i = 0; i < n; ++i) R.e[i] = coef[i] / R.dinv[i];
  R.b_hat = slope_reml(coef, f, B.slope());
  R.nsolves = S.nsolves - s0;
  return R;
}

// Exact diagonal (n+4 solves; use with DenseLU for moderate n).
inline LOOResult loo_exact(const SaddleOperator& B, Solver& S, const Vec& f) {
  const std::size_t n = B.n(), M = B.size();
  LOOResult R; R.dinv.resize(n);
  const long s0 = S.nsolves;
  Vec z(M, 0.0), y(M);
  for (std::size_t i = 0; i < n; ++i) {
    z[i] = 1.0; std::fill(y.begin(), y.end(), 0.0);
    S.solve(B, z.data(), y.data()); R.dinv[i] = y[i]; z[i] = 0.0;
  }
  const Vec coef = fit(B, S, f);
  R.e.resize(n);
  for (std::size_t i = 0; i < n; ++i) R.e[i] = coef[i] / R.dinv[i];
  R.b_hat = slope_reml(coef, f, B.slope());
  R.nsolves = S.nsolves - s0;
  return R;
}

// ---------------------------------------------------------------------------
// 2. Spectral unconditional field and conditional realisations
// ---------------------------------------------------------------------------
// Exponential covariance C exp(-h/a), a >> domain: variogram ~ (C/a) h = b h.
// Frequencies: multivariate Student-t (nu = 1) scaled by 1/a. C = b a.
class SpectralField {
 public:
  // Features drawn from keyed streams of (seed, realisation): identical on every platform.
  SpectralField(double b, double a, int nfeat, uint64_t seed, uint64_t realisation = 0)
      : W_(3 * nfeat), ph_(nfeat), amp_(std::sqrt(2.0 * b * a / nfeat)) {
    for (int m = 0; m < nfeat; ++m) {
      const double g = keyed_normal(seed, realisation, 4, (uint64_t)m);   // chi^2_1 = g^2
      const double s = 1.0 / (a * std::max(std::abs(g), 1e-300));
      for (int j = 0; j < 3; ++j) W_[3 * m + j] = keyed_normal(seed, realisation, 3, 3 * (uint64_t)m + j) * s;
      ph_[m] = kTwoPi * rng_u01(rng_key(seed, realisation, 5, (uint64_t)m));
    }
  }
  double operator()(const Pt& p) const {
    double s = 0;
    for (std::size_t m = 0; m < ph_.size(); ++m)
      s += std::cos(W_[3 * m] * p.x + W_[3 * m + 1] * p.y + W_[3 * m + 2] * p.z + ph_[m]);
    return amp_ * s;
  }
  void eval(const std::vector<Pt>& Y, double* out) const {
#pragma omp parallel for schedule(static)
    for (long k = 0; k < (long)Y.size(); ++k) out[k] = (*this)(Y[k]);
  }
 private:
  Vec W_, ph_; double amp_;
};

struct RealisationOptions {
  int nreal = 200;
  double a_factor = 20.0;     // range of the spectral proxy = a_factor x DATA extent diagonal (query nodes excluded)
  double spectral_range = 0;  // > 0: absolute range used as given (share it across tiles / pit shells)
  int nfeat = 2000;
  uint64_t seed = 0;
  bool keep_fields = false;   // keep all fields (memory: nreal x ngrid x 8 bytes)
  bool keep_masks = false;    // keep inside masks (nreal x ngrid bytes) for drill targeting
  Vec block_tonnes;           // optional (ngrid): volume x density per node -> tonnes per realisation
  // Share of the nugget variance b*tau simulated (iid) at the prediction nodes: 1 = sample support,
  // block variance-reduction factor for blocks, 0 = smooth latent field. See Kilamongo test 13 Dec 2026.
  double target_nugget = 1.0;
  std::vector<uint64_t> node_ids;   // optional stable block IDs keying the target-noise draws (default: index)
  bool boundary_inside = true;      // a node on an exact zero datum (tau = 0) is inside (true) or outside
  double coincide_tol = -1.0;       // < 0: 1e-9 x data extent
};
struct Realisations {
  double spectral_range = 0, domain_ratio = 0;   // range used; extent(data + nodes) / range
  std::size_t hard_nodes = 0, contact_nodes = 0;  // nodes on data (tau = 0), of which on zero contacts
  Vec p_inside, mean_field;
  std::vector<Vec> fields;
  std::vector<std::vector<uint8_t>> masks;
  Vec tonnes;                 // per realisation, if block_tonnes given
};

// Conditioning by kriging: s_c = s* + Z - Z*, Z unconditional (+ nugget noise).
// b is the slope estimate (REML). The operator may be built at unit slope
// when tau is a ratio; the interpolant does not depend on the slope.
inline Realisations conditional_realisations(
    const SaddleOperator& B, Solver& S, const Evaluator& E, const Vec& f,
    const std::vector<Pt>& grid, double b, const RealisationOptions& o) {
  const auto& X = B.points();
  const std::size_t n = B.n(), M = B.size(), G = grid.size();
  if (o.nreal < 1 || o.nfeat < 1 || !(o.a_factor > 0) || !std::isfinite(o.spectral_range) || o.spectral_range < 0 ||
      !std::isfinite(o.target_nugget) || o.target_nugget < 0 || !std::isfinite(b) || !(b > 0))
    throw std::invalid_argument("DeepRBF4 realisations: invalid options (nreal, nfeat, a_factor, spectral_range, target_nugget, slope)");
  if (!o.node_ids.empty() && o.node_ids.size() != G) throw std::invalid_argument("DeepRBF4 realisations: node_ids must have one ID per node");
  if (!o.block_tonnes.empty() && o.block_tonnes.size() != G) throw std::invalid_argument("DeepRBF4 realisations: block_tonnes must have one value per node");
  for (const auto& p : grid)
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) throw std::invalid_argument("DeepRBF4 realisations: non-finite node");
  validate_conditioning(X, f, B.tau(), o.coincide_tol);
  // Spectral range from the data alone (or as given): the query set must not change the simulated model.
  Realisations R;
  const double a = o.spectral_range > 0 ? o.spectral_range : o.a_factor * std::max(extent_diagonal(X), 1e-300);
  std::vector<Pt> all(X); all.insert(all.end(), grid.begin(), grid.end());
  R.spectral_range = a; R.domain_ratio = extent_diagonal(all) / a;
  // Nodes on data with exact interpolation (tau = 0) take the datum: hard ties are not simulated variation.
  std::vector<long> tie(G, -1);
  if (B.tau() == 0.0) {
    const double tol = o.coincide_tol >= 0 ? o.coincide_tol : default_coincide_tol(X);
    std::vector<std::size_t> ox(n); std::iota(ox.begin(), ox.end(), 0);
    std::sort(ox.begin(), ox.end(), [&](std::size_t p, std::size_t q) { return X[p].x < X[q].x; });
    for (std::size_t k = 0; k < G; ++k) {
      auto it = std::lower_bound(ox.begin(), ox.end(), grid[k].x - tol, [&](std::size_t i, double v) { return X[i].x < v; });
      for (; it != ox.end() && X[*it].x <= grid[k].x + tol; ++it)
        if (dist(X[*it], grid[k]) <= tol) { tie[k] = (long)*it; break; }
      if (tie[k] >= 0) { ++R.hard_nodes; if (f[tie[k]] == 0.0) ++R.contact_nodes; }
    }
  }
  const Vec coef0 = fit(B, S, f);
  Vec s_star(G); E.eval(X, coef0.data(), B.slope(), grid, s_star.data());
  R.p_inside.assign(G, 0.0); R.mean_field.assign(G, 0.0);
  Vec rhs(M), x(M), zg(G), zs(G), prev(M, 0.0);
  const double sd_d = B.tau() > 0 ? std::sqrt(b * B.tau()) : 0.0;
  const double sd_t = (o.target_nugget > 0 && B.tau() > 0) ? std::sqrt(o.target_nugget * b * B.tau()) : 0.0;
  for (int r = 0; r < o.nreal; ++r) {
    SpectralField Z(b, a, o.nfeat, o.seed, (uint64_t)r);
    std::fill(rhs.begin(), rhs.end(), 0.0);
    for (std::size_t i = 0; i < n; ++i)
      rhs[i] = Z(X[i]) + (sd_d > 0 ? sd_d * keyed_normal(o.seed, (uint64_t)r, 1, i) : 0.0);
    x = prev;  // warm start from the previous realisation
    checked_solve(B, S, rhs.data(), x.data());
    prev = x;
    Z.eval(grid, zg.data());
    E.eval(X, x.data(), B.slope(), grid, zs.data());
    Vec sc(G);
    std::vector<uint8_t> mk(o.keep_masks ? G : 0);
    double t = 0.0;
    const bool tonn = o.block_tonnes.size() == G;
    for (std::size_t k = 0; k < G; ++k) {
      if (tie[k] >= 0) sc[k] = f[tie[k]];
      else {
        const uint64_t id = o.node_ids.empty() ? (uint64_t)k : o.node_ids[k];
        sc[k] = s_star[k] + zg[k] - zs[k] + (sd_t > 0 ? sd_t * keyed_normal(o.seed, (uint64_t)r, 2, id) : 0.0);
      }
      if (!std::isfinite(sc[k])) throw std::runtime_error("DeepRBF4 realisations: non-finite field at node " + std::to_string(k) + "; run invalidated");
      const bool in = sc[k] < 0.0 || (sc[k] == 0.0 && o.boundary_inside);
      R.p_inside[k] += in;
      R.mean_field[k] += sc[k];
      if (o.keep_masks) mk[k] = in;
      if (tonn && in) t += o.block_tonnes[k];
    }
    if (tonn) R.tonnes.push_back(t);
    if (o.keep_masks) R.masks.push_back(std::move(mk));
    if (o.keep_fields) R.fields.push_back(std::move(sc));
  }
  for (std::size_t k = 0; k < G; ++k) { R.p_inside[k] /= o.nreal; R.mean_field[k] /= o.nreal; }
  return R;
}

// ---------------------------------------------------------------------------
// 3. Learned diffeomorphic warp (forward model; optimisation runs in Python)
// ---------------------------------------------------------------------------
class VelocityWarp {
 public:
  VelocityWarp(int nfeat, double ell, Pt centre, uint64_t seed)
      : nf_(nfeat), Om_(3 * nfeat), ph_(nfeat), c_(centre), th_(3 * 2 * nfeat, 0.0) {
    std::mt19937_64 g(seed);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::uniform_real_distribution<double> U(0.0, kTwoPi);
    for (int m = 0; m < nfeat; ++m) {
      Om_[3 * m] = N01(g) / ell; Om_[3 * m + 1] = N01(g) / ell; Om_[3 * m + 2] = N01(g) / ell;
      ph_[m] = U(g);
    }
  }
  // Explicit features (to reproduce a warp trained in Python exactly):
  // Om row-major (nfeat x 3), ph (nfeat), theta row-major (3 x 2*nfeat).
  VelocityWarp(Vec Om, Vec ph, Vec theta, Pt centre)
      : nf_((int)ph.size()), Om_(std::move(Om)), ph_(std::move(ph)), c_(centre), th_(std::move(theta)) {
    if ((int)Om_.size() != 3 * nf_ || (int)th_.size() != 6 * nf_) throw std::invalid_argument("warp sizes");
  }
  int nparams() const { return 6 * nf_; }
  // theta row-major (3 x 2*nfeat), same layout as the Python reference
  void set(const Vec& theta) { if ((int)theta.size() != nparams()) throw std::invalid_argument("theta size"); th_ = theta; }
  Pt v(const Pt& p) const {
    Pt out{0, 0, 0};
    const double X = p.x - c_.x, Y = p.y - c_.y, Z = p.z - c_.z;
    for (int m = 0; m < nf_; ++m) {
      const double arg = Om_[3 * m] * X + Om_[3 * m + 1] * Y + Om_[3 * m + 2] * Z + ph_[m];
      const double cm = std::cos(arg), sm = std::sin(arg);
      out.x += th_[0 * 2 * nf_ + m] * cm + th_[0 * 2 * nf_ + nf_ + m] * sm;
      out.y += th_[1 * 2 * nf_ + m] * cm + th_[1 * 2 * nf_ + nf_ + m] * sm;
      out.z += th_[2 * 2 * nf_ + m] * cm + th_[2 * 2 * nf_ + nf_ + m] * sm;
    }
    return out;
  }
  double lipschitz() const {
    double L = 0;
    for (int col = 0; col < 2 * nf_; ++col) {
      const int m = col % nf_;
      const double w = std::sqrt(Om_[3 * m] * Om_[3 * m] + Om_[3 * m + 1] * Om_[3 * m + 1] + Om_[3 * m + 2] * Om_[3 * m + 2]);
      const double a = th_[col], b = th_[2 * nf_ + col], c = th_[4 * nf_ + col];
      L += std::sqrt(a * a + b * b + c * c) * w;
    }
    return L;
  }
  int nsteps() const { return std::max(4, int(std::ceil(2.0 * lipschitz())) * 2); }
  Pt operator()(Pt p) const {  // RK4 flow to t = 1
    const int T = nsteps(); const double h = 1.0 / T;
    auto add = [](Pt a, Pt b, double s) { return Pt{a.x + s * b.x, a.y + s * b.y, a.z + s * b.z}; };
    for (int t = 0; t < T; ++t) {
      const Pt k1 = v(p), k2 = v(add(p, k1, 0.5 * h)), k3 = v(add(p, k2, 0.5 * h)), k4 = v(add(p, k3, h));
      p.x += h / 6 * (k1.x + 2 * k2.x + 2 * k3.x + k4.x);
      p.y += h / 6 * (k1.y + 2 * k2.y + 2 * k3.y + k4.y);
      p.z += h / 6 * (k1.z + 2 * k2.z + 2 * k3.z + k4.z);
    }
    return p;
  }
  std::vector<Pt> map(const std::vector<Pt>& X) const {
    std::vector<Pt> U(X.size());
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)X.size(); ++i) U[i] = (*this)(X[i]);
    return U;
  }
  // det of the flow Jacobian by central differences
  Vec jacobian_det(const std::vector<Pt>& X, double eps = 1e-3) const {
    Vec d(X.size());
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)X.size(); ++i) {
      double J[3][3];
      for (int a = 0; a < 3; ++a) {
        Pt p1 = X[i], p0 = X[i];
        (&p1.x)[a] += eps; (&p0.x)[a] -= eps;
        const Pt u1 = (*this)(p1), u0 = (*this)(p0);
        J[0][a] = (u1.x - u0.x) / (2 * eps); J[1][a] = (u1.y - u0.y) / (2 * eps); J[2][a] = (u1.z - u0.z) / (2 * eps);
      }
      d[i] = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
             J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
    }
    return d;
  }
 private:
  int nf_; Vec Om_, ph_; Pt c_; Vec th_;
};

}  // namespace deeprbf4
