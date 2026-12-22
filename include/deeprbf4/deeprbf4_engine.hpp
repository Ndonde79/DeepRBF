// deeprbf4_engine.hpp - adapters binding the DeepRBF 4.0 core to the DeepRBF 3.5 engine.
//
// Convention bridge (verified by tests/test_deeprbf4_engine.cpp):
//   engine "linear" kernel phi(r) = r, system [[R - tau I, P],[P^T, 0]] (signed regularisation for CPD order 1)
//   4.0 core generalised covariance K(r) = -r, system B = [[K + tau I, P],[P^T, 0]] = [[-(R - tau I), P],[P^T, 0]]
//   For a right-hand side [f; 0]:  engine weights (lambda', c)  =>  4.0 coefficients (-lambda', c).
#pragma once
#include <array>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "deeprbf/operator.hpp"
#include "deeprbf/rbf_model.hpp"
#include "deeprbf4/deeprbf4.hpp"

namespace deeprbf4 {
namespace engine {

inline std::vector<std::array<double, 3>> to_engine(const std::vector<Pt>& X) {
  std::vector<std::array<double, 3>> out(X.size());
  for (std::size_t i = 0; i < X.size(); ++i) out[i] = {X[i].x, X[i].y, X[i].z};
  return out;
}

// y = B x using the engine's matrix-free operator (direct OpenMP, or H-matrix/ACA when requested).
class EngineSaddle final : public SaddleOperator {
 public:
  EngineSaddle(std::vector<Pt> X, double tau, bool use_hmatrix = false)
      : X_(std::move(X)), tau_(tau), op_(to_engine(X_), make_cfg(tau, use_hmatrix)) {}
  std::size_t n() const override { return X_.size(); }
  const std::vector<Pt>& points() const override { return X_; }
  double slope() const override { return 1.0; }
  double tau() const override { return tau_; }
  std::string backend() const { return op_.backend_name(); }
  void apply(const double* x, double* y) const override {
    const std::size_t N = X_.size();
    std::vector<double> xs(x, x + N), ys(N, 0.0);
    op_.apply(xs, ys);  // (R - tau I) x
    for (std::size_t i = 0; i < N; ++i)
      y[i] = -ys[i] + x[N] + X_[i].x * x[N + 1] + X_[i].y * x[N + 2] + X_[i].z * x[N + 3];
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (std::size_t j = 0; j < N; ++j) { s0 += x[j]; s1 += X_[j].x * x[j]; s2 += X_[j].y * x[j]; s3 += X_[j].z * x[j]; }
    y[N] = s0; y[N + 1] = s1; y[N + 2] = s2; y[N + 3] = s3;
  }
 private:
  static deeprbf::RBFOperatorConfig make_cfg(double tau, bool hm) {
    deeprbf::RBFOperatorConfig c;
    c.kernel = "linear"; c.epsilon = 1.0; c.regularization = -tau;  // signed for CPD order 1
    c.prefer_scalfmm = false;  // the engine's ScalFMM backend is Gaussian-only
    c.use_hmatrix = hm;
    return c;
  }
  std::vector<Pt> X_;
  double tau_;
  deeprbf::RBFMatrixFreeOperator op_;
};

// Solves B x = [f; 0] through the engine's production fit path (dense MKL up to the dense
// limit, otherwise GMRES with the two-level DDM preconditioner and the H-matrix product).
// Every right-hand side used by the 4.0 core has zero drift rows; anything else is refused.
// Cost note: the engine refactorises on every call; factor reuse is a planned engine change.
class EngineRefitSolver final : public Solver {
 public:
  explicit EngineRefitSolver(std::vector<Pt> X, double tau)
      : centers_(to_engine(X)), tau_(tau) {}
  void solve(const SaddleOperator& B, const double* rhs, double* x) override {
    ++nsolves;
    const std::size_t N = B.n();
    for (int k = 0; k < kDrift; ++k)
      if (rhs[N + k] != 0.0) throw std::invalid_argument("EngineRefitSolver: drift rows of the RHS must be zero");
    deeprbf::NativeExactRBFImplicitModel m("linear", 1.0, tau_);
    m.set_drift("linear");
    m.fit(centers_, std::vector<double>(rhs, rhs + N));
    const auto& w = m.weights();
    if (w.size() != N + kDrift) throw std::runtime_error("EngineRefitSolver: unexpected weight count");
    for (std::size_t i = 0; i < N; ++i) x[i] = -w[i];
    for (int k = 0; k < kDrift; ++k) x[N + k] = w[N + k];
    last_backend = m.solver_backend();
  }
  std::string last_backend;
 private:
  std::vector<std::array<double, 3>> centers_;
  double tau_;
};

// Factor once, solve many: Eigen partial-pivot LU of the full saddle matrix (same library the
// engine's dense path uses). Memory 8 (n+4)^2 bytes: 0.5 GB at n = 8000.
class EigenFactorSolver final : public Solver {
 public:
  explicit EigenFactorSolver(const std::vector<Pt>& X, double tau) : N_(X.size()) {
    const Eigen::Index M = (Eigen::Index)N_ + kDrift;
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(M, M);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)N_; ++i) {
      for (std::size_t j = 0; j < N_; ++j) A(i, j) = -dist(X[i], X[j]);
      A(i, i) += tau;
      A(i, N_) = 1.0; A(i, N_ + 1) = X[i].x; A(i, N_ + 2) = X[i].y; A(i, N_ + 3) = X[i].z;
      A(N_, i) = 1.0; A(N_ + 1, i) = X[i].x; A(N_ + 2, i) = X[i].y; A(N_ + 3, i) = X[i].z;
    }
    lu_.compute(A);
  }
  void solve(const SaddleOperator&, const double* rhs, double* x) override {
    ++nsolves;
    const Eigen::Index M = (Eigen::Index)N_ + kDrift;
    Eigen::Map<const Eigen::VectorXd> b(rhs, M);
    Eigen::Map<Eigen::VectorXd>(x, M) = lu_.solve(b);
  }
 private:
  std::size_t N_;
  Eigen::PartialPivLU<Eigen::MatrixXd> lu_;
};

// Choose the solver: factor-once Eigen LU up to `factor_once_limit` points (default: the engine's
// dense limit, 8000), the engine's iterative production path (DDM + H-matrix) above it.
struct SolverChoice { std::unique_ptr<Solver> solver; std::string name; };
inline SolverChoice choose_solver(const std::vector<Pt>& X, double tau,
                                  std::size_t factor_once_limit = 8000) {
  SolverChoice c;
  if (X.size() <= factor_once_limit) { c.solver = std::make_unique<EigenFactorSolver>(X, tau); c.name = "eigen_lu_factor_once"; }
  else { c.solver = std::make_unique<EngineRefitSolver>(X, tau); c.name = "engine_iterative_refit"; }
  return c;
}

}  // namespace engine
}  // namespace deeprbf4
