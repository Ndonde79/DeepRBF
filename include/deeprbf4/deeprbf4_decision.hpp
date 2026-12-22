// deeprbf4_decision.hpp - DeepRBF 4.0: withheld-hole statistics, slope calibration and the
// decision layer in C++ (ports of deeprbf4_ref.py / deeprbf4_decision.py, verified against them).
//   loho_block        exact leave-one-hole-out residuals (block Rippa), only the columns needed
//   slope_loho        slope from withheld whole holes
//   slope_contacts    slope calibrated on contact positions at withheld holes (implicit geometry)
//   select_holes      greedy drill targeting by cross-fitted ensemble value of information
//   categorical       precedence categorical model (one label per block, no gaps or overlaps)
//   fault_block_id    partition by known fault planes (experimental)
//   adaptive_evaluate octree evaluation near the boundary band, leaf volumes clipped to the box
#pragma once
#include <string>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>

#include "deeprbf4.hpp"

namespace deeprbf4 {

// ---------------------------------------------------------------- small dense helpers
namespace detail {
// solve A x = b (A row-major m x m, copied), partial pivoting
inline Vec dense_solve(std::vector<double> A, Vec b) {
  const std::size_t m = b.size();
  for (std::size_t k = 0; k < m; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < m; ++i) if (std::abs(A[i * m + k]) > std::abs(A[p * m + k])) p = i;
    if (p != k) { for (std::size_t j = 0; j < m; ++j) std::swap(A[k * m + j], A[p * m + j]); std::swap(b[k], b[p]); }
    const double d = A[k * m + k];
    if (d == 0) throw std::runtime_error("dense_solve: singular block");
    for (std::size_t i = k + 1; i < m; ++i) {
      const double l = A[i * m + k] / d;
      for (std::size_t j = k; j < m; ++j) A[i * m + j] -= l * A[k * m + j];
      b[i] -= l * b[k];
    }
  }
  for (std::size_t i = m; i-- > 0;) {
    double s = b[i];
    for (std::size_t j = i + 1; j < m; ++j) s -= A[i * m + j] * b[j];
    b[i] = s / A[i * m + i];
  }
  return b;
}
// inverse of A (m x m) via m solves
inline std::vector<double> dense_inverse(const std::vector<double>& A, std::size_t m) {
  std::vector<double> inv(m * m);
  for (std::size_t c = 0; c < m; ++c) {
    Vec e(m, 0.0); e[c] = 1.0;
    Vec x = dense_solve(A, e);
    for (std::size_t r = 0; r < m; ++r) inv[r * m + c] = x[r];
  }
  return inv;
}
inline std::map<int, std::vector<std::size_t>> group(const std::vector<int>& hole_id) {
  std::map<int, std::vector<std::size_t>> g;
  for (std::size_t i = 0; i < hole_id.size(); ++i) g[hole_id[i]].push_back(i);
  return g;
}
// columns of B^-1 for the given data indices (one solve each, solver/factor reused)
inline std::unordered_map<std::size_t, Vec> inverse_columns(const SaddleOperator& B, Solver& S,
                                                            const std::vector<std::size_t>& cols) {
  std::unordered_map<std::size_t, Vec> out;
  const std::size_t M = B.size();
  Vec e(M, 0.0), x(M);
  for (std::size_t c : cols) {
    std::fill(x.begin(), x.end(), 0.0); e[c] = 1.0;
    S.solve(B, e.data(), x.data()); e[c] = 0.0;
    out[c] = x;
  }
  return out;
}
}  // namespace detail

// ---------------------------------------------------------------- withheld holes
// Exact leave-one-hole-out residuals: e_H = [(B^-1)_HH]^-1 lambda_H. holes empty = all.
inline std::map<int, Vec> loho_block(const SaddleOperator& B, Solver& S, const Vec& f,
                                     const std::vector<int>& hole_id, std::vector<int> holes = {}) {
  auto g = detail::group(hole_id);
  if (holes.empty()) for (auto& kv : g) holes.push_back(kv.first);
  std::vector<std::size_t> cols;
  for (int h : holes) for (auto c : g.at(h)) cols.push_back(c);
  auto Y = detail::inverse_columns(B, S, cols);
  const Vec coef = fit(B, S, f);
  std::map<int, Vec> out;
  for (int h : holes) {
    const auto& H = g.at(h); const std::size_t m = H.size();
    std::vector<double> M(m * m);
    for (std::size_t a = 0; a < m; ++a) for (std::size_t c = 0; c < m; ++c) M[a * m + c] = Y.at(H[c])[H[a]];
    Vec lam(m); for (std::size_t a = 0; a < m; ++a) lam[a] = coef[H[a]];
    out[h] = detail::dense_solve(M, lam);
  }
  return out;
}

namespace detail {
inline std::vector<int> pick_holes(const std::vector<int>& cand, std::size_t max_holes, uint64_t seed) {
  std::vector<int> v(cand);
  if (v.size() > max_holes) {
    std::mt19937_64 g(seed);
    std::shuffle(v.begin(), v.end(), g);
    v.resize(max_holes);
  }
  return v;
}
}  // namespace detail

// Slope from withheld whole holes: b = b_used * sum_H lambda_H^T M_H^-1 lambda_H / sum_H |H|.
inline double slope_loho(const SaddleOperator& B, Solver& S, const Vec& f, const std::vector<int>& hole_id,
                         std::size_t max_holes = 200, uint64_t seed = 0) {
  auto g = detail::group(hole_id);
  std::vector<int> all; for (auto& kv : g) all.push_back(kv.first);
  auto sel = detail::pick_holes(all, max_holes, seed);
  std::vector<std::size_t> cols; for (int h : sel) for (auto c : g.at(h)) cols.push_back(c);
  auto Y = detail::inverse_columns(B, S, cols);
  const Vec coef = fit(B, S, f);
  double num = 0, den = 0;
  for (int h : sel) {
    const auto& H = g.at(h); const std::size_t m = H.size();
    std::vector<double> M(m * m);
    for (std::size_t a = 0; a < m; ++a) for (std::size_t c = 0; c < m; ++c) M[a * m + c] = Y.at(H[c])[H[a]];
    Vec lam(m); for (std::size_t a = 0; a < m; ++a) lam[a] = coef[H[a]];
    Vec z = detail::dense_solve(M, lam);
    for (std::size_t a = 0; a < m; ++a) num += lam[a] * z[a];
    den += double(m);
  }
  return B.slope() * num / den;
}

// Slope calibrated on contacts (|f| <= tol) at withheld holes: b = mean(e_p^2 / [(M_H)^-1]_pp).
// Falls back to slope_loho when there are no contacts.
inline double slope_contacts(const SaddleOperator& B, Solver& S, const Vec& f, const std::vector<int>& hole_id,
                             double tol = 1e-9, std::size_t max_holes = 200, uint64_t seed = 0) {
  auto g = detail::group(hole_id);
  std::vector<int> withc;
  for (auto& kv : g) for (auto c : kv.second) if (std::abs(f[c]) <= tol) { withc.push_back(kv.first); break; }
  if (withc.empty()) return slope_loho(B, S, f, hole_id, max_holes, seed);
  auto sel = detail::pick_holes(withc, max_holes, seed);
  std::vector<std::size_t> cols; for (int h : sel) for (auto c : g.at(h)) cols.push_back(c);
  auto Y = detail::inverse_columns(B, S, cols);
  const Vec coef = fit(B, S, f);
  double sum = 0; std::size_t cnt = 0;
  for (int h : sel) {
    const auto& H = g.at(h); const std::size_t m = H.size();
    std::vector<double> M(m * m);
    for (std::size_t a = 0; a < m; ++a) for (std::size_t c = 0; c < m; ++c) M[a * m + c] = Y.at(H[c])[H[a]];
    Vec lam(m); for (std::size_t a = 0; a < m; ++a) lam[a] = coef[H[a]];
    Vec e = detail::dense_solve(M, lam);
    auto Minv = detail::dense_inverse(M, m);
    for (std::size_t a = 0; a < m; ++a)
      if (std::abs(f[H[a]]) <= tol) { sum += e[a] * e[a] / Minv[a * m + a]; ++cnt; }
  }
  return B.slope() * sum / double(cnt);
}

// ---------------------------------------------------------------- drill targeting
struct Candidate { Pt collar; double azimuth_deg, dip_deg, length; };

inline std::vector<Pt> trace(const Candidate& c, double spacing) {
  const double az = c.azimuth_deg * kTwoPi / 360.0, dp = c.dip_deg * kTwoPi / 360.0;
  const Pt d{std::sin(az) * std::cos(dp), std::cos(az) * std::cos(dp), std::sin(dp)};
  std::vector<Pt> out;
  for (double t = 0.0; t <= c.length + 1e-9; t += spacing)
    out.push_back({c.collar.x + t * d.x, c.collar.y + t * d.y, c.collar.z + t * d.z});
  return out;
}

// nearest grid node within max_dist for each point (uniform hash grid)
inline std::vector<long> nearest_nodes(const std::vector<Pt>& grid, const std::vector<Pt>& P, double max_dist) {
  const double h = std::max(max_dist, 1e-9);
  auto key = [&](long i, long j, long k) {
    return (uint64_t(i + (1 << 20)) << 42) | (uint64_t(j + (1 << 20)) << 21) | uint64_t(k + (1 << 20)); };
  std::unordered_map<uint64_t, std::vector<long>> cells;
  for (std::size_t n = 0; n < grid.size(); ++n)
    cells[key((long)std::floor(grid[n].x / h), (long)std::floor(grid[n].y / h), (long)std::floor(grid[n].z / h))].push_back((long)n);
  std::vector<long> out;
  for (const auto& p : P) {
    const long ci = (long)std::floor(p.x / h), cj = (long)std::floor(p.y / h), ck = (long)std::floor(p.z / h);
    long best = -1; double bd = max_dist;
    for (long a = -1; a <= 1; ++a) for (long b = -1; b <= 1; ++b) for (long c = -1; c <= 1; ++c) {
      auto it = cells.find(key(ci + a, cj + b, ck + c));
      if (it == cells.end()) continue;
      for (long n : it->second) { const double d = dist(p, grid[n]); if (d <= bd) { bd = d; best = n; } }
    }
    if (best >= 0) out.push_back(best);
  }
  return out;
}

// outcome key: binned inside-intercept length and entry depth along the hole
inline std::vector<int64_t> outcome_keys(const std::vector<std::vector<uint8_t>>& masks, const std::vector<long>& idx, int nbins) {
  const std::size_t R = masks.size(), m = idx.size();
  std::vector<int64_t> k(R, 0);
  if (m == 0) return k;
  for (std::size_t r = 0; r < R; ++r) {
    std::size_t len = 0, first = m;
    for (std::size_t j = 0; j < m; ++j) if (masks[r][idx[j]]) { ++len; if (first == m) first = j; }
    const int64_t lb = std::min<int64_t>(int64_t(len * nbins) / int64_t(std::max<std::size_t>(m, 1)), nbins - 1);
    const int64_t fb = std::min<int64_t>(int64_t(first * nbins) / int64_t(m + 1), nbins);
    k[r] = lb * (nbins + 1) + fb;
  }
  return k;
}

// cross-fitted expected conditional variance of T given the keys (2 halves, seeded)
inline double crossfit_ms(const Vec& T, const std::vector<int64_t>& keys, uint64_t seed = 0) {
  const std::size_t R = T.size();
  std::vector<std::size_t> perm(R); std::iota(perm.begin(), perm.end(), 0);
  std::mt19937_64 g(seed); std::shuffle(perm.begin(), perm.end(), g);
  std::vector<std::size_t> A(perm.begin(), perm.begin() + R / 2), Bv(perm.begin() + R / 2, perm.end());
  double se = 0;
  for (int pass = 0; pass < 2; ++pass) {
    const auto& fitp = pass == 0 ? A : Bv; const auto& tst = pass == 0 ? Bv : A;
    std::unordered_map<int64_t, std::pair<double, std::size_t>> mean;
    double mu = 0;
    for (auto i : fitp) { auto& m = mean[keys[i]]; m.first += T[i]; ++m.second; mu += T[i]; }
    mu /= double(std::max<std::size_t>(fitp.size(), 1));
    for (auto i : tst) {
      auto it = mean.find(keys[i]);
      const double p = it == mean.end() ? mu : it->second.first / double(it->second.second);
      se += (T[i] - p) * (T[i] - p);
    }
  }
  return se / double(R);
}

struct TargetingResult { std::vector<int> order; Vec gain, gain_frac, p_hit; };

// Greedy selection by cross-fitted value of information on tonnage. masks: R x N (inside), block_tonnes: N.
inline TargetingResult select_holes(const std::vector<std::vector<uint8_t>>& masks, const std::vector<Pt>& grid,
                                    const std::vector<Candidate>& cands, int k, double spacing, double max_dist,
                                    const Vec& block_tonnes, int nbins = 4) {
  const std::size_t R = masks.size(), N = grid.size();
  Vec T(R, 0.0);
  for (std::size_t r = 0; r < R; ++r) for (std::size_t n = 0; n < N; ++n) if (masks[r][n]) T[r] += block_tonnes[n];
  const double var0 = crossfit_ms(T, std::vector<int64_t>(R, 0));
  std::vector<std::vector<long>> idx(cands.size());
  std::vector<std::vector<int64_t>> keys(cands.size());
  TargetingResult res; res.p_hit.assign(cands.size(), 0.0);
#pragma omp parallel for schedule(dynamic)
  for (long c = 0; c < (long)cands.size(); ++c) {
    idx[c] = nearest_nodes(grid, trace(cands[c], spacing), max_dist);
    keys[c] = outcome_keys(masks, idx[c], nbins);
    std::size_t hit = 0;
    for (std::size_t r = 0; r < R; ++r) { for (long n : idx[c]) if (masks[r][n]) { ++hit; break; } }
    res.p_hit[c] = double(hit) / double(R);
  }
  std::vector<int64_t> joint(R, 0);
  double cur = var0;
  std::set<int> used;
  for (int step = 0; step < k && step < (int)cands.size(); ++step) {
    int best = -1; double best_ms = 1e300; std::vector<int64_t> best_key;
    for (std::size_t c = 0; c < cands.size(); ++c) {
      if (used.count((int)c)) continue;
      std::vector<int64_t> jk(R);
      for (std::size_t r = 0; r < R; ++r) jk[r] = joint[r] * 1000003LL + keys[c][r];
      const double ms = crossfit_ms(T, jk);
      if (ms < best_ms) { best_ms = ms; best = (int)c; best_key = jk; }
    }
    if (best < 0 || best_ms >= cur) break;
    used.insert(best); res.order.push_back(best);
    res.gain.push_back(cur - best_ms); cur = best_ms;
    res.gain_frac.push_back(var0 > 0 ? 1.0 - cur / var0 : 0.0);
    std::map<int64_t, int64_t> relabel;    // compress joint keys
    for (std::size_t r = 0; r < R; ++r) { auto it = relabel.emplace(best_key[r], (int64_t)relabel.size()).first; joint[r] = it->second; }
  }
  return res;
}

// ---------------------------------------------------------------- probability recalibration
// Monotone map learned from withheld-hole predictions (pool-adjacent-violators, minimum block size).
struct IsotonicMap {
  Vec x, y;
  // 4.0.1: equal predictions are pooled into one block before PAV, so the map does not depend on the order of
  // tied inputs (4.0.0: at p = 0.5 with 20 positive and 20 negative labels the map gave 0.0 or 0.5 by order).
  static IsotonicMap fit(const Vec& p, const Vec& obs, double min_block = 20) {
    if (p.size() != obs.size()) throw std::invalid_argument("isotonic: p and obs sizes differ");
    for (std::size_t i = 0; i < p.size(); ++i)
      if (!std::isfinite(p[i]) || !std::isfinite(obs[i])) throw std::invalid_argument("isotonic: non-finite input");
    std::vector<std::size_t> o(p.size()); std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](std::size_t a, std::size_t b) { return p[a] < p[b]; });
    Vec vals, wts, ups;
    for (std::size_t s0 = 0; s0 < o.size();) {
      std::size_t s1 = s0; double sum = 0;
      while (s1 < o.size() && p[o[s1]] == p[o[s0]]) sum += obs[o[s1++]];
      vals.push_back(sum / double(s1 - s0)); wts.push_back(double(s1 - s0)); ups.push_back(p[o[s0]]);
      s0 = s1;
      while (vals.size() > 1 && (vals[vals.size() - 2] > vals.back() || wts[wts.size() - 2] < min_block)) {
        const std::size_t k = vals.size() - 2;
        const double w = wts[k] + wts[k + 1], v = (vals[k] * wts[k] + vals[k + 1] * wts[k + 1]) / w;
        vals[k] = v; wts[k] = w; ups[k] = ups[k + 1];
        vals.pop_back(); wts.pop_back(); ups.pop_back();
      }
    }
    return IsotonicMap{ups, vals};
  }
  double operator()(double q) const {
    auto it = std::lower_bound(x.begin(), x.end(), q);
    std::size_t i = std::min<std::size_t>(it - x.begin(), y.size() - 1);
    return y[i];
  }
};

// ---------------------------------------------------------------- domains and faults
// inside_by_domain[d][n]; precedence: youngest/cross-cutting first. Label d+1, 0 = background.
inline std::vector<int16_t> categorical(const std::vector<std::vector<uint8_t>>& inside_by_domain,
                                        const std::vector<int>& precedence) {
  const std::size_t N = inside_by_domain.empty() ? 0 : inside_by_domain[0].size();
  std::vector<int16_t> lab(N, 0);
  for (std::size_t n = 0; n < N; ++n)
    for (int d : precedence) if (inside_by_domain[d][n]) { lab[n] = int16_t(d + 1); break; }
  return lab;
}

struct PlaneFault { Pt point, normal; };
inline std::vector<int64_t> fault_block_id(const std::vector<PlaneFault>& faults, const std::vector<Pt>& P) {
  std::vector<int64_t> code(P.size(), 0);
  for (std::size_t i = 0; i < P.size(); ++i)
    for (std::size_t j = 0; j < faults.size(); ++j) {
      const auto& F = faults[j];
      const double s = (P[i].x - F.point.x) * F.normal.x + (P[i].y - F.point.y) * F.normal.y + (P[i].z - F.point.z) * F.normal.z;
      if (s > 0) code[i] |= (int64_t(1) << j);
    }
  return code;
}

// ---------------------------------------------------------------- octree
struct OctreeResult { std::vector<Pt> centres; Vec sizes, values, volumes; long n_evals = 0; };

// fun(points) -> values. Cells are boxes clipped to [lo, hi]; the field is evaluated at the centre of each CLIPPED
// cell, and a cell is split while |value| <= band + lipschitz * half its clipped diagonal. lipschitz bounds |grad|
// (1 for signed-distance-like fields; supply it for other fields). 4.0.1: 4.0.0 evaluated unclipped cube centres,
// which could lie outside the box (x limits 0 to 1.1: a centre at 1.5; a plane at x = 1.2 gave 1.0 of 1.1 inside).
inline OctreeResult adaptive_evaluate(const std::function<Vec(const std::vector<Pt>&)>& fun, Pt lo, Pt hi,
                                      double base, int levels, double band, double lipschitz = 1.0) {
  if (!(base > 0) || levels < 0 || !(band >= 0) || !(lipschitz > 0) || !(hi.x > lo.x && hi.y > lo.y && hi.z > lo.z))
    throw std::invalid_argument("adaptive_evaluate: need base > 0, levels >= 0, band >= 0, lipschitz > 0 and hi > lo");
  OctreeResult out;
  const long nx = (long)std::ceil((hi.x - lo.x) / base), ny = (long)std::ceil((hi.y - lo.y) / base),
             nz = (long)std::ceil((hi.z - lo.z) / base);
  struct Box { Pt a, b; double edge; };
  std::vector<Box> B;
  for (long i = 0; i < nx; ++i) for (long j = 0; j < ny; ++j) for (long k = 0; k < nz; ++k) {
    const Pt a{lo.x + base * i, lo.y + base * j, lo.z + base * k};
    B.push_back({a, {std::min(a.x + base, hi.x), std::min(a.y + base, hi.y), std::min(a.z + base, hi.z)}, base});
  }
  auto centre = [](const Box& q) { return Pt{(q.a.x + q.b.x) / 2, (q.a.y + q.b.y) / 2, (q.a.z + q.b.z) / 2}; };
  for (int lev = 0; lev <= levels && !B.empty(); ++lev) {
    std::vector<Pt> C(B.size()); for (std::size_t q = 0; q < B.size(); ++q) C[q] = centre(B[q]);
    Vec v = fun(C); out.n_evals += (long)C.size();
    if (v.size() != C.size()) throw std::invalid_argument("adaptive_evaluate: fun returned the wrong number of values");
    std::vector<Box> Bn;
    for (std::size_t q = 0; q < B.size(); ++q) {
      if (!std::isfinite(v[q])) throw std::runtime_error("adaptive_evaluate: non-finite field value");
      const Box& c = B[q];
      const double hd = 0.5 * dist(c.a, c.b);
      if (lev < levels && std::abs(v[q]) <= band + lipschitz * hd) {
        const Pt m = C[q];
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) for (int d = 0; d < 2; ++d)
          Bn.push_back({{a ? m.x : c.a.x, b ? m.y : c.a.y, d ? m.z : c.a.z}, {a ? c.b.x : m.x, b ? c.b.y : m.y, d ? c.b.z : m.z}, c.edge / 2});
      } else {
        out.centres.push_back(C[q]); out.sizes.push_back(c.edge); out.values.push_back(v[q]);
        out.volumes.push_back((c.b.x - c.a.x) * (c.b.y - c.a.y) * (c.b.z - c.a.z));
      }
    }
    B.swap(Bn);
  }
  return out;
}

}  // namespace deeprbf4
