// deeprbf4_bindings.cpp - DeepRBF 4.0 functions as the submodule deeprbf_recovered.v4.
// Always built into the engine since 4.0.0; the public Python face is deeprbf.uncertainty and deeprbf.evaluate.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "deeprbf4/deeprbf4_engine.hpp"
#include "deeprbf4/deeprbf4_decision.hpp"

namespace py = pybind11;
using namespace deeprbf4;
using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {
std::vector<Pt> to_pts(const Arr& a) {
  if (a.ndim() != 2 || a.shape(1) != 3) throw std::invalid_argument("points must be an (n, 3) array");
  std::vector<Pt> P(a.shape(0));
  auto r = a.unchecked<2>();
  for (py::ssize_t i = 0; i < a.shape(0); ++i) P[i] = {r(i, 0), r(i, 1), r(i, 2)};
  return P;
}
Vec to_vec(const Arr& a) { return Vec(a.data(), a.data() + a.size()); }
// 4.0.1: binding-side checks before any index or callback is used (system audit, release criterion 1).
void require(bool ok, const std::string& msg) { if (!ok) throw std::invalid_argument(msg); }
void require_finite(const Vec& v, const char* what) {
  for (double x : v) require(std::isfinite(x), std::string(what) + " must be finite");
}
void require_finite(const std::vector<Pt>& P, const char* what) {
  for (const auto& p : P) require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z), std::string(what) + " must be finite");
}
Arr from_vec(const Vec& v) { Arr a(v.size()); std::copy(v.begin(), v.end(), a.mutable_data()); return a; }
}  // namespace

void bind_deeprbf4(py::module_& parent) {
  auto m = parent.def_submodule("v4", "DeepRBF 4.0: fast LOO, conditional shell realisations, diffeomorphic warp");

  m.def("loo", [](Arr X, Arr f, double tau, const std::string& method, double radius, std::size_t factor_once_limit) {
        const auto P = to_pts(X); const Vec fv = to_vec(f);
        if (fv.size() != P.size()) throw std::invalid_argument("X and f sizes differ");
        validate_conditioning(P, fv, tau);
        engine::EngineSaddle B(P, tau);
        auto ch = engine::choose_solver(P, tau, factor_once_limit);
        LOOResult R;
        {
          py::gil_scoped_release nogil;
          if (method == "exact") R = loo_exact(B, *ch.solver, fv);
          else if (method == "probing") {
            if (!(radius > 0)) throw std::invalid_argument("probing needs radius > 0");
            R = loo_probing(B, *ch.solver, fv, radius);
          } else throw std::invalid_argument("method must be 'exact' or 'probing'");
        }
        py::dict d;
        d["e"] = from_vec(R.e); d["dinv"] = from_vec(R.dinv); d["b_hat"] = R.b_hat;
        d["nsolves"] = R.nsolves; d["solver"] = ch.name;
        return d;
      }, py::arg("X"), py::arg("f"), py::arg("tau") = 0.0, py::arg("method") = "probing",
      py::arg("radius") = 0.0, py::arg("factor_once_limit") = 8000,
      "Leave-one-out residuals (Rippa) with the REML slope; kernel -r, linear drift, nugget ratio tau.");

  m.def("realisations", [](Arr X, Arr f, Arr grid, double b, double tau, int nreal, uint64_t seed,
                           int nfeat, double a_factor, bool keep_masks, py::object block_tonnes,
                           std::size_t factor_once_limit, double target_nugget, double spectral_range,
                           py::object node_ids, bool boundary_inside, double coincide_tol) {
        const auto P = to_pts(X); const auto G = to_pts(grid); const Vec fv = to_vec(f);
        if (fv.size() != P.size()) throw std::invalid_argument("X and f sizes differ");
        validate_conditioning(P, fv, tau, coincide_tol);       // before any factorisation
        engine::EngineSaddle B(P, tau);
        auto ch = engine::choose_solver(P, tau, factor_once_limit);
        DirectEvaluator E;
        RealisationOptions o; o.nreal = nreal; o.seed = seed; o.nfeat = nfeat; o.a_factor = a_factor;
        o.keep_masks = keep_masks; o.target_nugget = target_nugget; o.spectral_range = spectral_range;
        o.boundary_inside = boundary_inside; o.coincide_tol = coincide_tol;
        if (!block_tonnes.is_none()) o.block_tonnes = to_vec(block_tonnes.cast<Arr>());
        if (!o.block_tonnes.empty() && o.block_tonnes.size() != G.size())
          throw std::invalid_argument("block_tonnes must have one value per grid node");
        if (!node_ids.is_none()) {
          auto ids = node_ids.cast<py::array_t<uint64_t, py::array::c_style | py::array::forcecast>>();
          o.node_ids.assign(ids.data(), ids.data() + ids.size());
        }
        Realisations R;
        {
          py::gil_scoped_release nogil;
          R = conditional_realisations(B, *ch.solver, E, fv, G, b, o);
        }
        py::dict d;
        d["p_inside"] = from_vec(R.p_inside); d["mean_field"] = from_vec(R.mean_field);
        d["solver"] = ch.name; d["spectral_range"] = R.spectral_range; d["domain_ratio"] = R.domain_ratio;
        d["hard_nodes"] = R.hard_nodes; d["contact_nodes"] = R.contact_nodes;
        if (keep_masks) {
          py::array_t<bool> Mk({(py::ssize_t)R.masks.size(), (py::ssize_t)G.size()});
          auto w = Mk.mutable_unchecked<2>();
          for (std::size_t r = 0; r < R.masks.size(); ++r)
            for (std::size_t k = 0; k < G.size(); ++k) w(r, k) = R.masks[r][k] != 0;
          d["masks"] = Mk;
        }
        if (!R.tonnes.empty()) d["tonnes"] = from_vec(R.tonnes);
        return d;
      }, py::arg("X"), py::arg("f"), py::arg("grid"), py::arg("b"), py::arg("tau") = 0.0,
      py::arg("nreal") = 200, py::arg("seed") = 0, py::arg("nfeat") = 2000, py::arg("a_factor") = 20.0,
      py::arg("keep_masks") = false, py::arg("block_tonnes") = py::none(), py::arg("factor_once_limit") = 8000,
      py::arg("target_nugget") = 1.0, py::arg("spectral_range") = 0.0, py::arg("node_ids") = py::none(),
      py::arg("boundary_inside") = true, py::arg("coincide_tol") = -1.0,
      "Conditional realisations by kriging; P(inside) per node, optional masks and tonnes per realisation. "
      "Invalid conditioning (collocated data with tau = 0, coplanar data, non-finite values) raises; a failed solve "
      "raises instead of returning zero probability.");

  m.def("validate_conditioning", [](Arr X, Arr f, double tau, double coincide_tol) {
        const auto P = to_pts(X); const Vec fv = to_vec(f);
        const auto r = validate_conditioning(P, fv, tau, coincide_tol);
        py::dict d; d["n"] = r.n; d["collocated_pairs"] = r.collocated_pairs; d["drift_min_pivot"] = r.drift_min_pivot; return d;
      }, py::arg("X"), py::arg("f"), py::arg("tau") = 0.0, py::arg("coincide_tol") = -1.0);

  m.def("interpolate", [](Arr X, Arr f, Arr grid, double tau, std::size_t factor_once_limit) {
        const auto P = to_pts(X); const auto G = to_pts(grid); const Vec fv = to_vec(f);
        if (fv.size() != P.size()) throw std::invalid_argument("X and f sizes differ");
        validate_conditioning(P, fv, tau);
        engine::EngineSaddle B(P, tau);
        auto ch = engine::choose_solver(P, tau, factor_once_limit);
        DirectEvaluator E;
        Vec out(G.size());
        {
          py::gil_scoped_release nogil;
          const Vec coef = fit(B, *ch.solver, fv);
          E.eval(P, coef.data(), B.slope(), G, out.data());
        }
        return from_vec(out);
      }, py::arg("X"), py::arg("f"), py::arg("grid"), py::arg("tau") = 0.0, py::arg("factor_once_limit") = 8000,
      "Deterministic interpolant (kernel -r, linear drift, nugget ratio tau) evaluated at grid nodes.");

  py::class_<VelocityWarp>(m, "VelocityWarp")
      .def(py::init([](Arr Om, Arr ph, Arr theta, Arr centre) {
             auto c = to_vec(centre);
             if (c.size() != 3) throw std::invalid_argument("centre must have 3 values");
             return VelocityWarp(to_vec(Om), to_vec(ph), to_vec(theta), Pt{c[0], c[1], c[2]});
           }), py::arg("Om"), py::arg("ph"), py::arg("theta"), py::arg("centre"))
      .def("map", [](const VelocityWarp& W, Arr X) {
             auto U = W.map(to_pts(X));
             Arr out({(py::ssize_t)U.size(), (py::ssize_t)3});
             auto w = out.mutable_unchecked<2>();
             for (std::size_t i = 0; i < U.size(); ++i) { w(i, 0) = U[i].x; w(i, 1) = U[i].y; w(i, 2) = U[i].z; }
             return out;
           })
      .def("jacobian_det", [](const VelocityWarp& W, Arr X) { return from_vec(W.jacobian_det(to_pts(X))); })
      .def("lipschitz", &VelocityWarp::lipschitz);


  // ---- withheld holes, slope calibration, decision layer (same API as the standalone module)
  auto mk_solver = [](const std::vector<Pt>& P, double tau) { return engine::choose_solver(P, tau); };
  m.def("loho", [mk_solver](Arr X, Arr f, std::vector<int> hole_id, double tau, std::vector<int> holes) {
        auto P = to_pts(X); validate_conditioning(P, to_vec(f), tau); engine::EngineSaddle B(P, tau); auto ch = mk_solver(P, tau);
        std::map<int, Vec> r; { py::gil_scoped_release nogil; r = loho_block(B, *ch.solver, to_vec(f), hole_id, holes); }
        py::dict d; for (auto& kv : r) d[py::int_(kv.first)] = from_vec(kv.second); return d;
      }, py::arg("X"), py::arg("f"), py::arg("hole_id"), py::arg("tau") = 0.0, py::arg("holes") = std::vector<int>{});
  m.def("slope_loho", [mk_solver](Arr X, Arr f, std::vector<int> hole_id, double tau, std::size_t max_holes, uint64_t seed) {
        auto P = to_pts(X); validate_conditioning(P, to_vec(f), tau); engine::EngineSaddle B(P, tau); auto ch = mk_solver(P, tau);
        py::gil_scoped_release nogil; return slope_loho(B, *ch.solver, to_vec(f), hole_id, max_holes, seed);
      }, py::arg("X"), py::arg("f"), py::arg("hole_id"), py::arg("tau") = 0.0, py::arg("max_holes") = 200, py::arg("seed") = 0);
  m.def("slope_contacts", [mk_solver](Arr X, Arr f, std::vector<int> hole_id, double tau, double tol, std::size_t max_holes, uint64_t seed) {
        auto P = to_pts(X); validate_conditioning(P, to_vec(f), tau); engine::EngineSaddle B(P, tau); auto ch = mk_solver(P, tau);
        py::gil_scoped_release nogil; return slope_contacts(B, *ch.solver, to_vec(f), hole_id, tol, max_holes, seed);
      }, py::arg("X"), py::arg("f"), py::arg("hole_id"), py::arg("tau") = 0.0, py::arg("tol") = 1e-9,
      py::arg("max_holes") = 200, py::arg("seed") = 0);
  m.def("select_holes", [](py::array_t<bool> masks, Arr grid, Arr collars, Arr az, Arr dip, Arr length, int k,
                           double spacing, double max_dist, Arr block_tonnes, int nbins) {
        require(masks.ndim() == 2, "masks must be (realisations, nodes)");
        auto M = masks.unchecked<2>();
        auto G0 = to_pts(grid); auto bt0 = to_vec(block_tonnes);
        require(M.shape(0) >= 2, "select_holes needs at least two realisations");
        require((std::size_t)M.shape(1) == G0.size(), "masks columns must equal grid nodes");
        require(bt0.size() == G0.size(), "block_tonnes must have one value per grid node");
        require_finite(G0, "grid"); require_finite(bt0, "block_tonnes");
        for (double t : bt0) require(t >= 0, "block_tonnes must be >= 0");
        std::vector<std::vector<uint8_t>> mkv(M.shape(0), std::vector<uint8_t>(M.shape(1)));
        for (py::ssize_t r = 0; r < M.shape(0); ++r) for (py::ssize_t n = 0; n < M.shape(1); ++n) mkv[r][n] = M(r, n);
        auto C = to_pts(collars); auto A = to_vec(az), D = to_vec(dip), L = to_vec(length);
        require(A.size() == C.size() && D.size() == C.size() && L.size() == C.size(), "one azimuth, dip and length per collar");
        require_finite(C, "collars"); require_finite(A, "azimuth"); require_finite(D, "dip"); require_finite(L, "length");
        for (double l : L) require(l > 0, "hole lengths must be > 0");
        require(std::isfinite(spacing) && spacing > 0, "trace spacing must be > 0");
        for (double l : L) require(spacing <= l, "trace spacing exceeds a hole length");
        require(std::isfinite(max_dist) && max_dist > 0, "max_dist must be > 0");
        require(k >= 1, "k must be >= 1"); require(nbins >= 1 && nbins <= 64, "nbins must be in [1, 64]");
        std::vector<Candidate> cands; for (std::size_t i = 0; i < C.size(); ++i) cands.push_back({C[i], A[i], D[i], L[i]});
        TargetingResult res; auto G = to_pts(grid); auto bt = to_vec(block_tonnes);
        { py::gil_scoped_release nogil; res = select_holes(mkv, G, cands, k, spacing, max_dist, bt, nbins); }
        py::dict d; d["order"] = res.order; d["gain"] = from_vec(res.gain); d["gain_frac"] = from_vec(res.gain_frac);
        d["p_hit"] = from_vec(res.p_hit); return d;
      }, py::arg("masks"), py::arg("grid"), py::arg("collars"), py::arg("azimuth"), py::arg("dip"), py::arg("length"),
      py::arg("k"), py::arg("spacing"), py::arg("max_dist"), py::arg("block_tonnes"), py::arg("nbins") = 4);
  m.def("isotonic_fit_apply", [](Arr p_withheld, Arr y_withheld, Arr p_apply, double min_block) {
        auto M = IsotonicMap::fit(to_vec(p_withheld), to_vec(y_withheld), min_block);
        Vec q = to_vec(p_apply), out(q.size()); for (std::size_t i = 0; i < q.size(); ++i) out[i] = M(q[i]);
        return from_vec(out);
      }, py::arg("p_withheld"), py::arg("y_withheld"), py::arg("p_apply"), py::arg("min_block") = 20.0);
  m.def("categorical", [](std::vector<py::array_t<bool>> inside, std::vector<int> precedence) {
        std::vector<std::vector<uint8_t>> in;
        for (auto& a : inside) {
          require(a.ndim() == 1, "each domain mask must be one-dimensional");
          auto u = a.unchecked<1>(); std::vector<uint8_t> v(u.shape(0)); for (py::ssize_t i = 0; i < u.shape(0); ++i) v[i] = u(i); in.push_back(v);
          require(in.back().size() == in.front().size(), "domain masks must have the same length");
        }
        require(in.size() < 32767, "too many domains");
        std::vector<int> seen(in.size(), 0);
        for (int d : precedence) { require(d >= 0 && (std::size_t)d < in.size(), "precedence index out of range"); require(!seen[d]++, "precedence repeats a domain"); }
        auto lab = categorical(in, precedence); return py::array_t<int16_t>(lab.size(), lab.data());
      }, py::arg("inside_by_domain"), py::arg("precedence"));
  m.def("fault_block_id", [](Arr points, Arr fault_points, Arr fault_normals) {
        auto P = to_pts(points), FP = to_pts(fault_points), FN = to_pts(fault_normals);
        require(FP.size() == FN.size(), "one normal per fault point"); require(FP.size() <= 63, "at most 63 faults (64-bit block code)");
        require_finite(P, "points"); require_finite(FP, "fault_points"); require_finite(FN, "fault_normals");
        for (const auto& n : FN) require(n.x * n.x + n.y * n.y + n.z * n.z > 0, "fault normals must be non-zero");
        std::vector<PlaneFault> F; for (std::size_t i = 0; i < FP.size(); ++i) F.push_back({FP[i], FN[i]});
        auto c = fault_block_id(F, P); return py::array_t<int64_t>(c.size(), c.data());
      }, py::arg("points"), py::arg("fault_points"), py::arg("fault_normals"));
  m.def("adaptive_evaluate", [](py::function fun, Arr lo, Arr hi, double base, int levels, double band, double lipschitz) {
        auto l = to_vec(lo), h = to_vec(hi);
        require(l.size() == 3 && h.size() == 3, "lo and hi must have three values"); require_finite(l, "lo"); require_finite(h, "hi");
        auto cb = [&](const std::vector<Pt>& P) {
          Arr a({(py::ssize_t)P.size(), (py::ssize_t)3}); auto w = a.mutable_unchecked<2>();
          for (std::size_t i = 0; i < P.size(); ++i) { w(i, 0) = P[i].x; w(i, 1) = P[i].y; w(i, 2) = P[i].z; }
          Vec out = to_vec(fun(a).cast<Arr>());
          require(out.size() == P.size(), "adaptive_evaluate: fun must return one value per point");
          return out;
        };
        auto r = adaptive_evaluate(cb, Pt{l[0], l[1], l[2]}, Pt{h[0], h[1], h[2]}, base, levels, band, lipschitz);
        Arr C({(py::ssize_t)r.centres.size(), (py::ssize_t)3}); auto w = C.mutable_unchecked<2>();
        for (std::size_t i = 0; i < r.centres.size(); ++i) { w(i, 0) = r.centres[i].x; w(i, 1) = r.centres[i].y; w(i, 2) = r.centres[i].z; }
        py::dict d; d["centres"] = C; d["sizes"] = from_vec(r.sizes); d["values"] = from_vec(r.values);
        d["volumes"] = from_vec(r.volumes); d["n_evals"] = r.n_evals; return d;
      }, py::arg("fun"), py::arg("lo"), py::arg("hi"), py::arg("base"), py::arg("levels"), py::arg("band"), py::arg("lipschitz") = 1.0);

  m.attr("kernel") = "linear (generalised covariance -r), linear drift";
  m.attr("version") = DEEPRBF_VERSION;
}
