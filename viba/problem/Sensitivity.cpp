/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <viba/problem/Sensitivity.h>
#include <viba/problem/SingleSessionProblem.h>

#include <baspacho/baspacho/Solver.h>
#include <fmt/format.h>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace visual_inertial_ba::sensitivity {

using small_thing::FactorStoreBase;
using small_thing::Optimizer;

void FactorEval::gather(const Eigen::VectorXd& v, Eigen::VectorXd& out) const {
  out.resize(wJac.cols());
  int col = 0;
  for (size_t q = 0; q < vars.size(); q++) {
    out.segment(col, dims[q]) = v.segment(starts[q], dims[q]);
    col += dims[q];
  }
}

void FactorEval::unitRows(const Eigen::VectorXd& v, Eigen::Ref<Eigen::VectorXd> out) const {
  Eigen::VectorXd vl;
  gather(v, vl);
  out = wErr.cwiseProduct(wJac * vl);
}

void FactorEval::addTo(Eigen::VectorXd& g, double scale) const {
  int col = 0;
  for (size_t q = 0; q < vars.size(); q++) {
    g.segment(starts[q], dims[q]) += scale * u.segment(col, dims[q]);
    col += dims[q];
  }
}

Linearization::Linearization(Optimizer& opt, const Options& o) : opt_(opt), o_(o) {
  const auto t0 = std::chrono::steady_clock::now();
  solver_ = opt_.initSolver(o_.numThreads, true, {}, o_.eliminationOrder);
  acc_ = solver_->accessor();
  for (const auto* v : o_.heldConstant) {
    if (v && v->index >= 0) {
      held_.emplace_back(acc_.paramStart(v->index), acc_.paramSize(v->index));
    }
  }
  std::vector<double> tries = {o_.damping};
  for (const double d : o_.dampingRetries) {
    if (d > o_.damping) {
      tries.push_back(d);
    }
  }
  bool ok = false;
  for (const double d : tries) {
    if (assembleAndFactor(d)) {
      ok = true;
      break;
    }
    report_ += fmt::format("factorization with damping {:g}: non-finite solution; ", d);
  }
  if (!ok) {
    report_ += "no damping gave a finite solution; ";
  }
  report_ += fmt::format(
      "linearization + factorization {:.1f} s",
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

Linearization::~Linearization() = default;

const BaSpaCho::PermutedCoalescedAccessor& Linearization::accessor() const {
  return acc_;
}

void Linearization::project(Eigen::VectorXd& v) const {
  for (const auto& [start, dim] : held_) {
    v.segment(start, dim).setZero();
  }
}

int64_t Linearization::order() const {
  return solver_->order();
}

double Linearization::rankOneCoeff(const FactorEval& e) const {
  if (o_.hessian != HessianKind::Robust || !e.ok || e.rho2 == 0.0) {
    return 0.0;
  }
  return 2.0 * e.rho2;
}

bool Linearization::assembleAndFactor(double damping) {
  const auto& acc = acc_;
  grad_.setZero(solver_->order());
  hess_.setZero(solver_->dataSize());
  dispenso::ThreadPool threadPool{o_.numThreads > 1 ? o_.numThreads : 0};
  cost_ = opt_.computeGradHess(
      grad_.data(),
      acc,
      hess_.data(),
      /* updateCachedResults = */ false,
      /* dontRetryFailed = */ false,
      o_.numThreads > 1 ? &threadPool : nullptr);
  numNegative_ = 0;
  if (o_.hessian == HessianKind::Robust) {
    forEachFactor([&](const FactorEval& e) {
      const double c = rankOneCoeff(e);
      if (c == 0.0) {
        return;
      }
      if (e.rho1 + c * e.s < -1e-12 * std::abs(e.rho1)) {
        numNegative_++; // (along the residual the factor's curvature is rho' + 2 rho'' s)
      }
      int ci = 0;
      for (size_t a = 0; a < e.vars.size(); a++) {
        const int64_t ia = e.vars[a]->index;
        const auto ua = e.u.segment(ci, e.dims[a]);
        acc.diagBlock(hess_.data(), ia) += c * ua * ua.transpose();
        int cj = 0;
        for (size_t b = 0; b < a; b++) {
          const int64_t ib = e.vars[b]->index;
          if (ib != ia) {
            acc.block(hess_.data(), ia, ib) += c * ua * e.u.segment(cj, e.dims[b]).transpose();
          }
          cj += e.dims[b];
        }
        ci += e.dims[a];
      }
    });
  }
  // held-constant variables: rows and columns out, identity on the diagonal
  if (!held_.empty()) {
    std::unordered_set<const small_thing::VarBase*> held(o_.heldConstant.begin(), o_.heldConstant.end());
    std::vector<const small_thing::VarBase*> vs;
    for (const auto& [_, store] : opt_.factorStores.stores) {
      if (store->role() != FactorStoreBase::kRoleNormal) {
        continue;
      }
      for (int64_t k = 0, n = store->numCosts(); k < n; k++) {
        vs.clear();
        bool any = false;
        for (int v = 0;; v++) {
          const auto* var = store->costVar(k, v);
          if (!var) {
            break;
          }
          vs.push_back(var);
          any |= held.count(var) > 0;
        }
        if (!any) {
          continue;
        }
        for (const auto* a : vs) {
          for (const auto* b : vs) {
            if (a->index < 0 || b->index < 0 || a->index <= b->index || (!held.count(a) && !held.count(b))) {
              continue;
            }
            acc.block(hess_.data(), a->index, b->index).setZero();
          }
        }
      }
    }
    for (const auto* v : o_.heldConstant) {
      if (v && v->index >= 0) {
        acc.diagBlock(hess_.data(), v->index).setIdentity();
      }
    }
    project(grad_);
  }
  // gauge anchors
  anchorKappa_.clear();
  for (const auto& an : o_.anchors) {
    if (!an.var || an.var->index < 0) {
      continue;
    }
    auto D = acc.diagBlock(hess_.data(), an.var->index);
    const double kappa = o_.anchorScale * D.diagonal().mean();
    D += kappa * an.A.transpose() * an.A;
    anchorKappa_.push_back(kappa);
  }
  damping_ = damping;
  if (damping > 0.0) {
    opt_.addDamping(hess_, acc, damping);
  }
  Optimizer::Settings s;
  s.solverType = Optimizer::Solver_Direct;
  s.numThreads = o_.numThreads;
  auto fs = opt_.factorSolveFunctions(
      *solver_, hess_, s, opt_.elimRanges.empty() ? 0 : opt_.elimRanges.back());
  factorFunc_ = fs.first;
  solveFunc_ = fs.second;
  report_ += factorFunc_();
  Eigen::VectorXd test = grad_;
  if (test.norm() == 0.0) {
    test.setOnes();
  }
  solveFunc_(test);
  return test.allFinite();
}

void Linearization::forEachFactor(const std::function<void(const FactorEval&)>& f) const {
  const auto& acc = acc_;
  FactorEval e;
  int64_t numUnsupported = 0;
  for (const auto& [_, store] : opt_.factorStores.stores) {
    if (store->role() != FactorStoreBase::kRoleNormal) {
      continue;
    }
    for (int64_t k = 0, n = store->numCosts(); k < n; k++) {
      e.store = store.get();
      e.k = k;
      Eigen::Vector3d jet;
      e.ok = store->linearizeWhitened(k, e.vars, e.dims, e.wErr, e.wJac, e.s, jet);
      if (!e.ok) {
        // (a failing factor contributes nothing; a store without the function is counted)
        if (store->singleCost(k).has_value()) {
          numUnsupported++;
        }
        e.vars.clear();
        e.dims.clear();
        e.wErr.resize(0);
        e.wJac.resize(0, 0);
        e.u.resize(0);
        e.s = e.rho = e.rho1 = e.rho2 = 0.0;
        e.starts.clear();
        f(e);
        continue;
      }
      e.rho = jet[0];
      e.rho1 = jet[1];
      e.rho2 = jet[2];
      e.u = e.wJac.transpose() * e.wErr;
      e.starts.resize(e.vars.size());
      for (size_t q = 0; q < e.vars.size(); q++) {
        e.starts[q] = acc.paramStart(e.vars[q]->index);
      }
      f(e);
    }
  }
  numUnsupported_ = numUnsupported;
}

void Linearization::applyH(
    const std::vector<Eigen::VectorXd>& v,
    std::vector<Eigen::VectorXd>& out) const {
  out.assign(v.size(), Eigen::VectorXd::Zero(order()));
  Eigen::VectorXd vl, jv, y;
  forEachFactor([&](const FactorEval& e) {
    if (!e.ok || e.wJac.cols() == 0) {
      return;
    }
    const double c = rankOneCoeff(e);
    for (size_t j = 0; j < v.size(); j++) {
      e.gather(v[j], vl);
      jv = e.wJac * vl;
      y = e.rho1 * (e.wJac.transpose() * jv);
      if (c != 0.0) {
        y += (c * e.wErr.dot(jv)) * e.u;
      }
      int col = 0;
      for (size_t q = 0; q < e.vars.size(); q++) {
        out[j].segment(e.starts[q], e.dims[q]) += y.segment(col, e.dims[q]);
        col += e.dims[q];
      }
    }
  });
  for (auto& o : out) {
    project(o);
  }
}

std::vector<Eigen::VectorXd> Linearization::solve(
    const std::vector<Eigen::VectorXd>& b,
    std::vector<double>* residuals,
    int* refinements) {
  const size_t n = b.size();
  std::vector<Eigen::VectorXd> bp = b;
  for (auto& v : bp) {
    project(v);
  }
  return solveProjected(bp, residuals, refinements);
}

std::vector<Eigen::VectorXd> Linearization::solveProjected(
    const std::vector<Eigen::VectorXd>& b,
    std::vector<double>* residuals,
    int* refinements) {
  const size_t n = b.size();
  std::vector<Eigen::VectorXd> x = b;
  for (auto& xi : x) {
    solveFunc_(xi);
  }
  std::vector<double> bNorm(n);
  for (size_t j = 0; j < n; j++) {
    bNorm[j] = std::max(b[j].norm(), std::numeric_limits<double>::min());
  }
  // iterative refinement against the factor-by-factor H; per right-hand side the best iterate is
  // kept, and a right-hand side stops when it reaches the tolerance or stops improving (by 2 per
  // step)
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> best(n, inf);
  std::vector<Eigen::VectorXd> xBest = x;
  std::vector<bool> open(n, true);
  lastResiduals_.assign(n, Eigen::VectorXd());
  int it = 0;
  for (;; it++) {
    std::vector<Eigen::VectorXd> hx;
    applyH(x, hx);
    bool any = false;
    for (size_t j = 0; j < n; j++) {
      if (!open[j]) {
        continue;
      }
      hx[j] = b[j] - hx[j];
      const double r = b[j].norm() > 0.0 ? hx[j].norm() / bNorm[j] : 0.0;
      const bool improved = r < 0.5 * best[j];
      if (r < best[j]) {
        best[j] = r;
        xBest[j] = x[j];
        lastResiduals_[j] = hx[j];
      }
      if (!(r > o_.refineTolerance) || !improved || !std::isfinite(r)) {
        open[j] = false;
        continue;
      }
      any = true;
    }
    if (!any || it >= o_.maxRefinements) {
      break;
    }
    for (size_t j = 0; j < n; j++) {
      if (open[j]) {
        solveFunc_(hx[j]);
        x[j] += hx[j];
      }
    }
  }
  if (residuals) {
    *residuals = best;
  }
  if (refinements) {
    *refinements = it;
  }
  return xBest;
}

bool inertialResidual(
    const SingleSessionProblem& problem,
    const FactorStoreBase& store,
    int64_t k,
    int64_t nextRig,
    int imu,
    InertialResidual& out) {
  if (k < 0 || k >= store.numCosts() || store.totalErrorDimensionality() != 9 * store.numCosts()) {
    return false;
  }
  Eigen::VectorXd err(9);
  if (store.unweightedError(k, err)) { // (true: the factor fails)
    return false;
  }
  out.e = err;
  const SE3& T_bodyImu_world = problem.inertialPose(nextRig).T_bodyImu_world.value;
  const SO3 R_imu_world = imu <= 0
      ? T_bodyImu_world.so3()
      : SO3(problem.T_Imu_BodyImu_value(nextRig, imu).so3() * T_bodyImu_world.so3());
  out.rotWorld = R_imu_world.inverse() * Vec3(out.e.head<3>());
  return true;
}

Eigen::MatrixXd whiteningMatrix(const Eigen::MatrixXd& W) {
  const int64_t n = W.rows();
  const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(n, n);
  // (the same steps as FactorStore::linearizeWhitened, on dynamic-size matrices)
  const Eigen::LDLT<Eigen::MatrixXd> ldltW(W);
  const Eigen::MatrixXd cov = ldltW.solve(I);
  const Eigen::LLT<Eigen::MatrixXd> lltCov(0.5 * (cov + cov.transpose()));
  if (ldltW.info() == Eigen::Success && lltCov.info() == Eigen::Success && cov.allFinite()) {
    return lltCov.matrixL().solve(I);
  }
  const Eigen::LLT<Eigen::MatrixXd> lltW(W);
  if (lltW.info() == Eigen::Success) {
    return lltW.matrixU();
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(W);
  return es.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() * es.eigenvectors().transpose();
}

} // namespace visual_inertial_ba::sensitivity
