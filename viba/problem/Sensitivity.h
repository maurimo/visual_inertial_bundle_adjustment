/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Sensitivity of a converged estimate to the hyper-parameters of the cost (docs/sensitivity.md).
//
// Cost F(x) = sum_i 1/2 rho_i(s_i), s_i = e_i^T W_i e_i; gradient g = sum_i g_i with
// g_i = rho'_i J_i^T W_i e_i; at the optimum g = 0, so a hyper-parameter t that changes the gradient
// by dg/dt moves the estimate by dx*/dt = -H^-1 dg/dt (H: the Hessian, below Gauss-Newton or with
// the loss's second-order term), and a scalar E(x) by dE/dt = -lambda^T dg/dt, lambda = H^-1 grad E.
//
// This file: the linear algebra at the current values (one factorization, many solves with
// iterative refinement against the exact undamped H applied factor by factor) and the per-factor
// quantities, for every store the optimizer uses (role kRoleNormal).

#include <small_thing/Optimizer.h>

#include <Eigen/Core>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace visual_inertial_ba {
class SingleSessionProblem;
}

namespace visual_inertial_ba::sensitivity {

enum class HessianKind {
  // sum rho' J^T W J: the matrix the optimizer factorizes
  GaussNewton,
  // + 2 rho'' (J^T W e)(J^T W e)^T: the exact Hessian of the robust loss (for the cost 1/2 rho(s));
  // in a Huber tail it removes the curvature along the residual (rho' + 2 rho'' s = 0). Positive
  // semi-definite for Huber (with cutoff); for Cauchy beyond its scale the curvature along the
  // residual is negative: those factors are counted (numNegative), not patched, and the
  // factorization may fail (reported). The residuals' own second derivatives are left out in both.
  Robust,
};

struct Options {
  HessianKind hessian = HessianKind::GaussNewton;
  // added to the factorized matrix as the optimizer does (diag *= 1 + d, diag += d); the
  // iterative refinement solves with the undamped H. dampingRetries: tried in turn when the
  // factorization fails (non-finite solution) with `damping`.
  double damping = 0.0;
  std::vector<double> dampingRetries = {1e-14, 1e-12, 1e-10, 1e-8, 1e-6};
  int maxRefinements = 30;
  double refineTolerance = 1e-10; // |b - H x| / |b|
  unsigned int numThreads = 1;
  small_thing::Optimizer::EliminationOrder eliminationOrder = small_thing::Optimizer::Order_Amd;
  // variables held constant (the drift and scale knots: a neutral over-parametrization that is
  // put into the trajectory before every iteration, so 0 / 1 at the linearization point, and the
  // fixed point of the iteration is the stationary point of the cost with them there): their
  // rows and columns of H are replaced by the identity, their entries of every right-hand side,
  // solution and H v are 0
  std::vector<const small_thing::VarBase*> heldConstant;
  // gauge anchors: kappa A^T A added to the factorized matrix on the variable's diagonal block (A:
  // rows x tangent dim), kappa = anchorScale * the mean of that block's diagonal. Not in applyH:
  // the refinement solves with the true H, and the solution is exact for every right-hand side
  // orthogonal to the null space the anchors fix (the solution with A x = 0); for one that is not,
  // the refinement residual stays (reported).
  struct Anchor {
    const small_thing::VarBase* var = nullptr;
    Eigen::MatrixXd A;
  };
  std::vector<Anchor> anchors;
  double anchorScale = 1.0;
};

// one factor linearized before the robust loss (FactorStoreBase::linearizeWhitened)
struct FactorEval {
  small_thing::FactorStoreBase* store = nullptr;
  int64_t k = -1;
  bool ok = false; // false: the factor fails (no contribution)
  double s = 0.0; // e^T W e
  double rho = 0.0, rho1 = 0.0, rho2 = 0.0; // loss jet at s
  std::vector<small_thing::VarBase*> vars;
  std::vector<int> dims;
  Eigen::VectorXd wErr; // A e
  Eigen::MatrixXd wJac; // A J
  Eigen::VectorXd u; // (AJ)^T (A e) = J^T W e: the gradient at unit kernel weight (g_i = rho' u)

  // the solver-order start of each variable (filled by the caller of forEachFactor)
  std::vector<int64_t> starts;

  // v restricted to the factor's variables (in the order of vars)
  void gather(const Eigen::VectorXd& v, Eigen::VectorXd& out) const;
  // out[r] = (A e)_r (A J v)_r: the split of u^T v over the whitened error rows
  void unitRows(const Eigen::VectorXd& v, Eigen::Ref<Eigen::VectorXd> out) const;
  // g += scale * u (scale = rho1 for the factor's gradient)
  void addTo(Eigen::VectorXd& g, double scale) const;
};

class Linearization {
 public:
  // the problem of opt at its current values (variables registered, elimination ranges set as
  // for the optimizer)
  Linearization(small_thing::Optimizer& opt, const Options& o);
  ~Linearization();

  const BaSpaCho::PermutedCoalescedAccessor& accessor() const;
  int64_t order() const;
  const Eigen::VectorXd& gradient() const {
    return grad_;
  }
  double cost() const {
    return cost_;
  }
  double dampingUsed() const {
    return damping_;
  }
  // factors with negative curvature along their residual (rho' + 2 rho'' s < 0; Robust only)
  int64_t numNegative() const {
    return numNegative_;
  }
  int64_t numUnsupported() const {
    return numUnsupported_;
  }
  const std::string& report() const {
    return report_;
  }
  // kappa of each anchor
  const std::vector<double>& anchorKappa() const {
    return anchorKappa_;
  }
  // the residual vectors b - H x of the last solve's returned solutions
  const std::vector<Eigen::VectorXd>& lastResiduals() const {
    return lastResiduals_;
  }
  // zeroes the entries of the held-constant variables
  void project(Eigen::VectorXd& v) const;

  // x = H^-1 b for every b (refined until |b - H x| <= refineTolerance |b|); the final relative
  // residuals and the number of refinement steps, if asked for
  std::vector<Eigen::VectorXd> solve(
      const std::vector<Eigen::VectorXd>& b,
      std::vector<double>* residuals = nullptr,
      int* refinements = nullptr);

  // out[j] = H v[j], factor by factor (the Hessian of Options::hessian, undamped)
  void applyH(const std::vector<Eigen::VectorXd>& v, std::vector<Eigen::VectorXd>& out) const;

  // f for every factor of every store with role kRoleNormal, linearized at the current values
  // (FactorEval::starts filled; ok = false for a failing factor or a store that does not
  // implement linearizeWhitened)
  void forEachFactor(const std::function<void(const FactorEval&)>& f) const;

  // the coefficient of the rank-one term of the robust Hessian for one factor, 2 rho'' (0 for
  // GaussNewton): H_i = rho' (AJ)^T (AJ) + c (AJ)^T (Ae)(Ae)^T (AJ)
  double rankOneCoeff(const FactorEval& e) const;

 private:
  bool assembleAndFactor(double damping);
  std::vector<Eigen::VectorXd> solveProjected(
      const std::vector<Eigen::VectorXd>& b,
      std::vector<double>* residuals,
      int* refinements);

  small_thing::Optimizer& opt_;
  Options o_;
  BaSpaCho::SolverPtr solver_;
  BaSpaCho::PermutedCoalescedAccessor acc_;
  std::vector<std::pair<int64_t, int64_t>> held_; // (start, dim)
  Eigen::VectorXd hess_;
  Eigen::VectorXd grad_;
  double cost_ = 0.0;
  double damping_ = 0.0;
  int64_t numNegative_ = 0;
  std::vector<double> anchorKappa_;
  std::vector<Eigen::VectorXd> lastResiduals_;
  mutable int64_t numUnsupported_ = 0;
  std::string report_;
  std::function<std::string()> factorFunc_;
  std::function<std::string(Eigen::VectorXd&)> solveFunc_;
};

// [factors.csv: e_rot_*, e_vel_*, e_pos_*, e_rot_w*; docs/sensitivity.md] The raw residual of an
// inertial factor (main or second IMU, every variant: Earth rate, knots, chained extrinsics):
// the factor's 9-vector error (rotation, velocity, position) BEFORE whitening, from the factor's
// own evaluation at the current values (FactorStoreBase::unweightedError, the error whose
// whitening A e is FactorEval::wErr), and its rotation part turned into the world frame.
// From InertialFactor::evaluate (viba/problem/InertialFactor.cpp), with R_meas the preintegrated
// rotation R_prevImu_nextImu (calibration correction applied) and R_pred = R_prevImu_world *
// exp(earthRateWorld dt) * R_world_nextImu (this IMU's frames at the two key rigs):
//   e.head<3>  = -Log(R_meas^-1 R_pred) = Log(R_pred^-1 R_meas): R_meas = R_pred exp(e_rot), a
//                rotation in the frame of the IMU at the factor's SECOND (next, later) key rig;
//   rotWorld   = R_world_nextImu e.head<3>: R_world_prevImu R_meas = exp(rotWorld) (R_world_prevImu
//                R_pred), i.e. the gyro's end attitude is the trajectory's (Earth rate included)
//                turned further by rotWorld in the world frame;
//   e.segment<3>(3) = dV_meas - R_prevImu_world (v_next - v_prev - g dt), in the frame of the IMU
//                at the FIRST (prev) key rig; e.tail<3>: the same for the position
//                (dP_meas - R_prevImu_world (p_next - p_prev - v_prev dt - g dt^2 / 2)).
// nextRig: the factor's second rig; imu: 0 the body IMU (R_world_nextImu = the inverse rotation
// of T_bodyImu_world), >= 1 a second IMU (T_Imu_BodyImu_value(nextRig, imu) * T_bodyImu_world,
// the extrinsics of that rig, chained ones included). False if the factor fails or its error is
// not 9-dimensional.
struct InertialResidual {
  Eigen::Matrix<double, 9, 1> e;
  Eigen::Vector3d rotWorld;
};
bool inertialResidual(
    const SingleSessionProblem& problem,
    const small_thing::FactorStoreBase& store,
    int64_t k,
    int64_t nextRig,
    int imu,
    InertialResidual& out);

// [factors.csv: u_<f>_*] The whitening A of a precision matrix W as FactorStore::
// linearizeWhitened builds it (lib/small_thing/Factor.h): A^T A = W, A = C^-1 with C the lower
// Cholesky factor of W^-1 (fallbacks for a singular W as there), so FactorEval::wErr = A e for the
// raw error e. Used to take a whitened-row quantity y back to the raw error's coordinates, A^T y
// (e . A^T y = (A e) . y).
Eigen::MatrixXd whiteningMatrix(const Eigen::MatrixXd& W);

} // namespace visual_inertial_ba::sensitivity
