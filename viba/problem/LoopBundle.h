/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <camera_model/CameraModelParam.h>
#include <small_thing/Factor.h>
#include <small_thing/MatrixFree.h>
#include <small_thing/SoftLoss.h>
#include <viba/problem/Types.h>
#include <viba/problem/YawDrift.h>

#include <deque>
#include <functional>
#include <optional>
#include <vector>

// Loop-closed bundle adjustment (LC_METHODS.md 7.1 with the addendum; LC_IMPL.md in the main
// repository): one point variable per loop landmark, with all its observations, minutes apart.
//
// - The observations are in one store of role kRoleMatrixFree: cost and gradient as for any
//   factor, but their curvature is NOT in the factorized matrix (it would join rigs minutes apart
//   and fill the band). The store is the MatrixFreeTerm of the PCG solver: it eliminates the loop
//   points itself and adds their reduced curvature to the product of the PCG.
// - Per loop point and visit group that can triangulate it alone (observations from 2 rigs at
//   least), a "virtual point": a variable of the elimination range with preconditioner-only copies
//   of that group's observations, hosted in a rig of the group, so that the factorized matrix gets
//   the group's banded curvature S_g. The PCG product subtracts exactly what the virtual points put
//   into the factor (their linearization, damped as the solver damps them).
// - The drift knots: an observation joins its host and its rig through every knot interval
//   between them; the knot wrap of YawDrift.h is generalized to any number of intervals
//   (LoopPathCache), so the knots stay a neutral over-parametrization (VIBA_YAW_GAUGE_TEST) for
//   these factors too.
// - Robustness: a weight per loop pair (GNC), set from outside between iterations, on top of the
//   store's own robust loss (whose size can also be changed between iterations).
namespace visual_inertial_ba {

using KnotVariable = small_thing::Variable<Vec<4>>;

// The true path (YawDrift.h) of every rig for the current knot values, with what the derivatives
// of a relative transform H_A^-1 H_B with respect to the knots need. Psi_i and q_i are absolute
// (from the first rig); then for rigs A, B
//   d = Psi_B - Psi_A,   m = Rz(-Psi_A) (q_B - q_A)
// (YawDrifted's m and d, summed over any number of intervals), and
//   dd/dw_k = c_k(t_B) - c_k(t_A),
//   dm/dw_k = Rz(-Psi_A) (dq_B/dw_k - dq_A/dw_k) - c_k(t_A) z x m,
//   dm/du_k = Rz(-Psi_A) (dq_B/du_k - dq_A/du_k),
// c_k(t) = the part of knot interval k before t. dq_i/dw_k and dq_i/du_k are kept per knot as
// sums over the steps of its interval, plus, after it, L_k z x (q_i - q_end): O(rigs + knots).
class LoopPathCache {
 public:
  // rebuild if the knot values changed
  void update(const YawDriftPath& path, const std::vector<KnotVariable*>& knots);
  double psi(int i) const {
    return psi_[i];
  }
  const Vec3& q(int i) const {
    return q_[i];
  }
  // dq_i / dw_k and dq_i / du_k
  Vec3 dqdw(int i, int k) const;
  Mat33 dqdu(int i, int k) const;
  double coef(int k, double t) const; // c_k(t)

 private:
  const YawDriftPath* path_ = nullptr;
  std::vector<double> key_;
  std::vector<double> psi_;
  std::vector<Vec3> q_;
  // per knot: first rig index after which the interval's steps start contributing (a step j
  // contributes to knot k if it intersects its interval), the rig after its last such step, and
  // the sums over those steps
  std::vector<int> first_, end_;
  std::vector<Vec3> sumW_;
  std::vector<Mat33> sumU_;
  // per rig i: the partial sums for the (at most two) knots whose steps are still running at i
  struct Partial {
    int k;
    Vec3 w;
    Mat33 u;
  };
  std::vector<std::vector<Partial>> partial_;
};

struct LoopPointParam {
  small_thing::Variable<Vec3>* var = nullptr;
  small_thing::Variable<SE3>* host = nullptr;
  bool inverseDepth = false;
  Mat33 R0 = Mat33::Identity();
};

// a loss that scales the store's robust loss by the weight of a loop pair (virtual factors)
struct LoopPairLoss : small_thing::Loss {
  const small_thing::HuberLossWithCutoff* base = nullptr;
  const double* w = nullptr;
  double val(double s) const {
    return *w * base->val(s);
  }
  double der(double s) const {
    return *w * base->der(s);
  }
  std::pair<double, double> jet2(double s) const {
    const auto [v, d] = base->jet2(s);
    return {*w * v, *w * d};
  }
  std::tuple<double, double, double> jet3(double s) const {
    const auto [v, d, dd] = base->jet3(s);
    return {*w * v, *w * d, *w * dd};
  }
};

class LoopBridgeStore;

class LoopObservationStore : public small_thing::FactorStoreBase, public small_thing::MatrixFreeTerm {
 public:
  enum VarKind { kPoint, kPose, kCamera, kKnot };

  struct Observation {
    int point = -1; // index into points_
    small_thing::Variable<SE3>* rig = nullptr; // observing rig (== the host: host-rig observation)
    small_thing::Variable<SE3>* T_cam = nullptr;
    small_thing::Variable<CameraModelParam>* cam = nullptr;
    int rigA = -1, rigB = -1; // host and observer in the drift path (-1: no knots)
    int kLo = 0, kHi = -1; // knots between them (kHi < kLo: none)
    Vec2 px;
    Mat22 sqrtH;
    int group = 0, pair = 0;
    // variables (point, host, rig, T_cam, camera, knots kLo..kHi; host-rig observation: point,
    // T_cam, camera) and their kinds
    std::vector<small_thing::VarBase*> vars;
    std::vector<VarKind> kinds;
    mutable double prevCost = 0.0; // (-1: failed at the last linearization)
  };

  LoopObservationStore();

  // set up by SingleSessionProblem
  int addPoint(const LoopPointParam& p);
  void addObservation(Observation&& o);
  void setDrift(const YawDriftPath* path, const std::vector<KnotVariable*>& knots) {
    path_ = path;
    knots_ = knots;
  }
  // a preconditioner-only factor (store, index) of the virtual point `var` of a group of a point
  void addVirtualFactor(
      int point,
      small_thing::VarBase* var,
      small_thing::FactorStoreBase* store,
      int64_t k);
  LoopPairLoss& pairLoss(int pair);

  // robustness: the loss of every loop observation, and the weights of the pairs
  small_thing::HuberLossWithCutoff& loss() {
    return loss_;
  }
  void setPairWeight(int pair, double w);
  double pairWeight(int pair) const;
  int numPairs() const {
    return int(pairWeights_.size());
  }
  // median squared whitened error of the observations of every pair (no loss, no weight); -1 if
  // none could be evaluated
  std::vector<double> pairErrors() const;

  const std::vector<Observation>& observations() const {
    return obs_;
  }
  int numPoints() const {
    return int(points_.size());
  }
  // whitened error and Jacobian (2 x sum of the tangent dims of o.vars) of an observation
  bool evaluate(const Observation& o, Vec2& err, Mat<2, Eigen::Dynamic>* J) const;

  // FactorStoreBase
  int role() const override {
    return kRoleMatrixFree;
  }
  int64_t totalErrorDimensionality() const override {
    return 2 * int64_t(obs_.size());
  }
  int64_t numCosts() const override {
    return obs_.size();
  }
  bool unweightedError(int64_t i, Eigen::Ref<Eigen::VectorXd> err) const override;
  std::optional<double> varGradHess(
      int64_t i,
      int v,
      Eigen::Ref<Eigen::VectorXd> grad,
      Eigen::Ref<Eigen::MatrixXd> hess) const override;
  double unweightedSquaredError(int64_t i) const override;
  double covWeightedSquaredError(int64_t i) const override {
    return unweightedSquaredError(i);
  }
  std::optional<double> singleCost(int64_t i) const override;
  small_thing::VarBase* costVar(int64_t i, int v) const override {
    return v < int(obs_[i].vars.size()) ? obs_[i].vars[v] : nullptr;
  }
  std::string name() const override {
    return "visual_inertial_ba::LoopObservationStore";
  }
  bool verifyJacobians(
      double epsilon,
      double relativeTolerance,
      double absoluteTolerance,
      bool stopAtFirstError,
      const small_thing::LogFunc& log) const override;
  std::tuple<double, double, double> singleExpectedDelta(
      int64_t k,
      const double* stepData,
      const BaSpaCho::PermutedCoalescedAccessor& acc) const override;
  double computeCost(
      bool makeComparableWithStored,
      small_thing::CostStats* stats = nullptr,
      dispenso::ThreadPool* threadPool = nullptr) const override;
  double computeGradHess(
      double* gradData,
      const BaSpaCho::PermutedCoalescedAccessor& acc,
      double* hessData,
      bool updateCachedResults,
      bool dontRetryFailed,
      dispenso::ThreadPool* threadPool = nullptr) const override;
  void registerVariables(
      std::vector<int64_t>& paramSizes,
      small_thing::TypedStore<small_thing::VariableStoreBase>& varStores) override;
  void registerBlocks(std::unordered_set<std::pair<int64_t, int64_t>, small_thing::pair_hash>&)
      override {}

  // MatrixFreeTerm
  void linearize(const BaSpaCho::PermutedCoalescedAccessor& acc, double damping) override;
  void prepareRhs(double* vec) override;
  void correctReducedRhs(double* vec) override;
  void addMatvec(const double* v, double* out) override;
  void backSubstitute(double* vec) override;

  // (tests) after linearize: adds to a dense matrix in the solver's vector order the true
  // Gauss-Newton curvature of the loop observations, and to the points' blocks the part of their
  // damping the solver's diagonal does not have (it only has `damping` there: their blocks are
  // empty in the factorized matrix). Needs no virtual point. With bridges: theirs too.
  void addTrueHessianDense(Eigen::MatrixXd& H, double damping) const;

  // the bridge factors (LoopBridgeStore): this store, the MatrixFreeTerm of the solver, passes
  // linearize and addMatvec on to them (they have no variable of their own to eliminate)
  void setBridges(LoopBridgeStore* bridges) {
    bridges_ = bridges;
  }

 private:
  // one linearized observation: whitened (weighted) error, the point's Jacobian, and the blocks of
  // the other (reduced) variables
  struct Lin {
    Vec2 r = Vec2::Zero();
    Mat23 Jp = Mat23::Zero();
    std::vector<std::pair<int64_t, int>> cols; // (full vector offset, dim) of reduced variables
    Mat<2, Eigen::Dynamic> Jx;
  };
  struct PointLin {
    std::vector<Lin> obs; // true observations
    Eigen::LDLT<Mat33> Hinv;
    Vec3 g = Vec3::Zero(); // gradient of the point (prepareRhs)
    int64_t slot = -1; // full vector offset of the point
  };
  struct VirtualLin {
    std::vector<Lin> obs;
    Eigen::LDLT<Mat33> Hinv;
  };
  struct VirtualFactor {
    small_thing::VarBase* var;
    small_thing::FactorStoreBase* store;
    int64_t k;
  };
  struct Point {
    LoopPointParam param;
    std::vector<int> obs;
    std::vector<std::vector<VirtualFactor>> virtualGroups;
  };
  double observationCost(const Observation& o, const Vec2& err) const;
  void addPointProduct(const std::vector<Lin>& obs, const Eigen::LDLT<Mat33>& Hinv, const double* v,
                       double* out, double sign) const;

  std::vector<Point> points_;
  std::vector<Observation> obs_;
  const YawDriftPath* path_ = nullptr;
  std::vector<KnotVariable*> knots_;
  mutable LoopPathCache cache_;
  small_thing::HuberLossWithCutoff loss_;
  std::deque<double> pairWeights_;
  std::deque<LoopPairLoss> pairLosses_;
  std::vector<PointLin> lin_;
  std::vector<std::vector<VirtualLin>> vlin_;
  LoopBridgeStore* bridges_ = nullptr;
};

// Bridge factors (--lc-bridge; LC_IMPL.md): a relative condition, computed beforehand, between the
// IMU poses at two times t_b and t_c far apart (the two sides of a gap of tracking, joined by an
// inertial bridge elsewhere). With (R_b, p_b), (R_c, p_c) the IMU body poses (R body -> world,
// world z up) and R_b0, R_c0 constants (the body rotations of the start file):
//   a_b = yaw(R_b R_b0^T), a_c = yaw(R_c R_c0^T), yaw(M) = atan2(M10 - M01, M00 + M11)
//   barometer:  e_z   = (p_c - p_b)_z - baroDz                                    sd baroSd
//   GPS:        e_gps = [Rz(-a_b) (p_c - p_b)_xy - d ; wrap(a_c - a_b - dpsiRel)]  information I
// (either can be absent). A common turn about the vertical and shift of everything changes
// nothing. The GPS term has a Huber loss on the norm of the whitened 3-vector (loss()); the
// barometer term is plain least squares. The two body poses are those of key rigs composed with
// constant transforms: T_world_body(t_b) = T_world_rig(B) X_b (likewise c), the rigs' TRUE poses
// (drift knots applied: c is taken by H_B^-1 H_C over every knot interval between them, as the
// loop observations are, so the knots stay neutral).
// The store has role kRoleMatrixFree: cost and gradient, the curvature only through the product
// of the PCG (LoopObservationStore passes linearize / addMatvec on): a bridge spans a long time
// and would fill the band of the factorized matrix. Its curvature has rank <= 4 per bridge.
// Error (whitened, before the loss): 4 rows, [A e_gps ; e_z / baroSd] with A^T A = I (rows of an
// absent term are 0).
struct LoopBridge {
  small_thing::Variable<SE3>* rigB = nullptr; // T_bodyImu_world of the key rig of t_b
  small_thing::Variable<SE3>* rigC = nullptr; // and of t_c
  int pathB = -1, pathC = -1; // the two rigs in the drift path (-1: no knots)
  int kLo = 0, kHi = -1; // knots between them (kHi < kLo: none)
  SE3 X_b, X_c; // T_rig_body: the IMU body at t_b (t_c) in the frame of the key rig's variable
  SO3 R_b0, R_c0; // body -> world, constants
  bool hasBaro = false;
  double baroDz = 0.0, baroSd = 1.0;
  bool hasGps = false;
  Vec2 d = Vec2::Zero();
  double dpsiRel = 0.0;
  Mat33 info = Mat33::Identity(); // (x, y, yaw)
  std::string label;
  // set by the store
  Mat33 sqrtInfo = Mat33::Identity(); // A
  std::vector<small_thing::VarBase*> vars; // rigB, rigC, knots kLo..kHi
  std::vector<LoopObservationStore::VarKind> kinds;
  mutable double prevCost = 0.0;
};

class LoopBridgeStore : public small_thing::FactorStoreBase, public small_thing::MatrixFreeTerm {
 public:
  LoopBridgeStore() : loss_(2.0) {}

  void addBridge(LoopBridge&& b);
  void setDrift(const YawDriftPath* path, const std::vector<KnotVariable*>& knots) {
    path_ = path;
    knots_ = knots;
  }
  small_thing::HuberLoss& loss() {
    return loss_;
  }
  const std::vector<LoopBridge>& bridges() const {
    return bridges_;
  }

  // the parts of one bridge at the current values (log)
  struct State {
    bool ok = false;
    Vec2 eXY = Vec2::Zero(); // e_gps x, y [m]
    double ePsi = 0.0; // e_gps yaw [rad]
    double eZ = 0.0; // [m]
    double gpsNorm = 0.0; // |A e_gps|
    double cost = 0.0;
    double aB = 0.0, aC = 0.0; // the yaws a_b, a_c [rad]
  };
  State state(int64_t i) const;

  // whitened error (4) and its Jacobian (4 x sum of the tangent dims of b.vars)
  // (whiten = false: the raw errors (e_x, e_y, e_psi, e_z) [m, m, rad, m] and their Jacobian, every
  // row present whether or not the bridge has that term)
  bool evaluate(
      const LoopBridge& b,
      Vec4& r,
      Mat<4, Eigen::Dynamic>* J,
      State* st = nullptr,
      bool whiten = true) const;
  // the raw errors of bridge i and their Jacobian on the registered variables of b.vars, as
  // (solver vector offset, dim) column blocks (constant variables left out)
  bool rawLinearization(
      int64_t i,
      const BaSpaCho::PermutedCoalescedAccessor& acc,
      Vec4& e,
      Mat<4, Eigen::Dynamic>& J,
      std::vector<std::pair<int64_t, int>>& cols) const;

  // FactorStoreBase
  int role() const override {
    return kRoleMatrixFree;
  }
  int64_t totalErrorDimensionality() const override {
    return 4 * int64_t(bridges_.size());
  }
  int64_t numCosts() const override {
    return bridges_.size();
  }
  bool unweightedError(int64_t i, Eigen::Ref<Eigen::VectorXd> err) const override;
  std::optional<double> varGradHess(
      int64_t i,
      int v,
      Eigen::Ref<Eigen::VectorXd> grad,
      Eigen::Ref<Eigen::MatrixXd> hess) const override;
  double unweightedSquaredError(int64_t i) const override;
  double covWeightedSquaredError(int64_t i) const override {
    return unweightedSquaredError(i);
  }
  std::optional<double> singleCost(int64_t i) const override;
  small_thing::VarBase* costVar(int64_t i, int v) const override {
    return v < int(bridges_[i].vars.size()) ? bridges_[i].vars[v] : nullptr;
  }
  std::string name() const override {
    return "visual_inertial_ba::LoopBridgeStore";
  }
  bool verifyJacobians(
      double epsilon,
      double relativeTolerance,
      double absoluteTolerance,
      bool stopAtFirstError,
      const small_thing::LogFunc& log) const override;
  std::tuple<double, double, double> singleExpectedDelta(
      int64_t k,
      const double* stepData,
      const BaSpaCho::PermutedCoalescedAccessor& acc) const override;
  double computeCost(
      bool makeComparableWithStored,
      small_thing::CostStats* stats = nullptr,
      dispenso::ThreadPool* threadPool = nullptr) const override;
  double computeGradHess(
      double* gradData,
      const BaSpaCho::PermutedCoalescedAccessor& acc,
      double* hessData,
      bool updateCachedResults,
      bool dontRetryFailed,
      dispenso::ThreadPool* threadPool = nullptr) const override;
  void registerVariables(
      std::vector<int64_t>& paramSizes,
      small_thing::TypedStore<small_thing::VariableStoreBase>& varStores) override;
  void registerBlocks(std::unordered_set<std::pair<int64_t, int64_t>, small_thing::pair_hash>&)
      override {}

  // MatrixFreeTerm (nothing eliminated here: only the product)
  void linearize(const BaSpaCho::PermutedCoalescedAccessor& acc, double damping) override;
  void prepareRhs(double*) override {}
  void correctReducedRhs(double*) override {}
  void addMatvec(const double* v, double* out) override;
  void backSubstitute(double*) override {}
  // (tests) after linearize: the true Gauss-Newton curvature into a dense matrix (solver's order)
  void addTrueHessianDense(Eigen::MatrixXd& H) const;

 private:
  void updateCache() const {
    if (path_) {
      cache_.update(*path_, knots_);
    }
  }
  // cost of a bridge from its whitened error
  double bridgeCost(const Vec4& r) const;
  // the whitened error and Jacobian with the GPS rows scaled by sqrt(rho'): J^T J and J^T r are
  // the Gauss-Newton Hessian and the gradient the store adds
  bool weighted(const LoopBridge& b, Vec4& r, Mat<4, Eigen::Dynamic>& J, double& cost) const;

  struct Lin {
    std::vector<std::pair<int64_t, int>> cols; // (full vector offset, dim)
    Mat<4, Eigen::Dynamic> J;
  };
  std::vector<LoopBridge> bridges_;
  const YawDriftPath* path_ = nullptr;
  std::vector<KnotVariable*> knots_;
  mutable LoopPathCache cache_;
  small_thing::HuberLoss loss_;
  std::vector<Lin> lin_;
};

// raw errors (e_x, e_y [m] in the yaw frame of b, e_psi [rad], e_z [m]) of a bridge for given poses
// T_rig_world of its two key rigs, without drift knots (on the true states this equals the
// store's raw errors); the pose graph of the loop closure evaluates the bridges with it
Vec4 loopBridgeRawError(const LoopBridge& b, const SE3& T_B, const SE3& T_C);

namespace sensitivity {
struct Options;
}
} // namespace visual_inertial_ba
namespace small_thing {
class Optimizer;
}
namespace visual_inertial_ba {

// Marginal covariance of the raw bridge errors under the problem WITHOUT the bridges (every store
// but the matrix-free ones: the open-loop problem, plus anything preconditioner-only):
// Sigma = J H^-1 J^T, H the Gauss-Newton Hessian of opt at the current values (one factorization
// with o.damping, then iterative refinement against the undamped H: sensitivity::Linearization),
// J the raw 4 x n Jacobian (e_x, e_y, e_psi, e_z) of each bridge.
struct BridgeMarginal {
  bool ok = false;
  Vec4 e = Vec4::Zero(); // raw errors at the current values
  Mat<4, 4> cov = Mat<4, 4>::Zero();
  double refineResidual = 0.0; // worst relative residual |b - H x| / |b| of the 4 solves
  // first-order error of cov left by those residuals, max over (r, s) of |x_r . (b_s - H x_s)| /
  // (sd_r sd_s) (cov_true - cov = J_r H^-1 res_s = x_r . res_s): the accuracy of the report, whereas
  // the relative residual is bounded below by eps cond(H) |x| |H| / |b| and says little about it
  double covError = 0.0;
  double asymmetry = 0.0; // max |J_r x_s - J_s x_r| / (sd_r sd_s) before symmetrizing
};
// diag (optional): called with the solver-order start of a variable index (-1: not in the
// problem), the right-hand sides, the solutions and the refinement residuals
using BridgeCovDiag = std::function<void(
    const std::function<int64_t(int64_t)>& startOf,
    const std::vector<Eigen::VectorXd>& rhs,
    const std::vector<Eigen::VectorXd>& x,
    const std::vector<Eigen::VectorXd>& res)>;
std::vector<BridgeMarginal> bridgeMarginalCovariances(
    small_thing::Optimizer& opt,
    const LoopBridgeStore& store,
    const sensitivity::Options& o,
    std::string* report = nullptr,
    const BridgeCovDiag& diag = nullptr);

} // namespace visual_inertial_ba
