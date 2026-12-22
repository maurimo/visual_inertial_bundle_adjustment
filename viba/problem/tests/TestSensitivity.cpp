/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Sensitivity analysis by implicit differentiation (viba/problem/Sensitivity.h,
// docs/sensitivity.md) on a small synthetic bundle adjustment: 40 key rigs on an arc, one camera,
// points in world coordinates and in host rigs (position and inverse depth), observations with
// 0.5 px noise (about 15 % of them in the tail of the Huber kernel of radius 1 px), control-point
// priors on 8 landmarks. The observations of the first 20 rigs use loss object A, the others B.
// E = sum over the control-point landmarks of |p - x_survey|^2.
//
// Predicted against central finite differences, each side re-optimized to convergence from the
// converged state:
//   - theta = log(weight of group A) (HuberCutoffOrCauchyLoss::weight): dE/dtheta = -lambda^T g_A,
//     dx/dtheta = -H^-1 g_A;
//   - theta = log(Huber radius) of both losses: dg/dtheta = sum over the tail factors of g_i.
// With the robust Hessian (the loss's second-order term) the prediction is the implicit-function
// derivative up to the residuals' own second derivatives; the Gauss-Newton one (the optimizer's
// matrix) over-states the curvature of the tail factors along their residuals, which shows in the
// printed errors.
//
// InertialResidualFrameAndSign: the raw inertial residual of factors.csv (sensitivity::
// inertialResidual) on a problem with the main IMU and a second IMU (separate extrinsics at the two
// rigs, turned by 0.25 rad from each other), the Earth rate with a horizontal part, rigs turning by
// ~0.5 rad: with the pre-integrations set to the trajectory's prediction the residual is 0; turning
// the preintegrated rotation by a known delta about world +z (end attitude turned further
// counter-clockwise seen from above) gives e_rot_w = (0, 0, +delta); adding a known vector to dV
// (dP) in the IMU's frame at the first rig gives e_vel (e_pos) = +that vector; and the residual
// whitened with the factor's precision matrix reproduces the store's s and whitened error.

#include <viba/problem/ControlPointPrior.h>
#include <viba/problem/Sensitivity.h>
#include <viba/problem/SingleSessionProblem.h>

#include <fmt/format.h>
#include <gtest/gtest.h>
#include <imu_model/ImuCalibParam.h>
#include <preintegration/ImuUtils.h>
#include <preintegration/PreIntegration.h>

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>

using namespace visual_inertial_ba;
using sensitivity::FactorEval;
using sensitivity::HessianKind;
using sensitivity::Linearization;

namespace {

CameraModelParam makeCamera() {
  Eigen::VectorXd p(15); // Fisheye624: f, cx, cy, 6 radial, 2 tangential, 4 thin prism
  p << 241.1, 318.2, 238.9, -0.025, 0.098, -0.067, 0.0059, 0.0012, -0.0003, 0.0004, -0.0002, 0.0007,
      -0.0001, -0.0003, 0.0001;
  const calibration::CameraCalibration calib(
      "camera-test",
      calibration::CameraProjection::ModelType::Fisheye624,
      p,
      SE3(),
      640,
      480,
      std::nullopt,
      M_PI);
  return CameraModelParam(calib, false, false);
}

struct Problem {
  std::unique_ptr<small_thing::Optimizer> opt;
  std::unique_ptr<SoftLossType> lossA, lossB;
  std::unique_ptr<SingleSessionProblem> prob;
  std::vector<int64_t> cpTracks;
  std::vector<Vec3> cpSurvey;
  int numRigs = 40;
};

std::unique_ptr<Problem> build(uint32_t seed = 11) {
  auto P = std::make_unique<Problem>();
  P->opt = std::make_unique<small_thing::Optimizer>();
  P->lossA = std::make_unique<SoftLossType>(1.0, 3.0);
  P->lossB = std::make_unique<SoftLossType>(1.0, 3.0);
  P->prob = std::make_unique<SingleSessionProblem>(*P->opt, Muted);
  auto& prob = *P->prob;
  std::mt19937 gen(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  const int64_t t0 = 1000000;
  const SE3 T_cam_body(SO3::exp(Vec3(0.02, -0.03, 0.01)), Vec3(0.01, -0.005, 0.02));
  std::vector<SE3> truth;
  for (int i = 0; i < P->numRigs; i++) {
    const double t = double(i);
    const double phi = 2.0 * M_PI * t / 60.0;
    const double r = 8.0 + 0.7 * std::sin(2.0 * M_PI * t / 37.0);
    const Vec3 p(r * std::cos(phi), r * std::sin(phi), 0.3 * std::sin(t / 9.0));
    const Vec3 fwd(-std::sin(phi), std::cos(phi), 0.0), down(0.0, 0.0, -1.0);
    Mat33 R;
    R.col(0) = down.cross(fwd);
    R.col(1) = down;
    R.col(2) = fwd;
    truth.push_back(SE3(SO3(Eigen::Quaterniond(R).normalized()), p).inverse());
    const SE3 noisy = SE3::exp(
                          (Vec6() << 0.02 * N(gen), 0.02 * N(gen), 0.02 * N(gen), 0.003 * N(gen),
                           0.003 * N(gen), 0.003 * N(gen))
                              .finished()) *
        truth.back();
    prob.inertialPose_set(i, noisy, Vec3::Zero(), Vec3::Zero(), t0 + int64_t(i) * 1000000);
  }
  const int64_t camIdx = prob.cameraModel_addNew(makeCamera(), t0, -1, 0, true);
  const int64_t extIdx = prob.T_Cam_BodyImu_addNew(T_cam_body, t0, -1, 0, true);
  for (int i = 0; i < P->numRigs; i++) {
    prob.cameraModel_setRef(i, 0, int(camIdx));
    prob.T_Cam_BodyImu_setRef(i, 0, int(extIdx));
  }
  const CameraModelParam cam = makeCamera();
  auto project = [&](int rig, const Vec3& X, Vec2& px) {
    const Vec3 Xc = T_cam_body * (truth[rig] * X);
    if (Xc.z() < 0.5 || Xc.norm() > 25.0 || !cam.project(Xc, px)) {
      return false;
    }
    return px.x() > 5.0 && px.x() < 635.0 && px.y() > 5.0 && px.y() < 475.0;
  };
  struct Track {
    Vec3 X;
    int host;
    std::vector<std::pair<int, Vec2>> obs;
  };
  std::vector<Track> tracks;
  for (int h = 3; h + 3 < P->numRigs; h++) {
    for (int k = 0; k < 10; k++) {
      const double a = 2.0 * M_PI * U(gen);
      const double rad = U(gen) < 0.4 ? 4.0 + U(gen) : 12.0 + 3.0 * U(gen);
      Track tr{Vec3(rad * std::cos(a), rad * std::sin(a), -1.5 + 4.0 * U(gen)), h, {}};
      for (int r = h - 3; r <= h + 3; r++) {
        Vec2 px;
        if (project(r, tr.X, px)) {
          tr.obs.emplace_back(r, px + 0.5 * Vec2(N(gen), N(gen)));
        }
      }
      bool hostSees = false;
      for (const auto& ob : tr.obs) {
        hostSees |= ob.first == h;
      }
      if (tr.obs.size() >= 3 && hostSees) {
        tracks.push_back(tr);
      }
    }
  }
  // control points: 8 landmarks with 5 observations at least, spread over the recording
  std::vector<bool> isCp(tracks.size(), false);
  for (size_t k = 0; k < tracks.size() && P->cpTracks.size() < 8; k += std::max<size_t>(1, tracks.size() / 12)) {
    size_t j = k;
    while (j < tracks.size() && tracks[j].obs.size() < 5) {
      j++;
    }
    if (j < tracks.size() && !isCp[j]) {
      isCp[j] = true;
      P->cpTracks.push_back(int64_t(j));
    }
  }
  for (size_t k = 0; k < tracks.size(); k++) {
    const int64_t idx = prob.pointTrack_addNew(tracks[k].X + 0.05 * Vec3(N(gen), N(gen), N(gen)));
    if (!isCp[k] && k % 3 != 0) {
      prob.pointTrack_setHost(idx, tracks[k].host, k % 3 == 1);
    }
  }
  for (size_t k = 0; k < tracks.size(); k++) {
    for (const auto& [r, px] : tracks[k].obs) {
      prob.addVisualFactor(r, 0, int64_t(k), px, Mat22::Identity(), r < 20 ? *P->lossA : *P->lossB);
    }
  }
  for (const int64_t k : P->cpTracks) {
    P->cpSurvey.push_back(tracks[k].X + 0.02 * Vec3(N(gen), N(gen), N(gen)));
    prob.addControlPointPrior(
        k, ControlPointPrior::make(P->cpSurvey.back(), Vec3(0.05, 0.05, 0.08)));
  }
  prob.registerPointVariables();
  P->opt->registeredVariablesToEliminationRange();
  return P;
}

double evalE(const Problem& P) {
  double e = 0.0;
  for (size_t i = 0; i < P.cpTracks.size(); i++) {
    e += (P.prob->pointTrack_world(P.cpTracks[i]) - P.cpSurvey[i]).squaredNorm();
  }
  return e;
}

// key-rig positions and control-point landmarks, stacked
Eigen::VectorXd stateVector(const Problem& P) {
  Eigen::VectorXd v(3 * (P.numRigs + P.cpTracks.size()));
  for (int i = 0; i < P.numRigs; i++) {
    v.segment<3>(3 * i) = P.prob->inertialPose(i).T_bodyImu_world.value.inverse().translation();
  }
  for (size_t i = 0; i < P.cpTracks.size(); i++) {
    v.segment<3>(3 * (P.numRigs + i)) = P.prob->pointTrack_world(P.cpTracks[i]);
  }
  return v;
}

// the same quantities as a linear response of the variables (solver-order vector d)
Eigen::VectorXd stateResponse(const Problem& P, const Linearization& lin, const Eigen::VectorXd& d) {
  Eigen::VectorXd v(3 * (P.numRigs + P.cpTracks.size()));
  const auto& acc = lin.accessor();
  for (int i = 0; i < P.numRigs; i++) {
    const auto& var = P.prob->inertialPose(i).T_bodyImu_world;
    const Mat33 R_wb = var.value.so3().inverse().matrix();
    v.segment<3>(3 * i) = -R_wb * d.segment<3>(acc.paramStart(var.index));
  }
  for (size_t i = 0; i < P.cpTracks.size(); i++) {
    const auto& var = P.prob->pointTrack(P.cpTracks[i]);
    v.segment<3>(3 * (P.numRigs + i)) = d.segment<3>(acc.paramStart(var.index));
  }
  return v;
}

void converge(small_thing::Optimizer& opt, int iterations = 40) {
  small_thing::Optimizer::Settings s;
  s.numThreads = 1;
  s.maxNumIterations = iterations;
  s.damping = 1e-6;
  s.dampingMin = 1e-14;
  s.dampingAdjustOnGoodStep = 0.1;
  s.relativeCostTolerance = 0.0;
  s.absoluteCostTolerance = 0.0;
  s.variablesTolerance = 0.0;
  s.stopIfNoImprovementFor = 1000;
  s.log = nullptr;
  opt.optimize(s);
}

struct Prediction {
  double dE_A = 0.0, dE_huber = 0.0;
  Eigen::VectorXd dx_A, dx_huber;
  // with the full Hessian of the cost (finite differences of the gradient, as Hessian-vector
  // products in a refinement preconditioned by the robust factorization): what the Gauss-Newton /
  // robust approximations leave out (the residuals' second derivatives)
  double dE_A_full = 0.0, dE_huber_full = 0.0;
  Eigen::VectorXd dx_A_full, dx_huber_full;
  double maxResidual = 0.0;
  double gradNorm = 0.0;
  int64_t tail = 0, total = 0;
};

Prediction predict(Problem& P, HessianKind kind) {
  sensitivity::Options o;
  o.hessian = kind;
  Linearization lin(*P.opt, o);
  const int64_t n = lin.order();
  Eigen::VectorXd gA = Eigen::VectorXd::Zero(n), gTail = Eigen::VectorXd::Zero(n),
                  gAll = Eigen::VectorXd::Zero(n), gradE = Eigen::VectorXd::Zero(n);
  Prediction pr;
  double rowSplitErr = 0.0;
  const Eigen::VectorXd vRand = Eigen::VectorXd::Random(n);
  lin.forEachFactor([&](const FactorEval& e) {
    if (!e.ok) {
      return;
    }
    e.addTo(gAll, e.rho1);
    if (e.store->name().find("VisualFactor") == std::string::npos) {
      return;
    }
    pr.total++;
    const double r = std::sqrt(e.s);
    if (r > 1.0 && r <= 3.0) {
      e.addTo(gTail, e.rho1);
      pr.tail++;
    }
    // row split: sum of rows = u^T v
    const Eigen::VectorXd& v = vRand;
    Eigen::VectorXd rows(e.wErr.size());
    e.unitRows(v, rows);
    Eigen::VectorXd vl;
    e.gather(v, vl);
    rowSplitErr = std::max(rowSplitErr, std::abs(rows.sum() - e.u.dot(vl)) / (1e-12 + std::abs(e.u.dot(vl))));
  });
  EXPECT_LT(rowSplitErr, 1e-9);
  EXPECT_LT((gAll - lin.gradient()).norm(), 1e-8 * std::max(1.0, lin.gradient().norm()));
  pr.gradNorm = lin.gradient().norm();
  // group A through its loss object (the opaque store does not tell which loss a factor uses):
  // the gradient is linear in the weight, so g_A = (g(weight 1 + h) - g(weight 1)) / h exactly
  {
    const double h = 0.5;
    Eigen::VectorXd g1 = Eigen::VectorXd::Zero(n), g2 = Eigen::VectorXd::Zero(n);
    P.opt->computeGradHess(g1.data(), lin.accessor(), nullptr, false, false, nullptr);
    P.lossA->weight = 1.0 + h;
    P.opt->computeGradHess(g2.data(), lin.accessor(), nullptr, false, false, nullptr);
    P.lossA->weight = 1.0;
    gA = (g2 - g1) / h;
  }
  for (size_t i = 0; i < P.cpTracks.size(); i++) {
    const auto& var = P.prob->pointTrack(P.cpTracks[i]);
    gradE.segment<3>(lin.accessor().paramStart(var.index)) +=
        2.0 * (var.value - P.cpSurvey[i]);
  }
  std::vector<double> res;
  const auto sol = lin.solve({gradE, gA, gTail}, &res);
  for (const double r : res) {
    pr.maxResidual = std::max(pr.maxResidual, r);
  }
  pr.dE_A = -sol[0].dot(gA);
  pr.dE_huber = -sol[0].dot(gTail);
  pr.dx_A = stateResponse(P, lin, -sol[1]);
  pr.dx_huber = stateResponse(P, lin, -sol[2]);
  if (kind == HessianKind::Robust) {
    std::vector<double> backup(P.opt->variableBackupSize());
    P.opt->backupVariables(backup);
    auto gradAt = [&](const Eigen::VectorXd& step) {
      P.opt->restoreVariables(backup);
      P.opt->applyStep(step, lin.accessor());
      Eigen::VectorXd g = Eigen::VectorXd::Zero(n);
      P.opt->computeGradHess(g.data(), lin.accessor(), nullptr, false, false, nullptr);
      return g;
    };
    auto hFull = [&](const Eigen::VectorXd& v) {
      const double h = 1e-5 / std::max(v.lpNorm<Eigen::Infinity>(), 1e-300);
      Eigen::VectorXd out = (gradAt(h * v) - gradAt(-h * v)) / (2.0 * h);
      P.opt->restoreVariables(backup);
      return out;
    };
    std::vector<Eigen::VectorXd> b = {gradE, gA, gTail};
    std::vector<Eigen::VectorXd> x = sol;
    for (int it = 0; it < 12; it++) {
      std::vector<Eigen::VectorXd> r;
      for (size_t j = 0; j < b.size(); j++) {
        r.push_back(b[j] - hFull(x[j]));
      }
      const auto dx = lin.solve(r);
      for (size_t j = 0; j < b.size(); j++) {
        x[j] += dx[j];
      }
    }
    pr.dE_A_full = -x[0].dot(gA);
    pr.dE_huber_full = -x[0].dot(gTail);
    pr.dx_A_full = stateResponse(P, lin, -x[1]);
    pr.dx_huber_full = stateResponse(P, lin, -x[2]);
  }
  return pr;
}

struct Measured {
  double dE = 0.0;
  Eigen::VectorXd dx;
};

// central difference of E and of the state in theta, each side re-optimized from the converged
// state
Measured centralDifference(Problem& P, const std::function<void(double)>& setTheta, double eps) {
  std::vector<double> backup(P.opt->variableBackupSize());
  P.opt->backupVariables(backup);
  double E[2];
  Eigen::VectorXd x[2];
  for (int side = 0; side < 2; side++) {
    P.opt->restoreVariables(backup);
    setTheta(side == 0 ? eps : -eps);
    converge(*P.opt, 25);
    E[side] = evalE(P);
    x[side] = stateVector(P);
  }
  setTheta(0.0);
  P.opt->restoreVariables(backup);
  return {(E[0] - E[1]) / (2.0 * eps), (x[0] - x[1]) / (2.0 * eps)};
}

double relErr(const Eigen::VectorXd& pred, const Eigen::VectorXd& meas) {
  return (pred - meas).norm() / std::max(meas.norm(), 1e-300);
}

} // namespace

TEST(Sensitivity, ImplicitDerivativesAgainstFiniteDifferences) {
  auto P = build();
  converge(*P->opt, 60);
  const Prediction gn = predict(*P, HessianKind::GaussNewton);
  const Prediction rb = predict(*P, HessianKind::Robust);
  std::cout << fmt::format(
                   "visual factors {}, in the Huber tail {} ({:.1f} %); |g| at the converged state {:.2e}; "
                   "largest relative residual of the solves {:.1e} (GN) {:.1e} (robust); E = {:.6e}",
                   gn.total,
                   gn.tail,
                   100.0 * gn.tail / std::max<int64_t>(gn.total, 1),
                   gn.gradNorm,
                   gn.maxResidual,
                   rb.maxResidual,
                   evalE(*P))
            << std::endl;
  EXPECT_LT(gn.maxResidual, 1e-8);
  EXPECT_LT(rb.maxResidual, 1e-8);
  EXPECT_GT(gn.tail, gn.total / 40); // the Huber radius is exercised (about 4.5 % in the tail)

  const double eps = 2e-3;
  const Measured mA = centralDifference(
      *P, [&](double t) { P->lossA->weight = std::exp(t); }, eps);
  const Measured mH = centralDifference(
      *P,
      [&](double t) {
        P->lossA->setSize(std::exp(t), 3.0);
        P->lossB->setSize(std::exp(t), 3.0);
      },
      eps);

  auto line = [](const char* what, double pred, double meas, double dxErr) {
    std::cout << fmt::format(
                     "  {:<40} dE/dtheta predicted {:+.6e} measured {:+.6e} ratio {:.4f}; state "
                     "response relative error {:.2e}",
                     what,
                     pred,
                     meas,
                     meas / pred,
                     dxErr)
              << std::endl;
  };
  std::cout << "theta = log(weight of group A):" << std::endl;
  line("Gauss-Newton Hessian", gn.dE_A, mA.dE, relErr(gn.dx_A, mA.dx));
  line("robust Hessian", rb.dE_A, mA.dE, relErr(rb.dx_A, mA.dx));
  line("full Hessian (finite differences)", rb.dE_A_full, mA.dE, relErr(rb.dx_A_full, mA.dx));
  std::cout << "theta = log(Huber radius):" << std::endl;
  line("Gauss-Newton Hessian", gn.dE_huber, mH.dE, relErr(gn.dx_huber, mH.dx));
  line("robust Hessian", rb.dE_huber, mH.dE, relErr(rb.dx_huber, mH.dx));
  line("full Hessian (finite differences)", rb.dE_huber_full, mH.dE, relErr(rb.dx_huber_full, mH.dx));

  // with the full Hessian the implicit derivative is exact (to the finite differences' accuracy):
  // this checks the gradients, the adjoint and the per-group right-hand sides
  EXPECT_NEAR(rb.dE_A_full / mA.dE, 1.0, 0.005);
  EXPECT_NEAR(rb.dE_huber_full / mH.dE, 1.0, 0.005);
  EXPECT_LT(relErr(rb.dx_A_full, mA.dx), 0.005);
  // (the Huber radius moves residuals across r = a, where rho'' jumps: the state's finite
  // difference and the finite-difference Hessian see that kink, about 1.6 % here)
  EXPECT_LT(relErr(rb.dx_huber_full, mH.dx), 0.03);
  // the approximations: robust within a few percent here (the residuals' second derivatives),
  // Gauss-Newton worse for the Huber radius (it puts curvature rho' along the tail residuals)
  EXPECT_NEAR(rb.dE_A / mA.dE, 1.0, 0.05);
  EXPECT_NEAR(rb.dE_huber / mH.dE, 1.0, 0.05);
  EXPECT_NEAR(gn.dE_A / mA.dE, 1.0, 0.05);
}

TEST(Sensitivity, InertialResidualFrameAndSign) {
  namespace pi = visual_inertial_ba::preintegration;
  std::mt19937 gen(3);
  std::normal_distribution<double> N(0.0, 1.0);
  auto rnd3 = [&] { return Vec3(N(gen), N(gen), N(gen)); };

  small_thing::Optimizer opt;
  SingleSessionProblem prob(opt, Muted);
  const SoftLossType imuLoss(1e3, 1e4);
  const Vec3 earthRate(2.1e-5, 4.4e-5, 5.4e-5); // with a horizontal part
  prob.setEarthRateWorld(earthRate);
  prob.gravityWorld_initNew(GravityData{.radius = 9.81, .vec = Vec3(0.0, 0.0, -9.81)}, true);

  // 3 key rigs 0.3 s apart, turning by ~0.5 rad from one to the next
  const int numRigs = 3;
  const int64_t t0 = 1'000'000, dtUs = 300'000;
  for (int i = 0; i < numRigs; i++) {
    const SE3 T_world_body(SO3::exp(Vec3(0.3 * i, -0.3 * i, 0.5 * i) + 0.05 * rnd3()), 2.0 * rnd3());
    prob.inertialPose_set(i, T_world_body.inverse(), rnd3(), 1.5 * rnd3(), t0 + i * dtUs);
  }
  // calibrations (constant) of the main IMU (0) and the second IMU (1); the second IMU's extrinsics:
  // one variable per rig, 0.25 rad apart (a frame taken at the wrong rig shows)
  ImuCalibrationOptions estOpts{true};
  ImuCalibrationJacobianIndices jacInd{estOpts};
  pi::ImuNoiseModelParameters noiseModel;
  ImuCalibParam calib;
  calib.modelParams = pi::factoryImuParams();
  calib.estOpts = &estOpts;
  calib.jacInd = &jacInd;
  for (int s = 0; s < 2; s++) {
    const int64_t idx = prob.imuCalib_addNew(calib, t0, -1, s, true);
    for (int i = 0; i < numRigs; i++) {
      prob.imuCalib_setRef(i, s, int(idx));
    }
  }
  const SE3 extr0(SO3::exp(Vec3(0.4, -0.6, 0.9)), Vec3(0.05, -0.08, 0.02));
  for (int i = 0; i < numRigs; i++) {
    const SE3 extr = SE3(SO3::exp(Vec3(0.0, 0.25 * i, 0.0)), Vec3(0.001 * i, 0.0, 0.0)) * extr0;
    prob.T_Imu_BodyImu_setRef(i, 1, int(prob.T_Imu_BodyImu_addNew(extr, t0 + i * dtUs, -1, 1, false)));
  }

  // pre-integrations (random IMU signal for the Jacobian and covariance; R, dV, dP overwritten
  // below), kept alive at fixed addresses: the factors refer to them
  std::deque<PreIntegrationData> preints;
  struct Added {
    int imu;
    int64_t prev, next;
    PreIntegrationData* preint;
  };
  std::vector<Added> added;
  for (int s = 0; s < 2; s++) {
    for (int i = 0; i + 1 < numRigs; i++) {
      std::vector<pi::ImuMeasurement> meas;
      for (int64_t t = 0; t < 2'000'000; t += 1000) {
        meas.push_back(pi::newImuMeasurement(9.81 * rnd3(), 1.5 * rnd3(), t * 1000));
      }
      preints.push_back(
          pi::computePreIntegration(jacInd, meas, calib.modelParams, noiseModel, 850'000, 1'150'000));
      added.push_back({s, i, i + 1, &preints.back()});
      prob.addInertialFactor(i, i + 1, s, preints.back(), imuLoss);
    }
  }

  // the stores and factor indices of the inertial factors, in the order added (rigs from the
  // variables, as factors.csv does: the second distinct rig is the factor's next rig)
  std::map<const small_thing::VarBase*, int64_t> rigOfVar;
  for (int i = 0; i < numRigs; i++) {
    const auto& p = prob.inertialPose(i);
    rigOfVar[&p.T_bodyImu_world] = i;
    rigOfVar[&p.vel_world] = i;
    rigOfVar[&p.omega] = i;
  }
  struct FactorRef {
    small_thing::FactorStoreBase* store;
    int64_t k;
    int imu;
    int64_t prev, next;
  };
  std::vector<FactorRef> refs;
  for (const auto& [_, store] : opt.factorStores.stores) {
    const bool secondary = store->name().find("SecondaryImuInertialFactor") != std::string::npos;
    if (!secondary && store->name().find("InertialFactor") == std::string::npos) {
      continue;
    }
    for (int64_t k = 0; k < store->numCosts(); k++) {
      std::vector<int64_t> rigs;
      for (int v = 0; store->costVar(k, v); v++) {
        const auto it = rigOfVar.find(store->costVar(k, v));
        if (it != rigOfVar.end() && std::find(rigs.begin(), rigs.end(), it->second) == rigs.end()) {
          rigs.push_back(it->second);
        }
      }
      ASSERT_EQ(rigs.size(), 2u);
      refs.push_back({store.get(), k, secondary ? 1 : 0, rigs[0], rigs[1]});
    }
  }
  ASSERT_EQ(refs.size(), 4u);
  auto preintOf = [&](const FactorRef& r) -> PreIntegrationData& {
    for (auto& a : added) {
      if (a.imu == r.imu && a.prev == r.prev && a.next == r.next) {
        return *a.preint;
      }
    }
    throw std::runtime_error("no pre-integration");
  };
  // this IMU's R_imu_world at a rig
  auto R_imu_world = [&](int imu, int64_t rig) {
    const SO3 R_body_world = prob.inertialPose(rig).T_bodyImu_world.value.so3();
    return imu == 0 ? R_body_world : SO3(prob.T_Imu_BodyImu_value(rig, imu).so3() * R_body_world);
  };

  for (const FactorRef& r : refs) {
    PreIntegrationData& pre = preintOf(r);
    const SO3 R_pw = R_imu_world(r.imu, r.prev), R_nw = R_imu_world(r.imu, r.next);
    const SO3 R_earth = SO3::exp(earthRate * pre.rvp.dtSec);
    // the trajectory's prediction of the preintegrated rotation (InertialFactor's model), and dV,
    // dP set to zero the factor's velocity and position errors
    pre.rvp.R = R_pw * R_earth * R_nw.inverse();
    sensitivity::InertialResidual ir;
    ASSERT_TRUE(sensitivity::inertialResidual(prob, *r.store, r.k, r.next, r.imu, ir));
    pre.rvp.dV -= ir.e.segment<3>(3);
    pre.rvp.dP -= ir.e.segment<3>(6);
    ASSERT_TRUE(sensitivity::inertialResidual(prob, *r.store, r.k, r.next, r.imu, ir));
    EXPECT_LT(ir.e.norm(), 1e-12) << "imu " << r.imu << " rigs " << r.prev << "-" << r.next;
    const Vec3 dV0 = pre.rvp.dV, dP0 = pre.rvp.dP;

    // the gyro's end attitude turned further by +delta about world +z (counter-clockwise seen from
    // above): R_meas = R_pw R_earth exp(delta z) R_wn, i.e. R_world_prevImu R_meas = exp(delta z)
    // (R_world_prevImu R_pred)
    const double delta = 0.01;
    pre.rvp.R = R_pw * R_earth * SO3::exp(Vec3(0.0, 0.0, delta)) * R_nw.inverse();
    ASSERT_TRUE(sensitivity::inertialResidual(prob, *r.store, r.k, r.next, r.imu, ir));
    std::cout << fmt::format(
                     "imu {} rigs {}-{}: gyro +{} rad about world z: e_rot = ({:+.6e}, {:+.6e}, {:+.6e}), "
                     "e_rot_w = ({:+.6e}, {:+.6e}, {:+.6e})",
                     r.imu,
                     r.prev,
                     r.next,
                     delta,
                     ir.e[0],
                     ir.e[1],
                     ir.e[2],
                     ir.rotWorld.x(),
                     ir.rotWorld.y(),
                     ir.rotWorld.z())
              << std::endl;
    EXPECT_GT(ir.rotWorld.z(), 0.0);
    EXPECT_NEAR(ir.rotWorld.z(), delta, 1e-12);
    EXPECT_LT(ir.rotWorld.head<2>().norm(), 1e-12);
    // in the IMU frame at the next rig: delta R_nw z (and not at the prev rig, which differs)
    EXPECT_LT((ir.e.head<3>() - R_nw * Vec3(0.0, 0.0, delta)).norm(), 1e-12);
    EXPECT_GT((ir.e.head<3>() - R_pw * Vec3(0.0, 0.0, delta)).norm(), 1e-3);
    EXPECT_LT(ir.e.tail<6>().norm(), 1e-12);
    // any world axis
    const Vec3 a = rnd3().normalized();
    pre.rvp.R = R_pw * R_earth * SO3::exp(delta * a) * R_nw.inverse();
    ASSERT_TRUE(sensitivity::inertialResidual(prob, *r.store, r.k, r.next, r.imu, ir));
    EXPECT_LT((ir.rotWorld - delta * a).norm(), 1e-12);

    // velocity and position: measured minus predicted, in the IMU frame at the prev rig
    pre.rvp.R = R_pw * R_earth * R_nw.inverse();
    const Vec3 dv = 0.01 * rnd3(), dp = 0.003 * rnd3();
    pre.rvp.dV = dV0 + dv;
    pre.rvp.dP = dP0 + dp;
    ASSERT_TRUE(sensitivity::inertialResidual(prob, *r.store, r.k, r.next, r.imu, ir));
    EXPECT_LT(ir.e.head<3>().norm(), 1e-12);
    EXPECT_LT((ir.e.segment<3>(3) - dv).norm(), 1e-12);
    EXPECT_LT((ir.e.segment<3>(6) - dp).norm(), 1e-12);

    // a general residual: whitened with the factor's precision matrix it is the store's s and
    // whitened error (A = C^-1, C C^T = W^-1, C lower)
    pre.rvp.R = R_pw * R_earth * SO3::exp(0.004 * rnd3()) * R_nw.inverse();
    pre.rvp.dV = dV0 + 0.02 * rnd3();
    pre.rvp.dP = dP0 + 0.005 * rnd3();
    ASSERT_TRUE(sensitivity::inertialResidual(prob, *r.store, r.k, r.next, r.imu, ir));
    std::vector<small_thing::VarBase*> vars;
    std::vector<int> dims;
    Eigen::VectorXd wErr;
    Eigen::MatrixXd wJac;
    double s = 0.0;
    Eigen::Vector3d jet;
    ASSERT_TRUE(r.store->linearizeWhitened(r.k, vars, dims, wErr, wJac, s, jet));
    Eigen::MatrixXd W(9, 9);
    ASSERT_TRUE(r.store->precisionMatrix(r.k, W));
    const double sDump = ir.e.dot(W * ir.e);
    const Mat99 cov = W.inverse();
    const Mat99 C = Eigen::LLT<Mat99>(0.5 * (cov + cov.transpose())).matrixL();
    const Eigen::VectorXd wDump = C.triangularView<Eigen::Lower>().solve(ir.e);
    std::cout << fmt::format(
                     "  whitening: s = {:.12e}, e^T W e = {:.12e} (relative {:.1e}); |A e - wErr| / |wErr| = "
                     "{:.1e}",
                     s,
                     sDump,
                     std::abs(sDump - s) / s,
                     (wDump - wErr).norm() / wErr.norm())
              << std::endl;
    EXPECT_GT(s, 1.0);
    EXPECT_NEAR(sDump / s, 1.0, 1e-12);
    EXPECT_LT((wDump - wErr).norm(), 1e-9 * wErr.norm());
    pre.rvp.R = R_pw * R_earth * R_nw.inverse();
    pre.rvp.dV = dV0;
    pre.rvp.dP = dP0;
  }
}
