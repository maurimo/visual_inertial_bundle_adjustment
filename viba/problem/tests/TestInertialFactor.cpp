/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests of the inertial factor (viba/problem/InertialFactor.cpp, through evaluateInertialFactor and
// inertialInformation of InertialFactor.h: the code the optimizer runs, not a copy of it).
//
//   Jacobians*: analytic Jacobians against central differences, at and away from the
//     pre-integration's evaluation point; the calibration Jacobian also far from it (rotation
//     correction |J d| of 0.25 rad), where only the exact derivative of the corrected rotation
//     passes.
//   ReintegrationLongInterval: the frozen pre-integration corrected to first order for a change of
//     the calibration against the pre-integration recomputed at the changed calibration, on a
//     1.6 s interval that turns by tens of degrees. The rotation rows of the pre-integration's
//     calibration Jacobian are for a perturbation on the left of the preintegrated rotation;
//     applying them on the right (R exp(J d), the code until 2026-12-02) fails here with a
//     mismatch of the order of the correction itself.
//   ResidualCovariance: Monte Carlo of the IMU sample noise; the covariance of the factor's error
//     at the true states against the inverse of the information matrix the factor is weighted
//     with.
// See docs/preintegration_rotation_frame.md.

#include <gtest/gtest.h>
#include <imu_model/ImuCalibParam.h>
#include <preintegration/CompensateJac.h>
#include <preintegration/ImuUtils.h>
#include <preintegration/PreIntegration.h>
#include <small_thing/Common.h>
#include <viba/problem/InertialFactor.h>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>

using namespace visual_inertial_ba;
namespace pi = visual_inertial_ba::preintegration;
using small_thing::NullRef;

namespace {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
template <typename T>
T randVec(std::mt19937& g) {
  T retv;
  for (int i = 0; i < retv.size(); i++) {
    retv.data()[i] = std::normal_distribution<>(0, 1)(g);
  }
  return retv;
}

VecX randVecX(int size, std::mt19937& g) {
  VecX retv(size);
  for (int i = 0; i < retv.size(); i++) {
    retv.data()[i] = std::normal_distribution<>(0, 1)(g);
  }
  return retv;
}

// white-noise IMU signal, 1 kHz (short intervals: the rotation stays small)
std::vector<pi::ImuMeasurement>
genRandomImuMeasurements(std::mt19937& g, int64_t timeStartUs, int64_t timeEndUs) {
  std::vector<pi::ImuMeasurement> retv;
  const int64_t kTimeDeltaUs = 1000;
  for (int64_t t = timeStartUs; t < timeEndUs; t += kTimeDeltaUs) {
    retv.push_back(pi::newImuMeasurement(
        randVec<Vec3>(g) / std::sqrt(3.0) * 9.81 * 2,
        randVec<Vec3>(g) / std::sqrt(3.0) * M_PI,
        t * 1000));
  }
  return retv;
}

// smooth IMU signal, 1 kHz, on [0, 2.4 s]: about 0.8 rad/s of rotation (the 1.6 s interval below
// turns by 63 degrees) and a specific force of about 9-10 m/s^2 with a few m/s^2 of variation
std::vector<pi::ImuMeasurement> genSmoothImuMeasurements() {
  std::vector<pi::ImuMeasurement> retv;
  for (int64_t tUs = 0; tUs <= 2'400'000; tUs += 1000) {
    const double t = tUs * 1e-6;
    const Vec3 gyro(
        0.5 + 0.3 * std::sin(3.0 * t), -0.6 * std::cos(2.0 * t), 0.5 * std::sin(1.1 * t + 0.3));
    const Vec3 accel(
        1.5 * std::sin(2.5 * t), 9.0 + 1.0 * std::cos(1.7 * t), 2.0 * std::sin(1.3 * t + 1.0));
    retv.push_back(pi::newImuMeasurement(accel, gyro, tUs * 1000));
  }
  return retv;
}

// The long interval: 1.6 s. With the factory time offsets (gyro 4.112 ms, accel 2.756 ms) and
// samples on whole milliseconds, its ends fall 0.5 ms (gyro) and 0.14 ms (accel) after a sample,
// so that time offsets moved by up to 0.2 ms do not cross a sample (the pre-integration is then
// linear in them, and its Jacobian exact)
constexpr int64_t kLongStartUs = 300'388;
constexpr int64_t kLongEndUs = kLongStartUs + 1'600'000;

ImuCalibParam makeCalib(
    const ImuMeasurementModelParameters& params,
    const ImuCalibrationOptions& estOpts,
    const ImuCalibrationJacobianIndices& jacInd) {
  ImuCalibParam calib;
  calib.modelParams = params;
  calib.estOpts = &estOpts;
  calib.jacInd = &jacInd;
  return calib;
}

// next state such that the error is exactly zero (no Earth rate)
std::pair<SE3, Vec3> deriveNextState(
    const PreIntegrationData& preint,
    const SE3& prev_T_imu_world,
    const Vec3& prev_vel_world,
    const Vec3& gravity_world) {
  const double dt = preint.rvp.dtSec;
  const SO3& R_prev = prev_T_imu_world.so3();

  // R_next = R_preint^{-1} * R_prev
  const SO3 R_next = preint.rvp.R.inverse() * R_prev;

  // v_next = v_prev + g*dt + R_prev^{-1} * d_v
  const Vec3 next_vel_world =
      prev_vel_world + gravity_world * dt + R_prev.inverse() * preint.rvp.dV;

  // R_preint * t_next = t_prev - R_prev*(v_prev*dt + g*dt^2/2) - d_p
  const Vec3 rhs = prev_T_imu_world.translation() -
      R_prev * (prev_vel_world * dt + gravity_world * (0.5 * dt * dt)) - preint.rvp.dP;
  const Vec3 t_next = preint.rvp.R.inverse() * rhs;

  return {SE3(R_next, t_next), next_vel_world};
}

struct States {
  SE3 prevT;
  Vec3 prevVel;
  SE3 nextT;
  Vec3 nextVel;
  GravityData gravity;
};

// random previous state and gravity, next state from the pre-integration, optionally moved away
States makeStates(std::mt19937& g, const PreIntegrationData& preint, bool perturbNextState) {
  States s;
  s.prevT = SE3(SO3::exp(randVec<Vec3>(g)), randVec<Vec3>(g) * 2.0);
  s.prevVel = randVec<Vec3>(g);
  const Vec3 gravityVec = randVec<Vec3>(g).normalized() * 9.81;
  s.gravity = GravityData{.radius = gravityVec.norm(), .vec = gravityVec};
  std::tie(s.nextT, s.nextVel) = deriveNextState(preint, s.prevT, s.prevVel, gravityVec);
  if (perturbNextState) {
    Vec6 se3Pert;
    se3Pert << randVec<Vec3>(g).normalized() * 0.03, randVec<Vec3>(g).normalized() * 0.087;
    s.nextT = SE3::exp(se3Pert) * s.nextT; // Sophus convention: [trans, rot]
    s.nextVel += randVec<Vec3>(g).normalized() * 0.03;
  }
  return s;
}

Vec9 residual(
    const PreIntegrationData& preint,
    const ImuCalibParam& calib,
    const States& s,
    const Vec3& earthRate = Vec3::Zero()) {
  return evaluateInertialFactor(
      preint,
      earthRate,
      calib,
      s.prevT,
      s.prevVel,
      s.nextT,
      s.nextVel,
      s.gravity,
      NullRef(),
      NullRef(),
      NullRef(),
      NullRef(),
      NullRef(),
      NullRef());
}

struct CalibGroup {
  std::string name;
  int idx; // first tangent index (-1: not estimated)
  int n;
  double step; // perturbation of ReintegrationLongInterval
};

std::vector<CalibGroup> calibGroups(const ImuCalibrationJacobianIndices& j) {
  return {
      {"gyro_bias", j.gyroBiasIdx(), 3, 2e-3}, // rad/s
      {"accel_bias", j.accelBiasIdx(), 3, 2e-2}, // m/s^2
      {"gyro_scale", j.gyroScaleIdx(), 3, 1e-3}, // (tangent: the inverse scale)
      {"accel_scale", j.accelScaleIdx(), 3, 1e-3},
      {"gyro_nonorth", j.gyroNonorthIdx(), 6, 1e-3},
      {"accel_nonorth", j.accelNonorthIdx(), 3, 1e-3},
      {"ref_time_offset", j.referenceImuTimeOffsetIdx(), 1, 2e-4}, // s
      {"gyro_accel_time_offset", j.gyroAccelTimeOffsetIdx(), 1, 2e-4}, // s
  };
}

// ---------------------------------------------------------------------------
// Analytic Jacobians against central differences
// ---------------------------------------------------------------------------
struct JacobianErrors {
  double prevPose = 0, prevVel = 0, nextPose = 0, nextVel = 0, gravity = 0, calib = 0;
};

// largest |numeric - analytic| / max(1, |numeric column|) over the columns of every block
JacobianErrors checkJacobians(
    const PreIntegrationData& preint,
    const ImuCalibParam& calib,
    const States& s,
    const Vec3& earthRate,
    double eps) {
  const int nT = calib.estOpts->errorStateSize();
  Mat9X calibJac(9, nT);
  Mat96 prevPoseJac, nextPoseJac;
  Mat93 prevVelJac, nextVelJac;
  Mat92 gravityJac;
  evaluateInertialFactor(
      preint,
      earthRate,
      calib,
      s.prevT,
      s.prevVel,
      s.nextT,
      s.nextVel,
      s.gravity,
      calibJac,
      prevPoseJac,
      prevVelJac,
      nextPoseJac,
      nextVelJac,
      gravityJac);

  JacobianErrors e;
  auto colErr = [](const Vec9& num, const Vec9& anl) {
    return (num - anl).norm() / std::max(num.norm(), 1.0);
  };
  auto diff = [&](const auto& plus, const auto& minus) {
    return Vec9(
        (residual(preint, calib, plus, earthRate) - residual(preint, calib, minus, earthRate)) /
        (2.0 * eps));
  };
  for (int i = 0; i < 6; i++) {
    Vec6 d = Vec6::Zero();
    d[i] = eps;
    States p = s, m = s;
    p.prevT = SE3::exp(d) * s.prevT;
    m.prevT = SE3::exp(-d) * s.prevT;
    e.prevPose = std::max(e.prevPose, colErr(diff(p, m), prevPoseJac.col(i)));
    p = s;
    m = s;
    p.nextT = SE3::exp(d) * s.nextT;
    m.nextT = SE3::exp(-d) * s.nextT;
    e.nextPose = std::max(e.nextPose, colErr(diff(p, m), nextPoseJac.col(i)));
  }
  for (int i = 0; i < 3; i++) {
    States p = s, m = s;
    p.prevVel[i] += eps;
    m.prevVel[i] -= eps;
    e.prevVel = std::max(e.prevVel, colErr(diff(p, m), prevVelJac.col(i)));
    p = s;
    m = s;
    p.nextVel[i] += eps;
    m.nextVel[i] -= eps;
    e.nextVel = std::max(e.nextVel, colErr(diff(p, m), nextVelJac.col(i)));
  }
  const auto ortho = small_thing::S2::ortho(s.gravity.vec); // 2x3
  for (int i = 0; i < 2; i++) {
    States p = s, m = s;
    p.gravity.vec = s.gravity.vec + ortho.row(i).transpose() * eps;
    m.gravity.vec = s.gravity.vec - ortho.row(i).transpose() * eps;
    e.gravity = std::max(e.gravity, colErr(diff(p, m), gravityJac.col(i)));
  }
  for (int i = 0; i < nT; i++) {
    VecX d = VecX::Zero(nT);
    ImuCalibParam cp = calib, cm = calib;
    d[i] = eps;
    cp.boxPlus(d);
    d[i] = -eps;
    cm.boxPlus(d);
    const Vec9 num =
        (residual(preint, cp, s, earthRate) - residual(preint, cm, s, earthRate)) / (2.0 * eps);
    e.calib = std::max(e.calib, colErr(num, calibJac.col(i)));
  }
  return e;
}

void printJacobianErrors(const char* label, const JacobianErrors& e) {
  std::printf(
      "  %-34s prev_pose %.2e prev_vel %.2e next_pose %.2e next_vel %.2e gravity %.2e calib %.2e\n",
      label,
      e.prevPose,
      e.prevVel,
      e.nextPose,
      e.nextVel,
      e.gravity,
      e.calib);
}

void expectJacobians(const JacobianErrors& e, double tol) {
  EXPECT_LT(e.prevPose, tol);
  EXPECT_LT(e.prevVel, tol);
  EXPECT_LT(e.nextPose, tol);
  EXPECT_LT(e.nextVel, tol);
  EXPECT_LT(e.gravity, tol);
  EXPECT_LT(e.calib, tol);
}

// short random intervals (0.3 s, white-noise signal), calibration at the evaluation point (zero
// correction) or moved from it by 0.05 per tangent component
void runJacobianTest(bool perturbNextState) {
  std::mt19937 g(42);
  ImuCalibrationOptions estOpts(true); // all options
  ImuCalibrationJacobianIndices jacInd(estOpts);
  pi::ImuNoiseModelParameters noiseModel;
  const int nT = estOpts.errorStateSize();
  const Vec3 earthRate(0.0, 3.2e-5, 5.4e-5);

  JacobianErrors worst;
  for (int trial = 0; trial < 50; trial++) {
    ImuMeasurementModelParameters imuParams = pi::factoryImuParams();
    if (trial > 2) {
      pi::boxPlus(imuParams, jacInd, randVecX(nT, g) * 0.05);
    }
    if (trial % 2 == 1) {
      imuParams.dtReferenceAccelSec = imuParams.dtReferenceGyroSec;
    }
    const auto meas = genRandomImuMeasurements(g, 0, 2'000'000);
    const auto preint =
        pi::computePreIntegration(jacInd, meas, imuParams, noiseModel, 850'000, 1'150'000);
    const States s = makeStates(g, preint, perturbNextState);
    ImuCalibParam calib = makeCalib(imuParams, estOpts, jacInd);
    if (trial % 3 == 2) { // away from the evaluation point
      calib.boxPlus(randVecX(nT, g) * 1e-3);
    }
    if (!perturbNextState && trial % 3 != 2) {
      EXPECT_LT(residual(preint, calib, s).norm(), 1e-6) << "trial " << trial;
    }
    const Vec3 earth = trial % 2 ? earthRate : Vec3(Vec3::Zero());
    const JacobianErrors e = checkJacobians(preint, calib, s, earth, 1e-7);
    worst.prevPose = std::max(worst.prevPose, e.prevPose);
    worst.prevVel = std::max(worst.prevVel, e.prevVel);
    worst.nextPose = std::max(worst.nextPose, e.nextPose);
    worst.nextVel = std::max(worst.nextVel, e.nextVel);
    worst.gravity = std::max(worst.gravity, e.gravity);
    worst.calib = std::max(worst.calib, e.calib);
  }
  printJacobianErrors(
      perturbNextState ? "short intervals, nonzero error:" : "short intervals, zero error:", worst);
  expectJacobians(worst, 1e-5);
}

} // namespace

TEST(TestInertialFactor, JacobiansAtZero) {
  runJacobianTest(false);
}

TEST(TestInertialFactor, JacobiansAtNonzero) {
  runJacobianTest(true);
}

// The calibration far from the pre-integration's evaluation point: rotation correction |J d| of
// 0, 0.05, 0.15 and 0.25 rad on the long interval. The derivative of the corrected rotation has to
// be exact at any size of J d: d/dc of -log(exp(-c) R^-1 A) is Jl^-1(.) Jl(-c), with
// c = R^-1 J d. (Adj(R^-1 exp(-J d)) Jl^-1(-J d) instead of R^-1 Jl(-J d), the form of a February
// version of the fix, is off by about |J d|^2 / 12 relative and fails here.)
TEST(TestInertialFactor, JacobiansFarFromEvaluationPoint) {
  std::mt19937 g(7);
  ImuCalibrationOptions estOpts(true);
  ImuCalibrationJacobianIndices jacInd(estOpts);
  pi::ImuNoiseModelParameters noiseModel;
  const int nT = estOpts.errorStateSize();
  const auto meas = genSmoothImuMeasurements();
  const ImuMeasurementModelParameters params0 = pi::factoryImuParams();
  const auto preint =
      pi::computePreIntegration(jacInd, meas, params0, noiseModel, kLongStartUs, kLongEndUs);
  std::printf(
      "  long interval: %.2f s, rotation %.1f deg\n",
      preint.rvp.dtSec,
      preint.rvp.R.log().norm() * 180.0 / M_PI);

  // a direction in the calibration with every component, steps as in ReintegrationLongInterval
  VecX dir = VecX::Zero(nT);
  for (const auto& grp : calibGroups(jacInd)) {
    for (int k = 0; k < grp.n; k++) {
      dir[grp.idx + k] = grp.step * std::normal_distribution<>(0, 1)(g);
    }
  }
  const double rotPerUnit = (preint.J * dir).head<3>().norm();

  const Vec3 earthRate(0.0, 3.2e-5, 5.4e-5);
  for (const double rot : {0.0, 0.05, 0.15, 0.25}) {
    for (const bool perturb : {false, true}) {
      ImuCalibParam calib = makeCalib(params0, estOpts, jacInd);
      calib.boxPlus(dir * (rot / rotPerUnit));
      const States s = makeStates(g, preint, perturb);
      const JacobianErrors e = checkJacobians(preint, calib, s, earthRate, 1e-6);
      char label[64];
      std::snprintf(
          label, sizeof(label), "|J d| %.2f rad, %s error:", rot, perturb ? "nonzero" : "zero");
      printJacobianErrors(label, e);
      expectJacobians(e, 1e-6);
    }
  }
}

// ---------------------------------------------------------------------------
// Linearization stability (short random intervals): the factor with the pre-integration computed
// at a perturbed calibration and its first-order correction back to the calibration of the
// states changes the error by little
// ---------------------------------------------------------------------------
namespace {
void runLinearizationStabilityTest(bool perturbNextState) {
  std::mt19937 g(99);
  ImuCalibrationOptions estOpts(true);
  ImuCalibrationJacobianIndices jacInd(estOpts);
  pi::ImuNoiseModelParameters noiseModel;
  const int nT = estOpts.errorStateSize();

  const double targetCorrection = 1e-3;
  const double epsMax = 1e-3;
  const double epsMin = 1e-8;
  double maxDelta = 0, maxDeltaTime = 0;
  for (int trial = 0; trial < 30; trial++) {
    ImuMeasurementModelParameters imuParams = pi::factoryImuParams();
    if (trial > 2) {
      pi::boxPlus(imuParams, jacInd, randVecX(nT, g) * 0.05);
    }
    if (trial % 2 == 1) {
      imuParams.dtReferenceAccelSec = imuParams.dtReferenceGyroSec;
    }
    const auto meas = genRandomImuMeasurements(g, 0, 2'000'000);
    const auto preint =
        pi::computePreIntegration(jacInd, meas, imuParams, noiseModel, 850'000, 1'150'000);
    const States s = makeStates(g, preint, perturbNextState);
    const ImuCalibParam calib = makeCalib(imuParams, estOpts, jacInd);
    const Vec9 resBase = residual(preint, calib, s);
    for (int i = 0; i < nT; i++) {
      const bool isTimeOffset =
          i == jacInd.referenceImuTimeOffsetIdx() || i == jacInd.gyroAccelTimeOffsetIdx();
      const double jColNorm = std::max(preint.J.col(i).norm(), 1e-10);
      const double eps =
          std::clamp(targetCorrection / jColNorm, epsMin, isTimeOffset ? 1e-7 : epsMax);
      if (jColNorm * jColNorm * eps > 0.1) {
        continue;
      }
      VecX delta = VecX::Zero(nT);
      delta[i] = eps;
      ImuMeasurementModelParameters perturbed = imuParams;
      pi::boxPlus(perturbed, jacInd, delta);
      const auto perturbedPreint =
          pi::computePreIntegration(jacInd, meas, perturbed, noiseModel, 850'000, 1'150'000);
      const Vec9 deltaRes = residual(perturbedPreint, calib, s) - resBase;
      const double d = deltaRes.lpNorm<Eigen::Infinity>() / eps;
      double& worst = isTimeOffset ? maxDeltaTime : maxDelta;
      worst = std::max(worst, d);
    }
  }
  std::printf(
      "  short intervals, %s error: max |error change| / step %.3e (time offsets %.3e)\n",
      perturbNextState ? "nonzero" : "zero",
      maxDelta,
      maxDeltaTime);
  EXPECT_LT(maxDelta, 2e-1);
  EXPECT_LT(maxDeltaTime, 2e-1);
}
} // namespace

TEST(TestInertialFactor, LinearizationStabilityAtZero) {
  runLinearizationStabilityTest(false);
}

TEST(TestInertialFactor, LinearizationStabilityAtNonzero) {
  runLinearizationStabilityTest(true);
}

// ---------------------------------------------------------------------------
// First-order correction against re-integration, long interval with a large rotation
// ---------------------------------------------------------------------------
// For each tangent component of the IMU calibration, moved by a small step d from the
// pre-integration's evaluation point c0 (c1 = c0 [+] d):
//   r_base  = error(preint(c0), c0)   (no correction)
//   r_corr  = error(preint(c0), c1)   (frozen pre-integration + first-order correction J d)
//   r_reint = error(preint(c1), c1)   (pre-integrated again at c1, no correction)
// at the same states. Per block (rotation, velocity, position), the mismatch |r_corr - r_reint|
// must be small against the effect |r_reint - r_base| (second order: the ratio is of the order of
// the relative size of the step, at most 8e-3 here; it can be larger where the first-order effect
// on a block happens to be small). With the correction applied on the wrong side of the rotation
// the ratio of the rotation block is |(I - R^T) u| / |u| for the correction's direction u, up to
// 2 sin(theta / 2), about 1 for the 63 degrees of this interval.
TEST(TestInertialFactor, ReintegrationLongInterval) {
  std::mt19937 g(5);
  ImuCalibrationOptions estOpts(true);
  ImuCalibrationJacobianIndices jacInd(estOpts);
  pi::ImuNoiseModelParameters noiseModel;
  const int nT = estOpts.errorStateSize();
  const auto meas = genSmoothImuMeasurements();
  const ImuMeasurementModelParameters params0 = pi::factoryImuParams();
  const auto preint0 =
      pi::computePreIntegration(jacInd, meas, params0, noiseModel, kLongStartUs, kLongEndUs);
  const ImuCalibParam calib0 = makeCalib(params0, estOpts, jacInd);
  const States s = makeStates(g, preint0, true);
  const Vec9 rBase = residual(preint0, calib0, s);
  std::printf(
      "  long interval: %.2f s, rotation %.1f deg; per component: effect |r_reint - r_base| and "
      "ratio |r_corr - r_reint| / effect, rotation / velocity / position\n",
      preint0.rvp.dtSec,
      preint0.rvp.R.log().norm() * 180.0 / M_PI);

  const char* blockName[3] = {"rot", "vel", "pos"};
  for (const auto& grp : calibGroups(jacInd)) {
    ASSERT_GE(grp.idx, 0);
    double worst[3] = {0, 0, 0};
    for (int k = 0; k < grp.n; k++) {
      VecX d = VecX::Zero(nT);
      d[grp.idx + k] = grp.step;
      ImuCalibParam calib1 = calib0;
      calib1.boxPlus(d);
      const auto preint1 = pi::computePreIntegration(
          jacInd, meas, calib1.modelParams, noiseModel, kLongStartUs, kLongEndUs);
      const Vec9 rCorr = residual(preint0, calib1, s);
      const Vec9 rReint = residual(preint1, calib1, s);
      std::string line = "    " + grp.name + "[" + std::to_string(k) + "]";
      line.resize(30, ' ');
      for (int b = 0; b < 3; b++) {
        const double effect = (rReint - rBase).segment<3>(3 * b).norm();
        const double mismatch = (rCorr - rReint).segment<3>(3 * b).norm();
        char buf[80];
        if (effect > 1e-9) { // (no effect: the accelerometer on the rotation)
          const double ratio = mismatch / effect;
          worst[b] = std::max(worst[b], ratio);
          std::snprintf(buf, sizeof(buf), " %s %.2e r=%.2e", blockName[b], effect, ratio);
        } else {
          std::snprintf(
              buf, sizeof(buf), " %s %.2e (mismatch %.1e)", blockName[b], effect, mismatch);
          EXPECT_LT(mismatch, 1e-9) << grp.name << "[" << k << "] " << blockName[b];
        }
        line += buf;
      }
      std::printf("%s\n", line.c_str());
    }
    for (int b = 0; b < 3; b++) {
      EXPECT_LT(worst[b], 2e-2) << grp.name << ", " << blockName[b]
                                << ": first-order correction and re-integration disagree";
    }
  }
}

// ---------------------------------------------------------------------------
// Covariance of the error from the IMU sample noise
// ---------------------------------------------------------------------------
// The samples of the long interval with independent Gaussian noise (the noise model's per-sample
// variances), pre-integrated at the true calibration; the factor's error at the true states (those
// of the noise-free pre-integration) is then the effect of the noise alone. Its empirical
// covariance C over N draws, against the model covariance M = inverse of inertialInformation:
// whitened, L^-1 C L^-T - I with M = L L^T, has entries of the order of 1/sqrt(N) when M is right,
// and E[e^T M^-1 e] = trace(M^-1 C) is 9. Printed also for rvpCov as it is and with its rotation
// rows and columns turned by R^T (the rotation noise of rvpCov is on the left of R, the factor's
// rotation error is R^T times it).
namespace {
struct CovCheck {
  double maxWhitened; // max |L^-1 C L^-T - I|
  double meanChi2; // trace(M^-1 C)
  Mat33 blockMax; // max |C - M| / sqrt(C_ii C_jj) per 3x3 block
};

CovCheck checkCovariance(const Mat99& C, const Mat99& M) {
  CovCheck r;
  const Eigen::LLT<Mat99> llt(M);
  const Mat99 Linv = llt.matrixL().solve(Mat99::Identity());
  r.maxWhitened = (Linv * C * Linv.transpose() - Mat99::Identity()).cwiseAbs().maxCoeff();
  r.meanChi2 = llt.solve(C).trace();
  for (int a = 0; a < 3; a++) {
    for (int b = 0; b < 3; b++) {
      double m = 0;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          const int ii = 3 * a + i, jj = 3 * b + j;
          m = std::max(m, std::abs(C(ii, jj) - M(ii, jj)) / std::sqrt(C(ii, ii) * C(jj, jj)));
        }
      }
      r.blockMax(a, b) = m;
    }
  }
  return r;
}

void printCovCheck(const char* label, const CovCheck& c) {
  std::printf(
      "  %-28s max|whitened - I| %.3f  E[chi2] %.3f (9)  max |C - M|/sqrt(C_ii C_jj): "
      "rot-rot %.3f rot-vel %.3f rot-pos %.3f vel-vel %.3f vel-pos %.3f pos-pos %.3f\n",
      label,
      c.maxWhitened,
      c.meanChi2,
      c.blockMax(0, 0),
      c.blockMax(0, 1),
      c.blockMax(0, 2),
      c.blockMax(1, 1),
      c.blockMax(1, 2),
      c.blockMax(2, 2));
}
} // namespace

TEST(TestInertialFactor, ResidualCovariance) {
  std::mt19937 g(11);
  ImuCalibrationOptions estOpts(true);
  ImuCalibrationJacobianIndices jacInd(estOpts);
  pi::ImuNoiseModelParameters noiseModel;
  const ImuMeasurementModelParameters params0 = pi::factoryImuParams();
  const ImuCalibParam calib0 = makeCalib(params0, estOpts, jacInd);

  // the samples around the interval only (speed)
  std::vector<pi::ImuMeasurement> meas;
  for (const auto& m : genSmoothImuMeasurements()) {
    if (m.timestampNs >= (kLongStartUs - 20'000) * 1000 &&
        m.timestampNs <= (kLongEndUs + 20'000) * 1000) {
      meas.push_back(m);
    }
  }
  const auto preintTrue =
      pi::computePreIntegration(jacInd, meas, params0, noiseModel, kLongStartUs, kLongEndUs);
  const States s = makeStates(g, preintTrue, false);
  EXPECT_LT(residual(preintTrue, calib0, s).norm(), 1e-9);

  const Vec3 gyroStd = noiseModel.gyroSampleVarianceRad2Sec2.cwiseSqrt();
  const Vec3 accelStd = noiseModel.accelSampleVarianceM2Sec4.cwiseSqrt();
  constexpr int kDraws = 2500;
  Mat99 C = Mat99::Zero();
  Vec9 mean = Vec9::Zero();
  std::normal_distribution<> n01(0.0, 1.0);
  auto noisy = meas;
  for (int k = 0; k < kDraws; k++) {
    for (size_t i = 0; i < meas.size(); i++) {
      for (int a = 0; a < 3; a++) {
        noisy[i].gyroRadSec[a] = meas[i].gyroRadSec[a] + gyroStd[a] * n01(g);
        noisy[i].accelMSec2[a] = meas[i].accelMSec2[a] + accelStd[a] * n01(g);
      }
    }
    PreIntegrationData p = preintTrue;
    p.rvp = pi::integrateMeasurements(noisy, params0, kLongStartUs, kLongEndUs);
    const Vec9 e = residual(p, calib0, s);
    mean += e;
    C += e * e.transpose();
  }
  mean /= kDraws;
  C /= kDraws; // (about the true value 0: the noise has zero mean)

  const Mat99& raw = preintTrue.rvpCov;
  Mat99 turned = raw;
  const Mat33 Rt = preintTrue.rvp.R.inverse().matrix();
  turned.topRows<3>() = (Rt * turned.topRows<3>()).eval();
  turned.leftCols<3>() = (turned.leftCols<3>() * Rt.transpose()).eval();
  const Mat99 model = inertialInformation(preintTrue).inverse();

  std::printf(
      "  %d draws, rotation %.1f deg, |mean| / sigma: rot %.3f vel %.3f pos %.3f\n",
      kDraws,
      preintTrue.rvp.R.log().norm() * 180.0 / M_PI,
      mean.head<3>().norm() / std::sqrt(C.topLeftCorner<3, 3>().trace() / kDraws),
      mean.segment<3>(3).norm() / std::sqrt(C.block<3, 3>(3, 3).trace() / kDraws),
      mean.tail<3>().norm() / std::sqrt(C.bottomRightCorner<3, 3>().trace() / kDraws));
  const CovCheck cRaw = checkCovariance(C, raw);
  const CovCheck cTurned = checkCovariance(C, turned);
  const CovCheck cModel = checkCovariance(C, model);
  printCovCheck("rvpCov as it is:", cRaw);
  printCovCheck("rvpCov turned by R^T:", cTurned);
  printCovCheck("inertialInformation^-1:", cModel);

  EXPECT_LT(cModel.maxWhitened, 0.15);
  EXPECT_NEAR(cModel.meanChi2, 9.0, 0.3);
  // (the check is sensitive: rvpCov as it is, with its rotation noise in the wrong frame, fails)
  EXPECT_GT(cRaw.maxWhitened, 0.2);
}
