/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Synthetic consistency test of the two-IMU inertial factors (2026-12-10, SD-parity work):
// a rigid body with head-like motion (rates up to ~2 rad/s, angular accelerations up to ~6 rad/s^2,
// walking bob), a body (right) IMU at 1 kHz and a second (left) IMU at 800 Hz on its own time
// stamps, at the Aria factory lever arm (0.129 m) and a non-trivial relative rotation, both with
// non-ideal calibrations (scales, non-orthogonality, biases, time offsets). Key rigs 1.6 s apart,
// off the sample grids. Every factor is evaluated at the TRUE states and calibration:
//   main       the body IMU's factor
//   sec/sep    SecondaryImuInertialFactor, separate extrinsics (direct form)
//   sec/com    the same, one extrinsics variable
//   chained    second IMU chained through a camera (Common form)
//   hybrid     --imu-secondary-accel-main-gyro: the left accelerometer on the body gyro (the
//              preintegration as SingleSessionAdapter::generatePreintegration builds it)
// for sample sets that match VI-BA's hold convention exactly (each sample = the mean of the signal
// over the period ending at its time stamp) and for point samples (the physical signal at the
// stamp), the latter with the model's time offsets as they are and moved by half a sample period.
// Errors are printed per component (rad, m/s, m) and whitened by the preintegration covariance
// (Mahalanobis) and by SD-like diagonal sigmas. A second part perturbs the calibration and
// compares the frozen preintegration + its first-order correction with a re-integration.

#include <gtest/gtest.h>
#include <imu_model/ImuCalibParam.h>
#include <preintegration/CompensateJac.h>
#include <preintegration/ImuUtils.h>
#include <preintegration/PreIntegration.h>
#include <small_thing/Common.h>
#include <viba/problem/InertialFactor.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace visual_inertial_ba;
namespace pi = visual_inertial_ba::preintegration;

namespace {

const Vec3 kGravity(0.0, 0.0, -9.81);

// ---- the motion (world from body = right IMU) ----
SO3 R_wb(double t) {
  const double yaw = 0.6 * std::sin(1.3 * t) + 0.4 * std::sin(3.1 * t + 1.0);
  const double pitch = 0.25 * std::sin(2.2 * t + 0.5) + 0.05 * std::sin(2 * M_PI * 1.8 * t);
  const double roll = 0.15 * std::sin(1.7 * t + 2.0) + 0.03 * std::sin(2 * M_PI * 0.9 * t);
  static const SO3 base = SO3::exp(Vec3(0.3, -0.2, 0.9));
  static const SO3 imu = SO3::exp(Vec3(1.2, 0.4, -0.7)); // body axes oblique to the head axes
  return base * SO3::exp(Vec3(0, 0, yaw)) * SO3::exp(Vec3(0, pitch, 0)) *
      SO3::exp(Vec3(roll, 0, 0)) * imu;
}
Vec3 pos(double t) {
  return Vec3(
      1.2 * t + 0.03 * std::sin(2 * M_PI * 0.9 * t + 0.3),
      0.2 * std::sin(0.4 * t) + 0.02 * std::sin(2 * M_PI * 0.9 * t),
      1.6 + 0.02 * std::sin(2 * M_PI * 1.8 * t));
}
Vec3 vel(double t) {
  const double a = 2 * M_PI * 0.9, b = 2 * M_PI * 1.8;
  return Vec3(
      1.2 + 0.03 * a * std::cos(a * t + 0.3),
      0.08 * std::cos(0.4 * t) + 0.02 * a * std::cos(a * t),
      0.02 * b * std::cos(b * t));
}
Vec3 acc(double t) {
  const double a = 2 * M_PI * 0.9, b = 2 * M_PI * 1.8;
  return Vec3(
      -0.03 * a * a * std::sin(a * t + 0.3),
      -0.032 * std::sin(0.4 * t) - 0.02 * a * a * std::sin(a * t),
      -0.02 * b * b * std::sin(b * t));
}
Vec3 omega(double t) { // body rate in the body frame
  const double h = 1e-5;
  return (R_wb(t - h).inverse() * R_wb(t + h)).log() / (2 * h);
}
Vec3 omegaDot(double t) {
  const double h = 1e-4;
  return (omega(t + h) - omega(t - h)) / (2 * h);
}
Vec3 forceBody(double t) {
  return R_wb(t).inverse() * (acc(t) - kGravity);
}

// ---- the second IMU: T_imu_body (body -> imu), lever = its position in the body frame ----
const Vec3 kLever(0.01731914, -0.10229712, 0.07711392); // Aria factory, right -> left (0.129 m)
const SO3 kR_ib = SO3::exp(Vec3(0.02, -0.35, 0.05));
SE3 T_imu_body() {
  return SE3(kR_ib, -(kR_ib * kLever));
}
Vec3 omegaSec(double t) {
  return kR_ib * omega(t);
}
Vec3 forceSec(double t) {
  const Vec3 w = omega(t);
  return kR_ib * (forceBody(t) + omegaDot(t).cross(kLever) + w.cross(w.cross(kLever)));
}

// ---- calibrations ----
Mat33 rowsNormalized(const Mat33& m) {
  Mat33 r = m;
  for (int i = 0; i < 3; i++) {
    r.row(i).normalize();
  }
  return r;
}
ImuMeasurementModelParameters modelRight(bool gSens) {
  ImuMeasurementModelParameters p;
  p.gyroScaleVec = Vec3(1.002, 0.998, 1.0015);
  p.accelScaleVec = Vec3(1.003, 0.997, 1.001);
  p.gyroBiasRadSec = Vec3(0.002, -0.001, 0.003);
  p.accelBiasMSec2 = Vec3(0.05, -0.03, 0.08);
  Mat33 gn;
  gn << 1, 0.002, -0.001, 0.0015, 1, 0.003, -0.002, 0.001, 1;
  p.gyroNonorth = rowsNormalized(gn);
  Mat33 an;
  an << 1, 0.003, -0.002, 0, 1, 0.0025, 0, 0, 1;
  p.accelNonorth = rowsNormalized(an);
  p.dtReferenceGyroSec = 0.004145617647629558;
  p.dtReferenceAccelSec = 0.003121113385260698;
  if (gSens) {
    p.gyroGSensitivity << 2e-4, -1e-4, 5e-5, 1e-4, 1.5e-4, -2e-4, -5e-5, 1e-4, 2.5e-4;
  }
  return p;
}
ImuMeasurementModelParameters modelLeft() {
  ImuMeasurementModelParameters p;
  p.gyroScaleVec = Vec3(0.9985, 1.002, 0.999);
  p.accelScaleVec = Vec3(0.998, 1.002, 1.0035);
  p.gyroBiasRadSec = Vec3(-0.0015, 0.0025, -0.002);
  p.accelBiasMSec2 = Vec3(-0.04, 0.06, -0.05);
  Mat33 gn;
  gn << 1, -0.0015, 0.002, 0.001, 1, -0.002, 0.0025, -0.001, 1;
  p.gyroNonorth = rowsNormalized(gn);
  Mat33 an;
  an << 1, -0.002, 0.003, 0, 1, -0.0015, 0, 0, 1;
  p.accelNonorth = rowsNormalized(an);
  p.dtReferenceGyroSec = 0.001865314207966733;
  p.dtReferenceAccelSec = 0.001370634368416524;
  return p;
}

// ---- samples ----
enum class Sampling { Hold, Point };
// raw samples of a sensor with true signals w(t), f(t), model p, stamps phase + k period [ns]
std::vector<pi::ImuMeasurement> makeSamples(
    const std::function<Vec3(double)>& w,
    const std::function<Vec3(double)>& f,
    const ImuMeasurementModelParameters& p,
    int64_t phaseNs,
    int64_t periodNs,
    double endSec,
    Sampling sampling) {
  const double h = periodNs * 1e-9;
  auto value = [&](const std::function<Vec3(double)>& s, double tTrue) -> Vec3 {
    if (sampling == Sampling::Point) {
      return s(tTrue);
    }
    // mean over (tTrue - h, tTrue], Simpson with 16 intervals
    const int n = 16;
    Vec3 sum = s(tTrue - h) + s(tTrue);
    for (int i = 1; i < n; i++) {
      sum += (i % 2 ? 4.0 : 2.0) * s(tTrue - h + h * i / n);
    }
    return sum / (3.0 * n);
  };
  const Mat33 Sg = p.getGyroScaleMat(), Sa = p.getAccelScaleMat();
  std::vector<pi::ImuMeasurement> out;
  for (int64_t ts = phaseNs; ts * 1e-9 < endSec; ts += periodNs) {
    const Vec3 fTrue = value(f, ts * 1e-9 - p.dtReferenceAccelSec);
    const Vec3 wTrue = value(w, ts * 1e-9 - p.dtReferenceGyroSec);
    // compensated = S^-1 raw - b (accel); S^-1 raw - G raw_a - b (gyro)
    const Vec3 rawA = Sa * (fTrue + p.accelBiasMSec2);
    const Vec3 rawG = Sg * (wTrue + p.gyroBiasRadSec + p.gyroGSensitivity * rawA);
    out.push_back(pi::newImuMeasurement(rawA, rawG, ts));
  }
  return out;
}

struct ImuSetup2 {
  ImuCalibrationOptions estOpts{true};
  ImuCalibrationJacobianIndices jacInd{estOpts};
  pi::ImuNoiseModelParameters noise;
  ImuSetup2() {
    noise.gyroSampleVarianceRad2Sec2.setConstant(3.70203688953404e-4); // imu_noise.json
    noise.accelSampleVarianceM2Sec4.setConstant(9.01e-3);
  }
};

ImuCalibParam makeCalib(const ImuSetup2& s, const ImuMeasurementModelParameters& params) {
  ImuCalibParam calib;
  calib.modelParams = params;
  calib.estOpts = &s.estOpts;
  calib.jacInd = &s.jacInd;
  return calib;
}

// the hybrid preintegration, as SingleSessionAdapter::generatePreintegration /
// imuHybridMeasurements (InertialFactors.cpp; legacy: the resampling before the 2026-12-10
// hold-centre fix, --imu-hybrid-legacy-resample)
PreIntegrationData hybridPreint(
    const ImuSetup2& s,
    const std::vector<pi::ImuMeasurement>& body,
    const std::vector<pi::ImuMeasurement>& own,
    const ImuMeasurementModelParameters& bodyModel,
    const ImuMeasurementModelParameters& measModel,
    const Mat33& R,
    int64_t t0Us,
    int64_t t1Us,
    bool legacy = false) {
  std::vector<pi::ImuMeasurement> hybrid = body;
  // hold-centre shift (h_own - h_body) / 2 of the fixed resampling (stamps are regular here)
  const int64_t shiftNs = legacy ? 0
                                 : ((own[1].timestampNs - own[0].timestampNs) -
                                    (body[1].timestampNs - body[0].timestampNs)) / 2;
  size_t j = 0;
  for (auto& m : hybrid) {
    const int64_t t = m.timestampNs + shiftNs;
    while (j + 2 < own.size() && own[j + 1].timestampNs <= t) {
      j++;
    }
    const double span = double(own[j + 1].timestampNs - own[j].timestampNs);
    const double a = std::clamp(double(t - own[j].timestampNs) / span, 0.0, 1.0);
    m.accelMSec2 = (1.0 - a) * own[j].accelMSec2 + a * own[j + 1].accelMSec2;
  }
  auto hybridModel = measModel;
  hybridModel.gyroScaleVec = bodyModel.gyroScaleVec;
  hybridModel.gyroNonorth = bodyModel.gyroNonorth * R.transpose();
  hybridModel.gyroBiasRadSec = R * bodyModel.gyroBiasRadSec;
  hybridModel.gyroGSensitivity = R * bodyModel.gyroGSensitivity * R.transpose();
  hybridModel.gyroNonLinearity = bodyModel.gyroNonLinearity;
  hybridModel.dtReferenceGyroSec = bodyModel.dtReferenceGyroSec;
  auto preint = pi::computePreIntegration(s.jacInd, hybrid, hybridModel, s.noise, t0Us, t1Us);
  const auto& jacInd = s.jacInd;
  const auto zeroCols = [&preint](int idx, int n) {
    if (idx >= 0) {
      preint.J.middleCols(idx, n).setZero();
    }
  };
  zeroCols(jacInd.gyroBiasIdx(), 3);
  zeroCols(jacInd.gyroScaleIdx(), 3);
  zeroCols(jacInd.gyroNonorthIdx(), 6);
  zeroCols(jacInd.referenceImuTimeOffsetIdx(), 1);
  zeroCols(jacInd.gyroAccelTimeOffsetIdx(), 1);
  zeroCols(jacInd.gyroGSensitivityIdx(), 9);
  zeroCols(jacInd.gyroNonLinearityIdx(), 3 * jacInd.gyroNonLinearityOrds());
  preint.calibEvalPoint = measModel;
  return preint;
}

SE3 T_imu_world(double t) { // body IMU: world -> body
  const SO3 R = R_wb(t);
  return SE3(R.inverse(), -(R.inverse() * pos(t)));
}

struct Stats {
  double rot = 0, vel = 0, pos = 0, maha = 0, diagMain = 0, diagSec = 0;
  void add(const Vec9& e, const PreIntegrationData& pre) {
    rot = std::max(rot, e.head<3>().norm());
    vel = std::max(vel, e.segment<3>(3).norm());
    pos = std::max(pos, e.tail<3>().norm());
    maha = std::max(maha, std::sqrt(e.dot(inertialInformation(pre) * e)));
    // SD-like diagonal sigmas (--inertial-diag-sigmas 5e-4,3e-3 / extra 0.5,3e-3, floors 1e-4, 1e-3)
    const double dt = pre.rvp.dtSec;
    auto diag = [&](double g, double a) {
      const double sr = g * std::sqrt(dt) + 1e-4, sv = a * std::sqrt(dt),
                   sp = a * std::sqrt(dt) * dt / 2 + 1e-3;
      return std::sqrt(
          e.head<3>().squaredNorm() / (sr * sr) + e.segment<3>(3).squaredNorm() / (sv * sv) +
          e.tail<3>().squaredNorm() / (sp * sp));
    };
    diagMain = std::max(diagMain, diag(5e-4, 3e-3));
    diagSec = std::max(diagSec, diag(0.5, 3e-3));
  }
  void print(const char* what) const {
    std::printf(
        "    %-9s max |rot| %.2e rad  |vel| %.2e m/s  |pos| %.2e m   Mahalanobis %.2e   diag-sigma "
        "norm (main %.2e, extra %.2e)\n",
        what, rot, vel, pos, maha, diagMain, diagSec);
  }
};

struct Scenario {
  const char* name;
  Sampling sampling;
  bool halfShift; // model time offsets = true - half a sample period (point samples centred)
  bool gSens;
};

} // namespace

TEST(TestTwoImuSynthetic, TrueStateResiduals) {
  ImuSetup2 setup;
  const double endSec = 12.0;
  const int64_t periodR = 1'000'000, periodL = 1'250'000; // 1 kHz, 800 Hz
  const int64_t phaseR = 123'457, phaseL = 777'777;
  std::vector<int64_t> rigsUs;
  for (int k = 0; k < 6; k++) {
    rigsUs.push_back(1'000'000 + k * 1'613'700 + (k * 7919) % 997);
  }
  // camera for the chained form (T_cam_body), link T_imu_cam = T_imu_body T_cam_body^-1
  const SE3 T_cam_body(SO3::exp(Vec3(0.4, -1.1, 0.3)), Vec3(0.03, -0.05, 0.01));
  const SE3 T_imu_cam = T_imu_body() * T_cam_body.inverse();

  std::vector<Scenario> scenarios = {
      {"hold-consistent samples (each = mean over the period ending at its stamp)", Sampling::Hold, false, false},
      {"point samples, model time offsets = true ones", Sampling::Point, false, false},
      {"point samples, model time offsets = true - half a period", Sampling::Point, true, false},
      {"hold-consistent samples, body gyro g-sensitivity", Sampling::Hold, false, true},
  };
  for (const auto& sc : scenarios) {
    const auto trueR = modelRight(sc.gSens), trueL = modelLeft();
    const auto measR = makeSamples(omega, forceBody, trueR, phaseR, periodR, endSec, sc.sampling);
    const auto measL = makeSamples(omegaSec, forceSec, trueL, phaseL, periodL, endSec, sc.sampling);
    auto modR = trueR, modL = trueL;
    if (sc.halfShift) {
      modR.dtReferenceGyroSec -= 0.5 * periodR * 1e-9;
      modR.dtReferenceAccelSec -= 0.5 * periodR * 1e-9;
      modL.dtReferenceGyroSec -= 0.5 * periodL * 1e-9;
      modL.dtReferenceAccelSec -= 0.5 * periodL * 1e-9;
    }
    std::printf("\n  %s\n", sc.name);
    Stats sMain, sSep, sCom, sChain, sHyb, sHybLegacy, sHybPrior;
    double omegaPriorErr = 0.0;
    for (size_t k = 0; k + 1 < rigsUs.size(); k++) {
      const int64_t t0 = rigsUs[k], t1 = rigsUs[k + 1];
      const double s0 = t0 * 1e-6, s1 = t1 * 1e-6;
      const auto preR = pi::computePreIntegration(setup.jacInd, measR, modR, setup.noise, t0, t1);
      const auto preL = pi::computePreIntegration(setup.jacInd, measL, modL, setup.noise, t0, t1);
      const auto preH =
          hybridPreint(setup, measR, measL, modR, modL, kR_ib.matrix(), t0, t1);
      InertialFactorArgs a;
      a.calib = makeCalib(setup, modR);
      a.prevT = T_imu_world(s0);
      a.nextT = T_imu_world(s1);
      a.prevVel = vel(s0);
      a.nextVel = vel(s1);
      a.gravity = GravityData{.radius = kGravity.norm(), .vec = kGravity};
      const Vec3 noEarth = Vec3::Zero();
      sMain.add(evaluateInertialFactorVariant(preR, noEarth, a, nullptr), preR);
      a.secondary = true;
      a.calib = makeCalib(setup, modL);
      a.prevOmega = omega(s0);
      a.nextOmega = omega(s1);
      a.prevExtr = a.nextExtr = T_imu_body();
      sSep.add(evaluateInertialFactorVariant(preL, noEarth, a, nullptr), preL);
      InertialFactorArgs c = a;
      c.commonExtrinsics = true;
      sCom.add(evaluateInertialFactorVariant(preL, noEarth, c, nullptr), preL);
      InertialFactorArgs ch = a;
      ch.chain = ImuExtrChain::Common;
      ch.prevLink = ch.nextLink = T_imu_cam;
      ch.prevCam = ch.nextCam = T_cam_body;
      sChain.add(evaluateInertialFactorVariant(preL, noEarth, ch, nullptr), preL);
      sHyb.add(evaluateInertialFactorVariant(preH, noEarth, a, nullptr), preH);
      const auto preHl =
          hybridPreint(setup, measR, measL, modR, modL, kR_ib.matrix(), t0, t1, true);
      sHybLegacy.add(evaluateInertialFactorVariant(preHl, noEarth, a, nullptr), preHl);
      // the omega variables at the values their priors give (body: omegaAtEnd of the body
      // preintegration ending at the rig; it is the first rig's of the next interval)
      const auto preR0 = pi::computePreIntegration(setup.jacInd, measR, modR, setup.noise, t0 - 5000, t0);
      InertialFactorArgs op = a;
      op.prevOmega = preR0.omegaAtEnd;
      op.nextOmega = preR.omegaAtEnd;
      omegaPriorErr = std::max(omegaPriorErr, (preR.omegaAtEnd - omega(s1)).norm());
      sHybPrior.add(evaluateInertialFactorVariant(preH, noEarth, op, nullptr), preH);
    }
    sMain.print("main");
    sSep.print("sec/sep");
    sCom.print("sec/com");
    sChain.print("chained");
    sHyb.print("hybrid");
    sHybLegacy.print("hyb/legcy");
    sHybPrior.print("hyb/wPri");
    std::printf("    (omega at its prior value: |omegaAtEnd - true omega| max %.2e rad/s)\n", omegaPriorErr);
    if (sc.sampling == Sampling::Hold && !sc.gSens) {
      EXPECT_LT(sMain.maha, 0.05);
      EXPECT_LT(sSep.maha, 0.05);
      EXPECT_LT(sCom.maha, 0.05);
      EXPECT_LT(sChain.maha, 0.05);
      EXPECT_LT(sHyb.maha, 0.05);
    }
  }
}

// calibration perturbed from the preintegration's evaluation point: the factor (frozen
// preintegration + first-order correction) against a re-integration at the perturbed calibration
// (correction zero), at the true states
TEST(TestTwoImuSynthetic, CalibrationCorrection) {
  ImuSetup2 setup;
  const double endSec = 6.0;
  const auto trueR = modelRight(false), trueL = modelLeft();
  const auto measR = makeSamples(omega, forceBody, trueR, 123'457, 1'000'000, endSec, Sampling::Hold);
  const auto measL = makeSamples(omegaSec, forceSec, trueL, 777'777, 1'250'000, endSec, Sampling::Hold);
  const int64_t t0 = 1'000'000, t1 = 2'613'700;
  const double s0 = t0 * 1e-6, s1 = t1 * 1e-6;
  const Vec3 noEarth = Vec3::Zero();
  InertialFactorArgs base;
  base.prevT = T_imu_world(s0);
  base.nextT = T_imu_world(s1);
  base.prevVel = vel(s0);
  base.nextVel = vel(s1);
  base.gravity = GravityData{.radius = kGravity.norm(), .vec = kGravity};
  struct Pert {
    const char* name;
    std::function<void(ImuMeasurementModelParameters&)> apply;
  };
  const std::vector<Pert> perts = {
      {"gyro bias +(2,-1,3) mrad/s", [](auto& p) { p.gyroBiasRadSec += Vec3(2e-3, -1e-3, 3e-3); }},
      {"gyro scale +1e-3", [](auto& p) { p.gyroScaleVec += Vec3(1e-3, -1e-3, 1e-3); }},
      {"accel bias +(0.05,-0.03,0.04)", [](auto& p) { p.accelBiasMSec2 += Vec3(0.05, -0.03, 0.04); }},
      {"gyro time offset +0.2 ms", [](auto& p) { p.dtReferenceGyroSec += 2e-4; }},
      {"accel time offset +0.2 ms", [](auto& p) { p.dtReferenceAccelSec += 2e-4; }},
  };
  std::printf("\n  body IMU's calibration perturbed (main factor, and the hybrid built on the body gyro)\n");
  for (const auto& pt : perts) {
    auto pR = trueR;
    pt.apply(pR);
    const auto preR = pi::computePreIntegration(setup.jacInd, measR, trueR, setup.noise, t0, t1);
    const auto preRp = pi::computePreIntegration(setup.jacInd, measR, pR, setup.noise, t0, t1);
    InertialFactorArgs a = base;
    a.calib = makeCalib(setup, pR);
    const Vec9 eFrozen = evaluateInertialFactorVariant(preR, noEarth, a, nullptr);
    const Vec9 eFresh = evaluateInertialFactorVariant(preRp, noEarth, a, nullptr);
    // hybrid: its factor takes the left IMU's calibration; the body gyro's enters only when the
    // preintegration is rebuilt
    const auto preH = hybridPreint(setup, measR, measL, trueR, trueL, kR_ib.matrix(), t0, t1);
    const auto preHp = hybridPreint(setup, measR, measL, pR, trueL, kR_ib.matrix(), t0, t1);
    InertialFactorArgs h = base;
    h.secondary = true;
    h.calib = makeCalib(setup, trueL);
    h.prevOmega = omega(s0);
    h.nextOmega = omega(s1);
    h.prevExtr = h.nextExtr = T_imu_body();
    const Vec9 hFrozen = evaluateInertialFactorVariant(preH, noEarth, h, nullptr);
    const Vec9 hFresh = evaluateInertialFactorVariant(preHp, noEarth, h, nullptr);
    std::printf(
        "    %-30s main: fresh |e| (rot %.1e vel %.1e pos %.1e), frozen+J - fresh %.1e | hybrid: "
        "fresh |e| (rot %.1e vel %.1e pos %.1e), frozen - fresh %.1e (Mahalanobis %.2f)\n",
        pt.name,
        eFresh.head<3>().norm(),
        eFresh.segment<3>(3).norm(),
        eFresh.tail<3>().norm(),
        (eFrozen - eFresh).norm(),
        hFresh.head<3>().norm(),
        hFresh.segment<3>(3).norm(),
        hFresh.tail<3>().norm(),
        (hFrozen - hFresh).norm(),
        std::sqrt((hFrozen - hFresh).dot(inertialInformation(preH) * (hFrozen - hFresh))));
  }
  std::printf("\n  left IMU's calibration perturbed (separate-IMU factor, and the hybrid's accel part)\n");
  for (const auto& pt : perts) {
    auto pL = trueL;
    pt.apply(pL);
    const auto preL = pi::computePreIntegration(setup.jacInd, measL, trueL, setup.noise, t0, t1);
    const auto preLp = pi::computePreIntegration(setup.jacInd, measL, pL, setup.noise, t0, t1);
    InertialFactorArgs a = base;
    a.secondary = true;
    a.calib = makeCalib(setup, pL);
    a.prevOmega = omega(s0);
    a.nextOmega = omega(s1);
    a.prevExtr = a.nextExtr = T_imu_body();
    const Vec9 eFrozen = evaluateInertialFactorVariant(preL, noEarth, a, nullptr);
    const Vec9 eFresh = evaluateInertialFactorVariant(preLp, noEarth, a, nullptr);
    const auto preH = hybridPreint(setup, measR, measL, trueR, trueL, kR_ib.matrix(), t0, t1);
    const auto preHp = hybridPreint(setup, measR, measL, trueR, pL, kR_ib.matrix(), t0, t1);
    const Vec9 hFrozen = evaluateInertialFactorVariant(preH, noEarth, a, nullptr);
    const Vec9 hFresh = evaluateInertialFactorVariant(preHp, noEarth, a, nullptr);
    std::printf(
        "    %-30s sec: fresh |e| (rot %.1e vel %.1e pos %.1e), frozen+J - fresh %.1e | hybrid: "
        "frozen+J - fresh %.1e\n",
        pt.name,
        eFresh.head<3>().norm(),
        eFresh.segment<3>(3).norm(),
        eFresh.tail<3>().norm(),
        (eFrozen - eFresh).norm(),
        (hFrozen - hFresh).norm());
  }
}

// --omega-prior-half-ms (2026-12-11): the smoothed, compensated gyro at the key-rig times against the true angular
// rate (IMU axes), for both IMUs, half-widths 5 / 10 ms, mean and linear fit; the stock value (omegaAtEnd: one
// sample) for comparison; the calibration Jacobian of compensatedSmoothedGyro against central differences of
// ImuCalibParam::boxPlus; the extrinsics Jacobian of the factor's residual R omega - g (left perturbation)
TEST(TestTwoImuSynthetic, OmegaPriorSmoothed) {
  ImuSetup2 setup;
  const double endSec = 12.0;
  const int64_t periodR = 1'000'000, periodL = 1'250'000;
  const int64_t phaseR = 123'457, phaseL = 777'777;
  std::vector<int64_t> rigsUs;
  for (int k = 0; k < 6; k++) {
    rigsUs.push_back(1'000'000 + k * 1'613'700 + (k * 7919) % 997);
  }
  std::vector<Scenario> scenarios = {
      {"hold-consistent samples", Sampling::Hold, false, false},
      {"point samples, model time offsets = true - half a period", Sampling::Point, true, false},
      {"hold-consistent samples, body gyro g-sensitivity", Sampling::Hold, false, true},
  };
  for (const auto& sc : scenarios) {
    const auto trueR = modelRight(sc.gSens), trueL = modelLeft();
    const auto measR = makeSamples(omega, forceBody, trueR, phaseR, periodR, endSec, sc.sampling);
    const auto measL = makeSamples(omegaSec, forceSec, trueL, phaseL, periodL, endSec, sc.sampling);
    auto modR = trueR, modL = trueL;
    if (sc.halfShift) {
      modR.dtReferenceGyroSec -= 0.5 * periodR * 1e-9;
      modR.dtReferenceAccelSec -= 0.5 * periodR * 1e-9;
      modL.dtReferenceGyroSec -= 0.5 * periodL * 1e-9;
      modL.dtReferenceAccelSec -= 0.5 * periodL * 1e-9;
    }
    std::printf("\n  %s: max |omega_prior - true omega| [rad/s] over %zu rigs\n", sc.name, rigsUs.size());
    for (int imu = 0; imu < 2; imu++) {
      const auto& meas = imu == 0 ? measR : measL;
      const auto& mod = imu == 0 ? modR : modL;
      const auto calib = makeCalib(setup, mod);
      double eStock = 0.0, eNew[2][2] = {{0, 0}, {0, 0}}, jacErr = 0.0;
      for (const int64_t t : rigsUs) {
        const Vec3 wTrue = imu == 0 ? omega(t * 1e-6) : omegaSec(t * 1e-6);
        const auto pre = pi::computePreIntegration(setup.jacInd, meas, mod, setup.noise, t - 5000, t);
        eStock = std::max(eStock, (pre.omegaAtEnd - wTrue).norm());
        for (int h = 0; h < 2; h++) {
          for (int lin = 0; lin < 2; lin++) {
            const auto raw = smoothRawImuAt(
                meas, t, mod.dtReferenceGyroSec, mod.dtReferenceAccelSec, h ? 10e-3 : 5e-3, lin == 1);
            MatX J;
            const Vec3 g = compensatedSmoothedGyro(calib, raw, &J);
            eNew[h][lin] = std::max(eNew[h][lin], (g - wTrue).norm());
            if (h == 0 && lin == 0) {
              const int n = setup.jacInd.getErrorStateSize();
              for (int j = 0; j < n; j++) {
                const double eps = 1e-6;
                VecX d = VecX::Zero(n);
                d[j] = eps;
                auto cp = calib, cm = calib;
                cp.boxPlus(d);
                cm.boxPlus(-d);
                const Vec3 num = (compensatedSmoothedGyro(cp, raw, nullptr) - compensatedSmoothedGyro(cm, raw, nullptr)) /
                    (2 * eps);
                jacErr = std::max(jacErr, (num - J.col(j)).norm());
              }
            }
          }
        }
      }
      std::printf(
          "    %-5s stock (one sample) %.2e | +-5 ms mean %.2e linear %.2e | +-10 ms mean %.2e linear %.2e | "
          "calibration Jacobian max error %.1e\n",
          imu == 0 ? "body" : "left", eStock, eNew[0][0], eNew[0][1], eNew[1][0], eNew[1][1], jacErr);
      if (sc.sampling == Sampling::Hold) {
        EXPECT_LT(eNew[0][1], 2e-3);
        EXPECT_LT(jacErr, 1e-6);
      }
    }
  }
  // extrinsics Jacobian of r = R omega (left perturbation phi of T_Imu_BodyImu): -[R omega]x
  const SE3 T = T_imu_body();
  const Vec3 w = omega(3.3);
  double err = 0.0;
  for (int j = 0; j < 3; j++) {
    const double eps = 1e-7;
    Vec6 d = Vec6::Zero();
    d[3 + j] = eps;
    const Vec3 num = ((SE3::exp(d) * T).so3() * w - (SE3::exp(-d) * T).so3() * w) / (2 * eps);
    err = std::max(err, (num - (-SO3::hat(T.so3() * w)).col(j)).norm());
  }
  std::printf("\n  extrinsics Jacobian of R omega: max error %.1e\n", err);
  EXPECT_LT(err, 1e-6);
}
