/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests of the second IMU's inertial factor with the scale knots and the drift knots
// (viba/problem/InertialFactor.cpp: SecondaryImuInertialFactorScaleKnots, its EarthH variant and
// its YawDrifted wrappers, through evaluateInertialFactorVariant of InertialFactor.h: the factor
// types the optimizer runs).
//
//   Jacobians: every analytic Jacobian against central differences (calibration, both body poses,
//     velocities, angular rates, extrinsics in both overloads, both scale knots, both drift knots
//     with all 4 numbers, the Earth-rate variable), knots away from their neutral values,
//     extrinsics with a lever arm, angular rates of a few rad/s, an Earth rate with a horizontal
//     part; the main IMU's knotted factors too.
//   IdentityExtrinsicsEqualsMain: with identity extrinsics the second IMU's knotted factor is the
//     main IMU's knotted factor, error and Jacobians.
//   DriftGaugeNeutral: for random knots, the wrapped factor on the variables equals the unwrapped
//     factor on the true (transformed) states (YawDrift.h), as the main IMU's.
//   ScaleExactness: a rigid motion of two IMUs at a lever arm (exact samples, the second IMU's from
//     the first's), the trajectory multiplied by s: with the knots at s both IMUs' factors give the
//     metric motion's error times s (velocity and position rows), i.e. zero up to the integration
//     accuracy; with the knots at 1 they do not.
// See docs/scale_knots.md, docs/drift_knots.md.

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
#include <random>
#include <string>

using namespace visual_inertial_ba;
namespace pi = visual_inertial_ba::preintegration;

namespace {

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
    retv[i] = std::normal_distribution<>(0, 1)(g);
  }
  return retv;
}

double uniform(std::mt19937& g, double lo, double hi) {
  return std::uniform_real_distribution<>(lo, hi)(g);
}

// white-noise IMU signal, 1 kHz
std::vector<pi::ImuMeasurement>
genRandomImuMeasurements(std::mt19937& g, int64_t timeStartUs, int64_t timeEndUs) {
  std::vector<pi::ImuMeasurement> retv;
  for (int64_t t = timeStartUs; t < timeEndUs; t += 1000) {
    retv.push_back(pi::newImuMeasurement(
        randVec<Vec3>(g) / std::sqrt(3.0) * 9.81 * 2,
        randVec<Vec3>(g) / std::sqrt(3.0) * M_PI,
        t * 1000));
  }
  return retv;
}

struct ImuSetup {
  ImuCalibrationOptions estOpts{true}; // all options
  ImuCalibrationJacobianIndices jacInd{estOpts};
  pi::ImuNoiseModelParameters noiseModel;
};

ImuCalibParam makeCalib(const ImuSetup& s, const ImuMeasurementModelParameters& params) {
  ImuCalibParam calib;
  calib.modelParams = params;
  calib.estOpts = &s.estOpts;
  calib.jacInd = &s.jacInd;
  return calib;
}

Vec3 position(const SE3& T_rig_world) {
  return T_rig_world.inverse().translation();
}

// a drift-knot path of three rigs (0, 0.4, 0.7 s) and two knots ([0, 0.5), [0.5, 1)): the factor
// relates rigs 1 (A) and 2 (B), in different intervals; the frozen positions are near the
// variables' (what the variables differ from them by is turned with the rig)
YawDriftPath makePath(std::mt19937& g, const SE3& prevT, const SE3& nextT, bool shift) {
  YawDriftPath path;
  path.timeSec = {0.0, 0.4, 0.7};
  path.knotTimeSec = {0.0, 0.5, 1.0};
  path.shift = shift;
  const Vec3 refA = position(prevT) + randVec<Vec3>(g) * 0.02;
  const Vec3 refB = position(nextT) + randVec<Vec3>(g) * 0.02;
  path.refPos = {refA - randVec<Vec3>(g) * 0.5, refA, refB};
  return path;
}

// a case: the factor's configuration and values (earthH held here, the args point to it)
struct Case {
  InertialFactorArgs args;
  Vec2 earthH = Vec2::Zero();
  bool estimated = false;
};

Vec9 evaluate(
    const PreIntegrationData& preint,
    const Vec3& earthRate,
    const Case& c,
    InertialFactorJacobians* jacs) {
  InertialFactorArgs a = c.args;
  a.earthH = c.estimated ? &c.earthH : nullptr;
  return evaluateInertialFactorVariant(preint, earthRate, a, jacs);
}

double colErr(const Vec9& num, const Vec9& anl) {
  return (num - anl).norm() / std::max(num.norm(), 1.0);
}

// largest |numeric - analytic| / max(1, |numeric column|) per block (name -> error)
std::vector<std::pair<std::string, double>> checkJacobians(
    const PreIntegrationData& preint,
    const Vec3& earthRate,
    const Case& c,
    double eps) {
  InertialFactorJacobians J;
  evaluate(preint, earthRate, c, &J);
  const InertialFactorArgs& a = c.args;
  std::vector<std::pair<std::string, double>> out;
  auto diff = [&](const auto& perturb) {
    Case p = c, m = c;
    perturb(p, eps);
    perturb(m, -eps);
    return Vec9(
        (evaluate(preint, earthRate, p, nullptr) - evaluate(preint, earthRate, m, nullptr)) /
        (2.0 * eps));
  };
  auto checkSE3 = [&](const char* name, SE3 InertialFactorArgs::*member, const Mat96& jac) {
    double e = 0.0;
    for (int i = 0; i < 6; i++) {
      e = std::max(
          e,
          colErr(
              diff([&](Case& x, double h) {
                Vec6 d = Vec6::Zero();
                d[i] = h;
                x.args.*member = SE3::exp(d) * (x.args.*member);
              }),
              jac.col(i)));
    }
    out.emplace_back(name, e);
  };
  auto checkVec3 = [&](const char* name, Vec3 InertialFactorArgs::*member, const Mat93& jac) {
    double e = 0.0;
    for (int i = 0; i < 3; i++) {
      e = std::max(e, colErr(diff([&](Case& x, double h) { (x.args.*member)[i] += h; }), jac.col(i)));
    }
    out.emplace_back(name, e);
  };
  checkSE3("prev_pose", &InertialFactorArgs::prevT, J.prevT);
  checkSE3("next_pose", &InertialFactorArgs::nextT, J.nextT);
  checkVec3("prev_vel", &InertialFactorArgs::prevVel, J.prevVel);
  checkVec3("next_vel", &InertialFactorArgs::nextVel, J.nextVel);
  if (a.secondary) {
    checkVec3("prev_omega", &InertialFactorArgs::prevOmega, J.prevOmega);
    checkVec3("next_omega", &InertialFactorArgs::nextOmega, J.nextOmega);
    checkSE3("prev_extr", &InertialFactorArgs::prevExtr, J.prevExtr);
    if (!a.commonExtrinsics) {
      checkSE3("next_extr", &InertialFactorArgs::nextExtr, J.nextExtr);
    }
  }
  if (a.scaleKnots) {
    out.emplace_back(
        "scale_prev",
        colErr(diff([](Case& x, double h) { x.args.scalePrev[0] += h; }), J.scalePrev));
    out.emplace_back(
        "scale_next",
        colErr(diff([](Case& x, double h) { x.args.scaleNext[0] += h; }), J.scaleNext));
  } else {
    const auto ortho = small_thing::S2::ortho(a.gravity.vec);
    double e = 0.0;
    for (int i = 0; i < 2; i++) {
      e = std::max(
          e,
          colErr(
              diff([&](Case& x, double h) {
                x.args.gravity.vec += ortho.row(i).transpose() * h;
              }),
              J.gravity.col(i)));
    }
    out.emplace_back("gravity", e);
  }
  if (c.estimated) {
    double e = 0.0;
    for (int i = 0; i < 2; i++) {
      e = std::max(e, colErr(diff([&](Case& x, double h) { x.earthH[i] += h; }), J.earthH.col(i)));
    }
    out.emplace_back("earthH", e);
  }
  if (a.yawPath) {
    double eA = 0.0, eB = 0.0;
    for (int i = 0; i < 4; i++) {
      eA = std::max(
          eA, colErr(diff([&](Case& x, double h) { x.args.knotA[i] += h; }), J.knotA.col(i)));
      eB = std::max(
          eB, colErr(diff([&](Case& x, double h) { x.args.knotB[i] += h; }), J.knotB.col(i)));
    }
    out.emplace_back("knotA", eA);
    out.emplace_back("knotB", eB);
  }
  const int nT = a.calib.estOpts->errorStateSize();
  double e = 0.0;
  for (int i = 0; i < nT; i++) {
    e = std::max(
        e,
        colErr(
            diff([&](Case& x, double h) {
              VecX d = VecX::Zero(nT);
              d[i] = h;
              x.args.calib.boxPlus(d);
            }),
            J.calib.col(i)));
  }
  out.emplace_back("calib", e);
  return out;
}

// the fixed Earth rate of the tests (horizontal part non-zero)
const Vec3 kEarthRate(2.1e-5, 4.4e-5, 5.4e-5);

enum class Mode { Scale, ScaleInactive, ScaleEarthH, DriftShift, DriftYawOnly };

const char* modeName(Mode m) {
  switch (m) {
    case Mode::Scale:
      return "scale knots";
    case Mode::ScaleInactive:
      return "scale knots, not active";
    case Mode::ScaleEarthH:
      return "scale knots + Earth-rate variable";
    case Mode::DriftShift:
      return "drift knots (4 numbers)";
    case Mode::DriftYawOnly:
      return "drift knots (yaw only)";
  }
  return "";
}

// a random case of the given mode: body states anywhere, velocities ~1 m/s, angular rates ~3 rad/s,
// extrinsics of ~0.5 rad with a 0.13 m lever arm (separate ones a few mrad / mm apart), scale
// knots 1 +- 0.05, drift knots +-0.03 rad/s and +-0.05 m/s
Case makeCase(
    std::mt19937& g,
    const ImuCalibParam& calib,
    Mode mode,
    bool secondary,
    bool common,
    const bool* inactive,
    YawDriftPath* path) {
  Case c;
  InertialFactorArgs& a = c.args;
  a.secondary = secondary;
  a.commonExtrinsics = common;
  a.calib = calib;
  a.prevT = SE3(SO3::exp(randVec<Vec3>(g)), randVec<Vec3>(g) * 2.0);
  a.nextT = SE3(SO3::exp(randVec<Vec3>(g)), randVec<Vec3>(g) * 2.0);
  a.prevVel = randVec<Vec3>(g);
  a.nextVel = randVec<Vec3>(g);
  a.prevOmega = randVec<Vec3>(g) * 3.0;
  a.nextOmega = randVec<Vec3>(g) * 3.0;
  const SO3 R_ib = SO3::exp(randVec<Vec3>(g) * 0.5);
  const Vec3 lever = randVec<Vec3>(g).normalized() * 0.13; // IMU in the body frame
  a.prevExtr = SE3(R_ib, -(R_ib * lever));
  Vec6 d;
  d << randVec<Vec3>(g) * 3e-3, randVec<Vec3>(g) * 5e-3; // Sophus: [trans, rot]
  a.nextExtr = SE3::exp(d) * a.prevExtr;
  const Vec3 gravityVec = randVec<Vec3>(g).normalized() * 9.81;
  a.gravity = GravityData{.radius = gravityVec.norm(), .vec = gravityVec};
  a.scaleKnots = true;
  a.alpha = uniform(g, 0.0, 1.0);
  a.nominalGravity = randVec<Vec3>(g).normalized() * 9.81;
  a.scalePrev[0] = 1.0 + 0.05 * randVec<Vec<1>>(g)[0];
  a.scaleNext[0] = 1.0 + 0.05 * randVec<Vec<1>>(g)[0];
  if (mode == Mode::ScaleInactive) {
    a.scaleActive = inactive;
  }
  if (mode == Mode::ScaleEarthH) {
    c.estimated = true;
    c.earthH = Vec2(3.0e-5, -4.0e-5);
  }
  if (mode == Mode::DriftShift || mode == Mode::DriftYawOnly) {
    *path = makePath(g, a.prevT, a.nextT, mode == Mode::DriftShift);
    a.yawPath = path;
    a.yawRigA = 1;
    a.yawRigB = 2;
    a.yawKnot0 = path->knotPairFor(1, 2);
    a.knotA << 0.03 * randVec<Vec<1>>(g)[0], randVec<Vec3>(g) * 0.05;
    a.knotB << 0.03 * randVec<Vec<1>>(g)[0], randVec<Vec3>(g) * 0.05;
    if (mode == Mode::DriftYawOnly) {
      a.knotA.tail<3>().setZero();
      a.knotB.tail<3>().setZero();
    }
  }
  return c;
}

// the true states of rigs 1, 2 of the path (YawDrift.h, as SingleSessionProblem::
// yawKnots_trueStates) for the two knots knotA, knotB
void trueStates(
    const YawDriftPath& path,
    const Vec<4>& knotA,
    const Vec<4>& knotB,
    SE3* T[2],
    Vec3* vel[2]) {
  const auto knot = [&](int k) { return k == 0 ? knotA[0] : knotB[0]; };
  const auto knotVel = [&](int k) {
    return path.shift ? Vec3((k == 0 ? knotA : knotB).tail<3>()) : Vec3(Vec3::Zero());
  };
  double prevPsi = 0.0;
  Vec3 q = path.refPos[0];
  for (int i = 1; i <= 2; i++) {
    const double psi = path.psiAt(path.timeSec[i], knot);
    q = q +
        SO3::rotZ(0.5 * (prevPsi + psi)) *
            (path.refPos[i] - path.refPos[i - 1] +
             path.shiftBetween(path.timeSec[i - 1], path.timeSec[i], knotVel));
    prevPsi = psi;
    const SO3 Rz = SO3::rotZ(psi);
    SE3& Ti = *T[i - 1];
    const Vec3 truePos = q + Rz * (position(Ti) - path.refPos[i]);
    const SO3 R_rig_world = Ti.so3() * Rz.inverse();
    Ti = SE3(R_rig_world, -(R_rig_world * truePos));
    *vel[i - 1] = Rz * *vel[i - 1];
  }
}

void expectNear(const Vec9& a, const Vec9& b, double tol, const std::string& what) {
  EXPECT_LT((a - b).norm(), tol * std::max(1.0, b.norm())) << what << "\n" << a.transpose()
                                                           << "\n" << b.transpose();
}

} // namespace

TEST(TestSecondaryImuKnots, Jacobians) {
  std::mt19937 g(42);
  ImuSetup setup;
  const int nT = setup.estOpts.errorStateSize();
  const bool inactive = false;
  double worstAll = 0.0;
  for (const bool secondary : {true, false}) {
    for (const bool common : {false, true}) {
      if (!secondary && common) {
        continue;
      }
      for (const Mode mode :
           {Mode::Scale, Mode::ScaleInactive, Mode::ScaleEarthH, Mode::DriftShift,
            Mode::DriftYawOnly}) {
        std::vector<std::pair<std::string, double>> worst;
        for (int trial = 0; trial < 12; trial++) {
          ImuMeasurementModelParameters imuParams = pi::factoryImuParams();
          if (trial > 1) {
            pi::boxPlus(imuParams, setup.jacInd, randVecX(nT, g) * 0.05);
          }
          const auto meas = genRandomImuMeasurements(g, 0, 2'000'000);
          const auto preint = pi::computePreIntegration(
              setup.jacInd, meas, imuParams, setup.noiseModel, 850'000, 1'150'000);
          YawDriftPath path;
          Case c = makeCase(
              g, makeCalib(setup, imuParams), mode, secondary, common, &inactive, &path);
          if (trial % 3 == 2) { // away from the pre-integration's evaluation point
            c.args.calib.boxPlus(randVecX(nT, g) * 1e-3);
          }
          const auto e = checkJacobians(preint, kEarthRate, c, 1e-7);
          if (worst.empty()) {
            worst = e;
          }
          for (size_t k = 0; k < e.size(); k++) {
            worst[k].second = std::max(worst[k].second, e[k].second);
          }
        }
        std::string line;
        double worstCase = 0.0;
        for (const auto& [name, err] : worst) {
          char buf[64];
          std::snprintf(buf, sizeof(buf), " %s %.1e", name.c_str(), err);
          line += buf;
          worstCase = std::max(worstCase, err);
        }
        const std::string label = std::string(secondary ? "second IMU, " : "main IMU, ") +
            (secondary ? (common ? "common extr., " : "separate extr., ") : "") + modeName(mode);
        std::printf("  %s:%s\n", label.c_str(), line.c_str());
        EXPECT_LT(worstCase, 1e-5) << label;
        worstAll = std::max(worstAll, worstCase);
      }
    }
  }
  std::printf("  largest discrepancy over all blocks and cases: %.2e\n", worstAll);
}

TEST(TestSecondaryImuKnots, IdentityExtrinsicsEqualsMain) {
  std::mt19937 g(11);
  ImuSetup setup;
  const int nT = setup.estOpts.errorStateSize();
  double maxDiff = 0.0, maxJacDiff = 0.0;
  for (int trial = 0; trial < 6; trial++) {
    for (const Mode mode : {Mode::Scale, Mode::ScaleEarthH, Mode::DriftShift}) {
      ImuMeasurementModelParameters imuParams = pi::factoryImuParams();
      pi::boxPlus(imuParams, setup.jacInd, randVecX(nT, g) * 0.05);
      const auto meas = genRandomImuMeasurements(g, 0, 2'000'000);
      const auto preint = pi::computePreIntegration(
          setup.jacInd, meas, imuParams, setup.noiseModel, 850'000, 1'150'000);
      YawDriftPath path;
      Case c = makeCase(g, makeCalib(setup, imuParams), mode, true, false, nullptr, &path);
      c.args.calib.boxPlus(randVecX(nT, g) * 1e-3);
      c.args.prevExtr = SE3();
      c.args.nextExtr = SE3();
      Case cm = c;
      cm.args.secondary = false;
      InertialFactorJacobians Jm;
      const Vec9 eMain = evaluate(preint, kEarthRate, cm, &Jm);
      for (const bool common : {false, true}) {
        c.args.commonExtrinsics = common;
        InertialFactorJacobians J;
        const Vec9 eSec = evaluate(preint, kEarthRate, c, &J);
        const std::string what = std::string(modeName(mode)) + (common ? ", common" : ", separate");
        const double d = (eSec - eMain).norm() / std::max(1.0, eMain.norm());
        maxDiff = std::max(maxDiff, d);
        EXPECT_LT(d, 1e-12) << what;
        std::vector<double> dj = {
            (J.calib - Jm.calib).norm(),
            (J.prevT - Jm.prevT).norm(),
            (J.prevVel - Jm.prevVel).norm(),
            (J.nextT - Jm.nextT).norm(),
            (J.nextVel - Jm.nextVel).norm(),
            (J.scalePrev - Jm.scalePrev).norm(),
            (J.scaleNext - Jm.scaleNext).norm(),
            J.prevOmega.norm(),
            J.nextOmega.norm()};
        if (mode == Mode::ScaleEarthH) {
          dj.push_back((J.earthH - Jm.earthH).norm());
        }
        if (mode == Mode::DriftShift) {
          dj.push_back((J.knotA - Jm.knotA).norm());
          dj.push_back((J.knotB - Jm.knotB).norm());
        }
        const double djMax = *std::max_element(dj.begin(), dj.end());
        maxJacDiff = std::max(maxJacDiff, djMax);
        EXPECT_LT(djMax, 1e-9) << what;
      }
    }
  }
  std::printf(
      "  identity extrinsics: largest relative error difference %.2e, Jacobian difference %.2e\n",
      maxDiff,
      maxJacDiff);
}

TEST(TestSecondaryImuKnots, DriftGaugeNeutral) {
  std::mt19937 g(23);
  ImuSetup setup;
  const int nT = setup.estOpts.errorStateSize();
  // a factor invariant under a turn about the vertical: vertical gravity and Earth rate
  const Vec3 earthRate(0.0, 0.0, 5.4e-5);
  double maxDiff = 0.0, minEffect = 1e30;
  for (int trial = 0; trial < 10; trial++) {
    for (const bool secondary : {true, false}) {
      for (const bool common : {false, true}) {
        if (!secondary && common) {
          continue;
        }
        ImuMeasurementModelParameters imuParams = pi::factoryImuParams();
        pi::boxPlus(imuParams, setup.jacInd, randVecX(nT, g) * 0.05);
        const auto meas = genRandomImuMeasurements(g, 0, 2'000'000);
        const auto preint = pi::computePreIntegration(
            setup.jacInd, meas, imuParams, setup.noiseModel, 850'000, 1'150'000);
        YawDriftPath path;
        Case c = makeCase(
            g, makeCalib(setup, imuParams), Mode::DriftShift, secondary, common, nullptr, &path);
        c.args.nominalGravity = Vec3(0.0, 0.0, -9.81);
        // large knots: 3 deg/s, 0.3 m/s
        c.args.knotA << 0.05, randVec<Vec3>(g) * 0.3;
        c.args.knotB << -0.04, randVec<Vec3>(g) * 0.3;
        const Vec9 wrapped = evaluate(preint, earthRate, c, nullptr);
        Case plain = c;
        plain.args.yawPath = nullptr;
        const Vec9 onVariables = evaluate(preint, earthRate, plain, nullptr);
        SE3* T[2] = {&plain.args.prevT, &plain.args.nextT};
        Vec3* vel[2] = {&plain.args.prevVel, &plain.args.nextVel};
        trueStates(path, c.args.knotA, c.args.knotB, T, vel);
        const Vec9 onTrue = evaluate(preint, earthRate, plain, nullptr);
        const double d = (wrapped - onTrue).norm() / std::max(1.0, onTrue.norm());
        maxDiff = std::max(maxDiff, d);
        minEffect = std::min(minEffect, (onVariables - onTrue).norm());
        EXPECT_LT(d, 1e-10) << "trial " << trial << " secondary " << secondary << " common "
                            << common;
      }
    }
  }
  std::printf(
      "  wrapped factor on the variables vs plain factor on the true states: largest relative "
      "difference %.2e; the plain factor on the variables differs by at least %.2e\n",
      maxDiff,
      minEffect);
  EXPECT_GT(minEffect, 1e-4);
}

namespace {

// smooth body motion: angular rate (body frame) and its derivative, specific force (body frame)
Vec3 omegaAt(double t) {
  return 2.0 * Vec3(0.5 + 0.3 * std::sin(3.0 * t), -0.6 * std::cos(2.0 * t), 0.5 * std::sin(1.1 * t + 0.3));
}
Vec3 omegaDotAt(double t) {
  return 2.0 * Vec3(0.9 * std::cos(3.0 * t), 1.2 * std::sin(2.0 * t), 0.55 * std::cos(1.1 * t + 0.3));
}
Vec3 forceAt(double t) {
  return Vec3(1.5 * std::sin(2.5 * t), 9.0 + 1.0 * std::cos(1.7 * t), 2.0 * std::sin(1.3 * t + 1.0));
}

} // namespace

TEST(TestSecondaryImuKnots, ScaleExactness) {
  ImuSetup setup;
  const ImuMeasurementModelParameters ideal; // no bias, unit scales, no time offsets
  // second IMU: turned by R_ib, at `lever` in the body frame (0.13 m)
  const SO3 R_ib = SO3::exp(Vec3(0.3, -0.5, 0.2));
  const Vec3 lever(0.11, -0.06, 0.03);
  const SE3 T_imu_body(R_ib, -(R_ib * lever));
  // exact samples at 10 kHz: f2 = R_ib (f1 + omega' x t + omega x (omega x t)), w2 = R_ib w1
  std::vector<pi::ImuMeasurement> meas1, meas2;
  for (int64_t tUs = 0; tUs <= 1'500'000; tUs += 100) {
    const double t = tUs * 1e-6;
    const Vec3 w = omegaAt(t), f = forceAt(t);
    meas1.push_back(pi::newImuMeasurement(f, w, tUs * 1000));
    const Vec3 f2 = R_ib * (f + omegaDotAt(t).cross(lever) + w.cross(w.cross(lever)));
    meas2.push_back(pi::newImuMeasurement(f2, R_ib * w, tUs * 1000));
  }
  const int64_t t0Us = 400'000, t1Us = 1'000'000;
  const auto preint1 =
      pi::computePreIntegration(setup.jacInd, meas1, ideal, setup.noiseModel, t0Us, t1Us);
  const auto preint2 =
      pi::computePreIntegration(setup.jacInd, meas2, ideal, setup.noiseModel, t0Us, t1Us);

  // the body's states: prev given, next from the main IMU's pre-integration (zero error there)
  const Vec3 gravity(0.0, 0.0, -9.81);
  const SE3 prevT(SO3::exp(Vec3(0.2, 0.1, -0.4)), Vec3(1.0, -2.0, 0.5));
  const Vec3 prevVel(0.8, -0.3, 0.2);
  const double dt = preint1.rvp.dtSec;
  const SO3 R_prev = prevT.so3();
  const SO3 R_next = preint1.rvp.R.inverse() * R_prev;
  const Vec3 nextVel = prevVel + gravity * dt + R_prev.inverse() * preint1.rvp.dV;
  const Vec3 rhs = prevT.translation() - R_prev * (prevVel * dt + gravity * (0.5 * dt * dt)) -
      preint1.rvp.dP;
  const SE3 nextT(R_next, preint1.rvp.R.inverse() * rhs);

  const Vec3 noEarth = Vec3::Zero();
  // trajectory multiplied by s (positions about the world origin, velocities)
  auto scaled = [](const SE3& T, double s) {
    return SE3(T.so3(), -(T.so3() * (s * position(T))));
  };
  for (const bool common : {false, true}) {
    for (const double s : {1.0, 1.07, 0.93}) {
      InertialFactorArgs a;
      a.scaleKnots = true;
      a.alpha = 0.37;
      a.nominalGravity = gravity;
      a.prevT = scaled(prevT, s);
      a.nextT = scaled(nextT, s);
      a.prevVel = s * prevVel;
      a.nextVel = s * nextVel;
      a.scalePrev[0] = a.scaleNext[0] = s;
      // main IMU
      a.calib = makeCalib(setup, ideal);
      const Vec9 eMain = evaluateInertialFactorVariant(preint1, noEarth, a, nullptr);
      // second IMU
      a.secondary = true;
      a.commonExtrinsics = common;
      a.prevOmega = omegaAt(t0Us * 1e-6);
      a.nextOmega = omegaAt(t1Us * 1e-6);
      a.prevExtr = a.nextExtr = T_imu_body;
      const Vec9 eSec = evaluateInertialFactorVariant(preint2, noEarth, a, nullptr);
      // the same at the metric trajectory with the knots at 1, times (1, s, s)
      InertialFactorArgs m = a;
      m.prevT = prevT;
      m.nextT = nextT;
      m.prevVel = prevVel;
      m.nextVel = nextVel;
      m.scalePrev[0] = m.scaleNext[0] = 1.0;
      Vec9 eSecMetric = evaluateInertialFactorVariant(preint2, noEarth, m, nullptr);
      eSecMetric.tail<6>() *= s;
      // the knots left at 1 with the scaled trajectory
      InertialFactorArgs n = a;
      n.scalePrev[0] = n.scaleNext[0] = 1.0;
      const Vec9 eSecNoKnots = evaluateInertialFactorVariant(preint2, noEarth, n, nullptr);
      n.secondary = false;
      const Vec9 eMainNoKnots = evaluateInertialFactorVariant(preint1, noEarth, n, nullptr);
      std::printf(
          "  %s extr., s = %.2f: |error| main IMU %.2e, second IMU %.2e (rot %.1e vel %.1e pos "
          "%.1e); second IMU against s x its metric error %.1e; knots at 1: main %.2e, second "
          "%.2e\n",
          common ? "common" : "separate",
          s,
          eMain.norm(),
          eSec.norm(),
          eSec.head<3>().norm(),
          eSec.segment<3>(3).norm(),
          eSec.tail<3>().norm(),
          (eSec - eSecMetric).norm(),
          eMainNoKnots.norm(),
          eSecNoKnots.norm());
      EXPECT_LT(eMain.norm(), 1e-9);
      EXPECT_LT((eSec - eSecMetric).norm(), 1e-12);
      EXPECT_LT(eSec.norm(), 1e-4); // integration accuracy of the second IMU's samples
      if (s != 1.0) {
        EXPECT_GT(eMainNoKnots.norm(), 1e-2);
        EXPECT_GT(eSecNoKnots.norm(), 1e-2);
      }
    }
  }
}
