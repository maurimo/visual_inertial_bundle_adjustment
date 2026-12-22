/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests of the inertial factor of a secondary IMU with the Earth rate (viba/problem/InertialFactor.cpp,
// SecondaryImuInertialFactor and SecondaryImuInertialFactorEarthH, through
// evaluateSecondaryImuInertialFactor[Common] of InertialFactor.h: the code the optimizer runs).
//
//   Jacobians: every analytic Jacobian against central differences, with separate and with common
//     extrinsics, non-trivial extrinsics and angular rates, the Earth rate fixed or with its
//     horizontal part as a variable (a realistic value and a large one, 0.25 rad/s, where the
//     Jl(omega dt) of the Earth-rate Jacobian matters).
//   EstimatedEqualsFixed: with the variable at the fixed vector's horizontal part, the factor with
//     the variable gives the fixed-vector factor's error and Jacobians exactly.
//   IdentityExtrinsicsEqualsMain: with identity extrinsics the secondary factor is the main IMU's
//     factor (evaluateInertialFactor), with the fixed and with the estimated Earth rate.
// See docs/earth_rotation.md.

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

using namespace visual_inertial_ba;
namespace pi = visual_inertial_ba::preintegration;
using small_thing::NullRef;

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

// the states of the factor: the body (main) IMU's at the two rigs and the secondary IMU's
// extrinsics (prevExtr is the common one with common extrinsics)
struct Case {
  ImuCalibParam calib;
  SE3 prevT, prevExtr, nextT, nextExtr;
  Vec3 prevVel, prevOmega, nextVel, nextOmega;
  GravityData gravity;
  Vec2 earthH = Vec2::Zero();
};

struct Jacs {
  Mat9X calib;
  Mat96 prevT, prevExtr, nextT, nextExtr;
  Mat93 prevVel, prevOmega, nextVel, nextOmega;
  Mat92 gravity, earthH;
};

// estimated: the factor with the horizontal Earth rate c.earthH as a variable (else the fixed
// earthRate); common: one extrinsics variable (c.prevExtr); jacs: null for the error only
Vec9 evaluate(
    const PreIntegrationData& preint,
    const Vec3& earthRate,
    bool estimated,
    bool common,
    const Case& c,
    Jacs* jacs) {
  const Vec2* earthH = estimated ? &c.earthH : nullptr;
  if (jacs) {
    jacs->calib.resize(9, c.calib.estOpts->errorStateSize());
    jacs->earthH.setConstant(std::nan(""));
  }
  if (common) {
    return evaluateSecondaryImuInertialFactorCommon(
        preint,
        earthRate,
        earthH,
        c.calib,
        c.prevT,
        c.prevVel,
        c.prevOmega,
        c.nextT,
        c.nextVel,
        c.nextOmega,
        c.prevExtr,
        c.gravity,
        jacs ? Ref<Mat9X>(jacs->calib) : NullRef(),
        jacs ? Ref<Mat96>(jacs->prevT) : NullRef(),
        jacs ? Ref<Mat93>(jacs->prevVel) : NullRef(),
        jacs ? Ref<Mat93>(jacs->prevOmega) : NullRef(),
        jacs ? Ref<Mat96>(jacs->nextT) : NullRef(),
        jacs ? Ref<Mat93>(jacs->nextVel) : NullRef(),
        jacs ? Ref<Mat93>(jacs->nextOmega) : NullRef(),
        jacs ? Ref<Mat96>(jacs->prevExtr) : NullRef(),
        jacs ? Ref<Mat92>(jacs->gravity) : NullRef(),
        jacs && estimated ? Ref<Mat92>(jacs->earthH) : NullRef());
  }
  return evaluateSecondaryImuInertialFactor(
      preint,
      earthRate,
      earthH,
      c.calib,
      c.prevT,
      c.prevVel,
      c.prevOmega,
      c.prevExtr,
      c.nextT,
      c.nextVel,
      c.nextOmega,
      c.nextExtr,
      c.gravity,
      jacs ? Ref<Mat9X>(jacs->calib) : NullRef(),
      jacs ? Ref<Mat96>(jacs->prevT) : NullRef(),
      jacs ? Ref<Mat93>(jacs->prevVel) : NullRef(),
      jacs ? Ref<Mat93>(jacs->prevOmega) : NullRef(),
      jacs ? Ref<Mat96>(jacs->prevExtr) : NullRef(),
      jacs ? Ref<Mat96>(jacs->nextT) : NullRef(),
      jacs ? Ref<Mat93>(jacs->nextVel) : NullRef(),
      jacs ? Ref<Mat93>(jacs->nextOmega) : NullRef(),
      jacs ? Ref<Mat96>(jacs->nextExtr) : NullRef(),
      jacs ? Ref<Mat92>(jacs->gravity) : NullRef(),
      jacs && estimated ? Ref<Mat92>(jacs->earthH) : NullRef());
}

// random case: body poses anywhere, velocities ~1 m/s, angular rates ~1.5 rad/s, extrinsics of
// ~0.5 rad and ~0.1 m (separate ones a few mrad / mm apart)
Case makeCase(std::mt19937& g, const ImuCalibParam& calib) {
  Case c;
  c.calib = calib;
  c.prevT = SE3(SO3::exp(randVec<Vec3>(g)), randVec<Vec3>(g) * 2.0);
  c.nextT = SE3(SO3::exp(randVec<Vec3>(g)), randVec<Vec3>(g) * 2.0);
  c.prevVel = randVec<Vec3>(g);
  c.nextVel = randVec<Vec3>(g);
  c.prevOmega = randVec<Vec3>(g) * 1.5;
  c.nextOmega = randVec<Vec3>(g) * 1.5;
  c.prevExtr = SE3(SO3::exp(randVec<Vec3>(g) * 0.5), randVec<Vec3>(g) * 0.1);
  Vec6 d;
  d << randVec<Vec3>(g) * 3e-3, randVec<Vec3>(g) * 5e-3; // Sophus: [trans, rot]
  c.nextExtr = SE3::exp(d) * c.prevExtr;
  const Vec3 gravityVec = randVec<Vec3>(g).normalized() * 9.81;
  c.gravity = GravityData{.radius = gravityVec.norm(), .vec = gravityVec};
  return c;
}

double colErr(const Vec9& num, const Vec9& anl) {
  return (num - anl).norm() / std::max(num.norm(), 1.0);
}

struct JacobianErrors {
  double calib = 0, prevPose = 0, prevVel = 0, prevOmega = 0, prevExtr = 0, nextPose = 0,
         nextVel = 0, nextOmega = 0, nextExtr = 0, gravity = 0, earthH = 0;
  double max() const {
    return std::max(
        {calib,
         prevPose,
         prevVel,
         prevOmega,
         prevExtr,
         nextPose,
         nextVel,
         nextOmega,
         nextExtr,
         gravity,
         earthH});
  }
  void maxWith(const JacobianErrors& o) {
    calib = std::max(calib, o.calib);
    prevPose = std::max(prevPose, o.prevPose);
    prevVel = std::max(prevVel, o.prevVel);
    prevOmega = std::max(prevOmega, o.prevOmega);
    prevExtr = std::max(prevExtr, o.prevExtr);
    nextPose = std::max(nextPose, o.nextPose);
    nextVel = std::max(nextVel, o.nextVel);
    nextOmega = std::max(nextOmega, o.nextOmega);
    nextExtr = std::max(nextExtr, o.nextExtr);
    gravity = std::max(gravity, o.gravity);
    earthH = std::max(earthH, o.earthH);
  }
};

// largest |numeric - analytic| / max(1, |numeric column|) over the columns of every block
JacobianErrors checkJacobians(
    const PreIntegrationData& preint,
    const Vec3& earthRate,
    bool estimated,
    bool common,
    const Case& c,
    double eps) {
  Jacs J;
  evaluate(preint, earthRate, estimated, common, c, &J);
  auto diff = [&](const auto& perturb) {
    Case p = c, m = c;
    perturb(p, eps);
    perturb(m, -eps);
    return Vec9(
        (evaluate(preint, earthRate, estimated, common, p, nullptr) -
         evaluate(preint, earthRate, estimated, common, m, nullptr)) /
        (2.0 * eps));
  };
  JacobianErrors e;
  for (int i = 0; i < 6; i++) {
    auto se3 = [i](double h) {
      Vec6 d = Vec6::Zero();
      d[i] = h;
      return SE3::exp(d);
    };
    e.prevPose = std::max(
        e.prevPose,
        colErr(diff([&](Case& x, double h) { x.prevT = se3(h) * x.prevT; }), J.prevT.col(i)));
    e.nextPose = std::max(
        e.nextPose,
        colErr(diff([&](Case& x, double h) { x.nextT = se3(h) * x.nextT; }), J.nextT.col(i)));
    e.prevExtr = std::max(
        e.prevExtr,
        colErr(
            diff([&](Case& x, double h) { x.prevExtr = se3(h) * x.prevExtr; }), J.prevExtr.col(i)));
    if (!common) {
      e.nextExtr = std::max(
          e.nextExtr,
          colErr(
              diff([&](Case& x, double h) { x.nextExtr = se3(h) * x.nextExtr; }),
              J.nextExtr.col(i)));
    }
  }
  for (int i = 0; i < 3; i++) {
    e.prevVel = std::max(
        e.prevVel, colErr(diff([&](Case& x, double h) { x.prevVel[i] += h; }), J.prevVel.col(i)));
    e.nextVel = std::max(
        e.nextVel, colErr(diff([&](Case& x, double h) { x.nextVel[i] += h; }), J.nextVel.col(i)));
    e.prevOmega = std::max(
        e.prevOmega,
        colErr(diff([&](Case& x, double h) { x.prevOmega[i] += h; }), J.prevOmega.col(i)));
    e.nextOmega = std::max(
        e.nextOmega,
        colErr(diff([&](Case& x, double h) { x.nextOmega[i] += h; }), J.nextOmega.col(i)));
  }
  const auto ortho = small_thing::S2::ortho(c.gravity.vec); // 2x3
  for (int i = 0; i < 2; i++) {
    e.gravity = std::max(
        e.gravity,
        colErr(
            diff([&](Case& x, double h) { x.gravity.vec += ortho.row(i).transpose() * h; }),
            J.gravity.col(i)));
    if (estimated) {
      e.earthH = std::max(
          e.earthH, colErr(diff([&](Case& x, double h) { x.earthH[i] += h; }), J.earthH.col(i)));
    }
  }
  const int nT = c.calib.estOpts->errorStateSize();
  for (int i = 0; i < nT; i++) {
    e.calib = std::max(
        e.calib,
        colErr(
            diff([&](Case& x, double h) {
              VecX d = VecX::Zero(nT);
              d[i] = h;
              x.calib.boxPlus(d);
            }),
            J.calib.col(i)));
  }
  return e;
}

void printJacobianErrors(const char* label, const JacobianErrors& e) {
  std::printf(
      "  %-30s calib %.1e prev pose %.1e vel %.1e omega %.1e extr %.1e | next pose %.1e vel %.1e "
      "omega %.1e extr %.1e | gravity %.1e earthH %.1e\n",
      label,
      e.calib,
      e.prevPose,
      e.prevVel,
      e.prevOmega,
      e.prevExtr,
      e.nextPose,
      e.nextVel,
      e.nextOmega,
      e.nextExtr,
      e.gravity,
      e.earthH);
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

// the fixed Earth rate of the tests (horizontal part non-zero, as with --earth-rate-world)
const Vec3 kEarthRate(2.1e-5, 4.4e-5, 5.4e-5);

} // namespace

TEST(TestSecondaryImuEarthRate, Jacobians) {
  std::mt19937 g(42);
  ImuSetup setup;
  const int nT = setup.estOpts.errorStateSize();
  struct Mode {
    const char* label;
    bool estimated;
    Vec2 earthH;
  };
  const Mode modes[] = {
      {"fixed Earth rate", false, Vec2::Zero()},
      {"estimated, 5e-5 rad/s", true, Vec2(3.0e-5, -4.0e-5)},
      {"estimated, 0.25 rad/s", true, Vec2(0.15, -0.2)},
  };
  JacobianErrors worstAll;
  for (const bool common : {false, true}) {
    for (const Mode& mode : modes) {
      JacobianErrors worst;
      for (int trial = 0; trial < 20; trial++) {
        ImuMeasurementModelParameters imuParams = pi::factoryImuParams();
        if (trial > 2) {
          pi::boxPlus(imuParams, setup.jacInd, randVecX(nT, g) * 0.05);
        }
        const auto meas = genRandomImuMeasurements(g, 0, 2'000'000);
        const auto preint = pi::computePreIntegration(
            setup.jacInd, meas, imuParams, setup.noiseModel, 850'000, 1'150'000);
        Case c = makeCase(g, makeCalib(setup, imuParams));
        if (trial % 3 == 2) { // away from the pre-integration's evaluation point
          c.calib.boxPlus(randVecX(nT, g) * 1e-3);
        }
        c.earthH = mode.earthH;
        worst.maxWith(checkJacobians(preint, kEarthRate, mode.estimated, common, c, 1e-7));
      }
      char label[64];
      std::snprintf(label, sizeof(label), "%s, %s:", common ? "common" : "separate", mode.label);
      printJacobianErrors(label, worst);
      EXPECT_LT(worst.max(), 1e-5) << label;
      worstAll.maxWith(worst);
    }
  }
  std::printf("  largest discrepancy over all blocks and cases: %.2e\n", worstAll.max());
}

TEST(TestSecondaryImuEarthRate, EstimatedEqualsFixed) {
  std::mt19937 g(5);
  ImuSetup setup;
  const int nT = setup.estOpts.errorStateSize();
  for (int trial = 0; trial < 10; trial++) {
    ImuMeasurementModelParameters imuParams = pi::factoryImuParams();
    pi::boxPlus(imuParams, setup.jacInd, randVecX(nT, g) * 0.05);
    const auto meas = genRandomImuMeasurements(g, 0, 2'000'000);
    const auto preint = pi::computePreIntegration(
        setup.jacInd, meas, imuParams, setup.noiseModel, 850'000, 1'150'000);
    Case c = makeCase(g, makeCalib(setup, imuParams));
    c.calib.boxPlus(randVecX(nT, g) * 1e-3);
    c.earthH = kEarthRate.head<2>();
    for (const bool common : {false, true}) {
      Jacs jf, je;
      const Vec9 ef = evaluate(preint, kEarthRate, false, common, c, &jf);
      const Vec9 ee = evaluate(preint, kEarthRate, true, common, c, &je);
      ASSERT_GT(ef.norm(), 0.0);
      for (int k = 0; k < 9; k++) {
        EXPECT_EQ(ee[k], ef[k]) << "trial " << trial << " common " << common << " row " << k;
      }
      EXPECT_TRUE(je.calib == jf.calib);
      EXPECT_TRUE(je.prevT == jf.prevT);
      EXPECT_TRUE(je.prevVel == jf.prevVel);
      EXPECT_TRUE(je.prevOmega == jf.prevOmega);
      EXPECT_TRUE(je.prevExtr == jf.prevExtr);
      EXPECT_TRUE(je.nextT == jf.nextT);
      EXPECT_TRUE(je.nextVel == jf.nextVel);
      EXPECT_TRUE(je.nextOmega == jf.nextOmega);
      if (!common) {
        EXPECT_TRUE(je.nextExtr == jf.nextExtr);
      }
      EXPECT_TRUE(je.gravity == jf.gravity);
      EXPECT_TRUE(je.earthH.allFinite());
    }
  }
}

TEST(TestSecondaryImuEarthRate, IdentityExtrinsicsEqualsMain) {
  std::mt19937 g(11);
  ImuSetup setup;
  const int nT = setup.estOpts.errorStateSize();
  double maxDiff = 0.0, maxJacDiff = 0.0;
  for (int trial = 0; trial < 10; trial++) {
    ImuMeasurementModelParameters imuParams = pi::factoryImuParams();
    pi::boxPlus(imuParams, setup.jacInd, randVecX(nT, g) * 0.05);
    const auto meas = genRandomImuMeasurements(g, 0, 2'000'000);
    const auto preint = pi::computePreIntegration(
        setup.jacInd, meas, imuParams, setup.noiseModel, 850'000, 1'150'000);
    Case c = makeCase(g, makeCalib(setup, imuParams));
    c.calib.boxPlus(randVecX(nT, g) * 1e-3);
    c.prevExtr = SE3();
    c.nextExtr = SE3();
    c.earthH = Vec2(3.0e-5, -4.0e-5);
    const Vec3 estimatedRate(c.earthH.x(), c.earthH.y(), kEarthRate.z());
    for (const bool estimated : {false, true}) {
      const Vec3& mainRate = estimated ? estimatedRate : kEarthRate;
      Mat9X calibJac(9, nT);
      Mat96 prevPoseJac, nextPoseJac;
      Mat93 prevVelJac, nextVelJac;
      Mat92 gravityJac;
      const Vec9 eMain = evaluateInertialFactor(
          preint,
          mainRate,
          c.calib,
          c.prevT,
          c.prevVel,
          c.nextT,
          c.nextVel,
          c.gravity,
          calibJac,
          prevPoseJac,
          prevVelJac,
          nextPoseJac,
          nextVelJac,
          gravityJac);
      for (const bool common : {false, true}) {
        Jacs J;
        const Vec9 eSec = evaluate(preint, kEarthRate, estimated, common, c, &J);
        const double d = (eSec - eMain).norm() / std::max(1.0, eMain.norm());
        maxDiff = std::max(maxDiff, d);
        EXPECT_LT(d, 1e-12) << "trial " << trial << " estimated " << estimated << " common "
                            << common;
        // the Jacobians of the body states are the main factor's; the angular rates do not enter
        const double dj = std::max(
            {(J.calib - calibJac).norm(),
             (J.prevT - prevPoseJac).norm(),
             (J.prevVel - prevVelJac).norm(),
             (J.nextT - nextPoseJac).norm(),
             (J.nextVel - nextVelJac).norm(),
             (J.gravity - gravityJac).norm(),
             J.prevOmega.norm(),
             J.nextOmega.norm()});
        maxJacDiff = std::max(maxJacDiff, dj);
        EXPECT_LT(dj, 1e-9) << "trial " << trial << " estimated " << estimated << " common "
                            << common;
      }
    }
  }
  std::printf(
      "  identity extrinsics: largest relative error difference %.2e, Jacobian difference %.2e\n",
      maxDiff,
      maxJacDiff);
}
