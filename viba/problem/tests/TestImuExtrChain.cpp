/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests of the second IMU's inertial factor with its extrinsics chained through a camera
// (viba/problem/InertialFactor.cpp: ChainedImuExtrinsics around every variant of the second IMU's
// factor, through evaluateInertialFactorVariant of InertialFactor.h: the factor types the optimizer
// runs). T_imu_bodyImu = T_imu_cam * T_cam_bodyImu, see docs/imu_extrinsics_chain.md.
//
//   Jacobians: every analytic Jacobian against central differences, in particular those of the
//     links T_imu_cam and the camera extrinsics T_cam_bodyImu, for every variant (plain, Earth-rate
//     variable, scale knots, scale knots + Earth-rate variable, drift knots) and every form
//     (Common, Separate, SharedLink, SharedCam); non-trivial links (~0.1 rad, 7 mm) and camera
//     extrinsics (~0.3 rad, 6 cm), angular rates of a few rad/s, knots away from neutral, an Earth
//     rate with a horizontal part.
//   EqualsDirect: with the direct factor's extrinsics set to T_imu_cam * T_cam_bodyImu, the chained
//     factor's error is the direct factor's (bit for bit), its other Jacobians are the direct
//     factor's, the links' Jacobians are the direct extrinsics' Jacobians and the cameras' are those
//     times Ad(T_imu_cam) (summed over the two rigs for a shared variable).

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
// relates rigs 1 (A) and 2 (B)
YawDriftPath makePath(std::mt19937& g, const SE3& prevT, const SE3& nextT) {
  YawDriftPath path;
  path.timeSec = {0.0, 0.4, 0.7};
  path.knotTimeSec = {0.0, 0.5, 1.0};
  path.shift = true;
  const Vec3 refA = position(prevT) + randVec<Vec3>(g) * 0.02;
  const Vec3 refB = position(nextT) + randVec<Vec3>(g) * 0.02;
  path.refPos = {refA - randVec<Vec3>(g) * 0.5, refA, refB};
  return path;
}

enum class Variant { Plain, EarthH, Scale, ScaleEarthH, Drift };

const char* variantName(Variant v) {
  switch (v) {
    case Variant::Plain:
      return "plain";
    case Variant::EarthH:
      return "Earth-rate variable";
    case Variant::Scale:
      return "scale knots";
    case Variant::ScaleEarthH:
      return "scale knots + Earth-rate variable";
    case Variant::Drift:
      return "scale + drift knots";
  }
  return "";
}

const char* chainName(ImuExtrChain m) {
  switch (m) {
    case ImuExtrChain::None:
      return "direct";
    case ImuExtrChain::Common:
      return "Common";
    case ImuExtrChain::Separate:
      return "Separate";
    case ImuExtrChain::SharedLink:
      return "SharedLink";
    case ImuExtrChain::SharedCam:
      return "SharedCam";
  }
  return "";
}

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

SE3 perturbed(std::mt19937& g, const SE3& T, double trans, double rot) {
  Vec6 d;
  d << randVec<Vec3>(g) * trans, randVec<Vec3>(g) * rot; // Sophus: [trans, rot]
  return SE3::exp(d) * T;
}

// a random chained case: body states anywhere, velocities ~1 m/s, angular rates ~3 rad/s; camera
// extrinsics ~0.3 rad, 6 cm; links ~0.1 rad, 7 mm; the two rigs' variables a few mrad / mm apart
// where the form has two
Case makeCase(
    std::mt19937& g,
    const ImuCalibParam& calib,
    Variant v,
    ImuExtrChain m,
    YawDriftPath* path) {
  Case c;
  InertialFactorArgs& a = c.args;
  a.secondary = true;
  a.chain = m;
  a.calib = calib;
  a.prevT = SE3(SO3::exp(randVec<Vec3>(g)), randVec<Vec3>(g) * 2.0);
  a.nextT = SE3(SO3::exp(randVec<Vec3>(g)), randVec<Vec3>(g) * 2.0);
  a.prevVel = randVec<Vec3>(g);
  a.nextVel = randVec<Vec3>(g);
  a.prevOmega = randVec<Vec3>(g) * 3.0;
  a.nextOmega = randVec<Vec3>(g) * 3.0;
  a.prevCam = SE3(SO3::exp(randVec<Vec3>(g) * 0.3), randVec<Vec3>(g).normalized() * 0.06);
  a.prevLink = SE3(SO3::exp(randVec<Vec3>(g) * 0.1), randVec<Vec3>(g).normalized() * 0.007);
  const bool twoLinks = m == ImuExtrChain::Separate || m == ImuExtrChain::SharedCam;
  const bool twoCams = m == ImuExtrChain::Separate || m == ImuExtrChain::SharedLink;
  a.nextLink = twoLinks ? perturbed(g, a.prevLink, 1e-3, 3e-3) : a.prevLink;
  a.nextCam = twoCams ? perturbed(g, a.prevCam, 2e-3, 4e-3) : a.prevCam;
  const Vec3 gravityVec = randVec<Vec3>(g).normalized() * 9.81;
  a.gravity = GravityData{.radius = gravityVec.norm(), .vec = gravityVec};
  if (v == Variant::EarthH || v == Variant::ScaleEarthH) {
    c.estimated = true;
    c.earthH = Vec2(3.0e-5, -4.0e-5);
  }
  if (v == Variant::Scale || v == Variant::ScaleEarthH || v == Variant::Drift) {
    a.scaleKnots = true;
    a.alpha = uniform(g, 0.0, 1.0);
    a.nominalGravity = randVec<Vec3>(g).normalized() * 9.81;
    a.scalePrev[0] = 1.0 + 0.05 * randVec<Vec<1>>(g)[0];
    a.scaleNext[0] = 1.0 + 0.05 * randVec<Vec<1>>(g)[0];
  }
  if (v == Variant::Drift) {
    *path = makePath(g, a.prevT, a.nextT);
    a.yawPath = path;
    a.yawRigA = 1;
    a.yawRigB = 2;
    a.yawKnot0 = path->knotPairFor(1, 2);
    a.knotA << 0.03 * randVec<Vec<1>>(g)[0], randVec<Vec3>(g) * 0.05;
    a.knotB << 0.03 * randVec<Vec<1>>(g)[0], randVec<Vec3>(g) * 0.05;
  }
  return c;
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
  // (a shared variable is one: perturbing it moves both rigs' copies in the args)
  auto checkSE3 = [&](const char* name,
                      SE3 InertialFactorArgs::*member,
                      SE3 InertialFactorArgs::*twin,
                      const Mat96& jac) {
    double e = 0.0;
    for (int i = 0; i < 6; i++) {
      e = std::max(
          e,
          colErr(
              diff([&](Case& x, double h) {
                Vec6 d = Vec6::Zero();
                d[i] = h;
                x.args.*member = SE3::exp(d) * (x.args.*member);
                if (twin) {
                  x.args.*twin = x.args.*member;
                }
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
  using A = InertialFactorArgs;
  checkSE3("prev_pose", &A::prevT, nullptr, J.prevT);
  checkSE3("next_pose", &A::nextT, nullptr, J.nextT);
  checkVec3("prev_vel", &A::prevVel, J.prevVel);
  checkVec3("next_vel", &A::nextVel, J.nextVel);
  checkVec3("prev_omega", &A::prevOmega, J.prevOmega);
  checkVec3("next_omega", &A::nextOmega, J.nextOmega);
  switch (a.chain) {
    case ImuExtrChain::Common:
      checkSE3("link", &A::prevLink, &A::nextLink, J.prevLink);
      checkSE3("cam", &A::prevCam, &A::nextCam, J.prevCam);
      break;
    case ImuExtrChain::Separate:
      checkSE3("prev_link", &A::prevLink, nullptr, J.prevLink);
      checkSE3("next_link", &A::nextLink, nullptr, J.nextLink);
      checkSE3("prev_cam", &A::prevCam, nullptr, J.prevCam);
      checkSE3("next_cam", &A::nextCam, nullptr, J.nextCam);
      break;
    case ImuExtrChain::SharedLink:
      checkSE3("link", &A::prevLink, &A::nextLink, J.prevLink);
      checkSE3("prev_cam", &A::prevCam, nullptr, J.prevCam);
      checkSE3("next_cam", &A::nextCam, nullptr, J.nextCam);
      break;
    case ImuExtrChain::SharedCam:
      checkSE3("prev_link", &A::prevLink, nullptr, J.prevLink);
      checkSE3("next_link", &A::nextLink, nullptr, J.nextLink);
      checkSE3("cam", &A::prevCam, &A::nextCam, J.prevCam);
      break;
    case ImuExtrChain::None:
      break;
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

const Variant kVariants[] = {
    Variant::Plain, Variant::EarthH, Variant::Scale, Variant::ScaleEarthH, Variant::Drift};
const ImuExtrChain kChains[] = {
    ImuExtrChain::Common, ImuExtrChain::Separate, ImuExtrChain::SharedLink, ImuExtrChain::SharedCam};

} // namespace

TEST(TestImuExtrChain, Jacobians) {
  std::mt19937 g(42);
  ImuSetup setup;
  const int nT = setup.estOpts.errorStateSize();
  double worstAll = 0.0;
  for (const Variant v : kVariants) {
    for (const ImuExtrChain m : kChains) {
      std::vector<std::pair<std::string, double>> worst;
      for (int trial = 0; trial < 8; trial++) {
        ImuMeasurementModelParameters imuParams = pi::factoryImuParams();
        if (trial > 1) {
          pi::boxPlus(imuParams, setup.jacInd, randVecX(nT, g) * 0.05);
        }
        const auto meas = genRandomImuMeasurements(g, 0, 2'000'000);
        const auto preint = pi::computePreIntegration(
            setup.jacInd, meas, imuParams, setup.noiseModel, 850'000, 1'150'000);
        YawDriftPath path;
        Case c = makeCase(g, makeCalib(setup, imuParams), v, m, &path);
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
      const std::string label = std::string(variantName(v)) + ", " + chainName(m);
      std::printf("  %s:%s\n", label.c_str(), line.c_str());
      EXPECT_LT(worstCase, 1e-5) << label;
      worstAll = std::max(worstAll, worstCase);
    }
  }
  std::printf("  largest discrepancy over all blocks and cases: %.2e\n", worstAll);
}

TEST(TestImuExtrChain, EqualsDirect) {
  std::mt19937 g(7);
  ImuSetup setup;
  const int nT = setup.estOpts.errorStateSize();
  double maxErrDiff = 0.0, maxJacDiff = 0.0;
  for (const Variant v : kVariants) {
    for (const ImuExtrChain m : kChains) {
      for (int trial = 0; trial < 4; trial++) {
        ImuMeasurementModelParameters imuParams = pi::factoryImuParams();
        pi::boxPlus(imuParams, setup.jacInd, randVecX(nT, g) * 0.05);
        const auto meas = genRandomImuMeasurements(g, 0, 2'000'000);
        const auto preint = pi::computePreIntegration(
            setup.jacInd, meas, imuParams, setup.noiseModel, 850'000, 1'150'000);
        YawDriftPath path;
        const Case c = makeCase(g, makeCalib(setup, imuParams), v, m, &path);
        Case d = c; // the direct form with T_imu_bodyImu = T_imu_cam * T_cam_bodyImu
        d.args.chain = ImuExtrChain::None;
        d.args.commonExtrinsics = m == ImuExtrChain::Common;
        d.args.prevExtr = c.args.prevLink * c.args.prevCam;
        d.args.nextExtr = c.args.nextLink * c.args.nextCam;
        InertialFactorJacobians Jc, Jd;
        const Vec9 ec = evaluate(preint, kEarthRate, c, &Jc);
        const Vec9 ed = evaluate(preint, kEarthRate, d, &Jd);
        const std::string what = std::string(variantName(v)) + ", " + chainName(m);
        const double errDiff = (ec - ed).cwiseAbs().maxCoeff();
        maxErrDiff = std::max(maxErrDiff, errDiff);
        EXPECT_EQ(errDiff, 0.0) << what; // the same computation on the same composed extrinsics

        // the direct form's extrinsics Jacobians (common form: prevExtr)
        const Mat96 JdP = Jd.prevExtr;
        const Mat96 JdN = m == ImuExtrChain::Common ? Mat96::Zero() : Mat96(Jd.nextExtr);
        const Mat66 adP = c.args.prevLink.Adj(), adN = c.args.nextLink.Adj();
        std::vector<std::pair<const char*, double>> dj = {
            {"calib", (Jc.calib - Jd.calib).norm()},
            {"prevT", (Jc.prevT - Jd.prevT).norm()},
            {"nextT", (Jc.nextT - Jd.nextT).norm()},
            {"prevVel", (Jc.prevVel - Jd.prevVel).norm()},
            {"nextVel", (Jc.nextVel - Jd.nextVel).norm()},
            {"prevOmega", (Jc.prevOmega - Jd.prevOmega).norm()},
            {"nextOmega", (Jc.nextOmega - Jd.nextOmega).norm()}};
        switch (m) {
          case ImuExtrChain::Common:
            dj.push_back({"link", (Jc.prevLink - JdP).norm()});
            dj.push_back({"cam", (Jc.prevCam - JdP * adP).norm()});
            break;
          case ImuExtrChain::Separate:
            dj.push_back({"prevLink", (Jc.prevLink - JdP).norm()});
            dj.push_back({"nextLink", (Jc.nextLink - JdN).norm()});
            dj.push_back({"prevCam", (Jc.prevCam - JdP * adP).norm()});
            dj.push_back({"nextCam", (Jc.nextCam - JdN * adN).norm()});
            break;
          case ImuExtrChain::SharedLink:
            dj.push_back({"link", (Jc.prevLink - (JdP + JdN)).norm()});
            dj.push_back({"prevCam", (Jc.prevCam - JdP * adP).norm()});
            dj.push_back({"nextCam", (Jc.nextCam - JdN * adP).norm()});
            break;
          case ImuExtrChain::SharedCam:
            dj.push_back({"prevLink", (Jc.prevLink - JdP).norm()});
            dj.push_back({"nextLink", (Jc.nextLink - JdN).norm()});
            dj.push_back({"cam", (Jc.prevCam - (JdP * adP + JdN * adN)).norm()});
            break;
          case ImuExtrChain::None:
            break;
        }
        if (v == Variant::Plain || v == Variant::EarthH) {
          dj.push_back({"gravity", (Jc.gravity - Jd.gravity).norm()});
        } else {
          dj.push_back({"scalePrev", (Jc.scalePrev - Jd.scalePrev).norm()});
          dj.push_back({"scaleNext", (Jc.scaleNext - Jd.scaleNext).norm()});
        }
        if (c.estimated) {
          dj.push_back({"earthH", (Jc.earthH - Jd.earthH).norm()});
        }
        if (v == Variant::Drift) {
          dj.push_back({"knotA", (Jc.knotA - Jd.knotA).norm()});
          dj.push_back({"knotB", (Jc.knotB - Jd.knotB).norm()});
        }
        for (const auto& [name, diff] : dj) {
          maxJacDiff = std::max(maxJacDiff, diff);
          EXPECT_LT(diff, 1e-12) << what << ": " << name;
        }
      }
    }
  }
  std::printf(
      "  chained vs direct with the composed extrinsics: largest error difference %.2e, largest "
      "Jacobian difference (links: the direct one; cameras: times Ad(T_imu_cam)) %.2e\n",
      maxErrDiff,
      maxJacDiff);
}
