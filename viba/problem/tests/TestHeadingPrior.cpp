/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// SingleSessionProblem::addHeadingPrior (--earth-rate-gps-yaw-prior-std): the Jacobian against
// finite differences away from the prior's value, and that the error is the turn about world z
// (a tilt about a horizontal world axis and a move of the position give none).

#include <viba/problem/SingleSessionProblem.h>

#include <gtest/gtest.h>

#include <cmath>
#include <iostream>
#include <string>

using namespace visual_inertial_ba;

namespace {

struct OneRig {
  small_thing::Optimizer opt;
  SingleSessionProblem prob{opt, Muted};
  SE3 T0; // T_bodyImu_world at the prior
  OneRig() {
    const SO3 R_world_rig = SO3::exp(Vec3(0.4, -1.1, 2.3));
    const Vec3 p(3.0, -2.0, 1.5);
    T0 = SE3(R_world_rig, p).inverse();
    prob.inertialPose_set(0, T0, Vec3::Zero(), Vec3::Zero(), 1000000);
    prob.addHeadingPrior(0, 0.5); // sqrt information 2
  }
  // the rig turned in world coordinates by R_w (R_world_rig -> R_w R_world_rig) and moved by dp
  void set(const SO3& R_w, const Vec3& dp) {
    const SE3 T_world_rig = T0.inverse();
    prob.inertialPose(0).T_bodyImu_world.value =
        SE3(R_w * T_world_rig.so3(), T_world_rig.translation() + dp).inverse();
  }
};

} // namespace

TEST(HeadingPrior, Jacobian) {
  OneRig s;
  for (const Vec3& w : {Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.3), Vec3(0.05, -0.08, -0.7),
                        Vec3(0.3, 0.2, 1.2)}) {
    s.set(SO3::exp(w), Vec3(0.1, 0.2, -0.3));
    std::string report;
    const bool ok = s.opt.verifyJacobians(1e-7, 1e-5, 1e-6, false, [&](const std::string& m) {
      report += m;
    });
    std::cout << "rotation " << w.transpose() << ":\n" << report;
    EXPECT_TRUE(ok) << report;
  }
}

TEST(HeadingPrior, Error) {
  OneRig s;
  const auto cost = [&](const SO3& R_w, const Vec3& dp) {
    s.set(R_w, dp);
    return s.opt.computeCost(false);
  };
  const double c1 = cost(SO3::rotZ(0.1), Vec3::Zero());
  const double c2 = cost(SO3::rotZ(0.2), Vec3::Zero());
  const double cTilt = cost(SO3::rotX(0.3) * SO3::rotY(-0.2), Vec3::Zero());
  const double cPos = cost(SO3(), Vec3(5.0, -3.0, 2.0));
  std::cout << "cost: yaw 0.1 " << c1 << ", yaw 0.2 " << c2 << ", tilt " << cTilt << ", position "
            << cPos << std::endl;
  // 0.5 * (2 * yaw)^2 or (2 * yaw)^2, whichever convention computeCost has
  EXPECT_NEAR(c2 / c1, 4.0, 1e-9);
  EXPECT_TRUE(std::abs(c1 - 0.02) < 1e-12 || std::abs(c1 - 0.04) < 1e-12) << c1;
  EXPECT_LT(cPos, 1e-20);
  // a tilt about world x then y: z . log(Rx Ry) is second order, about (0.3 * 0.2) / 2 = 0.03
  EXPECT_LT(cTilt, 4.0 * 0.035 * 0.035);
}
