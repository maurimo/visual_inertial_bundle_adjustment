/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// SingleSessionProblem::addControlPointPrior (--control-points, docs/control_points.md): the
// residual (p - x) / sigma per surveyed axis, an axis without a value (nan height, nan or
// non-positive sigma) skipped (residual 0, zero Jacobian row, cost unchanged when the point moves
// along it), the Jacobian against finite differences, and the store's name (Histograms and
// --dump-factor-costs classify it by the enclosing function name).

#include <viba/problem/ControlPointPrior.h>
#include <viba/problem/SingleSessionProblem.h>

#include <gtest/gtest.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <string>

using namespace visual_inertial_ba;

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

struct Points {
  small_thing::Optimizer opt;
  SingleSessionProblem prob{opt, Muted};
  // landmark 0: full survey; landmark 1: no height; landmark 2: sigma_y not usable (0)
  Points() {
    prob.pointTrack_addNew(Vec3(10.0, -4.0, 1.5));
    prob.pointTrack_addNew(Vec3(-3.0, 7.0, 2.0));
    prob.pointTrack_addNew(Vec3(0.5, 0.5, 0.5));
    prob.addControlPointPrior(0, ControlPointPrior::make(Vec3(10.2, -4.1, 1.45), Vec3(0.01, 0.02, 0.03)));
    prob.addControlPointPrior(1, ControlPointPrior::make(Vec3(-3.0, 7.05, kNan), Vec3(0.01, 0.01, kNan)));
    prob.addControlPointPrior(2, ControlPointPrior::make(Vec3(0.4, 0.6, 0.7), Vec3(0.1, 0.0, 0.2)));
  }
};

} // namespace

TEST(ControlPointPrior, Residual) {
  const auto f = ControlPointPrior::make(Vec3(1.0, 2.0, kNan), Vec3(0.5, 0.25, 0.03));
  Mat33 J;
  const Vec3 r = f.eval(Vec3(2.0, 1.0, 100.0), &J);
  EXPECT_DOUBLE_EQ(r.x(), 2.0);
  EXPECT_DOUBLE_EQ(r.y(), -4.0);
  EXPECT_EQ(r.z(), 0.0); // (no surveyed height: skipped)
  EXPECT_DOUBLE_EQ(J(0, 0), 2.0);
  EXPECT_DOUBLE_EQ(J(1, 1), 4.0);
  EXPECT_EQ(J.row(2).norm(), 0.0);
  EXPECT_EQ(J(0, 1), 0.0);
  // sigma nan / 0 / negative / inf: no prior on that axis
  const auto g = ControlPointPrior::make(Vec3(1.0, 2.0, 3.0), Vec3(kNan, 0.0, -1.0));
  EXPECT_EQ(g.eval(Vec3(5.0, 6.0, 7.0)).norm(), 0.0);
  EXPECT_FALSE(ControlPointPrior::axisActive(1.0, std::numeric_limits<double>::infinity()));
  EXPECT_TRUE(ControlPointPrior::axisActive(1.0, 1e6));
}

TEST(ControlPointPrior, JacobianAndSkippedAxes) {
  Points s;
  std::string report;
  const bool ok = s.opt.verifyJacobians(1e-7, 1e-5, 1e-6, false, [&](const std::string& m) {
    report += m;
  });
  std::cout << report;
  EXPECT_TRUE(ok) << report;

  // the store is found by the enclosing function name, one store for all the priors
  int nStores = 0;
  for (const auto& [tid, store] : s.opt.factorStores.stores) {
    const std::string name = store->name();
    EXPECT_NE(
        name.find("visual_inertial_ba::SingleSessionProblem::addControlPointPrior("),
        std::string::npos)
        << name;
    EXPECT_EQ(store->numCosts(), 3);
    nStores++;
  }
  EXPECT_EQ(nStores, 1);

  // cost: point 0 (0.2/0.01, 0.1/0.02, 0.05/0.03), point 1 (0, 0.05/0.01, -), point 2 (0.1/0.1, -,
  // 0.2/0.2); 0.5 |r|^2 or |r|^2, whichever convention computeCost has
  const double sq = 20.0 * 20.0 + 5.0 * 5.0 + (0.05 / 0.03) * (0.05 / 0.03) + 5.0 * 5.0 + 1.0 + 1.0;
  const double c0 = s.opt.computeCost(false);
  std::cout << "cost " << c0 << ", |r|^2 " << sq << std::endl;
  EXPECT_TRUE(std::abs(c0 - 0.5 * sq) < 1e-9 * sq || std::abs(c0 - sq) < 1e-9 * sq) << c0;

  // moving point 1 along z and point 2 along y changes nothing
  s.prob.pointTrack(1).value.z() += 50.0;
  s.prob.pointTrack(2).value.y() -= 3.0;
  EXPECT_NEAR(s.opt.computeCost(false), c0, 1e-12 * c0);
  // moving point 1 along x does
  s.prob.pointTrack(1).value.x() += 0.01;
  EXPECT_GT(s.opt.computeCost(false), c0 + 0.4);
}
