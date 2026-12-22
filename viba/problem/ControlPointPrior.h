/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <viba/problem/Types.h>

#include <cmath>

namespace visual_inertial_ba {

// Control point (--control-points, docs/control_points.md): a prior on the world position p of a
// landmark at a surveyed position x, residual (p - x) / sigma on each axis with a surveyed value and
// a finite sigma > 0; the other axes (eg a point without a surveyed height) give a residual of 0
// with a zero Jacobian row. Quadratic (no robust loss). The landmark is in world coordinates
// (PointHost::rigIndex < 0), so its variable is p.
struct ControlPointPrior {
  Vec3 surveyed = Vec3::Zero(); // 0 on the axes without a value
  Vec3 sqrtW = Vec3::Zero(); // 1 / sigma, 0 on the axes without a value

  // from the surveyed position and sigmas as read (nan: no value on that axis)
  static ControlPointPrior make(const Vec3& xyz, const Vec3& sigma) {
    ControlPointPrior f;
    for (int k = 0; k < 3; k++) {
      if (axisActive(xyz[k], sigma[k])) {
        f.surveyed[k] = xyz[k];
        f.sqrtW[k] = 1.0 / sigma[k];
      }
    }
    return f;
  }
  static bool axisActive(double value, double sigma) {
    return std::isfinite(value) && std::isfinite(sigma) && sigma > 0.0;
  }

  // residual, and its Jacobian with respect to p if J != nullptr
  Vec3 eval(const Vec3& p, Mat33* J = nullptr) const {
    if (J != nullptr) {
      *J = sqrtW.asDiagonal();
    }
    return (p - surveyed).cwiseProduct(sqrtW);
  }
};

} // namespace visual_inertial_ba
