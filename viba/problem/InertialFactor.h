/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <viba/problem/SingleSessionProblem.h>

// Entry points to the inertial factor of InertialFactor.cpp, for tests and diagnostics (the factor
// types themselves stay in the .cpp file). See docs/preintegration_rotation_frame.md.

namespace visual_inertial_ba {

// The 9-vector error (rotation, velocity, position) of the plain inertial factor between two rigs
// (main IMU, no gravity/scale/drift knots), with the first-order correction of the frozen
// pre-integration for the change of `calib` since preintegrationData.calibEvalPoint, and its
// Jacobians (each one may be NullRef()). Every variant of the factor (knots, secondary IMUs)
// evaluates this same code. Pose perturbations are on the left (SE3::exp(delta) * T), the gravity
// Jacobian is for its two tangent directions (S2::ortho), the calibration Jacobian for
// ImuCalibParam::boxPlus.
Vec9 evaluateInertialFactor(
    const PreIntegrationData& preintegrationData,
    const Vec3& earthRateWorld,
    const ImuCalibParam& calib,
    const SE3& prev_T_imu_world,
    const Vec3& prev_vel_world,
    const SE3& next_T_imu_world,
    const Vec3& next_vel_world,
    const GravityData& gravityWorld,
    Ref<Mat9X> calib_Jacobian,
    Ref<Mat96> prev_T_imu_world_Jacobian,
    Ref<Mat93> prev_vel_world_Jacobian,
    Ref<Mat96> next_T_imu_world_Jacobian,
    Ref<Mat93> next_vel_world_Jacobian,
    Ref<Mat92> gravityWorld_Jacobian);

// The information matrix (inverse covariance) of that error, as SingleSessionProblem::
// addInertialFactor weights every inertial factor
Mat99 inertialInformation(const PreIntegrationData& preintegrationData);

} // namespace visual_inertial_ba
