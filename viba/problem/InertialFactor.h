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

// The 9-vector error of the inertial factor of a secondary IMU (SecondaryImuInertialFactor): the
// error above at this IMU's states, derived from the body (main) IMU's pose, velocity and angular
// rate at the two rigs and the extrinsics T_imu_bodyImu (separate variables at the two rigs), and
// its Jacobians (pose and extrinsics perturbations on the left, velocities and angular rates
// additive; each one may be NullRef()). earthH null: the Earth rate is earthRateWorld (the factor
// used when the horizontal Earth rate is not estimated), earthH_Jacobian is not written. earthH
// given: the horizontal components (world x, y) of the Earth rate as a variable, the vertical one
// earthRateWorld.z() (SecondaryImuInertialFactorEarthH, which uses the main IMU's variable, as
// InertialFactorEarthH), with earthH_Jacobian its Jacobian.
Vec9 evaluateSecondaryImuInertialFactor(
    const PreIntegrationData& preintegrationData,
    const Vec3& earthRateWorld,
    const Vec2* earthH,
    const ImuCalibParam& calib,
    const SE3& prev_T_bodyImu_world,
    const Vec3& prev_bodyImu_vel_world,
    const Vec3& prev_bodyImu_omega,
    const SE3& prev_T_imu_bodyImu,
    const SE3& next_T_bodyImu_world,
    const Vec3& next_bodyImu_vel_world,
    const Vec3& next_bodyImu_omega,
    const SE3& next_T_imu_bodyImu,
    const GravityData& gravityWorld,
    Ref<Mat9X> calib_Jacobian,
    Ref<Mat96> prev_T_bodyImu_world_Jacobian,
    Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
    Ref<Mat93> prev_bodyImu_omega_Jacobian,
    Ref<Mat96> prev_T_imu_bodyImu_Jacobian,
    Ref<Mat96> next_T_bodyImu_world_Jacobian,
    Ref<Mat93> next_bodyImu_vel_world_Jacobian,
    Ref<Mat93> next_bodyImu_omega_Jacobian,
    Ref<Mat96> next_T_imu_bodyImu_Jacobian,
    Ref<Mat92> gravityWorld_Jacobian,
    Ref<Mat92> earthH_Jacobian);

// The same with one extrinsics variable common to the two rigs
Vec9 evaluateSecondaryImuInertialFactorCommon(
    const PreIntegrationData& preintegrationData,
    const Vec3& earthRateWorld,
    const Vec2* earthH,
    const ImuCalibParam& calib,
    const SE3& prev_T_bodyImu_world,
    const Vec3& prev_bodyImu_vel_world,
    const Vec3& prev_bodyImu_omega,
    const SE3& next_T_bodyImu_world,
    const Vec3& next_bodyImu_vel_world,
    const Vec3& next_bodyImu_omega,
    const SE3& common_T_imu_bodyImu,
    const GravityData& gravityWorld,
    Ref<Mat9X> calib_Jacobian,
    Ref<Mat96> prev_T_bodyImu_world_Jacobian,
    Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
    Ref<Mat93> prev_bodyImu_omega_Jacobian,
    Ref<Mat96> next_T_bodyImu_world_Jacobian,
    Ref<Mat93> next_bodyImu_vel_world_Jacobian,
    Ref<Mat93> next_bodyImu_omega_Jacobian,
    Ref<Mat96> common_T_imu_bodyImu_Jacobian,
    Ref<Mat92> gravityWorld_Jacobian,
    Ref<Mat92> earthH_Jacobian);

// Second IMU with its extrinsics chained through a camera (--imu-extr-parent-cam,
// ChainedImuExtrinsics in InertialFactor.cpp, docs/imu_extrinsics_chain.md): T_imu_bodyImu =
// T_imu_cam * T_cam_bodyImu with the link and the camera extrinsics as the variables; the form by
// which of them the two rigs of a factor share. None: the direct form (T_imu_bodyImu variables).
enum class ImuExtrChain {
  None,
  Common, // one link and one camera variable for both rigs
  Separate, // a link and a camera variable for each rig
  SharedLink, // one link, a camera variable for each rig
  SharedCam, // a link for each rig, one camera variable
};

// Test entry point to every variant of the inertial factor, as SingleSessionProblem::
// addInertialFactor adds them (the factor types of InertialFactor.cpp): main or second IMU,
// with the gravity variable or with the scale knots (and nominal gravity), the Earth rate fixed or
// with its horizontal part as a variable, with or without the drift knots (YawDrift.h; scale-knot
// factors only, not with the estimated Earth rate).
struct InertialFactorArgs {
  // which factor
  bool secondary = false; // second IMU: prevT/nextT are the body (main) IMU's, with the angular
                          // rates and the extrinsics T_imu_bodyImu
  bool commonExtrinsics = false; // second IMU: one extrinsics variable (prevExtr) for both rigs
  bool scaleKnots = false; // InertialFactorScaleKnots / SecondaryImuInertialFactorScaleKnots
  double alpha = 0.0; // scale knots: the factor's place between them
  Vec3 nominalGravity = Vec3::Zero(); // scale knots: the gravity they scale
  const bool* scaleActive = nullptr; // scale knots: the scaleKnotsActive_ switch (null: active)
  const YawDriftPath* yawPath = nullptr; // drift knots (null: none)
  int yawRigA = 0, yawRigB = 1, yawKnot0 = 0; // drift knots: rigs in the path, first knot
  const Vec2* earthH = nullptr; // horizontal Earth rate as a variable (null: earthRateWorld)
  // the values of the variables
  ImuCalibParam calib;
  SE3 prevT, nextT; // T_imu_world (main IMU) or T_bodyImu_world (second IMU)
  Vec3 prevVel = Vec3::Zero(), nextVel = Vec3::Zero();
  Vec3 prevOmega = Vec3::Zero(), nextOmega = Vec3::Zero(); // second IMU
  SE3 prevExtr, nextExtr; // second IMU: T_imu_bodyImu (prevExtr: the common one)
  // second IMU chained through a camera (chain != None; then prevExtr / nextExtr are not used and
  // commonExtrinsics is ignored): the links T_imu_cam and the camera extrinsics T_cam_bodyImu of the
  // two rigs; the shared one is prevLink / prevCam (Common: both; SharedLink: the link; SharedCam:
  // the camera)
  ImuExtrChain chain = ImuExtrChain::None;
  SE3 prevLink, nextLink, prevCam, nextCam;
  GravityData gravity; // gravity variable (without the scale knots)
  Vec<1> scalePrev = Vec<1>::Ones(), scaleNext = Vec<1>::Ones();
  Vec<4> knotA = Vec<4>::Zero(), knotB = Vec<4>::Zero(); // drift knots
};

// the Jacobians of InertialFactorArgs' variables (those the factor has are written; the calibration
// one is resized)
struct InertialFactorJacobians {
  Mat9X calib;
  Mat96 prevT, nextT, prevExtr, nextExtr;
  Mat96 prevLink, nextLink, prevCam, nextCam; // chained extrinsics (the shared one: prev...)
  Mat93 prevVel, nextVel, prevOmega, nextOmega;
  Mat92 gravity, earthH;
  Vec9 scalePrev, scaleNext;
  Mat<9, 4> knotA, knotB;
};

Vec9 evaluateInertialFactorVariant(
    const PreIntegrationData& preintegrationData,
    const Vec3& earthRateWorld,
    const InertialFactorArgs& args,
    InertialFactorJacobians* jacobians);

// The information matrix (inverse covariance) of that error, as SingleSessionProblem::
// addInertialFactor weights every inertial factor
Mat99 inertialInformation(const PreIntegrationData& preintegrationData);

} // namespace visual_inertial_ba
