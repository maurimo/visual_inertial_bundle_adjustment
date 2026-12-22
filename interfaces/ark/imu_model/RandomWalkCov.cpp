/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <imu_model/RandomWalkCov.h>

namespace visual_inertial_ba {

// extended model (branch imu_model_ext): random walk variances per second and turn-on std (the
// factory prior is inflated by --imu-calib-fprio-infl, default 100: effectively free; the 5-s
// windows are tied by the walk, so each term is close to a constant per recording)
double gImuExtGSensRWVarPerSec = 1e-14; // ((rad/s)/(m/s^2))^2 / s (--imu-ext-gsens-rw-var)
double gImuExtGSensPriorStd = -1.0; // (--imu-ext-gsens-prior-std; see FactoryCalibPriors.cpp)
double gImuAccelScalePriorStd = -1.0; // (--imu-accel-scale-prior-std; build_parity)
double gImuAccelNonorthPriorStd = -1.0; // (--imu-accel-nonorth-prior-std; build_parity)
constexpr double kGyroGSensTurnonStd = 1e-4; // (rad/s)/(m/s^2) (0.06 deg/s/g)
constexpr double kAccelAxesOffsetRWVarPerSec = 1e-12; // m^2/s
constexpr double kAccelAxesOffsetTurnonStd = 5e-3; // m
constexpr double kGyroNonLinRWVarPerSec[2] = {1e-12, 1e-12}; // (1/(rad/s))^2 / s, (1/(rad/s)^2)^2 / s
constexpr double kGyroNonLinTurnonStd[2] = {1e-2, 1e-2};
constexpr double kAccelNonLinRWVarPerSec[2] = {1e-14, 1e-16};
constexpr double kAccelNonLinTurnonStd[2] = {1e-3, 1e-4}; // 1/(m/s^2), 1/(m/s^2)^2

Eigen::VectorXd imuCalibRandomWalkCov(
    const ImuNoiseModelParameters& noiseParams,
    const ImuCalibrationJacobianIndices& jacInd,
    double dtSec) {
  Eigen::VectorXd qDiag(jacInd.getErrorStateSize());

  if (jacInd.accelBiasIdx() >= 0) {
    qDiag.template segment<3>(jacInd.accelBiasIdx()) =
        dtSec * noiseParams.accelBiasRandomWalkVarM2Sec4PerSec;
  }
  if (jacInd.gyroBiasIdx() >= 0) {
    qDiag.template segment<3>(jacInd.gyroBiasIdx()) =
        dtSec * noiseParams.gyroBiasRandomWalkVarRad2Sec2PerSec;
  }
  if (jacInd.gyroScaleIdx() >= 0) {
    qDiag.template segment<3>(jacInd.gyroScaleIdx()) =
        dtSec * noiseParams.gyroScaleRandomWalkVarPerSec;
  }
  if (jacInd.accelScaleIdx() >= 0) {
    qDiag.template segment<3>(jacInd.accelScaleIdx()) =
        dtSec * noiseParams.accelScaleRandomWalkVarPerSec;
  }
  if (jacInd.accelNonorthIdx() >= 0) {
    qDiag.template segment<3>(jacInd.accelNonorthIdx()) =
        dtSec * noiseParams.accelNonorthRandomWalkVarPerSec;
  }
  if (jacInd.gyroNonorthIdx() >= 0) {
    qDiag.template segment<6>(jacInd.gyroNonorthIdx()) =
        dtSec * noiseParams.gyroNonorthRandomWalkWVarPerSec;
  }
  if (jacInd.referenceImuTimeOffsetIdx() >= 0) {
    qDiag(jacInd.referenceImuTimeOffsetIdx()) =
        noiseParams.refImuTimeOffsetRandomWalkVarSec2PerSec * dtSec;
  }
  if (jacInd.gyroAccelTimeOffsetIdx() >= 0) {
    qDiag(jacInd.gyroAccelTimeOffsetIdx()) =
        noiseParams.gyroAccelTimeOffsetRandomWalkVarSec2PerSec * dtSec;
  }
  if (jacInd.gyroGSensitivityIdx() >= 0) {
    qDiag.template segment<9>(jacInd.gyroGSensitivityIdx()).setConstant(gImuExtGSensRWVarPerSec * dtSec);
  }
  if (jacInd.accelAxesOffsetIdx() >= 0) {
    qDiag.template segment<6>(jacInd.accelAxesOffsetIdx()).setConstant(kAccelAxesOffsetRWVarPerSec * dtSec);
  }
  for (int k = 0; k < jacInd.gyroNonLinearityOrds(); k++) {
    qDiag.template segment<3>(jacInd.gyroNonLinearityIdx() + 3 * k).setConstant(kGyroNonLinRWVarPerSec[k] * dtSec);
  }
  for (int k = 0; k < jacInd.accelNonLinearityOrds(); k++) {
    qDiag.template segment<3>(jacInd.accelNonLinearityIdx() + 3 * k).setConstant(kAccelNonLinRWVarPerSec[k] * dtSec);
  }

  return qDiag;
}

Eigen::VectorXd imuCalibTurnonStdDev(
    const ImuNoiseModelParameters& noiseParams,
    const ImuCalibrationJacobianIndices& jacInd) {
  Eigen::VectorXd result(jacInd.getErrorStateSize());

  if (jacInd.gyroBiasIdx() >= 0) {
    result.template segment<3>(jacInd.gyroBiasIdx()) = noiseParams.gyroBiasTurnonStdRadSec;
  }
  if (jacInd.accelBiasIdx() >= 0) {
    result.template segment<3>(jacInd.accelBiasIdx()) = noiseParams.accelBiasTurnonStdMSec2;
  }
  if (jacInd.gyroScaleIdx() >= 0) {
    result.template segment<3>(jacInd.gyroScaleIdx()) = noiseParams.gyroScaleTurnonStd;
  }
  if (jacInd.accelScaleIdx() >= 0) {
    result.template segment<3>(jacInd.accelScaleIdx()) = noiseParams.accelScaleTurnonStd;
  }
  if (jacInd.gyroNonorthIdx() >= 0) {
    result.template segment<6>(jacInd.gyroNonorthIdx()) = noiseParams.gyroNonorthTurnonStd;
  }
  if (jacInd.accelNonorthIdx() >= 0) {
    result.template segment<3>(jacInd.accelNonorthIdx()) = noiseParams.accelNonorthTurnonStd;
  }
  if (jacInd.referenceImuTimeOffsetIdx() >= 0) {
    result(jacInd.referenceImuTimeOffsetIdx()) = noiseParams.refImuTimeOffsetTurnonStdSec;
  }
  if (jacInd.gyroAccelTimeOffsetIdx() >= 0) {
    result(jacInd.gyroAccelTimeOffsetIdx()) = noiseParams.gyroAccelTimeOffsetTurnonStdSec;
  }
  if (jacInd.gyroGSensitivityIdx() >= 0) {
    result.template segment<9>(jacInd.gyroGSensitivityIdx()).setConstant(kGyroGSensTurnonStd);
  }
  if (jacInd.accelAxesOffsetIdx() >= 0) {
    result.template segment<6>(jacInd.accelAxesOffsetIdx()).setConstant(kAccelAxesOffsetTurnonStd);
  }
  for (int k = 0; k < jacInd.gyroNonLinearityOrds(); k++) {
    result.template segment<3>(jacInd.gyroNonLinearityIdx() + 3 * k).setConstant(kGyroNonLinTurnonStd[k]);
  }
  for (int k = 0; k < jacInd.accelNonLinearityOrds(); k++) {
    result.template segment<3>(jacInd.accelNonLinearityIdx() + 3 * k).setConstant(kAccelNonLinTurnonStd[k]);
  }

  return result;
}

} // namespace visual_inertial_ba
