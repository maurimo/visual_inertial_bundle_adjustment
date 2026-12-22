/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <imu_types/SignalStatistics.h>
#include <sophus/se3.hpp>
#include <Eigen/Core>

namespace imu_types {

/**
 * IMU model parameters. All parameters describe how a true acceleration/angular velocity is
 * distorted into the measured reading. The model is defined as:
 * "true" = "compensated" = "undistorted"
 * "measured" = "uncompensated" = "distorted"
 *
 * a_measured = getAccelScaleMat() * (a_true + accelBiasMSec2)
 *            = accelScale * accelNonorth * (a_true + accelBiasMSec2)
 * w_measured = getGyroScaleMat() * (w_true + gyroBiasRadSec)
 *            = gyroScale * gyroNonorth * (w_true + gyroBiasRadSec)
 * This is implemented in getCompensatedImuMeasurement().
 */
struct ImuMeasurementModelParameters {
  /// The scale of each of the gyro axes. These factors map from a true angular velocity to the
  /// scaled measured omega.
  Eigen::Vector3d gyroScaleVec;

  /// The scale of each of the accel axes. These factors map from a true acceleration to the scaled
  /// measured acceleration.
  Eigen::Vector3d accelScaleVec;

  /// Additive bias, m/sec^2 in the rectified (aka compensated, calibrated) accel frame.
  Eigen::Vector3d accelBiasMSec2;

  /// Additive bias, rad/sec in the rectified gyro frame.
  Eigen::Vector3d gyroBiasRadSec;

  /// Nonorthogonality of accel axes. Each row of the matrix must be unit norm. This is upper
  /// triangular.
  Eigen::Matrix3d accelNonorth;

  /// Nonorthogonality of gyro axes. Each row of the matrix must be unit norm. This does not have to
  /// be upper triangular in case the gyroscope axis are slightly rotated with respect to the
  /// accelerometer axes.
  Eigen::Matrix3d gyroNonorth;

  // The time offsets of the recorded timestamps. This means that if we record a measurement at t,
  // this actually corresponds to the omega/specific force at t-time_offset.
  // If we estimte the time offset wrt. a reference clock (e.g. camera timestamps), we reconstruct
  // the timestamps
  //   tReference = tAccel - dtReferenceAccel
  //   tAccel = tReference + dtReferenceAccel
  double dtReferenceAccelSec;
  double dtReferenceGyroSec;

  // Extended model (branch imu_model_ext, backported from RustyCraft src/imu_types; all zero by
  // default, i.e. the linear model above):
  // gyro g-sensitivity: w_compensated -= gyroGSensitivity * a_raw [(rad/s) / (m/s^2)]
  Eigen::Matrix3d gyroGSensitivity;
  // accelerometer axes offsets (size effect): columns = position of the y and of the z accel axis
  // relative to the x one [m]; the centripetal + tangential acceleration at those points is removed
  Eigen::Matrix<double, 3, 2> accelAxesOffsetM;
  // non-linearity: column k holds the per-axis coefficients of raw^(k+2) (k = 0: x^2, k = 1: x^3),
  // linearized = raw + sum_k c_k .* raw^(k+2), before scale and non-orthogonality
  static constexpr int kMaxNonLinearityOrds = 2;
  Eigen::Matrix<double, 3, kMaxNonLinearityOrds> gyroNonLinearity;
  Eigen::Matrix<double, 3, kMaxNonLinearityOrds> accelNonLinearity;

  ImuMeasurementModelParameters() {
    reset();
  }

  // Default copy & move ctors
  ImuMeasurementModelParameters(const ImuMeasurementModelParameters& other) = default;
  ImuMeasurementModelParameters& operator=(const ImuMeasurementModelParameters& other) = default;
  ImuMeasurementModelParameters(ImuMeasurementModelParameters&& other) noexcept = default;
  ImuMeasurementModelParameters& operator=(ImuMeasurementModelParameters&& other) noexcept =
      default;

  void reset() {
    // default values
    gyroNonorth = Eigen::Matrix3d::Identity();
    accelNonorth = Eigen::Matrix3d::Identity();

    accelBiasMSec2.setZero();
    gyroBiasRadSec.setZero();

    gyroScaleVec.setConstant(1.0);
    accelScaleVec.setConstant(1.0);

    dtReferenceAccelSec = 0.0;
    dtReferenceGyroSec = 0.0;
    gyroGSensitivity.setZero();
    accelAxesOffsetM.setZero();
    gyroNonLinearity.setZero();
    accelNonLinearity.setZero();
  }

  bool hasExtendedModel() const {
    return !gyroGSensitivity.isZero(0) || !accelAxesOffsetM.isZero(0) ||
        !gyroNonLinearity.isZero(0) || !accelNonLinearity.isZero(0);
  }

  inline void getCompensatedImuMeasurement(
      const SignalStatistics& uncompensatedGyroRadSec,
      const SignalStatistics& uncompensatedAccelMSec2,
      Eigen::Vector3d& compensatedGyroRadSec,
      Eigen::Vector3d& compensatedAccelMSec2) const {
    const Eigen::Matrix3d accelScaleInv = getAccelScaleMat().inverse();
    const Eigen::Matrix3d gyroScaleInv = getGyroScaleMat().inverse();

    if (!hasExtendedModel()) {
      // compensated gyro first
      compensatedGyroRadSec.noalias() =
          gyroScaleInv * uncompensatedGyroRadSec.averageSignal - gyroBiasRadSec;
      compensatedAccelMSec2.noalias() =
          accelScaleInv * uncompensatedAccelMSec2.averageSignal - accelBiasMSec2;
      return;
    }

    // extended model (as RustyCraft's get_compensated_imu_measurement, without g2-sensitivity)
    const Eigen::Vector3d& rawGyro = uncompensatedGyroRadSec.averageSignal;
    const Eigen::Vector3d& rawAccel = uncompensatedAccelMSec2.averageSignal;
    Eigen::Vector3d gyroLinear = rawGyro, accelLinear = rawAccel;
    Eigen::Vector3d gyroPower = rawGyro.cwiseProduct(rawGyro);
    Eigen::Vector3d accelPower = rawAccel.cwiseProduct(rawAccel);
    for (int k = 0; k < kMaxNonLinearityOrds; k++) {
      gyroLinear += gyroNonLinearity.col(k).cwiseProduct(gyroPower);
      accelLinear += accelNonLinearity.col(k).cwiseProduct(accelPower);
      gyroPower = gyroPower.cwiseProduct(rawGyro);
      accelPower = accelPower.cwiseProduct(rawAccel);
    }

    compensatedGyroRadSec.noalias() =
        gyroScaleInv * gyroLinear - gyroGSensitivity * rawAccel - gyroBiasRadSec;

    Eigen::Vector3d tempAccel = accelLinear;
    if (!accelAxesOffsetM.isZero(0)) {
      const Eigen::Matrix3d omegaHat = Sophus::SO3d::hat(compensatedGyroRadSec);
      // the raw angular acceleration, as an approximation
      const Eigen::Matrix3d omegaMatrix =
          omegaHat * omegaHat + Sophus::SO3d::hat(uncompensatedGyroRadSec.rate);
      const Eigen::Vector3d v0 = omegaMatrix * accelAxesOffsetM.col(0);
      const Eigen::Vector3d v1 = omegaMatrix * accelAxesOffsetM.col(1);
      tempAccel[1] -= accelScaleVec[1] * accelNonorth.row(1).dot(v0);
      tempAccel[2] -= accelScaleVec[2] * accelNonorth.row(2).dot(v1);
    }
    compensatedAccelMSec2.noalias() = accelScaleInv * tempAccel - accelBiasMSec2;
  }

  /// Set the distortion matrices. accelScaleMat must be upper triangular.
  void setScaleMatrices(const Eigen::Matrix3d& gyroScaleMat, const Eigen::Matrix3d& accelScaleMat) {
    for (int i = 0; i < 3; i++) {
      gyroScaleVec(i) = gyroScaleMat.row(i).norm();
      gyroNonorth.row(i) = gyroScaleMat.row(i).normalized();

      accelScaleVec(i) = accelScaleMat.row(i).norm();
      accelNonorth.row(i) = accelScaleMat.row(i).normalized();
    }

    // make sure the accel nonorthogonality is upper triangular
    const double kEpsilon = 1e-14;
    if (std::abs(accelNonorth(1, 0)) > kEpsilon || std::abs(accelNonorth(2, 0)) > kEpsilon ||
        std::abs(accelNonorth(2, 1)) > kEpsilon) {
      throw std::runtime_error(
          "ImuMeasurementModelParameters::setScaleMatrices: accel should be upper triangular");
    }
  }

  /// These return the linear 'distortion' matrices. See documentation at the top for
  /// ImuMeasurementModelParameters.
  Eigen::Matrix3d getAccelScaleMat() const {
    return accelScaleVec.asDiagonal() * accelNonorth;
  }

  /// These return the linear 'distortion' matrices. See documentation at the top for
  /// ImuMeasurementModelParameters.
  Eigen::Matrix3d getGyroScaleMat() const {
    return gyroScaleVec.asDiagonal() * gyroNonorth;
  }
};

} // namespace imu_types
