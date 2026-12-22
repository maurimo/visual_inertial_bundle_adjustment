/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <imu_types/ImuMeasurementModelParameters.h>
#include <calibration/ImuCalibration.h>
#include <vector>

namespace visual_inertial_ba {

using ImuMeasurementModelParameters = ::imu_types::ImuMeasurementModelParameters;

ImuMeasurementModelParameters fromImuCalibration(const calibration::ImuCalibration& calib);

calibration::ImuCalibration toImuCalibration(
    const ImuMeasurementModelParameters& calib,
    const std::string& label,
    const Sophus::SE3d& T_Device_Imu);

// extended IMU model terms (g-sensitivity, axes offsets, nonlinearity) as 27 values, see
// aria_io::OnlineCalibration::imuExtended
std::vector<double> extendedImuModelToVec(const ImuMeasurementModelParameters& calib);
void extendedImuModelFromVec(ImuMeasurementModelParameters& calib, const std::vector<double>& v);

} // namespace visual_inertial_ba
