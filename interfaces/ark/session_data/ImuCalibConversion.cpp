/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <session_data/ImuCalibConversion.h>

#include <stdexcept>

namespace visual_inertial_ba {

ImuMeasurementModelParameters fromImuCalibration(const calibration::ImuCalibration& calib) {
  ImuMeasurementModelParameters retv;
  retv.accelBiasMSec2 = calib.getAccelModel().getBias();
  retv.gyroBiasRadSec = calib.getGyroModel().getBias();
  retv.setScaleMatrices(
      calib.getGyroModel().getRectification(), calib.getAccelModel().getRectification());
  retv.dtReferenceAccelSec = calib.getTimeOffsetSecDeviceAccel();
  retv.dtReferenceGyroSec = calib.getTimeOffsetSecDeviceGyro();
  return retv;
}

calibration::ImuCalibration toImuCalibration(
    const ImuMeasurementModelParameters& calib,
    const std::string& label,
    const Sophus::SE3d& T_Device_Imu) {
  return calibration::ImuCalibration(
      label,
      calib.getAccelScaleMat(),
      calib.accelBiasMSec2,
      calib.getGyroScaleMat(),
      calib.gyroBiasRadSec,
      T_Device_Imu,
      calib.dtReferenceAccelSec,
      calib.dtReferenceGyroSec);
}

std::vector<double> extendedImuModelToVec(const ImuMeasurementModelParameters& calib) {
  std::vector<double> v;
  v.reserve(27);
  auto add = [&](const auto& m) {
    for (int c = 0; c < m.cols(); c++) {
      for (int r = 0; r < m.rows(); r++) {
        v.push_back(m(r, c));
      }
    }
  };
  add(calib.gyroGSensitivity);
  add(calib.accelAxesOffsetM);
  add(calib.gyroNonLinearity);
  add(calib.accelNonLinearity);
  return v;
}

void extendedImuModelFromVec(ImuMeasurementModelParameters& calib, const std::vector<double>& v) {
  if (v.size() != 27) {
    throw std::runtime_error("ImuExtendedModels entry must have 27 values");
  }
  size_t k = 0;
  auto get = [&](auto& m) {
    for (int c = 0; c < m.cols(); c++) {
      for (int r = 0; r < m.rows(); r++) {
        m(r, c) = v[k++];
      }
    }
  };
  get(calib.gyroGSensitivity);
  get(calib.accelAxesOffsetM);
  get(calib.gyroNonLinearity);
  get(calib.accelNonLinearity);
}

} // namespace visual_inertial_ba
