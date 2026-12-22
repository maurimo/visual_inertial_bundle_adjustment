/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <fmt/format.h>
#include <gtest/gtest.h>
#include <preintegration/CompensateJac.h>
#include <preintegration/ImuUtils.h>
#include <random>

using namespace visual_inertial_ba;
using namespace visual_inertial_ba::preintegration;

constexpr double EPS = 1e-8;

// numeric jacobian, for comparison
static void getCompensatedImuMeasurementAndNumericJac(
    const ImuMeasurementModelParameters& imuParams,
    const SignalStatistics& uncompensatedGyroRadSec,
    const SignalStatistics& uncompensatedAccelMSec2,
    Vec3& compensatedGyroRadSec,
    Vec3& compensatedAccelMSec2,
    const ImuCalibrationJacobianIndices& jacInd,
    Ref<Mat6X> jacobian,
    Ref<Mat66> measJac) {
  ASSERT_EQ(jacobian.cols(), jacInd.getErrorStateSize());

  imuParams.getCompensatedImuMeasurement(
      uncompensatedGyroRadSec,
      uncompensatedAccelMSec2,
      compensatedGyroRadSec,
      compensatedAccelMSec2);

  // calib jacobian
  const size_t eStateSize = jacInd.getErrorStateSize();
  VecX delta(eStateSize);
  for (int i = 0; i < eStateSize; i++) {
    delta.setZero();
    delta[i] = EPS;
    ImuMeasurementModelParameters imuParamsP = imuParams;
    boxPlus(imuParamsP, jacInd, delta);
    Vec3 compensatedGyroRadSecP, compensatedAccelMSec2P;
    imuParamsP.getCompensatedImuMeasurement(
        uncompensatedGyroRadSec,
        uncompensatedAccelMSec2,
        compensatedGyroRadSecP,
        compensatedAccelMSec2P);

    jacobian.col(i) << (compensatedGyroRadSecP - compensatedGyroRadSec) / EPS,
        (compensatedAccelMSec2P - compensatedAccelMSec2) / EPS;
  }

  // meas jacobian
  for (int i = 0; i < 6; i++) {
    SignalStatistics uncompensatedGyroRadSecP = uncompensatedGyroRadSec;
    SignalStatistics uncompensatedAccelMSec2P = uncompensatedAccelMSec2;
    (i < 3 ? uncompensatedGyroRadSecP : uncompensatedAccelMSec2P).averageSignal[i % 3] += EPS;

    Vec3 compensatedGyroRadSecP, compensatedAccelMSec2P;
    imuParams.getCompensatedImuMeasurement(
        uncompensatedGyroRadSecP,
        uncompensatedAccelMSec2P,
        compensatedGyroRadSecP,
        compensatedAccelMSec2P);

    measJac.col(i) << (compensatedGyroRadSecP - compensatedGyroRadSec) / EPS,
        (compensatedAccelMSec2P - compensatedAccelMSec2) / EPS;
  }
}

template <typename T>
static T randVec(std::mt19937& g) {
  T retv;
  for (int i = 0; i < retv.size(); i++) {
    retv.data()[i] = std::normal_distribution<>(0, 1)(g);
  }
  return retv;
}

static VecX randVecX(int size, std::mt19937& g) {
  VecX retv(size);
  for (int i = 0; i < retv.size(); i++) {
    retv.data()[i] = std::normal_distribution<>(0, 1)(g);
  }
  return retv;
}

TEST(TestCompensateJac, CalibJac) {
  std::mt19937 g(42);
  ImuCalibrationOptions estOpts = ImuCalibrationOptions::allExceptTimeOffsets();
  ImuCalibrationJacobianIndices jacInd(estOpts);

  MatX jacMaxDelta = MatX::Zero(6, estOpts.errorStateSize());
  Mat66 measJacMaxDelta = Mat66::Zero();

  for (int q = 0; q < 10; q++) {
    ImuMeasurementModelParameters imuParams = factoryImuParams();

    // perturbed, randomly
    if (q > 1) {
      boxPlus(imuParams, jacInd, randVecX(estOpts.errorStateSize(), g) * 0.1);
    }

    for (int i = 0; i < 40; i++) {
      SignalStatistics uncompensatedGyroRadSec{
          .averageSignal = randVec<Vec3>(g),
          .rate = randVec<Vec3>(g),
      };
      SignalStatistics uncompensatedAccelMSec2{
          .averageSignal = randVec<Vec3>(g),
          .rate = randVec<Vec3>(g),
      };

      MatX numJac(6, estOpts.errorStateSize());
      Mat66 numMeasJac;
      Vec3 compensatedGyroRadSec, compensatedAccelMSec2;
      getCompensatedImuMeasurementAndNumericJac(
          imuParams,
          uncompensatedGyroRadSec,
          uncompensatedAccelMSec2,
          compensatedGyroRadSec,
          compensatedAccelMSec2,
          jacInd,
          numJac,
          numMeasJac);

      MatX anlJac(6, estOpts.errorStateSize());
      Mat66 anlMeasJac;
      Vec3 compensatedGyroRadSec_ALT, compensatedAccelMSec2_ALT;
      getCompensatedImuMeasurementAndJac(
          imuParams,
          uncompensatedGyroRadSec,
          uncompensatedAccelMSec2,
          compensatedGyroRadSec_ALT,
          compensatedAccelMSec2_ALT,
          jacInd,
          anlJac,
          anlMeasJac);

      EXPECT_LT((compensatedGyroRadSec - compensatedGyroRadSec_ALT).norm(), 1e-5);
      EXPECT_LT((compensatedAccelMSec2 - compensatedAccelMSec2_ALT).norm(), 1e-5);

      jacMaxDelta = (numJac - anlJac).cwiseAbs().cwiseMax(jacMaxDelta);
      measJacMaxDelta = (numMeasJac - anlMeasJac).cwiseAbs().cwiseMax(measJacMaxDelta);
    }
  }

  // print individual jacobians, useful for debugging
  std::cout << "Imu Calib Jacobian Delta:\n"
            << printableImuCalibJacDelta(
                   jacMaxDelta, jacInd, {{"gyro", 0, 3}, {"accel", 3, 3}}, false, 1.5e-6);
  std::cout << "Imu Measurement Jacobian Delta:\n"
            << printableImuMeasJacDelta(
                   measJacMaxDelta, {{"gyro", 0, 3}, {"accel", 3, 3}}, false, 5e-7);

  EXPECT_NEAR(jacMaxDelta.cwiseAbs().maxCoeff(), 0, 1.5e-6);
  EXPECT_NEAR(measJacMaxDelta.cwiseAbs().maxCoeff(), 0, 5e-7);

  // std::cout << "Imu Calib Jacobian Delta:\n" << measJacMaxDelta << std::endl;
}

// extended model (branch imu_model_ext, as RustyCraft's test_jacobians_with_nonlinearity_orders):
// gyro g-sensitivity, accel axes offsets and non-linearity, alone and together, against numeric
// Jacobians (calibration and measurement)
static void checkExtended(const ImuCalibrationOptions& estOpts, const char* label) {
  std::mt19937 g(7);
  ImuCalibrationJacobianIndices jacInd(estOpts);
  const int n = estOpts.errorStateSize();
  MatX jacMaxDelta = MatX::Zero(6, n);
  Mat66 measJacMaxDelta = Mat66::Zero();
  double compMaxDelta = 0;

  for (int q = 0; q < 10; q++) {
    ImuMeasurementModelParameters imuParams = factoryImuParams();
    if (q > 0) {
      // random linear calibration, and random extended terms of realistic-to-large size
      VecX d = randVecX(n, g) * 0.05;
      boxPlus(imuParams, jacInd, d);
      imuParams.gyroGSensitivity = randVec<Mat3>(g) * 1e-3;
      imuParams.accelAxesOffsetM = randVec<Eigen::Matrix<double, 3, 2>>(g) * 1e-2;
      imuParams.gyroNonLinearity = randVec<Eigen::Matrix<double, 3, 2>>(g) * 1e-2;
      imuParams.accelNonLinearity = randVec<Eigen::Matrix<double, 3, 2>>(g) * 1e-3;
    }
    for (int i = 0; i < 40; i++) {
      SignalStatistics rawGyro{.averageSignal = randVec<Vec3>(g), .rate = randVec<Vec3>(g)};
      SignalStatistics rawAccel{.averageSignal = randVec<Vec3>(g) * 5.0, .rate = randVec<Vec3>(g)};

      MatX numJac(6, n), anlJac(6, n);
      Mat66 numMeasJac, anlMeasJac;
      Vec3 gyroN, accelN, gyroA, accelA;
      getCompensatedImuMeasurementAndNumericJac(
          imuParams, rawGyro, rawAccel, gyroN, accelN, jacInd, numJac, numMeasJac);
      getCompensatedImuMeasurementAndJac(
          imuParams, rawGyro, rawAccel, gyroA, accelA, jacInd, anlJac, anlMeasJac);

      compMaxDelta = std::max({compMaxDelta, (gyroN - gyroA).norm(), (accelN - accelA).norm()});
      jacMaxDelta = (numJac - anlJac).cwiseAbs().cwiseMax(jacMaxDelta);
      measJacMaxDelta = (numMeasJac - anlMeasJac).cwiseAbs().cwiseMax(measJacMaxDelta);
    }
  }
  std::cout << label << ": Imu Calib Jacobian Delta:\n"
            << printableImuCalibJacDelta(
                   jacMaxDelta, jacInd, {{"gyro", 0, 3}, {"accel", 3, 3}}, false, 2e-5);
  std::cout << label << ": Imu Measurement Jacobian Delta:\n"
            << printableImuMeasJacDelta(
                   measJacMaxDelta, {{"gyro", 0, 3}, {"accel", 3, 3}}, false, 2e-5);
  EXPECT_LT(compMaxDelta, 1e-10) << label;
  EXPECT_NEAR(jacMaxDelta.cwiseAbs().maxCoeff(), 0, 2e-5) << label;
  EXPECT_NEAR(measJacMaxDelta.cwiseAbs().maxCoeff(), 0, 2e-5) << label;
}

TEST(TestCompensateJac, CalibJacExtended) {
  auto base = ImuCalibrationOptions::allExceptTimeOffsets();
  {
    auto o = base;
    o.gyroGSensitivity = true;
    checkExtended(o, "g-sensitivity");
  }
  {
    auto o = base;
    o.accelAxesOffset = true;
    checkExtended(o, "axes offsets");
  }
  for (int ords = 1; ords <= 2; ords++) {
    auto o = base;
    o.gyroNonLinearityOrds = o.accelNonLinearityOrds = ords;
    checkExtended(o, ords == 1 ? "non-linearity x^2" : "non-linearity x^2 x^3");
  }
  {
    auto o = base;
    o.gyroGSensitivity = o.accelAxesOffset = true;
    o.gyroNonLinearityOrds = o.accelNonLinearityOrds = 2;
    checkExtended(o, "all extended");
  }
  {
    auto o = ImuCalibrationOptions(true);
    o.gyroGSensitivity = o.accelAxesOffset = true;
    o.gyroNonLinearityOrds = o.accelNonLinearityOrds = 2;
    ImuCalibrationJacobianIndices j(o);
    EXPECT_EQ(j.getErrorStateSize(), ImuCalibrationJacobianIndices::kMaxCalibrationStateSize);
    // boxPlus / boxMinus round trip on every state
    std::mt19937 g(3);
    ImuMeasurementModelParameters a = factoryImuParams(), b = a;
    VecX d = randVecX(o.errorStateSize(), g) * 1e-3;
    boxPlus(b, j, d);
    VecX r(o.errorStateSize());
    boxMinus(b, a, j, r);
    EXPECT_LT((r - d).cwiseAbs().maxCoeff(), 1e-9);
  }
}
