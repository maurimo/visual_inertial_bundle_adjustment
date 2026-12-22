/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <preintegration/CompensateJac.h>

namespace visual_inertial_ba::preintegration {

void boxPlus(
    ImuMeasurementModelParameters& modelParams,
    const ImuCalibrationJacobianIndices& jacInd,
    Ref<const VecX> correction) {
  if (correction.size() != jacInd.getErrorStateSize()) {
    throw std::runtime_error("boxPlus: incorrect Jacobian size");
  }

  if (jacInd.gyroBiasIdx() >= 0) {
    modelParams.gyroBiasRadSec += correction.template segment<3>(jacInd.gyroBiasIdx());
  }

  if (jacInd.accelBiasIdx() >= 0) {
    modelParams.accelBiasMSec2 += correction.template segment<3>(jacInd.accelBiasIdx());
  }

  if (jacInd.gyroScaleIdx() >= 0) {
    Eigen::Vector3d invScale = modelParams.gyroScaleVec.cwiseInverse();
    invScale += correction.template segment<3>(jacInd.gyroScaleIdx());
    modelParams.gyroScaleVec = invScale.cwiseInverse();
  }

  if (jacInd.accelScaleIdx() >= 0) {
    Eigen::Vector3d invScale = modelParams.accelScaleVec.cwiseInverse();
    invScale += correction.template segment<3>(jacInd.accelScaleIdx());
    modelParams.accelScaleVec = invScale.cwiseInverse();
  }

  if (jacInd.gyroNonorthIdx() >= 0) {
    modelParams.gyroNonorth.row(0).template segment<2>(1) +=
        correction.template segment<2>(jacInd.gyroNonorthIdx());
    modelParams.gyroNonorth(1, 0) += correction(jacInd.gyroNonorthIdx() + 2);
    modelParams.gyroNonorth(1, 2) += correction(jacInd.gyroNonorthIdx() + 3);
    modelParams.gyroNonorth.row(2).template segment<2>(0) +=
        correction.template segment<2>(jacInd.gyroNonorthIdx() + 4);

    modelParams.gyroNonorth(0, 0) =
        std::sqrt(1.0 - modelParams.gyroNonorth.row(0).template segment<2>(1).squaredNorm());
    modelParams.gyroNonorth(1, 1) = std::sqrt(
        1.0 - modelParams.gyroNonorth(1, 0) * modelParams.gyroNonorth(1, 0) -
        modelParams.gyroNonorth(1, 2) * modelParams.gyroNonorth(1, 2));
    modelParams.gyroNonorth(2, 2) =
        std::sqrt(1.0 - modelParams.gyroNonorth.row(2).template segment<2>(0).squaredNorm());
  }

  if (jacInd.accelNonorthIdx() >= 0) {
    modelParams.accelNonorth.row(0).template segment<2>(1) +=
        correction.template segment<2>(jacInd.accelNonorthIdx());
    modelParams.accelNonorth(1, 2) += correction(jacInd.accelNonorthIdx() + 2);

    modelParams.accelNonorth(0, 0) =
        std::sqrt(1.0 - modelParams.accelNonorth.row(0).template segment<2>(1).squaredNorm());

    modelParams.accelNonorth(1, 1) =
        std::sqrt(1.0 - modelParams.accelNonorth(1, 2) * modelParams.accelNonorth(1, 2));
    modelParams.accelNonorth(2, 2) = 1.0;
  }

  if (jacInd.referenceImuTimeOffsetIdx() >= 0) {
    modelParams.dtReferenceGyroSec += correction(jacInd.referenceImuTimeOffsetIdx());
    modelParams.dtReferenceAccelSec += correction(jacInd.referenceImuTimeOffsetIdx());
  }

  if (jacInd.gyroAccelTimeOffsetIdx() >= 0) {
    modelParams.dtReferenceAccelSec += correction(jacInd.gyroAccelTimeOffsetIdx());
  }

  boxPlusExtended(modelParams, jacInd, correction);
}

void boxPlusExtended(
    ImuMeasurementModelParameters& modelParams,
    const ImuCalibrationJacobianIndices& jacInd,
    Ref<const VecX> correction) {
  if (jacInd.gyroGSensitivityIdx() >= 0) {
    const int gi = jacInd.gyroGSensitivityIdx();
    switch (jacInd.gyroGSensitivityMode()) {
      case ImuCalibrationOptions::kGSensDiagonal: // slots 0, 4, 8; the others inert
        for (int c = 0; c < 3; c++) {
          modelParams.gyroGSensitivity(c, c) += correction(gi + 4 * c);
        }
        break;
      case ImuCalibrationOptions::kGSensIsotropic: // G = k I, slot 0; the others inert
        modelParams.gyroGSensitivity.diagonal().array() += correction(gi);
        break;
      default:
        Eigen::Map<Eigen::Matrix<double, 9, 1>>(modelParams.gyroGSensitivity.data()) +=
            correction.template segment<9>(gi);
    }
  }
  if (jacInd.accelAxesOffsetIdx() >= 0) {
    Eigen::Map<Eigen::Matrix<double, 6, 1>>(modelParams.accelAxesOffsetM.data()) +=
        correction.template segment<6>(jacInd.accelAxesOffsetIdx());
  }
  for (int k = 0; k < jacInd.gyroNonLinearityOrds(); k++) {
    modelParams.gyroNonLinearity.col(k) +=
        correction.template segment<3>(jacInd.gyroNonLinearityIdx() + 3 * k);
  }
  for (int k = 0; k < jacInd.accelNonLinearityOrds(); k++) {
    modelParams.accelNonLinearity.col(k) +=
        correction.template segment<3>(jacInd.accelNonLinearityIdx() + 3 * k);
  }
}

// compute the residual to another state (aka boxMinus)
void boxMinus(
    const ImuMeasurementModelParameters& modelParams,
    const ImuMeasurementModelParameters& refModelParams,
    const ImuCalibrationJacobianIndices& jacInd,
    Ref<VecX> res) {
  if (res.size() != jacInd.getErrorStateSize()) {
    throw std::runtime_error("boxMinus: incorrect Jacobian size");
  }

  if (jacInd.gyroBiasIdx() >= 0) {
    res.template segment<3>(jacInd.gyroBiasIdx()) =
        modelParams.gyroBiasRadSec - refModelParams.gyroBiasRadSec;
  }

  if (jacInd.accelBiasIdx() >= 0) {
    res.template segment<3>(jacInd.accelBiasIdx()) =
        modelParams.accelBiasMSec2 - refModelParams.accelBiasMSec2;
  }

  if (jacInd.gyroScaleIdx() >= 0) {
    res.template segment<3>(jacInd.gyroScaleIdx()) =
        modelParams.gyroScaleVec.cwiseInverse() - refModelParams.gyroScaleVec.cwiseInverse();
  }

  if (jacInd.accelScaleIdx() >= 0) {
    res.template segment<3>(jacInd.accelScaleIdx()) =
        modelParams.accelScaleVec.cwiseInverse() - refModelParams.accelScaleVec.cwiseInverse();
  }

  if (jacInd.gyroNonorthIdx() >= 0) {
    res.template segment<2>(jacInd.gyroNonorthIdx()) =
        modelParams.gyroNonorth.row(0).template segment<2>(1) -
        refModelParams.gyroNonorth.row(0).template segment<2>(1);

    res(jacInd.gyroNonorthIdx() + 2) =
        modelParams.gyroNonorth(1, 0) - refModelParams.gyroNonorth(1, 0);
    res(jacInd.gyroNonorthIdx() + 3) =
        modelParams.gyroNonorth(1, 2) - refModelParams.gyroNonorth(1, 2);

    res.template segment<2>(jacInd.gyroNonorthIdx() + 4) =
        modelParams.gyroNonorth.row(2).template segment<2>(0) -
        refModelParams.gyroNonorth.row(2).template segment<2>(0);
  }

  if (jacInd.accelNonorthIdx() >= 0) {
    res.template segment<2>(jacInd.accelNonorthIdx()) =
        modelParams.accelNonorth.row(0).template segment<2>(1) -
        refModelParams.accelNonorth.row(0).template segment<2>(1);

    res(jacInd.accelNonorthIdx() + 2) =
        modelParams.accelNonorth(1, 2) - refModelParams.accelNonorth(1, 2);
  }

  if (jacInd.referenceImuTimeOffsetIdx() >= 0) {
    res(jacInd.referenceImuTimeOffsetIdx()) =
        modelParams.dtReferenceGyroSec - refModelParams.dtReferenceGyroSec;
  }

  if (jacInd.gyroAccelTimeOffsetIdx() >= 0) {
    res(jacInd.gyroAccelTimeOffsetIdx()) =
        (modelParams.dtReferenceAccelSec - modelParams.dtReferenceGyroSec) -
        (refModelParams.dtReferenceAccelSec - refModelParams.dtReferenceGyroSec);
  }

  boxMinusExtended(modelParams, refModelParams, jacInd, res);
}

void boxMinusExtended(
    const ImuMeasurementModelParameters& modelParams,
    const ImuMeasurementModelParameters& refModelParams,
    const ImuCalibrationJacobianIndices& jacInd,
    Ref<VecX> res) {
  if (jacInd.gyroGSensitivityIdx() >= 0) {
    const Mat3 d = modelParams.gyroGSensitivity - refModelParams.gyroGSensitivity;
    const int gi = jacInd.gyroGSensitivityIdx();
    switch (jacInd.gyroGSensitivityMode()) {
      case ImuCalibrationOptions::kGSensDiagonal: // projection on the diagonal
        res.template segment<9>(gi).setZero();
        for (int c = 0; c < 3; c++) {
          res(gi + 4 * c) = d(c, c);
        }
        break;
      case ImuCalibrationOptions::kGSensIsotropic: // projection on k I
        res.template segment<9>(gi).setZero();
        res(gi) = d.trace() / 3.0;
        break;
      default:
        res.template segment<9>(gi) = Eigen::Map<const Eigen::Matrix<double, 9, 1>>(d.data());
    }
  }
  if (jacInd.accelAxesOffsetIdx() >= 0) {
    const Eigen::Matrix<double, 3, 2> d = modelParams.accelAxesOffsetM - refModelParams.accelAxesOffsetM;
    res.template segment<6>(jacInd.accelAxesOffsetIdx()) =
        Eigen::Map<const Eigen::Matrix<double, 6, 1>>(d.data());
  }
  for (int k = 0; k < jacInd.gyroNonLinearityOrds(); k++) {
    res.template segment<3>(jacInd.gyroNonLinearityIdx() + 3 * k) =
        modelParams.gyroNonLinearity.col(k) - refModelParams.gyroNonLinearity.col(k);
  }
  for (int k = 0; k < jacInd.accelNonLinearityOrds(); k++) {
    res.template segment<3>(jacInd.accelNonLinearityIdx() + 3 * k) =
        modelParams.accelNonLinearity.col(k) - refModelParams.accelNonLinearity.col(k);
  }
}

void projectGyroGSensitivity(
    ImuMeasurementModelParameters& modelParams,
    const ImuCalibrationJacobianIndices& jacInd) {
  if (jacInd.gyroGSensitivityIdx() < 0) {
    return;
  }
  Mat3& G = modelParams.gyroGSensitivity;
  if (jacInd.gyroGSensitivityMode() == ImuCalibrationOptions::kGSensDiagonal) {
    G = Mat3(G.diagonal().asDiagonal());
  } else if (jacInd.gyroGSensitivityMode() == ImuCalibrationOptions::kGSensIsotropic) {
    G = Mat3::Identity() * (G.trace() / 3.0);
  }
}

void getCompensatedImuMeasurementAndJac(
    const ImuMeasurementModelParameters& p,
    const SignalStatistics& uncompensatedGyroRadSec,
    const SignalStatistics& uncompensatedAccelMSec2,
    Vec3& compensatedGyroRadSec,
    Vec3& compensatedAccelMSec2,
    const ImuCalibrationJacobianIndices& jacInd,
    Ref<Mat6X> calibJac,
    Ref<Mat66> measJac) {
  // (the extended model is a port of RustyCraft's get_compensated_imu_measurement_and_jac,
  // src/preintegration/compensate_jac.rs, without the g2-sensitivity)
  if (calibJac.cols() != jacInd.getErrorStateSize()) {
    throw std::runtime_error("getCompensatedImuMeasurementAndJac: incorrect Jacobian size");
  }
  calibJac.setZero();
  constexpr int kOrds = ImuMeasurementModelParameters::kMaxNonLinearityOrds;

  const Vec3 accelScaleInvVec = p.accelScaleVec.cwiseInverse();
  const Mat3 accelNonOrthInv = p.accelNonorth.inverse();
  const Mat3 accelScaleMat = accelNonOrthInv * accelScaleInvVec.asDiagonal();
  const Vec3 gyroScaleInvVec = p.gyroScaleVec.cwiseInverse();
  const Mat3 gyroNonOrthInv = p.gyroNonorth.inverse();
  const Mat3 gyroScaleMat = gyroNonOrthInv * gyroScaleInvVec.asDiagonal();

  const Vec3& rawGyro = uncompensatedGyroRadSec.averageSignal;
  const Vec3& rawAccel = uncompensatedAccelMSec2.averageSignal;

  // 1., 2. non-linearity: linear = raw + sum_k c_k .* raw^(k+2) (all orders compensated, Jacobian
  // for the estimated ones)
  Vec3 gyroLinear = rawGyro, dGyroLinear_dRawDiag = Vec3::Ones();
  Vec3 accelLinear = rawAccel, dAccelLinear_dRawDiag = Vec3::Ones();
  {
    Vec3 gyroPowers[kOrds], accelPowers[kOrds];
    gyroPowers[0] = rawGyro.cwiseProduct(rawGyro);
    accelPowers[0] = rawAccel.cwiseProduct(rawAccel);
    for (int k = 1; k < kOrds; k++) {
      gyroPowers[k] = gyroPowers[k - 1].cwiseProduct(rawGyro);
      accelPowers[k] = accelPowers[k - 1].cwiseProduct(rawAccel);
    }
    for (int k = 0; k < kOrds; k++) {
      gyroLinear += p.gyroNonLinearity.col(k).cwiseProduct(gyroPowers[k]);
      accelLinear += p.accelNonLinearity.col(k).cwiseProduct(accelPowers[k]);
      const Vec3& gyroPowKm1 = k == 0 ? rawGyro : gyroPowers[k - 1];
      const Vec3& accelPowKm1 = k == 0 ? rawAccel : accelPowers[k - 1];
      dGyroLinear_dRawDiag += (k + 2) * p.gyroNonLinearity.col(k).cwiseProduct(gyroPowKm1);
      dAccelLinear_dRawDiag += (k + 2) * p.accelNonLinearity.col(k).cwiseProduct(accelPowKm1);
    }
    for (int k = 0; k < jacInd.gyroNonLinearityOrds(); k++) {
      calibJac.block<3, 3>(0, jacInd.gyroNonLinearityIdx() + 3 * k).noalias() =
          gyroScaleMat * gyroPowers[k].asDiagonal();
    }
    for (int k = 0; k < jacInd.accelNonLinearityOrds(); k++) {
      // (completed below, after the axes offsets, which do not depend on it)
      calibJac.block<3, 3>(3, jacInd.accelNonLinearityIdx() + 3 * k).noalias() =
          accelScaleMat * accelPowers[k].asDiagonal();
    }
  }

  // 3. gyro scale / non-orthogonality
  if (jacInd.gyroScaleIdx() >= 0) {
    calibJac.block<3, 3>(0, jacInd.gyroScaleIdx()).noalias() =
        gyroNonOrthInv * gyroLinear.asDiagonal();
  }

  /*
    N(p) * Ninv(p) * g = g
    DN(p) * Ninv * g + N * DNinv(p) * g = 0
    DNinv(p) * g = -NInv * DN(p) * Ninv * g
  */
  const Vec3 scaledGyro = gyroScaleMat * gyroLinear;
  if (jacInd.gyroNonorthIdx() >= 0) {
    static constexpr int kRows[] = {0, 0, 1, 1, 2, 2};
    static constexpr int kCols[] = {1, 2, 0, 2, 0, 1};

    for (int i = 0; i < 6; i++) {
      const int r = kRows[i], c = kCols[i];

      const double dNrr_dpI = -p.gyroNonorth(r, c) / p.gyroNonorth(r, r);
      calibJac.block<3, 1>(0, jacInd.gyroNonorthIdx() + i).noalias() =
          -gyroNonOrthInv.col(r) * (scaledGyro[r] * dNrr_dpI + scaledGyro[c]);
    }
  }
  const Mat3 dGyro_dRawGyro = gyroScaleMat * dGyroLinear_dRawDiag.asDiagonal();

  // 4., 5. bias and g-sensitivity
  compensatedGyroRadSec.noalias() = scaledGyro - p.gyroGSensitivity * rawAccel - p.gyroBiasRadSec;
  const Mat3 dGyro_dRawAccel = -p.gyroGSensitivity;

  measJac.block<3, 3>(0, 0) = dGyro_dRawGyro;
  measJac.block<3, 3>(0, 3) = dGyro_dRawAccel;

  // 6.
  if (jacInd.gyroGSensitivityIdx() >= 0) {
    const int gi = jacInd.gyroGSensitivityIdx();
    switch (jacInd.gyroGSensitivityMode()) {
      case ImuCalibrationOptions::kGSensDiagonal: // G(c, c) at slot 4 c; the other columns stay 0
        for (int c = 0; c < 3; c++) {
          calibJac(c, gi + 4 * c) = -rawAccel[c];
        }
        break;
      case ImuCalibrationOptions::kGSensIsotropic: // d(-k a)/dk; the other columns stay 0
        calibJac.block<3, 1>(0, gi) = -rawAccel;
        break;
      default:
        for (int c = 0; c < 3; c++) { // column-major: entry (r, c) at 3 c + r
          calibJac.block<3, 3>(0, gi + 3 * c).diagonal().setConstant(-rawAccel[c]);
        }
    }
  }
  if (jacInd.gyroBiasIdx() >= 0) {
    calibJac.block<3, 3>(0, jacInd.gyroBiasIdx()).noalias() = -Mat3::Identity();
  }

  // 7. accel scale (the axes offset tweak added to tempAccel is accelScale-neutral)
  if (jacInd.accelScaleIdx() >= 0) {
    calibJac.block<3, 3>(3, jacInd.accelScaleIdx()).noalias() =
        accelNonOrthInv * accelLinear.asDiagonal();
  }

  // 8. axes offsets
  Vec3 tempAccel = accelLinear;
  // tweak to scaledAccel to compute accelNonOrth's calibJac
  Vec3 scaledAccelAdd_dNonOrth2 = Vec3::Zero();
  const Mat3 dScaledAccel_dRawAccel = accelScaleMat * dAccelLinear_dRawDiag.asDiagonal();

  if (!p.accelAxesOffsetM.isZero(0) || jacInd.accelAxesOffsetIdx() >= 0) {
    const Mat3 omegaHat = SO3::hat(compensatedGyroRadSec);
    // the raw angular acceleration, as an approximation
    const Mat3 omegaMatrix = omegaHat * omegaHat + SO3::hat(uncompensatedGyroRadSec.rate);
    const Vec3 off0 = p.accelAxesOffsetM.col(0), off1 = p.accelAxesOffsetM.col(1);
    const Vec3 v0 = omegaMatrix * off0, v1 = omegaMatrix * off1;
    tempAccel[1] -= p.accelScaleVec[1] * p.accelNonorth.row(1).dot(v0);
    tempAccel[2] -= p.accelScaleVec[2] * p.accelNonorth.row(2).dot(v1);

    if (jacInd.accelNonorthIdx() >= 0) {
      scaledAccelAdd_dNonOrth2 = v0;
    }
    if (jacInd.accelAxesOffsetIdx() >= 0) {
      calibJac.block<3, 3>(3, jacInd.accelAxesOffsetIdx()).noalias() =
          -accelNonOrthInv.col(1) * (p.accelNonorth.row(1) * omegaMatrix);
      calibJac.block<3, 3>(3, jacInd.accelAxesOffsetIdx() + 3).noalias() =
          -accelNonOrthInv.col(2) * (p.accelNonorth.row(2) * omegaMatrix);
    }

    // d(v)/d(compensated gyro): d(W W o)/dW = hat(-W o) + W hat(-o)
    const Mat3 dV0_dGyro = SO3::hat(-omegaHat * off0) + omegaHat * SO3::hat(-off0);
    const Mat3 dV1_dGyro = SO3::hat(-omegaHat * off1) + omegaHat * SO3::hat(-off1);
    Mat3 dTempAccel_dGyro = Mat3::Zero();
    dTempAccel_dGyro.row(1) = -p.accelNonorth.row(1) * dV0_dGyro;
    dTempAccel_dGyro.row(2) = -p.accelNonorth.row(2) * dV1_dGyro;
    // (the scale cancels: accelScaleMat * diag(accelScaleVec) = accelNonOrthInv)
    const Mat3 dAccel_dGyro = accelNonOrthInv * dTempAccel_dGyro;

    // the compensated gyro depends on gyro calibration states: chain them into the accel rows
    auto chain = [&](int idx, int n) {
      if (idx >= 0) {
        calibJac.block(3, idx, 3, n) = dAccel_dGyro * calibJac.block(0, idx, 3, n);
      }
    };
    chain(jacInd.gyroBiasIdx(), 3);
    chain(jacInd.gyroScaleIdx(), 3);
    chain(jacInd.gyroNonorthIdx(), 6);
    chain(jacInd.gyroGSensitivityIdx(), 9);
    chain(jacInd.gyroNonLinearityIdx(), 3 * jacInd.gyroNonLinearityOrds());

    measJac.block<3, 3>(3, 0) = dAccel_dGyro * dGyro_dRawGyro;
    measJac.block<3, 3>(3, 3) = dScaledAccel_dRawAccel + dAccel_dGyro * dGyro_dRawAccel;
  } else {
    measJac.block<3, 3>(3, 0).setZero();
    measJac.block<3, 3>(3, 3) = dScaledAccel_dRawAccel;
  }

  // 9. accel non-orthogonality
  const Vec3 scaledAccel = accelScaleMat * tempAccel;

  if (jacInd.accelNonorthIdx() >= 0) {
    static constexpr int kRows[] = {0, 0, 1};
    static constexpr int kCols[] = {1, 2, 2};

    for (int i = 0; i < 3; i++) {
      const int r = kRows[i], c = kCols[i];

      Vec3 s = scaledAccel;
      if (i == 2) {
        s += scaledAccelAdd_dNonOrth2;
      }
      const double dNrr_dpI = -p.accelNonorth(r, c) / p.accelNonorth(r, r);
      calibJac.block<3, 1>(3, jacInd.accelNonorthIdx() + i).noalias() =
          -accelNonOrthInv.col(r) * (s[r] * dNrr_dpI + s[c]);
    }
  }

  // 10.
  compensatedAccelMSec2.noalias() = scaledAccel - p.accelBiasMSec2;

  if (jacInd.accelBiasIdx() >= 0) {
    calibJac.block<3, 3>(3, jacInd.accelBiasIdx()).noalias() = -Mat3::Identity();
  }
}

} // namespace visual_inertial_ba::preintegration
