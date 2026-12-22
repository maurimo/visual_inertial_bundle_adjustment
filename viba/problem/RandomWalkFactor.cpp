/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <viba/common/Enumerate.h>
#include <viba/problem/SingleSessionProblem.h>

#define DEFAULT_LOG_CHANNEL "ViBa::RandomWalkFactors"
#include <logging/Log.h>

namespace visual_inertial_ba {

void SingleSessionProblem::imuThermal_init(
    int numImus,
    const Vec<kImuThermalDim>& priorSqrtH0,
    const Vec<kImuThermalDim>& mask,
    const Vec<kImuThermalDim>* priorSqrtHOther) {
  XR_CHECK(imuThermalCoeffs_.empty());
  XR_CHECK_GE(numImus, 1);
  imuThermalMask_ = mask;
  imuThermalCoeffs_.reserve(numImus);
  using MatT = Mat<kImuThermalDim, kImuThermalDim>;
  for (int k = 0; k < numImus; k++) {
    Vec<kImuThermalDim> start = Vec<kImuThermalDim>::Zero();
    if (gPassCarry.on && int(gPassCarry.imuThermal.size()) == numImus) {
      start = gPassCarry.imuThermal[k];
    } else if (k == 0 && int(gInitStart.imuThermal.size()) == kImuThermalDim) {
      for (int j = 0; j < kImuThermalDim; j++) {
        start[j] = gInitStart.imuThermal[j];
      }
    }
    imuThermalCoeffs_.emplace_back(start);
    const Vec<kImuThermalDim> priorSqrtH = (k > 0 && priorSqrtHOther) ? *priorSqrtHOther : priorSqrtH0;
    opt_.addFactor(
        [priorSqrtH](const Vec<kImuThermalDim>& c, Ref<MatT>&& cJacobian) -> Vec<kImuThermalDim> {
          if (!isNull(cJacobian)) {
            cJacobian = priorSqrtH.asDiagonal();
          }
          return c.cwiseProduct(priorSqrtH);
        },
        imuThermalCoeffs_[k]);
  }
}

// the map of the thermal coefficients into the IMU calibration tangent: (tangent index, coefficient
// index) for the linear terms; the quadratic ones are at coefficient index + 12
static std::vector<std::pair<int, int>> imuThermalTangentMap(const ImuCalibParam& c) {
  std::vector<std::pair<int, int>> m;
  const auto& j = *c.jacInd;
  const int idx[4] = {j.gyroBiasIdx(), j.accelBiasIdx(), j.gyroScaleIdx(), j.accelScaleIdx()};
  for (int g = 0; g < 4; g++) {
    if (idx[g] >= 0) {
      for (int k = 0; k < 3; k++) {
        m.emplace_back(idx[g] + k, 3 * g + k);
      }
    }
  }
  return m;
}

void SingleSessionProblem::addImuCalibRWFactor(
    int64_t calibPrevIndex,
    int64_t calibNextIndex,
    const VecX& diagSqrtH,
    double dT,
    double dT2) {
  auto& calibPrevVar = imuCalib_at(calibPrevIndex).var;
  const int tgDim = calibPrevVar.value.estOpts->errorStateSize();
  XR_CHECK_EQ(diagSqrtH.size(), tgDim);
  if (imuThermalOn()) {
    const int imuIndex = imuCalib_at(calibPrevIndex).sensorIndex;
    XR_CHECK_EQ(imuIndex, imuCalib_at(calibNextIndex).sensorIndex);
    const auto tmap = imuThermalTangentMap(calibPrevVar.value);
    const Vec<kImuThermalDim> mask = imuThermalMask_;
    using MatT = Mat<kImuCalibTangentMaxDim, kImuThermalDim>;
    const auto [thStore, thIndex] = opt_.addFactor(
        [tgDim, diagSqrtH, tmap, dT, dT2, mask](
            const ImuCalibParam& calibPrev,
            const ImuCalibParam& calibNext,
            const Vec<kImuThermalDim>& coeffs,
            Ref<Mat<kImuCalibTangentMaxDim, Eigen::Dynamic>>&& calibPrevJacobian,
            Ref<Mat<kImuCalibTangentMaxDim, Eigen::Dynamic>>&& calibNextJacobian,
            Ref<MatT>&& coeffsJacobian) -> Vec<kImuCalibTangentMaxDim> {
          if (!isNull(calibPrevJacobian)) {
            calibPrevJacobian.setZero();
            calibPrevJacobian.diagonal() = -diagSqrtH;
          }
          if (!isNull(calibNextJacobian)) {
            calibNextJacobian.setZero();
            calibNextJacobian.diagonal() = diagSqrtH;
          }
          if (!isNull(coeffsJacobian)) {
            coeffsJacobian.setZero();
            for (const auto& [t, c] : tmap) {
              coeffsJacobian(t, c) = -dT * diagSqrtH[t] * mask[c];
              coeffsJacobian(t, c + 12) = -dT2 * diagSqrtH[t] * mask[c + 12];
            }
          }
          Map<VecX> deltaCalib((double*)alloca(sizeof(double) * tgDim), tgDim);
          calibNext.boxMinus(calibPrev.modelParams, deltaCalib);
          for (const auto& [t, c] : tmap) {
            deltaCalib[t] -= dT * coeffs[c] * mask[c] + dT2 * coeffs[c + 12] * mask[c + 12];
          }
          Vec<kImuCalibTangentMaxDim> ret = Vec<kImuCalibTangentMaxDim>::Zero();
          ret.head(tgDim).noalias() = deltaCalib.cwiseProduct(diagSqrtH);
          return ret;
        },
        calibPrevVar,
        imuCalib_at(calibNextIndex).var,
        imuThermalCoeffs_.at(imuIndex));
    imuRwFactorRefs_.emplace_back(thStore, thIndex, imuIndex);
    return;
  }
  const auto [factorStorePtr, factorIndex] = opt_.addFactor(
      [tgDim, diagSqrtH](
          const ImuCalibParam& calibPrev,
          const ImuCalibParam& calibNext,
          Ref<Mat<kImuCalibTangentMaxDim, Eigen::Dynamic>>&& calibPrevJacobian,
          Ref<Mat<kImuCalibTangentMaxDim, Eigen::Dynamic>>&& calibNextJacobian)
          -> Vec<kImuCalibTangentMaxDim> {
        if (!isNull(calibPrevJacobian)) {
          XR_CHECK_EQ(calibPrevJacobian.cols(), tgDim);
          calibPrevJacobian.setZero();
          calibPrevJacobian.diagonal() = -diagSqrtH;
        }
        if (!isNull(calibNextJacobian)) {
          XR_CHECK_EQ(calibNextJacobian.cols(), tgDim);
          calibNextJacobian.setZero();
          calibNextJacobian.diagonal() = diagSqrtH;
        }

        Map<VecX> deltaCalib((double*)alloca(sizeof(double) * tgDim), tgDim);
        calibNext.boxMinus(calibPrev.modelParams, deltaCalib);
        Vec<kImuCalibTangentMaxDim> ret = Vec<kImuCalibTangentMaxDim>::Zero();
        ret.head(tgDim).noalias() = deltaCalib.cwiseProduct(diagSqrtH);
        return ret;
      },
      calibPrevVar,
      imuCalib_at(calibNextIndex).var);
  imuRwFactorRefs_.emplace_back(factorStorePtr, factorIndex, imuCalib_at(calibPrevIndex).sensorIndex);

  if (verbosity_ == Verbose) {
    XR_LOGI(
        "RW/ImuBias[{}..{}], RES: {}",
        calibPrevIndex,
        calibNextIndex,
        factorStorePtr->rawError(factorIndex));
  }
}

void SingleSessionProblem::addCamIntrRWFactor(
    int64_t calibPrevIndex,
    int64_t calibNextIndex,
    const VecX& diagSqrtH) {
  auto& prevCamModel = cameraModel_at(calibPrevIndex).var;
  auto& nextCamModel = cameraModel_at(calibNextIndex).var;
  XR_CHECK_EQ(prevCamModel.getTangentDim(), nextCamModel.getTangentDim());
  XR_CHECK_EQ(diagSqrtH.size(), prevCamModel.getTangentDim());

  const auto [factorStorePtr, factorIndex] = opt_.addFactor(
      [diagSqrtH](
          const CameraModelParam& calibPrev,
          const CameraModelParam& calibNext,
          Ref<Mat<kMaxCamParams, Eigen::Dynamic>>&& calibPrevJacobian,
          Ref<Mat<kMaxCamParams, Eigen::Dynamic>>&& calibNextJacobian) -> Vec<kMaxCamParams> {
        const int nParams = diagSqrtH.size();
        if (!isNull(calibPrevJacobian)) {
          calibPrevJacobian.setZero();
          calibPrevJacobian.topLeftCorner(nParams, nParams).diagonal() = -diagSqrtH;
        }
        if (!isNull(calibNextJacobian)) {
          calibNextJacobian.setZero();
          calibNextJacobian.topLeftCorner(nParams, nParams).diagonal() = diagSqrtH;
        }

        Vec<kMaxCamParams> params, retv = Vec<kMaxCamParams>::Zero();
        ::small_thing::VarSpec<CameraModelParam>::boxMinus(
            calibNext, calibPrev, params.head(nParams));
        retv.head(nParams) = params.head(nParams).cwiseProduct(diagSqrtH);
        return retv;
      },
      prevCamModel,
      nextCamModel);

  if (verbosity_ == Verbose) {
    XR_LOGI(
        "RW/CamIntr[{}..{}], RES: {}",
        calibPrevIndex,
        calibNextIndex,
        factorStorePtr->rawError(factorIndex));
  }
}

std::vector<double> gCamFocalTempCarry;

static std::vector<double> costPerImu(
    const std::vector<std::tuple<small_thing::FactorStoreBase*, int64_t, int>>& refs,
    int numImus) {
  std::vector<double> c(numImus, 0.0);
  for (const auto& [store, index, imu] : refs) {
    if (imu >= 0 && imu < numImus) {
      c[imu] += store->singleCost(index).value();
    }
  }
  return c;
}

std::vector<double> SingleSessionProblem::imuWalkCostPerImu(int numImus) const {
  return costPerImu(imuRwFactorRefs_, numImus);
}

std::vector<double> SingleSessionProblem::omegaPriorCostPerImu(int numImus) const {
  return costPerImu(omegaPriorFactorRefs_, numImus);
}

void SingleSessionProblem::camFocalTemp_init(int numCameras, double priorStd) {
  XR_CHECK(camFocalTemp_.empty(), "camFocalTemp_init called twice");
  XR_CHECK_GT(priorStd, 0.0);
  const double sqrtH = 1.0 / priorStd;
  camFocalTemp_.reserve(numCameras);
  for (int c = 0; c < numCameras; c++) {
    const double start = int(gCamFocalTempCarry.size()) == numCameras ? gCamFocalTempCarry[c] : 0.0;
    camFocalTemp_.emplace_back(Vec<1>(start));
    opt_.addFactor(
        [sqrtH](const Vec<1>& k, Ref<Mat<1, 1>>&& kJacobian) -> Vec<1> {
          if (!isNull(kJacobian)) {
            kJacobian(0, 0) = sqrtH;
          }
          return sqrtH * k;
        },
        camFocalTemp_[c]);
  }
}

void SingleSessionProblem::addCamIntrRWFactorThermal(
    int64_t calibPrevIndex,
    int64_t calibNextIndex,
    const VecX& diagSqrtH,
    double dT) {
  auto& prevCamModel = cameraModel_at(calibPrevIndex).var;
  auto& nextCamModel = cameraModel_at(calibNextIndex).var;
  const int camIndex = cameraModel_at(calibPrevIndex).sensorIndex;
  XR_CHECK_EQ(camIndex, cameraModel_at(calibNextIndex).sensorIndex);
  XR_CHECK_EQ(prevCamModel.getTangentDim(), nextCamModel.getTangentDim());
  XR_CHECK_EQ(diagSqrtH.size(), prevCamModel.getTangentDim());
  opt_.addFactor(
      [diagSqrtH, dT](
          const CameraModelParam& calibPrev,
          const CameraModelParam& calibNext,
          const Vec<1>& k,
          Ref<Mat<kMaxCamParams, Eigen::Dynamic>>&& calibPrevJacobian,
          Ref<Mat<kMaxCamParams, Eigen::Dynamic>>&& calibNextJacobian,
          Ref<Mat<kMaxCamParams, 1>>&& kJacobian) -> Vec<kMaxCamParams> {
        const int nParams = diagSqrtH.size();
        if (!isNull(calibPrevJacobian)) {
          calibPrevJacobian.setZero();
          calibPrevJacobian.topLeftCorner(nParams, nParams).diagonal() = -diagSqrtH;
        }
        if (!isNull(calibNextJacobian)) {
          calibNextJacobian.setZero();
          calibNextJacobian.topLeftCorner(nParams, nParams).diagonal() = diagSqrtH;
        }
        if (!isNull(kJacobian)) {
          kJacobian.setZero();
          kJacobian(0, 0) = -dT * diagSqrtH[0];
        }
        Vec<kMaxCamParams> params, retv = Vec<kMaxCamParams>::Zero();
        ::small_thing::VarSpec<CameraModelParam>::boxMinus(calibNext, calibPrev, params.head(nParams));
        params[0] -= k[0] * dT;
        retv.head(nParams) = params.head(nParams).cwiseProduct(diagSqrtH);
        return retv;
      },
      prevCamModel,
      nextCamModel,
      camFocalTemp_.at(camIndex));
}

// (the intrinsics tangent is additive, VarSpec<CameraModelParam>: tangent index 0 is the focal
// length, d residual / d step_0 = +-sqrtH)
void SingleSessionProblem::addCamFocalCoupleRWFactor(
    int64_t prevIndexA,
    int64_t nextIndexA,
    int64_t prevIndexB,
    int64_t nextIndexB,
    double sqrtH) {
  using J = Ref<Mat1X>;
  opt_.addFactor(
      [sqrtH](
          const CameraModelParam& prevA,
          const CameraModelParam& nextA,
          const CameraModelParam& prevB,
          const CameraModelParam& nextB,
          J&& prevAJacobian,
          J&& nextAJacobian,
          J&& prevBJacobian,
          J&& nextBJacobian) -> Vec<1> {
        const auto set = [](J& jac, double v) {
          if (!isNull(jac)) {
            jac.setZero();
            jac(0, 0) = v;
          }
        };
        set(prevAJacobian, -sqrtH);
        set(nextAJacobian, sqrtH);
        set(prevBJacobian, sqrtH);
        set(nextBJacobian, -sqrtH);
        const double dA = nextA.model.projectionParams()[0] - prevA.model.projectionParams()[0];
        const double dB = nextB.model.projectionParams()[0] - prevB.model.projectionParams()[0];
        return Vec<1>(sqrtH * (dA - dB));
      },
      cameraModel_at(prevIndexA).var,
      cameraModel_at(nextIndexA).var,
      cameraModel_at(prevIndexB).var,
      cameraModel_at(nextIndexB).var);
}

void SingleSessionProblem::addImuExtrRWFactor(
    int64_t calibPrevIndex,
    int64_t calibNextIndex,
    const Vec6& diagSqrtH) {
  const auto [factorStorePtr, factorIndex] = opt_.addFactor(
      [diagSqrtH](
          const SE3& extrPrev,
          const SE3& extrNext,
          Ref<Mat66>&& extrPrevJacobian,
          Ref<Mat66>&& extrNextJacobian) -> Vec6 {
        const SE3 errorAtImu = extrNext * extrPrev.inverse();
        const Vec6 logErrorAtCam = errorAtImu.log();
        const Mat66 dLogError_dLeftPoseError = SE3::leftJacobianInverse(logErrorAtCam);
        if (!isNull(extrPrevJacobian)) {
          extrPrevJacobian =
              -(diagSqrtH.asDiagonal() * dLogError_dLeftPoseError * errorAtImu.Adj());
        }
        if (!isNull(extrNextJacobian)) {
          extrNextJacobian = diagSqrtH.asDiagonal() * dLogError_dLeftPoseError;
        }
        return logErrorAtCam.cwiseProduct(diagSqrtH);
      },
      T_Imu_BodyImu_at(calibPrevIndex).var,
      T_Imu_BodyImu_at(calibNextIndex).var);

  if (verbosity_ == Verbose) {
    XR_LOGI(
        "RW/ImuExtr[{}..{}], RES: {}",
        calibPrevIndex,
        calibNextIndex,
        factorStorePtr->rawError(factorIndex));
  }
}

void SingleSessionProblem::addCamExtrRWFactorFull(int64_t calibPrevIndex, int64_t calibNextIndex, const Mat66& sqrtH) {
  opt_.addFactor(
      [sqrtH](const SE3& extrPrev, const SE3& extrNext, Ref<Mat66>&& extrPrevJacobian, Ref<Mat66>&& extrNextJacobian)
          -> Vec6 {
        const SE3 errorAtCam = extrNext * extrPrev.inverse();
        const Vec6 logErrorAtCam = errorAtCam.log();
        const Mat66 dLogError_dLeftPoseError = SE3::leftJacobianInverse(logErrorAtCam);
        if (!isNull(extrPrevJacobian)) {
          extrPrevJacobian = -(sqrtH * dLogError_dLeftPoseError * errorAtCam.Adj());
        }
        if (!isNull(extrNextJacobian)) {
          extrNextJacobian = sqrtH * dLogError_dLeftPoseError;
        }
        return sqrtH * logErrorAtCam;
      },
      T_Cam_BodyImu_at(calibPrevIndex).var,
      T_Cam_BodyImu_at(calibNextIndex).var);
}

void SingleSessionProblem::addCamExtrRWFactor(
    int64_t calibPrevIndex,
    int64_t calibNextIndex,
    const Vec6& diagSqrtH) {
  const auto [factorStorePtr, factorIndex] = opt_.addFactor(
      [diagSqrtH](
          const SE3& extrPrev,
          const SE3& extrNext,
          Ref<Mat66>&& extrPrevJacobian,
          Ref<Mat66>&& extrNextJacobian) -> Vec6 {
        const SE3 errorAtCam = extrNext * extrPrev.inverse();
        const Vec6 logErrorAtCam = errorAtCam.log();
        const Mat66 dLogError_dLeftPoseError = SE3::leftJacobianInverse(logErrorAtCam);
        if (!isNull(extrPrevJacobian)) {
          extrPrevJacobian =
              -(diagSqrtH.asDiagonal() * dLogError_dLeftPoseError * errorAtCam.Adj());
        }
        if (!isNull(extrNextJacobian)) {
          extrNextJacobian = diagSqrtH.asDiagonal() * dLogError_dLeftPoseError;
        }
        return logErrorAtCam.cwiseProduct(diagSqrtH);
      },
      T_Cam_BodyImu_at(calibPrevIndex).var,
      T_Cam_BodyImu_at(calibNextIndex).var);

  if (verbosity_ == Verbose) {
    XR_LOGI(
        "RW/CamExtr[{}..{}], RES: {}",
        calibPrevIndex,
        calibNextIndex,
        factorStorePtr->rawError(factorIndex));
  }
}

} // namespace visual_inertial_ba
