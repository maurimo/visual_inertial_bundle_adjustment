/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// (build_parity 2026-12-11) the thermal-group factors (--cam-pp-temp-std, --cam-ps-temp-std, --cam-extr-temp-std):
// K variables, their priors, the thermal factory priors and walks. In a translation unit of their own so that the
// existing factor code in PriorFactor.cpp / RandomWalkFactor.cpp compiles as before (bit-identical when off).

#include <viba/common/Enumerate.h>
#include <viba/problem/SingleSessionProblem.h>
#include <array>
#include <iostream>

#include <fmt/format.h>

#include <logging/Checks.h>
#define DEFAULT_LOG_CHANNEL "ViBa::ThermalGroupFactors"
#include <logging/Log.h>

namespace visual_inertial_ba {

std::vector<Vec<8>> gCamIntrTempCarry;
std::vector<Vec6> gCamExtrTempCarry;

void SingleSessionProblem::camIntrTemp_init(int numCameras, const std::vector<Vec<8>>& priorSqrtH) {
  XR_CHECK(camIntrTemp_.empty(), "camIntrTemp_init called twice");
  XR_CHECK_EQ(int(priorSqrtH.size()), numCameras);
  camIntrTemp_.reserve(numCameras);
  for (int c = 0; c < numCameras; c++) {
    const Vec<8> start = int(gCamIntrTempCarry.size()) == numCameras ? gCamIntrTempCarry[c] : Vec<8>::Zero();
    camIntrTemp_.emplace_back(start);
    const Vec<8> sq = priorSqrtH[c];
    opt_.addFactor(
        [sq](const Vec<8>& k, Ref<Mat<8, 8>>&& kJacobian) -> Vec<8> {
          if (!isNull(kJacobian)) {
            kJacobian = sq.asDiagonal();
          }
          return sq.cwiseProduct(k);
        },
        camIntrTemp_[c]);
  }
}

void SingleSessionProblem::camExtrTemp_init(int camIndex, const Vec6& priorSqrtH) {
  XR_CHECK(camExtrTemp_.empty(), "camExtrTemp_init called twice");
  camExtrTemp_.reserve(1);
  camExtrTemp_.emplace_back(gCamExtrTempCarry.size() == 1 ? gCamExtrTempCarry[0] : Vec6(Vec6::Zero()));
  camExtrTempCam_ = camIndex;
  const Vec6 sq = priorSqrtH;
  opt_.addFactor(
      [sq](const Vec6& k, Ref<Mat66>&& kJacobian) -> Vec6 {
        if (!isNull(kJacobian)) {
          kJacobian = sq.asDiagonal();
        }
        return sq.cwiseProduct(k);
      },
      camExtrTemp_[0]);
}

// the intrinsics tangent indices of the 8 K components (FisheyeRadTanThinPrism, one focal: nProj = 3)
static std::array<int, 8> intrTempIdx(int nProj) {
  return {1, 2, nProj + 6, nProj + 7, nProj + 8, nProj + 9, nProj + 10, nProj + 11};
}

void SingleSessionProblem::addCamIntrRWFactorThermal8(
    int64_t calibPrevIndex,
    int64_t calibNextIndex,
    const VecX& diagSqrtH,
    double dT,
    bool withFocal) {
  auto& prevCamModel = cameraModel_at(calibPrevIndex).var;
  auto& nextCamModel = cameraModel_at(calibNextIndex).var;
  const int camIndex = cameraModel_at(calibPrevIndex).sensorIndex;
  XR_CHECK_EQ(camIndex, cameraModel_at(calibNextIndex).sensorIndex);
  XR_CHECK_EQ(diagSqrtH.size(), prevCamModel.getTangentDim());
  const int nProj = prevCamModel.value.model.numProjectionParameters();
  XR_CHECK(nProj == 3 && prevCamModel.value.model.numDistortionParameters() == 12, "thermal intrinsics: Aria model");
  const auto idx = intrTempIdx(nProj);
  auto core = [diagSqrtH, dT, idx](
                  const CameraModelParam& calibPrev,
                  const CameraModelParam& calibNext,
                  const Vec<8>& k,
                  double kf,
                  auto& calibPrevJacobian,
                  auto& calibNextJacobian,
                  auto& kJacobian) -> Vec<kMaxCamParams> {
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
      for (int j = 0; j < 8; j++) {
        kJacobian(idx[j], j) = -dT * diagSqrtH[idx[j]];
      }
    }
    Vec<kMaxCamParams> params, retv = Vec<kMaxCamParams>::Zero();
    ::small_thing::VarSpec<CameraModelParam>::boxMinus(calibNext, calibPrev, params.head(nParams));
    for (int j = 0; j < 8; j++) {
      params[idx[j]] -= k[j] * dT;
    }
    params[0] -= kf * dT;
    retv.head(nParams) = params.head(nParams).cwiseProduct(diagSqrtH);
    return retv;
  };
  if (withFocal) {
    opt_.addFactor(
        [core, diagSqrtH, dT](
            const CameraModelParam& calibPrev,
            const CameraModelParam& calibNext,
            const Vec<8>& k,
            const Vec<1>& kf,
            Ref<Mat<kMaxCamParams, Eigen::Dynamic>>&& calibPrevJacobian,
            Ref<Mat<kMaxCamParams, Eigen::Dynamic>>&& calibNextJacobian,
            Ref<Mat<kMaxCamParams, 8>>&& kJacobian,
            Ref<Mat<kMaxCamParams, 1>>&& kfJacobian) -> Vec<kMaxCamParams> {
          if (!isNull(kfJacobian)) {
            kfJacobian.setZero();
            kfJacobian(0, 0) = -dT * diagSqrtH[0];
          }
          return core(calibPrev, calibNext, k, kf[0], calibPrevJacobian, calibNextJacobian, kJacobian);
        },
        prevCamModel,
        nextCamModel,
        camIntrTemp_.at(camIndex),
        camFocalTemp_.at(camIndex));
    return;
  }
  opt_.addFactor(
      [core](
          const CameraModelParam& calibPrev,
          const CameraModelParam& calibNext,
          const Vec<8>& k,
          Ref<Mat<kMaxCamParams, Eigen::Dynamic>>&& calibPrevJacobian,
          Ref<Mat<kMaxCamParams, Eigen::Dynamic>>&& calibNextJacobian,
          Ref<Mat<kMaxCamParams, 8>>&& kJacobian) -> Vec<kMaxCamParams> {
        return core(calibPrev, calibNext, k, 0.0, calibPrevJacobian, calibNextJacobian, kJacobian);
      },
      prevCamModel,
      nextCamModel,
      camIntrTemp_.at(camIndex));
}

void SingleSessionProblem::addCamExtrRWFactorThermal(
    int64_t calibPrevIndex,
    int64_t calibNextIndex,
    const Mat66& sqrtH,
    double dT) {
  opt_.addFactor(
      [sqrtH, dT](
          const SE3& extrPrev,
          const SE3& extrNext,
          const Vec6& k,
          Ref<Mat66>&& extrPrevJacobian,
          Ref<Mat66>&& extrNextJacobian,
          Ref<Mat66>&& kJacobian) -> Vec6 {
        const SE3 errorAtCam = extrNext * extrPrev.inverse();
        const Vec6 logErrorAtCam = errorAtCam.log();
        const Mat66 dLogError_dLeftPoseError = SE3::leftJacobianInverse(logErrorAtCam);
        if (!isNull(extrPrevJacobian)) {
          extrPrevJacobian = -(sqrtH * dLogError_dLeftPoseError * errorAtCam.Adj());
        }
        if (!isNull(extrNextJacobian)) {
          extrNextJacobian = sqrtH * dLogError_dLeftPoseError;
        }
        if (!isNull(kJacobian)) {
          kJacobian = -dT * sqrtH;
        }
        return sqrtH * (logErrorAtCam - k * dT);
      },
      T_Cam_BodyImu_at(calibPrevIndex).var,
      T_Cam_BodyImu_at(calibNextIndex).var,
      camExtrTemp_.at(0));
}

void SingleSessionProblem::addCamIntrinsicsPriorThermal(
    int64_t camModelIndex,
    const CameraModelParam& prior,
    const VecX& diagSqrtH,
    double dT) {
  XR_CHECK_EQ(diagSqrtH.size(), cameraModels_[camModelIndex].var.getTangentDim());
  const int camIndex = cameraModels_[camModelIndex].sensorIndex;
  const int nProj = prior.model.numProjectionParameters();
  XR_CHECK(nProj == 3 && prior.model.numDistortionParameters() == 12, "thermal intrinsics: Aria model");
  const std::array<int, 8> idx = {1, 2, nProj + 6, nProj + 7, nProj + 8, nProj + 9, nProj + 10, nProj + 11};
  opt_.addFactor(
      [prior, diagSqrtH, dT, idx](
          const CameraModelParam& calib,
          const Vec<8>& k,
          Ref<Mat<kMaxCamParams, Eigen::Dynamic>>&& calibJacobian,
          Ref<Mat<kMaxCamParams, 8>>&& kJacobian) -> Vec<kMaxCamParams> {
        const int nParams = diagSqrtH.size();
        if (!isNull(calibJacobian)) {
          calibJacobian.setZero();
          calibJacobian.topLeftCorner(nParams, nParams).diagonal() = diagSqrtH;
        }
        if (!isNull(kJacobian)) {
          kJacobian.setZero();
          for (int j = 0; j < 8; j++) {
            kJacobian(idx[j], j) = -dT * diagSqrtH[idx[j]];
          }
        }
        Vec<kMaxCamParams> params, retv = Vec<kMaxCamParams>::Zero();
        ::small_thing::VarSpec<CameraModelParam>::boxMinus(calib, prior, params.head(nParams));
        for (int j = 0; j < 8; j++) {
          params[idx[j]] -= k[j] * dT;
        }
        retv.head(nParams) = params.head(nParams).cwiseProduct(diagSqrtH);
        return retv;
      },
      cameraModels_[camModelIndex].var,
      camIntrTemp_.at(camIndex));
}

void SingleSessionProblem::addCamExtrinsicsPriorThermal(
    int64_t camExtrinsicsIndex,
    const SE3& prior,
    const Mat66& sqrtH,
    double dT) {
  XR_CHECK(!camRigRotOn_, "--cam-extr-temp-std with --cam-rig-rot-std is not supported");
  const SE3 priorInv = prior.inverse();
  opt_.addFactor(
      [priorInv, sqrtH, dT](const SE3& extr, const Vec6& k, Ref<Mat66>&& extrJacobian, Ref<Mat66>&& kJacobian) -> Vec6 {
        const SE3 errorAtCam = extr * priorInv;
        const Vec6 logErrorAtCam = errorAtCam.log();
        if (!isNull(extrJacobian)) {
          extrJacobian = sqrtH * SE3::leftJacobianInverse(logErrorAtCam);
        }
        if (!isNull(kJacobian)) {
          kJacobian = -dT * sqrtH;
        }
        return sqrtH * (logErrorAtCam - k * dT);
      },
      Ts_Cam_BodyImu_[camExtrinsicsIndex].var,
      camExtrTemp_.at(0));
}

void SingleSessionProblem::addImuThermalGyroSlopePrior(int imuIndex, const Vec3& mean, double stdDev) {
  XR_CHECK_GT(stdDev, 0.0);
  const double w = 1.0 / stdDev;
  opt_.addFactor(
      [mean, w](const Vec<kImuThermalDim>& c, Ref<Mat<3, kImuThermalDim>>&& cJacobian) -> Vec3 {
        if (!isNull(cJacobian)) {
          cJacobian.setZero();
          cJacobian.leftCols<3>() = w * Mat33::Identity();
        }
        return w * (c.head<3>() - mean);
      },
      imuThermalCoeffs_.at(imuIndex));
}

// (2026-12-11) the thermal groups' K printed (stdout) and carried to the next pass; called by the ark main after each
// pass (kept out of the main's translation unit)
void reportCamThermalGroups(const SingleSessionProblem& problem) {
  if (problem.camIntrTempOn()) {
    // (2026-12-11) thermal intrinsics groups: K per camera (cx, cy px/degC; p0, p1, s0..s3 per degC)
    gCamIntrTempCarry.clear();
    for (int c = 0; c < problem.numCamIntrTemp(); c++) {
      {
        const auto& k = problem.camIntrTempValue(c);
        gCamIntrTempCarry.push_back(k);
        std::cout << fmt::format(
                         "Thermal intrinsics K camera {}: cx {:.5f} cy {:.5f} px/degC; p0 {:.3e} p1 {:.3e} s0 {:.3e} s1 "
                         "{:.3e} s2 {:.3e} s3 {:.3e} per degC",
                         c, k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7])
                  << std::endl;
      }
    }
  }
  if (problem.camExtrTempOn()) {
    const auto& k = problem.camExtrTempValue();
    gCamExtrTempCarry = {k};
    std::cout << fmt::format(
                     "Thermal extrinsics K camera {} (T_Cam_BodyImu left tangent): translation {:.3f} {:.3f} {:.3f} "
                     "um/degC, rotation {:.4f} {:.4f} {:.4f} mrad/degC",
                     problem.camExtrTempCam(), 1e6 * k[0], 1e6 * k[1], 1e6 * k[2], 1e3 * k[3], 1e3 * k[4], 1e3 * k[5])
              << std::endl;
  }
}

} // namespace visual_inertial_ba
