/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <viba/common/Enumerate.h>
#include <viba/problem/SingleSessionProblem.h>

#include <logging/Checks.h>
#define DEFAULT_LOG_CHANNEL "ViBa::PriorFactor"
#include <logging/Log.h>

namespace visual_inertial_ba {

// Note: this is only used when computing covariances
static constexpr double kPositionConstraintInvStdDev = 1e3;
static constexpr double kYawConstraintInvRadStdDev = 1e3;

void SingleSessionProblem::constrainPositionAndYaw(int64_t rigIndex) {
  const auto& T_bodyImu_world = findOrDie(inertialPoses_, rigIndex).T_bodyImu_world.value;

  Mat66 H = Mat66::Zero();
  H.topLeftCorner<3, 3>() =
      Mat33::Identity() * (kPositionConstraintInvStdDev * kPositionConstraintInvStdDev);
  const Vec3 downConstraint =
      T_bodyImu_world.so3() * gravityWorld_->value.vec.normalized() * kYawConstraintInvRadStdDev;
  H.bottomRightCorner<3, 3>() = downConstraint * downConstraint.transpose();

  addPosePrior(rigIndex, T_bodyImu_world, H);
}

void SingleSessionProblem::addPosePrior(
    int64_t rigIndex,
    const SE3& prior_T_bodyImu_world,
    const Mat66& H) {
  const SE3 prior_T_world_rig = prior_T_bodyImu_world.inverse();

  opt_.addFactor(
      [prior_T_world_rig](
          const SE3& T_bodyImu_world, Ref<Mat66>&& T_bodyImu_world_Jacobian) -> Vec6 {
        const SE3 poseErrorAtRig = T_bodyImu_world * prior_T_world_rig;
        Vec6 logErrorAtRig = poseErrorAtRig.log();
        if (!isNull(T_bodyImu_world_Jacobian)) {
          T_bodyImu_world_Jacobian = SE3::leftJacobianInverse(logErrorAtRig.head<6>());
        }
        return logErrorAtRig;
      },
      H,
      findOrDie(inertialPoses_, rigIndex).T_bodyImu_world);
}

void SingleSessionProblem::addHeadingPrior(int64_t rigIndex, double stdRad) {
  XR_CHECK_GT(stdRad, 0.0);
  const double sqrtH = 1.0 / stdRad;
  // R = R_rig_world (the variable's rotation), R0 its value now; D = R^-1 * R0 turns the prior
  // attitude into the current one in world coordinates (R_world_rig = D * R_world_rig0). A left
  // perturbation w of the variable (R -> exp(w) R) gives D -> exp(-R^-1 w) D, so the error
  // z . log(D) moves by -z . Jl^-1(log D) R^-1 w; position: no effect
  const SO3 R0 = findOrDie(inertialPoses_, rigIndex).T_bodyImu_world.value.so3();
  using Mat16 = Mat<1, 6>;
  opt_.addFactor(
      [R0, sqrtH](const SE3& T_bodyImu_world, Ref<Mat16>&& T_bodyImu_world_Jacobian) -> Vec<1> {
        const SO3 R_world_rig = T_bodyImu_world.so3().inverse();
        const Vec3 logD = (R_world_rig * R0).log();
        if (!isNull(T_bodyImu_world_Jacobian)) {
          T_bodyImu_world_Jacobian.leftCols<3>().setZero();
          T_bodyImu_world_Jacobian.rightCols<3>() =
              -sqrtH * SO3::leftJacobianInverse(logD).row(2) * R_world_rig.matrix();
        }
        return Vec<1>(sqrtH * logD.z());
      },
      findOrDie(inertialPoses_, rigIndex).T_bodyImu_world);
}

void SingleSessionProblem::addControlPointPrior(int64_t trackIndex, const ControlPointPrior& prior) {
  XR_CHECK_LT(trackIndex, pointTracks_.size());
  XR_CHECK_LT(
      pointHosts_[trackIndex].rigIndex,
      0,
      "control point prior on landmark {}: not in world coordinates",
      trackIndex);
  // (one store for all of them; Histograms and --dump-factor-costs find it by this function's
  // name)
  opt_.addFactor(
      [prior](const Vec3& p, Ref<Mat33>&& p_Jacobian) -> Vec3 {
        if (isNull(p_Jacobian)) {
          return prior.eval(p);
        }
        Mat33 J;
        const Vec3 r = prior.eval(p, &J);
        p_Jacobian = J;
        return r;
      },
      pointTracks_[trackIndex]);
}

// waiting for std::erase_if in C++-20...
template <typename T, typename P>
static size_t erase_if(T& c, P&& pred) {
  auto old_size = c.size();
  for (auto i = c.begin(), last = c.end(); i != last;) {
    if (pred(*i)) {
      i = c.erase(i);
    } else {
      ++i;
    }
  }
  return old_size - c.size();
}

int64_t SingleSessionProblem::clearPosePriors() {
  int64_t numRemoved = 0;
  erase_if(opt_.factorStores.stores, [&](const auto& item) -> bool {
    auto const& [_, factorStore] = item;
    std::string name = factorStore->name();
    if (name.find("visual_inertial_ba::SingleSessionProblem::addPosePrior(") != std::string::npos) {
      numRemoved += factorStore->numCosts();
      return true;
    }
    return false;
  });
  return numRemoved;
}

void SingleSessionProblem::addImuPrior(
    int64_t imuCalibIndex,
    const ImuMeasurementModelParameters& prior,
    const VecX& diagH) {
  auto& var = imuCalibs_[imuCalibIndex].var;
  const int tgDim = var.value.estOpts->errorStateSize();
  XR_CHECK_EQ(tgDim, diagH.size());

  const VecX diagSqrtH = diagH.cwiseSqrt();
  opt_.addFactor(
      [prior, tgDim, diagSqrtH](
          const ImuCalibParam& calib,
          Ref<Mat<kImuCalibTangentMaxDim, Eigen::Dynamic>>&& calibJacobian)
          -> Vec<kImuCalibTangentMaxDim> {
        if (!isNull(calibJacobian)) {
          XR_CHECK_EQ(calibJacobian.cols(), tgDim);
          calibJacobian.setZero();
          calibJacobian.diagonal() = diagSqrtH;
        }

        Map<VecX> deltaCalib((double*)alloca(sizeof(double) * tgDim), tgDim);
        calib.boxMinus(prior, deltaCalib);
        Vec<kImuCalibTangentMaxDim> ret = Vec<kImuCalibTangentMaxDim>::Zero();
        ret.head(tgDim).noalias() = deltaCalib.cwiseProduct(diagSqrtH);
        return ret;
      },
      var);
}

void SingleSessionProblem::addImuAccelBiasTie(
    int64_t calibImuIndex,
    int64_t calibBodyIndex,
    const Mat33& R_imu_body,
    double stdMSec2) {
  auto& varImu = imuCalib_at(calibImuIndex).var;
  auto& varBody = imuCalib_at(calibBodyIndex).var;
  const int idxImu = varImu.value.jacInd->accelBiasIdx();
  const int idxBody = varBody.value.jacInd->accelBiasIdx();
  XR_CHECK(idxImu >= 0 && idxBody >= 0, "--imu2-accel-bias-tie-std: accelerometer biases not estimated");
  const double w = 1.0 / stdMSec2;
  // (accel bias boxPlus is additive, CompensateJac.cpp)
  opt_.addFactor(
      [R_imu_body, w, idxImu, idxBody](
          const ImuCalibParam& calibImu,
          const ImuCalibParam& calibBody,
          Ref<Mat<kImuCalibTangentMaxDim, Eigen::Dynamic>>&& calibImuJacobian,
          Ref<Mat<kImuCalibTangentMaxDim, Eigen::Dynamic>>&& calibBodyJacobian) -> Vec<kImuCalibTangentMaxDim> {
        if (!isNull(calibImuJacobian)) {
          calibImuJacobian.setZero();
          calibImuJacobian.block<3, 3>(0, idxImu) = Mat33::Identity() * w;
        }
        if (!isNull(calibBodyJacobian)) {
          calibBodyJacobian.setZero();
          calibBodyJacobian.block<3, 3>(0, idxBody) = -R_imu_body * w;
        }
        Vec<kImuCalibTangentMaxDim> ret = Vec<kImuCalibTangentMaxDim>::Zero();
        ret.head<3>() =
            (calibImu.modelParams.accelBiasMSec2 - R_imu_body * calibBody.modelParams.accelBiasMSec2) * w;
        return ret;
      },
      varImu,
      varBody);
}

void SingleSessionProblem::addCamIntrinsicsPrior(
    int64_t camModelIndex,
    const CameraModelParam& prior,
    const VecX& diagH) {
  XR_CHECK_LE(diagH.size(), kMaxCamParams);

  VecX diagSqrtH = diagH.cwiseSqrt();
  XR_CHECK_EQ(
      diagSqrtH.size(), ::small_thing::VarSpec<CameraModelParam>::getDynamicTangentDim(prior));
  XR_CHECK_EQ(diagSqrtH.size(), cameraModels_[camModelIndex].var.getTangentDim());

  opt_.addFactor(
      [prior, diagSqrtH](
          const CameraModelParam& calib,
          Ref<Mat<kMaxCamParams, Eigen::Dynamic>>&& calibJacobian) -> Vec<kMaxCamParams> {
        const int nParams = diagSqrtH.size();
        if (!isNull(calibJacobian)) {
          calibJacobian.setZero();
          calibJacobian.topLeftCorner(nParams, nParams).diagonal() = diagSqrtH;
        }

        Vec<kMaxCamParams> params, retv = Vec<kMaxCamParams>::Zero();
        ::small_thing::VarSpec<CameraModelParam>::boxMinus(calib, prior, params.head(nParams));
        retv.head(nParams) = params.head(nParams).cwiseProduct(diagSqrtH);
        return retv;
      },
      cameraModels_[camModelIndex].var);
}

// (the intrinsics tangent is additive, VarSpec<CameraModelParam>: tangent index 0 is the focal
// length, d residual / d step_0 = +-sqrtH)
void SingleSessionProblem::addCamFocalCouplePrior(
    int64_t camModelIndexA,
    int64_t camModelIndexB,
    double factoryFocalA,
    double factoryFocalB,
    double sqrtH) {
  XR_CHECK_NE(camModelIndexA, camModelIndexB);
  opt_.addFactor(
      [factoryFocalA, factoryFocalB, sqrtH](
          const CameraModelParam& calibA,
          const CameraModelParam& calibB,
          Ref<Mat1X>&& calibAJacobian,
          Ref<Mat1X>&& calibBJacobian) -> Vec<1> {
        if (!isNull(calibAJacobian)) {
          calibAJacobian.setZero();
          calibAJacobian(0, 0) = sqrtH;
        }
        if (!isNull(calibBJacobian)) {
          calibBJacobian.setZero();
          calibBJacobian(0, 0) = -sqrtH;
        }
        const double dA = calibA.model.projectionParams()[0] - factoryFocalA;
        const double dB = calibB.model.projectionParams()[0] - factoryFocalB;
        return Vec<1>(sqrtH * (dA - dB));
      },
      cameraModels_[camModelIndexA].var,
      cameraModels_[camModelIndexB].var);
}

void SingleSessionProblem::camRigRot_init(double stdRad) {
  XR_CHECK_GT(stdRad, 0.0);
  XR_CHECK(!camRigRotOn_, "camRigRot_init called twice");
  camRigRotOn_ = true;
  camRigRot_.value = (gPassCarry.on && gPassCarry.camRigRot.size() == 1) ? gPassCarry.camRigRot[0] : Vec3::Zero();
  const double sqrtH = 1.0 / stdRad;
  opt_.addFactor(
      [sqrtH](const Vec3& th, Ref<Mat33>&& thJacobian) -> Vec3 {
        if (!isNull(thJacobian)) {
          thJacobian = sqrtH * Mat33::Identity();
        }
        return sqrtH * th;
      },
      camRigRot_);
}

void SingleSessionProblem::addCamExtrinsicsPrior(
    int64_t camExtrinsicsIndex,
    const SE3& prior,
    const Vec6& diagH) {
  const SE3 priorInv = prior.inverse();
  const Vec6 diagSqrtH = diagH.cwiseSqrt();
  if (camRigRotOn_) {
    // centre C = prior * E(theta), E = (exp(theta), 0); error = extr * C^-1. theta + d: C <- C * exp((0, Jr(theta) d)),
    // error <- error * exp(-Adj(C) (0, Jr d)); right perturbation: d log = Jl^-1(-log error) (-Adj(C)) (0, Jr d)
    opt_.addFactor(
        [prior, diagSqrtH](const SE3& extr, const Vec3& th, Ref<Mat66>&& extrJacobian, Ref<Mat<6, 3>>&& thJacobian)
            -> Vec6 {
          const SE3 C = prior * SE3(SO3::exp(th), Vec3::Zero());
          const SE3 errorAtCam = extr * C.inverse();
          const Vec6 logErrorAtCam = errorAtCam.log();
          if (!isNull(extrJacobian)) {
            extrJacobian = diagSqrtH.asDiagonal() * SE3::leftJacobianInverse(logErrorAtCam);
          }
          if (!isNull(thJacobian)) {
            const Mat66 adj = C.Adj();
            thJacobian = -(diagSqrtH.asDiagonal() * SE3::leftJacobianInverse(-logErrorAtCam) *
                           adj.rightCols<3>() * SO3::leftJacobian(-th));
          }
          return logErrorAtCam.cwiseProduct(diagSqrtH);
        },
        Ts_Cam_BodyImu_[camExtrinsicsIndex].var,
        camRigRot_);
    return;
  }

  opt_.addFactor(
      [priorInv, diagSqrtH](const SE3& extr, Ref<Mat66>&& extrJacobian) -> Vec6 {
        const SE3 errorAtCam = extr * priorInv;
        const Vec6 logErrorAtCam = errorAtCam.log();
        if (!isNull(extrJacobian)) {
          extrJacobian = diagSqrtH.asDiagonal() * SE3::leftJacobianInverse(logErrorAtCam);
        }
        return logErrorAtCam.cwiseProduct(diagSqrtH);
      },
      Ts_Cam_BodyImu_[camExtrinsicsIndex].var);
}

void SingleSessionProblem::addCamExtrinsicsPriorFull(int64_t camExtrinsicsIndex, const SE3& prior, const Mat66& sqrtH) {
  const SE3 priorInv = prior.inverse();
  opt_.addFactor(
      [priorInv, sqrtH](const SE3& extr, Ref<Mat66>&& extrJacobian) -> Vec6 {
        const SE3 errorAtCam = extr * priorInv;
        const Vec6 logErrorAtCam = errorAtCam.log();
        if (!isNull(extrJacobian)) {
          extrJacobian = sqrtH * SE3::leftJacobianInverse(logErrorAtCam);
        }
        return sqrtH * logErrorAtCam;
      },
      Ts_Cam_BodyImu_[camExtrinsicsIndex].var);
}

void SingleSessionProblem::addCamBaselinePrior(
    int64_t extrA,
    int64_t extrB,
    double lengthM,
    double sqrtH) {
  XR_CHECK_NE(extrA, extrB);
  // left perturbation T <- exp(d) T, d = (rho, phi) (translation first, as the other extrinsics
  // factors): the centre c = -R^T t moves by -R^T rho to first order and not with phi
  opt_.addFactor(
      [lengthM, sqrtH](
          const SE3& tA, const SE3& tB, Ref<Mat<1, 6>>&& jA, Ref<Mat<1, 6>>&& jB) -> Vec<1> {
        const Vec3 cA = tA.inverse().translation(), cB = tB.inverse().translation();
        const Vec3 d = cB - cA;
        const double n = d.norm();
        const Vec3 u = n > 0.0 ? Vec3(d / n) : Vec3::Zero();
        if (!isNull(jA)) {
          jA.setZero();
          jA.leftCols<3>() = sqrtH * (u.transpose() * tA.rotationMatrix().transpose());
        }
        if (!isNull(jB)) {
          jB.setZero();
          jB.leftCols<3>() = -sqrtH * (u.transpose() * tB.rotationMatrix().transpose());
        }
        return Vec<1>(sqrtH * (n - lengthM));
      },
      Ts_Cam_BodyImu_[extrA].var,
      Ts_Cam_BodyImu_[extrB].var);
}

void SingleSessionProblem::addImuExtrinsicsPrior(
    int64_t imuExtrinsicsIndex,
    const SE3& prior,
    const Vec6& diagH) {
  const SE3 priorInv = prior.inverse();
  const Vec6 diagSqrtH = diagH.cwiseSqrt();

  opt_.addFactor(
      [priorInv, diagSqrtH](const SE3& extr, Ref<Mat66>&& extrJacobian) -> Vec6 {
        const SE3 errorAtCam = extr * priorInv;
        const Vec6 logErrorAtCam = errorAtCam.log();
        if (!isNull(extrJacobian)) {
          extrJacobian = diagSqrtH.asDiagonal() * SE3::leftJacobianInverse(logErrorAtCam);
        }
        return logErrorAtCam.cwiseProduct(diagSqrtH);
      },
      Ts_Imu_BodyImu_[imuExtrinsicsIndex].var);
}

} // namespace visual_inertial_ba
