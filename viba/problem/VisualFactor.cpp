/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <viba/problem/SingleSessionProblem.h>

#include <viba/problem/VisualFactorRelative.h>
#include <viba/problem/YawDrift.h>

#include <rolling_shutters/RollingShutterData.h>
#include <viba/common/Enumerate.h>

#include <fmt/format.h>
#include <array>
#include <limits>
#include <map>
#include <tuple>
#include <utility>
#include <ostream>
#include <unordered_map>

#include <logging/Checks.h>
#define DEFAULT_LOG_CHANNEL "ViBa::VisualFactor"
#include <logging/Log.h>

namespace visual_inertial_ba {

void SingleSessionProblem::printDetectorBiases(const std::string& label) {
  printDetectorBiases(label, detectorBiases_);
}

void SingleSessionProblem::printDetectorBiases(
    const std::string& label,
    const std::vector<Point2DVariable>& vars) {
  std::stringstream ss;
  ss << "Detector bias (" << label << "):" << std::endl;
  for (const auto& [i, var] : enumerate(vars)) {
    ss << "  Camera n." << i << ": BX=" << var.value[0] << ", BY=" << var.value[1] << std::endl;
  }
  XR_LOGI("{}", ss.str());
}

// Note: don't put in anonymous namespace so we can find the factors via introspection
// @lint-ignore-every CLANGTIDY facebook-hte-ShadowingClass
struct VisualFactor {
  VisualFactor(const Vec2& projBaseRes, const Mat22& sqrtH_BaseRes)
      : projBaseRes_(projBaseRes), sqrtH_BaseRes_(sqrtH_BaseRes) {}

  std::optional<Vec2> operator()(
      const Vec3& worldPt,
      const SE3& T_bodyImu_world,
      const SE3& T_Cam_BodyImu,
      const CameraModelParam& cameraModel,
      Ref<Mat23> worldPt_Jacobian,
      Ref<Mat26> T_bodyImu_world_Jacobian,
      Ref<Mat26> T_Cam_BodyImu_Jacobian,
      Ref<Mat<2, Eigen::Dynamic>> cameraModel_Jacobian) const {
    const Vec3 pointKeyRig = T_bodyImu_world * worldPt;
    const Vec3 pointCamera = T_Cam_BodyImu * pointKeyRig;

    Vec2 proj;
    Mat23 dProj_dPointCam;
    const int nIntrinsics = cameraModel.numModelParameters();
    Mat<2, Eigen::Dynamic> dProj_dCamParams(2, nIntrinsics); // TODO: avoid dynamic allocation
    if (!cameraModel.project(pointCamera, proj, dProj_dPointCam, dProj_dCamParams)) {
      return {};
    }

    const Vec2 error = proj - projBaseRes_;
    const Vec2 whiteErr = sqrtH_BaseRes_ * error;
    const Mat23 dWhiteErr_dPointCam = sqrtH_BaseRes_ * dProj_dPointCam;
    // clang-format off
    if (!isNull(worldPt_Jacobian)) {
      worldPt_Jacobian = //
        dWhiteErr_dPointCam * (T_Cam_BodyImu.so3() * T_bodyImu_world.so3()).matrix();
    }
    if (!isNull(T_bodyImu_world_Jacobian)) {
      const Mat23 dWhiteErr_dRigPtT = dWhiteErr_dPointCam * T_Cam_BodyImu.so3().matrix();
      T_bodyImu_world_Jacobian << //
        dWhiteErr_dRigPtT, dWhiteErr_dRigPtT * SO3::hat(-pointKeyRig);
    }
    if (!isNull(T_Cam_BodyImu_Jacobian)) {
      T_Cam_BodyImu_Jacobian << //
        dWhiteErr_dPointCam, dWhiteErr_dPointCam * SO3::hat(-pointCamera);
    }
    if (!isNull(cameraModel_Jacobian)) {
      cameraModel_Jacobian.leftCols(nIntrinsics) = sqrtH_BaseRes_ * dProj_dCamParams;
    }
    // clang-format on
    return whiteErr;
  }

  std::optional<Vec2> operator()(
      const Vec3& worldPt,
      const SE3& T_bodyImu_world,
      const SE3& T_Cam_BodyImu,
      const CameraModelParam& cameraModel,
      const Vec2& detectorBias,
      Ref<Mat23> worldPt_Jacobian,
      Ref<Mat26> T_bodyImu_world_Jacobian,
      Ref<Mat26> T_Cam_BodyImu_Jacobian,
      Ref<Mat<2, Eigen::Dynamic>> cameraModel_Jacobian,
      Ref<Mat22> detectorBias_Jacobian) const {
    std::optional maybeErr = this->operator()(
        worldPt,
        T_bodyImu_world,
        T_Cam_BodyImu,
        cameraModel,
        std::move(worldPt_Jacobian),
        std::move(T_bodyImu_world_Jacobian),
        std::move(T_Cam_BodyImu_Jacobian),
        std::move(cameraModel_Jacobian));
    if (!maybeErr.has_value()) {
      return {};
    }
    if (!isNull(detectorBias_Jacobian)) {
      detectorBias_Jacobian = sqrtH_BaseRes_;
    }
    return sqrtH_BaseRes_ * detectorBias + *maybeErr;
  }

  double imageRow() const {
    return projBaseRes_[1];
  }

  // (diagnostics, --dump-visual-motion)
  const Vec2& observedPixel() const {
    return projBaseRes_;
  }
  const Mat22& sqrtH() const {
    return sqrtH_BaseRes_;
  }

 private:
  Vec2 projBaseRes_;
  Mat22 sqrtH_BaseRes_;
};

struct RollingShutterVisualFactor {
  static constexpr bool kUseAnalyticTimeOffsetJac = false;

  RollingShutterVisualFactor(
      const Vec2& projBaseRes,
      const Mat22& sqrtH_BaseRes,
      const RollingShutterData& rsData,
      const double* extraDtSec = nullptr)
      : visFactor_(projBaseRes, sqrtH_BaseRes), rsData_(rsData), extraDtSec_(extraDtSec) {}

  std::optional<Vec2> operator()(
      const Vec3& worldPt,
      const SE3& T_bodyImu_world,
      const SE3& T_Cam_BodyImu,
      const CameraModelParam& cameraModel,
      const Vec3& vel_world,
      Ref<Mat23> worldPt_Jacobian,
      Ref<Mat26> T_bodyImu_world_Jacobian,
      Ref<Mat26> T_Cam_BodyImu_Jacobian,
      Ref<Mat<2, Eigen::Dynamic>> cameraModel_Jacobian,
      Ref<Mat23> vel_world_Jacobian) const {
    const double timeParamFactor = visFactor_.imageRow() / cameraModel.imageHeight() - 0.5;
    const double dtSec = cameraModel.readoutTimeSec() * timeParamFactor -
        cameraModel.timeOffsetSec_Dev_Camera() + (extraDtSec_ != nullptr ? *extraDtSec_ : 0.0);

    const bool needVelocities = kUseAnalyticTimeOffsetJac && !isNull(cameraModel_Jacobian) &&
        (cameraModel.estimateReadoutTime || cameraModel.estimateTimeOffset);

    const RollingShutterEstimate shiftedEst =
        rsData_.getEstimate(dtSec, vel_world, T_bodyImu_world.inverse(), needVelocities);
    const SE3 T_bodyImuAtT_bodyImuMid = shiftedEst.T_midImu_imuAtT.inverse();
    const SE3 T_bodyImuAtT_world = T_bodyImuAtT_bodyImuMid * T_bodyImu_world;

    Mat26 T_bodyImuAtT_world_Jacobian;
    const bool dontNeedPoseJacobian =
        (isNull(cameraModel_Jacobian) ||
         !(cameraModel.estimateReadoutTime || cameraModel.estimateTimeOffset)) &&
        isNull(T_bodyImu_world_Jacobian) && isNull(vel_world_Jacobian);
    const auto maybeErr = visFactor_(
        worldPt,
        T_bodyImuAtT_world,
        T_Cam_BodyImu,
        cameraModel,
        worldPt_Jacobian,
        dontNeedPoseJacobian ? NullRef() : Ref<Mat26>(T_bodyImuAtT_world_Jacobian),
        T_Cam_BodyImu_Jacobian,
        cameraModel_Jacobian);

    if (!isNull(cameraModel_Jacobian) &&
        (cameraModel.estimateReadoutTime || cameraModel.estimateTimeOffset)) {
      Vec6 dT_bodyImuAtT_world_dT;
      if constexpr (kUseAnalyticTimeOffsetJac) {
        dT_bodyImuAtT_world_dT << -shiftedEst.vel_imuT_atT, -shiftedEst.omega_imuT_atT;
      } else {
        constexpr double kEpsilon = 1e-6;
        const RollingShutterEstimate shiftedEstP =
            rsData_.getEstimate(dtSec + kEpsilon, vel_world, T_bodyImu_world.inverse(), false);
        const SE3 T_bodyImuAtTpEps_bodyImuAtT =
            shiftedEstP.T_midImu_imuAtT.inverse() * shiftedEst.T_midImu_imuAtT;
        dT_bodyImuAtT_world_dT = T_bodyImuAtTpEps_bodyImuAtT.log() / kEpsilon; /* NUMERIC */
      }

      const Vec2 dErr_dT = T_bodyImuAtT_world_Jacobian * dT_bodyImuAtT_world_dT;
      int idx = cameraModel_Jacobian.cols();
      if (cameraModel.estimateTimeOffset) {
        cameraModel_Jacobian.col(--idx) = -dErr_dT;
      }
      if (cameraModel.estimateReadoutTime) {
        cameraModel_Jacobian.col(--idx) = dErr_dT * timeParamFactor;
      }
    }

    if (!isNull(T_bodyImu_world_Jacobian)) {
      Mat66 dT_bodyImuAtT_world_dBodyImuMid = T_bodyImuAtT_bodyImuMid.Adj();
      dT_bodyImuAtT_world_dBodyImuMid.topRightCorner<3, 3>() += SO3::hat(
          T_bodyImuAtT_world.so3() *
          (vel_world * dtSec + 0.5 * dtSec * dtSec * rsData_.gravityWorld()));

      T_bodyImu_world_Jacobian = T_bodyImuAtT_world_Jacobian * dT_bodyImuAtT_world_dBodyImuMid;
    }

    if (!isNull(vel_world_Jacobian)) {
      Mat63 dT_bodyImuAtT_world_dVelW;
      dT_bodyImuAtT_world_dVelW << T_bodyImuAtT_world.so3().matrix() * (-dtSec), Mat33::Zero();

      vel_world_Jacobian = T_bodyImuAtT_world_Jacobian * dT_bodyImuAtT_world_dVelW;
    }

    return maybeErr;
  }

  const VisualFactor visFactor_;
  const RollingShutterData& rsData_;
  // a time added to that of this observation (nullptr: none), see addObservationTimeShift
  const double* extraDtSec_;
};

// The pose of the body at the time an observation was taken (its image row and the time offset of
// the camera) from the pose at the time of the frame, with what the rolling-shutter factors for
// points expressed in a host rig need of its derivatives. Same model as RollingShutterVisualFactor.
struct RollingShutterShift {
  RollingShutterShift(
      const RollingShutterData& rsData,
      double imageRow,
      const CameraModelParam& cameraModel,
      const Vec3& vel_world,
      const SE3& T_bodyImu_world,
      const double* extraDtSec)
      : timeParamFactor(imageRow / cameraModel.imageHeight() - 0.5),
        dtSec(
            cameraModel.readoutTimeSec() * timeParamFactor -
            cameraModel.timeOffsetSec_Dev_Camera() +
            (extraDtSec != nullptr ? *extraDtSec : 0.0)) {
    const RollingShutterEstimate shiftedEst =
        rsData.getEstimate(dtSec, vel_world, T_bodyImu_world.inverse(), false);
    T_bodyImuAtT_bodyImuMid = shiftedEst.T_midImu_imuAtT.inverse();
    T_bodyImuAtT_world = T_bodyImuAtT_bodyImuMid * T_bodyImu_world;
    // The part of the displacement that turns with the body, u = R_mid_world * (v dt + g dt^2 / 2):
    // T_bodyImuMid_bodyImuAtT has the translation (inertial part) + u, so that with the pose at
    // the frame's time perturbed on the left by (dt, dw) the shift T_bodyImuAtT_bodyImuMid is
    // perturbed on the left by (R_shift * hat(u) * dw, 0).
    // (RollingShutterVisualFactor uses hat(R_shift * u) instead, the same to first order in the
    // rotation over dt; here it is the only term of the host's own observations)
    dShift_dRotMid = T_bodyImuAtT_bodyImuMid.so3().matrix() *
        SO3::hat(
            T_bodyImu_world.so3() *
            (vel_world * dtSec + 0.5 * dtSec * dtSec * rsData.gravityWorld()));

    constexpr double kEpsilon = 1e-6;
    const RollingShutterEstimate shiftedEstP =
        rsData.getEstimate(dtSec + kEpsilon, vel_world, T_bodyImu_world.inverse(), false);
    dPose_dTime = (shiftedEstP.T_midImu_imuAtT.inverse() * shiftedEst.T_midImu_imuAtT).log() /
        kEpsilon; /* NUMERIC */
  }

  static bool hasTimeColumns(const CameraModelParam& cameraModel) {
    return cameraModel.estimateReadoutTime || cameraModel.estimateTimeOffset;
  }

  // poseAtT_Jacobian: d err / d (left perturbation of the pose at the time of the observation)
  void timeColumns(
      const CameraModelParam& cameraModel,
      const Mat26& poseAtT_Jacobian,
      Ref<Mat<2, Eigen::Dynamic>> cameraModel_Jacobian) const {
    const Vec2 dErr_dT = poseAtT_Jacobian * dPose_dTime;
    int idx = cameraModel_Jacobian.cols();
    if (cameraModel.estimateTimeOffset) {
      cameraModel_Jacobian.col(--idx) = -dErr_dT;
    }
    if (cameraModel.estimateReadoutTime) {
      cameraModel_Jacobian.col(--idx) = dErr_dT * timeParamFactor;
    }
  }

  Mat23 velocityJacobian(const Mat26& poseAtT_Jacobian) const {
    return poseAtT_Jacobian.leftCols<3>() * T_bodyImuAtT_world.so3().matrix() *
        (-dtSec);
  }

  double timeParamFactor;
  double dtSec;
  SE3 T_bodyImuAtT_bodyImuMid;
  SE3 T_bodyImuAtT_world;
  Mat33 dShift_dRotMid;
  Vec6 dPose_dTime;
};

// Rolling shutter / camera time offset, point expressed in a host rig (VisualFactorRelative.h),
// observation from another rig. The point is in the body frame of the host at the time of the
// host's frame (the pose variable of the host), whatever the rows of the host's own observations;
// the observing body is taken at the time of the observation.
struct RollingShutterVisualFactorHosted {
  RollingShutterVisualFactorHosted(
      const Vec2& projBaseRes,
      const Mat22& sqrtH_BaseRes,
      bool inverseDepth,
      const Mat33& R0,
      const RollingShutterData& rsData,
      const double* extraDtSec = nullptr)
      : visFactor_(projBaseRes, sqrtH_BaseRes, inverseDepth, R0),
        rsData_(rsData),
        extraDtSec_(extraDtSec) {}

  std::optional<Vec2> operator()(
      const Vec3& pt,
      const SE3& T_hostBodyImu_world,
      const SE3& T_bodyImu_world,
      const SE3& T_Cam_BodyImu,
      const CameraModelParam& cameraModel,
      const Vec3& vel_world,
      Ref<Mat23> pt_Jacobian,
      Ref<Mat26> T_hostBodyImu_world_Jacobian,
      Ref<Mat26> T_bodyImu_world_Jacobian,
      Ref<Mat26> T_Cam_BodyImu_Jacobian,
      Ref<Mat<2, Eigen::Dynamic>> cameraModel_Jacobian,
      Ref<Mat23> vel_world_Jacobian) const {
    const RollingShutterShift shift(
        rsData_, visFactor_.imageRow(), cameraModel, vel_world, T_bodyImu_world, extraDtSec_);
    const bool timeColumns =
        !isNull(cameraModel_Jacobian) && RollingShutterShift::hasTimeColumns(cameraModel);
    const bool needPoseJacobian =
        timeColumns || !isNull(T_bodyImu_world_Jacobian) || !isNull(vel_world_Jacobian);
    Mat26 poseAtT_Jacobian;
    const auto maybeErr = visFactor_(
        pt,
        T_hostBodyImu_world,
        shift.T_bodyImuAtT_world,
        T_Cam_BodyImu,
        cameraModel,
        pt_Jacobian,
        T_hostBodyImu_world_Jacobian,
        needPoseJacobian ? Ref<Mat26>(poseAtT_Jacobian) : NullRef(),
        T_Cam_BodyImu_Jacobian,
        cameraModel_Jacobian);
    if (!maybeErr.has_value()) {
      return {};
    }
    if (timeColumns) {
      shift.timeColumns(cameraModel, poseAtT_Jacobian, cameraModel_Jacobian);
    }
    if (!isNull(T_bodyImu_world_Jacobian)) {
      Mat66 dPoseAtT_dPoseMid = shift.T_bodyImuAtT_bodyImuMid.Adj();
      dPoseAtT_dPoseMid.topRightCorner<3, 3>() += shift.dShift_dRotMid;
      T_bodyImu_world_Jacobian = poseAtT_Jacobian * dPoseAtT_dPoseMid;
    }
    if (!isNull(vel_world_Jacobian)) {
      vel_world_Jacobian = shift.velocityJacobian(poseAtT_Jacobian);
    }
    return maybeErr;
  }

  const VisualFactorHosted visFactor_;
  const RollingShutterData& rsData_;
  const double* extraDtSec_;
};

// Rolling shutter / camera time offset, point expressed in a host rig, observation from the host
// rig itself: the point (in the body at the time of the frame) is seen from the body at the time
// of the observation, T_bodyImuAtT_bodyImuMid away. That motion comes from the inertial samples
// around the frame, the velocity and gravity; of the pose only the attitude enters (it turns
// velocity and gravity into the body).
struct RollingShutterVisualFactorHostRig {
  RollingShutterVisualFactorHostRig(
      const Vec2& projBaseRes,
      const Mat22& sqrtH_BaseRes,
      bool inverseDepth,
      const Mat33& R0,
      const RollingShutterData& rsData,
      const double* extraDtSec = nullptr)
      : visFactor_(projBaseRes, sqrtH_BaseRes, inverseDepth, R0),
        rsData_(rsData),
        extraDtSec_(extraDtSec) {}

  std::optional<Vec2> operator()(
      const Vec3& pt,
      const SE3& T_bodyImu_world,
      const SE3& T_Cam_BodyImu,
      const CameraModelParam& cameraModel,
      const Vec3& vel_world,
      Ref<Mat23> pt_Jacobian,
      Ref<Mat26> T_bodyImu_world_Jacobian,
      Ref<Mat26> T_Cam_BodyImu_Jacobian,
      Ref<Mat<2, Eigen::Dynamic>> cameraModel_Jacobian,
      Ref<Mat23> vel_world_Jacobian) const {
    const RollingShutterShift shift(
        rsData_, visFactor_.imageRow(), cameraModel, vel_world, T_bodyImu_world, extraDtSec_);
    const bool timeColumns =
        !isNull(cameraModel_Jacobian) && RollingShutterShift::hasTimeColumns(cameraModel);
    const bool needShiftJacobian =
        timeColumns || !isNull(T_bodyImu_world_Jacobian) || !isNull(vel_world_Jacobian);
    Mat26 shift_Jacobian;
    // "hosted" by a body at the identity, observed from the body T_bodyImuAtT_bodyImuMid
    const auto maybeErr = visFactor_(
        pt,
        SE3(),
        shift.T_bodyImuAtT_bodyImuMid,
        T_Cam_BodyImu,
        cameraModel,
        pt_Jacobian,
        NullRef(),
        needShiftJacobian ? Ref<Mat26>(shift_Jacobian) : NullRef(),
        T_Cam_BodyImu_Jacobian,
        cameraModel_Jacobian);
    if (!maybeErr.has_value()) {
      return {};
    }
    if (timeColumns) {
      shift.timeColumns(cameraModel, shift_Jacobian, cameraModel_Jacobian);
    }
    if (!isNull(T_bodyImu_world_Jacobian)) {
      T_bodyImu_world_Jacobian << Mat23::Zero(),
          shift_Jacobian.leftCols<3>() * shift.dShift_dRotMid;
    }
    if (!isNull(vel_world_Jacobian)) {
      vel_world_Jacobian = shift.velocityJacobian(shift_Jacobian);
    }
    return maybeErr;
  }

  const VisualFactorHosted visFactor_;
  const RollingShutterData& rsData_;
  const double* extraDtSec_;
};

// (1214a) --point-cam-offset-std-px: a visual factor with a per-(point, camera) constant image offset b added to the
// projection, whitened error sqrtH (proj + b - obs) = inner error + sqrtH b, d/db = sqrtH. Inner: any visual factor
// of N variables; the wrapper's variables are the inner ones followed by b. The name starts with "VisualFactor" on
// purpose (the visual stores are found by name, the point is variable 0 as in every visual factor).
template <class Inner, int N>
struct VisualFactorPointCamOffset {
  VisualFactorPointCamOffset(const Inner& inner, const Mat22& sqrtH_BaseRes)
      : inner_(inner), sqrtH_BaseRes_(sqrtH_BaseRes) {}

  // arguments: the N inner values, b, the N inner Jacobians, b's Jacobian
  template <class... A>
  std::optional<Vec2> operator()(A&&... a) const {
    static_assert(sizeof...(A) == 2 * N + 2, "VisualFactorPointCamOffset: wrong number of arguments");
    auto t = std::forward_as_tuple(std::forward<A>(a)...);
    return call(t, std::make_index_sequence<N>{});
  }

 private:
  template <class T, size_t... I>
  std::optional<Vec2> call(T& t, std::index_sequence<I...>) const {
    const std::optional<Vec2> err = inner_(std::get<I>(t)..., std::get<N + 1 + I>(t)...);
    if (!err.has_value()) {
      return {};
    }
    const Vec2& b = std::get<N>(t);
    Ref<Mat22> b_Jacobian = std::get<2 * N + 1>(t);
    if (!isNull(b_Jacobian)) {
      b_Jacobian = sqrtH_BaseRes_;
    }
    return *err + sqrtH_BaseRes_ * b;
  }

  Inner inner_;
  Mat22 sqrtH_BaseRes_;
};

// (1214a) zero-mean prior of a per-(point, camera) image offset: b / sigma
struct PointCamOffsetPrior {
  explicit PointCamOffsetPrior(double sigmaPx) : invSigma_(1.0 / sigmaPx) {}
  Vec2 operator()(const Vec2& b, Ref<Mat22> b_Jacobian) const {
    if (!isNull(b_Jacobian)) {
      b_Jacobian = invSigma_ * Mat22::Identity();
    }
    return invSigma_ * b;
  }
  double invSigma_;
};

void SingleSessionProblem::addVisualFactor(
    int64_t rigIndex,
    int64_t cameraIndex,
    PointVariable& pointTrackVar,
    const Vec2& projBaseRes,
    const Mat22& sqrtH_BaseRes,
    const SoftLossType& reprojErrorLoss,
    const double* timeShiftSec,
    Point2DVariable* pointCamOffset) {
  const int64_t cameraModelIndex = findOrDie(rigCamToModelIndex_, {rigIndex, cameraIndex});
  const int64_t cameraExtrinsicsIndex = findOrDie(rigCamToExtrIndex_, {rigIndex, cameraIndex});

  // get rig and extrinsic variables
  XR_CHECK_LT(cameraExtrinsicsIndex, Ts_Cam_BodyImu_.size());
  auto& rigVar = findOrDie(inertialPoses_, rigIndex);
  auto& T_Cam_BodyImu_var = Ts_Cam_BodyImu_[cameraExtrinsicsIndex].var;
  auto& camVar = cameraModels_[cameraModelIndex].var;

  small_thing::FactorStoreBase* factorStorePtr;
  int64_t factorIndex;

  if (pointCamOffset != nullptr) { // (1214a)
    if (camVar.value.hasTimeOffset() || camVar.value.isRollingShutter() || timeShiftSec != nullptr) {
      const auto& rsData = findOrDie(rigToRSData_, rigIndex);
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          VisualFactorPointCamOffset<RollingShutterVisualFactor, 5>(
              RollingShutterVisualFactor(projBaseRes, sqrtH_BaseRes, rsData, timeShiftSec), sqrtH_BaseRes),
          reprojErrorLoss,
          pointTrackVar,
          rigVar.T_bodyImu_world,
          T_Cam_BodyImu_var,
          camVar,
          rigVar.vel_world,
          *pointCamOffset);
    } else {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          VisualFactorPointCamOffset<VisualFactor, 4>(VisualFactor(projBaseRes, sqrtH_BaseRes), sqrtH_BaseRes),
          reprojErrorLoss,
          pointTrackVar,
          rigVar.T_bodyImu_world,
          T_Cam_BodyImu_var,
          camVar,
          *pointCamOffset);
    }
  } else if (camVar.value.hasTimeOffset() || camVar.value.isRollingShutter() ||
      timeShiftSec != nullptr) {
    const auto& rsData = findOrDie(rigToRSData_, rigIndex);
    std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
        RollingShutterVisualFactor(projBaseRes, sqrtH_BaseRes, rsData, timeShiftSec),
        reprojErrorLoss, // soft loss (Huber/Cauchy/etc...)
        pointTrackVar,
        rigVar.T_bodyImu_world,
        T_Cam_BodyImu_var,
        camVar,
        rigVar.vel_world);
  } else {
    std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
        VisualFactor(projBaseRes, sqrtH_BaseRes),
        reprojErrorLoss, // soft loss (Huber/Cauchy/etc...)
        pointTrackVar,
        rigVar.T_bodyImu_world,
        T_Cam_BodyImu_var,
        camVar);
  }

  if (verbosity_ == Verbose) {
    Vec2 err;
    bool hasErr = factorStorePtr->unweightedError(factorIndex, err);
    if (hasErr) {
      XR_LOGI("RIG/CAM: [{}, {}], RES: {}", rigIndex, cameraIndex, err);
    }
  }
}

void SingleSessionProblem::addVisualFactor(
    int64_t rigIndex,
    int64_t cameraIndex,
    int64_t pointTrackIndex,
    const Vec2& projBaseRes,
    const Mat22& sqrtH_BaseRes,
    const SoftLossType& reprojErrorLoss,
    const double* timeShiftSec,
    Point2DVariable* pointCamOffset) {
  auto& pointTrackVar = pointTrack(pointTrackIndex);
  const PointHost& host = pointTrack_host(pointTrackIndex);
  if (host.rigIndex < 0) { // world coordinates
    addVisualFactor(
        rigIndex,
        cameraIndex,
        pointTrackVar,
        projBaseRes,
        sqrtH_BaseRes,
        reprojErrorLoss,
        timeShiftSec,
        pointCamOffset);
    return;
  }

  const int64_t cameraModelIndex = findOrDie(rigCamToModelIndex_, {rigIndex, cameraIndex});
  const int64_t cameraExtrinsicsIndex = findOrDie(rigCamToExtrIndex_, {rigIndex, cameraIndex});
  XR_CHECK_LT(cameraExtrinsicsIndex, Ts_Cam_BodyImu_.size());
  auto& rigVar = findOrDie(inertialPoses_, rigIndex);
  auto& T_Cam_BodyImu_var = Ts_Cam_BodyImu_[cameraExtrinsicsIndex].var;
  auto& camVar = cameraModels_[cameraModelIndex].var;
  const bool rollingShutter = camVar.value.hasTimeOffset() || camVar.value.isRollingShutter() ||
      timeShiftSec != nullptr;

  if (pointCamOffset != nullptr) { // (1214a) the same factors with the offset as the last variable
    XR_CHECK(yawKnots_.empty(), "--point-cam-offset-std-px with the yaw-drift knots is not supported");
    if (rigIndex == host.rigIndex) {
      if (rollingShutter) {
        opt_.addFactor(
            VisualFactorPointCamOffset<RollingShutterVisualFactorHostRig, 5>(
                RollingShutterVisualFactorHostRig(
                    projBaseRes,
                    sqrtH_BaseRes,
                    host.inverseDepth,
                    host.R0,
                    findOrDie(rigToRSData_, rigIndex),
                    timeShiftSec),
                sqrtH_BaseRes),
            reprojErrorLoss,
            pointTrackVar,
            rigVar.T_bodyImu_world,
            T_Cam_BodyImu_var,
            camVar,
            rigVar.vel_world,
            *pointCamOffset);
      } else {
        opt_.addFactor(
            VisualFactorPointCamOffset<VisualFactorHostRig, 3>(
                VisualFactorHostRig(projBaseRes, sqrtH_BaseRes, host.inverseDepth, host.R0), sqrtH_BaseRes),
            reprojErrorLoss,
            pointTrackVar,
            T_Cam_BodyImu_var,
            camVar,
            *pointCamOffset);
      }
    } else {
      auto& hostVar = findOrDie(inertialPoses_, host.rigIndex);
      if (rollingShutter) {
        opt_.addFactor(
            VisualFactorPointCamOffset<RollingShutterVisualFactorHosted, 6>(
                RollingShutterVisualFactorHosted(
                    projBaseRes,
                    sqrtH_BaseRes,
                    host.inverseDepth,
                    host.R0,
                    findOrDie(rigToRSData_, rigIndex),
                    timeShiftSec),
                sqrtH_BaseRes),
            reprojErrorLoss,
            pointTrackVar,
            hostVar.T_bodyImu_world,
            rigVar.T_bodyImu_world,
            T_Cam_BodyImu_var,
            camVar,
            rigVar.vel_world,
            *pointCamOffset);
      } else {
        opt_.addFactor(
            VisualFactorPointCamOffset<VisualFactorHosted, 5>(
                VisualFactorHosted(projBaseRes, sqrtH_BaseRes, host.inverseDepth, host.R0), sqrtH_BaseRes),
            reprojErrorLoss,
            pointTrackVar,
            hostVar.T_bodyImu_world,
            rigVar.T_bodyImu_world,
            T_Cam_BodyImu_var,
            camVar,
            *pointCamOffset);
      }
    }
    return;
  }

  if (rigIndex == host.rigIndex) {
    if (rollingShutter) {
      opt_.addFactor(
          RollingShutterVisualFactorHostRig(
              projBaseRes,
              sqrtH_BaseRes,
              host.inverseDepth,
              host.R0,
              findOrDie(rigToRSData_, rigIndex),
              timeShiftSec),
          reprojErrorLoss, // soft loss (Huber/Cauchy/etc...)
          pointTrackVar,
          rigVar.T_bodyImu_world,
          T_Cam_BodyImu_var,
          camVar,
          rigVar.vel_world);
    } else {
      opt_.addFactor(
          VisualFactorHostRig(projBaseRes, sqrtH_BaseRes, host.inverseDepth, host.R0),
          reprojErrorLoss, // soft loss (Huber/Cauchy/etc...)
          pointTrackVar,
          T_Cam_BodyImu_var,
          camVar);
    }
  } else {
    auto& hostVar = findOrDie(inertialPoses_, host.rigIndex);
    // yaw-drift knots: rigs host (A) and observer (B); a plain factor if they are more than one
    // knot interval apart
    const int yawRigA = yawKnots_.empty() ? 0 : findOrDie(yawRigOrder_, host.rigIndex);
    const int yawRigB = yawKnots_.empty() ? 0 : findOrDie(yawRigOrder_, rigIndex);
    const int yawKnot = yawKnots_.empty() ? -1 : yawPath_.knotPairFor(yawRigA, yawRigB);
    const bool yawDrift = yawKnot >= 0;
    if (!yawKnots_.empty() && !yawDrift) {
      yawNumTooLong_++;
    }
    if (rollingShutter) {
      const RollingShutterVisualFactorHosted factor(
          projBaseRes,
          sqrtH_BaseRes,
          host.inverseDepth,
          host.R0,
          findOrDie(rigToRSData_, rigIndex),
          timeShiftSec);
      if (yawDrift) {
        opt_.addFactor(
            YawDrifted<
                RollingShutterVisualFactorHosted, 2, 1, -1, 2, 5, //
                Vec3, SE3, SE3, SE3, CameraModelParam, Vec3>(
                factor, &yawPath_, yawRigA, yawRigB, yawKnot),
            reprojErrorLoss, // soft loss (Huber/Cauchy/etc...)
            pointTrackVar,
            hostVar.T_bodyImu_world,
            rigVar.T_bodyImu_world,
            T_Cam_BodyImu_var,
            camVar,
            rigVar.vel_world,
            yawKnots_[yawKnot],
            yawKnots_[yawKnot + 1]);
      } else {
        opt_.addFactor(
            RollingShutterVisualFactorHosted(factor),
            reprojErrorLoss, // soft loss (Huber/Cauchy/etc...)
            pointTrackVar,
            hostVar.T_bodyImu_world,
            rigVar.T_bodyImu_world,
            T_Cam_BodyImu_var,
            camVar,
            rigVar.vel_world);
      }
    } else {
      const VisualFactorHosted factor(projBaseRes, sqrtH_BaseRes, host.inverseDepth, host.R0);
      if (yawDrift) {
        opt_.addFactor(
            YawDrifted<
                VisualFactorHosted, 2, 1, -1, 2, -1, //
                Vec3, SE3, SE3, SE3, CameraModelParam>(
                factor, &yawPath_, yawRigA, yawRigB, yawKnot),
            reprojErrorLoss, // soft loss (Huber/Cauchy/etc...)
            pointTrackVar,
            hostVar.T_bodyImu_world,
            rigVar.T_bodyImu_world,
            T_Cam_BodyImu_var,
            camVar,
            yawKnots_[yawKnot],
            yawKnots_[yawKnot + 1]);
      } else {
        opt_.addFactor(
            VisualFactorHosted(factor),
            reprojErrorLoss, // soft loss (Huber/Cauchy/etc...)
            pointTrackVar,
            hostVar.T_bodyImu_world,
            rigVar.T_bodyImu_world,
            T_Cam_BodyImu_var,
            camVar);
      }
    }
  }
}

void SingleSessionProblem::addVisualFactorWithBias(
    int64_t rigIndex,
    int64_t cameraIndex,
    PointVariable& pointTrackVar,
    Point2DVariable& detectorBias,
    const Vec2& projBaseRes,
    const Mat22& sqrtH_BaseRes,
    const SoftLossType& reprojErrorLoss) {
  const int64_t cameraModelIndex = findOrDie(rigCamToModelIndex_, {rigIndex, cameraIndex});
  const int64_t cameraExtrinsicsIndex = findOrDie(rigCamToExtrIndex_, {rigIndex, cameraIndex});

  // get rig and extrinsic variables
  XR_CHECK_LT(cameraExtrinsicsIndex, Ts_Cam_BodyImu_.size());
  auto& rigVar = findOrDie(inertialPoses_, rigIndex);
  auto& T_Cam_BodyImu_var = Ts_Cam_BodyImu_[cameraExtrinsicsIndex].var;
  auto& camVar = cameraModels_[cameraModelIndex].var;

  XR_CHECK(
      !camVar.value.isRollingShutter(), "Image Bias not supported for rolling shutter cameras");

  const auto [factorStorePtr, factorIndex] = opt_.addFactor(
      VisualFactor(projBaseRes, sqrtH_BaseRes),
      reprojErrorLoss, // soft loss (Huber/Cauchy/etc...)
      pointTrackVar,
      rigVar.T_bodyImu_world,
      T_Cam_BodyImu_var,
      camVar,
      detectorBias);

  if (verbosity_ == Verbose) {
    auto err = factorStorePtr->rawError(factorIndex);
    if (err.has_value()) {
      XR_LOGI("RIG/CAM: [{}, {}], RES: {}", rigIndex, cameraIndex, err.value());
    }
  }
}

// ---- (1214a) per-(point, camera) image offsets ---------------------------------------------------
int64_t SingleSessionProblem::pointCamOffset_addNew(int64_t trackIndex, int cameraIndex, int kind, double sigmaPx) {
  XR_CHECK(sigmaPx > 0.0, "point-cam offset: sigma must be > 0");
  auto& var = pointCamOffsets_.emplace_back(Vec2::Zero());
  PointCamOffsetInfo info;
  info.trackIndex = trackIndex;
  info.cameraIndex = cameraIndex;
  info.kind = kind;
  info.sigmaPx = sigmaPx;
  pointCamOffsetInfo_.push_back(info);
  opt_.addFactor(PointCamOffsetPrior(sigmaPx), var);
  return int64_t(pointCamOffsets_.size()) - 1;
}

void SingleSessionProblem::registerPointCamOffsetVariables() {
  for (auto& v : pointCamOffsets_) {
    opt_.registerVariable(v);
  }
}

int64_t SingleSessionProblem::writePointCamOffsets(
    const std::vector<int64_t>& trackPointId,
    std::ostream& os) const {
  os << "point_id,camera,kind,n_rows,sigma_px,bu,bv\n";
  for (size_t i = 0; i < pointCamOffsets_.size(); i++) {
    const auto& in = pointCamOffsetInfo_[i];
    const Vec2& b = pointCamOffsets_[i].value;
    const int64_t pid = in.trackIndex >= 0 && in.trackIndex < int64_t(trackPointId.size())
        ? trackPointId[in.trackIndex]
        : in.trackIndex;
    os << fmt::format(
        "{},{},{},{},{:.6g},{:.6f},{:.6f}\n", pid, in.cameraIndex, in.kind, in.numRows, in.sigmaPx, b.x(), b.y());
  }
  return int64_t(pointCamOffsets_.size());
}

void SingleSessionProblem::logPointCamOffsets(const std::string& label) const {
  if (pointCamOffsets_.empty()) {
    return;
  }
  // per (camera, kind): n, rms bu, rms bv, mean (bu, bv), prior cost (0.5 |b / sigma|^2)
  std::map<std::pair<int, int>, std::array<double, 6>> acc;
  double priorCost = 0.0;
  for (size_t i = 0; i < pointCamOffsets_.size(); i++) {
    const auto& in = pointCamOffsetInfo_[i];
    const Vec2& b = pointCamOffsets_[i].value;
    auto& a = acc[{in.cameraIndex, in.kind}];
    a[0] += 1.0;
    a[1] += b.x() * b.x();
    a[2] += b.y() * b.y();
    a[3] += b.x();
    a[4] += b.y();
    a[5] += 0.5 * b.squaredNorm() / (in.sigmaPx * in.sigmaPx);
    priorCost += 0.5 * b.squaredNorm() / (in.sigmaPx * in.sigmaPx);
  }
  XR_LOGI("(1214a) point-cam offsets ({}): {} variables, prior cost {:.6g}", label, pointCamOffsets_.size(), priorCost);
  for (const auto& [ck, a] : acc) {
    XR_LOGI(
        "(1214a)   camera {} {}: n {}, rms bu {:.4f} bv {:.4f} px, mean ({:+.4f}, {:+.4f}) px, prior cost {:.6g}",
        ck.first,
        ck.second == 0 ? "corner" : "photometric",
        int64_t(a[0]),
        std::sqrt(a[1] / a[0]),
        std::sqrt(a[2] / a[0]),
        a[3] / a[0],
        a[4] / a[0],
        a[5]);
  }
}

// ---- --dump-visual-motion (diagnostics, 1211l) ------------------------------------------------
namespace {

using DumpPtVar = small_thing::Variable<Vec3>; // (also the rig velocity)
using DumpPoseVar = small_thing::Variable<SE3>;
using DumpCamVar = small_thing::Variable<CameraModelParam>;
using DumpKnotVar = small_thing::Variable<Vec<4>>;
template <class F, class... V>
using DumpStore = small_thing::FactorStore<F, false, SoftLossType, V...>;
using DumpYawRS = YawDrifted<
    RollingShutterVisualFactorHosted, 2, 1, -1, 2, 5, //
    Vec3, SE3, SE3, SE3, CameraModelParam, Vec3>;
using DumpYawGS = YawDrifted<
    VisualFactorHosted, 2, 1, -1, 2, -1, //
    Vec3, SE3, SE3, SE3, CameraModelParam>;

// a factor's value at the variables' current values (as FactorStore::rawError)
template <class F, class Tuple>
std::optional<Vec2> dumpEval(const F& f, const Tuple& vars) {
  return std::apply(
      [&](auto*... v) { return f(v->value..., ((void)v, small_thing::NullRef())...); }, vars);
}

// the time shift of a rolling-shutter visual factor (RollingShutterVisualFactor,
// RollingShutterShift): dt = row term + offset term + extra term, in the factor's expression
struct DumpTimeShift {
  double rowTerm = 0.0, offsetTerm = 0.0, extraTerm = 0.0, dt = 0.0;
};
DumpTimeShift
dumpTimeShift(double imageRow, const CameraModelParam& cameraModel, const double* extraDtSec) {
  DumpTimeShift s;
  const double timeParamFactor = imageRow / cameraModel.imageHeight() - 0.5;
  s.rowTerm = cameraModel.readoutTimeSec() * timeParamFactor;
  s.offsetTerm = -cameraModel.timeOffsetSec_Dev_Camera();
  s.extraTerm = extraDtSec != nullptr ? *extraDtSec : 0.0;
  s.dt = cameraModel.readoutTimeSec() * timeParamFactor - cameraModel.timeOffsetSec_Dev_Camera() +
      (extraDtSec != nullptr ? *extraDtSec : 0.0);
  return s;
}

} // namespace

int64_t SingleSessionProblem::dumpVisualMotion(
    const small_thing::Optimizer& opt,
    const std::vector<int64_t>& trackPointId,
    std::ostream& os) const {
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr double kEpsSec = 1e-5; // central difference of the time shift
  const Mat22 I = Mat22::Identity();
  std::unordered_map<const small_thing::VarBase*, int64_t> rigOfPose;
  for (const auto& [r, rig] : inertialPoses_) {
    rigOfPose[&rig.T_bodyImu_world] = r;
  }
  std::unordered_map<const small_thing::VarBase*, int> sensorOfCam;
  for (const auto& c : cameraModels_) {
    sensorOfCam[&c.var] = c.sensorIndex;
  }
  const RollingShutterData* noRs = nullptr;
  auto rsDataOf = [&](int64_t rig) {
    const auto it = rigToRSData_.find(rig);
    return it == rigToRSData_.end() ? noRs : &it->second;
  };

  int64_t nRows = 0;
  // one row. pix0(): the pixel residual (whitening I) of the factor itself; pixAt(extra): the same
  // with the factor's time model (or, global shutter, the rolling-shutter counterpart) and the
  // extra time shift *extra; extra0: the factor's own extra shift (nullptr: none)
  auto emitRow = [&](const auto& store,
                     int64_t i,
                     const DumpPtVar* ptVar,
                     const DumpPoseVar* obsPoseVar, // nullptr: the host rig (no pose variable)
                     const DumpCamVar* camVar,
                     const Vec2& obs,
                     const Mat22& sqrtH,
                     const double* extra0,
                     bool rs,
                     bool yaw,
                     auto&& pix0,
                     auto&& pixAt) {
    const int64_t track = ptVar - pointTracks_.data();
    const int64_t hostRig =
        track >= 0 && track < int64_t(pointHosts_.size()) ? pointHosts_[track].rigIndex : -1;
    const int64_t rig = obsPoseVar != nullptr ? findOrDie(rigOfPose, obsPoseVar) : hostRig;
    const auto itPose = inertialPoses_.find(rig);
    const double tSec = itPose == inertialPoses_.end() ? kNaN : static_cast<double>(itPose->second.timestampUs) * 1e-6;
    const auto itCam = sensorOfCam.find(camVar);
    const int cam = itCam == sensorOfCam.end() ? -1 : itCam->second;
    const CameraModelParam& cameraModel = camVar->value;

    Vec2 res(kNaN, kNaN), vel(kNaN, kNaN), white(kNaN, kNaN);
    const auto w = store.rawError(i);
    double rho1 = kNaN;
    if (w.has_value()) {
      white = *w;
      rho1 = store.getLoss(i).jet2(white.squaredNorm()).second;
    }
    const auto cost = store.singleCost(i);
    DumpTimeShift shift;
    try {
      const auto r0 = pix0();
      if (r0.has_value()) {
        res = *r0;
      }
      if (rs) {
        shift = dumpTimeShift(obs.y(), cameraModel, extra0);
      }
      const double base = extra0 != nullptr ? *extra0 : 0.0;
      const double sP = base + kEpsSec, sM = base - kEpsSec;
      const auto rP = pixAt(&sP);
      const auto rM = pixAt(&sM);
      if (rP.has_value() && rM.has_value()) {
        vel = (*rP - *rM) /
            (dumpTimeShift(obs.y(), cameraModel, &sP).dt - dumpTimeShift(obs.y(), cameraModel, &sM).dt);
      }
    } catch (const std::exception&) { // (RollingShutterData::getEstimate out of range)
    }
    // (1211n) the point in world coordinates (its host composed with the host rig's pose)
    const Vec3 ptW = track >= 0 && track < int64_t(pointTracks_.size()) ? pointTrack_world(track) : Vec3(kNaN, kNaN, kNaN);
    os << fmt::format(
        "{},{},{},{},{:.6f},{},{},{},{:.6f},{:.6f},{:.6f},{:.6f},{:.9g},{:.9g},{:.9g},{:.9g},"
        "{:.9g},{:.9g},{:.9g},{:.9g},{:.9g},{:.9g},{},{:.9g},{:.9g},{:.9g},{:.9g},{:.9g},{:.9g},"
        "{:.12g},{:.12g},{:.12g}\n",
        track >= 0 && track < int64_t(trackPointId.size()) ? trackPointId[track] : -1,
        track,
        rig,
        hostRig,
        tSec,
        cam,
        rs ? 1 : 0,
        yaw ? 1 : 0,
        obs.x(),
        obs.y(),
        obs.x() + res.x(),
        obs.y() + res.y(),
        res.x(),
        res.y(),
        vel.x(),
        vel.y(),
        shift.dt,
        shift.rowTerm,
        shift.offsetTerm,
        shift.extraTerm,
        cost.has_value() ? *cost : kNaN,
        rho1,
        cameraModel.imageHeight(),
        white.x(),
        white.y(),
        sqrtH(0, 0),
        sqrtH(0, 1),
        sqrtH(1, 0),
        sqrtH(1, 1),
        ptW.x(),
        ptW.y(),
        ptW.z());
    nRows++;
  };

  // (global shutter: pixAt is the rolling-shutter counterpart on the observing rig's inertial
  // motion data and velocity variable, nullopt if the rig has no motion data)
  auto velOf = [&](int64_t rig) -> const Vec3& { return findOrDie(inertialPoses_, rig).vel_world.value; };

  for (const auto& [tid, storePtr] : opt.factorStores.stores) {
    const small_thing::FactorStoreBase* base = storePtr.get();
    if (base->role() != small_thing::FactorStoreBase::kRoleNormal) {
      continue;
    }
    const std::string name = base->name();
    if (name.find("visual_inertial_ba::VisualFactor") == std::string::npos &&
        name.find("visual_inertial_ba::RollingShutterVisualFactor") == std::string::npos) {
      continue;
    }
    const int64_t before = nRows;
    if (const auto* s = dynamic_cast<const DumpStore<VisualFactor, DumpPtVar, DumpPoseVar, DumpPoseVar, DumpCamVar>*>(base)) {
      for (int64_t i = 0; i < int64_t(s->boundFactors.size()); i++) {
        const auto& f = std::get<0>(s->boundFactors[i]);
        const auto& v = std::get<1>(s->boundFactors[i]);
        const int64_t rig = findOrDie(rigOfPose, std::get<1>(v));
        emitRow(
            *s, i, std::get<0>(v), std::get<1>(v), std::get<3>(v), f.observedPixel(), f.sqrtH(),
            nullptr, false, false,
            [&] { return dumpEval(VisualFactor(f.observedPixel(), I), v); },
            [&](const double* sh) -> std::optional<Vec2> {
              const RollingShutterData* rsd = rsDataOf(rig);
              if (rsd == nullptr) {
                return {};
              }
              return RollingShutterVisualFactor(f.observedPixel(), I, *rsd, sh)(
                  std::get<0>(v)->value, std::get<1>(v)->value, std::get<2>(v)->value,
                  std::get<3>(v)->value, velOf(rig), small_thing::NullRef(), small_thing::NullRef(),
                  small_thing::NullRef(), small_thing::NullRef(), small_thing::NullRef());
            });
      }
    } else if (const auto* s = dynamic_cast<const DumpStore<RollingShutterVisualFactor, DumpPtVar, DumpPoseVar, DumpPoseVar, DumpCamVar, DumpPtVar>*>(base)) {
      for (int64_t i = 0; i < int64_t(s->boundFactors.size()); i++) {
        const auto& f = std::get<0>(s->boundFactors[i]);
        const auto& v = std::get<1>(s->boundFactors[i]);
        const Vec2& obs = f.visFactor_.observedPixel();
        auto pixAt = [&](const double* sh) {
          return dumpEval(RollingShutterVisualFactor(obs, I, f.rsData_, sh), v);
        };
        emitRow(
            *s, i, std::get<0>(v), std::get<1>(v), std::get<3>(v), obs, f.visFactor_.sqrtH(),
            f.extraDtSec_, true, false, [&] { return pixAt(f.extraDtSec_); }, pixAt);
      }
    } else if (const auto* s = dynamic_cast<const DumpStore<VisualFactorHostRig, DumpPtVar, DumpPoseVar, DumpCamVar>*>(base)) {
      for (int64_t i = 0; i < int64_t(s->boundFactors.size()); i++) {
        const auto& f = std::get<0>(s->boundFactors[i]);
        const auto& v = std::get<1>(s->boundFactors[i]);
        const int64_t track = std::get<0>(v) - pointTracks_.data();
        const int64_t rig = pointHosts_.at(track).rigIndex;
        const Vec2& obs = f.observedPixel();
        emitRow(
            *s, i, std::get<0>(v), nullptr, std::get<2>(v), obs, f.sqrtH(), nullptr, false, false,
            [&] { return dumpEval(VisualFactorHostRig(obs, I, f.inverseDepth(), f.R0()), v); },
            [&](const double* sh) -> std::optional<Vec2> {
              const RollingShutterData* rsd = rsDataOf(rig);
              if (rsd == nullptr) {
                return {};
              }
              return RollingShutterVisualFactorHostRig(obs, I, f.inverseDepth(), f.R0(), *rsd, sh)(
                  std::get<0>(v)->value, findOrDie(inertialPoses_, rig).T_bodyImu_world.value,
                  std::get<1>(v)->value, std::get<2>(v)->value, velOf(rig), small_thing::NullRef(),
                  small_thing::NullRef(), small_thing::NullRef(), small_thing::NullRef(),
                  small_thing::NullRef());
            });
      }
    } else if (const auto* s = dynamic_cast<const DumpStore<RollingShutterVisualFactorHostRig, DumpPtVar, DumpPoseVar, DumpPoseVar, DumpCamVar, DumpPtVar>*>(base)) {
      for (int64_t i = 0; i < int64_t(s->boundFactors.size()); i++) {
        const auto& f = std::get<0>(s->boundFactors[i]);
        const auto& v = std::get<1>(s->boundFactors[i]);
        const auto& vf = f.visFactor_;
        const Vec2& obs = vf.observedPixel();
        auto pixAt = [&](const double* sh) {
          return dumpEval(
              RollingShutterVisualFactorHostRig(obs, I, vf.inverseDepth(), vf.R0(), f.rsData_, sh), v);
        };
        emitRow(
            *s, i, std::get<0>(v), std::get<1>(v), std::get<3>(v), obs, vf.sqrtH(), f.extraDtSec_,
            true, false, [&] { return pixAt(f.extraDtSec_); }, pixAt);
      }
    } else if (const auto* s = dynamic_cast<const DumpStore<VisualFactorHosted, DumpPtVar, DumpPoseVar, DumpPoseVar, DumpPoseVar, DumpCamVar>*>(base)) {
      for (int64_t i = 0; i < int64_t(s->boundFactors.size()); i++) {
        const auto& f = std::get<0>(s->boundFactors[i]);
        const auto& v = std::get<1>(s->boundFactors[i]);
        const int64_t rig = findOrDie(rigOfPose, std::get<2>(v));
        const Vec2& obs = f.observedPixel();
        emitRow(
            *s, i, std::get<0>(v), std::get<2>(v), std::get<4>(v), obs, f.sqrtH(), nullptr, false,
            false,
            [&] { return dumpEval(VisualFactorHosted(obs, I, f.inverseDepth(), f.R0()), v); },
            [&](const double* sh) -> std::optional<Vec2> {
              const RollingShutterData* rsd = rsDataOf(rig);
              if (rsd == nullptr) {
                return {};
              }
              return RollingShutterVisualFactorHosted(obs, I, f.inverseDepth(), f.R0(), *rsd, sh)(
                  std::get<0>(v)->value, std::get<1>(v)->value, std::get<2>(v)->value,
                  std::get<3>(v)->value, std::get<4>(v)->value, velOf(rig), small_thing::NullRef(),
                  small_thing::NullRef(), small_thing::NullRef(), small_thing::NullRef(),
                  small_thing::NullRef(), small_thing::NullRef());
            });
      }
    } else if (const auto* s = dynamic_cast<const DumpStore<RollingShutterVisualFactorHosted, DumpPtVar, DumpPoseVar, DumpPoseVar, DumpPoseVar, DumpCamVar, DumpPtVar>*>(base)) {
      for (int64_t i = 0; i < int64_t(s->boundFactors.size()); i++) {
        const auto& f = std::get<0>(s->boundFactors[i]);
        const auto& v = std::get<1>(s->boundFactors[i]);
        const auto& vf = f.visFactor_;
        const Vec2& obs = vf.observedPixel();
        auto pixAt = [&](const double* sh) {
          return dumpEval(
              RollingShutterVisualFactorHosted(obs, I, vf.inverseDepth(), vf.R0(), f.rsData_, sh), v);
        };
        emitRow(
            *s, i, std::get<0>(v), std::get<2>(v), std::get<4>(v), obs, vf.sqrtH(), f.extraDtSec_,
            true, false, [&] { return pixAt(f.extraDtSec_); }, pixAt);
      }
    } else if (const auto* s = dynamic_cast<const DumpStore<DumpYawRS, DumpPtVar, DumpPoseVar, DumpPoseVar, DumpPoseVar, DumpCamVar, DumpPtVar, DumpKnotVar, DumpKnotVar>*>(base)) {
      for (int64_t i = 0; i < int64_t(s->boundFactors.size()); i++) {
        const auto& f = std::get<0>(s->boundFactors[i]);
        const auto& v = std::get<1>(s->boundFactors[i]);
        const auto& b = f.base();
        const auto& vf = b.visFactor_;
        const Vec2& obs = vf.observedPixel();
        auto pixAt = [&](const double* sh) {
          return dumpEval(
              f.withBase(RollingShutterVisualFactorHosted(
                  obs, I, vf.inverseDepth(), vf.R0(), b.rsData_, sh)),
              v);
        };
        emitRow(
            *s, i, std::get<0>(v), std::get<2>(v), std::get<4>(v), obs, vf.sqrtH(), b.extraDtSec_,
            true, true, [&] { return pixAt(b.extraDtSec_); }, pixAt);
      }
    } else if (const auto* s = dynamic_cast<const DumpStore<DumpYawGS, DumpPtVar, DumpPoseVar, DumpPoseVar, DumpPoseVar, DumpCamVar, DumpKnotVar, DumpKnotVar>*>(base)) {
      for (int64_t i = 0; i < int64_t(s->boundFactors.size()); i++) {
        const auto& f = std::get<0>(s->boundFactors[i]);
        const auto& v = std::get<1>(s->boundFactors[i]);
        const auto& b = f.base();
        const int64_t rig = findOrDie(rigOfPose, std::get<2>(v));
        const Vec2& obs = b.observedPixel();
        emitRow(
            *s, i, std::get<0>(v), std::get<2>(v), std::get<4>(v), obs, b.sqrtH(), nullptr, false,
            true,
            [&] {
              return dumpEval(f.withBase(VisualFactorHosted(obs, I, b.inverseDepth(), b.R0())), v);
            },
            // (the image velocity without the yaw drift: the rolling-shutter counterpart of the
            // undrifted factor)
            [&](const double* sh) -> std::optional<Vec2> {
              const RollingShutterData* rsd = rsDataOf(rig);
              if (rsd == nullptr) {
                return {};
              }
              return RollingShutterVisualFactorHosted(obs, I, b.inverseDepth(), b.R0(), *rsd, sh)(
                  std::get<0>(v)->value, std::get<1>(v)->value, std::get<2>(v)->value,
                  std::get<3>(v)->value, std::get<4>(v)->value, velOf(rig), small_thing::NullRef(),
                  small_thing::NullRef(), small_thing::NullRef(), small_thing::NullRef(),
                  small_thing::NullRef(), small_thing::NullRef());
            });
      }
    } else {
      XR_LOGW(
          "--dump-visual-motion: visual factor store of an unknown type, {} factors not dumped: {}",
          base->numCosts(),
          name);
    }
    if (nRows - before != base->numCosts() && nRows > before) {
      XR_LOGW("--dump-visual-motion: {} rows for {} factors of {}", nRows - before, base->numCosts(), name);
    }
  }
  return nRows;
}

SE3 SingleSessionProblem::T_bodyImu_world_atImageRow(
    int64_t rigIndex,
    int cameraIndex,
    float imageRow) const {
  const auto& rigVar = inertialPose(rigIndex);
  const auto& camVar = cameraModel(rigIndex, cameraIndex).var;
  if (camVar.value.isRollingShutter() || camVar.value.hasTimeOffset()) {
    const auto& cameraModel = camVar.value;
    const double timeParamFactor = imageRow / cameraModel.imageHeight() - 0.5;
    const double dtSec =
        cameraModel.readoutTimeSec() * timeParamFactor - cameraModel.timeOffsetSec_Dev_Camera();

    const auto& rsData = findOrDie(rigToRSData_, rigIndex);
    const RollingShutterEstimate shiftedEst = rsData.getEstimate(
        dtSec,
        rigVar.vel_world.value,
        rigVar.T_bodyImu_world.value.inverse(),
        /* needVelocities = */ false);
    return shiftedEst.T_midImu_imuAtT.inverse() * rigVar.T_bodyImu_world.value;
  }

  return rigVar.T_bodyImu_world.value;
}

} // namespace visual_inertial_ba
