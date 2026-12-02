/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <viba/common/Enumerate.h>
#include <viba/problem/InertialFactor.h>
#include <viba/problem/SingleSessionProblem.h>
#include <viba/problem/YawDrift.h>

#include <logging/Checks.h>
#define DEFAULT_LOG_CHANNEL "ViBa::InertialFactor"
#include <logging/Log.h>

namespace visual_inertial_ba {

// Note: don't put in anonymous namespace so we can find the factors via introspection
// @lint-ignore-every CLANGTIDY facebook-hte-ShadowingClass
struct InertialFactor {
  // earthRateWorld: angular velocity of the (Earth-fixed) world frame with respect to inertial
  // space, in world coordinates [rad/s]. The gyroscope measures the rotation of the body with
  // respect to inertial space: R_prev_next(measured) = R_prevImu_world * exp(earthRate * dt) *
  // R_world_nextImu.
  explicit InertialFactor(
      const PreIntegrationData& preintegrationData,
      const Vec3& earthRateWorld = Vec3::Zero())
      : preintegrationData_(preintegrationData),
        R_earth_(SO3::exp(earthRateWorld * preintegrationData.rvp.dtSec)) {}

  Vec9 operator()(
      const ImuCalibParam& calib,
      const SE3& prev_T_imu_world,
      const Vec3& prev_vel_world,
      const SE3& next_T_imu_world,
      const Vec3& next_vel_world,
      const GravityData& gravityWorld,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_imu_world_Jacobian,
      Ref<Mat93> prev_vel_world_Jacobian,
      Ref<Mat96> next_T_imu_world_Jacobian,
      Ref<Mat93> next_vel_world_Jacobian,
      Ref<Mat92> gravityWorld_Jacobian) const {
    // imu calib when preintegration was computed
    const int preintErrorSize = calib.jacInd->getErrorStateSize();
    const double deltaTimeSec = preintegrationData_.rvp.dtSec;

    // compute correction as consequence of variation in calibration
    // estimate from printegration: (calib - preintegationEvaluationCalib)
    Map<VecX> deltaCalib((double*)alloca(sizeof(double) * preintErrorSize), preintErrorSize);
    calib.boxMinus(preintegrationData_.calibEvalPoint, deltaCalib);
    const Vec9 preintCorrection = preintegrationData_.J * deltaCalib;

    // rotation error. The rotation rows of the preintegration's Jacobian are for a perturbation on
    // the LEFT of the preintegrated rotation, R_new = exp(J d) R (combineJacs, integrate and
    // dRvp_dEndTime in lib/motion/preintegration), so R_new^-1 = exp(-R^-1 J d) R^-1. Applying
    // J d itself here (as the code did until 2026-12-02) is R_new = R exp(J d): the same size of
    // correction in the wrong frame, wrong by (I - R^T) J d, which is of the order of the
    // correction when the body turns by tens of degrees between two key rigs (1.6 s key rigs).
    // See docs/preintegration_rotation_frame.md.
    const Vec3 rotCorrection = preintegrationData_.rvp.R.inverse() * preintCorrection.head<3>();
    const SO3 R_rotCorrection = SO3::exp(-rotCorrection);
    const SO3 corrected_R_ImuNext_ImuPrev = R_rotCorrection * preintegrationData_.rvp.R.inverse();
    const SO3 R_rotErr = corrected_R_ImuNext_ImuPrev * prev_T_imu_world.so3() * R_earth_ *
        next_T_imu_world.so3().inverse();
    const Vec3 logRotErr = -R_rotErr.log();

    // velocity error and related jacobians
    const Vec3 deltaVelocity_world_est =
        next_vel_world - prev_vel_world - gravityWorld.vec * deltaTimeSec;
    const Vec3 deltaVelocity_prevImu_est = prev_T_imu_world.so3() * deltaVelocity_world_est;
    const Vec3 velErr =
        preintegrationData_.rvp.dV - deltaVelocity_prevImu_est + preintCorrection.segment<3>(3);

    // position error and related jacobians
    const SO3 R_prevImu_nextImu = prev_T_imu_world.so3() * next_T_imu_world.so3().inverse();
    const Vec3 deltaPosition_prevImu_est = prev_T_imu_world.translation() //
        - R_prevImu_nextImu * next_T_imu_world.translation() //
        - prev_T_imu_world.so3() *
            (prev_vel_world * deltaTimeSec +
             gravityWorld.vec * (0.5 * deltaTimeSec * deltaTimeSec));
    const Vec3 posErr =
        preintegrationData_.rvp.dP - deltaPosition_prevImu_est + preintCorrection.segment<3>(6);

    const Mat33 dLogRotErr_dLeftRotError = SO3::leftJacobianInverse(-logRotErr);

    // clang-format off
    if (!isNull(prev_T_imu_world_Jacobian)) {
      prev_T_imu_world_Jacobian <<                                                         //
        Mat33::Zero(),      -dLogRotErr_dLeftRotError * corrected_R_ImuNext_ImuPrev.Adj(), //
        Mat33::Zero(),      -SO3::hat(-deltaVelocity_prevImu_est),                         //
        -Mat33::Identity(), -SO3::hat(-deltaPosition_prevImu_est);
    }
    if (!isNull(prev_vel_world_Jacobian)) {
      const Mat33 dPrevImuPt_dWorldPt = prev_T_imu_world.so3().matrix();
      prev_vel_world_Jacobian <<            //
        Mat33::Zero(),                      //
        dPrevImuPt_dWorldPt,                //
        dPrevImuPt_dWorldPt * deltaTimeSec;
    }
    if (!isNull(next_T_imu_world_Jacobian)) {
      next_T_imu_world_Jacobian <<                                //
        Mat33::Zero(), dLogRotErr_dLeftRotError * R_rotErr.Adj(), //
        Mat36::Zero(),                                            //
        R_prevImu_nextImu.matrix(), Mat33::Zero();
    }
    if (!isNull(next_vel_world_Jacobian)) {
      next_vel_world_Jacobian <<          //
        Mat33::Zero(),                    //
        -prev_T_imu_world.so3().matrix(), //
        Mat33::Zero();
    }
    if (!isNull(gravityWorld_Jacobian)) {
      Mat32 dVel_dG = deltaTimeSec * prev_T_imu_world.so3().matrix() *
          small_thing::S2::ortho(gravityWorld.vec).transpose();
      gravityWorld_Jacobian <<          //
        Mat32::Zero(),                  //
        dVel_dG,                        //
        dVel_dG * (0.5 * deltaTimeSec);
    }
    // clang-format on
    if (!isNull(calib_Jacobian)) {
      // exp(-(c + dc)) = exp(-Jl(-c) dc) exp(-c) with c = rotCorrection, dc = R^-1 J dd: R_rotErr
      // is perturbed on the left by -Jl(-c) R^-1 J dd, and logRotErr = -log(R_rotErr) moves by
      // Jl^-1(log R_rotErr) Jl(-c) R^-1 J dd (exact for any size of c)
      const Mat33 dLogRotErr_dResidualCorrection =
          dLogRotErr_dLeftRotError * SO3::leftJacobian(-rotCorrection) *
          preintegrationData_.rvp.R.inverse().matrix();
      const int calibErrorSize = calib.estOpts->errorStateSize();
      XR_CHECK_EQ(calib_Jacobian.cols(), calibErrorSize);

      // if optimizing a subset of the preint's parameters, extract the sub-Jacobian
      const auto& calibJac = preintegrationData_.J;
      XR_CHECK_EQ(calibErrorSize, calibJac.cols());

      calib_Jacobian << dLogRotErr_dResidualCorrection * calibJac.topRows<3>(),
          calibJac.bottomRows<6>();
    }
    Vec9 rotVelPosError;
    rotVelPosError << logRotErr, velErr, posErr;
    return rotVelPosError;
  }

 private:
  const PreIntegrationData& preintegrationData_;
  SO3 R_earth_;
};

// Inertial factor with gravity as a function of time: the gravity of the factor is the linear
// interpolation of two knots (free vectors), at the factor's mid time.
// (the name starts as InertialFactor's so that the histograms pick these factors up)
struct InertialFactorGravityKnots {
  InertialFactorGravityKnots(
      const PreIntegrationData& preintegrationData,
      double alpha,
      const Vec3& earthRateWorld)
      : inertialFactor_(preintegrationData, earthRateWorld),
        alpha_(alpha),
        deltaTimeSec_(preintegrationData.rvp.dtSec) {}

  Vec9 operator()(
      const ImuCalibParam& calib,
      const SE3& prev_T_imu_world,
      const Vec3& prev_vel_world,
      const SE3& next_T_imu_world,
      const Vec3& next_vel_world,
      const Vec3& gravityPrevKnot,
      const Vec3& gravityNextKnot,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_imu_world_Jacobian,
      Ref<Mat93> prev_vel_world_Jacobian,
      Ref<Mat96> next_T_imu_world_Jacobian,
      Ref<Mat93> next_vel_world_Jacobian,
      Ref<Mat93> gravityPrevKnot_Jacobian,
      Ref<Mat93> gravityNextKnot_Jacobian) const {
    const Vec3 gravity = (1.0 - alpha_) * gravityPrevKnot + alpha_ * gravityNextKnot;
    const GravityData gravityWorld{.radius = gravity.norm(), .vec = gravity};
    const Vec9 rotVelPosError = inertialFactor_(
        calib,
        prev_T_imu_world,
        prev_vel_world,
        next_T_imu_world,
        next_vel_world,
        gravityWorld,
        calib_Jacobian,
        prev_T_imu_world_Jacobian,
        prev_vel_world_Jacobian,
        next_T_imu_world_Jacobian,
        next_vel_world_Jacobian,
        NullRef());
    if (!isNull(gravityPrevKnot_Jacobian) || !isNull(gravityNextKnot_Jacobian)) {
      // derivative with respect to the (unconstrained) gravity vector
      const Mat33 dVel_dG = deltaTimeSec_ * prev_T_imu_world.so3().matrix();
      Mat93 dErr_dG;
      dErr_dG << Mat33::Zero(), dVel_dG, dVel_dG * (0.5 * deltaTimeSec_);
      if (!isNull(gravityPrevKnot_Jacobian)) {
        gravityPrevKnot_Jacobian = (1.0 - alpha_) * dErr_dG;
      }
      if (!isNull(gravityNextKnot_Jacobian)) {
        gravityNextKnot_Jacobian = alpha_ * dErr_dG;
      }
    }
    return rotVelPosError;
  }

 private:
  InertialFactor inertialFactor_;
  double alpha_;
  double deltaTimeSec_;
};

// Inertial factor with the scale of the IMU's metric as a function of time: the factor's scale s is
// the linear interpolation of two knots at its mid time, and multiplies gravity and the integrated
// accelerometer signal together:
//   velErr = s * (dV + correction) - R_prev * (next_vel - prev_vel - s * g * dt)
//   posErr = s * (dP + correction) - [p_prev - R_prev_next * p_next - R_prev * (prev_vel * dt + s * g * dt^2 / 2)]
// With M = dV + correction and E = R_prev * (...) the plain factor evaluated with gravity s * g
// returns M - E; here s * M - E = (M - E) + (s - 1) * M. The Jacobians of poses and velocities are
// those of the plain factor, the calibration ones are multiplied by s.
// (the name starts as InertialFactor's so that the histograms pick these factors up)
struct InertialFactorScaleKnots {
  InertialFactorScaleKnots(
      const PreIntegrationData& preintegrationData,
      double alpha,
      const Vec3& nominalGravityWorld,
      const Vec3& earthRateWorld,
      const bool* active = nullptr)
      : inertialFactor_(preintegrationData, earthRateWorld),
        alpha_(alpha),
        deltaTimeSec_(preintegrationData.rvp.dtSec),
        nominalGravityWorld_(nominalGravityWorld),
        active_(active) {}

  Vec9 operator()(
      const ImuCalibParam& calib,
      const SE3& prev_T_imu_world,
      const Vec3& prev_vel_world,
      const SE3& next_T_imu_world,
      const Vec3& next_vel_world,
      const Vec<1>& scalePrevKnot,
      const Vec<1>& scaleNextKnot,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_imu_world_Jacobian,
      Ref<Mat93> prev_vel_world_Jacobian,
      Ref<Mat96> next_T_imu_world_Jacobian,
      Ref<Mat93> next_vel_world_Jacobian,
      Ref<Vec9> scalePrevKnot_Jacobian,
      Ref<Vec9> scaleNextKnot_Jacobian) const {
    // (not active: the plain factor; the knots are then held by their priors alone)
    const bool active = active_ == nullptr || *active_;
    const double s = active ? (1.0 - alpha_) * scalePrevKnot[0] + alpha_ * scaleNextKnot[0] : 1.0;
    const Vec3 gravity = s * nominalGravityWorld_;
    const GravityData gravityWorld{.radius = gravity.norm(), .vec = gravity};
    Vec9 rotVelPosError = inertialFactor_(
        calib,
        prev_T_imu_world,
        prev_vel_world,
        next_T_imu_world,
        next_vel_world,
        gravityWorld,
        calib_Jacobian,
        prev_T_imu_world_Jacobian,
        prev_vel_world_Jacobian,
        next_T_imu_world_Jacobian,
        next_vel_world_Jacobian,
        NullRef());

    // the estimated increments E (as in the plain factor), to get M = error + E
    const SO3& R_prev = prev_T_imu_world.so3();
    const Vec3 velE = R_prev * (next_vel_world - prev_vel_world - gravity * deltaTimeSec_);
    const SO3 R_prevImu_nextImu = R_prev * next_T_imu_world.so3().inverse();
    const Vec3 posE = prev_T_imu_world.translation() -
        R_prevImu_nextImu * next_T_imu_world.translation() -
        R_prev *
            (prev_vel_world * deltaTimeSec_ + gravity * (0.5 * deltaTimeSec_ * deltaTimeSec_));
    const Vec3 velM = rotVelPosError.segment<3>(3) + velE;
    const Vec3 posM = rotVelPosError.segment<3>(6) + posE;
    rotVelPosError.segment<3>(3) += (s - 1.0) * velM;
    rotVelPosError.segment<3>(6) += (s - 1.0) * posM;

    if (!isNull(calib_Jacobian)) {
      calib_Jacobian.bottomRows(6) *= s;
    }
    if (!isNull(scalePrevKnot_Jacobian) || !isNull(scaleNextKnot_Jacobian)) {
      const Vec3 gPrev = R_prev * nominalGravityWorld_;
      Vec9 dErr_dS;
      dErr_dS << Vec3::Zero(), velM + gPrev * deltaTimeSec_,
          posM + gPrev * (0.5 * deltaTimeSec_ * deltaTimeSec_);
      if (!isNull(scalePrevKnot_Jacobian)) {
        scalePrevKnot_Jacobian = active ? Vec9((1.0 - alpha_) * dErr_dS) : Vec9(Vec9::Zero());
      }
      if (!isNull(scaleNextKnot_Jacobian)) {
        scaleNextKnot_Jacobian = active ? Vec9(alpha_ * dErr_dS) : Vec9(Vec9::Zero());
      }
    }
    return rotVelPosError;
  }

 private:
  InertialFactor inertialFactor_;
  double alpha_;
  double deltaTimeSec_;
  Vec3 nominalGravityWorld_;
  const bool* active_;
};

// Note: don't put in anonymous namespace so we can find the factors via introspection
// @lint-ignore-every CLANGTIDY facebook-hte-ShadowingClass
struct SecondaryImuInertialFactor {
  explicit SecondaryImuInertialFactor(const PreIntegrationData& preintegrationData)
      : inertialFactor_(preintegrationData) {}

  /* secondary state allows to compute imu's pose/vel from body imu's params and extrinsics */
  struct SecondaryState {
    SecondaryState(
        const SE3& T_bodyImu_world,
        const Vec3& bodyImu_vel_world,
        const Vec3& bodyImu_omega,
        const SE3& T_imu_bodyImu) {
      t_bodyImu_imu = T_imu_bodyImu.inverse().translation();
      imu_vel_bodyImu = bodyImu_omega.cross(t_bodyImu_imu);
      R_world_bodyImu = T_bodyImu_world.so3().inverse();
      T_imu_world = T_imu_bodyImu * T_bodyImu_world;
      imu_vel_world = bodyImu_vel_world + R_world_bodyImu * imu_vel_bodyImu;
    }

    /* trace back jacobian from imu to body imu */
    void composeJacobians(
        const Vec3& bodyImu_omega,
        const SE3& T_imu_bodyImu,
        const Mat96& T_imu_world_Jacobian,
        const Mat93& imu_vel_world_Jacobian,
        Ref<Mat96> T_bodyImu_world_Jacobian,
        Ref<Mat93> bodyImu_vel_world_Jacobian,
        Ref<Mat93> bodyImu_omega_Jacobian,
        Ref<Mat96> T_imu_bodyImu_Jacobian) {
      if (!isNull(T_bodyImu_world_Jacobian)) {
        Mat36 dVelWorld_d_T_bodyImu_world;
        dVelWorld_d_T_bodyImu_world << Mat33::Zero(),
            R_world_bodyImu.Adj() * (-SO3::hat(-imu_vel_bodyImu));
        T_bodyImu_world_Jacobian = T_imu_world_Jacobian * T_imu_bodyImu.Adj() +
            imu_vel_world_Jacobian * dVelWorld_d_T_bodyImu_world;
      }
      if (!isNull(bodyImu_vel_world_Jacobian)) {
        bodyImu_vel_world_Jacobian = imu_vel_world_Jacobian;
      }
      if (!isNull(bodyImu_omega_Jacobian)) {
        bodyImu_omega_Jacobian =
            imu_vel_world_Jacobian * (R_world_bodyImu.Adj() * SO3::hat(-t_bodyImu_imu));
      }
      if (!isNull(T_imu_bodyImu_Jacobian)) {
        Mat36 dVelWorld_d_T_imu_bodyImu;
        dVelWorld_d_T_imu_bodyImu << R_world_bodyImu.Adj() * SO3::hat(bodyImu_omega) *
                (-T_imu_bodyImu.so3().Adj().transpose()),
            Mat33::Zero();
        T_imu_bodyImu_Jacobian =
            T_imu_world_Jacobian + imu_vel_world_Jacobian * dVelWorld_d_T_imu_bodyImu;
      }
    }

    Vec3 t_bodyImu_imu;
    Vec3 imu_vel_bodyImu;
    SO3 R_world_bodyImu;
    SE3 T_imu_world;
    Vec3 imu_vel_world;
  };

  Vec9 operator()(
      const ImuCalibParam& calib,
      const SE3& prev_T_bodyImu_world,
      const Vec3& prev_bodyImu_vel_world,
      const Vec3& prev_bodyImu_omega,
      const SE3& prev_T_imu_bodyImu,
      const SE3& next_T_bodyImu_world,
      const Vec3& next_bodyImu_vel_world,
      const Vec3& next_bodyImu_omega,
      const SE3& next_T_imu_bodyImu,
      const GravityData& gravityWorld,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> prev_T_imu_bodyImu_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_imu_bodyImu_Jacobian,
      Ref<Mat92> gravityWorld_Jacobian) const {
    SecondaryState prevState(
        prev_T_bodyImu_world, prev_bodyImu_vel_world, prev_bodyImu_omega, prev_T_imu_bodyImu);
    SecondaryState nextState(
        next_T_bodyImu_world, next_bodyImu_vel_world, next_bodyImu_omega, next_T_imu_bodyImu);

    Mat96 prev_T_imu_world_Jacobian;
    Mat93 prev_imu_vel_world_Jacobian;
    Mat96 next_T_imu_world_Jacobian;
    Mat93 next_imu_vel_world_Jacobian;
    Vec9 rotVelPosError = inertialFactor_(
        calib,
        prevState.T_imu_world,
        prevState.imu_vel_world,
        nextState.T_imu_world,
        nextState.imu_vel_world,
        gravityWorld,
        calib_Jacobian,
        prev_T_imu_world_Jacobian,
        prev_imu_vel_world_Jacobian,
        next_T_imu_world_Jacobian,
        next_imu_vel_world_Jacobian,
        gravityWorld_Jacobian);

    prevState.composeJacobians(
        prev_bodyImu_omega,
        prev_T_imu_bodyImu,
        prev_T_imu_world_Jacobian,
        prev_imu_vel_world_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        prev_T_imu_bodyImu_Jacobian);
    nextState.composeJacobians(
        next_bodyImu_omega,
        next_T_imu_bodyImu,
        next_T_imu_world_Jacobian,
        next_imu_vel_world_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        next_T_imu_bodyImu_Jacobian);

    return rotVelPosError;
  }

  Vec9 operator()(
      const ImuCalibParam& calib,
      const SE3& prev_T_bodyImu_world,
      const Vec3& prev_bodyImu_vel_world,
      const Vec3& prev_bodyImu_omega,
      const SE3& next_T_bodyImu_world,
      const Vec3& next_bodyImu_vel_world,
      const Vec3& next_bodyImu_omega,
      const SE3& common_T_imu_bodyImu,
      const GravityData& gravityWorld,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> common_T_imu_bodyImu_Jacobian,
      Ref<Mat92> gravityWorld_Jacobian) const {
    Mat96 prev_T_imu_bodyImu_Jacobian, next_T_imu_bodyImu_Jacobian;
    Vec9 rotVelPosError = this->operator()(
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        common_T_imu_bodyImu,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        common_T_imu_bodyImu,
        gravityWorld,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        isNull(common_T_imu_bodyImu_Jacobian) ? NullRef() : Ref<Mat96>(prev_T_imu_bodyImu_Jacobian),
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        isNull(common_T_imu_bodyImu_Jacobian) ? NullRef() : Ref<Mat96>(next_T_imu_bodyImu_Jacobian),
        gravityWorld_Jacobian);
    if (!isNull(common_T_imu_bodyImu_Jacobian)) {
      common_T_imu_bodyImu_Jacobian = prev_T_imu_bodyImu_Jacobian + next_T_imu_bodyImu_Jacobian;
    }
    return rotVelPosError;
  }

 private:
  InertialFactor inertialFactor_;
};

Vec9 evaluateInertialFactor(
    const PreIntegrationData& preintegrationData,
    const Vec3& earthRateWorld,
    const ImuCalibParam& calib,
    const SE3& prev_T_imu_world,
    const Vec3& prev_vel_world,
    const SE3& next_T_imu_world,
    const Vec3& next_vel_world,
    const GravityData& gravityWorld,
    Ref<Mat9X> calib_Jacobian,
    Ref<Mat96> prev_T_imu_world_Jacobian,
    Ref<Mat93> prev_vel_world_Jacobian,
    Ref<Mat96> next_T_imu_world_Jacobian,
    Ref<Mat93> next_vel_world_Jacobian,
    Ref<Mat92> gravityWorld_Jacobian) {
  return InertialFactor(preintegrationData, earthRateWorld)(
      calib,
      prev_T_imu_world,
      prev_vel_world,
      next_T_imu_world,
      next_vel_world,
      gravityWorld,
      calib_Jacobian,
      prev_T_imu_world_Jacobian,
      prev_vel_world_Jacobian,
      next_T_imu_world_Jacobian,
      next_vel_world_Jacobian,
      gravityWorld_Jacobian);
}

Mat99 inertialInformation(const PreIntegrationData& preintegrationData) {
  // rvpCov is the covariance of (eps, dV, dP) with the rotation noise eps on the LEFT of the
  // preintegrated rotation, R_measured = exp(eps) R (it is propagated with combineJacs, like the
  // calibration Jacobian). The factor's rotation error is -log(R_measured^-1 R_estimated) = R^T eps:
  // the same noise in the frame of the next rig. Until 2026-12-02 rvpCov was used as it is, which
  // leaves the rotation block (nearly isotropic) but misplaces the rotation-velocity and
  // rotation-position correlations when R is far from the identity (TestInertialFactor,
  // ResidualCovariance; docs/preintegration_rotation_frame.md).
  const Mat33 Rt = preintegrationData.rvp.R.inverse().matrix();
  Mat99 cov = preintegrationData.rvpCov;
  cov.topRows<3>() = (Rt * cov.topRows<3>()).eval();
  cov.leftCols<3>() = (cov.leftCols<3>() * Rt.transpose()).eval();
  return cov.llt().solve(Mat99::Identity());
}

void SingleSessionProblem::addInertialFactor(
    int64_t prevRigIndex,
    int64_t nextRigIndex,
    int imuIndex,
    const PreIntegrationData& preintegrationData,
    const SoftLossType& imuErrorLoss) {
  // information matrix (the same for every variant of the factor below)
  const Mat99 H = inertialInformation(preintegrationData);
  auto& prevPoseVar = inertialPose(prevRigIndex);
  auto& nextPoseVar = inertialPose(nextRigIndex);
  auto& calibVar = imuCalib(prevRigIndex, imuIndex).var;
  small_thing::FactorStoreBase* factorStorePtr;
  int64_t factorIndex;

  XR_CHECK_EQ(preintegrationData.J.cols(), calibVar.getTangentDim());

  // (scale knots: main IMU only; the factors of the other IMUs are the plain ones)
  if (!scaleKnots_.empty() && imuIndex == 0) {
    XR_CHECK(gravityKnots_.empty(), "Scale knots and gravity knots cannot be used together");
    const int64_t midTimestampUs = (prevPoseVar.timestampUs + nextPoseVar.timestampUs) / 2;
    const auto [knot, alpha] = scaleKnotAt(midTimestampUs);
    const InertialFactorScaleKnots scaledFactor(
        preintegrationData, alpha, gravityWorld().value.vec, earthRateWorld_, &scaleKnotsActive_);
    if (!yawKnots_.empty()) {
      // rigs: prev (A) and next (B)
      const int yawRigA = findOrDie(yawRigOrder_, prevRigIndex);
      const int yawRigB = findOrDie(yawRigOrder_, nextRigIndex);
      const int yawKnot = yawPath_.knotPairFor(yawRigA, yawRigB);
      XR_CHECK_GE(yawKnot, 0, "Two consecutive rigs more than a yaw-knot interval apart");
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          YawDrifted<
              InertialFactorScaleKnots, 9, 1, 2, 3, 4, //
              ImuCalibParam, SE3, Vec3, SE3, Vec3, Vec<1>, Vec<1>>(
              scaledFactor, &yawPath_, yawRigA, yawRigB, yawKnot),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          scaleKnots_[knot],
          scaleKnots_[knot + 1],
          yawKnots_[yawKnot],
          yawKnots_[yawKnot + 1]);
    } else {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          InertialFactorScaleKnots(scaledFactor),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          scaleKnots_[knot],
          scaleKnots_[knot + 1]);
    }
  } else if (!gravityKnots_.empty()) {
    XR_CHECK(yawKnots_.empty(), "Yaw-drift knots need the scale knots (--scale-knot-sec)");
    XR_CHECK_EQ(imuIndex, 0, "Gravity knots are only implemented for the main IMU");
    const auto [knot, alpha] =
        gravityKnotAt((prevPoseVar.timestampUs + nextPoseVar.timestampUs) / 2);
    std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
        InertialFactorGravityKnots(preintegrationData, alpha, earthRateWorld_),
        H,
        imuErrorLoss,
        calibVar,
        prevPoseVar.T_bodyImu_world,
        prevPoseVar.vel_world,
        nextPoseVar.T_bodyImu_world,
        nextPoseVar.vel_world,
        gravityKnots_[knot],
        gravityKnots_[knot + 1]);
  } else if (imuIndex == 0) {
    std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
        InertialFactor(preintegrationData, earthRateWorld_),
        H,
        imuErrorLoss,
        calibVar,
        prevPoseVar.T_bodyImu_world,
        prevPoseVar.vel_world,
        nextPoseVar.T_bodyImu_world,
        nextPoseVar.vel_world,
        *gravityWorld_);
  } else { // imuIndex >= 1
    const int64_t prevImuExtrinsicsIndex = findOrDie(rigImuToExtrIndex_, {prevRigIndex, imuIndex});
    const int64_t nextImuExtrinsicsIndex = findOrDie(rigImuToExtrIndex_, {nextRigIndex, imuIndex});
    if (prevImuExtrinsicsIndex == nextImuExtrinsicsIndex) {
      auto& common_T_Imu_BodyImu_var = Ts_Imu_BodyImu_[prevImuExtrinsicsIndex].var;

      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          SecondaryImuInertialFactor(preintegrationData),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          prevPoseVar.omega,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          nextPoseVar.omega,
          common_T_Imu_BodyImu_var,
          *gravityWorld_);
    } else {
      auto& prev_T_Imu_BodyImu_var = Ts_Imu_BodyImu_[prevImuExtrinsicsIndex].var;
      auto& next_T_Imu_BodyImu_var = Ts_Imu_BodyImu_[nextImuExtrinsicsIndex].var;

      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          SecondaryImuInertialFactor(preintegrationData),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          prevPoseVar.omega,
          prev_T_Imu_BodyImu_var,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          nextPoseVar.omega,
          next_T_Imu_BodyImu_var,
          *gravityWorld_);
    }
  }

  if (verbosity_ == Verbose) {
    Vec9 rotVelPosErr;
    factorStorePtr->unweightedError(factorIndex, rotVelPosErr);
    XR_LOGI("IMU[{},{}..{}], RES: {}", imuIndex, prevRigIndex, nextRigIndex, rotVelPosErr);
  }
  return;
}

} // namespace visual_inertial_ba
