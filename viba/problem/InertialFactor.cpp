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
        R_earth_(SO3::exp(earthRateWorld * preintegrationData.rvp.dtSec)),
        earthRateUp_(earthRateWorld.z()) {}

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
    return evaluate(
        R_earth_,
        nullptr,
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
        gravityWorld_Jacobian,
        NullRef());
  }

  // The same with the horizontal components h of the Earth's angular velocity given (world x, y
  // [rad/s]); the vertical one is the factor's: omega = (h_x, h_y, up). earthH_Jacobian: derivative
  // of the error with respect to h (additive).
  Vec9 withEarthH(
      const Vec2& earthH,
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
      Ref<Mat92> gravityWorld_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    const Vec3 omega(earthH.x(), earthH.y(), earthRateUp_);
    return evaluate(
        SO3::exp(omega * preintegrationData_.rvp.dtSec),
        &omega,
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
        gravityWorld_Jacobian,
        earthH_Jacobian);
  }

 private:
  // R_earth = exp(omega * dt); omega: needed for earthH_Jacobian only
  Vec9 evaluate(
      const SO3& R_earth,
      const Vec3* omega,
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
      Ref<Mat92> gravityWorld_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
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
    const SO3 R_rotErr = corrected_R_ImuNext_ImuPrev * prev_T_imu_world.so3() * R_earth *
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
    if (!isNull(earthH_Jacobian)) {
      // R_rotErr = C * R_prev * exp(omega * dt) * R_next^-1 (C: corrected_R_ImuNext_ImuPrev);
      // exp((omega + dw) * dt) = exp(Jl(omega * dt) * dw * dt) * exp(omega * dt), so R_rotErr is
      // perturbed on the left by (C * R_prev) * Jl(omega * dt) * dw * dt, and logRotErr =
      // -log(R_rotErr) moves by -Jl^-1(log R_rotErr) times that (as for prev_T_imu_world's
      // rotation); h = the x, y columns. Velocity and position do not depend on omega.
      XR_CHECK(omega != nullptr);
      const Mat33 dLogRotErr_dOmega = -deltaTimeSec * dLogRotErr_dLeftRotError *
          (corrected_R_ImuNext_ImuPrev * prev_T_imu_world.so3()).matrix() *
          SO3::leftJacobian(*omega * deltaTimeSec);
      earthH_Jacobian.topRows<3>() = dLogRotErr_dOmega.leftCols<2>();
      earthH_Jacobian.bottomRows<6>().setZero();
    }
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

  const PreIntegrationData& preintegrationData_;
  SO3 R_earth_;
  double earthRateUp_;
};

// InertialFactor with the horizontal components of the Earth's angular velocity as a variable (see
// SingleSessionProblem::earthRateHorizontal_init)
// (the name starts as InertialFactor's so that the histograms pick these factors up)
struct InertialFactorEarthH {
  InertialFactorEarthH(const PreIntegrationData& preintegrationData, const Vec3& earthRateWorld)
      : inertialFactor_(preintegrationData, earthRateWorld) {}

  Vec9 operator()(
      const ImuCalibParam& calib,
      const SE3& prev_T_imu_world,
      const Vec3& prev_vel_world,
      const SE3& next_T_imu_world,
      const Vec3& next_vel_world,
      const GravityData& gravityWorld,
      const Vec2& earthH,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_imu_world_Jacobian,
      Ref<Mat93> prev_vel_world_Jacobian,
      Ref<Mat96> next_T_imu_world_Jacobian,
      Ref<Mat93> next_vel_world_Jacobian,
      Ref<Mat92> gravityWorld_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    return inertialFactor_.withEarthH(
        earthH,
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
        gravityWorld_Jacobian,
        earthH_Jacobian);
  }

 private:
  InertialFactor inertialFactor_;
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
    return evaluate(
        nullptr,
        calib,
        prev_T_imu_world,
        prev_vel_world,
        next_T_imu_world,
        next_vel_world,
        gravityPrevKnot,
        gravityNextKnot,
        calib_Jacobian,
        prev_T_imu_world_Jacobian,
        prev_vel_world_Jacobian,
        next_T_imu_world_Jacobian,
        next_vel_world_Jacobian,
        gravityPrevKnot_Jacobian,
        gravityNextKnot_Jacobian,
        NullRef());
  }

  // earthH: the horizontal components of the Earth rate as a variable (null: the factor's own)
  Vec9 evaluate(
      const Vec2* earthH,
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
      Ref<Mat93> gravityNextKnot_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    const Vec3 gravity = (1.0 - alpha_) * gravityPrevKnot + alpha_ * gravityNextKnot;
    const GravityData gravityWorld{.radius = gravity.norm(), .vec = gravity};
    const Vec9 rotVelPosError = earthH == nullptr
        ? inertialFactor_(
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
              NullRef())
        : inertialFactor_.withEarthH(
              *earthH,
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
              NullRef(),
              earthH_Jacobian);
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

// InertialFactorGravityKnots with the horizontal components of the Earth rate as a variable
struct InertialFactorGravityKnotsEarthH {
  explicit InertialFactorGravityKnotsEarthH(const InertialFactorGravityKnots& factor)
      : factor_(factor) {}

  Vec9 operator()(
      const ImuCalibParam& calib,
      const SE3& prev_T_imu_world,
      const Vec3& prev_vel_world,
      const SE3& next_T_imu_world,
      const Vec3& next_vel_world,
      const Vec3& gravityPrevKnot,
      const Vec3& gravityNextKnot,
      const Vec2& earthH,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_imu_world_Jacobian,
      Ref<Mat93> prev_vel_world_Jacobian,
      Ref<Mat96> next_T_imu_world_Jacobian,
      Ref<Mat93> next_vel_world_Jacobian,
      Ref<Mat93> gravityPrevKnot_Jacobian,
      Ref<Mat93> gravityNextKnot_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    return factor_.evaluate(
        &earthH,
        calib,
        prev_T_imu_world,
        prev_vel_world,
        next_T_imu_world,
        next_vel_world,
        gravityPrevKnot,
        gravityNextKnot,
        calib_Jacobian,
        prev_T_imu_world_Jacobian,
        prev_vel_world_Jacobian,
        next_T_imu_world_Jacobian,
        next_vel_world_Jacobian,
        gravityPrevKnot_Jacobian,
        gravityNextKnot_Jacobian,
        earthH_Jacobian);
  }

 private:
  InertialFactorGravityKnots factor_;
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
    return evaluate(
        nullptr,
        calib,
        prev_T_imu_world,
        prev_vel_world,
        next_T_imu_world,
        next_vel_world,
        scalePrevKnot,
        scaleNextKnot,
        calib_Jacobian,
        prev_T_imu_world_Jacobian,
        prev_vel_world_Jacobian,
        next_T_imu_world_Jacobian,
        next_vel_world_Jacobian,
        scalePrevKnot_Jacobian,
        scaleNextKnot_Jacobian,
        NullRef());
  }

  // earthH: the horizontal components of the Earth rate as a variable (null: the factor's own).
  // The scale enters the velocity and position rows only, the Earth rate the rotation rows only:
  // the Jacobian with respect to earthH is that of the plain factor.
  Vec9 evaluate(
      const Vec2* earthH,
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
      Ref<Vec9> scaleNextKnot_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    // (not active: the plain factor; the knots are then held by their priors alone)
    const bool active = active_ == nullptr || *active_;
    const double s = active ? (1.0 - alpha_) * scalePrevKnot[0] + alpha_ * scaleNextKnot[0] : 1.0;
    const Vec3 gravity = s * nominalGravityWorld_;
    const GravityData gravityWorld{.radius = gravity.norm(), .vec = gravity};
    Vec9 rotVelPosError = earthH == nullptr
        ? inertialFactor_(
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
              NullRef())
        : inertialFactor_.withEarthH(
              *earthH,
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
              NullRef(),
              earthH_Jacobian);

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

// InertialFactorScaleKnots with the horizontal components of the Earth rate as a variable (not
// wrapped by the yaw-drift knots: they are off when the horizontal Earth rate is on)
struct InertialFactorScaleKnotsEarthH {
  explicit InertialFactorScaleKnotsEarthH(const InertialFactorScaleKnots& factor)
      : factor_(factor) {}

  Vec9 operator()(
      const ImuCalibParam& calib,
      const SE3& prev_T_imu_world,
      const Vec3& prev_vel_world,
      const SE3& next_T_imu_world,
      const Vec3& next_vel_world,
      const Vec<1>& scalePrevKnot,
      const Vec<1>& scaleNextKnot,
      const Vec2& earthH,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_imu_world_Jacobian,
      Ref<Mat93> prev_vel_world_Jacobian,
      Ref<Mat96> next_T_imu_world_Jacobian,
      Ref<Mat93> next_vel_world_Jacobian,
      Ref<Vec9> scalePrevKnot_Jacobian,
      Ref<Vec9> scaleNextKnot_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    return factor_.evaluate(
        &earthH,
        calib,
        prev_T_imu_world,
        prev_vel_world,
        next_T_imu_world,
        next_vel_world,
        scalePrevKnot,
        scaleNextKnot,
        calib_Jacobian,
        prev_T_imu_world_Jacobian,
        prev_vel_world_Jacobian,
        next_T_imu_world_Jacobian,
        next_vel_world_Jacobian,
        scalePrevKnot_Jacobian,
        scaleNextKnot_Jacobian,
        earthH_Jacobian);
  }

 private:
  InertialFactorScaleKnots factor_;
};

// Note: don't put in anonymous namespace so we can find the factors via introspection
// @lint-ignore-every CLANGTIDY facebook-hte-ShadowingClass
struct SecondaryImuInertialFactor {
  // earthRateWorld: as in InertialFactor (it acts on the rotation between the two poses of this IMU, which is the
  // body IMU's turned by the constant extrinsics). When the horizontal component is estimated, the factor is
  // SecondaryImuInertialFactorEarthH, with the main IMU's variable.
  explicit SecondaryImuInertialFactor(
      const PreIntegrationData& preintegrationData,
      const Vec3& earthRateWorld = Vec3::Zero())
      : inertialFactor_(preintegrationData, earthRateWorld) {}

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
    return evaluate(
        nullptr,
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        prev_T_imu_bodyImu,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        next_T_imu_bodyImu,
        gravityWorld,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        prev_T_imu_bodyImu_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        next_T_imu_bodyImu_Jacobian,
        gravityWorld_Jacobian,
        NullRef());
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
    return evaluateCommon(
        nullptr,
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        common_T_imu_bodyImu,
        gravityWorld,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        common_T_imu_bodyImu_Jacobian,
        gravityWorld_Jacobian,
        NullRef());
  }

  // earthH: the horizontal components of the Earth rate as a variable (null: the factor's own). The
  // Earth rate acts on this IMU's rotation only, which no state of this IMU enters: the inner
  // factor's earthH_Jacobian is the factor's as it is.
  Vec9 evaluate(
      const Vec2* earthH,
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
      Ref<Mat92> gravityWorld_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    SecondaryState prevState(
        prev_T_bodyImu_world, prev_bodyImu_vel_world, prev_bodyImu_omega, prev_T_imu_bodyImu);
    SecondaryState nextState(
        next_T_bodyImu_world, next_bodyImu_vel_world, next_bodyImu_omega, next_T_imu_bodyImu);

    Mat96 prev_T_imu_world_Jacobian;
    Mat93 prev_imu_vel_world_Jacobian;
    Mat96 next_T_imu_world_Jacobian;
    Mat93 next_imu_vel_world_Jacobian;
    Vec9 rotVelPosError = earthH == nullptr
        ? inertialFactor_(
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
              gravityWorld_Jacobian)
        : inertialFactor_.withEarthH(
              *earthH,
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
              gravityWorld_Jacobian,
              earthH_Jacobian);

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

  // the same with the extrinsics common to the two rigs
  Vec9 evaluateCommon(
      const Vec2* earthH,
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
      Ref<Mat92> gravityWorld_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    Mat96 prev_T_imu_bodyImu_Jacobian, next_T_imu_bodyImu_Jacobian;
    Vec9 rotVelPosError = evaluate(
        earthH,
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
        gravityWorld_Jacobian,
        earthH_Jacobian);
    if (!isNull(common_T_imu_bodyImu_Jacobian)) {
      common_T_imu_bodyImu_Jacobian = prev_T_imu_bodyImu_Jacobian + next_T_imu_bodyImu_Jacobian;
    }
    return rotVelPosError;
  }

 private:
  InertialFactor inertialFactor_;
};

// SecondaryImuInertialFactor with the gravity knots (--gravity-knot-sec) of the main IMU's factors: the
// gravity of the factor is (1 - alpha) gPrev + alpha gNext (unconstrained vectors, magnitude free), as in
// InertialFactorGravityKnots (build_parity 2026-12-10: secondary IMUs with gravity knots; before, a CHECK refused them)
struct SecondaryImuInertialFactorGravityKnots {
  SecondaryImuInertialFactorGravityKnots(
      const PreIntegrationData& preintegrationData,
      double alpha,
      const Vec3& earthRateWorld)
      : factor_(preintegrationData, earthRateWorld),
        alpha_(alpha),
        deltaTimeSec_(preintegrationData.rvp.dtSec) {}

  // separate extrinsics of the two rigs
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
      const Vec3& gravityPrevKnot,
      const Vec3& gravityNextKnot,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> prev_T_imu_bodyImu_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_imu_bodyImu_Jacobian,
      Ref<Mat93> gravityPrevKnot_Jacobian,
      Ref<Mat93> gravityNextKnot_Jacobian) const {
    const Vec3 g = (1.0 - alpha_) * gravityPrevKnot + alpha_ * gravityNextKnot;
    const Vec9 err = factor_.evaluate(
        nullptr, calib, prev_T_bodyImu_world, prev_bodyImu_vel_world, prev_bodyImu_omega, prev_T_imu_bodyImu,
        next_T_bodyImu_world, next_bodyImu_vel_world, next_bodyImu_omega, next_T_imu_bodyImu,
        GravityData{.radius = g.norm(), .vec = g}, calib_Jacobian, prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian, prev_bodyImu_omega_Jacobian, prev_T_imu_bodyImu_Jacobian,
        next_T_bodyImu_world_Jacobian, next_bodyImu_vel_world_Jacobian, next_bodyImu_omega_Jacobian,
        next_T_imu_bodyImu_Jacobian, NullRef(), NullRef());
    gravityJacobians(prev_T_imu_bodyImu * prev_T_bodyImu_world, gravityPrevKnot_Jacobian, gravityNextKnot_Jacobian);
    return err;
  }

  // extrinsics common to the two rigs
  Vec9 operator()(
      const ImuCalibParam& calib,
      const SE3& prev_T_bodyImu_world,
      const Vec3& prev_bodyImu_vel_world,
      const Vec3& prev_bodyImu_omega,
      const SE3& next_T_bodyImu_world,
      const Vec3& next_bodyImu_vel_world,
      const Vec3& next_bodyImu_omega,
      const SE3& common_T_imu_bodyImu,
      const Vec3& gravityPrevKnot,
      const Vec3& gravityNextKnot,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> common_T_imu_bodyImu_Jacobian,
      Ref<Mat93> gravityPrevKnot_Jacobian,
      Ref<Mat93> gravityNextKnot_Jacobian) const {
    const Vec3 g = (1.0 - alpha_) * gravityPrevKnot + alpha_ * gravityNextKnot;
    const Vec9 err = factor_.evaluateCommon(
        nullptr, calib, prev_T_bodyImu_world, prev_bodyImu_vel_world, prev_bodyImu_omega, next_T_bodyImu_world,
        next_bodyImu_vel_world, next_bodyImu_omega, common_T_imu_bodyImu, GravityData{.radius = g.norm(), .vec = g},
        calib_Jacobian, prev_T_bodyImu_world_Jacobian, prev_bodyImu_vel_world_Jacobian, prev_bodyImu_omega_Jacobian,
        next_T_bodyImu_world_Jacobian, next_bodyImu_vel_world_Jacobian, next_bodyImu_omega_Jacobian,
        common_T_imu_bodyImu_Jacobian, NullRef(), NullRef());
    gravityJacobians(common_T_imu_bodyImu * prev_T_bodyImu_world, gravityPrevKnot_Jacobian, gravityNextKnot_Jacobian);
    return err;
  }

 private:
  // derivative with respect to the (unconstrained) gravity vector, as InertialFactorGravityKnots, with this
  // IMU's pose at the first rig
  void gravityJacobians(const SE3& prev_T_imu_world, Ref<Mat93> jPrev, Ref<Mat93> jNext) const {
    if (isNull(jPrev) && isNull(jNext)) {
      return;
    }
    const Mat33 dVel_dG = deltaTimeSec_ * prev_T_imu_world.so3().matrix();
    Mat93 dErr_dG;
    dErr_dG << Mat33::Zero(), dVel_dG, dVel_dG * (0.5 * deltaTimeSec_);
    if (!isNull(jPrev)) {
      jPrev = (1.0 - alpha_) * dErr_dG;
    }
    if (!isNull(jNext)) {
      jNext = alpha_ * dErr_dG;
    }
  }

  SecondaryImuInertialFactor factor_;
  double alpha_;
  double deltaTimeSec_;
};

// SecondaryImuInertialFactor with the horizontal components of the Earth rate as a variable: the
// main IMU's (InertialFactorEarthH), so that every IMU sees the same Earth rate
// (the name starts as SecondaryImuInertialFactor's so that the histograms pick these factors up)
struct SecondaryImuInertialFactorEarthH {
  SecondaryImuInertialFactorEarthH(
      const PreIntegrationData& preintegrationData,
      const Vec3& earthRateWorld)
      : factor_(preintegrationData, earthRateWorld) {}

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
      const Vec2& earthH,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> prev_T_imu_bodyImu_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_imu_bodyImu_Jacobian,
      Ref<Mat92> gravityWorld_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    return factor_.evaluate(
        &earthH,
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        prev_T_imu_bodyImu,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        next_T_imu_bodyImu,
        gravityWorld,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        prev_T_imu_bodyImu_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        next_T_imu_bodyImu_Jacobian,
        gravityWorld_Jacobian,
        earthH_Jacobian);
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
      const Vec2& earthH,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> common_T_imu_bodyImu_Jacobian,
      Ref<Mat92> gravityWorld_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    return factor_.evaluateCommon(
        &earthH,
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        common_T_imu_bodyImu,
        gravityWorld,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        common_T_imu_bodyImu_Jacobian,
        gravityWorld_Jacobian,
        earthH_Jacobian);
  }

 private:
  SecondaryImuInertialFactor factor_;
};

// The second IMU's inertial factor with the scale knots: InertialFactorScaleKnots at this IMU's
// states, derived from the body IMU's as in SecondaryImuInertialFactor.
// Convention of the scale knots (InertialFactorScaleKnots, SingleSessionProblem::scaleKnots_apply):
// the trajectory variables are the metric positions and velocities times the scale s (the knots'
// interpolation at the factor's mid time); the factor multiplies gravity and the integrated
// accelerometer signal by s. The extrinsics are metric (scaleKnots_apply leaves them as they are),
// so the lever arm t between the two IMUs is taken times s where this IMU's state is derived:
//   p_imu = p_body + s * R_world_body * t,   v_imu = v_body + s * R_world_body * (omega x t)
// i.e. SecondaryState with the extrinsics' translation times s. A metric motion of the two IMUs
// whose trajectory is scaled by s then gives this IMU's factor the same error as the main IMU's
// factor gets, zero for an exact motion (test: TestSecondaryImuKnots, ScaleExactness).
// Jacobians: those of the scaled extrinsics T_s = (R, s * t) composed as in
// SecondaryImuInertialFactor; a left perturbation (dt, dw) of T is (s * dt, dw) of T_s, and
// dT_s / ds is the left perturbation (t, 0): the scale-knot Jacobians get the lever arm's part,
// J_Ts(translation) * t at both rigs, on top of InertialFactorScaleKnots' own.
// (the name starts as SecondaryImuInertialFactor's so that the histograms pick these factors up)
struct SecondaryImuInertialFactorScaleKnots {
  using SecondaryState = SecondaryImuInertialFactor::SecondaryState;

  SecondaryImuInertialFactorScaleKnots(
      const PreIntegrationData& preintegrationData,
      double alpha,
      const Vec3& nominalGravityWorld,
      const Vec3& earthRateWorld,
      const bool* active = nullptr)
      : factor_(preintegrationData, alpha, nominalGravityWorld, earthRateWorld, active),
        alpha_(alpha),
        active_(active) {}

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
      const Vec<1>& scalePrevKnot,
      const Vec<1>& scaleNextKnot,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> prev_T_imu_bodyImu_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_imu_bodyImu_Jacobian,
      Ref<Vec9> scalePrevKnot_Jacobian,
      Ref<Vec9> scaleNextKnot_Jacobian) const {
    return evaluate(
        nullptr,
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        prev_T_imu_bodyImu,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        next_T_imu_bodyImu,
        scalePrevKnot,
        scaleNextKnot,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        prev_T_imu_bodyImu_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        next_T_imu_bodyImu_Jacobian,
        scalePrevKnot_Jacobian,
        scaleNextKnot_Jacobian,
        NullRef());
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
      const Vec<1>& scalePrevKnot,
      const Vec<1>& scaleNextKnot,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> common_T_imu_bodyImu_Jacobian,
      Ref<Vec9> scalePrevKnot_Jacobian,
      Ref<Vec9> scaleNextKnot_Jacobian) const {
    return evaluateCommon(
        nullptr,
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        common_T_imu_bodyImu,
        scalePrevKnot,
        scaleNextKnot,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        common_T_imu_bodyImu_Jacobian,
        scalePrevKnot_Jacobian,
        scaleNextKnot_Jacobian,
        NullRef());
  }

  // earthH: the horizontal components of the Earth rate as a variable (null: the factor's own);
  // its Jacobian is the inner factor's as it is (see SecondaryImuInertialFactor::evaluate)
  Vec9 evaluate(
      const Vec2* earthH,
      const ImuCalibParam& calib,
      const SE3& prev_T_bodyImu_world,
      const Vec3& prev_bodyImu_vel_world,
      const Vec3& prev_bodyImu_omega,
      const SE3& prev_T_imu_bodyImu,
      const SE3& next_T_bodyImu_world,
      const Vec3& next_bodyImu_vel_world,
      const Vec3& next_bodyImu_omega,
      const SE3& next_T_imu_bodyImu,
      const Vec<1>& scalePrevKnot,
      const Vec<1>& scaleNextKnot,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> prev_T_imu_bodyImu_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_imu_bodyImu_Jacobian,
      Ref<Vec9> scalePrevKnot_Jacobian,
      Ref<Vec9> scaleNextKnot_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    // the factor's scale, as InertialFactorScaleKnots computes it (1 when not active)
    const bool active = active_ == nullptr || *active_;
    const double s = active ? (1.0 - alpha_) * scalePrevKnot[0] + alpha_ * scaleNextKnot[0] : 1.0;
    const SE3 prev_Ts(prev_T_imu_bodyImu.so3(), s * prev_T_imu_bodyImu.translation());
    const SE3 next_Ts(next_T_imu_bodyImu.so3(), s * next_T_imu_bodyImu.translation());
    SecondaryState prevState(prev_T_bodyImu_world, prev_bodyImu_vel_world, prev_bodyImu_omega, prev_Ts);
    SecondaryState nextState(next_T_bodyImu_world, next_bodyImu_vel_world, next_bodyImu_omega, next_Ts);

    const bool needScale = !isNull(scalePrevKnot_Jacobian) || !isNull(scaleNextKnot_Jacobian);
    Mat96 prev_T_imu_world_Jacobian;
    Mat93 prev_imu_vel_world_Jacobian;
    Mat96 next_T_imu_world_Jacobian;
    Mat93 next_imu_vel_world_Jacobian;
    Vec9 dErr_dScalePrev, dErr_dScaleNext;
    const Vec9 rotVelPosError = factor_.evaluate(
        earthH,
        calib,
        prevState.T_imu_world,
        prevState.imu_vel_world,
        nextState.T_imu_world,
        nextState.imu_vel_world,
        scalePrevKnot,
        scaleNextKnot,
        calib_Jacobian,
        prev_T_imu_world_Jacobian,
        prev_imu_vel_world_Jacobian,
        next_T_imu_world_Jacobian,
        next_imu_vel_world_Jacobian,
        needScale ? Ref<Vec9>(dErr_dScalePrev) : NullRef(),
        needScale ? Ref<Vec9>(dErr_dScaleNext) : NullRef(),
        earthH_Jacobian);

    // Jacobians with respect to the scaled extrinsics T_s (needed for the scale too)
    Mat96 prev_Ts_Jacobian, next_Ts_Jacobian;
    const bool needPrevTs = needScale || !isNull(prev_T_imu_bodyImu_Jacobian);
    const bool needNextTs = needScale || !isNull(next_T_imu_bodyImu_Jacobian);
    prevState.composeJacobians(
        prev_bodyImu_omega,
        prev_Ts,
        prev_T_imu_world_Jacobian,
        prev_imu_vel_world_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        needPrevTs ? Ref<Mat96>(prev_Ts_Jacobian) : NullRef());
    nextState.composeJacobians(
        next_bodyImu_omega,
        next_Ts,
        next_T_imu_world_Jacobian,
        next_imu_vel_world_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        needNextTs ? Ref<Mat96>(next_Ts_Jacobian) : NullRef());
    if (!isNull(prev_T_imu_bodyImu_Jacobian)) {
      prev_T_imu_bodyImu_Jacobian << s * prev_Ts_Jacobian.leftCols<3>(),
          prev_Ts_Jacobian.rightCols<3>();
    }
    if (!isNull(next_T_imu_bodyImu_Jacobian)) {
      next_T_imu_bodyImu_Jacobian << s * next_Ts_Jacobian.leftCols<3>(),
          next_Ts_Jacobian.rightCols<3>();
    }
    if (needScale) {
      // the lever arm's part: dT_s / ds = left perturbation (t, 0) at both rigs; ds / dknot =
      // 1 - alpha, alpha (0 when not active, as the inner factor's)
      const Vec9 dErr_dS_lever = prev_Ts_Jacobian.leftCols<3>() * prev_T_imu_bodyImu.translation() +
          next_Ts_Jacobian.leftCols<3>() * next_T_imu_bodyImu.translation();
      if (!isNull(scalePrevKnot_Jacobian)) {
        scalePrevKnot_Jacobian =
            dErr_dScalePrev + (active ? 1.0 - alpha_ : 0.0) * dErr_dS_lever;
      }
      if (!isNull(scaleNextKnot_Jacobian)) {
        scaleNextKnot_Jacobian = dErr_dScaleNext + (active ? alpha_ : 0.0) * dErr_dS_lever;
      }
    }
    return rotVelPosError;
  }

  // the same with the extrinsics common to the two rigs
  Vec9 evaluateCommon(
      const Vec2* earthH,
      const ImuCalibParam& calib,
      const SE3& prev_T_bodyImu_world,
      const Vec3& prev_bodyImu_vel_world,
      const Vec3& prev_bodyImu_omega,
      const SE3& next_T_bodyImu_world,
      const Vec3& next_bodyImu_vel_world,
      const Vec3& next_bodyImu_omega,
      const SE3& common_T_imu_bodyImu,
      const Vec<1>& scalePrevKnot,
      const Vec<1>& scaleNextKnot,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> common_T_imu_bodyImu_Jacobian,
      Ref<Vec9> scalePrevKnot_Jacobian,
      Ref<Vec9> scaleNextKnot_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    Mat96 prev_T_imu_bodyImu_Jacobian, next_T_imu_bodyImu_Jacobian;
    const bool needCommon = !isNull(common_T_imu_bodyImu_Jacobian);
    Vec9 rotVelPosError = evaluate(
        earthH,
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        common_T_imu_bodyImu,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        common_T_imu_bodyImu,
        scalePrevKnot,
        scaleNextKnot,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        needCommon ? Ref<Mat96>(prev_T_imu_bodyImu_Jacobian) : NullRef(),
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        needCommon ? Ref<Mat96>(next_T_imu_bodyImu_Jacobian) : NullRef(),
        scalePrevKnot_Jacobian,
        scaleNextKnot_Jacobian,
        earthH_Jacobian);
    if (needCommon) {
      common_T_imu_bodyImu_Jacobian = prev_T_imu_bodyImu_Jacobian + next_T_imu_bodyImu_Jacobian;
    }
    return rotVelPosError;
  }

 private:
  InertialFactorScaleKnots factor_;
  double alpha_;
  const bool* active_;
};

// SecondaryImuInertialFactorScaleKnots with the horizontal components of the Earth rate as a
// variable, the main IMU's (not wrapped by the drift knots: they are off when it is estimated)
struct SecondaryImuInertialFactorScaleKnotsEarthH {
  explicit SecondaryImuInertialFactorScaleKnotsEarthH(
      const SecondaryImuInertialFactorScaleKnots& factor)
      : factor_(factor) {}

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
      const Vec<1>& scalePrevKnot,
      const Vec<1>& scaleNextKnot,
      const Vec2& earthH,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> prev_T_imu_bodyImu_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_imu_bodyImu_Jacobian,
      Ref<Vec9> scalePrevKnot_Jacobian,
      Ref<Vec9> scaleNextKnot_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    return factor_.evaluate(
        &earthH,
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        prev_T_imu_bodyImu,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        next_T_imu_bodyImu,
        scalePrevKnot,
        scaleNextKnot,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        prev_T_imu_bodyImu_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        next_T_imu_bodyImu_Jacobian,
        scalePrevKnot_Jacobian,
        scaleNextKnot_Jacobian,
        earthH_Jacobian);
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
      const Vec<1>& scalePrevKnot,
      const Vec<1>& scaleNextKnot,
      const Vec2& earthH,
      Ref<Mat9X> calib_Jacobian,
      Ref<Mat96> prev_T_bodyImu_world_Jacobian,
      Ref<Mat93> prev_bodyImu_vel_world_Jacobian,
      Ref<Mat93> prev_bodyImu_omega_Jacobian,
      Ref<Mat96> next_T_bodyImu_world_Jacobian,
      Ref<Mat93> next_bodyImu_vel_world_Jacobian,
      Ref<Mat93> next_bodyImu_omega_Jacobian,
      Ref<Mat96> common_T_imu_bodyImu_Jacobian,
      Ref<Vec9> scalePrevKnot_Jacobian,
      Ref<Vec9> scaleNextKnot_Jacobian,
      Ref<Mat92> earthH_Jacobian) const {
    return factor_.evaluateCommon(
        &earthH,
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        common_T_imu_bodyImu,
        scalePrevKnot,
        scaleNextKnot,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        common_T_imu_bodyImu_Jacobian,
        scalePrevKnot_Jacobian,
        scaleNextKnot_Jacobian,
        earthH_Jacobian);
  }

 private:
  SecondaryImuInertialFactorScaleKnots factor_;
};

// the drift-knot wrappers of the second IMU's scale-knot factor (YawDrift.h): rig A's body pose and
// velocity at variables 1, 2, rig B's at 5, 6 (separate extrinsics) or 4, 5 (common); the angular
// rates (body frame) and the extrinsics do not change under a turn and shift of the world
using SecondaryImuScaleKnotsDrifted = YawDrifted<
    SecondaryImuInertialFactorScaleKnots, 9, 1, 2, 5, 6, //
    ImuCalibParam, SE3, Vec3, Vec3, SE3, SE3, Vec3, Vec3, SE3, Vec<1>, Vec<1>>;
using SecondaryImuScaleKnotsDriftedCommon = YawDrifted<
    SecondaryImuInertialFactorScaleKnots, 9, 1, 2, 4, 5, //
    ImuCalibParam, SE3, Vec3, Vec3, SE3, Vec3, Vec3, SE3, Vec<1>, Vec<1>>;
using MainImuScaleKnotsDrifted = YawDrifted<
    InertialFactorScaleKnots, 9, 1, 2, 3, 4, //
    ImuCalibParam, SE3, Vec3, SE3, Vec3, Vec<1>, Vec<1>>;

// Second IMU with its extrinsics chained through a camera (--imu-extr-parent-cam,
// docs/imu_extrinsics_chain.md): T_imu_bodyImu = T_imu_cam * T_cam_bodyImu, with the link T_imu_cam
// (one variable per calibration window of the IMU) and the camera's extrinsics T_cam_bodyImu (the
// camera's variable of the same rig) as the variables, for any variant `Inner` of the second IMU's
// factor (plain, EarthH, ScaleKnots, ScaleKnotsEarthH, the drift-knot wrappers). Left
// perturbations: exp(d) T_imu_cam T_cam_bodyImu = exp(d) T_imu_bodyImu, and T_imu_cam exp(d)
// T_cam_bodyImu = exp(Ad(T_imu_cam) d) T_imu_bodyImu, so
//   d err / d T_imu_cam = d err / d T_imu_bodyImu,
//   d err / d T_cam_bodyImu = d err / d T_imu_bodyImu * Ad(T_imu_cam).
// The inner factor's variables keep their places (so the drift-knot wrapper's rig-B positions stay
// valid); its extrinsics, at kP (prev rig) and kN (next rig; kP == kN for the common form), are
// replaced by variables of the chain, and one or two are appended, by the mode M (a variable may
// appear once in a factor, so the four combinations of link and camera variables of the two rigs
// are four forms):
//   Common      link and camera the same for both rigs (inner: common form): kP = link, + camera
//   Separate    both differ (inner: separate form): kP = prev link, kN = next link, + prev camera,
//               + next camera
//   SharedLink  one link, two camera variables: kP = prev camera, kN = next camera, + link
//   SharedCam   two links, one camera variable: kP = prev link, kN = next link, + camera
// V...: the value types of the inner factor's variables (in its order). (The inner factor's name is
// part of this one's: the stores are found as SecondaryImuInertialFactor stores.)
namespace imuchain {
template <int E, class V>
struct JacobianOf {
  using type = Mat<E, Eigen::Dynamic>; // calibration
};
template <int E>
struct JacobianOf<E, SE3> {
  using type = Mat<E, 6>;
};
template <int E>
struct JacobianOf<E, Vec3> {
  using type = Mat<E, 3>;
};
template <int E>
struct JacobianOf<E, Vec2> {
  using type = Mat<E, 2>;
};
template <int E>
struct JacobianOf<E, GravityData> {
  using type = Mat<E, 2>;
};
template <int E>
struct JacobianOf<E, Vec<1>> {
  using type = Mat<E, 1>;
};
template <int E>
struct JacobianOf<E, Vec<4>> {
  using type = Mat<E, 4>;
};

// the I-th argument: p at kP, n at kN, o otherwise
template <int I, int kP, int kN, class O, class P, class N>
decltype(auto) sel(O&& o, P&& p, N&& n) {
  if constexpr (I == kP) {
    return std::forward<P>(p);
  } else if constexpr (I == kN) {
    return std::forward<N>(n);
  } else {
    return std::forward<O>(o);
  }
}
} // namespace imuchain

template <class Inner, int E, int kP, int kN, ImuExtrChain M, class... V>
struct ChainedImuExtrinsicsBase {
  static_assert(M != ImuExtrChain::None);
  static_assert((M == ImuExtrChain::Common) == (kP == kN));
  using J6 = Mat<E, 6>;

  explicit ChainedImuExtrinsicsBase(const Inner& inner) : inner_(inner) {}

 protected:
  // x0, x1: the appended variables (x1, x1J: Separate only)
  template <size_t... Is, class Values, class Jacobians>
  auto call(
      std::index_sequence<Is...>,
      Values&& values,
      Jacobians&& jacobians,
      const SE3& x0,
      const SE3* x1,
      Ref<J6>& x0J,
      Ref<J6>* x1J) const {
    const SE3& atP = std::get<kP>(values);
    const SE3& atN = std::get<kN>(values);
    // the links and cameras of the two rigs
    const SE3& linkP = M == ImuExtrChain::SharedLink ? x0 : atP;
    const SE3& linkN = M == ImuExtrChain::SharedLink ? x0 : (M == ImuExtrChain::Common ? atP : atN);
    const SE3& camP = M == ImuExtrChain::SharedLink ? atP : x0;
    const SE3& camN = M == ImuExtrChain::SharedLink
        ? atN
        : (M == ImuExtrChain::Separate ? *x1 : x0);
    const SE3 T_P = linkP * camP;
    const SE3 T_N = M == ImuExtrChain::Common ? T_P : SE3(linkN * camN);

    auto& jacP = std::get<kP>(jacobians);
    auto& jacN = std::get<kN>(jacobians);
    const bool need = !small_thing::isNull(jacP) || !small_thing::isNull(jacN) ||
        !small_thing::isNull(x0J) || (x1J != nullptr && !small_thing::isNull(*x1J));
    J6 jP, jN;
    Ref<J6> jPRef = need ? Ref<J6>(jP) : small_thing::NullRef();
    Ref<J6> jNRef = need && kP != kN ? Ref<J6>(jN) : small_thing::NullRef();

    auto maybeErr = inner_(
        imuchain::sel<int(Is), kP, kN>(std::get<Is>(values), T_P, T_N)...,
        imuchain::sel<int(Is), kP, kN>(std::get<Is>(jacobians), jPRef, jNRef)...);
    if (!yawdrift::hasValue(maybeErr) || !need) {
      return maybeErr;
    }

    if constexpr (M == ImuExtrChain::Common) {
      if (!small_thing::isNull(jacP)) {
        jacP = jP;
      }
      if (!small_thing::isNull(x0J)) {
        x0J = jP * linkP.Adj();
      }
    } else if constexpr (M == ImuExtrChain::Separate) {
      if (!small_thing::isNull(jacP)) {
        jacP = jP;
      }
      if (!small_thing::isNull(jacN)) {
        jacN = jN;
      }
      if (!small_thing::isNull(x0J)) {
        x0J = jP * linkP.Adj();
      }
      if (!small_thing::isNull(*x1J)) {
        *x1J = jN * linkN.Adj();
      }
    } else if constexpr (M == ImuExtrChain::SharedLink) {
      const Mat66 adLink = linkP.Adj();
      if (!small_thing::isNull(jacP)) {
        jacP = jP * adLink;
      }
      if (!small_thing::isNull(jacN)) {
        jacN = jN * adLink;
      }
      if (!small_thing::isNull(x0J)) {
        x0J = jP + jN;
      }
    } else { // SharedCam
      if (!small_thing::isNull(jacP)) {
        jacP = jP;
      }
      if (!small_thing::isNull(jacN)) {
        jacN = jN;
      }
      if (!small_thing::isNull(x0J)) {
        x0J = jP * linkP.Adj() + jN * linkN.Adj();
      }
    }
    return maybeErr;
  }

  Inner inner_;
};

// one appended variable (Common, SharedLink, SharedCam)
template <class Inner, int E, int kP, int kN, ImuExtrChain M, class... V>
struct ChainedImuExtrinsics : ChainedImuExtrinsicsBase<Inner, E, kP, kN, M, V...> {
  using Base = ChainedImuExtrinsicsBase<Inner, E, kP, kN, M, V...>;
  using Base::Base;

  auto operator()(
      const V&... values,
      const SE3& x0,
      Ref<typename imuchain::JacobianOf<E, V>::type>... jacobians,
      Ref<Mat<E, 6>> x0_Jacobian) const {
    return this->call(
        std::index_sequence_for<V...>{},
        std::forward_as_tuple(values...),
        std::forward_as_tuple(jacobians...),
        x0,
        nullptr,
        x0_Jacobian,
        nullptr);
  }
};

// two appended variables (Separate: the cameras of the prev and next rig)
template <class Inner, int E, int kP, int kN, class... V>
struct ChainedImuExtrinsics<Inner, E, kP, kN, ImuExtrChain::Separate, V...>
    : ChainedImuExtrinsicsBase<Inner, E, kP, kN, ImuExtrChain::Separate, V...> {
  using Base = ChainedImuExtrinsicsBase<Inner, E, kP, kN, ImuExtrChain::Separate, V...>;
  using Base::Base;

  auto operator()(
      const V&... values,
      const SE3& x0,
      const SE3& x1,
      Ref<typename imuchain::JacobianOf<E, V>::type>... jacobians,
      Ref<Mat<E, 6>> x0_Jacobian,
      Ref<Mat<E, 6>> x1_Jacobian) const {
    return this->call(
        std::index_sequence_for<V...>{},
        std::forward_as_tuple(values...),
        std::forward_as_tuple(jacobians...),
        x0,
        &x1,
        x0_Jacobian,
        &x1_Jacobian);
  }
};

// ChainedImuExtrinsics for an inner factor whose variables are `innerVars...` (their value types
// are taken from them; the ones at kP / kN are the direct form's extrinsics, only their type is used)
template <ImuExtrChain M, int kP, int kN, class Inner, class... Vars>
auto chainedImuExtrinsicsFor(const Inner& inner, const Vars&... /* innerVars */) {
  return ChainedImuExtrinsics<
      Inner,
      9,
      kP,
      kN,
      M,
      std::decay_t<decltype(std::declval<const Vars&>().value)>...>(inner);
}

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

Vec9 evaluateSecondaryImuInertialFactor(
    const PreIntegrationData& preintegrationData,
    const Vec3& earthRateWorld,
    const Vec2* earthH,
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
    Ref<Mat92> gravityWorld_Jacobian,
    Ref<Mat92> earthH_Jacobian) {
  if (earthH == nullptr) {
    return SecondaryImuInertialFactor(preintegrationData, earthRateWorld)(
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        prev_T_imu_bodyImu,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        next_T_imu_bodyImu,
        gravityWorld,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        prev_T_imu_bodyImu_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        next_T_imu_bodyImu_Jacobian,
        gravityWorld_Jacobian);
  }
  return SecondaryImuInertialFactorEarthH(preintegrationData, earthRateWorld)(
      calib,
      prev_T_bodyImu_world,
      prev_bodyImu_vel_world,
      prev_bodyImu_omega,
      prev_T_imu_bodyImu,
      next_T_bodyImu_world,
      next_bodyImu_vel_world,
      next_bodyImu_omega,
      next_T_imu_bodyImu,
      gravityWorld,
      *earthH,
      calib_Jacobian,
      prev_T_bodyImu_world_Jacobian,
      prev_bodyImu_vel_world_Jacobian,
      prev_bodyImu_omega_Jacobian,
      prev_T_imu_bodyImu_Jacobian,
      next_T_bodyImu_world_Jacobian,
      next_bodyImu_vel_world_Jacobian,
      next_bodyImu_omega_Jacobian,
      next_T_imu_bodyImu_Jacobian,
      gravityWorld_Jacobian,
      earthH_Jacobian);
}

Vec9 evaluateSecondaryImuInertialFactorCommon(
    const PreIntegrationData& preintegrationData,
    const Vec3& earthRateWorld,
    const Vec2* earthH,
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
    Ref<Mat92> gravityWorld_Jacobian,
    Ref<Mat92> earthH_Jacobian) {
  if (earthH == nullptr) {
    return SecondaryImuInertialFactor(preintegrationData, earthRateWorld)(
        calib,
        prev_T_bodyImu_world,
        prev_bodyImu_vel_world,
        prev_bodyImu_omega,
        next_T_bodyImu_world,
        next_bodyImu_vel_world,
        next_bodyImu_omega,
        common_T_imu_bodyImu,
        gravityWorld,
        calib_Jacobian,
        prev_T_bodyImu_world_Jacobian,
        prev_bodyImu_vel_world_Jacobian,
        prev_bodyImu_omega_Jacobian,
        next_T_bodyImu_world_Jacobian,
        next_bodyImu_vel_world_Jacobian,
        next_bodyImu_omega_Jacobian,
        common_T_imu_bodyImu_Jacobian,
        gravityWorld_Jacobian);
  }
  return SecondaryImuInertialFactorEarthH(preintegrationData, earthRateWorld)(
      calib,
      prev_T_bodyImu_world,
      prev_bodyImu_vel_world,
      prev_bodyImu_omega,
      next_T_bodyImu_world,
      next_bodyImu_vel_world,
      next_bodyImu_omega,
      common_T_imu_bodyImu,
      gravityWorld,
      *earthH,
      calib_Jacobian,
      prev_T_bodyImu_world_Jacobian,
      prev_bodyImu_vel_world_Jacobian,
      prev_bodyImu_omega_Jacobian,
      next_T_bodyImu_world_Jacobian,
      next_bodyImu_vel_world_Jacobian,
      next_bodyImu_omega_Jacobian,
      common_T_imu_bodyImu_Jacobian,
      gravityWorld_Jacobian,
      earthH_Jacobian);
}

namespace {
// evaluateInertialFactorVariant for a chained second IMU: the ChainedImuExtrinsics of mode M around
// `inner`, whose values and Jacobians (with placeholders at kP, kN) are vals and jacs
template <ImuExtrChain M, int kP, int kN, class Inner, class... V, class... JR, size_t... Is>
Vec9 callChained(
    std::index_sequence<Is...>,
    const Inner& inner,
    const std::tuple<const V&...>& vals,
    const std::tuple<JR...>& jacs,
    const InertialFactorArgs& a,
    InertialFactorJacobians* j) {
  using IJ = InertialFactorJacobians;
  const auto R = [j](Mat96 IJ::*m) { return j ? Ref<Mat96>(j->*m) : Ref<Mat96>(NullRef()); };
  const ChainedImuExtrinsics<Inner, 9, kP, kN, M, std::decay_t<V>...> f(inner);
  if constexpr (M == ImuExtrChain::Common) {
    return f(
        imuchain::sel<int(Is), kP, kN>(std::get<Is>(vals), a.prevLink, a.prevLink)...,
        a.prevCam,
        imuchain::sel<int(Is), kP, kN>(std::get<Is>(jacs), R(&IJ::prevLink), R(&IJ::prevLink))...,
        R(&IJ::prevCam));
  } else if constexpr (M == ImuExtrChain::Separate) {
    return f(
        imuchain::sel<int(Is), kP, kN>(std::get<Is>(vals), a.prevLink, a.nextLink)...,
        a.prevCam,
        a.nextCam,
        imuchain::sel<int(Is), kP, kN>(std::get<Is>(jacs), R(&IJ::prevLink), R(&IJ::nextLink))...,
        R(&IJ::prevCam),
        R(&IJ::nextCam));
  } else if constexpr (M == ImuExtrChain::SharedLink) {
    return f(
        imuchain::sel<int(Is), kP, kN>(std::get<Is>(vals), a.prevCam, a.nextCam)...,
        a.prevLink,
        imuchain::sel<int(Is), kP, kN>(std::get<Is>(jacs), R(&IJ::prevCam), R(&IJ::nextCam))...,
        R(&IJ::prevLink));
  } else {
    return f(
        imuchain::sel<int(Is), kP, kN>(std::get<Is>(vals), a.prevLink, a.nextLink)...,
        a.prevCam,
        imuchain::sel<int(Is), kP, kN>(std::get<Is>(jacs), R(&IJ::prevLink), R(&IJ::nextLink))...,
        R(&IJ::prevCam));
  }
}

template <int kP, int kN, class Inner, class... V, class... JR>
Vec9 chainDispatch(
    const Inner& inner,
    const std::tuple<const V&...>& vals,
    const std::tuple<JR...>& jacs,
    const InertialFactorArgs& a,
    InertialFactorJacobians* j) {
  const auto seq = std::index_sequence_for<V...>{};
  if constexpr (kP == kN) {
    XR_CHECK(a.chain == ImuExtrChain::Common);
    return callChained<ImuExtrChain::Common, kP, kN>(seq, inner, vals, jacs, a, j);
  } else {
    if (a.chain == ImuExtrChain::Separate) {
      return callChained<ImuExtrChain::Separate, kP, kN>(seq, inner, vals, jacs, a, j);
    }
    if (a.chain == ImuExtrChain::SharedLink) {
      return callChained<ImuExtrChain::SharedLink, kP, kN>(seq, inner, vals, jacs, a, j);
    }
    XR_CHECK(a.chain == ImuExtrChain::SharedCam);
    return callChained<ImuExtrChain::SharedCam, kP, kN>(seq, inner, vals, jacs, a, j);
  }
}

Vec9 evaluateChainedSecondary(
    const PreIntegrationData& pd,
    const Vec3& earthRateWorld,
    const InertialFactorArgs& a,
    InertialFactorJacobians* j) {
  const auto J = [j](auto member) {
    using M = std::decay_t<decltype(j->*member)>;
    return j ? Ref<M>(j->*member) : Ref<M>(NullRef());
  };
  using IJ = InertialFactorJacobians;
  const SE3 X; // placeholder at the extrinsics' places (replaced by the chain's variables)
  const auto NX = []() { return Ref<Mat96>(NullRef()); };
  const bool common = a.chain == ImuExtrChain::Common;
  // the inner factor with its tail (variables after the extrinsics), common or separate form
  const auto run = [&](const auto& innerC, const auto& innerS, auto tailVals, auto tailJacs) {
    if (common) {
      return chainDispatch<7, 7>(
          innerC,
          std::tuple_cat(
              std::forward_as_tuple(
                  a.calib, a.prevT, a.prevVel, a.prevOmega, a.nextT, a.nextVel, a.nextOmega, X),
              tailVals),
          std::tuple_cat(
              std::make_tuple(
                  J(&IJ::calib), J(&IJ::prevT), J(&IJ::prevVel), J(&IJ::prevOmega), J(&IJ::nextT),
                  J(&IJ::nextVel), J(&IJ::nextOmega), NX()),
              tailJacs),
          a,
          j);
    }
    return chainDispatch<4, 8>(
        innerS,
        std::tuple_cat(
            std::forward_as_tuple(
                a.calib, a.prevT, a.prevVel, a.prevOmega, X, a.nextT, a.nextVel, a.nextOmega, X),
            tailVals),
        std::tuple_cat(
            std::make_tuple(
                J(&IJ::calib), J(&IJ::prevT), J(&IJ::prevVel), J(&IJ::prevOmega), NX(),
                J(&IJ::nextT), J(&IJ::nextVel), J(&IJ::nextOmega), NX()),
            tailJacs),
        a,
        j);
  };
  if (!a.scaleKnots) {
    if (a.earthH) {
      const SecondaryImuInertialFactorEarthH f(pd, earthRateWorld);
      return run(
          f, f, std::forward_as_tuple(a.gravity, *a.earthH),
          std::make_tuple(J(&IJ::gravity), J(&IJ::earthH)));
    }
    const SecondaryImuInertialFactor f(pd, earthRateWorld);
    return run(f, f, std::forward_as_tuple(a.gravity), std::make_tuple(J(&IJ::gravity)));
  }
  const SecondaryImuInertialFactorScaleKnots f(
      pd, a.alpha, a.nominalGravity, earthRateWorld, a.scaleActive);
  if (a.yawPath) {
    return run(
        SecondaryImuScaleKnotsDriftedCommon(f, a.yawPath, a.yawRigA, a.yawRigB, a.yawKnot0),
        SecondaryImuScaleKnotsDrifted(f, a.yawPath, a.yawRigA, a.yawRigB, a.yawKnot0),
        std::forward_as_tuple(a.scalePrev, a.scaleNext, a.knotA, a.knotB),
        std::make_tuple(J(&IJ::scalePrev), J(&IJ::scaleNext), J(&IJ::knotA), J(&IJ::knotB)));
  }
  if (a.earthH) {
    const SecondaryImuInertialFactorScaleKnotsEarthH fe(f);
    return run(
        fe, fe, std::forward_as_tuple(a.scalePrev, a.scaleNext, *a.earthH),
        std::make_tuple(J(&IJ::scalePrev), J(&IJ::scaleNext), J(&IJ::earthH)));
  }
  return run(
      f, f, std::forward_as_tuple(a.scalePrev, a.scaleNext),
      std::make_tuple(J(&IJ::scalePrev), J(&IJ::scaleNext)));
}
} // namespace

Vec9 evaluateInertialFactorVariant(
    const PreIntegrationData& pd,
    const Vec3& earthRateWorld,
    const InertialFactorArgs& a,
    InertialFactorJacobians* j) {
  if (j) {
    j->calib.resize(9, a.calib.estOpts->errorStateSize());
  }
  // the Jacobian of a member of InertialFactorJacobians, or NullRef() without them
  const auto J = [j](auto member) {
    using M = std::decay_t<decltype(j->*member)>;
    return j ? Ref<M>(j->*member) : Ref<M>(NullRef());
  };
  using IJ = InertialFactorJacobians;
  XR_CHECK(a.yawPath == nullptr || (a.scaleKnots && a.earthH == nullptr));
  if (!a.secondary) {
    if (!a.scaleKnots) {
      if (a.earthH) {
        return InertialFactorEarthH(pd, earthRateWorld)(
            a.calib, a.prevT, a.prevVel, a.nextT, a.nextVel, a.gravity, *a.earthH,
            J(&IJ::calib), J(&IJ::prevT), J(&IJ::prevVel), J(&IJ::nextT), J(&IJ::nextVel),
            J(&IJ::gravity), J(&IJ::earthH));
      }
      return InertialFactor(pd, earthRateWorld)(
          a.calib, a.prevT, a.prevVel, a.nextT, a.nextVel, a.gravity,
          J(&IJ::calib), J(&IJ::prevT), J(&IJ::prevVel), J(&IJ::nextT), J(&IJ::nextVel),
          J(&IJ::gravity));
    }
    const InertialFactorScaleKnots f(pd, a.alpha, a.nominalGravity, earthRateWorld, a.scaleActive);
    if (a.yawPath) {
      return MainImuScaleKnotsDrifted(f, a.yawPath, a.yawRigA, a.yawRigB, a.yawKnot0)(
          a.calib, a.prevT, a.prevVel, a.nextT, a.nextVel, a.scalePrev, a.scaleNext, a.knotA,
          a.knotB, J(&IJ::calib), J(&IJ::prevT), J(&IJ::prevVel), J(&IJ::nextT), J(&IJ::nextVel),
          J(&IJ::scalePrev), J(&IJ::scaleNext), J(&IJ::knotA), J(&IJ::knotB));
    }
    if (a.earthH) {
      return InertialFactorScaleKnotsEarthH(f)(
          a.calib, a.prevT, a.prevVel, a.nextT, a.nextVel, a.scalePrev, a.scaleNext, *a.earthH,
          J(&IJ::calib), J(&IJ::prevT), J(&IJ::prevVel), J(&IJ::nextT), J(&IJ::nextVel),
          J(&IJ::scalePrev), J(&IJ::scaleNext), J(&IJ::earthH));
    }
    return f(
        a.calib, a.prevT, a.prevVel, a.nextT, a.nextVel, a.scalePrev, a.scaleNext,
        J(&IJ::calib), J(&IJ::prevT), J(&IJ::prevVel), J(&IJ::nextT), J(&IJ::nextVel),
        J(&IJ::scalePrev), J(&IJ::scaleNext));
  }
  if (a.chain != ImuExtrChain::None) {
    return evaluateChainedSecondary(pd, earthRateWorld, a, j);
  }
  if (!a.scaleKnots) {
    if (a.commonExtrinsics) {
      return evaluateSecondaryImuInertialFactorCommon(
          pd, earthRateWorld, a.earthH, a.calib, a.prevT, a.prevVel, a.prevOmega, a.nextT,
          a.nextVel, a.nextOmega, a.prevExtr, a.gravity, J(&IJ::calib), J(&IJ::prevT),
          J(&IJ::prevVel), J(&IJ::prevOmega), J(&IJ::nextT), J(&IJ::nextVel), J(&IJ::nextOmega),
          J(&IJ::prevExtr), J(&IJ::gravity), a.earthH ? J(&IJ::earthH) : Ref<Mat92>(NullRef()));
    }
    return evaluateSecondaryImuInertialFactor(
        pd, earthRateWorld, a.earthH, a.calib, a.prevT, a.prevVel, a.prevOmega, a.prevExtr,
        a.nextT, a.nextVel, a.nextOmega, a.nextExtr, a.gravity, J(&IJ::calib), J(&IJ::prevT),
        J(&IJ::prevVel), J(&IJ::prevOmega), J(&IJ::prevExtr), J(&IJ::nextT), J(&IJ::nextVel),
        J(&IJ::nextOmega), J(&IJ::nextExtr), J(&IJ::gravity),
        a.earthH ? J(&IJ::earthH) : Ref<Mat92>(NullRef()));
  }
  const SecondaryImuInertialFactorScaleKnots f(
      pd, a.alpha, a.nominalGravity, earthRateWorld, a.scaleActive);
  if (a.yawPath && a.commonExtrinsics) {
    return SecondaryImuScaleKnotsDriftedCommon(f, a.yawPath, a.yawRigA, a.yawRigB, a.yawKnot0)(
        a.calib, a.prevT, a.prevVel, a.prevOmega, a.nextT, a.nextVel, a.nextOmega, a.prevExtr,
        a.scalePrev, a.scaleNext, a.knotA, a.knotB, J(&IJ::calib), J(&IJ::prevT),
        J(&IJ::prevVel), J(&IJ::prevOmega), J(&IJ::nextT), J(&IJ::nextVel), J(&IJ::nextOmega),
        J(&IJ::prevExtr), J(&IJ::scalePrev), J(&IJ::scaleNext), J(&IJ::knotA), J(&IJ::knotB));
  }
  if (a.yawPath) {
    return SecondaryImuScaleKnotsDrifted(f, a.yawPath, a.yawRigA, a.yawRigB, a.yawKnot0)(
        a.calib, a.prevT, a.prevVel, a.prevOmega, a.prevExtr, a.nextT, a.nextVel, a.nextOmega,
        a.nextExtr, a.scalePrev, a.scaleNext, a.knotA, a.knotB, J(&IJ::calib), J(&IJ::prevT),
        J(&IJ::prevVel), J(&IJ::prevOmega), J(&IJ::prevExtr), J(&IJ::nextT), J(&IJ::nextVel),
        J(&IJ::nextOmega), J(&IJ::nextExtr), J(&IJ::scalePrev), J(&IJ::scaleNext),
        J(&IJ::knotA), J(&IJ::knotB));
  }
  if (a.earthH && a.commonExtrinsics) {
    return SecondaryImuInertialFactorScaleKnotsEarthH(f)(
        a.calib, a.prevT, a.prevVel, a.prevOmega, a.nextT, a.nextVel, a.nextOmega, a.prevExtr,
        a.scalePrev, a.scaleNext, *a.earthH, J(&IJ::calib), J(&IJ::prevT), J(&IJ::prevVel),
        J(&IJ::prevOmega), J(&IJ::nextT), J(&IJ::nextVel), J(&IJ::nextOmega), J(&IJ::prevExtr),
        J(&IJ::scalePrev), J(&IJ::scaleNext), J(&IJ::earthH));
  }
  if (a.earthH) {
    return SecondaryImuInertialFactorScaleKnotsEarthH(f)(
        a.calib, a.prevT, a.prevVel, a.prevOmega, a.prevExtr, a.nextT, a.nextVel, a.nextOmega,
        a.nextExtr, a.scalePrev, a.scaleNext, *a.earthH, J(&IJ::calib), J(&IJ::prevT),
        J(&IJ::prevVel), J(&IJ::prevOmega), J(&IJ::prevExtr), J(&IJ::nextT), J(&IJ::nextVel),
        J(&IJ::nextOmega), J(&IJ::nextExtr), J(&IJ::scalePrev), J(&IJ::scaleNext),
        J(&IJ::earthH));
  }
  if (a.commonExtrinsics) {
    return f(
        a.calib, a.prevT, a.prevVel, a.prevOmega, a.nextT, a.nextVel, a.nextOmega, a.prevExtr,
        a.scalePrev, a.scaleNext, J(&IJ::calib), J(&IJ::prevT), J(&IJ::prevVel),
        J(&IJ::prevOmega), J(&IJ::nextT), J(&IJ::nextVel), J(&IJ::nextOmega), J(&IJ::prevExtr),
        J(&IJ::scalePrev), J(&IJ::scaleNext));
  }
  return f(
      a.calib, a.prevT, a.prevVel, a.prevOmega, a.prevExtr, a.nextT, a.nextVel, a.nextOmega,
      a.nextExtr, a.scalePrev, a.scaleNext, J(&IJ::calib), J(&IJ::prevT), J(&IJ::prevVel),
      J(&IJ::prevOmega), J(&IJ::prevExtr), J(&IJ::nextT), J(&IJ::nextVel), J(&IJ::nextOmega),
      J(&IJ::nextExtr), J(&IJ::scalePrev), J(&IJ::scaleNext));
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

void SingleSessionProblem::earthRateHorizontal_init(double priorStd) {
  XR_CHECK(!earthRateHOn_);
  XR_CHECK_GT(priorStd, 0.0);
  XR_CHECK(yawKnots_.empty(), "Estimated horizontal Earth rate with the yaw-drift knots");
  earthRateHOn_ = true;
  earthRateH_.value = earthRateWorld_.head<2>();
  // (no ordering key: it takes the largest of its neighbours, the last rig's, so it goes to the
  // end of the reduced system; a key of +inf would be passed on to every unkeyed neighbour)
  const double sqrtH = 1.0 / priorStd;
  opt_.addFactor(
      [sqrtH](const Vec2& h, Ref<Mat22>&& hJacobian) -> Vec2 {
        if (!isNull(hJacobian)) {
          hJacobian = sqrtH * Mat22::Identity();
        }
        return sqrtH * h;
      },
      earthRateH_);
}

Mat99 SingleSessionProblem::inertialInformation(
    const PreIntegrationData& preintegrationData,
    double dtSec,
    int imuIndex) const {
  if (!inertialDiagSigmas_.has_value()) {
    return visual_inertial_ba::inertialInformation(preintegrationData);
  }
  // the error is (rotation [rad], velocity [m/s], position [m]), see InertialFactor::evaluate;
  // each block is isotropic, so the frame it is expressed in does not matter
  const Vec3 sigma = (imuIndex > 0 && inertialDiagSigmasExtra_.has_value())
      ? inertialDiagSigmasExtra_->sigmas(dtSec)
      : inertialDiagSigmas_->sigmas(dtSec);
  XR_CHECK(
      sigma[0] > 0.0 && sigma[1] > 0.0 && sigma[2] > 0.0,
      "--inertial-diag-sigmas: non-positive sigma at dt {} s",
      dtSec);
  Mat99 H = Mat99::Zero();
  for (int i = 0; i < 9; i++) {
    const double s = sigma[i / 3]; // rows 0-2 rotation, 3-5 velocity, 6-8 position
    H(i, i) = 1.0 / (s * s);
  }
  return H;
}

std::pair<small_thing::FactorStoreBase*, int64_t> SingleSessionProblem::addInertialFactorChained(
    int64_t prevRigIndex,
    int64_t nextRigIndex,
    int imuIndex,
    int parentCam,
    const PreIntegrationData& preintegrationData,
    const SoftLossType& imuErrorLoss,
    const Mat99& H) {
  auto& prevPoseVar = inertialPose(prevRigIndex);
  auto& nextPoseVar = inertialPose(nextRigIndex);
  auto& calibVar = imuCalib(prevRigIndex, imuIndex).var;
  auto& prevT = prevPoseVar.T_bodyImu_world;
  auto& prevVel = prevPoseVar.vel_world;
  auto& prevOmega = prevPoseVar.omega;
  auto& nextT = nextPoseVar.T_bodyImu_world;
  auto& nextVel = nextPoseVar.vel_world;
  auto& nextOmega = nextPoseVar.omega;

  // the link T_imu_cam (the IMU's extrinsics windows) and the camera extrinsics T_cam_bodyImu (the
  // camera's windows) of the two rigs. The two kinds of windows are made alike (initImuExtrinsics,
  // initCamExtrinsics: the same rig ranges), so the factors are Common or Separate; SharedLink /
  // SharedCam come with one of them at factory (a single constant variable)
  const int64_t prevLinkIndex = findOrDie(rigImuToExtrIndex_, {prevRigIndex, imuIndex});
  const int64_t nextLinkIndex = findOrDie(rigImuToExtrIndex_, {nextRigIndex, imuIndex});
  XR_CHECK(
      rigCamToExtrIndex_.count({prevRigIndex, parentCam}) > 0 &&
          rigCamToExtrIndex_.count({nextRigIndex, parentCam}) > 0,
      "IMU {} chained through camera {}: the camera has no extrinsics variable at rig {} or {}",
      imuIndex,
      parentCam,
      prevRigIndex,
      nextRigIndex);
  const int64_t prevCamIndex = findOrDie(rigCamToExtrIndex_, {prevRigIndex, parentCam});
  const int64_t nextCamIndex = findOrDie(rigCamToExtrIndex_, {nextRigIndex, parentCam});
  auto& prevLink = Ts_Imu_BodyImu_[prevLinkIndex].var;
  auto& nextLink = Ts_Imu_BodyImu_[nextLinkIndex].var;
  auto& prevCam = Ts_Cam_BodyImu_[prevCamIndex].var;
  auto& nextCam = Ts_Cam_BodyImu_[nextCamIndex].var;
  const bool sameLink = prevLinkIndex == nextLinkIndex;
  const bool sameCam = prevCamIndex == nextCamIndex;

  using Added = std::pair<small_thing::FactorStoreBase*, int64_t>;
  // the chained factor around the inner factor (innerC: its common form, extrinsics at 7; innerS:
  // the separate form, at 4 and 8), with the variables tail... after the extrinsics
  const auto add = [&](const auto& innerC, const auto& innerS, auto&... tail) -> Added {
    if (sameLink && sameCam) {
      return Added(opt_.addFactor(
          chainedImuExtrinsicsFor<ImuExtrChain::Common, 7, 7>(
              innerC, calibVar, prevT, prevVel, prevOmega, nextT, nextVel, nextOmega, prevLink, tail...),
          H, imuErrorLoss,
          calibVar, prevT, prevVel, prevOmega, nextT, nextVel, nextOmega, prevLink, tail...,
          prevCam));
    }
    if (!sameLink && !sameCam) {
      return Added(opt_.addFactor(
          chainedImuExtrinsicsFor<ImuExtrChain::Separate, 4, 8>(
              innerS, calibVar, prevT, prevVel, prevOmega, prevLink, nextT, nextVel, nextOmega,
              nextLink, tail...),
          H, imuErrorLoss,
          calibVar, prevT, prevVel, prevOmega, prevLink, nextT, nextVel, nextOmega, nextLink,
          tail..., prevCam, nextCam));
    }
    if (sameLink) {
      return Added(opt_.addFactor(
          chainedImuExtrinsicsFor<ImuExtrChain::SharedLink, 4, 8>(
              innerS, calibVar, prevT, prevVel, prevOmega, prevCam, nextT, nextVel, nextOmega,
              nextCam, tail...),
          H, imuErrorLoss,
          calibVar, prevT, prevVel, prevOmega, prevCam, nextT, nextVel, nextOmega, nextCam,
          tail..., prevLink));
    }
    return Added(opt_.addFactor(
        chainedImuExtrinsicsFor<ImuExtrChain::SharedCam, 4, 8>(
            innerS, calibVar, prevT, prevVel, prevOmega, prevLink, nextT, nextVel, nextOmega,
            nextLink, tail...),
        H, imuErrorLoss,
        calibVar, prevT, prevVel, prevOmega, prevLink, nextT, nextVel, nextOmega, nextLink,
        tail..., prevCam));
  };

  // the variants as in addInertialFactor's direct form
  if (!scaleKnots_.empty()) {
    XR_CHECK(gravityKnots_.empty(), "Scale knots and gravity knots cannot be used together");
    const int64_t midTimestampUs = (prevPoseVar.timestampUs + nextPoseVar.timestampUs) / 2;
    const auto [knot, alpha] = scaleKnotAt(midTimestampUs);
    const SecondaryImuInertialFactorScaleKnots scaledFactor(
        preintegrationData, alpha, gravityWorld().value.vec, earthRateWorld_, &scaleKnotsActive_);
    if (!yawKnots_.empty()) {
      XR_CHECK(
          !earthRateHOn_ &&
              (earthRateFixedWithYawKnots_ ||
               (earthRateWorld_.x() == 0.0 && earthRateWorld_.y() == 0.0)),
          "Yaw-drift knots with a horizontal Earth rate (the knots need a yaw-invariant factor)");
      const int yawRigA = findOrDie(yawRigOrder_, prevRigIndex);
      const int yawRigB = findOrDie(yawRigOrder_, nextRigIndex);
      const int yawKnot = yawPath_.knotPairFor(yawRigA, yawRigB);
      XR_CHECK_GE(yawKnot, 0, "Two consecutive rigs more than a yaw-knot interval apart");
      return add(
          SecondaryImuScaleKnotsDriftedCommon(scaledFactor, &yawPath_, yawRigA, yawRigB, yawKnot),
          SecondaryImuScaleKnotsDrifted(scaledFactor, &yawPath_, yawRigA, yawRigB, yawKnot),
          scaleKnots_[knot],
          scaleKnots_[knot + 1],
          yawKnots_[yawKnot],
          yawKnots_[yawKnot + 1]);
    }
    if (earthRateHOn_) {
      const SecondaryImuInertialFactorScaleKnotsEarthH f(scaledFactor);
      return add(f, f, scaleKnots_[knot], scaleKnots_[knot + 1], earthRateH_);
    }
    return add(scaledFactor, scaledFactor, scaleKnots_[knot], scaleKnots_[knot + 1]);
  }
  if (!gravityKnots_.empty()) {
    // (the gravity knots of the main IMU's factors; build_parity 2026-12-10)
    XR_CHECK(!earthRateHOn_ && yawKnots_.empty(), "Secondary IMU with gravity knots: no horizontal Earth rate, no yaw knots");
    const auto [knot, alpha] = gravityKnotAt((prevPoseVar.timestampUs + nextPoseVar.timestampUs) / 2);
    const SecondaryImuInertialFactorGravityKnots f(preintegrationData, alpha, earthRateWorld_);
    return add(f, f, gravityKnots_[knot], gravityKnots_[knot + 1]);
  }
  if (earthRateHOn_) {
    const SecondaryImuInertialFactorEarthH f(preintegrationData, earthRateWorld_);
    return add(f, f, *gravityWorld_, earthRateH_);
  }
  const SecondaryImuInertialFactor f(preintegrationData, earthRateWorld_);
  return add(f, f, *gravityWorld_);
}

void SingleSessionProblem::addInertialFactor(
    int64_t prevRigIndex,
    int64_t nextRigIndex,
    int imuIndex,
    const PreIntegrationData& preintegrationData,
    const SoftLossType& imuErrorLoss,
    double sigmaInfl) {
  auto& prevPoseVar = inertialPose(prevRigIndex);
  auto& nextPoseVar = inertialPose(nextRigIndex);
  // information matrix (the same for every variant of the factor below)
  Mat99 H = inertialInformation(
      preintegrationData, (nextPoseVar.timestampUs - prevPoseVar.timestampUs) * 1e-6, imuIndex);
  if (sigmaInfl != 1.0) {
    H /= sigmaInfl * sigmaInfl;
  }
  auto& calibVar = imuCalib(prevRigIndex, imuIndex).var;
  small_thing::FactorStoreBase* factorStorePtr;
  int64_t factorIndex;

  XR_CHECK_EQ(preintegrationData.J.cols(), calibVar.getTangentDim());

  // (scale knots and drift knots: the same knots in every IMU's factors; gravity knots: main IMU
  // only)
  if (const int parentCam = imuIndex >= 1 ? imuExtrParentCam(imuIndex) : -1; parentCam >= 0) {
    // extrinsics chained through a camera (--imu-extr-parent-cam)
    std::tie(factorStorePtr, factorIndex) = addInertialFactorChained(
        prevRigIndex, nextRigIndex, imuIndex, parentCam, preintegrationData, imuErrorLoss, H);
  } else if (!scaleKnots_.empty() && imuIndex == 0) {
    XR_CHECK(gravityKnots_.empty(), "Scale knots and gravity knots cannot be used together");
    const int64_t midTimestampUs = (prevPoseVar.timestampUs + nextPoseVar.timestampUs) / 2;
    const auto [knot, alpha] = scaleKnotAt(midTimestampUs);
    const InertialFactorScaleKnots scaledFactor(
        preintegrationData, alpha, gravityWorld().value.vec, earthRateWorld_, &scaleKnotsActive_);
    if (!yawKnots_.empty()) {
      // (a fixed horizontal part is accepted with --earth-rate-gps: the factor then sees rig A's
      // heading without the knots' yaw at A, see setEarthRateWorld)
      XR_CHECK(
          !earthRateHOn_ &&
              (earthRateFixedWithYawKnots_ ||
               (earthRateWorld_.x() == 0.0 && earthRateWorld_.y() == 0.0)),
          "Yaw-drift knots with a horizontal Earth rate (the knots need a yaw-invariant factor)");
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
    } else if (earthRateHOn_) {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          InertialFactorScaleKnotsEarthH(scaledFactor),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          scaleKnots_[knot],
          scaleKnots_[knot + 1],
          earthRateH_);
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
  } else if (!scaleKnots_.empty()) { // imuIndex >= 1
    XR_CHECK(gravityKnots_.empty(), "Scale knots and gravity knots cannot be used together");
    const int64_t midTimestampUs = (prevPoseVar.timestampUs + nextPoseVar.timestampUs) / 2;
    const auto [knot, alpha] = scaleKnotAt(midTimestampUs);
    const SecondaryImuInertialFactorScaleKnots scaledFactor(
        preintegrationData, alpha, gravityWorld().value.vec, earthRateWorld_, &scaleKnotsActive_);
    const int64_t prevImuExtrinsicsIndex = findOrDie(rigImuToExtrIndex_, {prevRigIndex, imuIndex});
    const int64_t nextImuExtrinsicsIndex = findOrDie(rigImuToExtrIndex_, {nextRigIndex, imuIndex});
    const bool commonExtrinsics = prevImuExtrinsicsIndex == nextImuExtrinsicsIndex;
    auto& prev_T_Imu_BodyImu_var = Ts_Imu_BodyImu_[prevImuExtrinsicsIndex].var;
    auto& next_T_Imu_BodyImu_var = Ts_Imu_BodyImu_[nextImuExtrinsicsIndex].var;
    if (!yawKnots_.empty()) {
      // (as for the main IMU's factor)
      XR_CHECK(
          !earthRateHOn_ &&
              (earthRateFixedWithYawKnots_ ||
               (earthRateWorld_.x() == 0.0 && earthRateWorld_.y() == 0.0)),
          "Yaw-drift knots with a horizontal Earth rate (the knots need a yaw-invariant factor)");
      const int yawRigA = findOrDie(yawRigOrder_, prevRigIndex);
      const int yawRigB = findOrDie(yawRigOrder_, nextRigIndex);
      const int yawKnot = yawPath_.knotPairFor(yawRigA, yawRigB);
      XR_CHECK_GE(yawKnot, 0, "Two consecutive rigs more than a yaw-knot interval apart");
      if (commonExtrinsics) {
        std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
            SecondaryImuScaleKnotsDriftedCommon(scaledFactor, &yawPath_, yawRigA, yawRigB, yawKnot),
            H,
            imuErrorLoss,
            calibVar,
            prevPoseVar.T_bodyImu_world,
            prevPoseVar.vel_world,
            prevPoseVar.omega,
            nextPoseVar.T_bodyImu_world,
            nextPoseVar.vel_world,
            nextPoseVar.omega,
            prev_T_Imu_BodyImu_var,
            scaleKnots_[knot],
            scaleKnots_[knot + 1],
            yawKnots_[yawKnot],
            yawKnots_[yawKnot + 1]);
      } else {
        std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
            SecondaryImuScaleKnotsDrifted(scaledFactor, &yawPath_, yawRigA, yawRigB, yawKnot),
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
            scaleKnots_[knot],
            scaleKnots_[knot + 1],
            yawKnots_[yawKnot],
            yawKnots_[yawKnot + 1]);
      }
    } else if (earthRateHOn_ && commonExtrinsics) {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          SecondaryImuInertialFactorScaleKnotsEarthH(scaledFactor),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          prevPoseVar.omega,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          nextPoseVar.omega,
          prev_T_Imu_BodyImu_var,
          scaleKnots_[knot],
          scaleKnots_[knot + 1],
          earthRateH_);
    } else if (earthRateHOn_) {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          SecondaryImuInertialFactorScaleKnotsEarthH(scaledFactor),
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
          scaleKnots_[knot],
          scaleKnots_[knot + 1],
          earthRateH_);
    } else if (commonExtrinsics) {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          SecondaryImuInertialFactorScaleKnots(scaledFactor),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          prevPoseVar.omega,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          nextPoseVar.omega,
          prev_T_Imu_BodyImu_var,
          scaleKnots_[knot],
          scaleKnots_[knot + 1]);
    } else {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          SecondaryImuInertialFactorScaleKnots(scaledFactor),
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
          scaleKnots_[knot],
          scaleKnots_[knot + 1]);
    }
  } else if (!gravityKnots_.empty() && imuIndex == 0) {
    XR_CHECK(yawKnots_.empty(), "Yaw-drift knots need the scale knots (--scale-knot-sec)");
    const auto [knot, alpha] =
        gravityKnotAt((prevPoseVar.timestampUs + nextPoseVar.timestampUs) / 2);
    const InertialFactorGravityKnots gravityFactor(preintegrationData, alpha, earthRateWorld_);
    if (earthRateHOn_) {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          InertialFactorGravityKnotsEarthH(gravityFactor),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          gravityKnots_[knot],
          gravityKnots_[knot + 1],
          earthRateH_);
    } else {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          InertialFactorGravityKnots(gravityFactor),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          gravityKnots_[knot],
          gravityKnots_[knot + 1]);
    }
  } else if (imuIndex == 0 && earthRateHOn_) {
    std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
        InertialFactorEarthH(preintegrationData, earthRateWorld_),
        H,
        imuErrorLoss,
        calibVar,
        prevPoseVar.T_bodyImu_world,
        prevPoseVar.vel_world,
        nextPoseVar.T_bodyImu_world,
        nextPoseVar.vel_world,
        *gravityWorld_,
        earthRateH_);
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
    if (!gravityKnots_.empty()) {
      // (the main IMU's gravity knots; build_parity 2026-12-10)
      XR_CHECK(!earthRateHOn_ && yawKnots_.empty(), "Secondary IMU with gravity knots: no horizontal Earth rate, no yaw knots");
      const auto [knot, alpha] = gravityKnotAt((prevPoseVar.timestampUs + nextPoseVar.timestampUs) / 2);
      // (passed to addFactor as a temporary: an lvalue would be stored by reference)
      const SecondaryImuInertialFactorGravityKnots f(preintegrationData, alpha, earthRateWorld_);
      if (prevImuExtrinsicsIndex == nextImuExtrinsicsIndex) {
        std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
            SecondaryImuInertialFactorGravityKnots(f), H, imuErrorLoss, calibVar, prevPoseVar.T_bodyImu_world, prevPoseVar.vel_world, prevPoseVar.omega,
            nextPoseVar.T_bodyImu_world, nextPoseVar.vel_world, nextPoseVar.omega,
            Ts_Imu_BodyImu_[prevImuExtrinsicsIndex].var, gravityKnots_[knot], gravityKnots_[knot + 1]);
      } else {
        std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
            SecondaryImuInertialFactorGravityKnots(f), H, imuErrorLoss, calibVar, prevPoseVar.T_bodyImu_world, prevPoseVar.vel_world, prevPoseVar.omega,
            Ts_Imu_BodyImu_[prevImuExtrinsicsIndex].var, nextPoseVar.T_bodyImu_world, nextPoseVar.vel_world,
            nextPoseVar.omega, Ts_Imu_BodyImu_[nextImuExtrinsicsIndex].var, gravityKnots_[knot],
            gravityKnots_[knot + 1]);
      }
    } else
    // (with the horizontal Earth rate estimated, the same variable as the main IMU's factors)
    if (prevImuExtrinsicsIndex == nextImuExtrinsicsIndex && earthRateHOn_) {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          SecondaryImuInertialFactorEarthH(preintegrationData, earthRateWorld_),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          prevPoseVar.omega,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          nextPoseVar.omega,
          Ts_Imu_BodyImu_[prevImuExtrinsicsIndex].var,
          *gravityWorld_,
          earthRateH_);
    } else if (prevImuExtrinsicsIndex == nextImuExtrinsicsIndex) {
      auto& common_T_Imu_BodyImu_var = Ts_Imu_BodyImu_[prevImuExtrinsicsIndex].var;

      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          SecondaryImuInertialFactor(preintegrationData, earthRateWorld_),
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
    } else if (earthRateHOn_) {
      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          SecondaryImuInertialFactorEarthH(preintegrationData, earthRateWorld_),
          H,
          imuErrorLoss,
          calibVar,
          prevPoseVar.T_bodyImu_world,
          prevPoseVar.vel_world,
          prevPoseVar.omega,
          Ts_Imu_BodyImu_[prevImuExtrinsicsIndex].var,
          nextPoseVar.T_bodyImu_world,
          nextPoseVar.vel_world,
          nextPoseVar.omega,
          Ts_Imu_BodyImu_[nextImuExtrinsicsIndex].var,
          *gravityWorld_,
          earthRateH_);
    } else {
      auto& prev_T_Imu_BodyImu_var = Ts_Imu_BodyImu_[prevImuExtrinsicsIndex].var;
      auto& next_T_Imu_BodyImu_var = Ts_Imu_BodyImu_[nextImuExtrinsicsIndex].var;

      std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
          SecondaryImuInertialFactor(preintegrationData, earthRateWorld_),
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
