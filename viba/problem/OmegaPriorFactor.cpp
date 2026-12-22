/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <preintegration/CompensateJac.h>
#include <viba/common/Enumerate.h>
#include <viba/problem/SingleSessionProblem.h>

#define DEFAULT_LOG_CHANNEL "ViBa::RandomWalkFactors"
#include <logging/Log.h>

namespace visual_inertial_ba {

void SingleSessionProblem::addOmegaPriorFactor(
    int64_t rigIndex,
    int imuIndex,
    const Vec3& omegaRadSec_Imu) {
  small_thing::FactorStoreBase* factorStorePtr;
  int64_t factorIndex;
  auto& rigVar = findOrDie(inertialPoses_, rigIndex);
  if (imuIndex == 0) {
    std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
        [omegaRadSec_Imu](const Vec3& omega, Ref<Mat33>&& omegaJacobian) -> Vec3 {
          if (!isNull(omegaJacobian)) {
            omegaJacobian = Mat33::Identity() / kMultiImuOmegaPriorStdRadSec;
          }
          return (omega - omegaRadSec_Imu) / kMultiImuOmegaPriorStdRadSec;
        },
        rigVar.omega);
  } else if (const int parentCam = imuExtrParentCam(imuIndex); parentCam >= 0) {
    // extrinsics chained through a camera: R_Imu_BodyImu = R_Imu_Cam * R_Cam_BodyImu; Jacobians
    // (left perturbations) d/d(T_Imu_Cam) = d/d(T_Imu_BodyImu), d/d(T_Cam_BodyImu) =
    // d/d(T_Imu_BodyImu) * Ad(T_Imu_Cam)
    auto& T_Imu_Cam_var = T_Imu_Parent(rigIndex, imuIndex);
    auto& T_Cam_BodyImu_var = T_Cam_BodyImu(rigIndex, parentCam);

    std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
        [omegaRadSec_Imu](
            const Vec3& omega,
            const SE3& T_Imu_Cam,
            const SE3& T_Cam_BodyImu,
            Ref<Mat33>&& omegaJacobian,
            Ref<Mat36>&& T_Imu_Cam_Jacobian,
            Ref<Mat36>&& T_Cam_BodyImu_Jacobian) -> Vec3 {
          if (!isNull(omegaJacobian)) {
            omegaJacobian = Mat33::Identity() / kMultiImuOmegaPriorStdRadSec;
          }
          const SE3 T_Imu_BodyImu = T_Imu_Cam * T_Cam_BodyImu;
          Vec3 omegaAtEndRadSec_BodyImu = T_Imu_BodyImu.so3().inverse() * omegaRadSec_Imu;
          if (!isNull(T_Imu_Cam_Jacobian) || !isNull(T_Cam_BodyImu_Jacobian)) {
            Mat36 J;
            J << Mat33::Zero(),
                -T_Imu_BodyImu.so3().Adj().transpose() * (-SO3::hat(-omegaRadSec_Imu)) /
                kMultiImuOmegaPriorStdRadSec;
            if (!isNull(T_Imu_Cam_Jacobian)) {
              T_Imu_Cam_Jacobian = J;
            }
            if (!isNull(T_Cam_BodyImu_Jacobian)) {
              T_Cam_BodyImu_Jacobian = J * T_Imu_Cam.Adj();
            }
          }
          return (omega - omegaAtEndRadSec_BodyImu) / kMultiImuOmegaPriorStdRadSec;
        },
        rigVar.omega,
        T_Imu_Cam_var.var,
        T_Cam_BodyImu_var.var);
  } else {
    auto& T_Imu_BodyImu_var = T_Imu_BodyImu(rigIndex, imuIndex);

    std::tie(factorStorePtr, factorIndex) = opt_.addFactor(
        [omegaRadSec_Imu](
            const Vec3& omega,
            const SE3& T_Imu_BodyImu,
            Ref<Mat33>&& omegaJacobian,
            Ref<Mat36>&& T_Imu_BodyImu_Jacobian) -> Vec3 {
          if (!isNull(omegaJacobian)) {
            omegaJacobian = Mat33::Identity() / kMultiImuOmegaPriorStdRadSec;
          }
          Vec3 omegaAtEndRadSec_BodyImu = T_Imu_BodyImu.so3().inverse() * omegaRadSec_Imu;
          if (!isNull(T_Imu_BodyImu_Jacobian)) {
            T_Imu_BodyImu_Jacobian << Mat33::Zero(),
                -T_Imu_BodyImu.so3().Adj().transpose() * (-SO3::hat(-omegaRadSec_Imu)) /
                kMultiImuOmegaPriorStdRadSec;
          }
          return (omega - omegaAtEndRadSec_BodyImu) / kMultiImuOmegaPriorStdRadSec;
        },
        rigVar.omega,
        T_Imu_BodyImu_var.var);
  }

  if (verbosity_ == Verbose) {
    Vec3 omegaErr;
    factorStorePtr->unweightedError(factorIndex, omegaErr);
    XR_LOGI(
        "Omega[{},{}]: RES: {} (degrees)", rigIndex, imuIndex, radiansToDegrees(omegaErr.norm()));
  }
}

// one stream (gyro or accel) of smoothRawImuAt: (value at t, slope, covered span)
static void smoothStream(
    const std::vector<ImuMeasurement>& meas,
    int64_t tNs,
    int64_t dtRefNs,
    int64_t halfNs,
    bool linear,
    bool gyro,
    Vec3& value,
    Vec3& rate,
    double& span,
    int& num) {
  // samples i hold over (a_{i-1}, a_i], a = stamp - dtRef
  const int64_t lo = tNs - halfNs, hi = tNs + halfNs;
  auto it = std::upper_bound(meas.begin(), meas.end(), lo + dtRefNs, [](int64_t v, const ImuMeasurement& m) {
    return v < m.timestampNs;
  });
  double sw = 0, swx = 0, swxx = 0;
  Vec3 swy = Vec3::Zero(), swxy = Vec3::Zero();
  num = 0;
  for (; it != meas.end() && it != meas.begin(); ++it) {
    const int64_t a1 = it->timestampNs - dtRefNs, a0 = (it - 1)->timestampNs - dtRefNs;
    if (a0 >= hi) {
      break;
    }
    const double w = (std::min(a1, hi) - std::max(a0, lo)) * 1e-9;
    if (w <= 0) {
      continue;
    }
    const double x = (0.5 * (a0 + a1) - tNs) * 1e-9;
    const Vec3 y = gyro ? it->gyroRadSec.cast<double>() : it->accelMSec2.cast<double>();
    sw += w;
    swx += w * x;
    swxx += w * x * x;
    swy += w * y;
    swxy += w * x * y;
    num++;
  }
  XR_CHECK(num > 0 && sw > 0, "smoothRawImuAt: no samples about t = {} ns", tNs);
  span = sw;
  const double xm = swx / sw, sxx = swxx / sw - xm * xm;
  const Vec3 ym = swy / sw;
  rate = sxx > 1e-14 ? Vec3((swxy / sw - xm * ym) / sxx) : Vec3::Zero();
  value = linear ? Vec3(ym - rate * xm) : ym;
}

SmoothedRawImu smoothRawImuAt(
    const std::vector<ImuMeasurement>& meas,
    int64_t tUs,
    double dtReferenceGyroSec,
    double dtReferenceAccelSec,
    double halfSec,
    bool linear) {
  SmoothedRawImu r;
  const int64_t tNs = tUs * 1000, halfNs = std::llround(halfSec * 1e9);
  double spanA = 0.0;
  int numA = 0;
  smoothStream(
      meas, tNs, std::llround(dtReferenceGyroSec * 1e9), halfNs, linear, true, r.gyroAvg, r.gyroRate, r.gyroSpanSec,
      r.numGyro);
  smoothStream(
      meas, tNs, std::llround(dtReferenceAccelSec * 1e9), halfNs, linear, false, r.accelAvg, r.accelRate, spanA, numA);
  return r;
}

Vec3 compensatedSmoothedGyro(const ImuCalibParam& calib, const SmoothedRawImu& raw, MatX* calibJacobian) {
  const int n = calib.jacInd->getErrorStateSize();
  preintegration::SignalStatistics g{.averageSignal = raw.gyroAvg, .rate = raw.gyroRate};
  preintegration::SignalStatistics a{.averageSignal = raw.accelAvg, .rate = raw.accelRate};
  Vec3 gyro, accel;
  Mat6X calibJac(6, n);
  Mat66 measJac;
  preintegration::getCompensatedImuMeasurementAndJac(calib.modelParams, g, a, gyro, accel, *calib.jacInd, calibJac, measJac);
  if (calibJacobian) {
    *calibJacobian = calibJac.topRows<3>();
  }
  return gyro;
}

void SingleSessionProblem::addOmegaPriorCalibFactor(
    int64_t rigIndex,
    int imuIndex,
    const SmoothedRawImu& raw,
    const Vec3& sigma) {
  auto& rigVar = findOrDie(inertialPoses_, rigIndex);
  auto& calibVar = imuCalib(rigIndex, imuIndex).var;
  const Vec3 w = sigma.cwiseInverse();
  using MatC = Ref<Mat<3, Eigen::Dynamic>>;
  if (imuIndex == 0) {
    const auto [st, ix] = opt_.addFactor(
        [raw, w](const Vec3& omega, const ImuCalibParam& calib, Ref<Mat33>&& omegaJacobian, MatC&& calibJacobian)
            -> Vec3 {
          MatX J;
          const Vec3 g = compensatedSmoothedGyro(calib, raw, isNull(calibJacobian) ? nullptr : &J);
          if (!isNull(omegaJacobian)) {
            omegaJacobian = w.asDiagonal();
          }
          if (!isNull(calibJacobian)) {
            calibJacobian = -(w.asDiagonal() * J);
          }
          return w.cwiseProduct(omega - g);
        },
        rigVar.omega,
        calibVar);
    omegaPriorFactorRefs_.emplace_back(st, ix, imuIndex);
    return;
  }
  // residual in the IMU's axes: R omega - g, R = R_Imu_BodyImu; left perturbation phi of T_Imu_BodyImu:
  // d(R omega) = -[R omega]x phi (SE3 tangent translation first)
  const auto jacExtr = [](const Vec3& w, const Vec3& Rw) {
    Mat36 J;
    J << Mat33::Zero(), -(w.asDiagonal() * SO3::hat(Rw));
    return J;
  };
  if (const int parentCam = imuExtrParentCam(imuIndex); parentCam >= 0) {
    const auto [st, ix] = opt_.addFactor(
        [raw, w, jacExtr](
            const Vec3& omega,
            const ImuCalibParam& calib,
            const SE3& T_Imu_Cam,
            const SE3& T_Cam_BodyImu,
            Ref<Mat33>&& omegaJacobian,
            MatC&& calibJacobian,
            Ref<Mat36>&& T_Imu_Cam_Jacobian,
            Ref<Mat36>&& T_Cam_BodyImu_Jacobian) -> Vec3 {
          MatX J;
          const Vec3 g = compensatedSmoothedGyro(calib, raw, isNull(calibJacobian) ? nullptr : &J);
          const Mat33 R = (T_Imu_Cam * T_Cam_BodyImu).so3().matrix();
          const Vec3 Rw = R * omega;
          if (!isNull(omegaJacobian)) {
            omegaJacobian = w.asDiagonal() * R;
          }
          if (!isNull(calibJacobian)) {
            calibJacobian = -(w.asDiagonal() * J);
          }
          if (!isNull(T_Imu_Cam_Jacobian) || !isNull(T_Cam_BodyImu_Jacobian)) {
            const Mat36 Je = jacExtr(w, Rw);
            if (!isNull(T_Imu_Cam_Jacobian)) {
              T_Imu_Cam_Jacobian = Je;
            }
            if (!isNull(T_Cam_BodyImu_Jacobian)) {
              T_Cam_BodyImu_Jacobian = Je * T_Imu_Cam.Adj();
            }
          }
          return w.cwiseProduct(Rw - g);
        },
        rigVar.omega,
        calibVar,
        T_Imu_Parent(rigIndex, imuIndex).var,
        T_Cam_BodyImu(rigIndex, parentCam).var);
    omegaPriorFactorRefs_.emplace_back(st, ix, imuIndex);
    return;
  }
  const auto [st, ix] = opt_.addFactor(
      [raw, w, jacExtr](
          const Vec3& omega,
          const ImuCalibParam& calib,
          const SE3& T_Imu_BodyImu,
          Ref<Mat33>&& omegaJacobian,
          MatC&& calibJacobian,
          Ref<Mat36>&& T_Imu_BodyImu_Jacobian) -> Vec3 {
        MatX J;
        const Vec3 g = compensatedSmoothedGyro(calib, raw, isNull(calibJacobian) ? nullptr : &J);
        const Mat33 R = T_Imu_BodyImu.so3().matrix();
        const Vec3 Rw = R * omega;
        if (!isNull(omegaJacobian)) {
          omegaJacobian = w.asDiagonal() * R;
        }
        if (!isNull(calibJacobian)) {
          calibJacobian = -(w.asDiagonal() * J);
        }
        if (!isNull(T_Imu_BodyImu_Jacobian)) {
          T_Imu_BodyImu_Jacobian = jacExtr(w, Rw);
        }
        return w.cwiseProduct(Rw - g);
      },
      rigVar.omega,
      calibVar,
      T_Imu_BodyImu(rigIndex, imuIndex).var);
  omegaPriorFactorRefs_.emplace_back(st, ix, imuIndex);
}

} // namespace visual_inertial_ba
