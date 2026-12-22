/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <viba/common/Enumerate.h>
#include <viba/single_session/SingleSessionAdapter.h>

#define DEFAULT_LOG_CHANNEL "ViBa::OmegaPriors"
#include <logging/Log.h>

namespace visual_inertial_ba {

// We add priors on omega (angular velocity) coming from all IMUs
// The value we are conditioning gyro's calibration during preintegration, if you want to avoid
// this bias you can recompute preintegration at each optimizer iteration.
void SingleSessionAdapter::addOmegaPriors() {
  if (numImus_ <= 1 && verbosity_ != Muted) {
    XR_LOGI("Num imus={}, not adding omega priors", numImus_);
    return;
  }

  if (omegaPriorHalfMs_ > 0.0) {
    // --omega-prior-half-ms (2026-12-11): smoothed raw samples, compensated with the calibration variable
    const double half = 1e-3 * omegaPriorHalfMs_;
    std::vector<double> sumSig(numImus_, 0.0), maxSpanDef(numImus_, 0.0);
    std::vector<int> n(numImus_, 0);
    for (const auto& [rigIndex, p] : prob_.inertialPoses()) {
      for (int imuIndex = 0; imuIndex < numImus_; imuIndex++) {
        if (!omegaPriorImu_.empty() && !omegaPriorImu_[imuIndex]) {
          continue;
        }
        const auto& model = prob_.imuCalib(rigIndex, imuIndex).var.value.modelParams;
        const auto raw = smoothRawImuAt(
            fData_.allImuMeasurements[imuIndex], p.timestampUs, model.dtReferenceGyroSec, model.dtReferenceAccelSec,
            half, omegaPriorLinear_);
        const auto& noise = fData_.factoryCalibration.imuNoiseModels[matcher_.slamImuIndexToFactoryCalib[imuIndex]];
        // h / (2 half) = 1 / (number of samples in the window)
        const double hOverW = raw.gyroSpanSec / std::max(raw.numGyro, 1) / (2.0 * half);
        const Vec3 sigma = omegaPriorStdScale_ *
            (noise.gyroSampleVarianceRad2Sec2 * hOverW + Vec3::Constant(omegaPriorBiasStd_ * omegaPriorBiasStd_))
                .cwiseSqrt();
        prob_.addOmegaPriorCalibFactor(rigIndex, imuIndex, raw, sigma);
        sumSig[imuIndex] += sigma.mean();
        maxSpanDef[imuIndex] = std::max(maxSpanDef[imuIndex], 2.0 * half - raw.gyroSpanSec);
        n[imuIndex]++;
      }
    }
    if (verbosity_ != Muted) {
      for (int k = 0; k < numImus_; k++) {
        XR_LOGI(
            "Omega prior (--omega-prior-half-ms {} {}): IMU {}: {} rigs, mean sigma {:.3g} rad/s, largest window "
            "shortfall {:.3g} ms",
            omegaPriorHalfMs_, omegaPriorLinear_ ? "linear" : "mean", k, n[k], sumSig[k] / std::max(n[k], 1),
            1e3 * maxSpanDef[k]);
      }
    }
    return;
  }
  for (const auto& [rigIndex, p] : prob_.inertialPoses()) {
    for (int imuIndex = 0; imuIndex < numImus_; imuIndex++) {
      const auto& preintRef = findOrDie(recomputedPreInts_, {rigIndex, imuIndex});
      prob_.addOmegaPriorFactor(rigIndex, imuIndex, preintRef.omegaAtEnd);
    }
  }
}

} // namespace visual_inertial_ba
