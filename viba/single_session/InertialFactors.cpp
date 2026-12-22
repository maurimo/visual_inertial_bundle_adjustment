/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <viba/common/Enumerate.h>
#include <viba/common/Settings.h>
#include <viba/single_session/SingleSessionAdapter.h>

#include <fmt/format.h>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include <logging/Checks.h>
#define DEFAULT_LOG_CHANNEL "ViBa::InertialFactors"
#include <logging/Log.h>

namespace visual_inertial_ba {

[[maybe_unused]]
constexpr int64_t kSmallIntervalForOmegaUs = 5'000; // 5ms should give a us a good enough estimate

void SingleSessionAdapter::generatePreintegration(
    std::optional<int> maybePrevRigIndex,
    int nextRigIndex,
    int imuIndex) {
  const auto& imuMeasurements = fData_.allImuMeasurements[imuIndex];

  auto& calibVar = prob_.imuCalib(maybePrevRigIndex ? *maybePrevRigIndex : nextRigIndex, imuIndex);
  const auto& measModel = calibVar.var.value.modelParams;
  const int fIdx = matcher_.slamImuIndexToFactoryCalib[imuIndex];
  const auto& noiseModel = fData_.factoryCalibration.imuNoiseModels[fIdx];
  const int64_t nextRigTimestampUs = prob_.inertialPose(nextRigIndex).timestampUs;
  const int64_t prevRigTimestampUs = maybePrevRigIndex
      ? prob_.inertialPose(*maybePrevRigIndex).timestampUs
      : (nextRigTimestampUs - kSmallIntervalForOmegaUs);

  if (imuSecondaryAccelMainGyro_ && imuIndex > 0) {
    // accelerometer only (--imu-secondary-accel-main-gyro): this IMU's accelerometer with the body
    // IMU's gyro. Model: the gyro part of the body IMU's calibration (same rig), rotated into this
    // IMU's frame (w_Imu = R_Imu_Body w_Body: scale matrix S R^T, bias R b), its gyro time offset;
    // the accelerometer part and accel time offset of this IMU.
    const int64_t calibRig = maybePrevRigIndex ? *maybePrevRigIndex : nextRigIndex;
    const auto& bodyModel = prob_.imuCalib(calibRig, 0).var.value.modelParams;
    const Mat33 R = prob_.T_Imu_BodyImu_value(calibRig, imuIndex).so3().matrix();
    auto hybridModel = measModel;
    hybridModel.gyroScaleVec = bodyModel.gyroScaleVec;
    hybridModel.gyroNonorth = bodyModel.gyroNonorth * R.transpose();
    hybridModel.gyroBiasRadSec = R * bodyModel.gyroBiasRadSec;
    // (acts on this IMU's raw accel, ~ R a_body: R G R^T)
    hybridModel.gyroGSensitivity = R * bodyModel.gyroGSensitivity * R.transpose();
    hybridModel.gyroNonLinearity = bodyModel.gyroNonLinearity;
    hybridModel.dtReferenceGyroSec = bodyModel.dtReferenceGyroSec;
    const auto& jacInd = *calibVar.var.value.jacInd;
    auto preint = computePreIntegration(
        jacInd,
        imuHybridMeasurements(imuIndex),
        hybridModel,
        noiseModel,
        prevRigTimestampUs,
        nextRigTimestampUs);
    // this IMU's gyro calibration and time offsets do not enter: zero Jacobian columns; evaluation
    // point = this IMU's own model (so the calibration delta of those fields is zero as well)
    const auto zeroCols = [&preint](int idx, int n) {
      if (idx >= 0) {
        preint.J.middleCols(idx, n).setZero();
      }
    };
    zeroCols(jacInd.gyroBiasIdx(), 3);
    zeroCols(jacInd.gyroScaleIdx(), 3);
    zeroCols(jacInd.gyroNonorthIdx(), 6);
    zeroCols(jacInd.referenceImuTimeOffsetIdx(), 1);
    if (!imuSecondaryAccelTime_) { // (with --imu-secondary-accel-time: accel time vs the body gyro)
      zeroCols(jacInd.gyroAccelTimeOffsetIdx(), 1);
    }
    zeroCols(jacInd.gyroGSensitivityIdx(), 9);
    zeroCols(jacInd.gyroNonLinearityIdx(), 3 * jacInd.gyroNonLinearityOrds());
    preint.calibEvalPoint = measModel;
    recomputedPreInts_[{nextRigIndex, imuIndex}] = std::move(preint);
    return;
  }

  recomputedPreInts_[{nextRigIndex, imuIndex}] = computePreIntegration(
      *calibVar.var.value.jacInd,
      imuMeasurements,
      measModel,
      noiseModel,
      prevRigTimestampUs,
      nextRigTimestampUs);
}

const std::vector<ImuMeasurement>& SingleSessionAdapter::imuHybridMeasurements(int imuIndex) {
  if (int(imuHybridMeas_.size()) < numImus_) {
    imuHybridMeas_.resize(numImus_);
  }
  auto& hybrid = imuHybridMeas_[imuIndex];
  if (!hybrid.empty()) {
    return hybrid;
  }
  const auto& body = fData_.allImuMeasurements[0];
  const auto& own = fData_.allImuMeasurements[imuIndex];
  XR_CHECK(!body.empty() && own.size() >= 2, "--imu-secondary-accel-main-gyro: no samples");
  hybrid = body;
  // Every sample holds over the sample period that ends at its stamp (enumIntegrationSteps), i.e. it stands for
  // the signal half a period before its stamp. A hybrid sample at the body stamp t holds over the body's period,
  // so it has to carry the own stream's signal at t - h_body / 2, which is the own stream's (linearly interpolated)
  // sample at t + (h_own - h_body) / 2. Interpolating at t (before 2026-12-10, --imu-hybrid-legacy-resample) shifts
  // the accelerometer by (h_own - h_body) / 2 (0.125 ms for 800 Hz on 1 kHz; TestTwoImuSynthetic: velocity errors
  // ~1e-3 m/s per 1.6 s key-rig interval at the true states, the other factors ~1e-5).
  const auto medianPeriodNs = [](const std::vector<ImuMeasurement>& v) {
    std::vector<int64_t> d;
    for (size_t i = 1; i < v.size(); i++) {
      d.push_back(v[i].timestampNs - v[i - 1].timestampNs);
    }
    std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
    return d[d.size() / 2];
  };
  const int64_t shiftNs =
      imuHybridLegacyResample_ ? 0 : (medianPeriodNs(own) - medianPeriodNs(body)) / 2;
  size_t j = 0;
  for (auto& m : hybrid) {
    const int64_t t = m.timestampNs + shiftNs;
    while (j + 2 < own.size() && own[j + 1].timestampNs <= t) {
      j++;
    }
    const double span = double(own[j + 1].timestampNs - own[j].timestampNs);
    const double a = std::clamp(double(t - own[j].timestampNs) / span, 0.0, 1.0);
    m.accelMSec2 = (1.0 - a) * own[j].accelMSec2 + a * own[j + 1].accelMSec2;
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "IMU {} ({}) as accelerometer: {} samples interpolated onto the body IMU's {} time stamps "
        "(hold-centre shift {:.4f} ms{})",
        imuIndex,
        fData_.slamInfo.imuLabels[imuIndex],
        own.size(),
        hybrid.size(),
        shiftNs * 1e-6,
        imuHybridLegacyResample_ ? ", --imu-hybrid-legacy-resample" : "");
  }
  return hybrid;
}

static constexpr int64_t kMaxTimeDistanceInertialFactorUs = 10'000'000; // 10s

int64_t SingleSessionAdapter::regenerateAllPreintegrationsFromImuMeasurements() {
  const auto sortedRigs = prob_.sortedRigIndices();

  for (int imuIndex = 0; imuIndex < numImus_; imuIndex++) {
    for (size_t i = 0; i < sortedRigs.size(); i++) {
      const int64_t nextRigIndex = sortedRigs[i];
      const int64_t nextRigTimestampUs = prob_.inertialPose(nextRigIndex).timestampUs;
      if (i == 0) {
        generatePreintegration(std::nullopt, nextRigIndex, imuIndex);
        continue;
      }

      const int64_t prevRigIndex = sortedRigs[i - 1];
      const int64_t prevRigTimestampUs = prob_.inertialPose(prevRigIndex).timestampUs;

      // (as after the first rig: a short preintegration for the rate at the end only)
      if (nextRigTimestampUs - prevRigTimestampUs > kMaxTimeDistanceInertialFactorUs ||
          prob_.segmentBreak_between(prevRigIndex, nextRigIndex)) {
        generatePreintegration(std::nullopt, nextRigIndex, imuIndex);
        continue;
      }

      generatePreintegration(prevRigIndex, nextRigIndex, imuIndex);
    }
  }

  return recomputedPreInts_.size();
}

// --imu-clip-accel / --imu-clip-gyro: one range per IMU (empty: no check for any)
static std::vector<double>
parseImuClipRanges(const std::string& str, int numImus, const char* option) {
  std::vector<double> v;
  std::stringstream ss(str);
  std::string item;
  while (std::getline(ss, item, ',')) {
    v.push_back(std::stod(item));
  }
  if (str.empty() || (v.size() == 1 && v[0] == 0.0)) {
    v.assign(numImus, 0.0); // (a single 0: no check for any IMU)
  }
  XR_CHECK_EQ(int(v.size()), numImus, "{}: one value per IMU expected ({})", option, str);
  for (const double r : v) {
    XR_CHECK_GE(r, 0.0, "{}: ranges >= 0 expected ({})", option, str);
  }
  return v;
}

// Indices of the first and last sample of `meas` whose reading enters the preintegration of the
// interval [timeStartUs, timeEndUs] for a sensor with reference time offset dtReferenceSec, the
// same as in preintegration::enumIntegrationSteps: the first sample after the start through the
// first one after the end (each sample holds over the period that ends at its time stamp)
static std::pair<int64_t, int64_t> integratedSampleRange(
    const std::vector<::imu_types::ImuMeasurement>& meas,
    double dtReferenceSec,
    int64_t timeStartUs,
    int64_t timeEndUs) {
  const int64_t dtReferenceNs = (int64_t)(dtReferenceSec * 1e9);
  const int64_t kMarginNs = 1'000;
  const auto indexGT = [&meas](int64_t timeNs) -> int64_t {
    return std::distance(
        meas.begin(),
        std::upper_bound(meas.begin(), meas.end(), timeNs, [](int64_t tNs, const auto& m) {
          return tNs < m.timestampNs;
        }));
  };
  return {
      indexGT(timeStartUs * 1000 + dtReferenceNs + kMarginNs),
      indexGT(timeEndUs * 1000 + dtReferenceNs - kMarginNs)};
}

// true when the sorted `indices` hold one in [first, last]
static bool anyIndexIn(const std::vector<int64_t>& indices, int64_t first, int64_t last) {
  const auto it = std::lower_bound(indices.begin(), indices.end(), first);
  return it != indices.end() && *it <= last;
}

void SingleSessionAdapter::imuClipInit(const InitSettings& s) {
  imuClippedAccel_.assign(numImus_, {});
  imuClippedGyro_.assign(numImus_, {});
  imuClipChecked_.assign(numImus_, false);
  imuClipInfl_ = s.imuClipInfl;
  if (!s.imuClipFromProfile && s.imuClipAccel.empty() && s.imuClipGyro.empty()) {
    return;
  }
  auto accelRange = parseImuClipRanges(s.imuClipAccel, numImus_, "--imu-clip-accel");
  auto gyroRange = parseImuClipRanges(s.imuClipGyro, numImus_, "--imu-clip-gyro");
  if (s.imuClipFromProfile) {
    // aria profile (applyDeviceProfile): ranges by IMU label, the ceilings seen in the LaMAria
    // recordings (2026-12-11): imu-left (BMI263) accel -39.2266 m/s^2 = 4 g on its y axis, gyro
    // 8.708..8.722 rad/s ~ 500 deg/s; imu-right (BMI085): none up to 54.7 m/s^2 and 9.06 rad/s
    for (int imuIndex = 0; imuIndex < numImus_; imuIndex++) {
      const bool left = fData_.slamInfo.imuLabels[imuIndex] == "imu-left";
      accelRange[imuIndex] = left ? 39.2266 : 0.0;
      gyroRange[imuIndex] = left ? 8.7266 : 0.0;
    }
  }
  XR_CHECK(
      s.imuClipMargin >= 0.0 && s.imuClipMargin < 1.0 && s.imuClipInfl > 0.0,
      "--imu-clip-margin in [0, 1) and --imu-clip-infl > 0 expected ({}, {})",
      s.imuClipMargin,
      s.imuClipInfl);
  for (int imuIndex = 0; imuIndex < numImus_; imuIndex++) {
    // the samples as read from imu_samples_<label>.csv: raw readings (they are compensated with
    // the calibration only inside the preintegration)
    const auto& meas = fData_.allImuMeasurements[imuIndex];
    const double accelLimit = accelRange[imuIndex] * (1.0 - s.imuClipMargin);
    const double gyroLimit = gyroRange[imuIndex] * (1.0 - s.imuClipMargin);
    imuClipChecked_[imuIndex] = accelRange[imuIndex] > 0.0 || gyroRange[imuIndex] > 0.0;
    for (int64_t i = 0; i < int64_t(meas.size()); i++) {
      if (accelRange[imuIndex] > 0.0 && meas[i].accelMSec2.cwiseAbs().maxCoeff() >= accelLimit) {
        imuClippedAccel_[imuIndex].push_back(i);
      }
      if (gyroRange[imuIndex] > 0.0 && meas[i].gyroRadSec.cwiseAbs().maxCoeff() >= gyroLimit) {
        imuClippedGyro_[imuIndex].push_back(i);
      }
    }
    if (verbosity_ != Muted && imuClipChecked_[imuIndex]) {
      // runs of consecutive clipped samples, the first few with their start time [s after the
      // IMU's first sample]
      const auto describe = [&meas](const std::vector<int64_t>& idx) {
        int numRuns = 0;
        std::string firstRuns;
        for (size_t k = 0; k < idx.size(); k++) {
          if (k > 0 && idx[k] == idx[k - 1] + 1) {
            continue;
          }
          if (++numRuns <= 8) {
            firstRuns += fmt::format(
                " {:.3f}", (meas[idx[k]].timestampNs - meas.front().timestampNs) * 1e-9);
          }
        }
        return fmt::format(
            "{} in {} runs{}{}",
            idx.size(),
            numRuns,
            numRuns > 0 ? ", starting at [s]" : "",
            firstRuns + (numRuns > 8 ? " ..." : ""));
      };
      XR_LOGI(
          "IMU {} ({}): clipped raw samples (|axis| >= range x {}): accel range {} m/s^2: {}; gyro "
          "range {} rad/s: {} (times from the IMU's first sample)",
          imuIndex,
          fData_.slamInfo.imuLabels[imuIndex],
          1.0 - s.imuClipMargin,
          accelRange[imuIndex],
          describe(imuClippedAccel_[imuIndex]),
          gyroRange[imuIndex],
          describe(imuClippedGyro_[imuIndex]));
    }
  }
}

void SingleSessionAdapter::addInertialFactors(double imuLossRadius, double imuLossCutoff) {
  XR_LOGI("Adding inertial factors (nimus: {})", numImus_);

  // reset loss radius
  prob_.imuErrorLoss().setSize(imuLossRadius, imuLossCutoff);
  const auto sortedRigs = prob_.sortedRigIndices();

  int64_t nAdded = 0;
  for (int imuIndex = 0; imuIndex < numImus_; imuIndex++) {
    // clipped samples (imuClipInit): the de-weighted factors' key-rig intervals
    const bool clipCheck = imuIndex < int(imuClipChecked_.size()) && imuClipChecked_[imuIndex];
    std::vector<std::pair<int64_t, int64_t>> clippedIntervalsUs;
    for (size_t i = 1; i < sortedRigs.size(); i++) {
      const int64_t prevRigIndex = sortedRigs[i - 1];
      const int64_t nextRigIndex = sortedRigs[i];
      const int64_t prevRigTimestampUs = prob_.inertialPose(prevRigIndex).timestampUs;
      const int64_t nextRigTimestampUs = prob_.inertialPose(nextRigIndex).timestampUs;

      if (nextRigTimestampUs - prevRigTimestampUs > kMaxTimeDistanceInertialFactorUs ||
          prob_.segmentBreak_between(prevRigIndex, nextRigIndex)) {
        continue;
      }

      const auto& preintRef = findOrDie(recomputedPreInts_, {nextRigIndex, imuIndex});
      double sigmaInfl = 1.0;
      if (clipCheck) {
        // the samples this interval's preintegration uses (generatePreintegration: calibration of
        // the previous rig); the gyro sample before the first enters through the rate
        const auto& measModel = prob_.imuCalib(prevRigIndex, imuIndex).var.value.modelParams;
        const auto& meas = fData_.allImuMeasurements[imuIndex];
        const auto [a0, a1] = integratedSampleRange(
            meas, measModel.dtReferenceAccelSec, prevRigTimestampUs, nextRigTimestampUs);
        const auto [g0, g1] = integratedSampleRange(
            meas, measModel.dtReferenceGyroSec, prevRigTimestampUs, nextRigTimestampUs);
        if (anyIndexIn(imuClippedAccel_[imuIndex], a0, a1) ||
            anyIndexIn(imuClippedGyro_[imuIndex], g0 - 1, g1)) {
          sigmaInfl = imuClipInfl_;
          clippedIntervalsUs.emplace_back(prevRigTimestampUs, nextRigTimestampUs);
        }
      }
      prob_.addInertialFactor(
          prevRigIndex, nextRigIndex, imuIndex, preintRef, prob_.imuErrorLoss(), sigmaInfl);
      nAdded++;
    }
    if (clipCheck && verbosity_ != Muted) {
      const int64_t firstSampleUs = fData_.allImuMeasurements[imuIndex].front().timestampNs / 1000;
      std::string intervals;
      for (size_t k = 0; k < clippedIntervalsUs.size() && k < 8; k++) {
        intervals += fmt::format(
            " [{:.3f}, {:.3f}]",
            (clippedIntervalsUs[k].first - firstSampleUs) * 1e-6,
            (clippedIntervalsUs[k].second - firstSampleUs) * 1e-6);
      }
      XR_LOGI(
          "IMU {}: {} inertial factors with clipped samples de-weighted (sigmas x {}){}{}",
          imuIndex,
          clippedIntervalsUs.size(),
          imuClipInfl_,
          clippedIntervalsUs.empty() ? "" : ", key-rig intervals [s from the IMU's first sample]:",
          intervals + (clippedIntervalsUs.size() > 8 ? " ..." : ""));
    }
  }
  if (verbosity_ != Muted) {
    XR_LOGI("Added inertial factors: {}", nAdded);
  }
}

// --segment-breaks: t_ka_us,t_kd_us, then the upper triangle of the 4x4 covariance (x, y, z, psi)
// row by row: c_xx,c_xy,c_xz,c_xpsi,c_yy,c_yz,c_ypsi,c_zz,c_zpsi,c_psipsi. Rigs within 2 ms of the
// times; they have to be consecutive key rigs of the problem.
void SingleSessionAdapter::segmentBreaksInit(const InitSettings& s) {
  segmentBreaks_.clear();
  if (s.segmentBreaks.empty()) {
    return;
  }
  std::ifstream in(s.segmentBreaks);
  XR_CHECK(in.good(), "--segment-breaks: cannot read {}", s.segmentBreaks);
  const auto rigs = prob_.sortedRigIndices();
  std::vector<int64_t> times;
  for (const int64_t r : rigs) {
    times.push_back(prob_.inertialPose(r).timestampUs);
  }
  const auto rigAt = [&](int64_t t) -> int64_t {
    const auto it = std::lower_bound(times.begin(), times.end(), t);
    int64_t best = -1, bestDt = 2001;
    for (auto c : {it, it == times.begin() ? times.end() : std::prev(it)}) {
      if (c != times.end() && std::llabs(*c - t) < bestDt) {
        bestDt = std::llabs(*c - t);
        best = c - times.begin();
      }
    }
    return best;
  };
  std::string line;
  int lineNo = 0;
  std::vector<std::pair<int64_t, int64_t>> pairs;
  while (std::getline(in, line)) {
    lineNo++;
    if (line.empty() || line[0] == '#' || line.find("t_ka_us") != std::string::npos) {
      continue;
    }
    std::vector<std::string> cells;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) {
      cells.push_back(cell);
    }
    XR_CHECK_EQ(cells.size(), size_t(12), "--segment-breaks {} line {}: 12 columns expected", s.segmentBreaks, lineNo);
    const int64_t ta = std::stoll(cells[0]), td = std::stoll(cells[1]);
    const int64_t ia = rigAt(ta), id = rigAt(td);
    XR_CHECK(
        ia >= 0 && id >= 0,
        "--segment-breaks {} line {}: no key rig within 2 ms of {} / {} us",
        s.segmentBreaks,
        lineNo,
        ta,
        td);
    XR_CHECK_EQ(
        id,
        ia + 1,
        "--segment-breaks {} line {}: the key rigs at {} and {} us are not consecutive ({} key rigs between)",
        s.segmentBreaks,
        lineNo,
        times[ia],
        times[id],
        id - ia - 1);
    double c[10];
    for (int k = 0; k < 10; k++) {
      c[k] = std::stod(cells[2 + k]);
    }
    SegmentBreak b;
    b.rigA = rigs[ia];
    b.rigD = rigs[id];
    b.loopCov << c[0], c[1], c[2], c[3], //
        c[1], c[4], c[5], c[6], //
        c[2], c[5], c[7], c[8], //
        c[3], c[6], c[8], c[9];
    segmentBreaks_.push_back(b);
    pairs.emplace_back(b.rigA, b.rigD);
    if (verbosity_ != Muted) {
      XR_LOGI(
          "Segment break {}: key rigs {} ({:.3f} s) and {} ({:.3f} s), {:.1f} s apart, no IMU between them; "
          "loop-stage junction sd x {:.3f} m, y {:.3f} m, z {:.3f} m, heading {:.4f} deg",
          segmentBreaks_.size() - 1,
          b.rigA,
          times[ia] * 1e-6,
          b.rigD,
          times[id] * 1e-6,
          (times[id] - times[ia]) * 1e-6,
          std::sqrt(c[0]),
          std::sqrt(c[4]),
          std::sqrt(c[7]),
          std::sqrt(c[9]) * 180.0 / M_PI);
    }
  }
  prob_.segmentBreaks_set(pairs);
}

void SingleSessionAdapter::addSegmentJunctions(const InitSettings& s) {
  if (segmentBreaks_.empty()) {
    return;
  }
  XR_CHECK(s.segmentBreakSdM > 0.0 && s.segmentBreakSdRad > 0.0, "--segment-break-sd-m / -rad > 0 expected");
  const double im = 1.0 / (s.segmentBreakSdM * s.segmentBreakSdM);
  const Mat<4, 4> stiff = Vec4(im, im, im, 1.0 / (s.segmentBreakSdRad * s.segmentBreakSdRad)).asDiagonal();
  for (const auto& b : segmentBreaks_) {
    const Eigen::LDLT<Mat<4, 4>> ldlt(b.loopCov);
    XR_CHECK(ldlt.info() == Eigen::Success && ldlt.isPositive(), "--segment-breaks: covariance not positive definite");
    prob_.addSegmentJunction(b.rigA, b.rigD, stiff, ldlt.solve(Mat<4, 4>::Identity()));
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Segment breaks: {} junction factors (open-loop passes: sd {} m, {} rad; loop stage: the file's covariance)",
        segmentBreaks_.size(),
        s.segmentBreakSdM,
        s.segmentBreakSdRad);
  }
}

} // namespace visual_inertial_ba
