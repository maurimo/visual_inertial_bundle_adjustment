/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// @lint-ignore-every CLANGTIDY facebook-hte-LocalUncheckedArrayBounds
#include <camera_model/RandomWalkCov.h>
#include <extrinsics_model/RandomWalkCov.h>
#include <imu_model/RandomWalkCov.h>
#include <viba/common/Enumerate.h>
#include <viba/common/Settings.h>
#include <viba/single_session/SingleSessionAdapter.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

#define DEFAULT_LOG_CHANNEL "ViBa::RandomWalkFactors"
#include <logging/Log.h>

namespace visual_inertial_ba {

static std::string vec4Str(const Vec4& v) {
  return fmt::format("{},{},{},{}", v[0], v[1], v[2], v[3]);
}

static Vec4 parseVec4(const std::string& str, const char* what) {
  Vec4 v = Vec4::Zero();
  std::stringstream ss(str);
  std::string item;
  int i = 0;
  while (std::getline(ss, item, ',')) {
    XR_CHECK_LT(i, 4, "{}: at most 4 comma-separated values ({})", what, str);
    v[i++] = std::stod(item);
  }
  XR_CHECK_EQ(i, 4, "{}: 4 comma-separated values expected ({})", what, str);
  return v;
}

static std::vector<double> parseVecN(const std::string& str, size_t n, const char* what) {
  std::vector<double> v;
  std::stringstream ss(str);
  std::string item;
  while (std::getline(ss, item, ',')) {
    v.push_back(std::stod(item));
  }
  XR_CHECK_EQ(v.size(), n, "{}: {} comma-separated values expected ({})", what, n, str);
  return v;
}

// --imu-temp-csv files (pooled): t_ns first column, degC last; sorted, then smoothed with a centered
// moving average of smoothSec; reference = mean of the raw samples
static ImuTempSeries readImuTempSeries(const std::vector<std::string>& paths, double smoothSec) {
  ImuTempSeries ser;
  std::vector<std::pair<int64_t, double>> raw;
  for (const auto& path : paths) {
    ser.source += (ser.source.empty() ? "" : ",") + path;
    std::ifstream f(path);
    XR_CHECK(f.good(), "cannot read the temperature file {}", path);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#' || !std::isdigit((unsigned char)line[0])) {
        continue;
      }
      const auto c1 = line.find(','), cl = line.rfind(',');
      if (c1 == std::string::npos) {
        continue;
      }
      raw.emplace_back(std::stoll(line.substr(0, c1)) / 1000, std::stod(line.substr(cl + 1)));
    }
  }
  XR_CHECK_GE(raw.size(), 2, "no temperature samples in {}", ser.source);
  std::sort(raw.begin(), raw.end());
  // centered moving average over smoothSec (two pointers)
  const int64_t halfUs = std::llround(0.5e6 * smoothSec);
  size_t lo = 0, hi = 0;
  double sum = 0.0, mean = 0.0;
  ser.samples.reserve(raw.size());
  for (size_t i = 0; i < raw.size(); i++) {
    while (hi < raw.size() && raw[hi].first <= raw[i].first + halfUs) {
      sum += raw[hi++].second;
    }
    while (raw[lo].first < raw[i].first - halfUs) {
      sum -= raw[lo++].second;
    }
    ser.samples.emplace_back(raw[i].first, sum / double(hi - lo));
    mean += raw[i].second;
  }
  ser.numRaw = raw.size();
  ser.ref = mean / raw.size();
  return ser;
}

// --imu-temp-lag-sec: one value for all IMUs or one per IMU
static std::vector<double> parseLagSec(const std::string& str, int numImus) {
  std::vector<double> v;
  std::stringstream ss(str);
  std::string item;
  while (std::getline(ss, item, ',')) {
    v.push_back(std::stod(item));
    XR_CHECK_GE(v.back(), 0.0, "--imu-temp-lag-sec: negative value ({})", str);
  }
  XR_CHECK(
      v.size() == 1 || v.size() == size_t(numImus),
      "--imu-temp-lag-sec: 1 or {} (one per IMU) comma-separated values expected ({})", numImus, str);
  v.resize(numImus, v[0]);
  return v;
}

// causal first-order low-pass (time constant lagSec, 0: off), y_i = y_{i-1} + (1 - exp(-dt / lag)) (x_i - y_{i-1});
// the reference becomes the mean of the filtered samples (a long lag keeps the series below the raw mean)
static void lowPassImuTemp(ImuTempSeries& ser, double lagSec) {
  ser.lagSec = lagSec;
  if (lagSec <= 0) {
    return;
  }
  double mean = ser.samples[0].second;
  for (size_t i = 1; i < ser.samples.size(); i++) {
    const double dt = (ser.samples[i].first - ser.samples[i - 1].first) * 1e-6;
    const double a = 1.0 - std::exp(-dt / lagSec);
    ser.samples[i].second = ser.samples[i - 1].second + a * (ser.samples[i].second - ser.samples[i - 1].second);
    mean += ser.samples[i].second;
  }
  ser.ref = mean / ser.samples.size();
}

void SingleSessionAdapter::imuTempInit(const InitSettings& s) {
  imuTempDefault_ = ImuTempSeries();
  imuTempOfImu_.clear();
  camTempRwVar_ = parseVecN(s.camTempRwVar, 3, "--cam-temp-rw-var");
  // IMU: 6 values, or 8 with the two time offsets (reference IMU, gyro-accel); with 6 the time
  // offsets keep factor 1
  const bool imuRwGroup8 = std::count(s.imuRwGroupInfl.begin(), s.imuRwGroupInfl.end(), ',') == 7;
  imuRwGroupInfl_ = parseVecN(s.imuRwGroupInfl, imuRwGroup8 ? 8 : 6, "--imu-rw-group-infl (6 or 8 values)");
  imuRwGroupInfl_.resize(8, 1.0);
  imu2RwGroupInfl_.clear();
  if (!s.imu2RwGroupInfl.empty()) {
    const bool g8 = std::count(s.imu2RwGroupInfl.begin(), s.imu2RwGroupInfl.end(), ',') == 7;
    imu2RwGroupInfl_ = parseVecN(s.imu2RwGroupInfl, g8 ? 8 : 6, "--imu2-rw-group-infl (6 or 8 values)");
    imu2RwGroupInfl_.resize(8, 1.0);
    if (verbosity_ != Muted) {
      XR_LOGI("Walk group factors of the IMUs after the body IMU (on top): {}", s.imu2RwGroupInfl);
    }
  }
  camIntrRwGroupInfl_ = parseVecN(s.camIntrRwGroupInfl, 2, "--cam-intr-rw-group-infl");
  camExtrRwGroupInfl_ = parseVecN(s.camExtrRwGroupInfl, 2, "--cam-extr-rw-group-infl");
  const bool camThermal = camTempRwVar_[0] > 0 || camTempRwVar_[1] > 0 || camTempRwVar_[2] > 0;
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Walk group factors: IMU {} (gyro bias, accel bias, gyro scale, accel scale, gyro nonorth, accel nonorth{}), "
        "camera intrinsics {} (projection, distortion), camera extrinsics {} (rotation, translation); camera walks "
        "+ c |dT|^pow with c {}",
        s.imuRwGroupInfl, imuRwGroup8 ? ", reference-IMU time offset, gyro-accel time offset" : "",
        s.camIntrRwGroupInfl, s.camExtrRwGroupInfl, s.camTempRwVar);
  }
  imuTempSlopeStd_ = parseVec4(s.imuTempSlopeStd, "--imu-temp-slope-std");
  imuTempQuadStd_ = parseVec4(s.imuTempQuadStd, "--imu-temp-quad-std");
  imuTempRwVar_ = parseVec4(s.imuTempRwVar, "--imu-temp-rw-var");
  imuTempRwPow_ = s.imuTempRwPow;
  const bool needed =
      imuTempSlopeStd_.any() || imuTempQuadStd_.any() || imuTempRwVar_.any() || camThermal || camFocalTempStd_ > 0 ||
      camThermalGroupsOn();
  if (!needed) {
    return;
  }
  XR_CHECK(!s.imuTempCsv.empty(), "the IMU temperature options need --imu-temp-csv");
  // the default series: the plain paths; one series per 'label=path' label (in order of appearance)
  std::vector<std::string> plainPaths, seriesLabels;
  std::vector<std::vector<std::string>> labelPaths;
  {
    const auto& labels = fData_.slamInfo.imuLabels;
    std::stringstream entries(s.imuTempCsv);
    std::string entry;
    while (std::getline(entries, entry, ',')) {
      const auto eq = entry.find('=');
      if (eq == std::string::npos) {
        plainPaths.push_back(entry);
        continue;
      }
      const std::string label = entry.substr(0, eq);
      XR_CHECK(
          std::find(labels.begin(), labels.end(), label) != labels.end(),
          "--imu-temp-csv: '{}' is not an IMU label of the problem", label);
      const auto it = std::find(seriesLabels.begin(), seriesLabels.end(), label);
      if (it == seriesLabels.end()) {
        seriesLabels.push_back(label);
        labelPaths.push_back({entry.substr(eq + 1)});
      } else {
        labelPaths[it - seriesLabels.begin()].push_back(entry.substr(eq + 1));
      }
    }
  }
  imuTempDefault_ = readImuTempSeries(plainPaths.empty() ? labelPaths.at(0) : plainPaths, s.imuTempSmoothSec);
  if (camFocalTempStd_ > 0 || camThermalGroupsOn()) {
    camFocalTempSeries_ = imuTempDefault_;
    lowPassImuTemp(camFocalTempSeries_, camFocalTempLagSec_);
    if (verbosity_ != Muted) {
      double tmin = 1e9, tmax = -1e9;
      for (const auto& [t, v] : camFocalTempSeries_.samples) {
        tmin = std::min(tmin, v);
        tmax = std::max(tmax, v);
      }
      XR_LOGI(
          "Thermal focal model: k_cam prior std {} px/degC, temperature {} (moving average {} s, low-pass {} s): "
          "{:.2f} .. {:.2f} degC",
          camFocalTempStd_, camFocalTempSeries_.source, s.imuTempSmoothSec, camFocalTempLagSec_, tmin, tmax);
    }
  }
  const std::vector<double> lagSec = parseLagSec(s.imuTempLagSec, numImus_);
  for (int k = 0; k < numImus_; k++) {
    const auto it = std::find(seriesLabels.begin(), seriesLabels.end(), fData_.slamInfo.imuLabels[k]);
    imuTempOfImu_.push_back(
        it == seriesLabels.end() ? imuTempDefault_
                                 : readImuTempSeries(labelPaths[it - seriesLabels.begin()], s.imuTempSmoothSec));
    lowPassImuTemp(imuTempOfImu_.back(), lagSec[k]);
  }
  if (verbosity_ != Muted) {
    for (int k = 0; k < numImus_; k++) {
      const auto& ser = imuTempOfImu_[k];
      double tmin = 1e9, tmax = -1e9;
      for (const auto& [t, v] : ser.samples) {
        tmin = std::min(tmin, v);
        tmax = std::max(tmax, v);
      }
      XR_LOGI(
          "IMU temperature {}: {} samples from {}, smoothed over {} s{}: {:.2f} .. {:.2f} degC, reference (mean) {:.2f}; "
          "curves linear std {} quadratic std {}; random walk + c |dT|^{} with c {}",
          fData_.slamInfo.imuLabels[k], ser.numRaw, ser.source, s.imuTempSmoothSec,
          ser.lagSec > 0 ? fmt::format(", lag {} s", ser.lagSec) : std::string(), tmin, tmax, ser.ref,
          vec4Str(imuTempSlopeStd_), vec4Str(imuTempQuadStd_), imuTempRwPow_, vec4Str(imuTempRwVar_));
    }
    if (camThermal) {
      XR_LOGI("Camera walks: temperature of the default series ({}, no lag)", imuTempDefault_.source);
    }
  }
}

static double tempSeriesAt(const std::vector<std::pair<int64_t, double>>& series, int64_t timestampUs) {
  XR_CHECK(!series.empty());
  auto it = std::lower_bound(
      series.begin(), series.end(), timestampUs, [](const auto& a, int64_t t) { return a.first < t; });
  if (it == series.begin()) {
    return it->second;
  }
  if (it == series.end()) {
    return series.back().second;
  }
  const auto& [t1, v1] = *it;
  const auto& [t0, v0] = *(it - 1);
  const double w = t1 > t0 ? double(timestampUs - t0) / double(t1 - t0) : 0.0;
  return (1 - w) * v0 + w * v1;
}

double SingleSessionAdapter::camLagTempAt(int64_t timestampUs) const {
  return tempSeriesAt(camFocalTempSeries_.samples, timestampUs);
}

double SingleSessionAdapter::imuTempAt(int64_t timestampUs) const {
  return tempSeriesAt(imuTempDefault_.samples, timestampUs);
}

double SingleSessionAdapter::imuTempAt(int64_t timestampUs, int imuIndex) const {
  return tempSeriesAt(imuTempOfImu_.at(imuIndex).samples, timestampUs);
}

void SingleSessionAdapter::addAllRandomWalkFactors(
    double imuRWinflate,
    double camIntrRWinflate,
    double imuExtrRWinflate,
    double camExtrRWinflate) {
  addImuRWFactors(imuRWinflate);

  addCamIntrinsicsRWFactors(camIntrRWinflate);

  if (numImus_ > 1) {
    addImuExtrinsicsRWFactors(imuExtrRWinflate);
  }

  addCamExtrinsicsRWFactors(camExtrRWinflate);
}

void SingleSessionAdapter::addImuRWFactors(double imuRWinflate) {
  if (verbosity_ != Muted) {
    XR_LOGI("Adding RW on imu calibs (nimus: {})", numImus_);
  }

  const bool thermalCurves = imuTempSlopeStd_.any() || imuTempQuadStd_.any();
  const bool thermalRw = imuTempRwVar_.any();
  if (thermalCurves) {
    Vec<SingleSessionProblem::kImuThermalDim> priorSqrtH, mask;
    for (int g = 0; g < 4; g++) {
      for (int k = 0; k < 3; k++) {
        // groups not modeled: masked out of the walk (mask 0) and a unit prior keep them at 0
        priorSqrtH[3 * g + k] = imuTempSlopeStd_[g] > 0 ? 1.0 / imuTempSlopeStd_[g] : 1.0;
        priorSqrtH[12 + 3 * g + k] = imuTempQuadStd_[g] > 0 ? 1.0 / imuTempQuadStd_[g] : 1.0;
        mask[3 * g + k] = imuTempSlopeStd_[g] > 0 ? 1.0 : 0.0;
        mask[12 + 3 * g + k] = imuTempQuadStd_[g] > 0 ? 1.0 : 0.0;
      }
    }
    if (!imuGyroTempSlopePrior_.empty()) {
      // (--imu-gyro-temp-slope-prior) device priors: the zero-mean gyro-bias slope prior of the IMUs concerned is
      // switched off (sqrt-information 1e-12) and replaced by a prior centred on the given mean
      XR_CHECK(imuTempSlopeStd_[0] > 0, "--imu-gyro-temp-slope-prior needs the gyro-bias slope of --imu-temp-slope-std");
      Vec<SingleSessionProblem::kImuThermalDim> body = priorSqrtH, other = priorSqrtH;
      if (imu2GyroTempSlopeStd_ > 0.0) {
        other.head<3>().setConstant(1.0 / imu2GyroTempSlopeStd_);
      }
      for (const auto& [imu, mean, sd] : imuGyroTempSlopePrior_) {
        (imu == 0 ? body : other).head<3>().setConstant(1e-12);
      }
      prob_.imuThermal_init(numImus_, body, mask, &other);
      for (const auto& [imu, mean, sd] : imuGyroTempSlopePrior_) {
        for (int k = (imu == 0 ? 0 : 1); k < (imu == 0 ? 1 : numImus_); k++) {
          prob_.addImuThermalGyroSlopePrior(k, mean, sd);
          if (verbosity_ != Muted) {
            XR_LOGI(
                "IMU {}: gyro-bias thermal slope device prior mean {} {} {} std {} rad/s/degC", k, mean[0], mean[1],
                mean[2], sd);
          }
        }
      }
    } else if (imu2GyroTempSlopeStd_ > 0.0) {
      // (--imu2-gyro-temp-slope-std) the IMUs after the body IMU: own gyro-bias slope prior
      XR_CHECK(imuTempSlopeStd_[0] > 0, "--imu2-gyro-temp-slope-std needs the gyro-bias slope of --imu-temp-slope-std");
      Vec<SingleSessionProblem::kImuThermalDim> other = priorSqrtH;
      other.head<3>().setConstant(1.0 / imu2GyroTempSlopeStd_);
      prob_.imuThermal_init(numImus_, priorSqrtH, mask, &other);
      if (verbosity_ != Muted) {
        XR_LOGI("IMUs after the body IMU: gyro-bias thermal slope prior std {} rad/s/degC", imu2GyroTempSlopeStd_);
      }
    } else {
      prob_.imuThermal_init(numImus_, priorSqrtH, mask);
    }
  }
  std::vector<double> sumAbsDt(numImus_, 0.0), maxAbsDt(numImus_, 0.0);

  int64_t nAdded = 0;
  const int numVariables = prob_.numImuCalibVariables();
  for (size_t i = 0; i < numVariables; i++) {
    const auto& thisVar = prob_.imuCalib_at(i);
    XR_CHECK_GE(thisVar.sensorIndex, 0);
    if (thisVar.prevVarIndex < 0) {
      continue;
    }
    const auto& prevVar = prob_.imuCalib_at(thisVar.prevVarIndex);

    const int fIdx = matcher_.slamImuIndexToFactoryCalib[thisVar.sensorIndex];
    const auto& noiseParams = fData_.factoryCalibration.imuNoiseModels[fIdx];
    VecX diagCov = imuCalibRandomWalkCov(
        noiseParams,
        *thisVar.var.value.jacInd,
        (thisVar.averageTimestampUs - prevVar.averageTimestampUs) * 1e-6);
    diagCov *= imuRWinflate;
    {
      const auto& j = *thisVar.var.value.jacInd;
      const int gi[8] = {j.gyroBiasIdx(), j.accelBiasIdx(), j.gyroScaleIdx(), j.accelScaleIdx(), j.gyroNonorthIdx(),
                         j.accelNonorthIdx(), j.referenceImuTimeOffsetIdx(), j.gyroAccelTimeOffsetIdx()};
      const int gn[8] = {3, 3, 3, 3, 6, 3, 1, 1};
      for (int g = 0; g < 8; g++) {
        if (gi[g] >= 0 && imuRwGroupInfl_[g] != 1.0) {
          diagCov.segment(gi[g], gn[g]) *= imuRwGroupInfl_[g];
        }
        if (gi[g] >= 0 && thisVar.sensorIndex > 0 && !imu2RwGroupInfl_.empty() && imu2RwGroupInfl_[g] != 1.0) {
          diagCov.segment(gi[g], gn[g]) *= imu2RwGroupInfl_[g];
        }
      }
    }
    if (thisVar.sensorIndex > 0 && imu2GyroBiasRwInfl_ != 1.0 && thisVar.var.value.jacInd->gyroBiasIdx() >= 0) {
      diagCov.segment<3>(thisVar.var.value.jacInd->gyroBiasIdx()) *= imu2GyroBiasRwInfl_; // --imu2-gyro-bias-rw-infl
    }
    double dT = 0.0, dT2 = 0.0;
    if (thermalCurves || thermalRw) {
      const int k = thisVar.sensorIndex;
      const double tRef = imuTempOfImu_.at(k).ref;
      const double T0 = imuTempAt(prevVar.averageTimestampUs, k) - tRef;
      const double T1 = imuTempAt(thisVar.averageTimestampUs, k) - tRef;
      dT = T1 - T0;
      dT2 = T1 * T1 - T0 * T0;
      sumAbsDt[k] += std::abs(dT);
      maxAbsDt[k] = std::max(maxAbsDt[k], std::abs(dT));
    }
    if (thermalRw && dT != 0.0) {
      const auto& j = *thisVar.var.value.jacInd;
      const int idx[4] = {j.gyroBiasIdx(), j.accelBiasIdx(), j.gyroScaleIdx(), j.accelScaleIdx()};
      const double f = std::pow(std::abs(dT), imuTempRwPow_);
      for (int g = 0; g < 4; g++) {
        if (idx[g] >= 0 && imuTempRwVar_[g] > 0) {
          diagCov.segment<3>(idx[g]).array() += imuTempRwVar_[g] * f;
        }
      }
    }
    VecX diagSqrtH = diagCov.cwiseInverse().cwiseSqrt();
    prob_.addImuCalibRWFactor(thisVar.prevVarIndex, i, diagSqrtH, dT, dT2);
    nAdded++;
  }
  if (verbosity_ != Muted) {
    XR_LOGI("Added RW on imu calibs: {}", nAdded);
    for (int k = 0; k < numImus_ && (thermalCurves || thermalRw); k++) {
      XR_LOGI(
          "IMU temperature in the RW ({}): sum |dT| {:.2f} degC, max |dT| per window {:.3f}; curves {}, widened walk {}",
          fData_.slamInfo.imuLabels[k], sumAbsDt[k], maxAbsDt[k], thermalCurves ? "on" : "off",
          thermalRw ? "on" : "off");
    }
  }
}

void SingleSessionAdapter::addCamIntrinsicsRWFactors(double camIntrRWinflate) {
  if (verbosity_ != Muted) {
    XR_LOGI("Adding RW on camera intrinsics (ncams: {})", numCameras_);
  }

  int64_t nAdded = 0;
  double sumAbsDtFocal = 0.0;
  if (camFocalTempStd_ > 0) {
    XR_CHECK(!camFocalTempSeries_.samples.empty(), "--cam-focal-temp-std needs --imu-temp-csv");
    prob_.camFocalTemp_init(numCameras_, camFocalTempStd_);
  }
  if (!camIntrTempSqrtH_.empty()) {
    camThermalVarsInit();
  }
  // (1211o) per camera, for the log: walks, focal walk std per sqrt(s) and dt (smallest, largest)
  std::map<int, std::tuple<int, double, double, double, double>> focalWalkStats;
  const int numVariables = prob_.numCameraModelVariables();
  for (size_t i = 0; i < numVariables; i++) {
    const auto& thisVar = prob_.cameraModel_at(i);
    XR_CHECK_GE(thisVar.sensorIndex, 0);
    if (thisVar.prevVarIndex < 0) {
      continue;
    }
    const auto& prevVar = prob_.cameraModel_at(thisVar.prevVarIndex);

    VecX diagCov = cameraModelRandomWalkCov(
        thisVar.var.value,
        /* dtSec = */ (thisVar.averageTimestampUs - prevVar.averageTimestampUs) * 1e-6
        /* deltaTempC = */);
    diagCov *= camIntrRWinflate;
    {
      const int nProj = thisVar.var.value.model.numProjectionParameters();
      const int nDist = thisVar.var.value.model.numDistortionParameters();
      diagCov.head(nProj) *= camIntrRwGroupInfl_[0];
      diagCov.segment(nProj, nDist) *= camIntrRwGroupInfl_[1];
      if (camTempRwVar_[0] > 0) {
        const double dT = imuTempAt(thisVar.averageTimestampUs) - imuTempAt(prevVar.averageTimestampUs);
        diagCov.head(nProj).array() += camTempRwVar_[0] * std::pow(std::abs(dT), imuTempRwPow_);
      }
    }
    if (camFocalRwStd_ > 0.0) { // --cam-focal-rw-std: the focal (projection parameter 0) walk replaced
      const double dtSec = (thisVar.averageTimestampUs - prevVar.averageTimestampUs) * 1e-6;
      diagCov(0) = camFocalRwStd_ * camFocalRwStd_ * dtSec;
    }
    if (const double f = camFocalRwScale_.at(thisVar.sensorIndex); f != 1.0) { // (1211o) --cam-focal-rw-scale-cam
      diagCov(0) *= f * f;
    }
    { // (1211o) for the log: the focal walk std per sqrt(s) and the time between the windows
      const double dtSec = (thisVar.averageTimestampUs - prevVar.averageTimestampUs) * 1e-6;
      const double sd = std::sqrt(diagCov(0) / dtSec);
      auto& [n, minSd, maxSd, minDt, maxDt] = focalWalkStats[thisVar.sensorIndex];
      minSd = n == 0 ? sd : std::min(minSd, sd);
      maxSd = n == 0 ? sd : std::max(maxSd, sd);
      minDt = n == 0 ? dtSec : std::min(minDt, dtSec);
      maxDt = n == 0 ? dtSec : std::max(maxDt, dtSec);
      n++;
    }
    for (const auto& [idx, rwStd, priorStd] : camIntrDc_.at(thisVar.sensorIndex)) { // --cam-intr-dc-rw-std
      diagCov(idx) = rwStd * rwStd * (thisVar.averageTimestampUs - prevVar.averageTimestampUs) * 1e-6;
    }
    VecX diagSqrtH = diagCov.cwiseInverse().cwiseSqrt();
    if (!camIntrTempSqrtH_.empty() && camIntrTempCamOn_.at(thisVar.sensorIndex)) { // thermal groups (+ focal K)
      const double dT = camLagTempAt(thisVar.averageTimestampUs) - camLagTempAt(prevVar.averageTimestampUs);
      prob_.addCamIntrRWFactorThermal8(thisVar.prevVarIndex, i, diagSqrtH, dT, camFocalTempStd_ > 0);
    } else if (camFocalTempStd_ > 0) {
      const double dT = tempSeriesAt(camFocalTempSeries_.samples, thisVar.averageTimestampUs) -
          tempSeriesAt(camFocalTempSeries_.samples, prevVar.averageTimestampUs);
      sumAbsDtFocal += std::abs(dT);
      prob_.addCamIntrRWFactorThermal(thisVar.prevVarIndex, i, diagSqrtH, dT);
    } else {
      prob_.addCamIntrRWFactor(thisVar.prevVarIndex, i, diagSqrtH);
    }
    nAdded++;
  }
  if (verbosity_ != Muted) {
    XR_LOGI("Added RW on camera intrinsics: {}", nAdded);
    for (const auto& [c, st] : focalWalkStats) {
      const auto& [n, minSd, maxSd, minDt, maxDt] = st;
      XR_LOGI(
          "Camera {} focal walk: {} factors, std {:.6g} .. {:.6g} px/sqrt(s) (rw-scale {}), dt {:.3f} .. {:.3f} s, "
          "per-factor std {:.6g} .. {:.6g} px",
          c, n, minSd, maxSd, camFocalRwScale_.at(c), minDt, maxDt, minSd * std::sqrt(minDt), maxSd * std::sqrt(maxDt));
    }
    if (camFocalTempStd_ > 0) {
      XR_LOGI("Thermal focal model in the walk: sum |dT_lag| {:.2f} degC over the walks of all cameras", sumAbsDtFocal);
    }
  }
}

// (for an IMU chained through a camera, --imu-extr-parent-cam, the variables are T_Imu_Cam: the
// same walk then holds the rigid link to the camera)
void SingleSessionAdapter::addImuExtrinsicsRWFactors(double imuExtrRWinflate) {
  if (verbosity_ != Muted) {
    XR_LOGI("Adding RW on imu extrinsics (nimus: {})", numImus_);
  }

  int64_t nAdded = 0;
  const int numVariables = prob_.numImuExtrinsicsVariables();
  for (size_t i = 0; i < numVariables; i++) {
    const auto& thisVar = prob_.T_Imu_BodyImu_at(i);
    XR_CHECK_GE(thisVar.sensorIndex, 0);
    if (thisVar.prevVarIndex < 0) {
      continue;
    }
    const auto& prevVar = prob_.T_Imu_BodyImu_at(thisVar.prevVarIndex);

    const int fIdx = matcher_.slamImuIndexToFactoryCalib[thisVar.sensorIndex];
    const auto& noiseParams = fData_.factoryCalibration.imuNoiseModels[fIdx];
    VecX diagCov = imuExtrRandomWalkCov(
        noiseParams,
        /* dtSec = */ (thisVar.averageTimestampUs - prevVar.averageTimestampUs) * 1e-6);
    diagCov *= imuExtrRWinflate;
    if (imuExtrRwRotInfl_ != 1.0) {
      diagCov.tail<3>() *= imuExtrRwRotInfl_;
    }
    VecX diagSqrtH = diagCov.cwiseInverse().cwiseSqrt();
    prob_.addImuExtrRWFactor(thisVar.prevVarIndex, i, diagSqrtH);
    nAdded++;
  }
  if (verbosity_ != Muted) {
    XR_LOGI("Added RW on imu extrinsics: {}", nAdded);
  }
}

void SingleSessionAdapter::addCamExtrinsicsRWFactors(double camExtrRWinflate) {
  if (verbosity_ != Muted) {
    XR_LOGI("Adding RW on camera extrinsics (ncams: {})", numCameras_);
  }

  int64_t nAdded = 0;
  if (camExtrTempCamIdx_ >= 0) {
    camThermalVarsInit();
  }
  const int numVariables = prob_.numCameraExtrinsicsVariables();
  for (size_t i = 0; i < numVariables; i++) {
    const auto& thisVar = prob_.T_Cam_BodyImu_at(i);
    XR_CHECK_GE(thisVar.sensorIndex, 0);
    if (thisVar.prevVarIndex < 0) {
      continue;
    }
    const auto& prevVar = prob_.T_Cam_BodyImu_at(thisVar.prevVarIndex);

    VecX diagCov = camExtrRandomWalkCov(
        /* dtSec = */ (thisVar.averageTimestampUs - prevVar.averageTimestampUs) * 1e-6
        /* deltaTempC = */);
    diagCov *= camExtrRWinflate;
    if (camExtrRWCam_ < 0 || camExtrRWCam_ == thisVar.sensorIndex) {
      diagCov.head<3>() *= camExtrRWPosInfl_; // SE3 tangent: translation first
      diagCov.tail<3>() *= camExtrRWRotInfl_;
    }
    diagCov.tail<3>() *= camExtrRwGroupInfl_[0];
    diagCov.head<3>() *= camExtrRwGroupInfl_[1];
    if (camTempRwVar_[1] > 0 || camTempRwVar_[2] > 0) {
      const double f = std::pow(
          std::abs(imuTempAt(thisVar.averageTimestampUs) - imuTempAt(prevVar.averageTimestampUs)), imuTempRwPow_);
      diagCov.tail<3>().array() += camTempRwVar_[1] * f;
      diagCov.head<3>().array() += camTempRwVar_[2] * f;
    }
    const double dtSec = (thisVar.averageTimestampUs - prevVar.averageTimestampUs) * 1e-6;
    const bool extrTherm = thisVar.sensorIndex == camExtrTempCamIdx_; // --cam-extr-temp-std
    const double extrDT = extrTherm
        ? camLagTempAt(thisVar.averageTimestampUs) - camLagTempAt(prevVar.averageTimestampUs)
        : 0.0;
    auto addFull = [&](const Mat66& sq) {
      if (extrTherm) {
        prob_.addCamExtrRWFactorThermal(thisVar.prevVarIndex, i, sq, extrDT);
      } else {
        prob_.addCamExtrRWFactorFull(thisVar.prevVarIndex, i, sq);
      }
    };
    if (thisVar.sensorIndex == camExtrFemCam_) { // --cam-extr-fem: the FEM walk replaces the stock one
      if (camExtrFemRotOnly_) { // rotation block from the file, translation stock (diagCov as computed above)
        XR_CHECK_GT(camExtrFemRwScale_, 0.0, "--cam-extr-fem-rot-only needs --cam-extr-fem-rw-scale > 0");
        const Eigen::LLT<Mat33> lr(
            camExtrFemCovWalk_.bottomRightCorner<3, 3>() * dtSec * camExtrFemRwScale_ * camExtrFemRwScale_);
        XR_CHECK(lr.info() == Eigen::Success, "--cam-extr-fem: cov_walk_per_s rotation block not positive definite");
        Mat66 sq = Mat66::Zero();
        sq.topLeftCorner<3, 3>() = diagCov.head<3>().cwiseInverse().cwiseSqrt().asDiagonal();
        sq.bottomRightCorner<3, 3>() = lr.matrixL().solve(Mat33::Identity());
        addFull(sq);
        nAdded++;
      } else if (camExtrFemRwScale_ > 0.0) {
        const Eigen::LLT<Mat66> llt(camExtrFemCovWalk_ * dtSec * camExtrFemRwScale_ * camExtrFemRwScale_);
        XR_CHECK(llt.info() == Eigen::Success, "--cam-extr-fem: cov_walk_per_s is not positive definite");
        addFull(llt.matrixL().solve(Mat66::Identity()));
        nAdded++;
      }
      continue;
    }
    if (camExtrIsAnchor(thisVar.sensorIndex) && camExtrAnchorRwStd_[0] > 0.0) { // --cam-extr-anchor-rw-std
      diagCov.head<3>().setConstant(camExtrAnchorRwStd_[0] * camExtrAnchorRwStd_[0] * dtSec);
      diagCov.tail<3>().setConstant(camExtrAnchorRwStd_[1] * camExtrAnchorRwStd_[1] * dtSec);
    }
    VecX diagSqrtH = diagCov.cwiseInverse().cwiseSqrt();
    if (extrTherm) {
      addFull(Mat66(diagSqrtH.asDiagonal()));
      nAdded++;
      continue;
    }
    prob_.addCamExtrRWFactor(thisVar.prevVarIndex, i, diagSqrtH);
    nAdded++;
  }
  if (verbosity_ != Muted) {
    XR_LOGI("Camera RW on imu extrinsics: {}", nAdded);
    if (camExtrRWRotInfl_ != 1.0 || camExtrRWPosInfl_ != 1.0) {
      XR_LOGI(
          "Camera extrinsics RW variance inflated by {} (rotation) and {} (translation) on camera(s) {}",
          camExtrRWRotInfl_, camExtrRWPosInfl_, camExtrRWCam_ < 0 ? std::string("all") : std::to_string(camExtrRWCam_));
    }
  }
}

} // namespace visual_inertial_ba
