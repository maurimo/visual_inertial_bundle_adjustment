/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <camera_model/RandomWalkCov.h>
#include <extrinsics_model/RandomWalkCov.h>
#include <imu_model/RandomWalkCov.h>
#include <viba/common/Settings.h>
#include <viba/single_session/SingleSessionAdapter.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <map>
#include <set>
#include <tuple>
#include <type_traits>
#include <unordered_map>

#define DEFAULT_LOG_CHANNEL "ViBa::FactoryCalibPriors"
#include <logging/Log.h>

namespace visual_inertial_ba {

using RigSensorToIndex = SingleSessionProblem::RigSensorToIndex;

// (1213a) --fprio-first-window-only: the per-window diagonal priors of one sensor, gathered; the first window is the
// one with the smallest mean time (ties: smallest index), sumH the summed information of all windows
struct FirstWindowGather {
  int64_t firstIdx = -1;
  int64_t firstT = 0;
  std::vector<std::pair<int64_t, VecX>> wins;
  VecX sumH;
};
static void firstWindowAdd(FirstWindowGather& g, int64_t idx, int64_t tUs, const VecX& H) {
  if (g.firstIdx < 0 || tUs < g.firstT || (tUs == g.firstT && idx < g.firstIdx)) {
    g.firstIdx = idx;
    g.firstT = tUs;
  }
  g.wins.emplace_back(idx, H);
  if (g.sumH.size() == 0) {
    g.sumH = H;
  } else {
    g.sumH += H;
  }
}

// Util: count how many times a calib variable is referenced by KRs
// Returns map {calibVarIndex -> (count, sensorIndex)}
static auto getParamToCountSensorIndex(const RigSensorToIndex& rigSensorToCalibIndex) {
  std::unordered_map<int64_t, std::pair<int, int>> refCounts;
  for (auto [rigIndexSensorIndex, varIndex] : rigSensorToCalibIndex) {
    auto [rigIndex, sensorIndex] = rigIndexSensorIndex;
    auto& ref = refCounts[varIndex];
    ref.first++;
    ref.second = sensorIndex; // save sensor index
  }
  return refCounts;
}

void SingleSessionAdapter::addCamIntrFactoryCalibPriors(double stdDevInflate) {
  if (verbosity_ != Muted) {
    XR_LOGI("Adding factory-priors on imu calibs (nimus: {})", numImus_);
  }
  auto refCounts = getParamToCountSensorIndex(prob_.rigCamToModelIndex());
  std::map<int, double> camTotalCount; // per camera (--cam-intr-dc-*)
  std::map<int, double> camTempRef; // per camera: count-weighted mean T_lag (thermal groups)
  for (auto& [calibIndex, ref] : refCounts) {
    camTotalCount[ref.second] += ref.first;
  }
  if (!camIntrTempSqrtH_.empty()) {
    camThermalVarsInit();
    for (auto& [calibIndex, ref] : refCounts) {
      camTempRef[ref.second] +=
          ref.first * camLagTempAt(prob_.cameraModel_at(calibIndex).averageTimestampUs) / camTotalCount[ref.second];
    }
  }

  int64_t nAdded = 0;
  // (1213a) --fprio-first-window-only: per camera the gathered windows, held-component mask, per-window prior centre
  std::map<int, FirstWindowGather> fwIntr;
  std::map<int, VecX> fwIntrMask;
  std::map<int64_t, CameraModelParam> fwIntrPrior;
  XR_CHECK(
      !fprioFirstWindowOnly_ || camIntrTempSqrtH_.empty(),
      "--fprio-first-window-only with the camera thermal groups is not supported");
  std::map<int, VecX> intrHSum; // (1213b) per camera, summed information of every component (log only)
  // (1211o) per camera, for the log: windows, focal information sum, smallest / largest per-window focal std
  std::map<int, std::tuple<int, double, double, double>> focalStats;
  for (auto& [calibIndex, countAndIndex] : refCounts) {
    auto [count, camIndex] = countAndIndex;

    const int fIdx = matcher_.slamCamIndexToFactoryCalib[camIndex];
    CameraModelParam factoryModelParams =
        fData_.factoryCalibration.calib.getConvertedCameraModelParam(fIdx);
    const CameraModelParam& calib = prob_.cameraModel_at(calibIndex).var.value;
    // the prior must have the same parametrization as the variable
    factoryModelParams.setEstimateReadoutTime(calib.estimateReadoutTime);
    factoryModelParams.setEstimateTimeOffset(calib.estimateTimeOffset);
    if (calib.estimateReadoutTime && !factoryModelParams.model.getReadOutTimeSec().has_value()) {
      factoryModelParams.model.getReadOutTimeSecMut() = calib.model.getReadOutTimeSec();
    }

    // SANITY check: the first param (fx or unique focal length) should not be too far.
    // if that is the case most likely the camera calibration is incorrectly adapted to resolution
    constexpr double kFocalLEngthMaxRelError = 0.1; // a generous 10%
    const double onlineCalibF = calib.intrinsicParams()[0];
    const double factoryCalibF = factoryModelParams.intrinsicParams()[0];
    XR_CHECK_LT(
        std::abs(factoryCalibF - onlineCalibF) / factoryCalibF,
        kFocalLEngthMaxRelError,
        "\nCamera n. {}: factory calibration prior params\n  {}\n"
        "are very different from online calibration params\n  {}\n"
        "This is likely due to incorrectly adapted camera calibration,\n"
        "make sure that online and factory calibration params refer to\n"
        "the same image resolution.",
        camIndex,
        factoryModelParams.intrinsicParams(),
        calib.intrinsicParams());

    VecX turnOnStdDev = cameraModelTurnOnStdDev(calib);
    turnOnStdDev *= stdDevInflate;
    if (camFocalFprioScale_.at(camIndex) != 1.0) { // (1211o) --cam-focal-fprio-scale-cam: the focal only
      turnOnStdDev[0] *= camFocalFprioScale_.at(camIndex);
    }
    if (camIntrFactoryNonFocalInfl_ != 1.0) {
      // principal point and distortion (all the intrinsics after the focal length; not the times)
      const int n = calib.model.numProjectionParameters() + calib.model.numDistortionParameters();
      turnOnStdDev.segment(1, n - 1) *= camIntrFactoryNonFocalInfl_;
      const std::string& camLabel = fData_.factoryCalibration.cameraLabels.at(fIdx);
      const bool freeThisCam = camIntrFactoryFreeCam_.empty() ||
          std::find(camIntrFactoryFreeCam_.begin(), camIntrFactoryFreeCam_.end(), camLabel) !=
              camIntrFactoryFreeCam_.end(); // (1212a) --cam-intr-fprio-free-cam
      for (int idx : freeThisCam ? camIntrFactoryFreeIdx_ : std::vector<int>{}) { // exempted: back to the inflated turn-on
        XR_CHECK(idx > 0 && idx < n, "--cam-intr-fprio-free-idx {} out of range", idx);
        turnOnStdDev[idx] /= camIntrFactoryNonFocalInfl_;
        if (camIntrFactoryFreeInfl_ != 1.0) { // (1213b) --cam-intr-fprio-free-infl
          turnOnStdDev[idx] *= camIntrFactoryFreeInfl_;
        }
      }
    }
    // (--cam-intr-dc-*) the walked decentering parameters: the H x count of all windows sum to 1 / std^2
    for (const auto& [idx, rwStd, priorStd] : camIntrDc_.at(camIndex)) {
      turnOnStdDev[idx] = priorStd * std::sqrt(camTotalCount[camIndex]);
    }
    VecX H = turnOnStdDev.cwiseProduct(turnOnStdDev).cwiseInverse();
    H *= count;
    if (!camIntrFactoryFreeIdx_.empty()) { // (1213b) for the log: every component's summed information
      auto it = intrHSum.find(camIndex);
      if (it == intrHSum.end()) {
        intrHSum.emplace(camIndex, H);
      } else {
        it->second += H;
      }
    }
    {
      auto& [nWin, sumH, minStd, maxStd] = focalStats[camIndex];
      const double sd = 1.0 / std::sqrt(H[0]);
      minStd = nWin == 0 ? sd : std::min(minStd, sd);
      maxStd = nWin == 0 ? sd : std::max(maxStd, sd);
      nWin++;
      sumH += H[0];
    }

    if (!camIntrTempSqrtH_.empty() && camIntrTempCamOn_.at(camIndex)) { // thermal groups (cx, cy / p, s)
      const double dT = camLagTempAt(prob_.cameraModel_at(calibIndex).averageTimestampUs) - camTempRef[camIndex];
      prob_.addCamIntrinsicsPriorThermal(calibIndex, factoryModelParams, H.cwiseSqrt(), dT);
      continue;
    }
    if (fprioFirstWindowOnly_) { // (1213a) gathered, added below
      XR_CHECK(camIntrDc_.at(camIndex).empty(), "--fprio-first-window-only with --cam-intr-dc-* is not supported");
      VecX fixedMask = VecX::Zero(H.size()); // 1: held by --cam-intr-fprio-nonfocal-infl < 1 (stays on every window)
      if (camIntrFactoryNonFocalInfl_ < 1.0) {
        const int n = calib.model.numProjectionParameters() + calib.model.numDistortionParameters();
        fixedMask.segment(1, n - 1).setOnes();
        const std::string& camLabel = fData_.factoryCalibration.cameraLabels.at(fIdx);
        const bool freeThisCam = camIntrFactoryFreeCam_.empty() ||
            std::find(camIntrFactoryFreeCam_.begin(), camIntrFactoryFreeCam_.end(), camLabel) !=
                camIntrFactoryFreeCam_.end();
        for (int idx : freeThisCam ? camIntrFactoryFreeIdx_ : std::vector<int>{}) {
          fixedMask[idx] = 0.0;
        }
      }
      firstWindowAdd(fwIntr[camIndex], calibIndex, prob_.cameraModel_at(calibIndex).averageTimestampUs, H);
      fwIntrMask[camIndex] = fixedMask;
      fwIntrPrior.insert_or_assign(calibIndex, factoryModelParams);
      continue;
    }
    prob_.addCamIntrinsicsPrior(calibIndex, factoryModelParams, H);
  }
  if (fprioFirstWindowOnly_) {
    for (const auto& [c, g] : fwIntr) {
      const VecX& m = fwIntrMask.at(c);
      const VecX free = VecX::Ones(m.size()) - m;
      int nFixedOnly = 0;
      for (const auto& [idx, Hw] : g.wins) {
        if (idx == g.firstIdx) {
          prob_.addCamIntrinsicsPrior(idx, fwIntrPrior.at(idx), VecX(g.sumH.cwiseProduct(free) + Hw.cwiseProduct(m)));
        } else if (m.any()) {
          prob_.addCamIntrinsicsPrior(idx, fwIntrPrior.at(idx), VecX(Hw.cwiseProduct(m)));
          nFixedOnly++;
        }
      }
      if (verbosity_ != Muted) {
        XR_LOGI(
            "(1213a --fprio-first-window-only) camera {} intrinsics factory prior on the first window only (variable "
            "{}, t {} us): focal std {:.6g} px (summed over {} windows); held components ({} of {}) keep their "
            "per-window prior on the other {} windows",
            c, g.firstIdx, g.firstT, 1.0 / std::sqrt(g.sumH[0]), g.wins.size(), int(m.sum()), int(m.size()),
            nFixedOnly);
      }
    }
  }
  if (verbosity_ != Muted) {
    for (const auto& [c, hs] : intrHSum) { // (1213b)
      XR_LOGI(
          "(1213b) camera {} intrinsics factory prior, total std over the recording per component (free idx x {}): {}",
          c, camIntrFactoryFreeInfl_, VecX(hs.cwiseSqrt().cwiseInverse()));
    }
    XR_LOGI("Added factory-priors on imu calibs: {}", nAdded);
    // (1211o) the focal-length factory prior per camera: per-window std (H x key-rig count) and the total over the
    // recording (1 / sqrt of the windows' summed information; independent of the window length)
    for (const auto& [c, st] : focalStats) {
      const auto& [nWin, sumH, minStd, maxStd] = st;
      XR_LOGI(
          "Camera {} focal factory prior: {} windows, {} key rigs, std per key rig {:.6g} px (fprio-scale {}), per "
          "window {:.6g} .. {:.6g} px, total over the recording {:.6g} px",
          c, nWin, camTotalCount[c], 1.0 / std::sqrt(sumH / camTotalCount[c]), camFocalFprioScale_.at(c), minStd,
          maxStd, 1.0 / std::sqrt(sumH));
    }
  }
}

// Coupling of the focal lengths (intrinsics index 0) of the two SLAM cameras 0 and 1, see
// --cam-focal-couple-std and --cam-focal-couple-rw-std.
// Prior: for every calibration window k with an intrinsics variable of both cameras,
//   d_k = (f0_k - f0_factory) - (f1_k - f1_factory), information count_k / (total * D^2),
// count_k = key rigs referencing camera 0's variable of the window (the count of the factory
// prior), total = sum of count_k over the windows with the factor: the informations sum to 1 / D^2.
// Walk: for consecutive windows k, k+1 (the pairs of the intrinsics walk, dt = time between the
// windows' average key-rig times, camera 0's variables)
//   ((f0_{k+1} - f0_k) - (f1_{k+1} - f1_k)) / (Dw sqrt(dt)).
void SingleSessionAdapter::addCamFocalCouplingFactors(double coupleStdPx, double coupleRwStdPx) {
  if (coupleStdPx <= 0.0 && coupleRwStdPx <= 0.0) {
    return;
  }
  if (numCameras_ < 2) {
    XR_LOGW("Camera focal-length coupling: the problem has {} camera(s), no factors added", numCameras_);
    return;
  }

  // window variables of camera 0 (with their key-rig counts) and their camera-1 partners
  std::map<int64_t, int> count0;
  std::unordered_map<int64_t, int64_t> rigToVar1;
  for (const auto& [rigCam, varIndex] : prob_.rigCamToModelIndex()) {
    if (rigCam.second == 0) {
      count0[varIndex]++;
    } else if (rigCam.second == 1) {
      rigToVar1[rigCam.first] = varIndex;
    }
  }
  std::map<int64_t, int64_t> partner; // camera-0 variable -> camera-1 variable (same window)
  std::map<int64_t, bool> ambiguous;
  for (const auto& [rigCam, varIndex] : prob_.rigCamToModelIndex()) {
    if (rigCam.second != 0) {
      continue;
    }
    const auto it = rigToVar1.find(rigCam.first);
    if (it == rigToVar1.end()) {
      continue;
    }
    const auto [pit, inserted] = partner.emplace(varIndex, it->second);
    if (!inserted && pit->second != it->second) {
      ambiguous[varIndex] = true; // windows of the two cameras not aligned: no factor
    }
  }
  for (const auto& [v0, _] : ambiguous) {
    partner.erase(v0);
  }
  for (const auto& [v0, v1] : partner) {
    const auto& m0 = prob_.cameraModel_at(v0).var.value.model;
    const auto& m1 = prob_.cameraModel_at(v1).var.value.model;
    if (m0.modelName() != m1.modelName() || m0.numParameters() != m1.numParameters()) {
      XR_LOGW("Camera focal-length coupling: cameras 0 and 1 have different camera models, no factors added");
      return;
    }
  }

  const auto factoryFocal = [&](int camIndex) {
    const int fIdx = matcher_.slamCamIndexToFactoryCalib[camIndex];
    return fData_.factoryCalibration.calib.getConvertedCameraModelParam(fIdx).intrinsicParams()[0];
  };
  const double f0Factory = factoryFocal(0), f1Factory = factoryFocal(1);

  int64_t nPrior = 0, nWalk = 0;
  double totalCount = 0.0;
  if (coupleStdPx > 0.0) {
    for (const auto& [v0, v1] : partner) {
      totalCount += count0.at(v0);
    }
    if (fprioFirstWindowOnly_) { // (1213a) the pair of the first camera-0 window only, with the total 1 / D^2
      int64_t first0 = -1, firstT = 0;
      for (const auto& [v0, v1] : partner) {
        const int64_t t = prob_.cameraModel_at(v0).averageTimestampUs;
        if (first0 < 0 || t < firstT) {
          first0 = v0;
          firstT = t;
        }
      }
      if (first0 >= 0) {
        prob_.addCamFocalCouplePrior(first0, partner.at(first0), f0Factory, f1Factory, 1.0 / coupleStdPx);
        nPrior++;
        if (verbosity_ != Muted) {
          XR_LOGI(
              "(1213a --fprio-first-window-only) focal coupling prior on the first window only (camera-0 variable "
              "{}, t {} us), std {} px",
              first0, firstT, coupleStdPx);
        }
      }
    } else {
      for (const auto& [v0, v1] : partner) {
        const double info = count0.at(v0) / (totalCount * coupleStdPx * coupleStdPx);
        prob_.addCamFocalCouplePrior(v0, v1, f0Factory, f1Factory, std::sqrt(info));
        nPrior++;
      }
    }
  }
  double minDt = 0.0, maxDt = 0.0;
  if (coupleRwStdPx > 0.0) {
    for (const auto& [n0, n1] : partner) {
      const auto& next0 = prob_.cameraModel_at(n0);
      if (next0.prevVarIndex < 0) {
        continue;
      }
      const int64_t p0 = next0.prevVarIndex;
      const auto itPrev = partner.find(p0);
      if (itPrev == partner.end() || prob_.cameraModel_at(n1).prevVarIndex != itPrev->second) {
        continue;
      }
      const double dtSec = (next0.averageTimestampUs - prob_.cameraModel_at(p0).averageTimestampUs) * 1e-6;
      XR_CHECK_GT(dtSec, 0.0, "camera intrinsics windows {} -> {}", p0, n0);
      minDt = nWalk == 0 ? dtSec : std::min(minDt, dtSec);
      maxDt = std::max(maxDt, dtSec);
      prob_.addCamFocalCoupleRWFactor(p0, n0, itPrev->second, n1, 1.0 / (coupleRwStdPx * std::sqrt(dtSec)));
      nWalk++;
    }
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Camera focal-length coupling (cameras 0, 1; factory f {:.4f}, {:.4f} px): {} prior factors on the "
        "difference of the deviations from factory (std {} px over the recording, {} key rigs), {} walk factors "
        "on the difference of the changes (std {} px/sqrt(s), dt {:.3f} .. {:.3f} s)",
        f0Factory, f1Factory, nPrior, coupleStdPx, totalCount, nWalk, coupleRwStdPx, minDt, maxDt);
  }
}

// SLAM Dunk parity (2026-12-10, --cam-baseline-prior-std): SLAM Dunk's batch has, per 5 s chunk, a
// prior |t_01| = factory baseline +- 0.5 mm on the stereo translation. Here: per pair of camera
// extrinsics windows of cameras 0 and 1 (the same key rigs), |c1 - c0| = factory +- std, c the camera
// centres in the body frame. Off (no factor) for std <= 0.
void SingleSessionAdapter::addCamBaselinePriors(double stdM) {
  if (stdM <= 0.0) {
    return;
  }
  if (numCameras_ < 2) {
    XR_LOGW("Camera baseline prior: the problem has {} camera(s), no factors added", numCameras_);
    return;
  }
  std::unordered_map<int64_t, int64_t> rigToVar1;
  for (const auto& [rigCam, varIndex] : prob_.rigCamToExtrIndex()) {
    if (rigCam.second == 1) {
      rigToVar1[rigCam.first] = varIndex;
    }
  }
  std::map<int64_t, int64_t> partner; // camera-0 extrinsics variable -> camera-1 variable
  std::map<int64_t, bool> ambiguous;
  for (const auto& [rigCam, varIndex] : prob_.rigCamToExtrIndex()) {
    if (rigCam.second != 0) {
      continue;
    }
    const auto it = rigToVar1.find(rigCam.first);
    if (it == rigToVar1.end()) {
      continue;
    }
    const auto [pit, inserted] = partner.emplace(varIndex, it->second);
    if (!inserted && pit->second != it->second) {
      ambiguous[varIndex] = true;
    }
  }
  for (const auto& [v0, _] : ambiguous) {
    partner.erase(v0);
  }
  const auto factoryCentre = [&](int camIndex) -> Vec3 {
    const int fIdx = matcher_.slamCamIndexToFactoryCalib[camIndex];
    return fData_.factoryCalibration.calib.T_Cam_BodyImu[fIdx].inverse().translation();
  };
  const double length = (factoryCentre(1) - factoryCentre(0)).norm();
  // (1211o) the std is meant per 5 s window: with --cam-calib-window-sec w each factor gets std x sqrt(5 / w), so
  // the factors' total information per unit time does not depend on w (factor 1 at 5)
  const double stdPerWindowM = camCalibWindowSec_ == 5.0 ? stdM : stdM * std::sqrt(5.0 / camCalibWindowSec_);
  for (const auto& [v0, v1] : partner) {
    prob_.addCamBaselinePrior(v0, v1, length, 1.0 / stdPerWindowM);
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Camera baseline prior: {} factors (pairs of extrinsics windows of cameras 0 and 1, {} not aligned), "
        "length {:.6f} m +- {} m{}",
        partner.size(),
        ambiguous.size(),
        length,
        stdM,
        camCalibWindowSec_ == 5.0
            ? std::string()
            : fmt::format(" (camera windows {} s: std per factor {} m)", camCalibWindowSec_, stdPerWindowM));
  }
}

// Camera extrinsics turn-on standard deviations
constexpr double kCamExtrinsicPosTurnonStdM = 4e-4; // translation: 0.4mm
constexpr double kCamExtrinsicRotTurnonStdRad = 0.2 * (M_PI / 180); // rotation: 0.2degs

static Vec2 parsePosRot(const std::string& str, const char* name) {
  const auto comma = str.find(',');
  XR_CHECK(comma != std::string::npos, "{}: 'pos_m,rot_rad' expected ({})", name, str);
  const Vec2 v(std::stod(str.substr(0, comma)), std::stod(str.substr(comma + 1)));
  XR_CHECK(v.minCoeff() > 0.0, "{}: positive values expected ({})", name, str);
  return v;
}

static Vec2 parseTwoNonNeg(const std::string& str, const char* name) {
  const auto comma = str.find(',');
  XR_CHECK(comma != std::string::npos, "{}: 'a,b' expected ({})", name, str);
  const Vec2 v(std::stod(str.substr(0, comma)), std::stod(str.substr(comma + 1)));
  XR_CHECK(v.minCoeff() >= 0.0 && v.maxCoeff() > 0.0, "{}: non-negative values, one > 0, expected ({})", name, str);
  return v;
}

// --cam-focal-fprio-scale-cam / --cam-focal-rw-scale-cam (1211o): "<cam>:<factor>,..." with camera an index or a
// label, factor > 0; the cameras not listed keep factor 1
void SingleSessionAdapter::camFocalScaleInit(const InitSettings& s) {
  const auto camLabel = [&](int k) -> std::string {
    const int fIdx = matcher_.slamCamIndexToFactoryCalib[k];
    return fIdx < int(fData_.factoryCalibration.cameraLabels.size()) ? fData_.factoryCalibration.cameraLabels[fIdx]
                                                                     : std::string();
  };
  const auto parse = [&](const std::string& arg, const char* name) {
    std::vector<double> f(numCameras_, 1.0);
    std::stringstream ss(arg);
    std::string entry;
    while (std::getline(ss, entry, ',')) {
      if (entry.empty()) {
        continue;
      }
      const auto colon = entry.rfind(':');
      XR_CHECK(colon != std::string::npos, "{} {}: entry '{}' is not camera:factor", name, arg, entry);
      const std::string tok = entry.substr(0, colon);
      int cam = -1;
      if (!tok.empty() && std::all_of(tok.begin(), tok.end(), [](unsigned char ch) { return std::isdigit(ch); })) {
        cam = std::stoi(tok) < numCameras_ ? std::stoi(tok) : -1;
      } else {
        for (int k = 0; k < numCameras_; k++) {
          if (camLabel(k) == tok) {
            cam = k;
          }
        }
      }
      XR_CHECK_GE(cam, 0, "{} {}: camera '{}' not in the problem", name, arg, tok);
      const double v = std::stod(entry.substr(colon + 1));
      XR_CHECK(v > 0.0, "{} {}: factor of camera '{}' must be > 0", name, arg, tok);
      f[cam] = v;
    }
    return f;
  };
  camFocalFprioScale_ = parse(s.camFocalFprioScaleCam, "--cam-focal-fprio-scale-cam");
  camFocalRwScale_ = parse(s.camFocalRwScaleCam, "--cam-focal-rw-scale-cam");
  if (verbosity_ != Muted && (!s.camFocalFprioScaleCam.empty() || !s.camFocalRwScaleCam.empty())) {
    std::string desc;
    for (int c = 0; c < numCameras_; c++) {
      desc += fmt::format(
          "{}camera {} ({}): prior x {}, walk x {}", c == 0 ? "" : "; ", c, camLabel(c), camFocalFprioScale_[c],
          camFocalRwScale_[c]);
    }
    XR_LOGI("Focal-length std multipliers (1211o, --cam-focal-fprio-scale-cam / --cam-focal-rw-scale-cam): {}", desc);
  }
}

void SingleSessionAdapter::camIntrDcInit(const InitSettings& s) {
  camIntrDc_.assign(numCameras_, {});
  if (s.camIntrDcRwStd.empty()) {
    return;
  }
  const Vec2 rw = parseTwoNonNeg(s.camIntrDcRwStd, "--cam-intr-dc-rw-std");
  const Vec2 pr = parsePosRot(s.camIntrDcPriorStd, "--cam-intr-dc-prior-std");
  XR_CHECK(pr[0] > 0 && pr[1] > 0, "--cam-intr-dc-prior-std must be > 0");
  bool any = false;
  for (int c = 0; c < numCameras_; c++) {
    const int fIdx = matcher_.slamCamIndexToFactoryCalib[c];
    const std::string& lab = fData_.factoryCalibration.cameraLabels.at(fIdx);
    if (!s.camIntrDcCam.empty() && lab != s.camIntrDcCam) {
      continue;
    }
    any = true;
    const CameraModelParam m = fData_.factoryCalibration.calib.getConvertedCameraModelParam(fIdx);
    const int nProj = m.model.numProjectionParameters(), nDist = m.model.numDistortionParameters();
    XR_CHECK(nProj == 3 && nDist == 12, "--cam-intr-dc-*: FisheyeRadTanThinPrism with one focal expected");
    const double f = m.intrinsicParams()[0];
    const double xe = s.camIntrDcEdgePx / f; // edge radius in the distorted normalized coordinates
    // px at the edge per unit parameter: p0, p1, s0, s2 ~ f xe^2; s1, s3 ~ f xe^4
    const double u2 = f * xe * xe, u4 = f * xe * xe * xe * xe;
    auto& v = camIntrDc_[c];
    if (rw[0] > 0) {
      v.emplace_back(1, rw[0], pr[0]);
      v.emplace_back(2, rw[0], pr[0]);
    }
    if (rw[1] > 0) {
      const int p0 = nProj + 6, s0 = nProj + 8;
      v.emplace_back(p0, rw[1] / u2, pr[1] / u2);
      v.emplace_back(p0 + 1, rw[1] / u2, pr[1] / u2);
      v.emplace_back(s0, rw[1] / u2, pr[1] / u2);
      v.emplace_back(s0 + 1, rw[1] / u4, pr[1] / u4);
      v.emplace_back(s0 + 2, rw[1] / u2, pr[1] / u2);
      v.emplace_back(s0 + 3, rw[1] / u4, pr[1] / u4);
    }
    if (verbosity_ != Muted) {
      XR_LOGI(
          "Decentering group walk: camera {} = {}: cx, cy walk {} px/sqrt(s), total prior {} px; p, s walk {} px at "
          "{} px edge /sqrt(s) (p0, p1, s0, s2: {:.3e}, s1, s3: {:.3e} per sqrt(s)), total prior {} px",
          c, lab, rw[0], pr[0], rw[1], s.camIntrDcEdgePx, rw[1] / u2, rw[1] / u4, pr[1]);
    }
  }
  XR_CHECK(any, "--cam-intr-dc-cam: camera {} not in the problem", s.camIntrDcCam);
}

void SingleSessionAdapter::camThermalGroupsInit(const InitSettings& s) {
  camIntrTempSqrtH_.clear();
  camIntrTempCamOn_.assign(numCameras_, false);
  camExtrTempCamIdx_ = -1;
  constexpr double kHeld = 1e6; // K components not estimated: prior sqrtH (held at 0)
  if (s.camPpTempStd > 0.0 || s.camPsTempStd > 0.0) {
    for (int c = 0; c < numCameras_; c++) {
      const int fIdx = matcher_.slamCamIndexToFactoryCalib[c];
      const std::string& lab = fData_.factoryCalibration.cameraLabels.at(fIdx);
      Vec<8> sq = Vec<8>::Constant(kHeld);
      if (s.camIntrTempCam.empty() || lab == s.camIntrTempCam) {
        camIntrTempCamOn_[c] = true;
        const CameraModelParam m = fData_.factoryCalibration.calib.getConvertedCameraModelParam(fIdx);
        XR_CHECK(
            m.model.numProjectionParameters() == 3 && m.model.numDistortionParameters() == 12,
            "--cam-pp/ps-temp-std: FisheyeRadTanThinPrism with one focal expected");
        const double f = m.intrinsicParams()[0], xe = s.camIntrDcEdgePx / f;
        const double u2 = f * xe * xe, u4 = u2 * xe * xe; // px at the edge per unit p0, p1, s0, s2 / s1, s3
        if (s.camPpTempStd > 0.0) {
          sq[0] = sq[1] = 1.0 / s.camPpTempStd;
        }
        if (s.camPsTempStd > 0.0) {
          sq[2] = sq[3] = sq[4] = sq[6] = u2 / s.camPsTempStd;
          sq[5] = sq[7] = u4 / s.camPsTempStd;
        }
        if (verbosity_ != Muted) {
          XR_LOGI(
              "Thermal intrinsics group: camera {} = {}: K prior std cx, cy {} px/degC, p, s {} px at {} px edge per "
              "degC (0: held)",
              c, lab, s.camPpTempStd, s.camPsTempStd, s.camIntrDcEdgePx);
        }
      }
      camIntrTempSqrtH_.push_back(sq);
    }
    XR_CHECK(
        std::find(camIntrTempCamOn_.begin(), camIntrTempCamOn_.end(), true) != camIntrTempCamOn_.end(),
        "--cam-intr-temp-cam: camera {} not in the problem", s.camIntrTempCam);
  }
  if (!s.camExtrTempStd.empty()) {
    const Vec2 st = parsePosRot(s.camExtrTempStd, "--cam-extr-temp-std");
    for (int c = 0; c < numCameras_; c++) {
      if (fData_.factoryCalibration.cameraLabels.at(matcher_.slamCamIndexToFactoryCalib[c]) == s.camExtrTempCam) {
        camExtrTempCamIdx_ = c;
      }
    }
    XR_CHECK_GE(camExtrTempCamIdx_, 0, "--cam-extr-temp-cam: camera {} not in the problem", s.camExtrTempCam);
    camExtrTempSqrtH_.head<3>().setConstant(1.0 / st[0]);
    camExtrTempSqrtH_.tail<3>().setConstant(1.0 / st[1]);
    if (verbosity_ != Muted) {
      XR_LOGI(
          "Thermal extrinsics group: camera {} = {}: K prior std {} m/degC (translation), {} rad/degC (rotation)",
          camExtrTempCamIdx_, s.camExtrTempCam, st[0], st[1]);
    }
  }
}

void SingleSessionAdapter::camThermalVarsInit() {
  XR_CHECK(!camFocalTempSeries_.samples.empty(), "the thermal calibration groups need --imu-temp-csv");
  if (!camIntrTempSqrtH_.empty() && !prob_.camIntrTempOn()) {
    prob_.camIntrTemp_init(numCameras_, camIntrTempSqrtH_);
  }
  if (camExtrTempCamIdx_ >= 0 && !prob_.camExtrTempOn()) {
    prob_.camExtrTemp_init(camExtrTempCamIdx_, camExtrTempSqrtH_);
  }
}

void SingleSessionAdapter::camExtrFemInit(const InitSettings& s) {
  camExtrFemCam_ = -1;
  camExtrFemPriorScale_ = s.camExtrFemPriorScale;
  camExtrFemRwScale_ = s.camExtrFemRwScale;
  camExtrFemRotOnly_ = s.camExtrFemRotOnly;
  XR_CHECK(!camExtrFemRotOnly_ || !s.camExtrFem.empty(), "--cam-extr-fem-rot-only needs --cam-extr-fem");
  if (!s.camExtrAnchorPriorStd.empty()) {
    camExtrAnchorPriorStd_ = parsePosRot(s.camExtrAnchorPriorStd, "--cam-extr-anchor-prior-std");
  }
  if (!s.camExtrAnchorRwStd.empty()) {
    camExtrAnchorRwStd_ = parsePosRot(s.camExtrAnchorRwStd, "--cam-extr-anchor-rw-std");
  }
  camExtrAnchorCam_ = -1;
  if (!s.camExtrAnchorCam.empty()) {
    for (int c = 0; c < numCameras_; c++) {
      if (fData_.factoryCalibration.cameraLabels.at(matcher_.slamCamIndexToFactoryCalib[c]) == s.camExtrAnchorCam) {
        camExtrAnchorCam_ = c;
      }
    }
    XR_CHECK_GE(camExtrAnchorCam_, 0, "--cam-extr-anchor-cam: camera {} not in the problem", s.camExtrAnchorCam);
  }
  if (s.camExtrFem.empty()) {
    XR_CHECK(
        (s.camExtrAnchorPriorStd.empty() && s.camExtrAnchorRwStd.empty()) || camExtrAnchorCam_ >= 0,
        "--cam-extr-anchor-* need --cam-extr-fem or --cam-extr-anchor-cam");
    if (verbosity_ != Muted && camExtrAnchorCam_ >= 0) {
      XR_LOGI(
          "Camera extrinsics anchor: camera {} = {}: prior {} (total std pos, rot), walk {} per sqrt(s)",
          camExtrAnchorCam_, s.camExtrAnchorCam,
          s.camExtrAnchorPriorStd.empty() ? std::string("unchanged") : s.camExtrAnchorPriorStd,
          s.camExtrAnchorRwStd.empty() ? std::string("unchanged") : s.camExtrAnchorRwStd);
    }
    return;
  }
  XR_CHECK_GT(camExtrFemPriorScale_, 0.0);
  XR_CHECK_GE(camExtrFemRwScale_, 0.0);
  std::ifstream f(s.camExtrFem);
  XR_CHECK(f.good(), "--cam-extr-fem: cannot read {}", s.camExtrFem);
  std::string line, label;
  int got = 0;
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    std::string key;
    ss >> key;
    if (key == "camera") {
      ss >> label;
      got |= 1;
    } else if (key == "cov_prior" || key == "cov_walk_per_s") {
      Mat66& m = key == "cov_prior" ? camExtrFemCovPrior_ : camExtrFemCovWalk_;
      for (int i = 0; i < 36; i++) {
        XR_CHECK(bool(ss >> m(i / 6, i % 6)), "--cam-extr-fem: 36 values expected for {}", key);
      }
      got |= key == "cov_prior" ? 2 : 4;
    }
  }
  XR_CHECK_EQ(got, 7, "--cam-extr-fem: lines camera, cov_prior, cov_walk_per_s expected in {}", s.camExtrFem);
  for (int c = 0; c < numCameras_; c++) {
    if (fData_.factoryCalibration.cameraLabels.at(matcher_.slamCamIndexToFactoryCalib[c]) == label) {
      camExtrFemCam_ = c;
    }
  }
  XR_CHECK_GE(camExtrFemCam_, 0, "--cam-extr-fem: camera {} not in the problem", label);
  if (verbosity_ != Muted) {
    const Vec6 sp = camExtrFemCovPrior_.diagonal().cwiseSqrt() * camExtrFemPriorScale_;
    const Vec6 sw = camExtrFemCovWalk_.diagonal().cwiseSqrt() * camExtrFemRwScale_;
    XR_LOGI(
        "Camera extrinsics FEM link ({}): camera {} = {}: prior (total over the recording) x {}: std translation "
        "{:.3f} {:.3f} {:.3f} mm, rotation {:.3f} {:.3f} {:.3f} mrad; walk x {}: {:.3f} {:.3f} {:.3f} um/sqrt(s), "
        "{:.4f} {:.4f} {:.4f} mrad/sqrt(s); other cameras: prior {} (total std pos, rot), walk {} per sqrt(s)",
        s.camExtrFem, camExtrFemCam_, label, camExtrFemPriorScale_, 1e3 * sp[0], 1e3 * sp[1], 1e3 * sp[2],
        1e3 * sp[3], 1e3 * sp[4], 1e3 * sp[5], camExtrFemRwScale_, 1e6 * sw[0], 1e6 * sw[1], 1e6 * sw[2],
        1e3 * sw[3], 1e3 * sw[4], 1e3 * sw[5],
        s.camExtrAnchorPriorStd.empty() ? std::string("unchanged") : s.camExtrAnchorPriorStd,
        s.camExtrAnchorRwStd.empty() ? std::string("unchanged") : s.camExtrAnchorRwStd);
  }
}

void SingleSessionAdapter::addCamExtrFactoryCalibPriors(double stdDevInflate) {
  auto refCounts = getParamToCountSensorIndex(prob_.rigCamToExtrIndex());
  std::map<int, double> camTotalCount; // per camera (--cam-extr-fem, --cam-extr-anchor-prior-std)
  for (auto& [calibIndex, ref] : refCounts) {
    camTotalCount[ref.second] += ref.first;
  }
  double extrTempRef = 0.0; // --cam-extr-temp-std: count-weighted mean T_lag over that camera's windows
  if (camExtrTempCamIdx_ >= 0) {
    camThermalVarsInit();
    for (auto& [calibIndex, ref] : refCounts) {
      if (ref.second == camExtrTempCamIdx_) {
        extrTempRef += ref.first * camLagTempAt(prob_.T_Cam_BodyImu_at(calibIndex).averageTimestampUs) /
            camTotalCount[ref.second];
      }
    }
  }
  Mat66 femSqrtInfo = Mat66::Zero();
  if (camExtrFemCam_ >= 0 && camExtrFemRotOnly_) { // --cam-extr-fem-rot-only: the rotation block only
    const Eigen::LLT<Mat33> llt(camExtrFemCovPrior_.bottomRightCorner<3, 3>());
    XR_CHECK(llt.info() == Eigen::Success, "--cam-extr-fem: cov_prior rotation block is not positive definite");
    femSqrtInfo.bottomRightCorner<3, 3>() = llt.matrixL().solve(Mat33::Identity()) / camExtrFemPriorScale_;
  } else if (camExtrFemCam_ >= 0) {
    const Eigen::LLT<Mat66> llt(camExtrFemCovPrior_);
    XR_CHECK(llt.info() == Eigen::Success, "--cam-extr-fem: cov_prior is not positive definite");
    femSqrtInfo = llt.matrixL().solve(Mat66::Identity()) / camExtrFemPriorScale_;
  }
  if (camRigRotStd_ > 0.0 && !prob_.camRigRotOn()) {
    prob_.camRigRot_init(camRigRotStd_);
    if (verbosity_ != Muted) {
      const Vec3 th = prob_.camRigRotValue();
      XR_LOGI(
          "Camera rig rotation offset: one global rotation in every camera factory prior centre, prior std {} rad, "
          "start {:.4f} {:.4f} {:.4f} mrad",
          camRigRotStd_, 1e3 * th[0], 1e3 * th[1], 1e3 * th[2]);
    }
  }

  // (1211o) per camera, for the log: windows and the summed information of translation x and rotation x
  std::map<int, std::tuple<int, double, double>> extrStats;
  // (1213a) --fprio-first-window-only: per camera the gathered windows and the prior centre
  std::map<int, FirstWindowGather> fwExtr;
  std::map<int, SE3> fwExtrPrior;
  XR_CHECK(
      !fprioFirstWindowOnly_ ||
          (camExtrFemCam_ < 0 && camExtrTempCamIdx_ < 0 && camRigRotStd_ <= 0.0 && camExtrFprioRotScale_ == 1.0),
      "--fprio-first-window-only with --cam-extr-fem / --cam-extr-temp-std / --cam-rig-rot-std / "
      "--cam-extr-fprio-rot-scale is not supported");
  const auto addStats = [&](int camIndex, double hPos, double hRot) {
    auto& [nWin, sumPos, sumRot] = extrStats[camIndex];
    nWin++;
    sumPos += hPos;
    sumRot += hRot;
  };
  for (auto& [calibIndex, ref] : refCounts) {
    auto [count, camIndex] = ref;

    const int fIdx = matcher_.slamCamIndexToFactoryCalib[camIndex];
    const SE3& factoryT_Cam_BodyImu = fData_.factoryCalibration.calib.T_Cam_BodyImu[fIdx];

    if (int(camIndex) == camExtrFemCam_) {
      // (--cam-extr-fem) the S^T S x count / total of all windows sum to cov_prior^-1 / scale^2
      XR_CHECK(!prob_.camRigRotOn(), "--cam-extr-fem with --cam-rig-rot-std is not supported");
      Mat66 sq = std::sqrt(count / camTotalCount[camIndex]) * femSqrtInfo;
      if (camExtrFemRotOnly_) { // translation: the stock per-window turn-on std with H x count
        const double sp = kCamExtrinsicPosTurnonStdM * stdDevInflate;
        sq.topLeftCorner<3, 3>() = Mat33::Identity() * std::sqrt(count) / sp;
      }
      {
        const Mat66 h = sq.transpose() * sq;
        addStats(int(camIndex), h(0, 0), h(3, 3));
      }
      if (int(camIndex) == camExtrTempCamIdx_) {
        const double dT = camLagTempAt(prob_.T_Cam_BodyImu_at(calibIndex).averageTimestampUs) - extrTempRef;
        prob_.addCamExtrinsicsPriorThermal(calibIndex, factoryT_Cam_BodyImu, sq, dT);
        continue;
      }
      prob_.addCamExtrinsicsPriorFull(calibIndex, factoryT_Cam_BodyImu, sq);
      continue;
    }

    VecX turnOnStdDev(6);
    turnOnStdDev.head(3).setConstant(kCamExtrinsicPosTurnonStdM);
    turnOnStdDev.tail(3).setConstant(kCamExtrinsicRotTurnonStdRad);

    turnOnStdDev *= stdDevInflate;
    if (camExtrFprioRotScale_ != 1.0 && (camExtrFprioCam_ < 0 || camExtrFprioCam_ == int(camIndex))) {
      turnOnStdDev.tail(3) *= camExtrFprioRotScale_;
    }
    if (camExtrIsAnchor(int(camIndex)) && camExtrAnchorPriorStd_[0] > 0.0) {
      // (--cam-extr-anchor-prior-std) the H x count of all windows sum to 1 / std^2
      turnOnStdDev.head(3).setConstant(camExtrAnchorPriorStd_[0] * std::sqrt(camTotalCount[camIndex]));
      turnOnStdDev.tail(3).setConstant(camExtrAnchorPriorStd_[1] * std::sqrt(camTotalCount[camIndex]));
    }
    VecX H = turnOnStdDev.cwiseProduct(turnOnStdDev).cwiseInverse();
    H *= count;
    addStats(int(camIndex), H[0], H[3]);

    if (int(camIndex) == camExtrTempCamIdx_) { // --cam-extr-temp-std
      const double dT = camLagTempAt(prob_.T_Cam_BodyImu_at(calibIndex).averageTimestampUs) - extrTempRef;
      prob_.addCamExtrinsicsPriorThermal(calibIndex, factoryT_Cam_BodyImu, Mat66(H.cwiseSqrt().asDiagonal()), dT);
      continue;
    }
    if (fprioFirstWindowOnly_) { // (1213a) gathered, added below
      firstWindowAdd(fwExtr[int(camIndex)], calibIndex, prob_.T_Cam_BodyImu_at(calibIndex).averageTimestampUs, H);
      fwExtrPrior.insert_or_assign(int(camIndex), factoryT_Cam_BodyImu);
      continue;
    }
    prob_.addCamExtrinsicsPrior(calibIndex, factoryT_Cam_BodyImu, H);
  }
  if (fprioFirstWindowOnly_) {
    for (const auto& [c, g] : fwExtr) {
      prob_.addCamExtrinsicsPrior(g.firstIdx, fwExtrPrior.at(c), Vec6(g.sumH));
      if (verbosity_ != Muted) {
        XR_LOGI(
            "(1213a --fprio-first-window-only) camera {} extrinsics factory prior on the first window only (variable "
            "{}, t {} us), summed over {} windows: translation x {:.6g} m, rotation x {:.6g} rad",
            c, g.firstIdx, g.firstT, g.wins.size(), 1.0 / std::sqrt(g.sumH[0]), 1.0 / std::sqrt(g.sumH[3]));
      }
    }
  }
  if (verbosity_ != Muted) {
    // (1211o) totals over the recording (independent of the window length: the priors are spread by key-rig counts)
    for (const auto& [c, st] : extrStats) {
      const auto& [nWin, sumPos, sumRot] = st;
      XR_LOGI(
          "Camera {} extrinsics factory prior: {} windows, {} key rigs, total over the recording: translation x {:.6g} "
          "m, rotation x {:.6g} rad",
          c, nWin, camTotalCount[c], 1.0 / std::sqrt(sumPos), 1.0 / std::sqrt(sumRot));
    }
  }
}

// Imu extrinsics: we use values from imu's factory calibration (for an IMU chained through a
// camera, the factory T_Imu_Cam)
void SingleSessionAdapter::addImuExtrFactoryCalibPriors(double stdDevInflate) {
  auto refCounts = getParamToCountSensorIndex(prob_.rigImuToExtrIndex());
  std::map<int, FirstWindowGather> fwImuExtr; // (1213a) --fprio-first-window-only
  std::map<int, SE3> fwImuExtrPrior;
  std::map<int, double> totalCount; // per IMU (--imu2-extr-prior-std: a total over the recording)
  for (auto& [calibIndex, ref] : refCounts) {
    totalCount[ref.second] += ref.first;
  }

  for (auto& [calibIndex, ref] : refCounts) {
    auto [count, imuIndex] = ref;

    const int fIdx = matcher_.slamImuIndexToFactoryCalib[imuIndex];
    const SE3& factoryT_Imu_BodyImu = fData_.factoryCalibration.calib.T_Imu_BodyImu[fIdx];
    const auto& noiseParams = fData_.factoryCalibration.imuNoiseModels[fIdx];
    // chained through a camera (--imu-extr-parent-cam): the variable is T_Imu_Cam, centred on
    // T_Imu_BodyImu * T_Cam_BodyImu^-1 at factory, with the same turn-on std
    const int parentCam = prob_.imuExtrParentCam(imuIndex);
    const SE3 factoryT_Imu_Parent = parentCam < 0
        ? factoryT_Imu_BodyImu
        : factoryT_Imu_BodyImu *
            fData_.factoryCalibration.calib
                .T_Cam_BodyImu[matcher_.slamCamIndexToFactoryCalib[parentCam]]
                .inverse();

    VecX turnOnStdDev(6);
    turnOnStdDev.head(3) = noiseParams.imuBodyImuTurnonPosStdM;
    turnOnStdDev.tail(3) = noiseParams.imuBodyImuTurnonRotStdRad;

    turnOnStdDev *= stdDevInflate;
    if (imuIndex > 0 && imu2ExtrPriorStd_[0] > 0.0) {
      // (--imu2-extr-prior-std) the H x count priors of all windows sum to 1 / std^2
      turnOnStdDev.head(3).setConstant(imu2ExtrPriorStd_[0] * std::sqrt(totalCount[imuIndex]));
      turnOnStdDev.tail(3).setConstant(imu2ExtrPriorStd_[1] * std::sqrt(totalCount[imuIndex]));
    }
    VecX H = turnOnStdDev.cwiseProduct(turnOnStdDev).cwiseInverse();
    H *= count;

    if (fprioFirstWindowOnly_) { // (1213a) gathered, added below
      firstWindowAdd(fwImuExtr[imuIndex], calibIndex, prob_.T_Imu_BodyImu_at(calibIndex).averageTimestampUs, H);
      fwImuExtrPrior.insert_or_assign(imuIndex, factoryT_Imu_Parent);
      continue;
    }
    prob_.addImuExtrinsicsPrior(calibIndex, factoryT_Imu_Parent, H);
  }
  for (const auto& [i, g] : fwImuExtr) {
    prob_.addImuExtrinsicsPrior(g.firstIdx, fwImuExtrPrior.at(i), Vec6(g.sumH));
    if (verbosity_ != Muted) {
      XR_LOGI(
          "(1213a --fprio-first-window-only) IMU {} extrinsics factory prior on the first window only (variable {}, "
          "t {} us), summed over {} windows",
          i, g.firstIdx, g.firstT, g.wins.size());
    }
  }
}

// Imu intrinsics: we use values from imu's factory calibration
void SingleSessionAdapter::addImuFactoryCalibPriors(double stdDevInflate) {
  auto refCounts = getParamToCountSensorIndex(prob_.rigImuToCalibIndex());
  std::map<int, FirstWindowGather> fwImu; // (1213a) --fprio-first-window-only
  std::map<int, const std::decay_t<decltype(fData_.factoryCalibration.calib.imuModelParameters[0])>*> fwImuPrior;
  std::map<int, double> totalCount; // per IMU, for priors meant over the whole recording
  for (auto& [calibIndex, ref] : refCounts) {
    totalCount[ref.second] += ref.first;
  }

  for (auto& [calibIndex, ref] : refCounts) {
    auto [count, imuIndex] = ref;

    const ImuCalibParam& calib = prob_.imuCalib_at(calibIndex).var.value;
    const int fIdx = matcher_.slamImuIndexToFactoryCalib[imuIndex];
    const auto& factoryModelParams = fData_.factoryCalibration.calib.imuModelParameters[fIdx];
    const auto& noiseParams = fData_.factoryCalibration.imuNoiseModels[fIdx];

    VecX turnOnStdDev = imuCalibTurnonStdDev(noiseParams, *calib.jacInd);

    turnOnStdDev *= stdDevInflate;
    if (gImuExtGSensPriorStd > 0 && calib.jacInd->gyroGSensitivityIdx() >= 0) {
      // the H x count priors of all windows sum to 1 / gImuExtGSensPriorStd^2
      turnOnStdDev.segment<9>(calib.jacInd->gyroGSensitivityIdx())
          .setConstant(gImuExtGSensPriorStd * std::sqrt(totalCount[imuIndex]));
    }
    // (build_parity) accelerometer scale / non-orthogonality: the H x count priors of all windows sum to 1 / std^2
    if (gImuAccelScalePriorStd > 0 && calib.jacInd->accelScaleIdx() >= 0) {
      turnOnStdDev.segment<3>(calib.jacInd->accelScaleIdx())
          .setConstant(gImuAccelScalePriorStd * std::sqrt(totalCount[imuIndex]));
    }
    if (gImuAccelNonorthPriorStd > 0 && calib.jacInd->accelNonorthIdx() >= 0) {
      turnOnStdDev.segment<3>(calib.jacInd->accelNonorthIdx())
          .setConstant(gImuAccelNonorthPriorStd * std::sqrt(totalCount[imuIndex]));
    }
    // (--imu2-accel-cal-prior-std, IMUs after the body IMU) accelerometer scale and non-orthogonality
    if (imuIndex > 0 && imu2AccelCalPriorStd_ > 0) {
      const double sd = imu2AccelCalPriorStd_ * std::sqrt(totalCount[imuIndex]);
      if (calib.jacInd->accelScaleIdx() >= 0) {
        turnOnStdDev.segment<3>(calib.jacInd->accelScaleIdx()).setConstant(sd);
      }
      if (calib.jacInd->accelNonorthIdx() >= 0) {
        turnOnStdDev.segment<3>(calib.jacInd->accelNonorthIdx()).setConstant(sd);
      }
    }
    VecX H = turnOnStdDev.cwiseProduct(turnOnStdDev).cwiseInverse();
    H *= count;

    if (fprioFirstWindowOnly_) { // (1213a) gathered, added below
      firstWindowAdd(fwImu[imuIndex], calibIndex, prob_.imuCalib_at(int(calibIndex)).averageTimestampUs, H);
      fwImuPrior[imuIndex] = &factoryModelParams;
      continue;
    }
    prob_.addImuPrior(calibIndex, factoryModelParams, H);
  }
  for (const auto& [i, g] : fwImu) {
    prob_.addImuPrior(g.firstIdx, *fwImuPrior.at(i), g.sumH);
    if (verbosity_ != Muted) {
      XR_LOGI(
          "(1213a --fprio-first-window-only) IMU {} calibration factory prior on the first window only (variable {}, "
          "t {} us), summed over {} windows: std {}",
          i, g.firstIdx, g.firstT, g.wins.size(), VecX(g.sumH.cwiseSqrt().cwiseInverse()));
    }
  }
}

// --imu2-accel-bias-tie-std (2026-12-10, two-IMU ladder, default off): for every pair of calibration variables of an
// IMU after the body IMU and of the body IMU that share a rig, a prior on b_a(imu) - R_imu_body b_a(body), with
// R_imu_body the factory extrinsics' rotation. (1211k) The std is meant per 5 s window: with --imu-calib-window-sec w
// each tie gets std x sqrt(5 / w), so the ties' total information per unit time does not depend on w (factor 1 at 5)
void SingleSessionAdapter::addImu2AccelBiasTies(double stdMSec2Per5s) {
  const double stdMSec2 = imuCalibWindowSec_ == 5.0 ? stdMSec2Per5s : stdMSec2Per5s * std::sqrt(5.0 / imuCalibWindowSec_);
  std::set<std::tuple<int64_t, int64_t, int>> pairs;
  for (const auto& [rigSensor, calibIndex] : prob_.rigImuToCalibIndex()) {
    const auto [rigIndex, imuIndex] = rigSensor;
    if (imuIndex == 0) {
      continue;
    }
    const auto it = prob_.rigImuToCalibIndex().find({rigIndex, 0});
    if (it != prob_.rigImuToCalibIndex().end()) {
      pairs.insert({calibIndex, it->second, imuIndex});
    }
  }
  for (const auto& [calibImu, calibBody, imuIndex] : pairs) {
    const int fIdx = matcher_.slamImuIndexToFactoryCalib[imuIndex];
    const Mat33 R = fData_.factoryCalibration.calib.T_Imu_BodyImu[fIdx].so3().matrix();
    prob_.addImuAccelBiasTie(calibImu, calibBody, R, stdMSec2);
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Accelerometer bias ties (--imu2-accel-bias-tie-std {} m/s^2): {} factors{}", stdMSec2Per5s, pairs.size(),
        imuCalibWindowSec_ == 5.0 ? std::string()
                                  : fmt::format(" (IMU windows {} s: std per tie {})", imuCalibWindowSec_, stdMSec2));
  }
}

} // namespace visual_inertial_ba
