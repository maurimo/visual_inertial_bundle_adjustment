/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <viba/common/Enumerate.h>
#include <viba/single_session/SingleSessionAdapter.h>

#define DEFAULT_LOG_CHANNEL "ViBa::VisualFactors"
#include <logging/Log.h>

#include <fmt/format.h>
#include <viba/common/Settings.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <string>
#include <utility>
#include <vector>

namespace visual_inertial_ba {

void SingleSessionAdapter::setPointHosts(const std::string& pointParam, double pointFarDist) {
  XR_CHECK(
      pointParam == "world" || pointParam == "host" || pointParam == "hostinv" ||
          pointParam == "hostmix",
      "Unknown point parameterization '{}'",
      pointParam);
  if (pointParam == "world") {
    return;
  }

  int64_t nInverseDepth = 0, nControl = 0;
  std::vector<std::pair<int64_t, int64_t>> timeRig;
  for (size_t ptVarIndex = 0; ptVarIndex < prob_.numPointTrackVariables(); ptVarIndex++) {
    if (isControlPointVar(ptVarIndex)) {
      nControl++; // (control points: world coordinates, where their prior is)
      continue;
    }
    // host: the rig of the middle observation in time
    timeRig.clear();
    for (const auto& obsIndex : pointTrackObservations_[ptVarIndex]) {
      const auto& procObs = fData_.trackingObservations[obsIndex];
      timeRig.emplace_back(
          procObs.captureTimestampUs,
          findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs));
    }
    std::sort(timeRig.begin(), timeRig.end());
    const int64_t hostRig = timeRig[timeRig.size() / 2].second;

    bool inverseDepth = pointParam == "hostinv";
    if (pointParam == "hostmix") {
      const Vec3 ptHost =
          prob_.inertialPose(hostRig).T_bodyImu_world.value * prob_.pointTrack(ptVarIndex).value;
      inverseDepth = ptHost.norm() > pointFarDist;
    }
    prob_.pointTrack_setHost(ptVarIndex, hostRig, inverseDepth);
    nInverseDepth += inverseDepth;
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Points expressed in a host rig ({}): {} as inverse depth, {} as position",
        pointParam,
        nInverseDepth,
        prob_.numPointTrackVariables() - nInverseDepth - nControl);
    if (nControl > 0) {
      XR_LOGI("Control points: {} landmarks kept in world coordinates", nControl);
    }
  }
}

void SingleSessionAdapter::addVisualFactors(
    double trackingObsLossRadius,
    double trackingObsLossCutoff,
    bool optimizeDetectorBias,
    const std::string& pointParam,
    double pointFarDist) {
  // reset loss radius
  prob_.reprojErrorLoss().setSize(trackingObsLossRadius, trackingObsLossCutoff);
  if (trackingObsLoss_ == "cauchy") {
    prob_.reprojErrorLoss().setCauchy(trackingObsLossScale_);
  }

  if (optimizeDetectorBias) {
    throw std::runtime_error("Detector bias currently unsupported");
    // prob_.detectorBiases_init(numCameras_);
  }

  setPointHosts(pointParam, pointFarDist);

  int64_t nAdded = 0, nRowWeighted = 0, nRowDropped = 0, nRowControl = 0;
  // --visual-kind-*: observations with a value != 1 per option, and per key
  const bool kindOn = visualKindOn();
  int64_t nKind[3] = {0, 0, 0};
  std::map<std::pair<int, int>, int64_t> nKindKey[3];
  // (1214a) --point-cam-offset-std-px: offsets created, observations carrying one, landmarks skipped (control points)
  const bool offOn = pointCamOffsetStdPx_ > 0.0;
  int64_t nOffRows = 0, nOffControl = 0;
  for (size_t ptVarIndex = 0; ptVarIndex < prob_.numPointTrackVariables(); ptVarIndex++) {
    // (1214a) the reference camera: the camera of the earliest observation (tie: lowest index)
    int offRefCam = -1;
    std::map<int, int64_t> offIndex; // camera -> offset variable of this point
    if (offOn && isControlPointVar(ptVarIndex)) {
      nOffControl++;
    } else if (offOn) {
      int64_t tMin = std::numeric_limits<int64_t>::max();
      for (const auto& o : pointTrackObservations_[ptVarIndex]) {
        const auto& po = fData_.trackingObservations[o];
        const int c = int(po.cameraIndex);
        if (po.captureTimestampUs < tMin || (po.captureTimestampUs == tMin && c < offRefCam)) {
          tMin = po.captureTimestampUs;
          offRefCam = c;
        }
      }
    }
    for (const auto& obsIndex : pointTrackObservations_[ptVarIndex]) {
      const auto& procObs = fData_.trackingObservations[obsIndex];
      const int64_t rigIndex = findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs);
      const int64_t cameraIndex = procObs.cameraIndex;
      auto& pointTrackVar = prob_.pointTrack(ptVarIndex);
      Vec2 projBaseRes = procObs.projectionBaseRes.cast<double>();
      Mat22 sqrtH_BaseRes = procObs.sqrtH_BaseRes.cast<double>();
      if (visualRowWeightBelow_ >= 0 && projBaseRes.y() > visualRowWeightBelow_) {
        if (visualRowWeight_ <= 0) {
          if (!isControlPointVar(ptVarIndex)) {
            nRowDropped++;
            continue;
          }
          nRowControl++; // (control points: no observation dropped, weight 1)
        } else {
          sqrtH_BaseRes *= std::sqrt(visualRowWeight_); // (the robust loss acts on the weighted residual)
          nRowWeighted++;
        }
      }
      double kindW = 1.0, kindSigma = 1.0, kindLossScale = 1.0;
      if (kindOn) {
        visualKindValues(obsIndex, ptVarIndex, int(cameraIndex), kindW, kindSigma, kindLossScale);
        const double v[3] = {kindW, kindSigma, kindLossScale};
        for (int q = 0; q < 3; q++) {
          if (v[q] != 1.0) {
            nKind[q]++;
            nKindKey[q][{int(plsKinds_[obsIndex]), int(cameraIndex)}]++;
          }
        }
        if (kindSigma != 1.0) {
          sqrtH_BaseRes /= kindSigma; // (inside the loss)
        }
      }

      if (optimizeDetectorBias) {
        prob_.addVisualFactorWithBias(
            rigIndex,
            cameraIndex,
            pointTrackVar,
            prob_.detectorBias(cameraIndex),
            projBaseRes,
            sqrtH_BaseRes,
            prob_.reprojErrorLoss());
      } else {
        const double* timeShiftSec = nullptr;
        if (plsOn_) {
          const double exposureSec = plsExposureSec(cameraIndex, procObs.captureTimestampUs);
          const auto rsData = prob_.rigToRSData().find(rigIndex);
          if (exposureSec > 0.0 && rsData != prob_.rigToRSData().end() &&
              rsData->second.intervalHalfLengthUs_ >= plsNeededHalfIntervalUs()) {
            double* shift = prob_.addObservationTimeShift();
            const int kind =
                (!plsKinds_.empty() && plsKinds_[obsIndex] == 0) ? 0 : 1; // corner : photometric
            plsObs_.push_back(
                {shift,
                 rigIndex,
                 static_cast<int>(cameraIndex),
                 static_cast<int64_t>(ptVarIndex),
                 projBaseRes,
                 exposureSec,
                 kind});
            timeShiftSec = shift;
          }
        }
        const SoftLossType* loss = &prob_.reprojErrorLoss();
        if (!visualFamily_.empty()) {
          // SLAM Dunk's weighting: family x rho(precision r^2), the family taken out of the whitening
          const auto it = visualFamily_.find(procObs.pointId);
          const double family = it == visualFamily_.end() ? 1.0 : it->second;
          if (family != 1.0) {
            auto& l = visualFamilyLosses_[family];
            if (!l) {
              l = std::make_unique<SoftLossType>(prob_.reprojErrorLoss());
            }
            sqrtH_BaseRes /= std::sqrt(family);
            loss = l.get();
          }
        }
        if (kindW != 1.0 || kindLossScale != 1.0) {
          // --visual-kind-weight / --visual-kind-loss-scale: a copy of the loss per (family, weight,
          // loss scale), set at the end (after the adaptive scale)
          const auto it = visualFamily_.find(procObs.pointId);
          const double family = it == visualFamily_.end() ? 1.0 : it->second;
          auto& l = visualKindLosses_[{family, kindW, kindLossScale}];
          if (!l) {
            l = std::make_unique<SoftLossType>(prob_.reprojErrorLoss());
          }
          loss = l.get();
        }
        Point2DVariable* offVar = nullptr; // (1214a)
        if (offRefCam >= 0 && int(cameraIndex) != offRefCam &&
            (pointCamOffsetCams_.empty() ||
             std::find(pointCamOffsetCams_.begin(), pointCamOffsetCams_.end(), int(cameraIndex)) !=
                 pointCamOffsetCams_.end())) {
          auto it = offIndex.find(int(cameraIndex));
          if (it == offIndex.end()) {
            const int kind = (!plsKinds_.empty() && plsKinds_[obsIndex] == 0) ? 0 : 1; // corner : photometric
            it = offIndex
                     .emplace(
                         int(cameraIndex),
                         prob_.pointCamOffset_addNew(
                             int64_t(ptVarIndex),
                             int(cameraIndex),
                             kind,
                             kind == 0 ? pointCamOffsetStdCornerPx_ : pointCamOffsetStdPx_))
                     .first;
          }
          prob_.pointCamOffsetInfo(it->second).numRows++;
          offVar = &prob_.pointCamOffset(it->second);
          nOffRows++;
        }
        prob_.addVisualFactor(
            rigIndex,
            cameraIndex,
            static_cast<int64_t>(ptVarIndex),
            projBaseRes,
            sqrtH_BaseRes,
            *loss,
            timeShiftSec,
            offVar);
      }
      nAdded++;
    }
  }
  if (verbosity_ != Muted) {
    XR_LOGI("Added (tracking) visual factors: {}", nAdded);
    if (offOn) {
      std::string cams;
      for (int c : pointCamOffsetCams_) {
        cams += fmt::format("{}{}", cams.empty() ? "" : ",", c);
      }
      XR_LOGI(
          "(1214a) point-cam offsets: {} variables (std photometric {} px, corner {} px, cameras {}), {} observations "
          "with an offset, {} control-point landmarks without",
          prob_.numPointCamOffsets(),
          pointCamOffsetStdPx_,
          pointCamOffsetStdCornerPx_,
          cams.empty() ? "all" : cams,
          nOffRows,
          nOffControl);
    }
    if (visualRowWeightBelow_ >= 0) {
      XR_LOGI(
          "Rows below {}: {} observations weighted by {}, {} dropped",
          visualRowWeightBelow_,
          nRowWeighted,
          visualRowWeight_,
          nRowDropped);
      if (nRowControl > 0) {
        XR_LOGI("Rows below {}: {} observations of control points kept", visualRowWeightBelow_, nRowControl);
      }
    }
    const VisualKindSpec* specs[3] = {&visualKindWeight_, &visualKindSigma_, &visualKindLossScale_};
    const char* names[3] = {"--visual-kind-weight", "--visual-kind-sigma", "--visual-kind-loss-scale"};
    for (int q = 0; q < 3; q++) {
      if (specs[q]->text.empty()) {
        continue;
      }
      std::string perKey;
      for (const auto& [kc, n] : nKindKey[q]) {
        perKey += fmt::format(" kind {} cam {}: {} (x{:g});", kc.first, kc.second, n, specs[q]->at(kc.first, kc.second));
      }
      XR_LOGI(
          "{} {}: {} observations with a value != 1 (control points excepted){}{}",
          names[q],
          specs[q]->text,
          nKind[q],
          perKey.empty() ? "" : ":",
          perKey);
    }
  }
  plsUpdate();
  if (trackingObsLoss_ == "cauchy") {
    if (trackingObsLossAdaptive_ && trackingObsLossAdaptiveFromEnd_ && adaptiveEndMedian_ > 0.0) {
      // the median of the previous pass's optimized residuals (main: after the optimization)
      const double med = adaptiveEndMedian_;
      const double scale = std::clamp(
          2.3849 * med / std::sqrt(2.0 * std::log(2.0)), trackingObsLossAdaptiveMin_, trackingObsLossAdaptiveMax_);
      prob_.reprojErrorLoss().setCauchy(scale);
      if (verbosity_ != Muted) {
        XR_LOGI(
            "Reprojection loss: cauchy, adaptive scale {:.3f} (median {} residual {:.3f} at the end of the previous pass)",
            scale,
            adaptiveEndResidualKind() == 1 ? "raw" : "whitened",
            med);
      }
    } else if (trackingObsLossAdaptive_) {
      // SLAM Dunk's rule on the whitened residuals at the start of this pass (current poses, freshly
      // triangulated points, rolling-shutter row pose; the parasitic-light time shift is left out)
      std::vector<double> r;
      for (size_t k = 0; k < prob_.numPointTrackVariables(); k++) {
        const Vec3 pw = prob_.pointTrack_world(int64_t(k));
        for (const auto& obsIndex : pointTrackObservations_[k]) {
          const auto& procObs = fData_.trackingObservations[obsIndex];
          const int64_t rigIndex = findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs);
          const int64_t cameraIndex = procObs.cameraIndex;
          const SE3 T_cam_world = prob_.T_Cam_BodyImu(rigIndex, cameraIndex).var.value *
              prob_.T_bodyImu_world_atImageRow(rigIndex, cameraIndex, procObs.projectionBaseRes[1]);
          Vec2 px;
          Mat23 J;
          if (prob_.cameraModel(rigIndex, cameraIndex).var.value.project(T_cam_world * pw, px, J)) {
            if (!visualFamily_.empty() && visualFamilyScaleWhitened_) {
              // whitened without the family (SLAM Dunk's late scale)
              const auto it = visualFamily_.find(procObs.pointId);
              const double family = it == visualFamily_.end() ? 1.0 : it->second;
              r.push_back((procObs.sqrtH_BaseRes.cast<double>() *
                           (px - procObs.projectionBaseRes.cast<double>()))
                              .norm() /
                          std::sqrt(family));
            } else if (!visualFamily_.empty()) {
              r.push_back((px - procObs.projectionBaseRes.cast<double>()).norm()); // raw (SLAM Dunk)
            } else {
              r.push_back((procObs.sqrtH_BaseRes.cast<double>() *
                           (px - procObs.projectionBaseRes.cast<double>()))
                              .norm());
            }
            if (kindOn && (visualFamily_.empty() || visualFamilyScaleWhitened_)) {
              // --visual-kind-sigma: part of the whitening (not of the raw residual)
              double w = 1.0, sigma = 1.0, ls = 1.0;
              visualKindValues(obsIndex, k, int(cameraIndex), w, sigma, ls);
              if (sigma != 1.0) {
                r.back() /= sigma;
              }
            }
          }
        }
      }
      if (r.size() > 100) {
        std::nth_element(r.begin(), r.begin() + r.size() / 2, r.end());
        const double med = r[r.size() / 2];
        const double scale = std::clamp(
            2.3849 * med / std::sqrt(2.0 * std::log(2.0)),
            trackingObsLossAdaptiveMin_,
            trackingObsLossAdaptiveMax_);
        prob_.reprojErrorLoss().setCauchy(scale);
        if (verbosity_ != Muted) {
          XR_LOGI(
              "Reprojection loss: cauchy, adaptive scale {:.3f} (median {} residual {:.3f} of {} observations)",
              scale,
              visualFamily_.empty() ? "whitened" : (visualFamilyScaleWhitened_ ? "whitened (no family)" : "raw"),
              med,
              r.size());
        }
      }
    } else if (verbosity_ != Muted) {
      XR_LOGI("Reprojection loss: cauchy, scale {:.3f}", trackingObsLossScale_);
    }
  }
  // the family losses: the reprojection loss as now set, times the family
  for (auto& [family, l] : visualFamilyLosses_) {
    *l = prob_.reprojErrorLoss();
    l->weight = family * prob_.reprojErrorLoss().weight;
  }
  if (!visualFamilyLosses_.empty() && verbosity_ != Muted) {
    XR_LOGI("Visual weighting: {} family losses (family outside the loss)", visualFamilyLosses_.size());
  }
  // the kind losses: the reprojection loss as now set (adaptive scale and its clamp included), times
  // family x weight, its scale times the loss-scale value
  for (auto& [key, l] : visualKindLosses_) {
    const auto [family, w, ls] = key;
    const SoftLossType& base = prob_.reprojErrorLoss();
    *l = base;
    l->weight = family * w * base.weight;
    if (ls != 1.0) {
      if (base.cauchy) {
        l->setCauchy(ls * std::sqrt(base.cb));
      } else {
        l->setSize(ls * base.a, ls * std::sqrt(base.k2));
      }
    }
    if (verbosity_ != Muted) {
      XR_LOGI(
          "Visual kind loss: family {:g}, weight {:g}, loss scale x{:g}: {} {:.4f}, weight {:g}",
          family,
          w,
          ls,
          l->cauchy ? "cauchy scale" : "huber radius",
          l->cauchy ? std::sqrt(l->cb) : l->a,
          l->weight);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// --visual-kind-weight / --visual-kind-sigma / --visual-kind-loss-scale

void SingleSessionAdapter::visualKindInit(const InitSettings& s) {
  const std::pair<const std::string*, VisualKindSpec*> specs[3] = {
      {&s.visualKindWeight, &visualKindWeight_},
      {&s.visualKindSigma, &visualKindSigma_},
      {&s.visualKindLossScale, &visualKindLossScale_}};
  const char* names[3] = {"--visual-kind-weight", "--visual-kind-sigma", "--visual-kind-loss-scale"};
  for (int q = 0; q < 3; q++) {
    VisualKindSpec& spec = *specs[q].second;
    spec = VisualKindSpec();
    spec.text = *specs[q].first;
    std::stringstream ss(spec.text);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (item.empty()) {
        continue;
      }
      const size_t colon = item.find(':');
      XR_CHECK(colon != std::string::npos, "{}: 'kind:value' or 'kind@cam:value' expected, not '{}'", names[q], item);
      const std::string key = item.substr(0, colon);
      double v = 0.0;
      int kind = 0, cam = -1;
      try {
        v = std::stod(item.substr(colon + 1));
        const size_t at = key.find('@');
        kind = std::stoi(key.substr(0, at));
        if (at != std::string::npos) {
          cam = std::stoi(key.substr(at + 1));
        }
      } catch (const std::exception&) {
        XR_CHECK(false, "{}: bad item '{}'", names[q], item);
      }
      XR_CHECK(v > 0.0 && std::isfinite(v), "{}: the value must be positive ('{}')", names[q], item);
      if (cam >= 0) {
        spec.byKindCam[{kind, cam}] = v;
      } else {
        spec.byKind[kind] = v;
      }
    }
    if (!spec.text.empty() && plsKinds_.empty()) {
      throw std::runtime_error(fmt::format(
          "{} needs the observation kinds: obs_kinds.csv of --pls-dir was not read (no --pls-dir, --pls-scale 0, "
          "no exposures, or its row count differs from the observations')",
          names[q]));
    }
  }
}

void SingleSessionAdapter::visualKindValues(
    size_t obsIndex,
    size_t ptVarIndex,
    int cam,
    double& w,
    double& sigma,
    double& lossScale) const {
  w = sigma = lossScale = 1.0;
  if (!visualKindOn() || plsKinds_.empty() || obsIndex >= plsKinds_.size() || isControlPointVar(ptVarIndex)) {
    return;
  }
  const int kind = plsKinds_[obsIndex];
  w = visualKindWeight_.at(kind, cam);
  sigma = visualKindSigma_.at(kind, cam);
  lossScale = visualKindLossScale_.at(kind, cam);
}

const SoftLossType* SingleSessionAdapter::visualLossOf(int64_t pointId, double w, double lossScale) const {
  double family = 1.0;
  if (!visualFamily_.empty()) {
    const auto it = visualFamily_.find(pointId);
    family = it == visualFamily_.end() ? 1.0 : it->second;
  }
  if (w != 1.0 || lossScale != 1.0) {
    const auto it = visualKindLosses_.find({family, w, lossScale});
    return it == visualKindLosses_.end() ? nullptr : it->second.get();
  }
  if (family != 1.0) {
    const auto it = visualFamilyLosses_.find(family);
    return it == visualFamilyLosses_.end() ? nullptr : it->second.get();
  }
  return &prob_.reprojErrorLoss();
}

// ---------------------------------------------------------------------------------------------
// Scale knots: the end of a stage

void SingleSessionAdapter::applyScaleKnots() {
  if (prob_.numScaleKnots() == 0) {
    return;
  }
  double lo = prob_.scaleKnot(0), hi = lo;
  for (int64_t i = 1; i < prob_.numScaleKnots(); i++) {
    lo = std::min(lo, prob_.scaleKnot(i));
    hi = std::max(hi, prob_.scaleKnot(i));
  }
  // points in world coordinates move with the rig of their middle observation
  std::vector<int64_t> anchorRig(prob_.numPointTrackVariables(), -1);
  for (size_t ptVarIndex = 0; ptVarIndex < anchorRig.size(); ptVarIndex++) {
    if (prob_.pointTrack_host(ptVarIndex).rigIndex >= 0 ||
        pointTrackObservations_[ptVarIndex].empty()) {
      continue;
    }
    std::vector<std::pair<int64_t, int64_t>> timeRig;
    for (const auto& obsIndex : pointTrackObservations_[ptVarIndex]) {
      const auto& procObs = fData_.trackingObservations[obsIndex];
      timeRig.emplace_back(
          procObs.captureTimestampUs,
          findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs));
    }
    std::sort(timeRig.begin(), timeRig.end());
    anchorRig[ptVarIndex] = timeRig[timeRig.size() / 2].second;
  }
  prob_.scaleKnots_apply(anchorRig);
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Scale knots: {} knots, scale - 1 from {:+.5f} to {:+.5f}; trajectory and points divided "
        "by them",
        prob_.numScaleKnots(),
        lo - 1.0,
        hi - 1.0);
  }
}

void SingleSessionAdapter::applyYawKnots() {
  if (prob_.numYawKnots() == 0) {
    return;
  }
  prob_.yawKnots_apply();
  // what went into the trajectory since the last report (the knots may have been put in after
  // every iteration: the sums of their values; the intervals' lengths for the total turning)
  const auto applied = prob_.yawKnots_takeApplied();
  const auto lengths = prob_.yawKnotIntervalsSec();
  const double kDegPerMin = 60.0 * 180.0 / M_PI;
  double lo = applied[0][0], hi = lo, total = 0.0, maxShift = 0.0;
  std::string rates, shifts;
  for (size_t i = 0; i < applied.size(); i++) {
    lo = std::min(lo, applied[i][0]);
    hi = std::max(hi, applied[i][0]);
    total += applied[i][0] * lengths[i];
    rates += fmt::format(" {:+.4f}", applied[i][0] * kDegPerMin);
    const Vec3 u = 1e3 * applied[i].tail<3>();
    maxShift = std::max(maxShift, u.norm());
    shifts += fmt::format(" ({:+.3f} {:+.3f} {:+.3f})", u[0], u[1], u[2]);
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Yaw-drift knots: {} knots, rate from {:+.4f} to {:+.4f} deg/min, {:+.4f} deg over the "
        "recording; put into the trajectory. Rates [deg/min]:{}. Shift velocities up to {:.3f} "
        "mm/s [mm/s]:{}",
        prob_.numYawKnots(),
        lo * kDegPerMin,
        hi * kDegPerMin,
        total * 180.0 / M_PI,
        rates,
        maxShift,
        shifts);
  }
  if (earthRateGps_) {
    // the yaw put into the trajectory since the pass start, Psi(t) = integral of the summed rates
    // from the first rig (largest at a knot time): how far the headings moved away from those of
    // the GPS alignment through the knots, with the Earth rate held fixed
    yawKnotsPassSum_.resize(applied.size(), 0.0);
    double psi = 0.0, maxPsi = 0.0;
    for (size_t i = 0; i < applied.size(); i++) {
      yawKnotsPassSum_[i] += applied[i][0];
      psi += yawKnotsPassSum_[i] * lengths[i];
      maxPsi = std::max(maxPsi, std::abs(psi));
    }
    if (verbosity_ != Muted) {
      XR_LOGI(
          "Yaw-drift knots with the Earth rate from GPS: largest |yaw| put into the trajectory "
          "since the pass start {:.4f} deg (at the end {:+.4f} deg)",
          maxPsi * 180.0 / M_PI,
          psi * 180.0 / M_PI);
    }
  }
}

std::vector<std::pair<int64_t, int64_t>> SingleSessionAdapter::trackSpansUs() const {
  std::vector<std::pair<int64_t, int64_t>> out;
  for (const auto& observations : pointTrackObservations_) {
    int64_t firstUs = std::numeric_limits<int64_t>::max(), lastUs = 0;
    for (const auto& obsIndex : observations) {
      const int64_t t = fData_.trackingObservations[obsIndex].captureTimestampUs;
      firstUs = std::min(firstUs, t);
      lastUs = std::max(lastUs, t);
    }
    if (!observations.empty()) {
      out.emplace_back(firstUs, lastUs);
    }
  }
  return out;
}

std::vector<int64_t> SingleSessionAdapter::pointTrackInputIds() const {
  std::vector<int64_t> out;
  out.reserve(pointTrackObservations_.size());
  for (const auto& observations : pointTrackObservations_) {
    int64_t id = -1;
    for (size_t i = 0; i < observations.size(); i++) {
      const int64_t obsId = fData_.trackingObservations[observations[i]].pointId;
      if (i == 0) {
        id = obsId;
      } else if (obsId != id) {
        id = -1; // (not expected: a track is built from the observations of one point_id)
        break;
      }
    }
    out.push_back(id);
  }
  return out;
}

std::vector<SingleSessionAdapter::VisualObservation> SingleSessionAdapter::visualObservations() const {
  // (the loop of addVisualFactors without adding anything)
  std::vector<VisualObservation> out;
  for (size_t ptVarIndex = 0; ptVarIndex < pointTrackObservations_.size(); ptVarIndex++) {
    for (const auto& obsIndex : pointTrackObservations_[ptVarIndex]) {
      const auto& procObs = fData_.trackingObservations[obsIndex];
      VisualObservation o;
      o.track = static_cast<int64_t>(ptVarIndex);
      o.rig = findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs);
      o.camera = static_cast<int>(procObs.cameraIndex);
      o.pixel = procObs.projectionBaseRes.cast<double>();
      o.sqrtH = procObs.sqrtH_BaseRes.cast<double>();
      if (visualRowWeightBelow_ >= 0 && o.pixel.y() > visualRowWeightBelow_) {
        if (visualRowWeight_ <= 0) {
          if (!isControlPointVar(ptVarIndex)) {
            continue;
          }
        } else {
          o.sqrtH *= std::sqrt(visualRowWeight_);
        }
      }
      double w = 1.0, sigma = 1.0, lossScale = 1.0;
      visualKindValues(obsIndex, ptVarIndex, o.camera, w, sigma, lossScale);
      if (sigma != 1.0) {
        o.sqrtH /= sigma;
      }
      o.kind = plsKinds_.empty() || obsIndex >= plsKinds_.size() ? -1 : int(plsKinds_[obsIndex]);
      o.loss = visualLossOf(procObs.pointId, w, lossScale);
      out.push_back(o);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Parasitic light row time (InitSettings::plsScale)

namespace {
// `t_ns, exposure_s[, ...]` lines -> (us, s), sorted by time
std::vector<std::pair<int64_t, double>> readExposures(const std::filesystem::path& path) {
  std::vector<std::pair<int64_t, double>> out;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const size_t comma = line.find(',');
    if (comma == std::string::npos) {
      continue;
    }
    try {
      const double tNs = std::stod(line.substr(0, comma));
      const double exposureSec = std::stod(line.substr(comma + 1));
      out.emplace_back(std::llround(tNs * 1e-3), exposureSec);
    } catch (const std::exception&) {
      continue; // a header
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

// Smear: the factor on the centroid time of a feature whose ghost is smeared over s = u w / l
// correlation lengths, g = eps w / te the weight of the ghost against the true image. A matcher
// puts a feature with the autocorrelation exp(-x^2 / 2 l^2) at delta = x u w with
//   x = (g / s^2) (1 - exp(-s^2 (1 - 2 x) / 2)),
// the centroid g / (2 (1 + g)) for s -> 0 and g / s^2 for s >> 1 (Newton from the centroid).
double smearAttenuation(double s, double g) {
  if (!(s > 1e-3) || !(g > 0.0)) {
    return 1.0;
  }
  const double x0 = g / (2.0 * (1.0 + g));
  const double s2 = s * s;
  double x = x0;
  for (int i = 0; i < 5; i++) {
    const double e = std::exp(-0.5 * s2 * (1.0 - 2.0 * x));
    x -= (x - (g / s2) * (1.0 - e)) / (1.0 + g * e);
  }
  return std::min(1.0, std::max(0.0, x / x0));
}
} // namespace

void SingleSessionAdapter::plsInit(const InitSettings& s) {
  plsOn_ = false;
  if (s.plsScale == 0.0 || s.plsDir.empty()) {
    return;
  }
  const std::filesystem::path dir(s.plsDir);
  plsExposure_.clear();
  for (int c = 0; c < numCameras_; c++) {
    plsExposure_.push_back(readExposures(dir / fmt::format("expo_cam{}.csv", c)));
    if (plsExposure_.back().empty()) {
      if (verbosity_ != Muted) {
        XR_LOGI(
            "Parasitic light row time: off (no exposures in {})",
            (dir / fmt::format("expo_cam{}.csv", c)).string());
      }
      plsExposure_.clear();
      return;
    }
  }
  plsOn_ = true;
  plsScale_ = s.plsScale;
  plsEps_ = s.plsEps;
  plsT0Sec_ = s.plsT0Ms * 1e-3;
  plsRowSec_ = s.plsRowUs * 1e-6;
  plsSmearPx_[0] = s.plsSmearCornerPx;
  plsSmearPx_[1] = s.plsSmearPx;

  // kinds of the observations: one line per observation, `frame, id, camera, kind`
  // (a raw observation log brings its own)
  const bool kindsFromLog = !fData_.trackingObservationKinds.empty();
  plsKinds_.clear();
  if (kindsFromLog) {
    plsKinds_ = fData_.trackingObservationKinds;
  } else {
    std::ifstream in(dir / "obs_kinds.csv");
    std::string line;
    while (std::getline(in, line)) {
      const size_t comma = line.rfind(',');
      if (comma == std::string::npos || line.empty() || !std::isdigit(line[0])) {
        continue;
      }
      plsKinds_.push_back(static_cast<int8_t>(std::atoi(line.c_str() + comma + 1)));
    }
    if (plsKinds_.size() != fData_.trackingObservations.size()) {
      plsKinds_.clear();
    }
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Parasitic light row time: scale {}, eps 1/{:.1f}, t0 {} ms, row {} us, correlation "
        "lengths {} px (photometric) and {} px (corner tracks); kinds of the observations: {}",
        plsScale_,
        1.0 / plsEps_,
        s.plsT0Ms,
        s.plsRowUs,
        plsSmearPx_[1],
        plsSmearPx_[0],
        plsKinds_.empty() ? "unknown (all taken as photometric)"
            : kindsFromLog  ? "from the raw observation log"
                            : "from obs_kinds.csv");
  }
}

double SingleSessionAdapter::plsTimeSpanSec() const {
  // the motion of the body is needed up to the largest time of the model, (t0 + rows * row) / 2
  // (+ exposure / 2 where the ghost dominates), from the frame; the rolling-shutter data cover
  // half of this span on each side, plus their own slack
  return plsOn_ ? 2.0 * (plsT0Sec_ + 480.0 * plsRowSec_) * std::max(1.0, std::abs(plsScale_))
                : 0.0;
}

// what the model needs of the motion after the frame: its largest time, (t0 + rows * row) / 2, and
// the millisecond over which the image speed is taken
int64_t SingleSessionAdapter::plsNeededHalfIntervalUs() const {
  return std::llround(
      1e6 * (0.5 * (plsT0Sec_ + 480.0 * plsRowSec_) * std::max(1.0, std::abs(plsScale_)) + 1.5e-3));
}

// exposure of the image of a camera nearest in time, within 2 ms (-1: unknown)
double SingleSessionAdapter::plsExposureSec(int cameraIndex, int64_t timestampUs) const {
  if (cameraIndex < 0 || cameraIndex >= static_cast<int>(plsExposure_.size())) {
    return -1.0;
  }
  const auto& v = plsExposure_[cameraIndex];
  auto it = std::lower_bound(v.begin(), v.end(), std::make_pair(timestampUs, -1.0));
  double best = -1.0;
  int64_t bestDt = 2000;
  for (int k = 0; k < 2; k++) {
    if (k == 1) {
      if (it == v.begin()) {
        break;
      }
      --it;
    }
    if (it != v.end() && std::llabs(it->first - timestampUs) <= bestDt) {
      bestDt = std::llabs(it->first - timestampUs);
      best = it->second;
    }
  }
  return best;
}

void SingleSessionAdapter::plsUpdate() {
  if (plsObs_.empty()) {
    return;
  }
  constexpr double kDeltaSec = 1e-3; // the image speed is taken over the first millisecond
  double sumTime = 0.0, sumShiftPx = 0.0, maxShiftPx = 0.0, sumAtt = 0.0;
  for (const auto& o : plsObs_) {
    const auto& rig = prob_.inertialPose(o.rigIndex);
    const SE3& T_bodyImu_world = rig.T_bodyImu_world.value;
    const auto& cam = prob_.cameraModel(o.rigIndex, o.cameraIndex).var.value;
    const SE3& T_Cam_BodyImu = prob_.T_Cam_BodyImu(o.rigIndex, o.cameraIndex).var.value;

    // w * (point in the body), for any way the point is expressed (VisualFactorRelative.h)
    const Vec3& v = prob_.pointTrack(o.pointIndex).value;
    const PointHost& host = prob_.pointTrack_host(o.pointIndex);
    double w = 1.0;
    Vec3 ptBody;
    if (host.rigIndex < 0) {
      ptBody = T_bodyImu_world * v;
    } else {
      Vec3 m = v;
      if (host.inverseDepth) {
        m = host.R0 * Vec3(v[0], v[1], 1.0);
        w = v[2];
      }
      if (host.rigIndex == o.rigIndex) {
        ptBody = m;
      } else {
        const SE3& T_host_world = prob_.inertialPose(host.rigIndex).T_bodyImu_world.value;
        ptBody = T_bodyImu_world.so3() * (T_host_world.so3().inverse() * (m - w * T_host_world.translation())) +
            w * T_bodyImu_world.translation();
      }
    }

    // image speed [pixels / s]: the point seen from the body one millisecond later
    double speed = 0.0;
    const auto& rsData = findOrDie(prob_.rigToRSData(), o.rigIndex);
    const SE3 T_later_mid = rsData
                                .getEstimate(
                                    kDeltaSec, rig.vel_world.value, T_bodyImu_world.inverse(), false)
                                .T_midImu_imuAtT.inverse();
    const Vec3 q0 = T_Cam_BodyImu.so3() * ptBody + w * T_Cam_BodyImu.translation();
    const Vec3 q1 = T_Cam_BodyImu.so3() * (T_later_mid.so3() * ptBody + w * T_later_mid.translation()) +
        w * T_Cam_BodyImu.translation();
    Vec2 p0, p1;
    if (q0.norm() > 0.0 && q1.norm() > 0.0 && cam.project(q0.normalized(), p0) &&
        cam.project(q1.normalized(), p1)) {
      speed = (p1 - p0).norm() / kDeltaSec;
    }

    // the model's time
    const double te = o.exposureSec;
    const double row = std::min(std::max(o.pixel.y(), 0.0), cam.imageHeight() - 1.0);
    const double wRow = plsT0Sec_ + row * plsRowSec_;
    double time = plsEps_ * wRow * (te + wRow) * 0.5 / (te + plsEps_ * wRow);
    double att = 1.0;
    const double ell = plsSmearPx_[o.kind];
    if (ell > 0.0) {
      att = smearAttenuation(speed * wRow / ell, plsEps_ * wRow / te);
    }
    time *= att;
    *o.shiftSec = plsScale_ * time;

    sumTime += time;
    sumAtt += att;
    sumShiftPx += time * speed;
    maxShiftPx = std::max(maxShiftPx, time * speed);
  }
  if (verbosity_ != Muted && plsUpdates_++ < 2) {
    XR_LOGI(
        "Parasitic light row time: {} observations with an exposure, mean time {:.3f} ms, mean "
        "attenuation by smear {:.3f}, image shift mean {:.3f} px, max {:.2f} px",
        plsObs_.size(),
        1e3 * sumTime / plsObs_.size(),
        sumAtt / plsObs_.size(),
        sumShiftPx / plsObs_.size(),
        maxShiftPx);
  }
}

} // namespace visual_inertial_ba
