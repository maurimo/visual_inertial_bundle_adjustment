/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Control points (--control-points, docs/control_points.md): landmarks of
// session_observations.csv with a surveyed world position. Each listed landmark
//  - keeps all its observations at the used key rigs (no triangulation inlier test, no minimum
//    track length, no sky test, no row drop), with the usual robust loss of the visual factors;
//  - starts at the position triangulated from them on the start trajectory (2 inliers are
//    enough), or at the surveyed position if that fails (a missing coordinate from the camera of
//    the middle observation);
//  - stays in world coordinates whatever --point-param says, and gets a quadratic prior
//    (p - x) / sigma on each surveyed axis (SingleSessionProblem::addControlPointPrior).

#include <viba/common/Settings.h>
#include <viba/single_session/SingleSessionAdapter.h>
#include <viba/single_session/Triangulation.h>

#include <fmt/format.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>

#define DEFAULT_LOG_CHANNEL "ViBa::ControlPoints"
#include <logging/Log.h>

namespace visual_inertial_ba {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

std::string trimmed(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) {
    a++;
  }
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
    b--;
  }
  return s.substr(a, b - a);
}

// a number, or nan for "nan" (any case) and an empty field
double parseValue(const std::string& field, const std::string& where) {
  const std::string t = trimmed(field);
  if (t.empty()) {
    return kNan;
  }
  char* end = nullptr;
  const double v = std::strtod(t.c_str(), &end);
  XR_CHECK(end != nullptr && *end == '\0', "--control-points: '{}' is not a number ({})", t, where);
  return v;
}

std::string csvField(const std::string& s) {
  if (s.find_first_of(",\"\n") == std::string::npos) {
    return s;
  }
  std::string q = "\"";
  for (const char c : s) {
    q += c;
    if (c == '"') {
      q += '"';
    }
  }
  return q + "\"";
}

} // namespace

void SingleSessionAdapter::controlPointsRead(const InitSettings& s) {
  controlPoints_.clear();
  controlPointById_.clear();
  isControlPointVar_.clear();
  if (s.controlPointsCsv.empty()) {
    return;
  }
  XR_CHECK(
      std::isfinite(s.controlPointsSigmaInfl) && s.controlPointsSigmaInfl > 0.0,
      "--control-points-sigma-infl must be > 0 ({})",
      s.controlPointsSigmaInfl);
  std::ifstream in(s.controlPointsCsv);
  XR_CHECK(in.good(), "--control-points: cannot read {}", s.controlPointsCsv);
  std::string line;
  std::getline(in, line);
  const std::string kHeader = "point_id,name,x,y,z,sigma_x,sigma_y,sigma_z";
  XR_CHECK(
      trimmed(line) == kHeader,
      "--control-points: {} has the header '{}', expected '{}'",
      s.controlPointsCsv,
      trimmed(line),
      kHeader);
  int lineNo = 1;
  int64_t nSkippedAxes = 0;
  while (std::getline(in, line)) {
    lineNo++;
    if (trimmed(line).empty()) {
      continue;
    }
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
      f.push_back(item);
    }
    const std::string where = fmt::format("{} line {}", s.controlPointsCsv, lineNo);
    XR_CHECK_EQ(f.size(), size_t(8), "--control-points: 8 fields expected ({})", where);
    ControlPoint cp;
    {
      const std::string t = trimmed(f[0]);
      char* end = nullptr;
      cp.pointId = std::strtoll(t.c_str(), &end, 10);
      XR_CHECK(!t.empty() && *end == '\0', "--control-points: bad point_id '{}' ({})", t, where);
    }
    cp.name = trimmed(f[1]);
    for (int k = 0; k < 3; k++) {
      cp.xyz[k] = parseValue(f[2 + k], where);
      cp.sigma[k] = parseValue(f[5 + k], where) * s.controlPointsSigmaInfl;
      const bool hasValue = std::isfinite(cp.xyz[k]);
      if (hasValue && !ControlPointPrior::axisActive(cp.xyz[k], cp.sigma[k])) {
        // a value without a usable sigma: that axis has no prior
        XR_LOGW(
            "Control point {} ({}): axis {} has the value {} but sigma {}: no prior on it",
            cp.pointId,
            cp.name,
            "xyz"[k],
            cp.xyz[k],
            cp.sigma[k]);
        nSkippedAxes++;
      }
      if (!ControlPointPrior::axisActive(cp.xyz[k], cp.sigma[k])) {
        cp.xyz[k] = cp.sigma[k] = kNan;
      }
    }
    XR_CHECK(
        controlPointById_.emplace(cp.pointId, controlPoints_.size()).second,
        "--control-points: point id {} listed twice ({})",
        cp.pointId,
        where);
    controlPoints_.push_back(cp);
  }
  XR_CHECK(!controlPoints_.empty(), "--control-points: no row in {}", s.controlPointsCsv);
  int64_t nNoAxis = 0, nHeight = 0;
  for (const auto& cp : controlPoints_) {
    nNoAxis += !cp.xyz.array().isFinite().any();
    nHeight += std::isfinite(cp.xyz.z());
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Control points: {} listed in {} ({} with a height, {} without any usable axis, {} axes "
        "without a usable sigma), sigmas multiplied by {}",
        controlPoints_.size(),
        s.controlPointsCsv,
        nHeight,
        nNoAxis,
        nSkippedAxes,
        s.controlPointsSigmaInfl);
  }
}

void SingleSessionAdapter::controlPointInit(
    ControlPoint& cp,
    const std::vector<int64_t>& obsIndices,
    int seed) {
  if (obsIndices.empty()) {
    return; // (stops the run in controlPointsCheckAndLog)
  }
  Vec3 start = Vec3::Zero();
  auto tri = triangulatePoint(
      obsIndices, seed, triangulation::kMinNumInliersInTriangulation); // (2 rays are enough)
  if (tri) {
    start = tri->point;
    cp.fromSurvey = false;
  } else {
    // the surveyed position; a missing coordinate from the camera of the middle observation in time
    std::vector<std::pair<int64_t, int64_t>> timeObs;
    for (const auto obsIndex : obsIndices) {
      timeObs.emplace_back(fData_.trackingObservations[obsIndex].captureTimestampUs, obsIndex);
    }
    std::sort(timeObs.begin(), timeObs.end());
    const auto& mid = fData_.trackingObservations[timeObs[timeObs.size() / 2].second];
    const int64_t rigIndex = findOrDie(matcher_.timestampToRigIndex, mid.captureTimestampUs);
    const Vec3 camCenter = (prob_.T_Cam_BodyImu(rigIndex, mid.cameraIndex).var.value *
                            prob_.inertialPose(rigIndex).T_bodyImu_world.value)
                               .inverse()
                               .translation();
    for (int k = 0; k < 3; k++) {
      start[k] = std::isfinite(cp.xyz[k]) ? cp.xyz[k] : camCenter[k];
    }
    cp.fromSurvey = true;
    XR_LOGW(
        "Control point {} ({}): triangulation from its {} observations failed on the start "
        "trajectory; it starts at the surveyed position{}",
        cp.pointId,
        cp.name,
        obsIndices.size(),
        cp.xyz.array().isFinite().all() ? "" : " (missing coordinates from the camera of its middle observation)");
  }
  cp.varIndex = prob_.pointTrack_addNew(start);
  XR_CHECK_EQ(cp.varIndex, int64_t(pointTrackObservations_.size()));
  pointTrackObservations_.push_back(obsIndices);
}

void SingleSessionAdapter::controlPointsCheckAndLog() {
  if (controlPoints_.empty()) {
    return;
  }
  std::string missing;
  int64_t nMissing = 0;
  for (const auto& cp : controlPoints_) {
    if (cp.varIndex >= 0) {
      continue;
    }
    nMissing++;
    int64_t nInput = 0;
    for (const auto& o : fData_.trackingObservations) {
      nInput += o.pointId == cp.pointId;
    }
    const bool atKeyRigs = matcher_.pointIdToPointIndex.count(cp.pointId) > 0;
    missing += fmt::format(
        "\n  point_id {} ({}): {}",
        cp.pointId,
        cp.name,
        nInput == 0 ? std::string("no observation in session_observations.csv")
            : atKeyRigs
            ? fmt::format("{} observations in the input, none at a key rig of the optimized range", nInput)
            : fmt::format("{} observations in the input, none at a key rig", nInput));
  }
  XR_CHECK_EQ(
      nMissing,
      0,
      "--control-points: {} listed landmark(s) without an observation at the used key rigs; "
      "every listed landmark needs one:{}",
      nMissing,
      missing);

  isControlPointVar_.assign(prob_.numPointTrackVariables(), false);
  int64_t nObs = 0, nFromSurvey = 0;
  size_t minObs = std::numeric_limits<size_t>::max(), maxObs = 0;
  double sumH2 = 0.0, maxH = 0.0, sumV2 = 0.0, maxV = 0.0;
  int64_t nH = 0, nV = 0;
  std::string fromSurvey;
  for (const auto& cp : controlPoints_) {
    isControlPointVar_[cp.varIndex] = true;
    const size_t n = pointTrackObservations_[cp.varIndex].size();
    nObs += n;
    minObs = std::min(minObs, n);
    maxObs = std::max(maxObs, n);
    if (cp.fromSurvey) {
      nFromSurvey++;
      fromSurvey += fmt::format("{}{}", fromSurvey.empty() ? "" : ", ", cp.pointId);
      continue;
    }
    const Vec3 d = prob_.pointTrack(cp.varIndex).value - cp.xyz;
    if (std::isfinite(d.x()) && std::isfinite(d.y())) {
      const double h = d.head<2>().norm();
      sumH2 += h * h;
      maxH = std::max(maxH, h);
      nH++;
    }
    if (std::isfinite(d.z())) {
      sumV2 += d.z() * d.z();
      maxV = std::max(maxV, std::abs(d.z()));
      nV++;
    }
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Control points: {} of {} listed landmarks found, {} observations at used key rigs ({} to "
        "{} per landmark), all kept (no gate); {} triangulated on the start trajectory, {} started "
        "at the surveyed position{}{}{}",
        controlPoints_.size(),
        controlPoints_.size(),
        nObs,
        minObs,
        maxObs,
        controlPoints_.size() - nFromSurvey,
        nFromSurvey,
        fromSurvey.empty() ? "" : " (",
        fromSurvey,
        fromSurvey.empty() ? "" : ")");
    XR_LOGI(
        "Control points: start (triangulated) minus surveyed position: horizontal rms {:.3f} max "
        "{:.3f} m ({} landmarks), vertical rms {:.3f} max {:.3f} m ({} landmarks)",
        nH > 0 ? std::sqrt(sumH2 / nH) : kNan,
        maxH,
        nH,
        nV > 0 ? std::sqrt(sumV2 / nV) : kNan,
        maxV,
        nV);
  }
}

void SingleSessionAdapter::controlPointsAddPriors() {
  if (controlPoints_.empty()) {
    return;
  }
  for (const auto& cp : controlPoints_) {
    prob_.addControlPointPrior(cp.varIndex, ControlPointPrior::make(cp.xyz, cp.sigma));
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Control points: {} position priors (quadratic, residual (p - x) / sigma per surveyed axis)",
        controlPoints_.size());
  }
}

std::unordered_set<const small_thing::VarBase*> SingleSessionAdapter::controlPointVarsFromSurvey()
    const {
  std::unordered_set<const small_thing::VarBase*> vars;
  for (const auto& cp : controlPoints_) {
    if (cp.fromSurvey) {
      vars.insert(&prob_.pointTrack(cp.varIndex));
    }
  }
  return vars;
}

std::vector<double> SingleSessionAdapter::pointReprojErrorsPx(int64_t ptVarIndex) const {
  std::vector<double> r;
  const Vec3 pw = prob_.pointTrack_world(ptVarIndex);
  for (const auto& obsIndex : pointTrackObservations_[ptVarIndex]) {
    const auto& procObs = fData_.trackingObservations[obsIndex];
    const int64_t rigIndex = findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs);
    const int64_t cameraIndex = procObs.cameraIndex;
    // (rolling-shutter row pose as in the visual factors; the parasitic-light time shift is left out)
    const SE3 T_cam_world = prob_.T_Cam_BodyImu(rigIndex, cameraIndex).var.value *
        prob_.T_bodyImu_world_atImageRow(rigIndex, cameraIndex, procObs.projectionBaseRes[1]);
    Vec2 px;
    Mat23 J;
    if (prob_.cameraModel(rigIndex, cameraIndex).var.value.project(T_cam_world * pw, px, J)) {
      r.push_back((px - procObs.projectionBaseRes.cast<double>()).norm());
    }
  }
  return r;
}

void SingleSessionAdapter::logControlPointsSummary(
    small_thing::Optimizer& opt,
    const std::string& when) const {
  if (controlPoints_.empty()) {
    return;
  }
  double sumH2 = 0.0, maxH = 0.0, sumV2 = 0.0, maxV = 0.0, sumR2 = 0.0;
  int64_t nH = 0, nV = 0, nR = 0, nObs = 0;
  std::unordered_set<const small_thing::VarBase*> vars;
  for (const auto& cp : controlPoints_) {
    vars.insert(&prob_.pointTrack(cp.varIndex));
    const Vec3 d = prob_.pointTrack_world(cp.varIndex) - cp.xyz;
    if (std::isfinite(d.x()) && std::isfinite(d.y())) {
      const double h = d.head<2>().norm();
      sumH2 += h * h;
      maxH = std::max(maxH, h);
      nH++;
    }
    if (std::isfinite(d.z())) {
      sumV2 += d.z() * d.z();
      maxV = std::max(maxV, std::abs(d.z()));
      nV++;
    }
    for (const double e : pointReprojErrorsPx(cp.varIndex)) {
      sumR2 += e * e;
      nR++;
    }
    nObs += pointTrackObservations_[cp.varIndex].size();
  }
  // costs: the priors' store, and the visual factors of their landmarks (point = variable 0)
  double priorCost = 0.0, obsCost = 0.0;
  for (const auto& [tid, store] : opt.factorStores.stores) {
    if (store->role() != small_thing::FactorStoreBase::kRoleNormal) {
      continue;
    }
    const std::string name = store->name();
    const bool prior =
        name.find("visual_inertial_ba::SingleSessionProblem::addControlPointPrior(") != std::string::npos;
    const bool visual = name.find("visual_inertial_ba::VisualFactor") != std::string::npos ||
        name.find("visual_inertial_ba::RollingShutterVisualFactor") != std::string::npos;
    if (!prior && !visual) {
      continue;
    }
    for (int64_t i = 0, n = store->numCosts(); i < n; i++) {
      if (prior || vars.count(store->costVar(i, 0)) > 0) {
        const auto c = store->singleCost(i);
        (prior ? priorCost : obsCost) += c.has_value() ? *c : 0.0;
      }
    }
  }
  const double total = opt.computeCost();
  std::cout << fmt::format(
                   "Control points ({}): {} landmarks; prior residual horizontal rms {:.4f} max "
                   "{:.4f} m ({}), vertical rms {:.4f} max {:.4f} m ({}); reprojection rms {:.3f} px "
                   "({} of {} observations projected); cost: priors {:.4e} ({:.4f} % of the total), "
                   "their observations {:.4e} ({:.4f} %), total {:.6e}",
                   when,
                   controlPoints_.size(),
                   nH > 0 ? std::sqrt(sumH2 / nH) : kNan,
                   maxH,
                   nH,
                   nV > 0 ? std::sqrt(sumV2 / nV) : kNan,
                   maxV,
                   nV,
                   nR > 0 ? std::sqrt(sumR2 / nR) : kNan,
                   nR,
                   nObs,
                   priorCost,
                   total > 0.0 ? 100.0 * priorCost / total : kNan,
                   obsCost,
                   total > 0.0 ? 100.0 * obsCost / total : kNan,
                   total)
            << std::endl;
}

std::vector<std::pair<int64_t, Vec3>> SingleSessionAdapter::controlPointsInAnchorRigs() const {
  std::vector<std::pair<int64_t, Vec3>> inRigs;
  for (const auto& cp : controlPoints_) {
    std::vector<std::pair<int64_t, int64_t>> timeRig;
    for (const auto& obsIndex : pointTrackObservations_[cp.varIndex]) {
      const auto& procObs = fData_.trackingObservations[obsIndex];
      timeRig.emplace_back(
          procObs.captureTimestampUs,
          findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs));
    }
    std::sort(timeRig.begin(), timeRig.end());
    const int64_t rig = timeRig[timeRig.size() / 2].second;
    inRigs.emplace_back(
        rig, prob_.inertialPose(rig).T_bodyImu_world.value * prob_.pointTrack_world(cp.varIndex));
  }
  return inRigs;
}

void SingleSessionAdapter::controlPointsFromAnchorRigs(
    const std::vector<std::pair<int64_t, Vec3>>& inRigs) {
  if (controlPoints_.empty()) {
    return;
  }
  XR_CHECK_EQ(inRigs.size(), controlPoints_.size());
  double maxMove = 0.0;
  for (size_t i = 0; i < controlPoints_.size(); i++) {
    const int64_t var = controlPoints_[i].varIndex;
    XR_CHECK_LT(prob_.pointTrack_host(var).rigIndex, 0);
    const Vec3 p =
        prob_.inertialPose(inRigs[i].first).T_bodyImu_world.value.inverse() * inRigs[i].second;
    maxMove = std::max(maxMove, (p - prob_.pointTrack(var).value).norm());
    prob_.pointTrack(var).value = p;
  }
  std::cout << fmt::format(
                   "Control points: moved with the rig of their middle observation, largest move "
                   "{:.3f} m",
                   maxMove)
            << std::endl;
}

void SingleSessionAdapter::saveControlPointsFit(const std::filesystem::path& path) const {
  if (controlPoints_.empty()) {
    return;
  }
  std::ofstream ofs(path);
  ofs << "point_id,name,x,y,z,dx,dy,dz,n_obs,reproj_rms_px\n";
  for (const auto& cp : controlPoints_) {
    const Vec3 p = prob_.pointTrack_world(cp.varIndex);
    const Vec3 d = p - cp.xyz; // (nan where no survey value)
    const auto errs = pointReprojErrorsPx(cp.varIndex);
    double s2 = 0.0;
    for (const double e : errs) {
      s2 += e * e;
    }
    ofs << fmt::format(
        "{},{},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{},{:.4f}\n",
        cp.pointId,
        csvField(cp.name),
        p.x(),
        p.y(),
        p.z(),
        d.x(),
        d.y(),
        d.z(),
        pointTrackObservations_[cp.varIndex].size(),
        errs.empty() ? kNan : std::sqrt(s2 / errs.size()));
  }
  std::cout << fmt::format("Control points: fit written to {}", path.string()) << std::endl;
}

} // namespace visual_inertial_ba
