/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <viba/common/Settings.h>
#include <viba/single_session/SingleSessionAdapter.h>
#include <viba/single_session/Triangulation.h>

#include <fmt/format.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_set>

#define DEFAULT_LOG_CHANNEL "ViBa::InitPointTracks"
#include <logging/Log.h>

namespace visual_inertial_ba {

// filter observations referencing rigs which will be optimized
void SingleSessionAdapter::filterPointObservations(
    std::vector<int64_t>& filteredObsIndices,
    const std::vector<int64_t>& obsIndices) {
  for (auto obsIndex : obsIndices) {
    const auto& procObs = fData_.trackingObservations[obsIndex];
    const int64_t rigIndex = findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs);
    if (prob_.inertialPose_exists(rigIndex)) {
      filteredObsIndices.push_back(obsIndex);
    }
  }
}

SingleSessionAdapter::SkyMeasure SingleSessionAdapter::skyMeasure(
    const Vec3& pointWorld,
    const std::vector<int64_t>& obsIndices) const {
  const Vec3 up = -prob_.gravityWorld().value.vec.normalized();
  SkyMeasure m{
      .minElevationRad = std::numeric_limits<double>::infinity(),
      .minDist = std::numeric_limits<double>::infinity(),
      .baseline = 0.0,
  };
  Vec3 firstCenter = Vec3::Zero();
  bool first = true;
  for (const auto obsIndex : obsIndices) {
    const auto& procObs = fData_.trackingObservations[obsIndex];
    const int64_t rigIndex = findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs);
    const SE3 T_cam_world = prob_.T_Cam_BodyImu(rigIndex, procObs.cameraIndex).var.value *
        prob_.inertialPose(rigIndex).T_bodyImu_world.value;
    const Vec3 center = T_cam_world.inverse().translation();
    const Vec3 toPoint = pointWorld - center;
    const double dist = toPoint.norm();
    m.minDist = std::min(m.minDist, dist);
    m.minElevationRad =
        std::min(m.minElevationRad, std::asin(std::clamp(toPoint.dot(up) / dist, -1.0, 1.0)));
    if (first) {
      firstCenter = center;
      first = false;
    } else {
      m.baseline = std::max(m.baseline, (center - firstCenter).norm());
    }
  }
  return m;
}

// --point-init-csv (1211o): '#' comments, fields separated by blanks or commas; rows of 12 fields are a causal
// filter's points.txt (id n_rows n_used_in_fit host_line host_cam X Y Z rho iterations cost_huber status: status 0
// and finite X Y Z used), rows of 4 fields are "id X Y Z" (finite X Y Z used)
void SingleSessionAdapter::pointInitRead(const InitSettings& s) {
  pointInitById_.clear();
  pointInitCsv_ = s.pointInitCsv;
  if (s.pointInitCsv.empty()) {
    return;
  }
  std::ifstream f(s.pointInitCsv);
  XR_CHECK(f.good(), "--point-init-csv: cannot read {}", s.pointInitCsv);
  std::string line;
  int64_t nRows = 0, nStatus = 0, nNonFinite = 0, lineNo = 0;
  while (std::getline(f, line)) {
    lineNo++;
    const auto hash = line.find('#');
    if (hash != std::string::npos) {
      line.resize(hash);
    }
    std::replace(line.begin(), line.end(), ',', ' ');
    std::stringstream ss(line);
    std::vector<std::string> tok;
    for (std::string t; ss >> t;) {
      tok.push_back(t);
    }
    if (tok.empty()) {
      continue;
    }
    XR_CHECK(
        tok.size() == 12 || tok.size() == 4,
        "--point-init-csv {} line {}: 12 fields (points.txt) or 4 (id X Y Z) expected, {} found",
        s.pointInitCsv, lineNo, tok.size());
    nRows++;
    const int x0 = tok.size() == 12 ? 5 : 1;
    if (tok.size() == 12 && std::stoi(tok[11]) != 0) {
      nStatus++;
      continue;
    }
    const Vec3 p(std::stod(tok[x0]), std::stod(tok[x0 + 1]), std::stod(tok[x0 + 2]));
    if (!p.array().isFinite().all()) {
      nNonFinite++;
      continue;
    }
    const auto [it, inserted] = pointInitById_.emplace(std::stoll(tok[0]), p);
    XR_CHECK(inserted, "--point-init-csv {}: point id {} given twice", s.pointInitCsv, tok[0]);
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Point start positions (--point-init-csv {}, 1211o): {} rows, {} used, {} with status != 0, {} not finite",
        s.pointInitCsv, nRows, pointInitById_.size(), nStatus, nNonFinite);
  }
}

void SingleSessionAdapter::initPointsFromObservations() {
  int64_t usedObs = 0, totalObs = 0, triedTracks = 0, skippedTracks = 0;
  // sky points: counts by distance and by distance over baseline, for the log
  const bool skyFilter = skyMinDist_ > 0.0 || skyMinDistOverBaseline_ > 0.0;
  const double skyMinElevationRad = degreesToRadians(skyMinElevationDeg_);
  constexpr std::array<double, 5> kSkyDists = {30.0, 100.0, 300.0, 1000.0, 10000.0};
  constexpr std::array<double, 5> kSkyRatios = {30.0, 100.0, 300.0, 1000.0, 10000.0};
  std::array<int64_t, 5> aboveByDist{}, aboveByRatio{}, belowByDist{}, belowByRatio{};
  int64_t aboveTracks = 0, skyTracks = 0, skyObs = 0;
  std::vector<int64_t> filteredObsIndices;
  constexpr int kSeedOffset = 1729; // to map point ids to ransac seeds
  // --point-init-csv (1211o): seeded tracks, observations kept / dropped by the projection, tracks dropped (none
  // left), the file's ids met in the input (to list the others)
  int64_t seedTracks = 0, seedObs = 0, seedProjDropped = 0, seedTracksDropped = 0;
  std::unordered_set<int64_t> seedIdsMet;
  // tie tracks: tried, triangulated, not triangulated; observations offered, kept, kept beyond the ordinary gate,
  // dropped (behind the camera, outside the image model, beyond tieGatePx_)
  int64_t tieTried = 0, tieDone = 0, tieShort = 0, tieObs = 0, tieKept = 0, tieBeyond = 0, tieDropped = 0;
  for (auto [ptId, ptIndex] : matcher_.pointIdToPointIndex) {
    XR_CHECK_LT(ptIndex, matcher_.pointIndexToObsIndices.size());
    filterPointObservations(filteredObsIndices, matcher_.pointIndexToObsIndices[ptIndex]);
    if (!controlPointById_.empty()) {
      // control point: all its observations at used key rigs, no gate (same place in the order of
      // the variables as an ordinary track)
      const auto cp = controlPointById_.find(ptId);
      if (cp != controlPointById_.end()) {
        controlPointInit(controlPoints_[cp->second], filteredObsIndices, ptId + kSeedOffset);
        filteredObsIndices.clear();
        continue;
      }
    }
    if (!pointInitById_.empty()) {
      // (1211o, --point-init-csv) a listed point: no triangulation, it starts at the file's world position with all
      // its observations at used key rigs (no RANSAC, no gate, no minimum count) less those whose projection fails
      // (behind the camera, outside the valid region); same place in the order of the variables as any track
      const auto seed = pointInitById_.find(ptId);
      if (seed != pointInitById_.end()) {
        if (filteredObsIndices.empty()) {
          continue; // (no observation at the used key rigs: counted as an id without a track)
        }
        seedIdsMet.insert(ptId);
        const Vec3& pointWorld = seed->second;
        std::vector<int64_t> kept;
        kept.reserve(filteredObsIndices.size());
        for (const auto obsIndex : filteredObsIndices) {
          const auto& procObs = fData_.trackingObservations[obsIndex];
          const int64_t rigIndex = findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs);
          const int64_t cameraIndex = procObs.cameraIndex;
          // (as the triangulation's refinement: rig pose at the observation's image row)
          const SE3 T_bodyImu_world = triangulation::kModelRollingShutter
              ? prob_.T_bodyImu_world_atImageRow(rigIndex, cameraIndex, procObs.projectionBaseRes[1])
              : prob_.inertialPose(rigIndex).T_bodyImu_world.value;
          const SE3 T_cam_world = prob_.T_Cam_BodyImu(rigIndex, cameraIndex).var.value * T_bodyImu_world;
          Vec2 imgPt;
          if (prob_.cameraModel(rigIndex, cameraIndex).var.value.project(T_cam_world * pointWorld, imgPt)) {
            kept.push_back(obsIndex);
          } else {
            seedProjDropped++;
          }
        }
        filteredObsIndices.clear();
        if (kept.empty()) {
          seedTracksDropped++;
          continue;
        }
        const SkyMeasure sky = skyMeasure(pointWorld, kept);
        const bool above = sky.minElevationRad >= skyMinElevationRad;
        if (above &&
            ((skyMinDist_ > 0.0 && sky.minDist > skyMinDist_) ||
             (skyMinDistOverBaseline_ > 0.0 && sky.minDist > skyMinDistOverBaseline_ * sky.baseline))) {
          skyTracks++;
          skyObs += kept.size();
          continue;
        }
        seedTracks++;
        seedObs += kept.size();
        const int64_t varIndex = prob_.pointTrack_addNew(pointWorld);
        XR_CHECK_EQ(varIndex, int64_t(pointTrackObservations_.size()));
        pointTrackObservations_.push_back(std::move(kept));
        continue;
      }
    }
    const bool isTie = fData_.tiePointIds.count(ptId) > 0;
    if (isTie && !filteredObsIndices.empty()) {
      tieTried++;
      tieObs += filteredObsIndices.size();
      tieShort += int64_t(filteredObsIndices.size()) < triangMinInliers_;
    }
    if (int64_t(filteredObsIndices.size()) < triangMinInliers_) {
      skippedTracks += !filteredObsIndices.empty(); // some observations, but still too short track
      filteredObsIndices.clear();
      continue;
    }

    triedTracks++;
    totalObs += filteredObsIndices.size();

    auto maybeTriangulationResult = triangulatePoint(filteredObsIndices, ptId + kSeedOffset);
    if (maybeTriangulationResult && isTie) {
      // The visits of a tie track are minutes apart: where the start trajectory has drifted between them, the point
      // fits one visit, and the ordinary gate would silently cut the track down to it, which is the part that
      // carries no tie. So the gate here is a separate one, by default none.
      auto& kept = maybeTriangulationResult->inlierObservationIndices;
      kept.clear();
      for (const auto obsIndex : filteredObsIndices) {
        const auto& procObs = fData_.trackingObservations[obsIndex];
        const int64_t rigIndex = findOrDie(matcher_.timestampToRigIndex, procObs.captureTimestampUs);
        const int64_t cameraIndex = procObs.cameraIndex;
        const SE3 T_bodyImu_world = triangulation::kModelRollingShutter
            ? prob_.T_bodyImu_world_atImageRow(rigIndex, cameraIndex, procObs.projectionBaseRes[1])
            : prob_.inertialPose(rigIndex).T_bodyImu_world.value;
        const SE3 T_cam_world = prob_.T_Cam_BodyImu(rigIndex, cameraIndex).var.value * T_bodyImu_world;
        Vec2 imgPt;
        if (!prob_.cameraModel(rigIndex, cameraIndex)
                 .var.value.project(T_cam_world * maybeTriangulationResult->point, imgPt)) {
          tieDropped++;
          continue;
        }
        const double error = (imgPt - procObs.projectionBaseRes.cast<double>()).norm();
        if (tieGatePx_ > 0.0 && !(error < tieGatePx_)) {
          tieDropped++;
          continue;
        }
        tieBeyond += error >= triangInlierPx_;
        kept.push_back(obsIndex);
      }
      if (int64_t(kept.size()) < triangMinInliers_) {
        tieDropped += kept.size();
        maybeTriangulationResult.reset();
      } else {
        tieDone++;
        tieKept += kept.size();
      }
    }
    if (maybeTriangulationResult) {
      const SkyMeasure sky = skyMeasure(
          maybeTriangulationResult->point, maybeTriangulationResult->inlierObservationIndices);
      const bool above = sky.minElevationRad >= skyMinElevationRad;
      aboveTracks += above;
      for (size_t i = 0; i < kSkyDists.size(); i++) {
        (above ? aboveByDist : belowByDist)[i] += sky.minDist > kSkyDists[i];
        (above ? aboveByRatio : belowByRatio)[i] += sky.minDist > kSkyRatios[i] * sky.baseline;
      }
      if (above &&
          ((skyMinDist_ > 0.0 && sky.minDist > skyMinDist_) ||
           (skyMinDistOverBaseline_ > 0.0 &&
            sky.minDist > skyMinDistOverBaseline_ * sky.baseline))) {
        skyTracks++;
        skyObs += maybeTriangulationResult->inlierObservationIndices.size();
        filteredObsIndices.clear();
        continue;
      }
      usedObs += maybeTriangulationResult->inlierObservationIndices.size();
      int64_t varIndex = prob_.pointTrack_addNew(maybeTriangulationResult->point);
      XR_CHECK_EQ(varIndex, pointTrackObservations_.size());
      pointTrackObservations_.push_back(
          std::move(maybeTriangulationResult->inlierObservationIndices));
    }

    filteredObsIndices.clear();
  }
  controlPointsCheckAndLog();
  if (verbosity_ != Muted && !fData_.tiePointIds.empty()) {
    XR_LOGI(
        "Tie tracks: {} in the input, {} with observations at used key rigs ({} observations), {} made into landmarks "
        "with {} observations ({} of them beyond the ordinary gate of {} px), {} observations dropped (projection "
        "failed{}); {} tracks lost: {} too short, {} not triangulated (all counts before the sky filter)",
        fData_.tiePointIds.size(), tieTried, tieObs, tieDone, tieKept, tieBeyond, triangInlierPx_, tieDropped,
        tieGatePx_ > 0.0 ? fmt::format(", or beyond {} px", tieGatePx_) : std::string(), tieTried - tieDone, tieShort,
        tieTried - tieDone - tieShort);
  }
  if (verbosity_ != Muted && !pointInitById_.empty()) {
    std::vector<int64_t> missing;
    for (const auto& [id, _] : pointInitById_) {
      if (seedIdsMet.count(id) == 0) {
        missing.push_back(id);
      }
    }
    std::sort(missing.begin(), missing.end());
    std::string some;
    for (size_t i = 0; i < std::min<size_t>(missing.size(), 10); i++) {
      some += fmt::format("{}{}", i == 0 ? "" : " ", missing[i]);
    }
    XR_LOGI(
        "Points from --point-init-csv (1211o): {} tracks seeded, {} observations kept, {} dropped by the projection, "
        "{} tracks dropped (no observation left); {} of the file's {} ids have no track at the used key rigs of the "
        "input{}",
        seedTracks, seedObs, seedProjDropped, seedTracksDropped, missing.size(), pointInitById_.size(),
        missing.empty() ? std::string() : " (first: " + some + ")");
  }
  if (verbosity_ != Muted) {
    XR_LOGI(
        "Created {} point tracks out of {} attemped ({} skipped / small overlap). Will use {}/{} observations",
        prob_.numPointTrackVariables(),
        triedTracks,
        skippedTracks,
        usedObs,
        totalObs);
    XR_LOGI(
        "Triangulated tracks at least {} deg above the horizon from all their cameras: {}; of "
        "these, farther than 30 / 100 / 300 / 1000 / 10000 m: {} / {} / {} / {} / {}, farther "
        "than 30 / 100 / 300 / 1000 / 10000 baselines: {} / {} / {} / {} / {}",
        skyMinElevationDeg_,
        aboveTracks,
        aboveByDist[0], aboveByDist[1], aboveByDist[2], aboveByDist[3], aboveByDist[4],
        aboveByRatio[0], aboveByRatio[1], aboveByRatio[2], aboveByRatio[3], aboveByRatio[4]);
    XR_LOGI(
        "Other triangulated tracks: farther than 30 / 100 / 300 / 1000 / 10000 m: {} / {} / {} "
        "/ {} / {}, farther than 30 / 100 / 300 / 1000 / 10000 baselines: {} / {} / {} / {} / {}",
        belowByDist[0], belowByDist[1], belowByDist[2], belowByDist[3], belowByDist[4],
        belowByRatio[0], belowByRatio[1], belowByRatio[2], belowByRatio[3], belowByRatio[4]);
    if (skyFilter) {
      XR_LOGI("Left out as sky points: {} tracks, {} observations", skyTracks, skyObs);
    }
  }
}

} // namespace visual_inertial_ba
