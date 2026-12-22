/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <point_observation/PointObservation.h>
#include <array>
#include <cstdint>
#include <filesystem>
#include <unordered_set>
#include <vector>

namespace visual_inertial_ba {

// Reader of a causal estimator's raw observation log, in place of session_observations.csv and obs_kinds.csv
// (docs/raw_observation_log.md: formats, selection rules, weights).
struct RawObservationLogSettings {
  // text, one row per observation: 'frame id camera px py kind code [h00 h01 h11]' (.zst: through `zstd -dc`)
  std::filesystem::path log;
  // text, one row per frame: 'frame t_ns line_causal line_smoothed [skip_cameras [keep]]'
  std::filesystem::path frameTable;
  // point ids to leave out: one id per line, or a tie log (the second field of its lines of 6 fields)
  std::filesystem::path skipIds;
  bool usedOnly = false; // rows of code 1 (linearized) or 4 (in the window at the end) only
  int every = 1; // frames with line_causal % every == 0 (and those the frame table marks 'keep')
  int minRigs = 1; // points seen in at least this many key rigs
  double idealFocal = 0.0; // focal [px] of the ideal image plane the residuals were whitened on
  double sigmaPx = 0.3; // sigma [px] on that plane
  int numThreads = 4; // for the weights

  // tie tracks (off when empty): text, 'track frame cam px py sigma role code ...', one landmark per track. Role 1: its
  // pixel in an old frame of the same recording, role 0: a later observation; sigma [px] of the row on the ideal plane
  std::filesystem::path ties;
  double tieSigmaFactor = 1.45; // multiplies the rows' sigma
  bool tieUsedOnly = false; // role 1, and role 0 with code 1 or 4

  bool enabled() const {
    return !log.empty();
  }
};

// What the weight of an observation needs of its camera
struct RawObservationCamera {
  // Fisheye624 with one focal: f, cx, cy, k0..k5, p0, p1, s0..s3 (the factory's, not the online calibration)
  std::array<double, 15> params;
  // weight of the camera's residuals (1 for the SLAM cameras)
  double weight = 1.0;
};

struct RawObservations {
  PointObservations observations; // in the order of the log
  std::vector<int8_t> kinds; // one per observation: 0 corner, 1 photometric, 2 found again
  // point ids of the tie tracks (kTiePointIdBase + track); their observations follow those of the log
  std::unordered_set<int64_t> tiePointIds;
};

constexpr int64_t kTiePointIdBase = 1000000000;

// Observations at the key rigs whose timestamps are given; prints the counts. Throws on a malformed file.
RawObservations readRawObservationLog(
    const RawObservationLogSettings& settings,
    const std::vector<RawObservationCamera>& cameras,
    const std::unordered_set<int64_t>& rigTimestampsUs);

} // namespace visual_inertial_ba
