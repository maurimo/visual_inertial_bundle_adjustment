/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// @lint-ignore-every CLANGTIDY facebook-hte-LocalUncheckedArrayBounds
#include <imu_model/RandomWalkCov.h>
#include <viba/common/Enumerate.h>
#include <viba/common/Settings.h>
#include <viba/problem/Histograms.h>
#include <viba/single_session/SingleSessionAdapter.h>

#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <sstream>
#include <limits>

#include <logging/Checks.h>
#define DEFAULT_LOG_CHANNEL "ViBa::SingleSessionAdapter"
#include <logging/Log.h>

namespace visual_inertial_ba {

SingleSessionAdapter::SingleSessionAdapter(
    SingleSessionProblem& prob,
    const SessionData& fData,
    const Matcher& matcher,
    Verbosity verbosity)
    : verbosity_(verbosity),
      prob_(prob),
      fData_(fData),
      matcher_(matcher),
      numRigsInRecording_(matcher_.rigIndexToEvolvingStateIndex.size()),
      numCameras_(fData_.slamInfo.cameraSerialNumbers.size()),
      numImus_(fData_.slamInfo.imuLabels.size()) {
  if (verbosity_ != Muted) {
    XR_LOGI("#IMUs: {}, #cameras: {}", numImus_, numCameras_);
  }
}

void SingleSessionAdapter::initNonRigParams(const ParamInitSettings& settings) {
  initCamIntrinsics(
      settings.camIntrConstant,
      settings.estimateReadoutTime,
      settings.estimateTimeOffset,
      settings.camIntrToFactory);

  initCamExtrinsics(settings.camExtrConstant, settings.camExtrToFactory);

  initImuCalibs(
      settings.imuCalibConstant,
      settings.imuCalibToFactory,
      settings.imuCalibEstimationOptions,
      settings.imuCalibSetToFactory);

  if (numImus_ > 1) {
    initImuExtrinsics(settings.imuExtrConstant, settings.imuExtrToFactory);
  }

  // note: we need to update rolling shutter data
  // - after intrinsics are initialized
  // - before points are triangulated
  updateRollingShutterData();

  if (verbosity_ != Muted) {
    XR_LOGI("Initializing tracking points from observation (re-triangulating)...");
  }
  initPointsFromObservations();
}

void SingleSessionAdapter::initAllVariablesAndFactors(
    const InitSettings& s,
    int64_t rigIndexStart,
    int64_t rigIndexEnd,
    const TrajectoryBase* trajectory) {
  ParamInitSettings paramInitSettings{
      .rigIndexStart = rigIndexStart,
      .rigIndexEnd = rigIndexEnd,
  };
  paramInitSettings.setTrajectoryConstants(s.trajectoryConstant);
  paramInitSettings.setTrajectoryToGt(s.trajectoryToGt);
  paramInitSettings.setCalibConstants(s.calibConstant);
  paramInitSettings.setCalibToFactory(s.calibFactory);
  paramInitSettings.setImuCalibEstimationOptions(s.imuCalibEstimationOptions);
  if (s.imuExtGSensMode != "full") {
    paramInitSettings.imuCalibEstimationOptions.gyroGSensitivityMode = s.imuExtGSensMode == "diagonal"
        ? ImuCalibrationOptions::kGSensDiagonal
        : ImuCalibrationOptions::kGSensIsotropic;
    if (verbosity_ != Muted) {
      XR_LOGI(
          "Gyro g-sensitivity mode: {}{}",
          s.imuExtGSensMode,
          paramInitSettings.imuCalibEstimationOptions.gyroGSensitivity ? "" : " (g-sensitivity not estimated: no effect)");
    }
  }
  paramInitSettings.setImuCalibToFactory(s.imuCalibFieldsToFactory);
  paramInitSettings.estimateReadoutTime = s.estimateReadoutTime;
  paramInitSettings.estimateTimeOffset = s.estimateTimeOffset;
  if (verbosity_ != Muted) {
    paramInitSettings.printImuCalibOptions();
  }
  skyMinElevationDeg_ = s.skyMinElevationDeg;
  skyMinDist_ = s.skyMinDist;
  skyMinDistOverBaseline_ = s.skyMinDistOverBaseline;
  camExtrRWRotInfl_ = s.camExtrRWRotInfl;
  camExtrRWPosInfl_ = s.camExtrRWPosInfl;
  camExtrRWCam_ = s.camExtrRWCam;
  camExtrFprioRotScale_ = s.camExtrFprioRotScale;
  calibWindowFixedGrid_ = s.calibWindowFixedGrid;
  imuCalibWindowSec_ = s.imuCalibWindowSec;
  camCalibWindowSec_ = s.camCalibWindowSec; // (1211o)
  camRigRotStd_ = s.camRigRotStd;
  camFocalRwStd_ = s.camFocalRwStd;
  camFocalTempStd_ = s.camFocalTempStd;
  camFocalTempLagSec_ = s.camFocalTempLagSec;
  camFocalScaleInit(s); // (1211o) --cam-focal-fprio-scale-cam / --cam-focal-rw-scale-cam
  camExtrFemInit(s);
  camIntrDcInit(s);
  camThermalGroupsInit(s);
  imuExtrRwRotInfl_ = s.imuExtrRwRotInfl;
  omegaPriorHalfMs_ = s.omegaPriorHalfMs;
  omegaPriorBiasStd_ = s.omegaPriorBiasStd;
  omegaPriorStdScale_ = s.omegaPriorStdScale;
  XR_CHECK(s.omegaPriorFit == "mean" || s.omegaPriorFit == "linear", "--omega-prior-fit: mean or linear");
  omegaPriorLinear_ = s.omegaPriorFit == "linear";
  omegaPriorImu_.clear();
  if (!s.omegaPriorImus.empty()) {
    omegaPriorImu_.assign(numImus_, false);
    std::stringstream ss(s.omegaPriorImus);
    std::string item;
    while (std::getline(ss, item, ',')) {
      const int k = std::stoi(item);
      XR_CHECK(k >= 0 && k < numImus_, "--omega-prior-imus: no IMU {}", k);
      omegaPriorImu_[k] = true;
    }
  }
  imu2GyroTempSlopeStd_ = s.imu2GyroTempSlopeStd;
  imu2GyroBiasRwInfl_ = s.imu2GyroBiasRwInfl;
  imuGyroTempSlopePrior_.clear();
  if (!s.imuGyroTempSlopePrior.empty()) { // --imu-gyro-temp-slope-prior "imu,mx,my,mz,std;..."
    std::stringstream entries(s.imuGyroTempSlopePrior);
    std::string e;
    while (std::getline(entries, e, ';')) {
      std::vector<double> v;
      std::stringstream fields(e);
      std::string x;
      while (std::getline(fields, x, ',')) {
        v.push_back(std::stod(x));
      }
      XR_CHECK(v.size() == 5 && v[4] > 0, "--imu-gyro-temp-slope-prior: 'imu,mx,my,mz,std' expected, got '{}'", e);
      const int imu = int(v[0]);
      XR_CHECK(imu >= 0 && imu < numImus_, "--imu-gyro-temp-slope-prior: no IMU {}", imu);
      imuGyroTempSlopePrior_.emplace_back(imu, Vec3(v[1], v[2], v[3]), v[4]);
    }
  }
  camExtrFprioCam_ = s.camExtrFprioCam;
  trackingObsLoss_ = s.trackingObsLoss;
  trackingObsLossScale_ = s.trackingObsLossScale;
  trackingObsLossAdaptive_ = s.trackingObsLossAdaptive;
  trackingObsLossAdaptiveMin_ = s.trackingObsLossAdaptiveMin;
  trackingObsLossAdaptiveMax_ = s.trackingObsLossAdaptiveMax;
  visualFamilyScaleWhitened_ = s.visualFamilyScaleWhitened;
  trackingObsLossAdaptiveFromEnd_ = s.trackingObsLossAdaptiveFromEnd;
  if (!s.visualFamilyCsv.empty()) {
    std::ifstream f(s.visualFamilyCsv);
    XR_CHECK(f.good(), "cannot read --visual-family-csv {}", s.visualFamilyCsv);
    std::string line;
    std::getline(f, line); // header
    while (std::getline(f, line)) {
      if (line.empty()) {
        continue;
      }
      const size_t comma = line.find(',');
      XR_CHECK(comma != std::string::npos, "--visual-family-csv: bad line '{}'", line);
      const double w = std::stod(line.substr(comma + 1));
      XR_CHECK(w > 0.0, "--visual-family-csv: family must be positive ('{}')", line);
      visualFamily_[std::stoll(line.substr(0, comma))] = w;
    }
    XR_LOGI("Visual weighting: point weight outside the robust loss, {} point families read", visualFamily_.size());
  }
  triangInlierPx_ = s.triangInlierPx;
  triangMinInliers_ = s.triangMinInliers;
  tieGatePx_ = s.tieGatePx;
  camIntrFactoryNonFocalInfl_ = s.camIntrFactoryNonFocalInfl;
  fprioFirstWindowOnly_ = s.fprioFirstWindowOnly;
  camIntrFactoryFreeInfl_ = s.camIntrFactoryFreeInfl;
  pointCamOffsetStdPx_ = s.pointCamOffsetStdPx; // (1214a)
  pointCamOffsetStdCornerPx_ = s.pointCamOffsetStdCornerPx < 0.0 ? s.pointCamOffsetStdPx : s.pointCamOffsetStdCornerPx;
  pointCamOffsetCams_.clear();
  {
    std::stringstream ss(s.pointCamOffsetCams);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (!tok.empty()) {
        pointCamOffsetCams_.push_back(std::stoi(tok));
      }
    }
  }
  XR_CHECK(pointCamOffsetStdPx_ >= 0.0 && pointCamOffsetStdCornerPx_ >= 0.0, "--point-cam-offset-std-*: negative std");
  XR_CHECK(
      (pointCamOffsetStdPx_ > 0.0) == (pointCamOffsetStdCornerPx_ > 0.0),
      "--point-cam-offset-std-px and --point-cam-offset-std-corner-px: both > 0 or both 0");
  camIntrFactoryFreeIdx_.clear();
  camIntrFactoryFreeCam_.clear();
  {
    std::stringstream ss(s.camIntrFactoryFreeCam);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (!tok.empty()) {
        camIntrFactoryFreeCam_.push_back(tok);
      }
    }
  }
  {
    std::stringstream ss(s.camIntrFactoryFreeIdx);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (!tok.empty()) {
        camIntrFactoryFreeIdx_.push_back(std::stoi(tok));
      }
    }
  }
  visualRowWeightBelow_ = s.visualRowWeightBelow;
  visualRowWeight_ = s.visualRowWeight;
  imuTempInit(s);
  plsInit(s);
  visualKindInit(s);
  imuExtrParentCamInit(s);
  controlPointsRead(s);
  pointInitRead(s); // (1211o) --point-init-csv

  if (!paramInitSettings.poseToGt && !paramInitSettings.velToGt && !paramInitSettings.omegaToGt) {
    initAllParams(paramInitSettings);
  } else {
    initAllParamsWithGtTrajectory(paramInitSettings, trajectory);
  }
  // segment breaks (--segment-breaks): before the knots and the inertial factors
  segmentBreaksInit(s);

  // the Earth's angular velocity in world coordinates: --earth-rate-world, else (0, 0,
  // --earth-rate-up)
  Vec3 earthRateWorld(0.0, 0.0, s.earthRateUp);
  if (!s.earthRateWorld.empty()) {
    std::vector<double> w;
    std::stringstream ss(s.earthRateWorld);
    std::string item;
    while (std::getline(ss, item, ',')) {
      w.push_back(std::stod(item));
    }
    XR_CHECK_EQ(
        w.size(),
        size_t(3),
        "--earth-rate-world: 3 comma-separated values expected ({})",
        s.earthRateWorld);
    earthRateWorld = Vec3(w[0], w[1], w[2]);
  }
  // --earth-rate-gps: the full vector from the GPS alignment of the trajectory as it is now;
  // replaces the above, and the yaw-drift knots stay on with it
  earthRateGps_ = !s.earthRateGps.empty();
  if (earthRateGps_) {
    XR_CHECK(
        s.earthRateHorizontalStd <= 0.0,
        "--earth-rate-gps and --earth-rate-horizontal-std cannot be used together");
    earthRateWorld = earthRateFromGps(s);
  }
  const bool earthRateHorizontal = !earthRateGps_ &&
      (s.earthRateHorizontalStd > 0.0 || earthRateWorld.x() != 0.0 || earthRateWorld.y() != 0.0);

  // yaw-drift knots: only where every factor with a pose sees them (see YawDrift.h)
  const char* noYawKnots = nullptr;
  if (s.pointParam == "world") {
    noYawKnots = "points in world coordinates";
  } else if (s.scaleKnotSec <= 0.0) {
    noYawKnots = "no scale knots (their inertial factor is the one that is wrapped)";
  } else if (paramInitSettings.poseConstant || paramInitSettings.velConstant) {
    noYawKnots = "a constant trajectory";
  } else if (earthRateHorizontal) {
    // the wrapped inertial factor is evaluated with rig A as it is: exact only for a factor that
    // does not change under a yaw of the world, which a horizontal Earth rate breaks (the factor
    // would depend on the accumulated knot yaw at A, i.e. on all the knots before it)
    noYawKnots =
        "horizontal Earth rate given or estimated: the inertial factor is not invariant under a "
        "yaw of the world, which the knots need";
  }
  if (s.yawKnotSec > 0.0 && noYawKnots != nullptr && verbosity_ != Muted) {
    XR_LOGI("Yaw-drift knots: off ({})", noYawKnots);
  }
  if (s.yawKnotSec > 0.0 && noYawKnots == nullptr) {
    // (before the factors: the visual factors of hosted points and the inertial factors use them)
    std::vector<std::pair<int64_t, int64_t>> trackSpansUs;
    for (const auto& observations : pointTrackObservations_) {
      int64_t firstUs = std::numeric_limits<int64_t>::max(), lastUs = 0;
      for (const auto& obsIndex : observations) {
        const int64_t t = fData_.trackingObservations[obsIndex].captureTimestampUs;
        firstUs = std::min(firstUs, t);
        lastUs = std::max(lastUs, t);
      }
      if (!observations.empty()) {
        trackSpansUs.emplace_back(firstUs, lastUs);
      }
    }
    prob_.yawKnots_init(
        s.yawKnotSec,
        trackSpansUs,
        1.0 / s.yawKnotRateStd,
        s.yawKnotRateRwStd > 0.0 ? 1.0 / s.yawKnotRateRwStd : 0.0,
        s.yawKnotShiftStd > 0.0 ? 1.0 / s.yawKnotShiftStd : 0.0);
  }

  addVisualFactors(
      s.trackingObsLossRadius,
      s.trackingObsLossCutoff,
      s.optimizeDetectorBias,
      s.pointParam,
      s.pointFarDist);
  controlPointsAddPriors();

  if (prob_.numYawKnots() > 0 && verbosity_ != Muted) {
    auto lengths = prob_.yawKnotIntervalsSec();
    std::sort(lengths.begin(), lengths.end());
    const auto longer = [&](double sec) {
      return lengths.end() - std::upper_bound(lengths.begin(), lengths.end(), sec);
    };
    XR_LOGI(
        "Yaw-drift knots: {} knots, rate constant on intervals of {:.1f} to {:.1f} s (median "
        "{:.1f}; at least {} s and long enough for the tracks that start in the interval before); "
        "intervals longer than 40 / 60 / 120 s: {} / {} / {}; prior std {} rad/s, "
        "random walk std {} rad/s, shift velocity std {} m/s (0: no shift); {} observations more "
        "than one interval from their host rig (plain factors)",
        prob_.numYawKnots(),
        lengths.front(),
        lengths.back(),
        lengths[lengths.size() / 2],
        s.yawKnotSec,
        longer(40.0),
        longer(60.0),
        longer(120.0),
        s.yawKnotRateStd,
        s.yawKnotRateRwStd,
        s.yawKnotShiftStd,
        prob_.yawKnots_numTooLong());
  }

  if (s.gravityScale != 1.0) {
    auto& gravity = prob_.gravityWorld().value;
    gravity.radius *= s.gravityScale;
    gravity.vec *= s.gravityScale;
    if (verbosity_ != Muted) {
      XR_LOGI("Gravity magnitude set to {}", gravity.radius);
    }
  }
  if (s.gravityKnotSec > 0.0) {
    const auto sortedRigs = prob_.sortedRigIndices();
    const int64_t startUs = prob_.inertialPose(sortedRigs.front()).timestampUs;
    const int64_t endUs = prob_.inertialPose(sortedRigs.back()).timestampUs;
    const int numKnots =
        std::max(2, int(std::ceil((endUs - startUs) * 1e-6 / s.gravityKnotSec)) + 1);
    // world z is the vertical; a non-positive std holds the component (1e-6 m/s2)
    const auto sqrtH = [](double stdDev) { return stdDev > 0.0 ? 1.0 / stdDev : 1e6; };
    prob_.gravityKnots_init(
        startUs,
        endUs,
        numKnots,
        Vec3(sqrtH(s.gravityDirStd), sqrtH(s.gravityDirStd), sqrtH(s.gravityMagStd)),
        Vec3(sqrtH(s.gravityRwDirStd), sqrtH(s.gravityRwDirStd), sqrtH(s.gravityRwMagStd)));
    if (verbosity_ != Muted) {
      XR_LOGI(
          "Gravity as a function of time: {} knots, one every {:.1f} s; std of magnitude / "
          "direction: prior {} / {}, random walk {} / {} m/s2",
          numKnots,
          (endUs - startUs) * 1e-6 / (numKnots - 1),
          s.gravityMagStd,
          s.gravityDirStd,
          s.gravityRwMagStd,
          s.gravityRwDirStd);
    }
  }

  if (earthRateGps_) {
    // fixed for the pass (logged by earthRateFromGps); accepted with the yaw-drift knots
    prob_.setEarthRateWorld(earthRateWorld, /* withYawKnots = */ true);
    if (s.earthRateGpsYawPriorStd > 0.0 && !paramInitSettings.poseConstant) {
      // the knots' drift path starts at the first rig, whose heading they do not change
      const int64_t firstRig = prob_.sortedRigIndices().front();
      prob_.addHeadingPrior(firstRig, s.earthRateGpsYawPriorStd);
      if (verbosity_ != Muted) {
        XR_LOGI(
            "Earth rate from GPS: heading of the first key rig (rig {}) held at its pass-start "
            "value, std {} rad",
            firstRig,
            s.earthRateGpsYawPriorStd);
      }
    } else if (verbosity_ != Muted) {
      XR_LOGI("Earth rate from GPS: heading of the first key rig free (no prior)");
    }
  } else if (!s.earthRateWorld.empty()) {
    // full vector in world coordinates (z up), replaces --earth-rate-up
    const Vec3& w = earthRateWorld;
    prob_.setEarthRateWorld(w);
    if (verbosity_ != Muted) {
      XR_LOGI(
          "Rotation of the Earth in world coordinates: ({}, {}, {}) rad/s, horizontal {} rad/s "
          "(replaces --earth-rate-up)",
          w[0],
          w[1],
          w[2],
          std::hypot(w[0], w[1]));
    }
  } else if (s.earthRateUp != 0.0) {
    // world z is the vertical
    prob_.setEarthRateWorld(Vec3(0.0, 0.0, s.earthRateUp));
    if (verbosity_ != Muted) {
      XR_LOGI("Rotation of the Earth about the vertical: {} rad/s", s.earthRateUp);
    }
  }
  if (s.earthRateHorizontalStd > 0.0) {
    prob_.earthRateHorizontal_init(s.earthRateHorizontalStd);
    if (verbosity_ != Muted) {
      XR_LOGI(
          "Rotation of the Earth: horizontal components (world x, y) estimated, zero-mean prior std "
          "{} rad/s each, initial ({}, {}) rad/s; vertical {} rad/s (inertial factors of every IMU)",
          s.earthRateHorizontalStd,
          earthRateWorld.x(),
          earthRateWorld.y(),
          earthRateWorld.z());
    }
  }
  if (s.scaleKnotSec > 0.0) {
    const auto sortedRigs = prob_.sortedRigIndices();
    const int64_t startUs = prob_.inertialPose(sortedRigs.front()).timestampUs;
    const int64_t endUs = prob_.inertialPose(sortedRigs.back()).timestampUs;
    const int numKnots = std::max(2, int(std::ceil((endUs - startUs) * 1e-6 / s.scaleKnotSec)) + 1);
    prob_.scaleKnots_init(startUs, endUs, numKnots, 1.0 / s.scaleKnotStd, 1.0 / s.scaleKnotRwStd);
    if (verbosity_ != Muted) {
      XR_LOGI(
          "Scale of the IMU's metric as a function of time: {} knots, one every {:.1f} s; prior "
          "std {}, random walk std {}",
          numKnots,
          (endUs - startUs) * 1e-6 / (numKnots - 1),
          s.scaleKnotStd,
          s.scaleKnotRwStd);
    }
  }
  imuSecondaryAccelMainGyro_ = s.imuSecondaryAccelMainGyro && numImus_ > 1;
  imuSecondaryAccelTime_ = s.imuSecondaryAccelTime;
  imuHybridLegacyResample_ = s.imuHybridLegacyResample;
  if (imuSecondaryAccelMainGyro_ && verbosity_ != Muted) {
    XR_LOGI(
        "IMUs after the body IMU as accelerometers only: preintegrated with the body IMU's gyro "
        "(--imu-secondary-accel-main-gyro)");
  }
  // required prior to adding inertial factors and omega priors
  regenerateAllPreintegrationsFromImuMeasurements();

  if (!s.inertialDiagSigmas.empty()) {
    // diagonal inertial weighting 'g,a[,rotFloor,posFloor]' (see Settings.h)
    std::vector<double> v;
    std::stringstream ss(s.inertialDiagSigmas);
    std::string item;
    while (std::getline(ss, item, ',')) {
      v.push_back(std::stod(item));
    }
    XR_CHECK(
        v.size() == 2 || v.size() == 4,
        "--inertial-diag-sigmas: 2 or 4 comma-separated values expected ({})",
        s.inertialDiagSigmas);
    InertialDiagSigmas sigmas;
    sigmas.gyro = v[0];
    sigmas.accel = v[1];
    if (v.size() == 4) {
      sigmas.rotFloor = v[2];
      sigmas.posFloor = v[3];
    }
    XR_CHECK(
        sigmas.gyro >= 0.0 && sigmas.accel > 0.0 && sigmas.rotFloor >= 0.0 &&
            sigmas.posFloor >= 0.0 && sigmas.gyro + sigmas.rotFloor > 0.0,
        "--inertial-diag-sigmas: g, rotFloor, posFloor >= 0, a > 0 and g + rotFloor > 0 expected "
        "({})",
        s.inertialDiagSigmas);
    prob_.setInertialDiagSigmas(sigmas);
    inertialDiagSigmas_ = sigmas;
    if (!s.inertialDiagSigmasExtra.empty()) {
      std::vector<double> w;
      std::stringstream ss2(s.inertialDiagSigmasExtra);
      while (std::getline(ss2, item, ',')) {
        w.push_back(std::stod(item));
      }
      XR_CHECK(
          w.size() == 2 || w.size() == 4,
          "--inertial-diag-sigmas-extra: 2 or 4 comma-separated values expected ({})",
          s.inertialDiagSigmasExtra);
      InertialDiagSigmas extra = sigmas;
      extra.gyro = w[0];
      extra.accel = w[1];
      if (w.size() == 4) {
        extra.rotFloor = w[2];
        extra.posFloor = w[3];
      }
      XR_CHECK(
          extra.gyro >= 0.0 && extra.accel > 0.0 && extra.gyro + extra.rotFloor > 0.0,
          "--inertial-diag-sigmas-extra: bad values ({})",
          s.inertialDiagSigmasExtra);
      prob_.setInertialDiagSigmasExtra(extra);
      inertialDiagSigmasExtra_ = extra;
      if (verbosity_ != Muted) {
        XR_LOGI(
            "Inertial diagonal weighting of the IMUs after the body IMU: g {} a {} rotFloor {} posFloor {}",
            extra.gyro,
            extra.accel,
            extra.rotFloor,
            extra.posFloor);
      }
    }
    if (verbosity_ != Muted) {
      // the sigmas at the time span of the first inertial factor (first two key rigs), and those
      // of its preintegration covariance (main IMU; rms over the three axes of each block)
      const auto sortedRigs = prob_.sortedRigIndices();
      double dtSec = 0.0;
      Vec3 diagSigma = Vec3::Zero(), preintSigma = Vec3::Zero();
      if (sortedRigs.size() >= 2) {
        dtSec = (prob_.inertialPose(sortedRigs[1]).timestampUs -
                 prob_.inertialPose(sortedRigs[0]).timestampUs) *
            1e-6;
        diagSigma = sigmas.sigmas(dtSec);
        const auto it = recomputedPreInts_.find({sortedRigs[1], 0});
        if (it != recomputedPreInts_.end()) {
          const auto& cov = it->second.rvpCov;
          for (int block = 0; block < 3; block++) {
            preintSigma[block] = std::sqrt(cov.diagonal().segment(3 * block, 3).mean());
          }
        }
      }
      XR_LOGI(
          "Inertial factors: diagonal information from the time span dt (replaces the "
          "preintegration covariance): g {} rad/sqrt(s), a {} m/s/sqrt(s), rotation floor {} rad, "
          "position floor {} m; first factor dt {:.4f} s: sigmas rotation {:.3g} rad, velocity "
          "{:.3g} m/s, position {:.3g} m (preintegration covariance: {:.3g} rad, {:.3g} m/s, "
          "{:.3g} m)",
          sigmas.gyro,
          sigmas.accel,
          sigmas.rotFloor,
          sigmas.posFloor,
          dtSec,
          diagSigma[0],
          diagSigma[1],
          diagSigma[2],
          preintSigma[0],
          preintSigma[1],
          preintSigma[2]);
    }
  }

  imuClipInit(s); // clipped IMU samples (--imu-clip-*), used by addInertialFactors
  addInertialFactors(s.imuLossRadius, s.imuLossCutoff);
  addSegmentJunctions(s); // (in place of the inertial factors across the breaks)

  if (verbosity_ != Muted) {
    XR_LOGI("Adding all random walk factors");
  }
  if (s.imuExtGSensRwVar >= 0) {
    gImuExtGSensRWVarPerSec = s.imuExtGSensRwVar;
  }
  gImuExtGSensPriorStd = s.imuExtGSensPriorStd;
  gImuAccelScalePriorStd = s.imuAccelScalePriorStd;
  gImuAccelNonorthPriorStd = s.imuAccelNonorthPriorStd;
  if (verbosity_ != Muted && (s.imuAccelScalePriorStd > 0 || s.imuAccelNonorthPriorStd > 0)) {
    XR_LOGI(
        "IMU accelerometer factory priors over the whole recording: scale std {:.3g}, non-orthogonality std {:.3g} "
        "(<= 0: per-window turn-on x fprio-infl)",
        s.imuAccelScalePriorStd,
        s.imuAccelNonorthPriorStd);
  }
  if (verbosity_ != Muted && (s.imuExtGSensRwVar >= 0 || s.imuExtGSensPriorStd > 0)) {
    XR_LOGI(
        "Gyro g-sensitivity: random walk variance {:.3g} /s, total prior std {:.3g}",
        gImuExtGSensRWVarPerSec,
        gImuExtGSensPriorStd);
  }
  addAllRandomWalkFactors(
      s.imuRWinflate, s.camIntrRWinflate, s.imuExtrRWinflate, s.camExtrRWinflate);

  if (verbosity_ != Muted) {
    XR_LOGI("Adding omega prior factors");
  }
  addOmegaPriors();

  // two-IMU ladder options (2026-12-10, default off)
  imu2AccelCalPriorStd_ = s.imu2AccelCalPriorStd;
  if (!s.imu2ExtrPriorStd.empty()) {
    const auto comma = s.imu2ExtrPriorStd.find(',');
    XR_CHECK(comma != std::string::npos, "--imu2-extr-prior-std: 'pos_m,rot_rad' expected ({})", s.imu2ExtrPriorStd);
    imu2ExtrPriorStd_ = Vec2(std::stod(s.imu2ExtrPriorStd.substr(0, comma)), std::stod(s.imu2ExtrPriorStd.substr(comma + 1)));
    XR_CHECK(imu2ExtrPriorStd_.minCoeff() > 0.0, "--imu2-extr-prior-std: positive values expected");
  }
  if (verbosity_ != Muted && (imu2ExtrPriorStd_[0] > 0 || imu2AccelCalPriorStd_ > 0 || s.imu2AccelBiasTieStd > 0)) {
    XR_LOGI(
        "IMUs after the body IMU: extrinsics factory prior total std {} m, {} rad; accel scale / non-orthogonality "
        "factory prior total std {}; accel bias tie std {} m/s^2 (<= 0: off)",
        imu2ExtrPriorStd_[0],
        imu2ExtrPriorStd_[1],
        imu2AccelCalPriorStd_,
        s.imu2AccelBiasTieStd);
  }
  if (s.imu2AccelBiasTieStd > 0.0) {
    addImu2AccelBiasTies(s.imu2AccelBiasTieStd);
  }

  // factory calibration priors
  if (s.imuFactorCalibInflate > 0.0) {
    addImuFactoryCalibPriors(s.imuFactorCalibInflate);
  }

  if (s.camIntrFactorCalibInflate > 0.0) {
    addCamIntrFactoryCalibPriors(s.camIntrFactorCalibInflate);
    if (verbosity_ != Muted && camIntrFactoryNonFocalInfl_ != 1.0) {
      XR_LOGI(
          "Camera intrinsics factory prior: principal point and distortion std multiplied by {}",
          camIntrFactoryNonFocalInfl_);
    }
  }

  // focal-length coupling of the two SLAM cameras (off by default)
  addCamFocalCouplingFactors(s.camFocalCoupleStd, s.camFocalCoupleRwStd);

  // stereo baseline length prior (SLAM Dunk parity, off by default)
  addCamBaselinePriors(s.camBaselinePriorStd);

  if (s.imuExtrFactorCalibInflate > 0.0) {
    addImuExtrFactoryCalibPriors(s.imuExtrFactorCalibInflate);
  }

  if (s.camExtrFactorCalibInflate > 0.0) {
    addCamExtrFactoryCalibPriors(s.camExtrFactorCalibInflate);
    if (verbosity_ != Muted && camExtrFprioRotScale_ != 1.0) {
      XR_LOGI(
          "Camera extrinsics factory prior: rotation std multiplied by {} on camera(s) {}",
          camExtrFprioRotScale_,
          camExtrFprioCam_ < 0 ? std::string("all") : std::to_string(camExtrFprioCam_));
    }
  }
}

// The key-rig positions (body IMU in the world, z up) interpolated linearly at the times of the
// fixes inside their time span, the fixes in local east / north [m] about their mean latitude and
// longitude (ellipsoidal radii of curvature), and a 2D rigid fit EN = R(theta) xy + t with weights
// 1 / acc^2 times a Cauchy weight 1 / (1 + (d / (2 acc))^2) on the fix error d, 30 reweighting
// iterations of the closed-form weighted fit. North in the world frame: R(theta)^T (0, 1).
// (the same as gps_yaw.py of the LaMAria experiments)
Vec3 SingleSessionAdapter::earthRateFromGps(const InitSettings& s) const {
  std::ifstream in(s.earthRateGps);
  XR_CHECK(in.good(), "--earth-rate-gps: cannot open {}", s.earthRateGps);
  std::string line;
  std::getline(in, line);
  std::vector<std::string> header;
  {
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
      header.push_back(item);
    }
  }
  const auto column = [&](const char* name) {
    const auto it = std::find(header.begin(), header.end(), name);
    XR_CHECK(it != header.end(), "--earth-rate-gps: no column {} in {}", name, s.earthRateGps);
    return size_t(it - header.begin());
  };
  const size_t cT = column("t_ns"), cLat = column("lat_deg"), cLon = column("lon_deg"),
               cAcc = column("acc_m");

  // key rigs in time order
  std::vector<std::pair<int64_t, Vec3>> rigs; // (time [ns], position)
  for (const int64_t j : prob_.sortedRigIndices()) {
    const auto& rig = prob_.inertialPose(j);
    rigs.emplace_back(rig.timestampUs * 1000, rig.T_bodyImu_world.value.inverse().translation());
  }
  std::sort(rigs.begin(), rigs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  XR_CHECK_GE(rigs.size(), 2);

  struct Fix {
    double lat, lon, acc;
    Vec2 xy;
  };
  std::vector<Fix> fixes;
  int numTotal = 0, numInSpan = 0;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    std::vector<std::string> v;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
      v.push_back(item);
    }
    XR_CHECK_GT(v.size(), std::max({cT, cLat, cLon, cAcc}), "--earth-rate-gps: line '{}'", line);
    numTotal++;
    const int64_t t = std::stoll(v[cT]);
    if (t < rigs.front().first || t > rigs.back().first) {
      continue;
    }
    numInSpan++;
    const double acc = std::stod(v[cAcc]);
    if (acc > s.earthRateGpsMaxAcc) {
      continue;
    }
    const auto next = std::lower_bound(
        rigs.begin(), rigs.end(), t, [](const auto& r, int64_t time) { return r.first < time; });
    Vec3 p = next->second;
    if (next->first != t) {
      const auto prev = std::prev(next);
      const double a = double(t - prev->first) / double(next->first - prev->first);
      p = prev->second + a * (next->second - prev->second);
    }
    fixes.push_back({std::stod(v[cLat]), std::stod(v[cLon]), acc, p.head<2>()});
  }
  const int n = int(fixes.size());
  XR_CHECK_GE(
      n,
      20,
      "--earth-rate-gps: only {} fixes with accuracy <= {} m in the time span of the key rigs ({} "
      "in the span, {} in {}); at least 20 are needed",
      n,
      s.earthRateGpsMaxAcc,
      numInSpan,
      numTotal,
      s.earthRateGps);

  // local east / north [m]
  double lat0 = 0.0, lon0 = 0.0;
  for (const auto& f : fixes) {
    lat0 += f.lat;
    lon0 += f.lon;
  }
  lat0 /= n;
  lon0 /= n;
  const double kDeg = M_PI / 180.0;
  const double Re = 6378137.0, e2 = 6.69437999e-3, sl = std::sin(lat0 * kDeg);
  const double Rn = Re / std::sqrt(1.0 - e2 * sl * sl);
  const double Rm = Re * (1.0 - e2) / std::pow(1.0 - e2 * sl * sl, 1.5);
  std::vector<Vec2> en(n);
  for (int i = 0; i < n; i++) {
    en[i] = Vec2(
        (fixes[i].lon - lon0) * kDeg * Rn * std::cos(lat0 * kDeg), (fixes[i].lat - lat0) * kDeg * Rm);
  }

  // robust fit
  std::vector<double> w(n), d(n);
  for (int i = 0; i < n; i++) {
    w[i] = 1.0 / (fixes[i].acc * fixes[i].acc);
  }
  double theta = 0.0;
  for (int it = 0; it < 30; it++) {
    double sw = 0.0;
    Vec2 ma = Vec2::Zero(), mb = Vec2::Zero();
    for (int i = 0; i < n; i++) {
      sw += w[i];
      ma += w[i] * fixes[i].xy;
      mb += w[i] * en[i];
    }
    ma /= sw;
    mb /= sw;
    double cross = 0.0, dot = 0.0;
    for (int i = 0; i < n; i++) {
      const Vec2 A = fixes[i].xy - ma, B = en[i] - mb;
      cross += w[i] * (A.x() * B.y() - A.y() * B.x());
      dot += w[i] * (A.x() * B.x() + A.y() * B.y());
    }
    theta = std::atan2(cross, dot);
    const double c = std::cos(theta), sn = std::sin(theta);
    for (int i = 0; i < n; i++) {
      const Vec2 A = fixes[i].xy - ma, B = en[i] - mb;
      d[i] = (B - Vec2(c * A.x() - sn * A.y(), sn * A.x() + c * A.y())).norm();
      const double sg = fixes[i].acc;
      w[i] = 1.0 / (sg * sg) / (1.0 + (d[i] / (2.0 * sg)) * (d[i] / (2.0 * sg)));
    }
  }
  // fix errors: median and 90 % (linear interpolation between order statistics)
  std::vector<double> sorted = d;
  std::sort(sorted.begin(), sorted.end());
  const auto percentile = [&](double q) {
    const double pos = q * (n - 1);
    const int lo = int(std::floor(pos)), hi = std::min(lo + 1, n - 1);
    return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
  };

  // north = R(theta)^T (0, 1) = (sin theta, cos theta)
  const double azimuth = std::atan2(std::cos(theta), std::sin(theta));
  const double kOmega = 7.292115e-5;
  const double lat = lat0 * kDeg;
  const Vec3 earthRate(
      kOmega * std::cos(lat) * std::cos(azimuth),
      kOmega * std::cos(lat) * std::sin(azimuth),
      kOmega * std::sin(lat));
  if (verbosity_ != Muted) {
    const double azDeg = azimuth / kDeg;
    const std::string change = std::isnan(s.earthRateGpsPrevAzimuthDeg)
        ? std::string("no previous pass")
        : fmt::format(
              "{:+.4f} deg against the previous pass",
              std::remainder(azDeg - s.earthRateGpsPrevAzimuthDeg, 360.0));
    XR_LOGI(
        "Earth rate from GPS: {} of {} fixes used ({} in the key rigs' time span, accuracy <= {} "
        "m; key-rig body-IMU positions), mean latitude {:.5f} deg; fix error after the fit: "
        "median {:.2f} m, 90 % {:.2f} m; north at azimuth {:+.4f} deg (atan2(y, x) in the world "
        "frame), {}; Earth rate in world coordinates ({:.6e}, {:.6e}, {:.6e}) rad/s (replaces "
        "--earth-rate-up / --earth-rate-world)",
        n,
        numTotal,
        numInSpan,
        s.earthRateGpsMaxAcc,
        lat0,
        percentile(0.5),
        percentile(0.9),
        azDeg,
        change,
        earthRate.x(),
        earthRate.y(),
        earthRate.z());
  }
  return earthRate;
}

void SingleSessionAdapter::initAllParams(const ParamInitSettings& settings) {
  // validate settings:
  constexpr int kMinNumberRigs = 5;
  const int64_t rigIndexStart = settings.rigIndexStart >= 0 ? settings.rigIndexStart : 0;
  const int64_t rigIndexEnd =
      settings.rigIndexEnd >= 0 ? settings.rigIndexEnd : numRigsInRecording_;

  XR_CHECK_GE(
      rigIndexEnd - rigIndexStart,
      kMinNumberRigs,
      "Too small problem size, requested rig range {}..{}",
      rigIndexStart,
      rigIndexEnd);

  prob_.gravityWorld_initNew({
      .radius = kDefaultGravityMagnitude,
      .vec = Vec3{0, 0, -kDefaultGravityMagnitude},
  });

  if (verbosity_ != Muted) {
    XR_LOGI("Loading rigs...");
  }
  initRigs(rigIndexStart, rigIndexEnd);

  if (settings.poseConstant || settings.velConstant || settings.omegaConstant) {
    prob_.setAllRigsConstant(settings.poseConstant, settings.velConstant, settings.omegaConstant);
  }

  initNonRigParams(settings);
}

void SingleSessionAdapter::initAllParamsInterpolatingRigPoses(
    const ParamInitSettings& settings,
    const std::vector<TimeStampInterval>& timeIntervals,
    const std::vector<int64_t>& krTimestampsUs,
    const std::vector<Sophus::SE3d>& Ts_kr_world,
    const TrajectoryBase* trajectory,
    const std::shared_ptr<GravityVariable>& gravityWorld,
    StatsValueContainer* frameDistortionStats_relRot,
    StatsValueContainer* frameDistortionStats_relTr,
    int rigWindowGrow) {
  prob_.gravityWorld_setRef(gravityWorld);

  if (verbosity_ != Muted) {
    XR_LOGI("Loading rigs with map priors...");
  }
  initRigsInterpolatingPoses(
      timeIntervals,
      krTimestampsUs,
      Ts_kr_world,
      trajectory,
      settings.velToGt,
      settings.omegaToGt,
      frameDistortionStats_relRot,
      frameDistortionStats_relTr,
      rigWindowGrow);

  if (settings.poseConstant || settings.velConstant || settings.omegaConstant) {
    prob_.setAllRigsConstant(settings.poseConstant, settings.velConstant, settings.omegaConstant);
  }

  initNonRigParams(settings);
}

void SingleSessionAdapter::initAllParamsWithGtTrajectory(
    const ParamInitSettings& settings,
    const std::vector<TimeStampInterval>& timeIntervals,
    const std::vector<int64_t>& krTimestampsUs,
    const TrajectoryBase* trajectory,
    const std::shared_ptr<GravityVariable>& gravityWorld,
    int rigWindowGrow) {
  prob_.gravityWorld_setRef(gravityWorld);

  if (verbosity_ != Muted) {
    XR_LOGI("Loading rigs with gt poses...");
  }
  initRigsFromGtTrajectory(
      timeIntervals,
      krTimestampsUs,
      trajectory,
      settings.poseToGt,
      settings.velToGt,
      settings.omegaToGt,
      rigWindowGrow);

  if (settings.poseConstant || settings.velConstant || settings.omegaConstant) {
    prob_.setAllRigsConstant(settings.poseConstant, settings.velConstant, settings.omegaConstant);
  }

  initNonRigParams(settings);
}

void SingleSessionAdapter::initAllParamsWithGtTrajectory(
    const ParamInitSettings& settings,
    const TrajectoryBase* trajectory) {
  // validate settings:
  constexpr int kMinNumberRigs = 5;
  const int64_t rigIndexStart = settings.rigIndexStart >= 0 ? settings.rigIndexStart : 0;
  const int64_t rigIndexEnd =
      settings.rigIndexEnd >= 0 ? settings.rigIndexEnd : numRigsInRecording_;

  XR_CHECK_GE(
      rigIndexEnd - rigIndexStart,
      kMinNumberRigs,
      "Too small problem size, requested rig range {}..{}",
      rigIndexStart,
      rigIndexEnd);

  // gravity from GT trajectory if and only if we use GT poses
  prob_.gravityWorld_initNew({
      .radius = kDefaultGravityMagnitude,
      .vec = settings.poseToGt ? trajectory->gravity() : Vec3{0, 0, -kDefaultGravityMagnitude},
  });

  if (verbosity_ != Muted) {
    XR_LOGI("Loading all rigs with gt poses...");
  }
  initRigsFromGtTrajectory(
      rigIndexStart,
      rigIndexEnd,
      trajectory,
      settings.poseToGt,
      settings.velToGt,
      settings.omegaToGt);

  if (settings.poseConstant || settings.velConstant || settings.omegaConstant) {
    prob_.setAllRigsConstant(settings.poseConstant, settings.velConstant, settings.omegaConstant);
  }

  initNonRigParams(settings);
}

int64_t SingleSessionAdapter::usedRecordingLengthUs() const {
  auto rigs = prob_.sortedRigIndices();
  const auto& iPoseStart = fData_.inertialPoses[matcher_.rigIndexToEvolvingStateIndex[rigs[0]]];
  const auto& iPoseEnd = fData_.inertialPoses[matcher_.rigIndexToEvolvingStateIndex[rigs.back()]];
  return iPoseEnd.timestamp_us - iPoseStart.timestamp_us;
}

SingleSessionProblem& SingleSessionAdapter::getProblem() {
  return prob_;
}

const SingleSessionProblem& SingleSessionAdapter::getProblem() const {
  return prob_;
}

} // namespace visual_inertial_ba
