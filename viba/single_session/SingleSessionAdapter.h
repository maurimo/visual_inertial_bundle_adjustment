/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <preint/PreIntegration.h>
#include <rolling_shutters/RollingShutterData.h>
#include <session_data/SessionData.h>
#include <small_thing/Optimizer.h>
#include <viba/common/StatsValueContainer.h>
#include <viba/problem/SingleSessionProblem.h>
#include <viba/single_session/Matcher.h>
#include <viba/single_session/TrajectoryBase.h>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace visual_inertial_ba {

struct TriangulationResult {
  Vec3 point;
  int numInlierObservations;
  std::vector<int64_t> inlierObservationIndices;
};

struct InitSettings;

using InertialPoseGenerator = std::function<std::tuple<SE3, Vec3, Vec3>(int64_t)>;

struct TimeStampInterval {
  int64_t fromTimestampUs;
  int64_t upToTimestampUs; // inclusive
};

// class storing the optimization problem
// a temperature series of --imu-temp-csv (RandomWalkFactors.cpp)
struct ImuTempSeries {
  std::string source; // the files
  std::vector<std::pair<int64_t, double>> samples; // (timestamp us, smoothed degC)
  size_t numRaw = 0;
  double ref = 0.0; // reference: mean of the raw samples (with a lag: of the filtered ones)
  double lagSec = 0.0;
};

class SingleSessionAdapter {
 public:
  struct ParamInitSettings {
    int64_t rigIndexStart = -1;
    int64_t rigIndexEnd = -1;
    bool poseConstant = false;
    bool velConstant = false;
    bool omegaConstant = false;
    bool poseToGt = false;
    bool velToGt = false;
    bool omegaToGt = false;

    bool camIntrConstant = false;
    bool camExtrConstant = false;
    bool imuCalibConstant = false;
    bool imuExtrConstant = false;
    bool camIntrToFactory = false;
    bool camExtrToFactory = false;
    bool imuCalibToFactory = false;
    bool imuExtrToFactory = false;

    bool estimateReadoutTime = false;
    bool estimateTimeOffset = false;

    ImuCalibrationOptions imuCalibEstimationOptions;
    ImuCalibrationOptions imuCalibSetToFactory;

    void setTrajectoryConstants(const std::string& args);
    void setTrajectoryToGt(const std::string& args);
    void setCalibConstants(const std::string& args);
    void setCalibToFactory(const std::string& args);
    void setImuCalibEstimationOptions(const std::string& args);
    void setImuCalibToFactory(const std::string& args);

    void printImuCalibOptions() const;
  };

  SingleSessionAdapter(
      SingleSessionProblem& prob,
      const SessionData& fData,
      const Matcher& matcher,
      Verbosity verbosity = Normal);

  void initAllVariablesAndFactors(
      const InitSettings& settings,
      int64_t rigIndexStart = -1,
      int64_t rigIndexEnd = -1,
      const TrajectoryBase* trajectory = nullptr);

  // Initialize all params, can specify a range of rigs
  void initAllParams(const ParamInitSettings& settings);

  // Init from a subset of rigs with determined pose. Poses of rigs not in the subset are
  // interpolated. The rigs loaded are [first - rigWindowGrow, last + rigWindowGrow].
  void initAllParamsInterpolatingRigPoses(
      const ParamInitSettings& settings,
      const std::vector<TimeStampInterval>& timeIntervals,
      const std::vector<int64_t>& krTimestampsUs,
      const std::vector<Sophus::SE3d>& Ts_kr_world,
      const TrajectoryBase* trajectory, // only to possibly set velicites to GT values
      const std::shared_ptr<GravityVariable>& gravityWorld,
      StatsValueContainer* frameDistortionStats_relRot = nullptr,
      StatsValueContainer* frameDistortionStats_relTr = nullptr,
      int rigWindowGrow = 10);

  void initAllParamsWithGtTrajectory(
      const ParamInitSettings& settings,
      const std::vector<TimeStampInterval>& timeIntervals,
      const std::vector<int64_t>& krTimestampsUs,
      const TrajectoryBase* trajectory,
      const std::shared_ptr<GravityVariable>& gravityWorld,
      int rigWindowGrow = 10);

  void initAllParamsWithGtTrajectory(
      const ParamInitSettings& settings,
      const TrajectoryBase* trajectory);

  void addVisualFactors(
      double trackingObsLossRadius,
      double trackingObsLossCutoff,
      bool optimizeDetectorBias,
      const std::string& pointParam,
      double pointFarDist);

  // express the point tracks in a host rig, see Settings::pointParam (called by addVisualFactors)
  void setPointHosts(const std::string& pointParam, double pointFarDist);

  void addInertialFactors(double imuLossRadius, double imuLossCutoff);

  // Add priors on angular velocities coming from IMU's preintegrations
  void addOmegaPriors();

  // Random-walk connecting factors
  void addAllRandomWalkFactors(
      double imuRWinflate = 1.0,
      double camIntrRWinflate = 1.0,
      double imuExtrRWinflate = 1.0,
      double camExtrRWinflate = 1.0);

  void addImuRWFactors(double imuRWweight);

  void addCamIntrinsicsRWFactors(double camIntrRWweight);

  void addImuExtrinsicsRWFactors(double imuExtrRWweight);

  void addCamExtrinsicsRWFactors(double camExtrRWweight);

  void addCamIntrFactoryCalibPriors(double stdDevInflate);

  // coupling of the focal lengths of cameras 0 and 1 (--cam-focal-couple-std,
  // --cam-focal-couple-rw-std; 0: off): a prior on the difference of their deviations from
  // factory per calibration window, and a walk on the difference of their changes between
  // consecutive windows
  void addCamFocalCouplingFactors(double coupleStdPx, double coupleRwStdPx);

  // SLAM Dunk parity (--cam-baseline-prior-std; 0: off): prior on the distance of the centres of
  // cameras 0 and 1, one per pair of extrinsics windows of the two cameras (same key rigs),
  // centred on the factory distance
  void addCamBaselinePriors(double stdM);

  void addImuFactoryCalibPriors(double stdDevInflate);

  void addCamExtrFactoryCalibPriors(double stdDevInflate);

  void addImuExtrFactoryCalibPriors(double stdDevInflate);

  int64_t usedRecordingLengthUs() const;

  void compareCalibrationVsFactory(std::map<std::string, StatsValueContainer>& allStats) const;

  static void showCalibrationCompResults(
      const std::map<std::string, StatsValueContainer>& allStats);

  int numImus() const {
    return numImus_;
  }

  int numCameras() const {
    return numCameras_;
  }

  SingleSessionProblem& getProblem();

  const SingleSessionProblem& getProblem() const;

  void generatePreintegration(std::optional<int> maybePrevRigIndex, int nextRigIndex, int imuIndex);

  int64_t regenerateAllPreintegrationsFromImuMeasurements();

  // [diagnostic, --check-preint-lin] the pre-integrations by (next rig, IMU): a copy of them, the
  // copy put back value by value (the factors hold references to the map's elements, which a
  // whole-map assignment could re-pair with other keys), and the one of a factor (null: none)
  using PreIntegrationMap = std::unordered_map<RigSensorIndices, PreIntegrationData, pair_hash>;
  PreIntegrationMap preintegrationsCopy() const {
    return recomputedPreInts_;
  }
  void restorePreintegrations(const PreIntegrationMap& saved) {
    for (auto it = recomputedPreInts_.begin(); it != recomputedPreInts_.end();) {
      it = saved.count(it->first) ? std::next(it) : recomputedPreInts_.erase(it);
    }
    for (const auto& [key, value] : saved) {
      recomputedPreInts_[key] = value;
    }
  }
  const PreIntegrationData* findPreintegration(int64_t nextRigIndex, int imuIndex) const {
    const auto it = recomputedPreInts_.find({nextRigIndex, imuIndex});
    return it == recomputedPreInts_.end() ? nullptr : &it->second;
  }

  void updateRollingShutterData();

  // Divide trajectory and points by the scale knots and set the knots back to 1 (the end of a
  // scale-knot stage, see InitSettings::scaleKnotSec)
  void applyScaleKnots();
  // the same for the yaw-drift knots (InitSettings::yawKnotSec)
  void applyYawKnots();

  // first and last observation time [us] of every point track that has observations
  std::vector<std::pair<int64_t, int64_t>> trackSpansUs() const;
  // point_id in session_observations.csv of every point track variable (the id its observations
  // were loaded with); -1 for a track without observations or with observations of different ids
  std::vector<int64_t> pointTrackInputIds() const;
  // [--sensitivity-out, factors.csv] the observations that became visual factors (the rule of
  // addVisualFactors, rows dropped by the row weight left out): point track, observing key rig,
  // camera, the observed pixel (projectionBaseRes of session_observations.csv) and the sqrtH the
  // factor's residual is whitened with (that of the file, times sqrt(row weight) where it applies,
  // divided by the --visual-kind-sigma value); kind: obs_kinds.csv (-1: unknown); loss: the loss
  // object of the factor (reprojection loss, or a family / kind copy of it)
  struct VisualObservation {
    int64_t track = -1;
    int64_t rig = -1;
    int camera = -1;
    Vec2 pixel = Vec2::Zero();
    Mat22 sqrtH = Mat22::Identity();
    int kind = -1;
    const SoftLossType* loss = nullptr;
  };
  std::vector<VisualObservation> visualObservations() const;
  // [--sensitivity-groups-ext] the diagonal inertial weighting an IMU index's factors got, as
  // SingleSessionProblem::inertialInformation applies it (the extra one for imuIndex > 0 when set;
  // nullopt: not diagonal)
  std::optional<InertialDiagSigmas> inertialDiagSigmasOf(int imuIndex) const {
    if (!inertialDiagSigmas_.has_value()) {
      return std::nullopt;
    }
    if (imuIndex > 0 && inertialDiagSigmasExtra_.has_value()) {
      return inertialDiagSigmasExtra_;
    }
    return inertialDiagSigmas_;
  }

  // Control points (--control-points, docs/control_points.md): landmarks with a prior on their
  // world position, kept in world coordinates with all their observations at the used key rigs
  struct ControlPoint {
    int64_t pointId = 0;
    std::string name;
    Vec3 xyz = Vec3::Zero(); // surveyed position (nan: no value on that axis)
    Vec3 sigma = Vec3::Zero(); // with --control-points-sigma-infl (nan: no value)
    int64_t varIndex = -1; // point track variable (-1: none yet)
    bool fromSurvey = false; // started at the surveyed position (triangulation failed)
  };
  const std::vector<ControlPoint>& controlPoints() const {
    return controlPoints_;
  }
  bool isControlPointVar(int64_t ptVarIndex) const {
    return ptVarIndex < int64_t(isControlPointVar_.size()) && isControlPointVar_[ptVarIndex];
  }
  // point variables of the control points that started at the surveyed position (left out of the
  // point refinement: their observations alone may not hold them)
  std::unordered_set<const small_thing::VarBase*> controlPointVarsFromSurvey() const;
  // one summary line on stdout (when: a label): number of control landmarks, rms and max of the
  // prior residual [m] horizontal / vertical, rms reprojection error of their observations [px],
  // cost of their priors and of their observations and their shares of the optimizer's total cost
  void logControlPointsSummary(small_thing::Optimizer& opt, const std::string& when) const;
  // point_id,name,x,y,z,dx,dy,dz,n_obs,reproj_rms_px: estimated world position, estimated minus
  // surveyed (nan: no survey value), observations in the problem, their rms reprojection error
  void saveControlPointsFit(const std::filesystem::path& path) const;
  // each control point in the body frame of the rig of its middle observation (rig, point), and
  // back to world coordinates from those rigs' current poses (a trajectory correction, eg the
  // loop-closure pose graph's, carries them along as it does hosted points)
  std::vector<std::pair<int64_t, Vec3>> controlPointsInAnchorRigs() const;
  void controlPointsFromAnchorRigs(const std::vector<std::pair<int64_t, Vec3>>& inRigs);

 private:
  using RigSensorToIndex = std::unordered_map<RigSensorIndices, int64_t, pair_hash>;

  struct Range;
  struct KeyRigInitRef;

  // grow up, stopping if there is no odometry connection
  int64_t growUp(int64_t rigIndex, int rigWindowGrow) const;

  // grow down, stopping if there is no odometry connection
  int64_t growDown(int64_t rigIndex, int rigWindowGrow) const;

  // return true if there is a missin odometry edge in the interval
  bool anyBreakInRange(int64_t a, int64_t b) const;

  KeyRigInitRef computeKeyRigInitRef(
      const std::vector<TimeStampInterval>& timeIntervals,
      const std::vector<int64_t>& krTimestampsUs,
      int rigWindowGrow);

  void initRigsFromGtTrajectory(
      const std::vector<Range>& ranges,
      const TrajectoryBase* trajectory,
      bool poseToGt,
      bool velToGt,
      bool omegaToGt);

  void initNonRigParams(const ParamInitSettings& settings);

  // --earth-rate-gps: the Earth's angular velocity in world coordinates from the GPS fixes and the
  // current key-rig positions (logged; fails with fewer than 20 usable fixes)
  Vec3 earthRateFromGps(const InitSettings& s) const;

  void initRigs(int64_t rigIndexStart, int64_t rigIndexEnd);

  void initRigsInterpolatingPoses(
      const std::vector<TimeStampInterval>& timeIntervals,
      const std::vector<int64_t>& krTimestampsUs,
      const std::vector<SE3>& Ts_kr_world,
      const TrajectoryBase* trajectory,
      bool velToGt,
      bool omegaToGt,
      StatsValueContainer* frameDistortionStats_relRot,
      StatsValueContainer* frameDistortionStats_relTr,
      int rigWindowGrow);

  double walkedDistance(int startFrame, int finalFrame);

  void initRigsFromGtTrajectory(
      int64_t rigIndexStart,
      int64_t rigIndexEnd,
      const TrajectoryBase* trajectory,
      bool poseToGt,
      bool velToGt,
      bool omegaToGt);

  void initRigsFromGtTrajectory(
      const std::vector<TimeStampInterval>& timeIntervals,
      const std::vector<int64_t>& krTimestampsUs,
      const TrajectoryBase* trajectory,
      bool poseToGt,
      bool velToGt,
      bool omegaToGt,
      int rigWindowGrow);

  template <typename LossType>
  void refineTriangulationResult(
      TriangulationResult& result,
      const std::vector<int64_t>& obsIndices,
      double outlierThreshold,
      bool skipOutliers,
      int maxNumIterations,
      const LossType& loss);

  // minInliers < 0: triangMinInliers_ (the observations needed, and the inliers kept)
  std::optional<TriangulationResult> triangulatePoint(
      const std::vector<int64_t>& obsIndices,
      int seed,
      int minInliers = -1);

  void initPointsFromObservations();

  // where a triangulated point is, seen from the cameras of the given observations: its lowest
  // elevation above the horizon [rad], its smallest distance, and the largest distance of a camera
  // from the first one (at least half the largest distance between two cameras)
  struct SkyMeasure {
    double minElevationRad;
    double minDist;
    double baseline;
  };
  SkyMeasure skyMeasure(const Vec3& pointWorld, const std::vector<int64_t>& obsIndices) const;

  void initCamIntrinsics(
      bool constant,
      bool estimateReadoutTime,
      bool estimateTimeOffset,
      bool useFactory);

  void initCamExtrinsics(bool constant, bool useFactory);

  void initImuCalibs(
      bool constant,
      bool useFactory,
      const ImuCalibrationOptions& argImuCalibEstimationOptions,
      const ImuCalibrationOptions& argImuCalibSetToFactor);

  void initImuExtrinsics(bool constant, bool useFactory);

  // returns a list [a1, a2, a3, ..., aZ] so that [aI..a{I+1}) is a list of rig indices
  // notice: not all rig indices in [aI..a{I+1}) might exist in the SingleSessionProblem
  std::vector<int64_t> rigWindowsOfTimeLengthAtMost(double maxTimeLengthSec);

  void filterPointObservations(
      std::vector<int64_t>& filteredObsIndices,
      const std::vector<int64_t>& obsIndices);

  std::map<int64_t, double> computeLogScalings(
      const std::vector<int64_t>& krTimestampsUs,
      const std::vector<SE3>& Ts_kr_world,
      std::vector<int> rigIndices);

  static double scalingAtTimestamp(const std::map<int64_t, double>& logScalings, int64_t timestamp);

  // rolling shutter methods
  void initRollingShutterData(
      const std::unordered_map<int64_t, double>& rigToMaxCameraReadoutTimeSec,
      const std::vector<ImuMeasurement>& imu0Measurements);

  // data
  Verbosity verbosity_;

  // all problem variables
  SingleSessionProblem& prob_;

  // single session data
  const SessionData& fData_;
  const Matcher& matcher_;
  ImuCalibrationOptions imuCalibEstimationOptions;
  ImuCalibrationJacobianIndices imuCalibJacobianIndices;
  const int numRigsInRecording_;
  const int numCameras_;
  const int numImus_;

  // persisted preintegrations (combined, or recomputed)
  std::unordered_map<RigSensorIndices, PreIntegrationData, pair_hash> recomputedPreInts_;

  // --earth-rate-gps given: applyYawKnots also logs the largest yaw the knots put into the
  // trajectory since the pass start (from the sums of their rates in yawKnotsPassSum_)
  bool earthRateGps_ = false;
  std::vector<double> yawKnotsPassSum_;

  // pointer to tracking point observations
  std::vector<std::vector<int64_t>> pointTrackObservations_;

  // Parasitic light row time (see InitSettings::plsScale): the observations with a known exposure
  // get a time against their frame, kept in the problem (addObservationTimeShift) and computed
  // again from the current estimates whenever the rolling-shutter data are (plsUpdate).
  struct PlsObservation {
    double* shiftSec;
    int64_t rigIndex;
    int cameraIndex;
    int64_t pointIndex;
    Vec2 pixel;
    double exposureSec;
    int kind; // 0: corner track, 1: photometric patch
  };
  void plsInit(const InitSettings& s);
  double plsExposureSec(int cameraIndex, int64_t timestampUs) const;
  double plsTimeSpanSec() const;
  int64_t plsNeededHalfIntervalUs() const;
  void plsUpdate();
  bool plsOn_ = false;
  double plsScale_ = 0.0;
  double plsEps_ = 0.0;
  double plsT0Sec_ = 0.0;
  double plsRowSec_ = 0.0;
  double plsSmearPx_[2] = {0.0, 0.0};
  std::vector<std::vector<std::pair<int64_t, double>>> plsExposure_; // per camera: (us, s)
  std::vector<int8_t> plsKinds_; // per row of the observations (empty: unknown)
  std::vector<PlsObservation> plsObs_;
  int plsUpdates_ = 0;

  // sky points (see InitSettings), set by initAllVariablesAndFactors
  double skyMinElevationDeg_ = 5.0;
  double skyMinDist_ = 0.0;
  double skyMinDistOverBaseline_ = 0.0;
  double camExtrRWRotInfl_ = 1.0;
  double camExtrRWPosInfl_ = 1.0;
  int camExtrRWCam_ = -1;
  double camExtrFprioRotScale_ = 1.0;
  bool calibWindowFixedGrid_ = false;
  double imuCalibWindowSec_ = 5.0; // --imu-calib-window-sec (1211k): IMU calibration windows only
  double camCalibWindowSec_ = 5.0; // --cam-calib-window-sec (1211o): camera intrinsics / extrinsics windows
  // --cam-focal-fprio-scale-cam / --cam-focal-rw-scale-cam (1211o): per camera, multipliers of the focal-length
  // factory prior std and walk std (1 for the cameras not listed)
  std::vector<double> camFocalFprioScale_, camFocalRwScale_;
  void camFocalScaleInit(const InitSettings& s);
  // --point-init-csv (1211o): point id -> world start position (empty: off)
  std::unordered_map<int64_t, Vec3> pointInitById_;
  std::string pointInitCsv_;
  void pointInitRead(const InitSettings& s);
  double camRigRotStd_ = 0.0;
  double camFocalRwStd_ = 0.0;
  double camFocalTempStd_ = 0.0, camFocalTempLagSec_ = 0.0; // --cam-focal-temp-std / -lag-sec
  // --cam-intr-dc-*: per camera (empty: off) the intrinsics indices walked, their walk std per sqrt(s) and total
  // prior std in parameter units
  std::vector<std::vector<std::tuple<int, double, double>>> camIntrDc_;
  void camIntrDcInit(const InitSettings& s);
  // --cam-pp-temp-std / --cam-ps-temp-std / --cam-extr-temp-std (2026-12-11): K prior sqrtH per camera (intrinsics,
  // 8 components; empty: off) and of the one extrinsics camera (camExtrTempCamIdx_ < 0: off)
  double imuExtrRwRotInfl_ = 1.0; // --imu-extr-rw-rot-infl
  std::vector<Vec<8>> camIntrTempSqrtH_;
  std::vector<bool> camIntrTempCamOn_;
  int camExtrTempCamIdx_ = -1;
  Vec6 camExtrTempSqrtH_ = Vec6::Zero();
  void camThermalGroupsInit(const InitSettings& s);
  bool camThermalGroupsOn() const { return !camIntrTempSqrtH_.empty() || camExtrTempCamIdx_ >= 0; }
  void camThermalVarsInit(); // the problem's K variables (once per pass)
  double camLagTempAt(int64_t timestampUs) const; // T_lag (the --cam-focal-temp-lag-sec series)
  ImuTempSeries camFocalTempSeries_; // the default series, low-passed with camFocalTempLagSec_
  // --cam-extr-fem (2026-12-11): camera index (-1: off), covariances, scales; anchor options (negative: unchanged)
  double omegaPriorHalfMs_ = 0.0, omegaPriorBiasStd_ = 1e-3, omegaPriorStdScale_ = 1.0; // --omega-prior-*
  bool omegaPriorLinear_ = false;
  std::vector<bool> omegaPriorImu_; // --omega-prior-imus (empty: all)
  double imu2GyroTempSlopeStd_ = -1.0, imu2GyroBiasRwInfl_ = 1.0;
  std::vector<std::tuple<int, Vec3, double>> imuGyroTempSlopePrior_; // --imu-gyro-temp-slope-prior
  std::vector<double> imu2RwGroupInfl_; // --imu2-rw-group-infl (empty: off)
  int camExtrFemCam_ = -1;
  bool camExtrFemRotOnly_ = false; // --cam-extr-fem-rot-only
  int camExtrAnchorCam_ = -1; // --cam-extr-anchor-cam (-1: every camera but the FEM one)
  bool camExtrIsAnchor(int camIndex) const {
    return camExtrAnchorCam_ >= 0 ? camIndex == camExtrAnchorCam_ : (camExtrFemCam_ >= 0 && camIndex != camExtrFemCam_);
  }
  Mat66 camExtrFemCovPrior_ = Mat66::Zero(), camExtrFemCovWalk_ = Mat66::Zero();
  double camExtrFemPriorScale_ = 1.0, camExtrFemRwScale_ = 1.0;
  Vec2 camExtrAnchorPriorStd_ = Vec2::Constant(-1.0), camExtrAnchorRwStd_ = Vec2::Constant(-1.0);
  void camExtrFemInit(const InitSettings& s);
  int camExtrFprioCam_ = -1;
  std::string trackingObsLoss_ = "huber";
  double trackingObsLossScale_ = 1.04;
  bool trackingObsLossAdaptive_ = false;
  double trackingObsLossAdaptiveMin_ = 1.04;
  double trackingObsLossAdaptiveMax_ = 2.6;
  // --visual-family-csv: point_id -> family, and one loss per family value (the reprojection loss with weight =
  // family; kept for the adapter's lifetime, the factors hold references)
  std::unordered_map<int64_t, double> visualFamily_;
  bool visualFamilyScaleWhitened_ = false;
  bool trackingObsLossAdaptiveFromEnd_ = false;
  double adaptiveEndMedian_ = -1.0; // set by setAdaptiveEndMedian at a pass end (--tracking-obs-loss-adaptive-from-end)

 public:
  bool adaptiveFromEnd() const {
    return trackingObsLossAdaptiveFromEnd_ && trackingObsLossAdaptive_;
  }
  // which residual the end-of-pass median uses: 0 whitened (sqrtH r), 1 raw (--visual-family-csv)
  int adaptiveEndResidualKind() const {
    return (!visualFamily_.empty() && !visualFamilyScaleWhitened_) ? 1 : 0;
  }
  void setAdaptiveEndMedian(double med) {
    adaptiveEndMedian_ = med;
  }

 private:
  std::map<double, std::unique_ptr<SoftLossType>> visualFamilyLosses_;
  double triangInlierPx_ = 2.5;
  int triangMinInliers_ = 3;
  double tieGatePx_ = 0.0;
  double camIntrFactoryNonFocalInfl_ = 1.0;
  std::vector<int> camIntrFactoryFreeIdx_;
  double camIntrFactoryFreeInfl_ = 1.0; // (1213b) --cam-intr-fprio-free-infl
  std::vector<std::string> camIntrFactoryFreeCam_; // (1212a) empty: every camera
  bool fprioFirstWindowOnly_ = false; // (1213a) --fprio-first-window-only
  // (1214a) --point-cam-offset-*: std [px] photometric / corner (0: off), cameras allowed (empty: all)
  double pointCamOffsetStdPx_ = 0.0;
  double pointCamOffsetStdCornerPx_ = 0.0;
  std::vector<int> pointCamOffsetCams_;
  double visualRowWeightBelow_ = -1.0;
  double visualRowWeight_ = 1.0;
  // --visual-kind-weight / -sigma / -loss-scale (1211j): value per observation kind and camera
  struct VisualKindSpec {
    std::string text; // as given (empty: off)
    std::map<int, double> byKind;
    std::map<std::pair<int, int>, double> byKindCam;
    double at(int kind, int cam) const {
      if (const auto it = byKindCam.find({kind, cam}); it != byKindCam.end()) {
        return it->second;
      }
      if (const auto it = byKind.find(kind); it != byKind.end()) {
        return it->second;
      }
      return 1.0;
    }
  };
  VisualKindSpec visualKindWeight_, visualKindSigma_, visualKindLossScale_;
  // copies of the diagonal inertial weighting given to the problem (--inertial-diag-sigmas[-extra])
  std::optional<InertialDiagSigmas> inertialDiagSigmas_, inertialDiagSigmasExtra_;
  bool visualKindOn() const {
    return !visualKindWeight_.text.empty() || !visualKindSigma_.text.empty() ||
        !visualKindLossScale_.text.empty();
  }
  void visualKindInit(const InitSettings& s);
  // the three values of an observation (1 for control points and with the options off)
  void visualKindValues(size_t obsIndex, size_t ptVarIndex, int cam, double& w, double& sigma, double& lossScale)
      const;
  // the loss copies of (family, weight, loss scale) with weight or loss scale != 1 (set like the
  // family losses at the end of addVisualFactors)
  std::map<std::tuple<double, double, double>, std::unique_ptr<SoftLossType>> visualKindLosses_;
  // the loss object an observation's factor uses (the rule of addVisualFactors)
  const SoftLossType* visualLossOf(int64_t pointId, double w, double lossScale) const;
  // IMU temperature (branch imu_thermal): the default series (camera walks, imuTempAt(t)) and one
  // series per IMU (its own 'label=path' series or a copy of the default one, then its lag)
  ImuTempSeries imuTempDefault_;
  std::vector<ImuTempSeries> imuTempOfImu_; // per IMU (SLAM IMU index)
  Vec4 imuTempSlopeStd_ = Vec4::Zero(), imuTempQuadStd_ = Vec4::Zero(), imuTempRwVar_ = Vec4::Zero();
  double imuTempRwPow_ = 1.0;
  std::vector<double> camTempRwVar_, imuRwGroupInfl_, camIntrRwGroupInfl_, camExtrRwGroupInfl_;
  void imuTempInit(const InitSettings& s);
  double imuTempAt(int64_t timestampUs) const; // default series
  double imuTempAt(int64_t timestampUs, int imuIndex) const; // series of the IMU
  // --imu-extr-parent-cam: resolves the list (indices or labels) into the problem's parent camera
  // of every IMU (SingleSessionProblem::imuExtrParentCam_set) and logs the form used; before the
  // IMU extrinsics are initialized
  void imuExtrParentCamInit(const InitSettings& s);
  // control points: read the file (initAllVariablesAndFactors), make the landmark of a listed
  // id (initPointsFromObservations: all the observations at used key rigs, start triangulated or
  // at the survey), add the priors (after the visual factors, the points in world coordinates)
  void controlPointsRead(const InitSettings& s);
  void controlPointInit(ControlPoint& cp, const std::vector<int64_t>& obsIndices, int seed);
  void controlPointsCheckAndLog();
  void controlPointsAddPriors();
  // reprojection errors [px] of the observations of a point track (projection failures skipped)
  std::vector<double> pointReprojErrorsPx(int64_t ptVarIndex) const;
  std::vector<ControlPoint> controlPoints_;
  std::unordered_map<int64_t, size_t> controlPointById_;
  std::vector<bool> isControlPointVar_;
  // clipped IMU samples (see InitSettings::imuClipAccel), set by imuClipInit: per IMU, the sorted
  // indices into fData_.allImuMeasurements of the samples with a clipped accelerometer / gyro axis
  // (raw readings); empty vectors: no check
  std::vector<std::vector<int64_t>> imuClippedAccel_, imuClippedGyro_;
  std::vector<bool> imuClipChecked_; // per IMU: a range was given
  double imuClipInfl_ = 1.0;
  // --imu-secondary-accel-main-gyro: per IMU (index >= 1) the hybrid sample series: the body IMU's samples with the
  // accelerometer replaced by this IMU's, linearly interpolated onto the body IMU's time stamps (built on first use)
  bool imuSecondaryAccelMainGyro_ = false;
  bool imuSecondaryAccelTime_ = false; // --imu-secondary-accel-time
  bool imuHybridLegacyResample_ = false; // --imu-hybrid-legacy-resample
  // two-IMU ladder (2026-12-10, default off): --imu2-extr-prior-std, --imu2-accel-cal-prior-std, --imu2-accel-bias-tie-std
  Vec2 imu2ExtrPriorStd_ = Vec2::Constant(-1.0);
  double imu2AccelCalPriorStd_ = -1.0;
  void addImu2AccelBiasTies(double stdMSec2Per5s); // (1211k) std per 5 s of IMU windows
  std::vector<std::vector<ImuMeasurement>> imuHybridMeas_;
  const std::vector<ImuMeasurement>& imuHybridMeasurements(int imuIndex);
  void imuClipInit(const InitSettings& s);
  // segment breaks (InitSettings::segmentBreaks): read and put into the problem (before the knots
  // and the inertial factors), then their junction factors (after the knots)
  struct SegmentBreak {
    int64_t rigA, rigD;
    Mat<4, 4> loopCov; // (x, y, z [m], psi [rad])
  };
  std::vector<SegmentBreak> segmentBreaks_;
  void segmentBreaksInit(const InitSettings& s);
  void addSegmentJunctions(const InitSettings& s);

  friend class T3MapAdapter;
};

} // namespace visual_inertial_ba
