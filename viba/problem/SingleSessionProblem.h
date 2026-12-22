/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <camera_model/CameraModelParam.h>
#include <imu_model/ImuCalibParam.h>
#include <preint/PreIntegration.h>
#include <rolling_shutters/RollingShutterData.h>
#include <small_thing/Optimizer.h>
#include <viba/common/Constants.h>
#include <viba/problem/ControlPointPrior.h>
#include <viba/problem/LoopBundle.h>
#include <viba/problem/Types.h>
#include <viba/problem/YawDrift.h>
#include <cmath>
#include <deque>
#include <iosfwd>
#include <optional>
#include <tuple>

namespace visual_inertial_ba {

using small_thing::isNull;
using small_thing::NullRef;

using pair_hash = small_thing::pair_hash;

// Diagonal weighting of the inertial factors (--inertial-diag-sigmas). The error of an inertial
// factor is the 9-vector (rotation [rad], velocity [m/s], position [m]); with this set
// (SingleSessionProblem::setInertialDiagSigmas), the information matrix of every inertial factor
// added afterwards is diagonal, built from the time span dt [s] between its two key rigs, instead
// of the inverse of the preintegration covariance.
struct InertialDiagSigmas {
  double gyro = 0.0; // g [rad / sqrt(s)]
  double accel = 0.0; // a [m/s / sqrt(s)]
  double rotFloor = 1e-4; // [rad]
  double posFloor = 1e-3; // [m]

  // sigmas of the rotation, velocity and position blocks
  Vec3 sigmas(double dtSec) const {
    const double sqrtDt = std::sqrt(dtSec);
    return Vec3(
        gyro * sqrtDt + rotFloor, accel * sqrtDt, 0.5 * accel * sqrtDt * dtSec + posFloor);
  }
};

struct InertialPoseVariables {
  small_thing::Variable<SE3> T_bodyImu_world;
  small_thing::Variable<Vec3> vel_world;
  small_thing::Variable<Vec3> omega; // angular velocity (in bodyImu's reference frame)
  int64_t timestampUs = -1;
};

// used for window of rigs sharing the same calibration params
template <typename D>
struct GroupedCalibrationVariable {
  small_thing::Variable<D> var;
  int64_t averageTimestampUs = -1;
  int64_t prevVarIndex = -1;
  int sensorIndex = -1;
};

using PointVariable = small_thing::Variable<Vec3>;

// How a point-track variable is expressed, see VisualFactorRelative.h
struct PointHost {
  int64_t rigIndex = -1; // host rig; -1: the variable is the world position
  // (u, v, inverse depth) about R0's third axis, instead of a position in the host
  bool inverseDepth = false;
  Mat33 R0 = Mat33::Identity();
};
using Point2DVariable = small_thing::Variable<Vec2>;
using CameraModelVariable = GroupedCalibrationVariable<CameraModelParam>;
using ExtrinsicsVariable = GroupedCalibrationVariable<SE3>;
using ImuCalibrationVariable = GroupedCalibrationVariable<ImuCalibParam>;
using GravityData = small_thing::S2;
using GravityVariable = small_thing::Variable<GravityData>;

using SoftLossType = small_thing::HuberCutoffOrCauchyLoss;

enum Verbosity { Muted, Normal, Verbose };

// class storing the optimization problem
// --pass-carry (build_parity 2026-12-10, default off; a bug fix meant to become the default): the problem-level
// variables that the pass input files (trajectory, online calibration) do not hold, handed from one pass to the next
// in memory as starting values: gravity knots, IMU thermal-curve coefficients, scale knots, detector biases. Without
// it they restart at their nominal values every pass (the thermal coefficients at 0 although the per-window
// calibration carries the trend: IMU walk cost ~1e8 at each pass start with the 1e-6 walk groups).
struct PassCarry {
  bool on = false;
  std::vector<Vec3> gravityKnots;
  std::vector<Vec<24>> imuThermal;
  std::vector<Vec<1>> scaleKnots;
  std::vector<Vec2> detectorBiases;
  std::vector<Vec3> camRigRot; // (empty or one value)
};
extern PassCarry gPassCarry;
// --imu-temp-init / --gravity-knot-init-mag (build_parity 2026-12-10, default off): start values (priors unchanged) of
// IMU 0's thermal-curve coefficients (24 values, the order of the coefficient vector) and of the gravity knots'
// magnitude, eg another estimator's state (par/sd2viba_state.py). --pass-carry takes precedence from pass 2 on.
struct InitStartValues {
  std::vector<double> imuThermal;
  double gravityMag = -1.0;
};
extern InitStartValues gInitStart;
// --cam-focal-temp-std (build_parity 2026-12-11, default off): the thermal focal coefficients k_cam [px/degC] of the
// last pass, start values of the next one (always carried while the option is on, independent of --pass-carry)
extern std::vector<double> gCamFocalTempCarry;
// (2026-12-11) thermal calibration groups: carried K of --cam-pp-temp-std / --cam-ps-temp-std (per camera, 8: cx, cy,
// p0, p1, s0..s3) and of --cam-extr-temp-std (one camera, SE3 tangent: translation, rotation)
extern std::vector<Vec<8>> gCamIntrTempCarry;
extern std::vector<Vec6> gCamExtrTempCarry;
class SingleSessionProblem;
void reportCamThermalGroups(const SingleSessionProblem& problem); // ThermalGroupFactors.cpp

// --omega-prior-half-ms (build_parity 2026-12-11): an IMU's raw signals smoothed about a time t. Each sample holds
// over the period ending at its stamp minus the time offset (enumIntegrationSteps' convention); the window
// [t - half, t + half] averages that piecewise-constant signal (mean, weights = overlap) or fits a line to the
// interval centres with the same weights (linear: value at t). Rates: the slope of that weighted fit.
struct SmoothedRawImu {
  Vec3 gyroAvg = Vec3::Zero(), gyroRate = Vec3::Zero(), accelAvg = Vec3::Zero(), accelRate = Vec3::Zero();
  double gyroSpanSec = 0.0; // the covered length of the window (gyro)
  int numGyro = 0; // samples touching the window (gyro)
};
SmoothedRawImu smoothRawImuAt(
    const std::vector<ImuMeasurement>& meas,
    int64_t tUs,
    double dtReferenceGyroSec,
    double dtReferenceAccelSec,
    double halfSec,
    bool linear);
// the compensated gyro [IMU axes] of a smoothed raw signal with a calibration, and its Jacobian wrt the calibration
// tangent (ImuCalibParam::boxPlus; 3 x errorStateSize, may be null)
Vec3 compensatedSmoothedGyro(const ImuCalibParam& calib, const SmoothedRawImu& raw, MatX* calibJacobian);

class SingleSessionProblem {
 public:
  using RigSensorToIndex = std::unordered_map<RigSensorIndices, int64_t, pair_hash>;

  explicit SingleSessionProblem(small_thing::Optimizer& opt, Verbosity verbosity = Normal);

  // set all rigs to constant
  void setAllRigsConstant(bool constPose = true, bool constLinVel = true, bool constAngVel = true);

  // add visual factor
  // (1214a) pointCamOffset (optional, --point-cam-offset-std-px): a 2-D variable added to the projection,
  // residual sqrtH (proj + b - obs)
  void addVisualFactor(
      int64_t rigIndex,
      int64_t cameraIndex,
      PointVariable& pointTrackVar,
      const Vec2& projBaseRes,
      const Mat22& sqrtH_BaseRes,
      const SoftLossType& reprojErrorLoss,
      const double* timeShiftSec = nullptr,
      Point2DVariable* pointCamOffset = nullptr);

  // timeShiftSec (optional, see addObservationTimeShift): the observation was taken that much
  // later than the frame (on top of the row time and time offset of the camera, if any); the
  // rolling-shutter factors are then used, which need the rig's RollingShutterData.
  // add visual factor for a point track given by index: the factor is chosen from the way the
  // track is expressed (world coordinates, or in a host rig, see pointTrack_setHost)
  void addVisualFactor(
      int64_t rigIndex,
      int64_t cameraIndex,
      int64_t pointTrackIndex,
      const Vec2& projBaseRes,
      const Mat22& sqrtH_BaseRes,
      const SoftLossType& reprojErrorLoss,
      const double* timeShiftSec = nullptr,
      Point2DVariable* pointCamOffset = nullptr);

  // (1214a) --point-cam-offset-std-px: per-(point, camera) constant image offsets b [px, image axes of the camera],
  // added to the projection of every observation of the point in that camera (addVisualFactor's pointCamOffset),
  // each with a zero-mean prior b / sigmaPx (2 rows, no robust loss). Start value 0. The variables are eliminated in
  // their own elimination range before the points (registerPointCamOffsetVariables).
  struct PointCamOffsetInfo {
    int64_t trackIndex = -1;
    int cameraIndex = -1;
    int kind = 1; // 0 corner, 1 photometric (the (point, camera)'s first observation)
    double sigmaPx = 0.0;
    int64_t numRows = 0;
  };
  int64_t pointCamOffset_addNew(int64_t trackIndex, int cameraIndex, int kind, double sigmaPx);
  Point2DVariable& pointCamOffset(int64_t i) {
    return pointCamOffsets_.at(i);
  }
  PointCamOffsetInfo& pointCamOffsetInfo(int64_t i) {
    return pointCamOffsetInfo_.at(i);
  }
  int64_t numPointCamOffsets() const {
    return int64_t(pointCamOffsets_.size());
  }
  void registerPointCamOffsetVariables();
  // one csv row per offset: point_id,camera,kind,n_rows,sigma_px,bu,bv; returns the number of rows
  int64_t writePointCamOffsets(const std::vector<int64_t>& trackPointId, std::ostream& os) const;
  // log: count, rms per axis per camera and kind, mean vector per camera, prior cost
  void logPointCamOffsets(const std::string& label) const;

  // add visual factor, with image detector bias
  void addVisualFactorWithBias(
      int64_t rigIndex,
      int64_t cameraIndex,
      PointVariable& pointTrackVar,
      Point2DVariable& detectorBias,
      const Vec2& projBaseRes,
      const Mat22& sqrtH_BaseRes,
      const SoftLossType& reprojErrorLoss);

  // util, print variables describing detector biases
  static void printDetectorBiases(
      const std::string& label,
      const std::vector<Point2DVariable>& vars);

  // print detector biases for observations in this tracking problem
  void printDetectorBiases(const std::string& label);

  // adds an inertial factor; sigmaInfl != 1 divides its information matrix by sigmaInfl^2 (eg an
  // interval with clipped IMU samples, see InitSettings::imuClipAccel)
  void addInertialFactor(
      int64_t prevRigIndex,
      int64_t nextRigIndex,
      int imuIndex,
      const PreIntegrationData& preintegrationData,
      const SoftLossType& imuErrorLoss,
      double sigmaInfl = 1.0);

  // Diagonal weighting of the inertial factors (see InertialDiagSigmas); set before adding the
  // inertial factors
  void setInertialDiagSigmas(const InertialDiagSigmas& sigmas) {
    inertialDiagSigmas_ = sigmas;
  }
  // --inertial-diag-sigmas-extra: the diagonal weighting of the IMUs after the body IMU (imuIndex > 0)
  void setInertialDiagSigmasExtra(const InertialDiagSigmas& sigmas) {
    inertialDiagSigmasExtra_ = sigmas;
  }
  // information matrix of an inertial factor of time span dtSec: the inverse of the preintegration
  // covariance, or the diagonal one of setInertialDiagSigmas (used by every inertial factor variant)
  Mat99 inertialInformation(const PreIntegrationData& preintegrationData, double dtSec, int imuIndex = 0) const;

  // add a prior on omega (angular velocity)
  void addOmegaPriorFactor(int64_t rigIndex, int imuIndex, const Vec3& omegaRadSec_Imu);
  // --omega-prior-half-ms (build_parity 2026-12-11, default off): prior on the rig omega from this IMU's raw samples
  // smoothed about the rig time (smoothRawImuAt), compensated with the IMU's CALIBRATION VARIABLE of that rig (bias,
  // scale, non-orthogonality, g-sensitivity, ...: consistent within a pass), residual (R_Imu_Body omega - g_comp) /
  // sigma in the IMU's axes (sigma per axis)
  void addOmegaPriorCalibFactor(int64_t rigIndex, int imuIndex, const SmoothedRawImu& raw, const Vec3& sigma);

  // random walk, imu calib
  // dT, dT2: change of the temperature (and of its square, both relative to the reference temperature)
  // between the two calibration windows; they enter only when the thermal curves are on (imuThermal_init):
  // the residual is then (next - prev - dT * slope1 - dT2 * slope2) in tangent coordinates
  void addImuCalibRWFactor(
      int64_t calibPrevIndex,
      int64_t calibNextIndex,
      const VecX& diagSqrtH,
      double dT = 0.0,
      double dT2 = 0.0);

  // IMU temperature -> calibration curves (Settings::imuTempSlopeStd): one variable of 24
  // coefficients per IMU (used by the walk of that IMU's calibration), [linear | quadratic] x [gyro
  // bias, accel bias, gyro inverse scale, accel inverse scale] (3 each), with a zero-mean prior of
  // sqrt-information priorSqrtH (call before the RW factors)
  static constexpr int kImuThermalDim = 24;
  // mask: 1 for the estimated coefficients, 0 for those held at 0 (not coupled to the walk)
  // --pass-carry: copy the problem-level variables into gPassCarry (at the end of a pass)
  void passCarrySave() const;
  // priorSqrtHOther (optional, 2026-12-11 --imu2-gyro-temp-slope-std): the prior of the IMUs after the body IMU
  void imuThermal_init(
      int numImus,
      const Vec<kImuThermalDim>& priorSqrtH,
      const Vec<kImuThermalDim>& mask,
      const Vec<kImuThermalDim>* priorSqrtHOther = nullptr);
  // (2026-12-11, --imu-gyro-temp-slope-prior; ThermalGroupFactors.cpp) prior (slope - mean) / std on the gyro-bias
  // linear thermal coefficients (indices 0..2) of IMU imuIndex (after imuThermal_init)
  void addImuThermalGyroSlopePrior(int imuIndex, const Vec3& mean, double stdDev);
  // (2026-12-11) final costs per IMU of the IMU-calibration walks and of the --omega-prior-half-ms priors
  std::vector<double> imuWalkCostPerImu(int numImus) const;
  std::vector<double> omegaPriorCostPerImu(int numImus) const;
  bool imuThermalOn() const {
    return !imuThermalCoeffs_.empty();
  }
  int numImuThermal() const {
    return imuThermalCoeffs_.size();
  }
  const Vec<kImuThermalDim>& imuThermalCoeffs(int imuIndex) const {
    return imuThermalCoeffs_.at(imuIndex).value;
  }

  // random walk, camera intrinsics
  void addCamIntrRWFactor(int64_t calibPrevIndex, int64_t calibNextIndex, const VecX& diagSqrtH);

  // random walk, imu extrinsics
  void addImuExtrRWFactor(int64_t calibPrevIndex, int64_t calibNextIndex, const Vec6& diagSqrtH);

  // random walk, camera extrinsics
  void addCamExtrRWFactor(int64_t calibPrevIndex, int64_t calibNextIndex, const Vec6& diagSqrtH);

  // set 6DoF prior on pose
  void addPosePrior(int64_t rigIndex, const SE3& prior_T_bodyImu_world, const Mat66& H);

  // prior on the heading of a rig (rotation about world z, z up) at its current value, std
  // [rad]: one residual, the z component of log(R_world_rig * R_world_rig(now)^-1); position and
  // tilt free (--earth-rate-gps-yaw-prior-std)
  void addHeadingPrior(int64_t rigIndex, double stdRad);

  // control point (--control-points, ControlPointPrior.h): prior on the world position of a
  // landmark in world coordinates (pointTrack_host(trackIndex).rigIndex < 0), quadratic
  void addControlPointPrior(int64_t trackIndex, const ControlPointPrior& prior);

  // prior on imu calib
  void
  addImuPrior(int64_t imuCalibIndex, const ImuMeasurementModelParameters& prior, const VecX& diagH);

  // prior on camera intrinsics
  void
  addCamIntrinsicsPrior(int64_t camModelIndex, const CameraModelParam& prior, const VecX& diagH);

  // coupling of two cameras' focal lengths (intrinsics index 0, --cam-focal-couple-std): prior on
  // the difference of their deviations from factory, one residual
  //   sqrtH * ((fA - factoryFocalA) - (fB - factoryFocalB))
  // on the intrinsics variables camModelIndexA, camModelIndexB (the same calibration window)
  void addCamFocalCouplePrior(
      int64_t camModelIndexA,
      int64_t camModelIndexB,
      double factoryFocalA,
      double factoryFocalB,
      double sqrtH);

  // coupling of two cameras' focal-length walks (--cam-focal-couple-rw-std): one residual
  //   sqrtH * ((fA_next - fA_prev) - (fB_next - fB_prev))
  // on the intrinsics variables of two consecutive calibration windows of each camera
  void addCamFocalCoupleRWFactor(
      int64_t prevIndexA,
      int64_t nextIndexA,
      int64_t prevIndexB,
      int64_t nextIndexB,
      double sqrtH);

  // stereo baseline length (--cam-baseline-prior-std): one residual
  //   sqrtH * (|cB - cA| - lengthM),  c = camera centre in the body frame = T_Cam_BodyImu^-1 translation
  // on the camera extrinsics variables extrA, extrB (cameras 0 and 1 of the same window)
  void addCamBaselinePrior(int64_t extrA, int64_t extrB, double lengthM, double sqrtH);

  // prior on imu extrinsics
  void addImuExtrinsicsPrior(int64_t camExtrinsicsIndex, const SE3& prior, const Vec6& diagH);
  // (--imu2-accel-bias-tie-std) prior on b_a(imu) - R_imu_body b_a(body) between two calibration variables
  void addImuAccelBiasTie(int64_t calibImuIndex, int64_t calibBodyIndex, const Mat33& R_imu_body, double stdMSec2);

  // prior on camera extrinsics (with camRigRot_init: centred on prior * (exp(theta), 0), theta the global
  // camera-rig rotation offset)
  void addCamExtrinsicsPrior(int64_t camExtrinsicsIndex, const SE3& prior, const Vec6& diagH);

  // --cam-extr-fem (build_parity 2026-12-11, default off): camera extrinsics prior and walk with a full 6x6
  // sqrt-information S in the left tangent of T_Cam_BodyImu (translation first): residuals S log(extr prior^-1) and
  // S log(next prev^-1)
  void addCamExtrinsicsPriorFull(int64_t camExtrinsicsIndex, const SE3& prior, const Mat66& sqrtH);
  void addCamExtrRWFactorFull(int64_t calibPrevIndex, int64_t calibNextIndex, const Mat66& sqrtH);

  // --cam-rig-rot-std (build_parity 2026-12-10, default off): one global rotation theta [rad, body frame] of the
  // camera rig relative to the body (accel) frame, shared by every camera's factory extrinsics prior centre, with a
  // zero-centred prior of std stdRad (SLAM Dunk's accel-alignment prior: 0.01). Call before the priors.
  void camRigRot_init(double stdRad);
  bool camRigRotOn() const { return camRigRotOn_; }
  Vec3 camRigRotValue() const { return camRigRot_.value; }

  // --cam-focal-temp-std (build_parity 2026-12-11, default off): thermal focal model f = f_walk(t) + k_cam (T_lag(t) -
  // T_ref), one global coefficient k_cam [px/degC] per camera with a zero-centred prior of std priorStd; it enters the
  // intrinsics walk of that camera (addCamIntrRWFactorThermal). Call before the walks.
  void camFocalTemp_init(int numCameras, double priorStd);
  bool camFocalTempOn() const { return !camFocalTemp_.empty(); }
  int numCamFocalTemp() const { return camFocalTemp_.size(); }
  double camFocalTempValue(int camIndex) const { return camFocalTemp_.at(camIndex).value[0]; }
  // the intrinsics walk with the focal (tangent index 0) step reduced by k_cam dT: residual
  // (next - prev - e0 k_cam dT) * diagSqrtH, dT = T_lag(next) - T_lag(prev)
  void addCamIntrRWFactorThermal(int64_t calibPrevIndex, int64_t calibNextIndex, const VecX& diagSqrtH, double dT);

  // (2026-12-11) thermal calibration groups, x(t) = x_factory + K (T_lag(t) - T_ref) + walk. Intrinsics: one Vec<8> K
  // per camera for the tangent indices cx, cy (1, 2) and p0, p1, s0..s3 (nProj + 6 .. nProj + 11), prior sqrtH per
  // component (large = held at 0); extrinsics: one Vec6 K for one camera (translation, rotation, left perturbation of
  // T_Cam_BodyImu). Both enter the per-window factory prior (dT = T_lag(window) - T_ref) and the walk (dT = difference).
  void camIntrTemp_init(int numCameras, const std::vector<Vec<8>>& priorSqrtH);
  bool camIntrTempOn() const { return !camIntrTemp_.empty(); }
  const Vec<8>& camIntrTempValue(int camIndex) const { return camIntrTemp_.at(camIndex).value; }
  int numCamIntrTemp() const { return camIntrTemp_.size(); }
  void camExtrTemp_init(int camIndex, const Vec6& priorSqrtH);
  bool camExtrTempOn() const { return !camExtrTemp_.empty(); }
  int camExtrTempCam() const { return camExtrTempCam_; }
  const Vec6& camExtrTempValue() const { return camExtrTemp_.at(0).value; }
  void addCamIntrinsicsPriorThermal(
      int64_t camModelIndex, const CameraModelParam& prior, const VecX& diagSqrtH, double dT);
  // (withFocal: the --cam-focal-temp-std K of that camera too, on the same dT)
  void addCamIntrRWFactorThermal8(
      int64_t calibPrevIndex, int64_t calibNextIndex, const VecX& diagSqrtH, double dT, bool withFocal);
  void addCamExtrinsicsPriorThermal(int64_t camExtrinsicsIndex, const SE3& prior, const Mat66& sqrtH, double dT);
  void addCamExtrRWFactorThermal(int64_t calibPrevIndex, int64_t calibNextIndex, const Mat66& sqrtH, double dT);

  // clear all pose priors, returns the number of factors removed
  int64_t clearPosePriors();

  // add a prior identical to currently estimated value
  void constrainPositionAndYaw(int64_t rigIndex);

  // show histogram of all error terms
  void showHistogram(bool simpleStats) const;

  // register points (for Schur complement trick)
  void registerPointVariables();

  // compute covariance of all inertial poses (9DoF) and calibration parameters
  void computeCovariances();

  // number of rigs
  int64_t numRigVariables() const;

  // number of camera model variables
  int64_t numCameraModelVariables() const;

  // number of extrinsics (imu and camera)
  int64_t numExtrinsicsVariables() const;

  // number of camera extrinsics
  int64_t numCameraExtrinsicsVariables() const;

  // number of imu extrinsics
  int64_t numImuExtrinsicsVariables() const;

  // number of imu calibration
  int64_t numImuCalibVariables() const;

  // number of point tracks
  int64_t numPointTrackVariables() const;

  // utils to possibly recover what tracking problem owns a cost term
  // bool isOwnRigVar(small_thing::VarBase* var); // unimplemented, not needed ATM

  bool isOwnPointVar(small_thing::VarBase* var) const;

  bool isOwnImuCalibVar(small_thing::VarBase* var) const;

  bool isOwnImuExtrinsicsVar(small_thing::VarBase* var) const;

  bool isOwnCamExtrinsicsVar(small_thing::VarBase* var) const;

  bool isOwnCameraModelVar(small_thing::VarBase* var) const;

  // apply transformation to whole world
  void applyWorldTransformation(const SE3& T_newW_world);

  // return index of first rig
  std::optional<int64_t> firstRigIndex() const;

  // return sorted rig indices
  std::vector<int64_t> sortedRigIndices() const;

  // get map {index -> variable covariance}
  const std::unordered_map<int64_t, Eigen::MatrixXd>& variableCovariances() const;

  // get reference to poses
  const std::unordered_map<int64_t, InertialPoseVariables>& inertialPoses() const;

  // check if pose exists
  bool inertialPose_exists(int64_t rigIndex);

  // set pose values, create if doesn't exist
  void inertialPose_set(
      int64_t rigIndex,
      const SE3& T_bodyImu_world,
      const Vec3& vel_world,
      const Vec3& omega,
      int64_t timestampUs);

  // get inertial pose
  InertialPoseVariables& inertialPose(int64_t rigIndex);

  // get inertial pose (overload)
  const InertialPoseVariables& inertialPose(int64_t rigIndex) const;

  // get inertial pose, return null if doesn't exist
  InertialPoseVariables* inertialPose_find(int64_t rigIndex);

  // get inertial pose, return null if doesn't exist (overload)
  const InertialPoseVariables* inertialPose_find(int64_t rigIndex) const;

  // return T_bodyImu_world WHEN a prescribed camera row is acquired
  // if not rolling shutter/time offset: = inertialPose(rigIndex).T_bodyImu_world.value
  // otherwise, time offset corresponding to image row is applied.
  SE3 T_bodyImu_world_atImageRow(int64_t rigIndex, int cameraIndex, float imageRow) const;

  // init new world gravity variable
  void gravityWorld_initNew(const GravityData& gravityWorld, bool constant = true);

  // set world gravity to refer a shared variable
  void gravityWorld_setRef(const std::shared_ptr<GravityVariable>& gravityWorldVar);

  // get world gravity
  GravityVariable& gravityWorld();

  // get world gravity (overload)
  const GravityVariable& gravityWorld() const;

  // Gravity as a function of time: numKnots >= 2 vectors equally spaced between the two times,
  // all starting at the world gravity; the inertial factors added afterwards use the linear
  // interpolation at their mid time (main IMU only). Every knot gets a prior at the world gravity
  // and a random walk to the next knot; the square-root informations are per world axis.
  void gravityKnots_init(
      int64_t startTimestampUs,
      int64_t endTimestampUs,
      int numKnots,
      const Vec3& priorDiagSqrtH,
      const Vec3& randomWalkDiagSqrtH);

  // rotation of the Earth: angular velocity of the world frame with respect to inertial space, in
  // world coordinates [rad/s]; set before adding the inertial factors
  void setEarthRateWorld(const Vec3& earthRateWorld) {
    earthRateWorld_ = earthRateWorld;
  }
  // withYawKnots: a horizontal part is accepted together with the yaw-drift knots (--earth-rate-gps):
  // the wrapped inertial factor is then evaluated with this fixed vector and rig A as it is, i.e.
  // it does not follow the knots' yaw of rig A (an error of that yaw times the horizontal rate)
  void setEarthRateWorld(const Vec3& earthRateWorld, bool withYawKnots) {
    earthRateWorld_ = earthRateWorld;
    earthRateFixedWithYawKnots_ = withYawKnots;
  }
  // The horizontal components (world x, y) of the Earth's angular velocity as a global variable,
  // starting at those of setEarthRateWorld, with a zero-mean Gaussian prior of std priorStd [rad/s]
  // on each; the vertical component stays that of setEarthRateWorld. The inertial factors of the
  // main IMU added afterwards use (h_x, h_y, up). Not with the yaw-drift knots (see YawDrift.h:
  // they need factors invariant under a yaw of the world). Set before adding the inertial factors.
  void earthRateHorizontal_init(double priorStd);
  bool earthRateHorizontalOn() const {
    return earthRateHOn_;
  }
  // the Earth rate the inertial factors use: (h_x, h_y, up) with the estimated horizontal part,
  // otherwise the vector of setEarthRateWorld
  Vec3 earthRateWorld() const {
    return earthRateHOn_ ? Vec3(earthRateH_.value.x(), earthRateH_.value.y(), earthRateWorld_.z())
                         : earthRateWorld_;
  }

  // number of gravity knots (0: one constant world gravity)
  int64_t numGravityKnots() const;

  // time and value of a gravity knot
  int64_t gravityKnotTimestampUs(int64_t knotIndex) const;
  const Vec3& gravityKnot(int64_t knotIndex) const;

  // gravity at a time: the interpolation of the knots, or the world gravity without knots
  Vec3 gravityAt(int64_t timestampUs) const;

  // Scale of the IMU's metric as a function of time (see InitSettings::scaleKnotSec): numKnots >= 2
  // factors equally spaced between the two times, starting at 1, with a prior at 1 and a random
  // walk between neighbours. Used by the inertial factors of every IMU added afterwards.
  void scaleKnots_init(
      int64_t startTimestampUs,
      int64_t endTimestampUs,
      int numKnots,
      double priorSqrtH,
      double randomWalkSqrtH);
  int64_t numScaleKnots() const;
  // The knots enter the inertial factors only while active (the stage at the start of a pass).
  void scaleKnots_setActive(bool active) {
    scaleKnotsActive_ = active;
  }
  // interpolated value of the knots
  double scaleKnots_valueAt(int64_t timestampUs) const;
  // "Straighten": the trajectory is divided by the knots (positions of the IMU rebuilt from the
  // steps between consecutive rigs, velocities), the points follow (in a host rig: divided by the
  // knots at the host; in world coordinates: about the rig worldPointAnchorRig[track]), and the
  // knots are set back to 1. The calibration is left as it is.
  void scaleKnots_apply(const std::vector<int64_t>& worldPointAnchorRig);

  // Yaw-drift knots (see YawDrift.h): the rate [rad/s] at which the estimated trajectory turns
  // about the vertical, constant on each of the >= 2 intervals the recording is divided into;
  // they start at 0, with a prior at 0 (and a random walk between neighbours if randomWalkSqrtH
  // > 0). The intervals are at least minKnotSec long, and each one is long enough to contain
  // the end of every point track that starts in the one before it (trackSpansUs: first and last
  // observation time of every track), so that no track covers more than two intervals.
  // The positions of the rigs at this moment are the frozen copy the drift is applied along.
  // To be called once the rigs exist and before the factors: the inertial factors of every
  // IMU and the visual factors of points seen from another rig than their host use the knots
  // while they are active.
  // shiftSqrtH > 0: the knots also hold a velocity [m/s] at which the positions drift (prior at
  // 0 with this weight), see YawDrift.h.
  void yawKnots_init(
      double minKnotSec,
      const std::vector<std::pair<int64_t, int64_t>>& trackSpansUs,
      double priorSqrtH,
      double randomWalkSqrtH,
      double shiftSqrtH);
  // lengths of the knots' intervals [s]
  std::vector<double> yawKnotIntervalsSec() const;
  int64_t numYawKnots() const;
  // the variables of the scale and yaw-drift knots (the sensitivity analysis holds them constant)
  std::vector<const small_thing::VarBase*> knotVariables() const {
    std::vector<const small_thing::VarBase*> out;
    for (const auto& v : scaleKnots_) {
      out.push_back(&v);
    }
    for (const auto& v : yawKnots_) {
      out.push_back(&v);
    }
    return out;
  }
  void yawKnots_setActive(bool active) {
    yawPath_.active = active;
  }
  // the true states (what the factors see): T_bodyImu_world and vel_world of every rig, in time
  // order; the variables themselves without knots or when they are not active
  struct TrueRigState {
    int64_t rigIndex;
    int64_t timestampUs;
    SE3 T_bodyImu_world;
    Vec3 vel_world;
    double psi; // integral of the rate from the first rig [rad]
  };
  std::vector<TrueRigState> yawKnots_trueStates() const;
  // The drift is put into the variables (they become the true states), the knots are set back
  // to 0 and the frozen copy of the positions is taken again; the points stay as they are in
  // their host rigs. The cost changes by the priors of the knots only. Returns the integral of
  // the rate at the last rig [rad].
  double yawKnots_apply();
  // the frozen copy of the positions taken again (the knots have to be 0)
  void yawKnots_refreeze();
  // sum of the knot values put into the trajectory by yawKnots_apply since the last call of
  // this function (for the log)
  std::vector<Vec<4>> yawKnots_takeApplied();
  // (test) the knots are set to +-rate [rad/s] and the variables changed so that the true states
  // stay what they are: the cost has to stay the same
  void yawKnots_gaugeTest(double rate);
  int64_t yawKnotTimestampUs(int64_t knotIndex) const;
  double yawKnot(int64_t knotIndex) const;
  Vec3 yawKnotShift(int64_t knotIndex) const; // velocity of the shift [m/s]
  // observations whose two rigs are more than one knot interval apart (plain factors)
  int64_t yawKnots_numTooLong() const {
    return yawNumTooLong_;
  }

  // Loop-closing points (LoopBundle.h, LC_IMPL.md): one point variable per loop landmark, in its
  // own container (adding to pointTracks_ after factors exist would move the point variables),
  // expressed in a host rig; observations from any rig, minutes apart, in the matrix-free store.
  // visitGroup: the visit of the observation; pairGroup: its loop pair (GNC weight).
  int64_t loopPoint_addNew(const Vec3& worldPt, int64_t hostRigIndex, bool inverseDepth);
  Vec3 loopPoint_world(int64_t loopPoint) const;
  int64_t numLoopPoints() const {
    return loopPoints_.size();
  }
  void addLoopObservation(
      int64_t rigIndex,
      int64_t cameraIndex,
      int64_t loopPoint,
      const Vec2& projBaseRes,
      const Mat22& sqrtH_BaseRes,
      int visitGroup,
      int pairGroup);
  // the virtual points (one per loop point and visit group observed from 2 rigs at least) and
  // their preconditioner-only factors; after all loop observations, before registerPointVariables.
  // Returns their number.
  int64_t loopVirtual_build();
  // the virtual points set from their loop points (before every linearization, knots folded)
  void loopVirtual_sync();
  LoopObservationStore* loopStore();
  // Bridge factors (LoopBundle.h, LoopBridge): matrix-free terms of the loop-closed BA, passed on
  // by loopStore(). addLoopBridge fills the rigs, their drift-path indices and knots of `b` from
  // the two rig indices (b.X_b, X_c: T_rig_body in the frame of the rig variables, T_bodyImu).
  LoopBridgeStore* loopBridgeStore();
  int64_t addLoopBridge(int64_t rigIndexB, int64_t rigIndexC, LoopBridge b);

  // Segment breaks (--segment-breaks): pairs of consecutive key rigs (rigA before rigD) between
  // which the IMU is not integrated. To be set once the rigs exist and before yawKnots_init (it
  // keeps one knot boundary inside each break and removes the others there) and before the
  // inertial factors (none across a break; scaleKnots_apply leaves that step unscaled).
  void segmentBreaks_set(const std::vector<std::pair<int64_t, int64_t>>& rigPairs);
  bool segmentBreak_between(int64_t prevRig, int64_t nextRig) const {
    for (const auto& [a, d] : segmentBreakList_) {
      if (a == prevRig && d == nextRig) {
        return true;
      }
    }
    return false;
  }
  const std::vector<std::pair<int64_t, int64_t>>& segmentBreaks() const {
    return segmentBreakList_;
  }
  // The junction factor of a break (in the factorized matrix, knot-neutral like the other two-rig
  // factors; after yawKnots_init): with the reference R_a0, p_a0, R_d0, p_d0 = the variables' values
  // now (body-IMU poses in the world), a = yaw(R R0^T) (R = R_world_bodyImu),
  //   e = [Rz(-a_a) (p_d - p_a) - (p_d0 - p_a0) ; wrap(a_d - a_a)]   (x, y, z [m], psi [rad])
  // whitened with the information stiffInfo or loopInfo (segmentJunctions_useLoopPrior). Roll,
  // pitch and velocities are not in it. Returns its index.
  int64_t addSegmentJunction(int64_t rigA, int64_t rigD, const Mat<4, 4>& stiffInfo, const Mat<4, 4>& loopInfo);
  void segmentJunctions_useLoopPrior(bool loop);
  int64_t numSegmentJunctions() const {
    return int64_t(segmentJunctions_.size());
  }
  // the raw error e of junction i on the true states (knots applied)
  Vec4 segmentJunction_error(int64_t i) const;
  int64_t segmentJunction_rigA(int64_t i) const {
    return segmentJunctions_.at(i).rigA;
  }
  int64_t segmentJunction_rigD(int64_t i) const {
    return segmentJunctions_.at(i).rigD;
  }
  // a_a of junction i on the true states (its x, y are in Rz(-a_a)), and the square root S of its
  // loop-stage information (S^T S = loopInfo)
  double segmentJunction_yawA(int64_t i) const;
  const Mat<4, 4>& segmentJunction_loopSqrtInfo(int64_t i) const {
    return segmentJunctions_.at(i).loopSqrt;
  }

  // A time added to that of one observation (see addVisualFactor): storage that stays where it
  // is; the value may be changed between optimizer steps.
  double* addObservationTimeShift() {
    return &obsTimeShiftSec_.emplace_back(0.0);
  }
  int64_t scaleKnotTimestampUs(int64_t knotIndex) const;
  double scaleKnot(int64_t knotIndex) const;

  // add new camera model, return index
  int64_t cameraModel_addNew(
      CameraModelParam&& data,
      int64_t averageTimestampUs,
      int64_t prevVarIndex,
      int sensorIndex,
      bool constant = false);

  // get camera model from index
  CameraModelVariable& cameraModel_at(int64_t index);

  // get camera model from index
  const CameraModelVariable& cameraModel_at(int64_t index) const;

  // get map {(rig,cam) -> camera model index}
  const RigSensorToIndex& rigCamToModelIndex() const;

  // get index of camera model for (rig, cam)
  void cameraModel_setRef(int64_t rigIndex, int s, int index);

  // get camera model
  CameraModelVariable& cameraModel(int64_t rigIndex, int s);

  // get camera model (overload)
  const CameraModelVariable& cameraModel(int64_t rigIndex, int s) const;

  // get camera model, return null if doesn't exist
  CameraModelVariable* cameraModel_find(int64_t rigIndex, int s);

  // get camera model, return null if doesn't exist (overload)
  const CameraModelVariable* cameraModel_find(int64_t rigIndex, int s) const;

  // add new camera extrinsics, return index
  int64_t T_Cam_BodyImu_addNew(
      const SE3& data,
      int64_t averageTimestampUs,
      int64_t prevVarIndex,
      int sensorIndex,
      bool constant = false);

  // get camera extrinsics from index
  ExtrinsicsVariable& T_Cam_BodyImu_at(int64_t index);

  // get camera extrinsics from index (overload)
  const ExtrinsicsVariable& T_Cam_BodyImu_at(int64_t index) const;

  // get map {(rig,cam) -> camera extrinsics index}
  const RigSensorToIndex& rigCamToExtrIndex() const;

  // get index of camera extrinsics for (rig, cam)
  void T_Cam_BodyImu_setRef(int64_t rigIndex, int s, int index);

  // get camera extrinsics
  ExtrinsicsVariable& T_Cam_BodyImu(int64_t rigIndex, int s);

  // get camera extrinsics (overload)
  const ExtrinsicsVariable& T_Cam_BodyImu(int64_t rigIndex, int s) const;

  // get camera extrinsics, return null if doesn't exist
  const ExtrinsicsVariable* T_Cam_BodyImu_find(int64_t rigIndex, int s) const;

  // get camera extrinsics, return null if doesn't exist (overload)
  ExtrinsicsVariable* T_Cam_BodyImu_find(int64_t rigIndex, int s);

  // add new imu calibration, return index
  int64_t imuCalib_addNew(
      const ImuCalibParam& data,
      int64_t averageTimestampUs,
      int64_t prevVarIndex,
      int sensorIndex,
      bool constant = false);

  // get imu calibration from index
  ImuCalibrationVariable& imuCalib_at(int index);

  // get imu calibration from index (overload)
  const ImuCalibrationVariable& imuCalib_at(int index) const;

  // get map {(rig,cam) -> imu calib index}
  const RigSensorToIndex& rigImuToCalibIndex() const;

  // get index of imu calibration for (rig, cam)
  void imuCalib_setRef(int64_t rigIndex, int s, int index);

  // get imu calibration
  ImuCalibrationVariable& imuCalib(int64_t rigIndex, int s);

  // get imu calibration (overload)
  const ImuCalibrationVariable& imuCalib(int64_t rigIndex, int s) const;

  // get imu calibration, return null if doesn't exist
  ImuCalibrationVariable* imuCalib_find(int64_t rigIndex, int s);

  // get imu calibration, return null if doesn't exist (overload)
  const ImuCalibrationVariable* imuCalib_find(int64_t rigIndex, int s) const;

  // IMU extrinsics. The variables (Ts_Imu_BodyImu_, one per calibration window of an IMU other
  // than the body IMU) are the IMU's pose relative to its PARENT: the body IMU (T_Imu_BodyImu, the
  // direct form) or, for an IMU chained through a camera (imuExtrParentCam(s) >= 0, option
  // --imu-extr-parent-cam, docs/imu_extrinsics_chain.md), that camera: T_Imu_Cam, with
  // T_Imu_BodyImu = T_Imu_Cam * T_Cam_BodyImu(rig, camera) derived. The _at / _addNew / _setRef /
  // rigImuToExtrIndex / T_Imu_Parent accessors give the variable whatever its parent;
  // T_Imu_BodyImu(rig, s) and _find are for the direct form only (they check it), and
  // T_Imu_BodyImu_value gives the pose of the IMU in the body IMU for both forms.

  // parent camera of every IMU's extrinsics (index: IMU; -1 or missing: the body IMU, the direct
  // form); set before the extrinsics variables are added
  void imuExtrParentCam_set(const std::vector<int>& parentCamPerImu);
  int imuExtrParentCam(int s) const;

  // add new imu extrinsics, return index
  int64_t T_Imu_BodyImu_addNew(
      const SE3& data,
      int64_t averageTimestampUs,
      int64_t prevVarIndex,
      int sensorIndex,
      bool constant = false);

  // get imu extrinsics variable from index (relative to the parent, see above)
  ExtrinsicsVariable& T_Imu_BodyImu_at(int64_t index);

  // get imu extrinsics variable from index (overload)
  const ExtrinsicsVariable& T_Imu_BodyImu_at(int64_t index) const;

  // get map {(rig,imu) -> imu extrinsics index}
  const RigSensorToIndex& rigImuToExtrIndex() const;

  // set index of imu extrinsics for (rig, imu)
  void T_Imu_BodyImu_setRef(int64_t rigIndex, int s, int index);

  // the imu extrinsics variable of (rig, imu), relative to the parent (see above)
  ExtrinsicsVariable& T_Imu_Parent(int64_t rigIndex, int s);
  const ExtrinsicsVariable& T_Imu_Parent(int64_t rigIndex, int s) const;

  // pose of imu s in the body IMU at the rig: the variable (direct form) or T_Imu_Cam *
  // T_Cam_BodyImu (chained)
  SE3 T_Imu_BodyImu_value(int64_t rigIndex, int s) const;

  // get imu extrinsics (direct form only: checked)
  ExtrinsicsVariable& T_Imu_BodyImu(int64_t rigIndex, int s);

  // get imu extrinsics (overload; direct form only: checked)
  const ExtrinsicsVariable& T_Imu_BodyImu(int64_t rigIndex, int s) const;

  // get imu extrinsics, return null if doesn't exist (direct form only: checked)
  ExtrinsicsVariable* T_Imu_BodyImu_find(int64_t rigIndex, int s);

  // get imu extrinsics, return null if doesn't exist (direct form only: checked)
  const ExtrinsicsVariable* T_Imu_BodyImu_find(int64_t rigIndex, int s) const;

  // add new point track, return index
  int64_t pointTrack_addNew(const Vec3& pt);

  // get point track from index
  PointVariable& pointTrack(int64_t trackIndex);

  // get point track from index (overload)
  const PointVariable& pointTrack(int64_t trackIndex) const;

  // express a point track in the body frame of a rig, as a position or as (u, v, inverse depth).
  // The current value of the variable must be the world position; call before adding its factors.
  void pointTrack_setHost(int64_t trackIndex, int64_t hostRigIndex, bool inverseDepth);

  // how a point track is expressed
  const PointHost& pointTrack_host(int64_t trackIndex) const;

  // world position of a point track, whatever the way its variable is expressed
  Vec3 pointTrack_world(int64_t trackIndex) const;

  // get soft (robust) loss used for observations
  SoftLossType& reprojErrorLoss();

  // get soft (robust) loss used for observations (overload)
  const SoftLossType& reprojErrorLoss() const;

  // get soft (robust) loss used for observations
  SoftLossType& imuErrorLoss();

  // get soft (robust) loss used for observations (overload)
  const SoftLossType& imuErrorLoss() const;

  // initialize detector biases
  void detectorBiases_init(int numCameras);

  // get detector bias
  Point2DVariable& detectorBias(int camIndex);

  // get detector bias (overload)
  const Point2DVariable& detectorBias(int camIndex) const;

  // get rolling shutter data
  std::unordered_map<int64_t, RollingShutterData>& rigToRSData();

  // --dump-visual-motion (diagnostics, VisualFactor.cpp): one CSV row per visual factor of opt
  // (normal role): observed and predicted pixel as the factor computes them, the time shift it
  // applies and the image velocity of the point d(predicted pixel)/d(time shift), written to os
  // after the header; trackPointId: input point_id of every track. Returns the number of rows.
  int64_t dumpVisualMotion(
      const small_thing::Optimizer& opt,
      const std::vector<int64_t>& trackPointId,
      std::ostream& os) const;

  int64_t averageTimestampOfRigsInRange(int64_t start, int64_t end);

 private:
  // addInertialFactor for an IMU whose extrinsics are chained through camera parentCam
  // (ChainedImuExtrinsics in InertialFactor.cpp): every variant of the second IMU's factor, with the
  // link and camera variables of the two rigs
  std::pair<small_thing::FactorStoreBase*, int64_t> addInertialFactorChained(
      int64_t prevRigIndex,
      int64_t nextRigIndex,
      int imuIndex,
      int parentCam,
      const PreIntegrationData& preintegrationData,
      const SoftLossType& imuErrorLoss,
      const Mat99& H);

  // data
  Verbosity verbosity_;

  // optimizer
  small_thing::Optimizer& opt_;

  SoftLossType reprojErrorLoss_{
      kReprojectionErrorHuberLossWidth,
      kReprojectionErrorHuberLossCutoff};
  SoftLossType imuErrorLoss_{kImuErrorHuberLossWidth, kImuErrorHuberLossCutoff};

  // covariances of optimized variables
  std::unordered_map<int64_t, Eigen::MatrixXd> variableCovariances_;

  // variable (reference to) with world gravity, constant unless computing marginal factors
  std::shared_ptr<GravityVariable> gravityWorld_;

  // gravity knots (optional), see gravityKnots_init
  std::vector<small_thing::Variable<Vec3>> gravityKnots_;
  small_thing::Variable<Vec3> camRigRot_{Vec3::Zero()};
  std::vector<small_thing::Variable<Vec<1>>> camFocalTemp_; // per camera (sized once, the factors hold pointers)
  std::vector<small_thing::Variable<Vec<8>>> camIntrTemp_; // per camera (sized once)
  std::vector<small_thing::Variable<Vec6>> camExtrTemp_; // 0 or 1 (sized once)
  int camExtrTempCam_ = -1;
  // (2026-12-11) (store, index, IMU) of the IMU-calibration walk factors and of the calibrated omega priors
  std::vector<std::tuple<small_thing::FactorStoreBase*, int64_t, int>> imuRwFactorRefs_, omegaPriorFactorRefs_;
  bool camRigRotOn_ = false;
  int64_t gravityKnotsStartUs_ = 0;
  double gravityKnotsSpacingUs_ = 1.0;

  // index of the knot before a time, and where the time lies between it and the next one (0..1)
  std::pair<int64_t, double> gravityKnotAt(int64_t timestampUs) const;

  // angular velocity of the world frame with respect to inertial space [rad/s], world coordinates
  // (main IMU's inertial factors only)
  Vec3 earthRateWorld_ = Vec3::Zero();
  // diagonal inertial weighting (optional), see setInertialDiagSigmas
  std::optional<InertialDiagSigmas> inertialDiagSigmas_;
  std::optional<InertialDiagSigmas> inertialDiagSigmasExtra_;
  // estimated horizontal components of the Earth rate (optional), see earthRateHorizontal_init
  bool earthRateHOn_ = false;
  small_thing::Variable<Vec2> earthRateH_{Vec2::Zero()};
  // a fixed horizontal Earth rate accepted with the yaw-drift knots, see setEarthRateWorld
  bool earthRateFixedWithYawKnots_ = false;

  // scale knots (optional), see scaleKnots_init
  std::vector<small_thing::Variable<Vec<1>>> scaleKnots_;
  std::vector<small_thing::Variable<Vec<24>>> imuThermalCoeffs_; // per IMU (sized once, the factors hold pointers)
  Vec<24> imuThermalMask_ = Vec<24>::Zero();
  int64_t scaleKnotsStartUs_ = 0;
  double scaleKnotsSpacingUs_ = 1.0;
  std::pair<int64_t, double> scaleKnotAt(int64_t timestampUs) const;
  bool scaleKnotsActive_ = true;

  // yaw-drift knots (optional), see yawKnots_init
  std::vector<small_thing::Variable<Vec<4>>> yawKnots_; // rate [rad/s], velocity [m/s]
  int64_t yawKnotsStartUs_ = 0;
  YawDriftPath yawPath_; // the factors keep a pointer to it
  std::unordered_map<int64_t, int> yawRigOrder_; // rig index -> index in yawPath_
  int64_t yawNumTooLong_ = 0;
  std::vector<Vec<4>> yawKnotsApplied_;

  std::deque<double> obsTimeShiftSec_;

  // (1214a) per-(point, camera) image offsets (deque: the factors hold pointers)
  std::deque<Point2DVariable> pointCamOffsets_;
  std::vector<PointCamOffsetInfo> pointCamOffsetInfo_;

  // loop-closing points (see loopPoint_addNew)
  std::deque<PointVariable> loopPoints_;
  std::vector<PointHost> loopPointHosts_;
  struct LoopObsRecord {
    int64_t rigIndex, cameraIndex, timestampUs;
    Vec2 px;
    Mat22 sqrtH;
    int visitGroup, pairGroup;
  };
  std::vector<std::vector<LoopObsRecord>> loopObsRecords_; // per loop point
  std::deque<PointVariable> loopVirtualPoints_;
  struct LoopVirtual {
    int64_t loopPoint;
    PointHost host;
  };
  std::vector<LoopVirtual> loopVirtualInfo_;
  LoopObservationStore* loopStore_ = nullptr;
  LoopBridgeStore* loopBridgeStore_ = nullptr;
  // segment breaks and their junction factors (see segmentBreaks_set, addSegmentJunction)
  std::vector<std::pair<int64_t, int64_t>> segmentBreakList_;
  struct SegmentJunction {
    int64_t rigA = -1, rigD = -1;
    SO3 R_a0, R_d0; // R_world_bodyImu at the reference
    Vec3 dp0 = Vec3::Zero(); // p_d0 - p_a0
    Mat<4, 4> stiffSqrt = Mat<4, 4>::Identity(), loopSqrt = Mat<4, 4>::Identity();
    Mat<4, 4> sqrtInfo = Mat<4, 4>::Identity(); // in use (the factor keeps a pointer to it)
  };
  std::deque<SegmentJunction> segmentJunctions_;
  // a point given in world coordinates, as the variable of a point in a host rig
  Vec3 hostParamOf(const PointHost& host, const Vec3& worldPt) const;

  // rigIndex (in recording's frame list) -> variable
  // (note that only a subset of the rigs in the recording might be loaded)
  std::unordered_map<int64_t, InertialPoseVariables> inertialPoses_;

  // map points
  std::vector<PointVariable> pointTracks_;
  std::vector<PointHost> pointHosts_; // same indices as pointTracks_

  // camera intrinsics
  std::vector<CameraModelVariable> cameraModels_; // per camera type, contains a vector
  RigSensorToIndex rigCamToModelIndex_;

  // camera extrinsics
  std::vector<ExtrinsicsVariable> Ts_Cam_BodyImu_;
  RigSensorToIndex rigCamToExtrIndex_;

  // imu calibration
  std::vector<ImuCalibrationVariable> imuCalibs_;
  RigSensorToIndex rigImuToCalibIndex_;

  // imu extrinsics, relative to the parent: T_Imu_BodyImu, or T_Imu_Cam for an IMU whose
  // imuExtrParentCam_ entry is a camera (see T_Imu_BodyImu_value)
  std::vector<ExtrinsicsVariable> Ts_Imu_BodyImu_;
  RigSensorToIndex rigImuToExtrIndex_;
  std::vector<int> imuExtrParentCam_; // per IMU: parent camera, -1: the body IMU

  // detector biases
  std::vector<Point2DVariable> detectorBiases_;

  // rolling shutter data
  std::unordered_map<int64_t, RollingShutterData> rigToRSData_;
};

} // namespace visual_inertial_ba
