/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <small_thing/Optimizer.h>
#include <viba/common/Constants.h>
#include <filesystem>
#include <limits>
#include <vector>

namespace CLI {
class App;
} // namespace CLI

namespace visual_inertial_ba {

struct InitSettings {
  void addCommandLine(CLI::App& app);

  // Device profile (--profile auto|aria|generic): defaults of the options that depend on the device.
  // aria (Project Aria Gen1 glasses, as in LaMAria): parasitic-light row time on (plsScale 1),
  // imuHalfSample on, earthRateUp 5.365e-5 (Zurich), imuExtrParentCam "imu-left:camera-slam-left";
  // generic: all off, imuExtrParentCam "none" (the defaults below).
  // auto: aria when the factory calibration of the input has the cameras camera-slam-left and
  // camera-slam-right, generic otherwise. Options given on the command line are kept. Call after
  // parsing; returns the profile used and prints it in one line.
  std::string applyDeviceProfile(const CLI::App& app, const std::filesystem::path& inputDir);
  std::string profile = "auto";

  std::string calibConstant;
  std::string calibFactory;
  std::string imuCalibEstimationOptions;
  std::string imuCalibFieldsToFactory;
  bool estimateReadoutTime = false;
  bool estimateTimeOffset = false;
  bool evalCalibVsFactory = false;

  std::string trajectoryConstant;
  std::string trajectoryToGt;
  std::string gtTrajectoryBaseName;
  std::string gtTrajectoryType = "frl_synthetic_spline";

  std::filesystem::path jsonReport;

  double trackingObsLossRadius = kReprojectionErrorHuberLossWidth;
  double trackingObsLossCutoff = kReprojectionErrorHuberLossCutoff;
  // reprojection loss: "huber" (Huber with cutoff, radius / cutoff above) or "cauchy" (scale below); the loss
  // acts on the whitened residual, so the scales are in units of the observation sigma
  std::string trackingObsLoss = "huber";
  double trackingObsLossScale = 1.04; // ~0.6 px at sqrtH 1.74
  // cauchy only: at each pass start, scale = clamp(2.3849 median|r| / sqrt(2 ln 2), min, max) (SLAM Dunk's rule)
  bool trackingObsLossAdaptive = false;
  double trackingObsLossAdaptiveMin = 1.04;
  double trackingObsLossAdaptiveMax = 2.6;
  // SLAM Dunk's visual weighting (default empty = off): csv 'point_id,family'; an observation's input sqrtH is
  // sqrt(family x precision) / sigma; the loss becomes family x rho(precision r^2 / sigma^2) (family outside the
  // loss) and the adaptive Cauchy scale comes from the median of the raw pixel residual
  std::string visualFamilyCsv;
  bool trackingObsLossAdaptiveFromEnd = false;
  // --imu-secondary-accel-main-gyro (build_parity 2026-12-10, default off): the IMUs after the body IMU enter as
  // accelerometers only: their preintegration rotates their accelerometer with the BODY IMU's gyro (its current
  // calibration, rotated into the IMU's frame by the current extrinsics; the IMU's accelerometer interpolated onto the
  // body IMU's sample times); their own gyro calibration and time offsets drop out of the factor (zero Jacobian
  // columns). Use with a large gyro sigma in --inertial-diag-sigmas-extra (the rotation residual would repeat the
  // body gyro).
  bool imuSecondaryAccelMainGyro = false;
  // --imu-secondary-accel-time (with it): keep the gyro-accel time offset column, i.e. estimate this IMU's accelerometer
  // time against the body IMU's gyro (the update moves its dtReferenceAccel only)
  bool imuSecondaryAccelTime = false;
  // --imu-hybrid-legacy-resample (2026-12-10): the hybrid's accelerometer resampled at the body stamps as before the
  // hold-centre fix (each stream's samples hold over the period ending at their stamp; the fix interpolates the own
  // stream at t + (h_own - h_body) / 2 so that the resampled value is centred where the body sample holds)
  bool imuHybridLegacyResample = false;
  std::string inertialDiagSigmasExtra; // --inertial-diag-sigmas-extra (IMUs after the body IMU) // adaptive scale from the previous pass's optimized residuals
  bool visualFamilyScaleWhitened = false; // with it: adaptive scale from the median of sqrt(precision) |r| (SD's late scale)
  // re-triangulation at each pass: inlier threshold [px] of the second refinement and minimum inliers per track
  double triangInlierPx = 2.5;
  int triangMinInliers = 3;
  // tie tracks (--raw-obs-ties): gate [px] in place of triangInlierPx on the observations kept after the
  // triangulation; 0: none, every observation that projects is kept and the robust loss judges it
  double tieGatePx = 0.0;

  // how point variables are expressed: "world", or in a host rig (the rig of the middle observation
  // of the track) as "host" (position), "hostinv" (inverse depth), "hostmix" (inverse depth for the
  // points farther than pointFarDist meters from their host, position for the others)
  std::string pointParam = "hostmix";
  double pointFarDist = 20.0;

  double imuRWinflate = 1.0;
  double camIntrRWinflate = 1.0;
  double imuExtrRWinflate = 1.0;
  double camExtrRWinflate = 1.0;
  // extra inflation of the camera extrinsics random walk, separately for the rotation and the
  // translation, applied only to camera camExtrRWCam (-1: all cameras); 1 = unchanged. SLAM Dunk's
  // batch lets the right camera's rotation walk by 1 mrad per 5 s (2e4 x the default variance) and
  // its translation by 0.5 mm per 5 s (164 x)
  double camExtrRWRotInfl = 1.0;
  double camExtrRWPosInfl = 1.0;
  int camExtrRWCam = -1;
  // multiplies the rotation std of the camera extrinsics factory prior of camera camExtrFprioCam (-1: all); eg 1e-6
  // holds that camera's rotation relative to the IMU at factory (as SLAM Dunk's batch does for cam0)
  double camExtrFprioRotScale = 1.0;
  // calibration windows on a fixed 5 s grid from the first key frame (window floor((t - t0) / 5 s), SLAM Dunk's chunks)
  // instead of the greedy windows that start at the first key frame at least 5 s after the previous start
  bool calibWindowFixedGrid = false;
  // (1211k) time length [s] of the IMU calibration windows (greedy or, with calibWindowFixedGrid, fixed grid); the
  // camera intrinsics / extrinsics and IMU extrinsics windows stay at 5 s. 5 = stock. Small values (eg 0.5 s: one
  // window per key-rig interval) give one bias variable per key rig with the random walk between consecutive ones
  double imuCalibWindowSec = 5.0;
  // (1211o) time length [s] of the camera intrinsics and extrinsics calibration windows (greedy or, with
  // calibWindowFixedGrid, fixed grid); 5 = stock. The IMU extrinsics windows stay at 5 s. Factory priors stay spread
  // by key-rig counts (total over the recording unchanged), walks use the actual time between the windows
  double camCalibWindowSec = 5.0;
  // (1211o) per-camera multipliers "<cam>:<factor>,..." (camera = index or label) of the focal-length (intrinsics
  // index 0) factory prior std (on top of --cam-intr-fprio-infl) and of the focal random-walk std (on top of
  // --cam-focal-rw-std or the stock walk); empty: factor 1 everywhere
  std::string camFocalFprioScaleCam;
  std::string camFocalRwScaleCam;
  // (1211o) start points from a file (eg a causal estimator's points.txt: id n_rows n_used host_line host_cam X Y Z rho
  // iterations cost status, rows with status 0 and finite X Y Z; or plain "id X Y Z"): a listed track is not
  // triangulated, it starts at that world position with all its observations at used key rigs (no RANSAC, no gate),
  // less those whose projection fails. First pass only (later passes re-triangulate from their input). Empty: off
  std::string pointInitCsv;
  // > 0: one global camera-rig rotation offset relative to the body (accel) frame, shared by the centres of every
  // camera's per-window factory extrinsics priors, with this prior std [rad] (SLAM Dunk's accel alignment: 0.01)
  double camRigRotStd = 0.0;
  // > 0: the focal-length walk of every camera, std [px / sqrt(s)] (replaces the stock 1e-3 px / sqrt(s) on the focal
  // only; SLAM Dunk's FOCAL_RW 0.035 px per 5 s chunk = 0.01565)
  double camFocalRwStd = 0.0;
  // --cam-focal-temp-std (build_parity 2026-12-11, default 0: off): thermal focal model, per camera
  // f = f_walk(t) + k_cam (T_lag(t) - T_ref): one coefficient k_cam [px/degC] per camera with a zero-centred prior of
  // this std, in the focal walk (residual f_next - f_prev - k_cam (T_lag(next) - T_lag(prev))). T_lag: the default
  // series of --imu-temp-csv (moving average --imu-temp-smooth-sec) through a causal first-order low-pass of time
  // constant --cam-focal-temp-lag-sec (0: no low-pass). Needs --imu-temp-csv.
  double camFocalTempStd = 0.0;
  double camFocalTempLagSec = 0.0;
  // (2026-12-11, default empty: off) decentering group walk: "pp,ps" std per sqrt(s) of the principal point (cx, cy,
  // px) and of the tangential + thin-prism terms (p0, p1, s0..s3, as px at the image edge); the per-window factory
  // prior of these parameters becomes a total over the recording (--cam-intr-dc-prior-std, same units)
  std::string camIntrDcRwStd;
  std::string camIntrDcPriorStd = "0.5,0.5";
  std::string camIntrDcCam; // camera label (empty: every camera)
  double camIntrDcEdgePx = 320.0;
  // (2026-12-11, default 0 / empty: off) thermal calibration groups, x(t) = x_factory + K (T_lag(t) - T_ref) + walk,
  // K global with a prior centred at 0 of this std; T_lag as --cam-focal-temp-lag-sec, T_ref its recording mean
  double imuExtrRwRotInfl = 1.0; // (2026-12-11) IMU-extrinsics walk: rotation variance factor on top of --imu-extr-rw-infl
  double camPpTempStd = 0.0;       // cx, cy [px/degC]
  double camPsTempStd = 0.0;       // p0, p1, s0..s3 [px at the image edge (--cam-intr-dc-edge-px) per degC]
  std::string camIntrTempCam;      // camera label for the two above (empty: every camera)
  std::string camExtrTempStd;      // "pos,rot" [m/degC, rad/degC] of one camera's extrinsics (T_Cam_BodyImu tangent)
  std::string camExtrTempCam = "camera-slam-left";
  // --cam-extr-fem (build_parity 2026-12-11, default empty: off): extrinsics tree imu-right (body) -> camera-slam-left
  // -> imu-left with a FEM-derived link (par/mk_fem_link.py text file: lines 'camera <label>', 'cov_prior <36>',
  // 'cov_walk_per_s <36>', covariances in the left tangent of T_Cam_BodyImu, translation first). For that camera the
  // factory prior becomes cov_prior x camExtrFemPriorScale^2 as a total over the recording (spread over the windows
  // by their rig counts) and the walk cov_walk_per_s x dt x camExtrFemRwScale^2 (replacing the stock walk and its
  // inflations). camExtrAnchorPriorStd 'pos_m,rot_rad': the other cameras' factory prior as a total std over the
  // recording; camExtrAnchorRwStd 'pos_m,rot_rad' per sqrt(s): their walk (both replace the stock ones; empty:
  // unchanged).
  // --omega-prior-half-ms (build_parity 2026-12-11, default 0: the stock prior, one compensated sample at the pass-start
  // calibration, std 10 deg/s): the rig omega prior from each IMU's raw samples smoothed over +-half about the rig
  // time (omegaPriorFit 'mean' or 'linear'), compensated with the IMU's calibration variable of that rig (a factor on
  // it), sigma per axis scale x sqrt(gyro sample variance x h / (2 half) + omegaPriorBiasStd^2)
  double omegaPriorHalfMs = 0.0;
  std::string omegaPriorFit = "mean";
  double omegaPriorBiasStd = 1e-3;
  double omegaPriorStdScale = 1.0;
  // the IMUs (indices, comma-separated) that get the --omega-prior-half-ms prior (empty: all)
  std::string omegaPriorImus;
  // (2026-12-11, default off) the IMUs after the body IMU only: gyro-bias thermal slope prior std [rad/s/degC]
  // (replaces that group of --imu-temp-slope-std for them; needs the thermal curves on) and a factor on their gyro-bias
  // walk variance
  double imu2GyroTempSlopeStd = -1.0;
  double imu2GyroBiasRwInfl = 1.0;
  // (2026-12-11) device prior on the gyro-bias thermal slope: "imu,mx,my,mz,std[;imu,...]" [rad/s/degC], replacing
  // the zero-mean prior of that IMU's gyro-bias slope (empty: off)
  std::string imuGyroTempSlopePrior;
  // (2026-12-11, default empty) the IMUs after the body IMU only: factors on their walk variances per group, on top of
  // --imu-rw-group-infl, same 6 or 8 groups
  std::string imu2RwGroupInfl;
  std::string camExtrFem;
  double camExtrFemPriorScale = 1.0;
  double camExtrFemRwScale = 1.0;
  std::string camExtrAnchorPriorStd;
  std::string camExtrAnchorRwStd;
  // (2026-12-11) the camera (label) the anchor options apply to; empty: with --cam-extr-fem every other camera,
  // without it the anchor options need this
  std::string camExtrAnchorCam;
  // (2026-12-11) --cam-extr-fem: take only the rotation block (prior and walk) from the file; the translation keeps
  // the stock prior and walk of that camera (with --cam-extr-rw-* / --cam-extr-fprio-* as usual), no cross terms
  bool camExtrFemRotOnly = false;
  int camExtrFprioCam = -1;

  // Extrinsics of a second IMU as a chain through a camera (docs/imu_extrinsics_chain.md): a
  // comma-separated list imu:camera (an index or a label each, eg "1:0" or
  // "imu-left:camera-slam-left"); for those IMUs the variables are T_Imu_Cam (rigid link to the
  // camera, per calibration window) and T_Imu_BodyImu = T_Imu_Cam * T_Cam_BodyImu is derived.
  // "none": every IMU's T_Imu_BodyImu is its own variable (the direct form). Default: profile, aria
  // "imu-left:camera-slam-left", generic "none". imuExtrParentCamGiven: given on the command line
  // (an entry that names a label the recording does not have, or the body IMU, is an error then;
  // from the profile it is skipped)
  std::string imuExtrParentCam = "none";
  bool imuExtrParentCamGiven = false;

  double imuFactorCalibInflate = 100.0;
  double camIntrFactorCalibInflate = 100.0;
  // multiplies the factory-prior standard deviation of every intrinsic parameter except the first
  // (the focal length): principal point and distortion. A small value (eg 1e-4) holds them at the
  // factory values, as SLAM Dunk's batch does (it refines the focal length only)
  double camIntrFactoryNonFocalInfl = 1.0;
  // intrinsics exempted from --cam-intr-fprio-nonfocal-infl (comma-separated parameter indices,
  // eg Fisheye624 "2,3,4,5,6,7,8": cy and the radial terms)
  std::string camIntrFactoryFreeIdx;
  // (1213b) std multiplier of the --cam-intr-fprio-free-idx indices (default 1: back to the inflated turn-on, as before)
  double camIntrFactoryFreeInfl = 1.0;
  // (1212a) camera labels the exemption applies to, comma-separated (empty: every camera, as before)
  std::string camIntrFactoryFreeCam;
  // (1213a, default off) --fprio-first-window-only: each factory prior (IMU calibration, IMU extrinsics, camera
  // intrinsics, camera extrinsics, focal coupling) only on the FIRST calibration window of its sensor (smallest mean
  // time), with the information of all windows of the spread form summed (the total over the recording unchanged:
  // the filter's one prior at the first frame). Components held by --cam-intr-fprio-nonfocal-infl < 1 (principal
  // point, distortion) keep their per-window prior on every window (fixed states stay fixed).
  bool fprioFirstWindowOnly = false;
  // (1214a, default off) per-(point, camera) constant image offset: every landmark gets, for each camera that
  // observes it other than its reference camera (the camera of its earliest observation; tie: lowest index), one
  // 2-D variable b [px, that camera's image axes] added to the projection of all its observations in that camera
  // (residual sqrtH (proj + b - obs)), with a zero-mean prior b / std per variable. std per observation kind of the
  // (point, camera)'s first observation: photometric (pointCamOffsetStdPx, 0 = off) and corner
  // (pointCamOffsetStdCornerPx, < 0: the photometric value). Cameras whose rows may carry an offset:
  // pointCamOffsetCams (comma-separated indices, empty: all). Control-point landmarks get none.
  double pointCamOffsetStdPx = 0.0;
  double pointCamOffsetStdCornerPx = -1.0;
  std::string pointCamOffsetCams;
  // coupling of the focal lengths (intrinsics index 0) of the two SLAM cameras 0 and 1, both 0: off.
  // camFocalCoupleStd [px]: prior on the difference of their deviations from factory, per calibration
  // window, the windows' informations summing to 1 / std^2 over the recording (weights as the
  // factory prior: number of key rigs of the window). camFocalCoupleRwStd [px/sqrt(s)]: random walk
  // on the difference of their changes between consecutive calibration windows
  double camFocalCoupleStd = 0.0;
  double camFocalCoupleRwStd = 0.0;
  // SLAM Dunk parity (2026-12-10): prior on the stereo baseline length |c1 - c0| (camera centres of
  // cameras 0 and 1 in the body frame) per calibration window, centred on the factory length, std [m]
  // (SLAM Dunk: 5e-4 per 5 s chunk); 0: off
  double camBaselinePriorStd = 0.0;
  // diagnostic: observations below this image row (base resolution) get their cost scaled by
  // visualRowWeight (0: not added); < 0: off
  double visualRowWeightBelow = -1.0;
  double visualRowWeight = 1.0;
  // per observation kind (obs_kinds.csv of the pls dir) and camera, control points excepted (1211j, default empty =
  // off): comma-separated 'kind:v' or 'kind@cam:v' (kind@cam wins over kind; unlisted 1). Weight: cost w x rho(s)
  // (outside the loss); sigma: sqrtH / v (inside the loss, enters the adaptive median); loss scale: the robust loss's
  // scale (Cauchy scale, Huber radius and cutoff) x v after the adaptive rule
  std::string visualKindWeight;
  std::string visualKindSigma;
  std::string visualKindLossScale;

  // IMU temperature (branch imu_thermal). imuTempCsv: comma-separated files with t_ns in the first
  // column and the temperature [degC] in the last (eg the expo_cam<k>.csv of the pls dir: the camera
  // sensor temperatures, integer degrees, as SLAM Dunk's batch uses); the samples of all plain files are
  // pooled into the default series and smoothed with a centered moving average of imuTempSmoothSec.
  // Entries 'label=path' (IMU label of the calibration, eg imu-left=/x/b.csv) give that IMU a series of
  // its own (same pooling and smoothing, own reference temperature); IMUs without one use the default
  // series (the plain files, or the first labelled series without plain files). The camera walks use the
  // default series. Groups below are "gyro bias, accel bias, gyro scale, accel scale" (scales in
  // VI-BA's tangent: inverse scale).
  std::string imuTempCsv;
  double imuTempSmoothSec = 20.0;
  // causal first-order low-pass of the IMU series after the moving average, time constant [s]: one
  // value for all IMUs or one per IMU in the order of the calibration's IMUs (0: off); the reference
  // temperature of a lagged series is the mean of the filtered samples
  std::string imuTempLagSec = "0";
  // temperature -> calibration curves: prior std of the linear coefficients [unit/degC] and of the
  // quadratic ones [unit/degC^2] per group (0: group not modeled); the IMU calibration random walk
  // becomes next - prev - c1 * dT - c2 * d(T - Tref)^2, Tref = mean temperature
  std::string imuTempSlopeStd = "0,0,0,0";
  std::string imuTempQuadStd = "0,0,0,0";
  // random walk widened by the temperature change between windows: variance += c * |dT|^pow per group
  std::string imuTempRwVar = "0,0,0,0";
  double imuTempRwPow = 1.0;
  // camera walks widened with the temperature change of the window (same temperature as above): variance
  // c * |dT|^imuTempRwPow added per window, c for 'intrinsics projection (f, cx, cy), extrinsics rotation,
  // extrinsics translation' (rad^2, m^2 per degC^pow; px^2 for the projection)
  std::string camTempRwVar = "0,0,0";
  // per-group factors of the walk variances (W): IMU 'gyro bias,accel bias,gyro scale,accel scale,
  // gyro nonorth,accel nonorth' with optionally two more, 'reference-IMU time offset,gyro-accel time
  // offset' (6 or 8 values; with 6 the time offsets keep factor 1); camera intrinsics
  // 'projection,distortion'; camera extrinsics (all cameras, on top of --cam-extr-rw-*-infl)
  // 'rotation,translation'
  std::string imuRwGroupInfl = "1,1,1,1,1,1";
  // Diagonal inertial weighting 'g,a[,rotFloor,posFloor]' (empty: off, the information matrix is the
  // inverse of the preintegration covariance). When given, every inertial factor gets a diagonal
  // information matrix from its time span dt [s] (between its two key rigs): sigmas rotation
  // g sqrt(dt) + rotFloor [rad], velocity a sqrt(dt) [m/s], position a sqrt(dt) dt / 2 + posFloor [m]
  // (rotFloor default 1e-4, posFloor 1e-3); SLAM Dunk's weighting is g = 5e-4, a = 3e-3.
  std::string inertialDiagSigmas;
  // Clipped (saturated) IMU samples: measurement ranges per IMU in the order of imu_ids,
  // comma-separated, accelerometer [m/s^2] and gyro [rad/s] (empty, or 0 for an IMU: no check). A
  // sample is clipped when |value| of any axis of its RAW reading (as in imu_samples_<label>.csv)
  // >= range * (1 - imuClipMargin). Every inertial factor whose integration interval uses a clipped
  // sample of its IMU gets its information matrix divided by imuClipInfl^2 (sigmas x imuClipInfl).
  std::string imuClipAccel;
  std::string imuClipGyro;
  double imuClipMargin = 0.002;
  double imuClipInfl = 100.0;
  // set by applyDeviceProfile (aria profile, neither --imu-clip-accel nor --imu-clip-gyro given):
  // the ranges come from the IMU labels instead (imuClipInit): imu-left (BMI263) accel 39.2266
  // m/s^2 (4 g) and gyro 8.7266 rad/s (500 deg/s), the ceilings seen in the LaMAria recordings;
  // every other IMU 0 (no ceiling seen); --imu-clip-margin default 0.005 then (2026-12-11)
  bool imuClipFromProfile = false;
  std::string camIntrRwGroupInfl = "1,1";
  std::string camExtrRwGroupInfl = "1,1";
  // extended IMU model, gyro g-sensitivity: random walk variance per second (< 0: default 1e-14)
  // and total prior std over the recording, not inflated (< 0: turn-on 1e-4 x --imu-calib-fprio-infl
  // per window)
  double imuExtGSensRwVar = -1.0;
  // diagnostic soft pose prior: positions pulled toward a reference trajectory (open_loop_trajectory
  // csv format, matched by tracking timestamp) with this std [m]; rotations free. Every pass uses
  // the same reference.
  std::string posePriorCsv;
  double posePriorPosStd = 0.05;
  // segment breaks (SingleSessionProblem::SegmentJunction): csv, one line per gap of tracking,
  // t_ka_us,t_kd_us,c_xx,c_xy,c_xz,c_xpsi,c_yy,c_yz,c_ypsi,c_zz,c_zpsi,c_psipsi: two consecutive key
  // rigs between which the IMU is not integrated (no inertial factor, no scale step), joined by a
  // junction factor on their relative pose in 4 dof (x, y, z, heading), held with
  // segmentBreakSdM / segmentBreakSdRad in the open-loop passes and with the file's covariance
  // (x, y, z [m], psi [rad]) in the loop stage
  std::string segmentBreaks;
  double segmentBreakSdM = 1e-3;
  double segmentBreakSdRad = 1e-5;
  // control points (docs/control_points.md): csv point_id,name,x,y,z,sigma_x,sigma_y,sigma_z of
  // landmarks of session_observations.csv at surveyed world positions (nan: no value on that
  // axis); a quadratic prior on each listed landmark, kept in world coordinates and exempt from
  // every gate. Switches off the scale and yaw-drift knots and the --earth-rate-gps heading prior.
  std::string controlPointsCsv;
  double controlPointsSigmaInfl = 1.0; // multiplies the sigmas of the file
  double imuExtGSensPriorStd = -1.0;
  // --imu-accel-scale-prior-std / --imu-accel-nonorth-prior-std (build_parity 2026-12-10): factory prior of every IMU's
  // accelerometer scale / non-orthogonality as a total over the recording, not inflated (<= 0: off, the per-window turn-on)
  double imuAccelScalePriorStd = -1.0;
  double imuAccelNonorthPriorStd = -1.0;
  // two-IMU ladder (2026-12-10, all default off), for the IMUs after the body IMU only:
  // --imu2-extr-prior-std 'pos_m,rot_rad': factory prior of the extrinsics T_Imu_BodyImu as a total std over the recording
  //   (replaces the per-window turn-on x --imu-extr-fprio-infl for those IMUs)
  // --imu2-accel-cal-prior-std: factory prior of the accelerometer scale and non-orthogonality, total std over the recording
  // --imu2-accel-bias-tie-std [m/s^2]: per pair of calibration variables (same rigs), prior on b_a(imu) - R_imu_body b_a(body)
  std::string imu2ExtrPriorStd;
  double imu2AccelCalPriorStd = -1.0;
  double imu2AccelBiasTieStd = -1.0;
  // gyro g-sensitivity structure: full (9 elements), diagonal (3), isotropic (G = k I, 1)
  std::string imuExtGSensMode = "full";
  double imuExtrFactorCalibInflate = 100.0;
  double camExtrFactorCalibInflate = 100.0;

  bool recomputedPreIntegrations = false;

  bool optimizeDetectorBias = false;

  bool verbose = false;
  bool simpleStats = false;

  double imuLossRadius = kImuErrorHuberLossWidth;
  double imuLossCutoff = kImuErrorHuberLossCutoff;

  bool noRgb = false;

  // Sky points. A track is left out when, from all the cameras that see it, the triangulated
  // point is at least skyMinElevationDeg above the horizon (the horizon being orthogonal to
  // gravity) and far: farther than skyMinDist meters, or than skyMinDistOverBaseline times the
  // largest distance between two of its cameras (each test is off when 0). Applied from pass
  // skyFromPass on (see --num-passes), when the trajectory is good enough for "far" to mean it.
  double skyMinElevationDeg = 5.0;
  double skyMinDist = 0.0;
  double skyMinDistOverBaseline = 0.0;
  int skyFromPass = 2;

  // Aria's factory time offsets of gyroscope and accelerometer are instantaneous: the sample
  // stamped s is the value at s - offset. The pre-integration holds a sample over the interval
  // that ENDS at its (offset-corrected) stamp, so the offset to use is the factory one minus
  // half a sample period (what MPS's online calibration reports). Applied to the factory
  // calibration (prior) and to an online calibration that still equals it. On in the aria profile;
  // off in the generic one (the TUM-VI / EuRoC converters shift the IMU stamps themselves).
  bool imuHalfSample = false;
  // The accelerometer samples are this much later than the factory offset says (ms; measured
  // between the two IMUs of a device: glasses A +0.37 on imu-right, glasses B -0.18). 0: off.
  double accelLaterMs = 0.0;

  // Gravity as a function of time: one vector every gravityKnotSec seconds (0: one constant world
  // gravity), an inertial factor uses the linear interpolation at its mid time. Each knot has a
  // prior at the nominal gravity and a random walk to the next knot, with separate standard
  // deviations [m/s2] for the vertical component (magnitude) and the horizontal ones
  // (direction). A non-positive direction std holds the direction.
  double gravityKnotSec = 0.0;
  double gravityMagStd = 0.05;
  double gravityDirStd = 0.0;
  double gravityRwMagStd = 0.005;
  double gravityRwDirStd = 0.0;
  // nominal gravity magnitude = gravityScale * 9.81 (to check the scale symmetry)
  double gravityScale = 1.0;

  // Rotation of the Earth about the local vertical [rad/s] (7.292e-5 * sin(latitude); positive in
  // the northern hemisphere), taken out of the gyroscope's rotation in the inertial factors. The
  // horizontal component needs the direction of north and is left to the gyroscope bias. 0: off.
  // Location dependent: the aria profile sets the value at 47.4 deg north (Zurich, the LaMAria
  // recordings), 5.365e-5; the generic profile 0. Give the value of the place of the recording.
  double earthRateUp = 0.0;
  // Full angular velocity of the Earth in world coordinates 'x,y,z' [rad/s] (world z is up): when
  // not empty it replaces (0, 0, earthRateUp), the horizontal part 7.292e-5 * cos(latitude) towards
  // north. Empty (default): earthRateUp alone.
  std::string earthRateWorld;
  // > 0: the horizontal components (world x, y) of the Earth's angular velocity are estimated, one
  // global variable with a zero-mean prior of this std [rad/s] on each component, starting at the x,
  // y of earthRateWorld (or 0); the vertical one stays the given value. 0 (default): not estimated.
  // A horizontal Earth rate (estimated or given) switches the yaw-drift knots off (the inertial
  // factor is then not invariant under a yaw of the world, which the knots rely on).
  double earthRateHorizontalStd = 0.0;
  // Not empty: a CSV of GPS fixes ('t_ns,lat_deg,lon_deg,alt_m,acc_m', device clock, acc_m the
  // horizontal accuracy [m]). At the start of every pass the key-rig positions are fitted to the
  // fixes (2D rigid transform, robust), which gives north in the world frame; the Earth rate is
  // then the full vector 7.292115e-5 * (cos(lat) north + sin(lat) up), lat the mean latitude of the
  // fixes; it replaces earthRateUp / earthRateWorld and is fixed during the pass. The yaw-drift
  // knots stay on with it (the factor is evaluated with the fixed vector).
  std::string earthRateGps;
  // fixes with a worse reported accuracy [m] are not used
  double earthRateGpsMaxAcc = 20.0;
  // > 0: prior on the heading (rotation about world z) of the first key rig at its value at the
  // pass start, this std [rad], with earthRateGps (a fixed horizontal Earth rate makes the global
  // yaw observable from the gyroscopes, which could turn the frame away from the GPS alignment).
  // 0 (default): off, the heading is free (eg 1e-4 to hold it)
  double earthRateGpsYawPriorStd = 0.0;
  // (not an option) azimuth of north [deg] found by the previous pass, for the log; NaN: none
  double earthRateGpsPrevAzimuthDeg = std::numeric_limits<double>::quiet_NaN();

  // Scale of the IMU's metric as a function of time: one factor every scaleKnotSec seconds (0:
  // off), linearly interpolated at the mid time of an inertial factor, that multiplies gravity and
  // the integrated accelerometer signal together (velocity and position increments). Where the
  // trajectory is too large by some factor the knots go to that factor: a slow scale drift of the
  // trajectory, which otherwise needs a coordinated move of all poses, becomes a local variable.
  // Each knot has a prior at 1 and a random walk to the next knot.
  // The knots are used in a stage at the start of each pass: scaleKnotIterations iterations with
  // the knots, then the trajectory and the points are divided by them and they are set back to 1
  // (scaleKnotStages times); the optimization proper follows without them. The knots of one
  // minute are known to about 0.1 % from the IMU: more iterations or a loose random walk put that
  // noise into the trajectory.
  // scaleKnotIterations = 0: the knots stay in for the whole optimization and are written to
  // scale_knots.csv (the caller straightens).
  double scaleKnotSec = 60.0;
  double scaleKnotStd = 0.05;
  double scaleKnotRwStd = 0.003;
  int scaleKnotIterations = 1;
  int scaleKnotStages = 1;

  // Yaw-drift knots (viba/problem/YawDrift.h): the rate [rad/s] at which the trajectory turns
  // about the vertical, constant on intervals of at least yawKnotSec seconds (0: none), longer
  // where needed for no point track to cover more than two intervals. They
  // over-parametrize the trajectory without changing the problem (the factors see the variables
  // with the drift applied), stay in for the whole optimization and are put into the trajectory
  // before every iteration. The prior (std yawKnotRateStd, at 0) is therefore a damping of the
  // step of one iteration: the knots are meant for small adjustments, and with a loose prior
  // (1e-2 rad/s and 1 m/s, the defaults until 2026-12-04) one average step can throw the
  // trajectory kilometres away once the damping is small (sequence_3_7, Earth rate from GPS);
  // yawKnotRateRwStd > 0 adds a random walk between neighbours. They need the scale knots, and
  // work in open loop only (a landmark seen again much later would join far intervals), with
  // hosted points, one IMU and a free trajectory (otherwise they are left out).
  double yawKnotSec = 30.0;
  double yawKnotRateStd = 1.75e-5;
  double yawKnotRateRwStd = 0.0;
  // > 0: the knots also hold a velocity at which the positions drift (prior std [m/s], at 0)
  double yawKnotShiftStd = 3e-4;

  // Parasitic light row time of the Aria SLAM cameras (OV7251: the storage node of a pixel keeps
  // collecting light, with relative sensitivity plsEps, until its row is read, plsT0Ms + row *
  // plsRowUs after the exposure). What row y of an image with exposure te shows is later than the
  // time stamp by D(y, te) = eps w (te + w) / 2 / (te + eps w), w = t0 + y t_row, attenuated when
  // the ghost is smeared over more than the size of a feature (plsSmearPx for photometric
  // patches, plsSmearCornerPx for corner tracks: observations of kind 0 in obs_kinds.csv).
  // The observation is taken at frame time + plsScale * D (the rolling-shutter visual factors).
  // Needs the exposure of every image: expo_cam<k>.csv (t_ns, exposure_s, ...) in plsDir (default:
  // the input folder); without these files the model is off. plsScale: 1 in the aria profile, 0
  // (off) in the generic one. The other values are those fitted on the Aria SLAM cameras.
  double plsScale = 0.0;
  double plsEps = 1.0 / 89.0;
  double plsT0Ms = 0.35;
  double plsRowUs = 19.0;
  double plsSmearPx = 0.8;
  double plsSmearCornerPx = 5.0;
  std::string plsDir;
};

struct OptimizerSettings {
  void
  addCommandLine(CLI::App& app, const std::string& group = "Optimizer", bool skipAdvanced = false);

  // pass: 1 for the first pass (--initial-damping), > 1 for the later ones
  // (--later-pass-initial-damping)
  small_thing::Optimizer::Settings getSettings(int pass = 1) const;

  int maxNumIterations = 250;
  // direct (default; "auto" is the same) or one of the iterative solvers. There is no automatic
  // switch to an iterative solver: PCG with Gauss-Seidel does not converge at low damping, and the
  // direct solver's memory grows linearly (1.7 GB at 10 130 key rigs).
  std::string linearSolverArg = "direct";
  // order in which the direct solver eliminates the reduced system (key rigs, calibration, knots,
  // after the points): "time" (default: key rigs by timestamp, a calibration window or knot after
  // the last key rig it couples, global variables last) or "amd" (BaSpaCho's fill-reducing order).
  // The problem is a band in time; on R_11_5cp with the row-time model AMD gives a factor of
  // 4.3 GB and 3 min 15 s per factorization, the time order 1.7 GB and 28 s (same iterates).
  std::string eliminationOrderArg = "time";
  int pcgMaxIterations = 40;
  bool dontOptimize = false;
  bool verifyJacobians = false;
  unsigned int numThreads = 8;

  // Damping and stopping schedule. The joint corrections of trajectory and points (scale, heading)
  // only happen once the damping is low; with the optimizer's own schedule (x0.7 per good step,
  // from 1e-5) that takes 20-30 iterations, and most of a run is spent after the result is final.
  // Hence: the damping comes down by 10 per good step to a floor of 1e-11, a later pass (which
  // starts from the result of the previous one) starts at 1e-9, and the tolerances only count once
  // the damping is at its floor (3 iterations in a row stop the optimization).
  double initialDamping = 1e-5;
  double laterPassInitialDamping = 1e-9;
  double minDamping = 1e-11;
  double dampingGoodFactor = 0.1;
  double relativeCostTolerance = 1e-8;
  double absoluteCostTolerance = 0.02;
  // an iteration that moves no key rig by more than this [mm] counts as converged (ark_vi_ba; 0:
  // off)
  double stopStepMm = 0.5;
  // with --stop-step-mm: the iteration must also turn no key rig by more than this [rad] (0: no
  // condition on the rotation). SLAM Dunk's batch stops at 1e-5 m and 1e-7 rad.
  double stopStepRad = 0.0;
  // with --stop-step-mm: the step condition is not looked at before this iteration (SLAM Dunk: 12)
  int stopStepMinIterations = 0;
  // the optimizer's stop on the size of the step relative to the variables (rms; 0: off)
  double variablesTolerance = 1e-5;

  int triggerDebuggingOfNonlinearities = -1;
};

} // namespace visual_inertial_ba
