/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <CLI/CLI.hpp>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <viba/common/Settings.h>
#include <exception>
#include <fstream>
#include <iostream>
#include <optional>

#include <logging/Checks.h>
#define DEFAULT_LOG_CHANNEL "ViBa::Settings"
#include <logging/Log.h>

namespace visual_inertial_ba {

constexpr char CalibInitArgSpec[] =
    "imu-calib|imu-extr|imu-all|cam-intr|cam-extr|cam-all|all-extr|all";
constexpr char TrajectoryInitArgSpec[] = "pose|vel|omega|all";
constexpr char ImuEstArgSpec[] =
    "gyro-bias|accel-bias|gyro-scale|accel-scale|gyro-nonorth|accel-nonorth|\n"
    "  reference-imu-time-offset|gyro-accel-time-offset|all|all-but-time-offsets|\n"
    "  all-but-biases|all-but-biases-and-scales|all-non-orths|all-time-offsets|\n"
    "  extended model (off by default): gyro-g-sensitivity|accel-axes-offset|gyro-nonlin-2|gyro-nonlin-3|\n"
    "  accel-nonlin-2|accel-nonlin-3";

void InitSettings::addCommandLine(CLI::App& app) {
  app.add_option(
         "--profile",
         profile,
         "Device profile, the defaults of the options that depend on the device (options given "
         "here are kept). aria (Project Aria glasses, LaMAria): --pls-scale 1, --imu-half-sample 1, "
         "--earth-rate-up 5.365e-5 (Zurich), clipped-sample check of imu-left (accel 39.2266 m/s^2, gyro "
         "8.7266 rad/s, --imu-clip-margin 0.005; not when --imu-clip-accel or --imu-clip-gyro is given); "
         "generic (eg TUM-VI, EuRoC): none of these. auto "
         "(default): aria when the factory calibration has the cameras camera-slam-left and "
         "camera-slam-right, generic otherwise")
      ->check(CLI::IsMember({"auto", "aria", "generic"}));
  app.add_option(
         "--imu-calib-rw-infl",
         imuRWinflate,
         "Inflate factor for IMU calibration random walk covariances")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-intr-rw-infl",
         camIntrRWinflate,
         "Inflate factor for Cam intrinsics random walk covariances")
      ->group("Factor Weighting");
  app.add_option(
         "--imu-extr-rw-infl",
         imuExtrRWinflate,
         "Inflate factor for IMU extrinsics random walk covariances")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-extr-rw-infl",
         camExtrRWinflate,
         "Inflate factor for Cam extrinsics random walk covariances")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-extr-rw-rot-infl",
         camExtrRWRotInfl,
         "Extra inflation of the camera extrinsics random walk variance, rotation part (default 1)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-extr-rw-pos-infl",
         camExtrRWPosInfl,
         "Extra inflation of the camera extrinsics random walk variance, translation part (default 1)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-extr-rw-cam",
         camExtrRWCam,
         "Camera index the two options above apply to (default -1: all cameras)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-focal-rw-std",
         camFocalRwStd,
         "> 0: focal-length random walk of every camera, std in px per sqrt(s), replacing the stock 1e-3 on the focal "
         "only (principal point and distortion unchanged); SLAM Dunk's FOCAL_RW 0.035 px per 5 s = 0.01565 "
         "(build_parity 2026-12-10, default 0: stock)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-focal-temp-std",
         camFocalTempStd,
         "> 0: thermal focal model f = f_walk + k_cam (T_lag - T_ref), one coefficient k_cam [px/degC] per camera with "
         "a zero-centred prior of this std, entering the focal walk; T from --imu-temp-csv (default series), low-passed "
         "with --cam-focal-temp-lag-sec (build_parity 2026-12-11, default 0: off)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-focal-temp-lag-sec",
         camFocalTempLagSec,
         "Time constant [s] of the causal first-order low-pass of the temperature for --cam-focal-temp-std (default 0: "
         "none)")
      ->group("Factor Weighting");
  app.add_option("--cam-intr-dc-rw-std", camIntrDcRwStd,
         "Decentering group walk \"pp,ps\": std per sqrt(s) of cx, cy [px] and of p0, p1, s0..s3 [px at the image edge, "
         "--cam-intr-dc-edge-px]; 0 leaves that subgroup as before. Their per-window factory prior becomes a total "
         "over the recording, --cam-intr-dc-prior-std (build_parity 2026-12-11, default empty: off)")
      ->group("Factor Weighting");
  app.add_option("--cam-intr-dc-prior-std", camIntrDcPriorStd,
         "Total prior std over the recording \"pp,ps\" of the walked decentering parameters (same units as "
         "--cam-intr-dc-rw-std; default 0.5,0.5)")
      ->group("Factor Weighting");
  app.add_option("--cam-intr-dc-cam", camIntrDcCam, "Camera label for --cam-intr-dc-rw-std (default empty: all)")
      ->group("Factor Weighting");
  app.add_option("--cam-intr-dc-edge-px", camIntrDcEdgePx,
         "Image-edge radius [px] for the p / s units of --cam-intr-dc-* (default 320)")
      ->group("Factor Weighting");
  app.add_option("--imu-extr-rw-rot-infl", imuExtrRwRotInfl,
         "IMU extrinsics walk: variance factor of the rotation only, on top of --imu-extr-rw-infl (build_parity "
         "2026-12-11, default 1)")
      ->group("Factor Weighting");
  app.add_option("--cam-pp-temp-std", camPpTempStd,
         "Thermal principal point: cx, cy = factory + K (T_lag - T_ref) + walk, K per camera with this prior std "
         "[px/degC] (T_lag: --imu-temp-csv low-passed by --cam-focal-temp-lag-sec; build_parity 2026-12-11, default 0: "
         "off)")
      ->group("Factor Weighting");
  app.add_option("--cam-ps-temp-std", camPsTempStd,
         "Thermal tangential + thin-prism terms (p0, p1, s0..s3), as --cam-pp-temp-std, prior std in px at the image "
         "edge (--cam-intr-dc-edge-px) per degC (default 0: off)")
      ->group("Factor Weighting");
  app.add_option("--cam-intr-temp-cam", camIntrTempCam,
         "Camera label for --cam-pp-temp-std / --cam-ps-temp-std (default empty: all)")
      ->group("Factor Weighting");
  app.add_option("--cam-extr-temp-std", camExtrTempStd,
         "Thermal extrinsics of --cam-extr-temp-cam: T_Cam_BodyImu = Exp(K (T_lag - T_ref)) factory + walk, K (6, "
         "translation, rotation) with prior std \"pos,rot\" [m/degC, rad/degC] (default empty: off)")
      ->group("Factor Weighting");
  app.add_option("--cam-extr-temp-cam", camExtrTempCam, "Camera label for --cam-extr-temp-std (default camera-slam-left)")
      ->group("Factor Weighting");
  app.add_option("--omega-prior-half-ms", omegaPriorHalfMs,
         "> 0: rig omega prior from each IMU's raw samples smoothed over +- this [ms] about the rig time, compensated "
         "with that IMU's calibration variable (a factor on it) (build_parity 2026-12-11, default 0: stock prior, one "
         "sample, 10 deg/s)")
      ->group("Factor Weighting");
  app.add_option("--omega-prior-fit", omegaPriorFit, "mean (default) or linear: the smoothing of --omega-prior-half-ms")
      ->group("Factor Weighting");
  app.add_option("--omega-prior-bias-std", omegaPriorBiasStd,
         "--omega-prior-half-ms: the bias part of the prior std [rad/s] (default 1e-3)")
      ->group("Factor Weighting");
  app.add_option("--omega-prior-std-scale", omegaPriorStdScale,
         "--omega-prior-half-ms: multiplies the prior std (default 1)")
      ->group("Factor Weighting");
  app.add_option("--omega-prior-imus", omegaPriorImus,
         "--omega-prior-half-ms: the IMU indices (comma-separated) that get the prior (default empty: all)")
      ->group("Factor Weighting");
  app.add_option("--imu2-gyro-temp-slope-std", imu2GyroTempSlopeStd,
         "IMUs after the body IMU: gyro-bias thermal slope prior std [rad/s/degC], replacing that group of "
         "--imu-temp-slope-std (build_parity 2026-12-11, default <= 0: unchanged)")
      ->group("IMU extended model");
  app.add_option("--imu-gyro-temp-slope-prior", imuGyroTempSlopePrior,
         "device prior on the gyro-bias thermal slope, 'imu,mx,my,mz,std[;imu,...]' (IMU index, mean per axis and std "
         "in rad/s/degC); replaces the zero-mean prior of that IMU's gyro-bias slope; needs the gyro-bias slope of "
         "--imu-temp-slope-std on; index > 0 applies to every IMU after the body IMU (build_parity 2026-12-11, "
         "default empty: off)")
      ->group("IMU extended model");
  app.add_option("--imu2-gyro-bias-rw-infl", imu2GyroBiasRwInfl,
         "IMUs after the body IMU: factor on the gyro-bias walk variance (build_parity 2026-12-11, default 1)")
      ->group("IMU extended model");
  app.add_option("--imu2-rw-group-infl", imu2RwGroupInfl,
         "IMUs after the body IMU: walk variance factors per group (as --imu-rw-group-infl, 6 or 8 values), on top of "
         "--imu-rw-group-infl (build_parity 2026-12-11, default empty: none)")
      ->group("IMU extended model");
  app.add_option("--cam-extr-fem", camExtrFem,
         "FEM-derived extrinsics link of one camera (par/mk_fem_link.py text file): its factory prior and walk replaced "
         "by the file's full covariances (build_parity 2026-12-11, default empty: off)")
      ->group("Factor Weighting");
  app.add_option("--cam-extr-fem-prior-scale", camExtrFemPriorScale,
         "Std multiplier of the --cam-extr-fem prior (default 1)")
      ->group("Factor Weighting");
  app.add_option("--cam-extr-fem-rw-scale", camExtrFemRwScale,
         "Std multiplier of the --cam-extr-fem walk (default 1)")
      ->group("Factor Weighting");
  app.add_option("--cam-extr-anchor-prior-std", camExtrAnchorPriorStd,
         "With --cam-extr-fem: factory extrinsics prior of the other cameras as a total std over the recording, "
         "'pos_m,rot_rad' (default empty: unchanged)")
      ->group("Factor Weighting");
  app.add_flag("--cam-extr-fem-rot-only", camExtrFemRotOnly,
         "--cam-extr-fem: rotation block only (prior and walk); the translation keeps the stock prior and walk, no "
         "cross terms (build_parity 2026-12-11)")
      ->group("Factor Weighting");
  app.add_option("--cam-extr-anchor-cam", camExtrAnchorCam,
         "Camera label the --cam-extr-anchor-* options apply to (default empty: with --cam-extr-fem every other camera; "
         "required without it) (build_parity 2026-12-11)")
      ->group("Factor Weighting");
  app.add_option("--cam-extr-anchor-rw-std", camExtrAnchorRwStd,
         "With --cam-extr-fem: extrinsics walk of the other cameras, 'pos_m,rot_rad' per sqrt(s), replacing the stock "
         "walk and its inflations (default empty: unchanged)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-rig-rot-std",
         camRigRotStd,
         "> 0: one global rotation of the camera rig relative to the body (accel) frame, shared by the centres of all "
         "camera factory extrinsics priors (which stay per window), with a zero-centred prior of this std [rad]; "
         "SLAM Dunk's accel-alignment prior is 0.01. Use with --pass-carry (build_parity 2026-12-10, default 0: off)")
      ->group("Factor Weighting");
  app.add_flag(
         "--calib-window-fixed-grid",
         calibWindowFixedGrid,
         "Calibration windows (IMU, intrinsics, extrinsics) on a fixed grid from the first key frame, window "
         "floor((t - t0) / 5 s) as SLAM Dunk's chunks (build_parity 2026-12-10, default off: greedy windows)")
      ->group("Factor Weighting");
  app.add_option(
         "--imu-calib-window-sec",
         imuCalibWindowSec,
         "Time length [s] of the IMU calibration windows (one IMU calibration variable per window and IMU, random "
         "walk between consecutive windows with the actual time between them; factory priors spread by key-rig "
         "counts). Camera intrinsics / extrinsics windows: --cam-calib-window-sec (1211o); IMU extrinsics windows "
         "stay at 5 s. With "
         "--calib-window-fixed-grid the IMU grid has this step. Eg 0.5: one window per key-rig interval "
         "(build_parity 1211k, default 5: stock)")
      ->check(CLI::PositiveNumber)
      ->group("Factor Weighting");
  app.add_option(
         "--cam-calib-window-sec",
         camCalibWindowSec,
         "Time length [s] of the camera intrinsics and extrinsics calibration windows (one variable per window and "
         "camera, random walk between consecutive windows with the actual time between them; factory priors spread "
         "by key-rig counts, so their total over the recording does not change; --cam-baseline-prior-std, meant per "
         "5 s window, gets std x sqrt(5 / this)). IMU extrinsics windows stay at 5 s. With --calib-window-fixed-grid "
         "the camera grid has this step. Eg 0.05: one window per key rig (build_parity 1211o, default 5: stock)")
      ->check(CLI::PositiveNumber)
      ->group("Factor Weighting");
  app.add_option(
         "--cam-focal-fprio-scale-cam",
         camFocalFprioScaleCam,
         "Per-camera multipliers \"<cam>:<factor>,...\" (camera = index or label) of the focal-length factory prior "
         "std, on top of --cam-intr-fprio-infl; principal point and distortion unchanged; eg 0:1.4108,1:1.4108 "
         "(build_parity 1211o, default empty: 1)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-focal-rw-scale-cam",
         camFocalRwScaleCam,
         "Per-camera multipliers \"<cam>:<factor>,...\" (camera = index or label) of the focal-length random-walk "
         "std (the --cam-focal-rw-std value, or the stock walk); eg 0:1.407,1:1.407 (build_parity 1211o, default "
         "empty: 1)")
      ->group("Factor Weighting");
  app.add_option(
         "--point-init-csv",
         pointInitCsv,
         "Start the listed points from this file instead of triangulating them: a causal estimator's points.txt (id "
         "n_rows n_used host_line host_cam X Y Z rho iterations cost status; rows with status 0 and finite X Y Z) or "
         "plain 'id X Y Z' rows ('#' comments, blanks or commas). A listed track keeps all its observations at used "
         "key rigs (no RANSAC, no inlier gate, no minimum count) less those whose projection fails; tracks not "
         "listed as before. First pass only: later passes (--num-passes) re-triangulate every track from their "
         "input (build_parity 1211o, default empty: off)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-extr-fprio-rot-scale",
         camExtrFprioRotScale,
         "Multiplies the rotation std of the camera extrinsics factory prior (camera --cam-extr-fprio-cam); eg 1e-6 "
         "holds the camera-IMU rotation at factory (default 1)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-extr-fprio-cam",
         camExtrFprioCam,
         "Camera index --cam-extr-fprio-rot-scale applies to (default -1: all cameras)")
      ->group("Factor Weighting");
  app.add_option(
         "--imu-extr-parent-cam",
         imuExtrParentCam,
         "Extrinsics of a second IMU as a chain through a camera: comma-separated imu:camera "
         "(index or label each, eg 1:0 or imu-left:camera-slam-left); the variables of those IMUs "
         "are then T_Imu_Cam per calibration window, T_Imu_BodyImu = T_Imu_Cam * T_Cam_BodyImu; "
         "none: T_Imu_BodyImu variables (the direct form). See docs/imu_extrinsics_chain.md "
         "(default: profile, aria imu-left:camera-slam-left, generic none)")
      ->group("Factor Weighting");

  app.add_option(
         "--imu-calib-fprio-infl",
         imuFactorCalibInflate,
         "Inflate factor for IMU calibration factor calibration prior (default: 100.0)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-intr-fprio-infl",
         camIntrFactorCalibInflate,
         "Inflate factor for Cam intrinsics factor calibration prior (default: 100.0)")
      ->group("Factor Weighting");
  app.add_option("--imu-temp-csv", imuTempCsv,
         "IMU temperature source: comma-separated csv files, t_ns first column, degC last (eg pls-dir/expo_cam0.csv); "
         "plain paths are pooled into the default series, 'label=path' (eg imu-left=/x/b.csv) gives that IMU its own "
         "series; IMUs without one and the camera walks use the default series")
      ->group("IMU temperature");
  app.add_option("--imu-temp-smooth-sec", imuTempSmoothSec, "Centered moving average of the temperature (default 20 s)")
      ->group("IMU temperature");
  app.add_option("--imu-temp-lag-sec", imuTempLagSec,
         "Causal first-order low-pass of the IMU temperature after the moving average, time constant [s]: one value, "
         "or one per IMU in the order of the calibration (eg 0,240) (default 0 = off)")
      ->group("IMU temperature");
  app.add_option("--imu-temp-slope-std", imuTempSlopeStd,
         "Temperature curves, linear coefficient prior std per group 'gyro bias,accel bias,gyro scale,accel scale' (0 = off)")
      ->group("IMU temperature");
  app.add_option("--imu-temp-quad-std", imuTempQuadStd,
         "Temperature curves, quadratic coefficient prior std per group (0 = off)")
      ->group("IMU temperature");
  app.add_option("--imu-temp-rw-var", imuTempRwVar,
         "IMU calibration random walk variance added per window: c * |dT|^pow, c per group (0 = off)")
      ->group("IMU temperature");
  app.add_option("--cam-temp-rw-var", camTempRwVar,
         "Camera walks widened by c * |dT|^pow per window (temperature of --imu-temp-csv), c for 'intrinsics f/cx/cy [px^2], extrinsics rotation [rad^2], extrinsics translation [m^2]' (0 = off)")
      ->group("IMU temperature");
  app.add_option("--imu-rw-group-infl", imuRwGroupInfl,
         "Factors of the IMU calibration walk variances per group 'gyro bias,accel bias,gyro scale,accel scale,gyro nonorth,accel nonorth' "
         "(6 values), optionally followed by 'reference-IMU time offset,gyro-accel time offset' (8 values; with 6 these two stay 1) "
         "(default 1,1,1,1,1,1)")
      ->group("Factor Weighting");
  app.add_option("--inertial-diag-sigmas", inertialDiagSigmas,
         "Diagonal inertial weighting 'g,a[,rotFloor,posFloor]': every inertial factor's information is diagonal, from its time "
         "span dt [s], sigmas rotation g sqrt(dt) + rotFloor [rad], velocity a sqrt(dt) [m/s], position a sqrt(dt) dt / 2 + "
         "posFloor [m] (floors default 1e-4, 1e-3; SLAM Dunk: 5e-4,3e-3); replaces the preintegration covariance (default: off)")
      ->group("Factor Weighting");
  app.add_flag("--imu-secondary-accel-main-gyro", imuSecondaryAccelMainGyro,
         "IMUs after the body IMU as accelerometers only: preintegrated with the body IMU's gyro (rotated by the current "
         "extrinsics), their own gyro calibration out of the factor; use a large gyro sigma in "
         "--inertial-diag-sigmas-extra (default: off)")
      ->group("Factor Weighting");
  app.add_flag("--imu-secondary-accel-time", imuSecondaryAccelTime,
         "With --imu-secondary-accel-main-gyro: estimate the secondary accelerometer's time offset against the body "
         "IMU's gyro (keeps the gyro-accel time offset column; default: off, held)")
      ->group("Factor Weighting");
  app.add_flag("--imu-hybrid-legacy-resample", imuHybridLegacyResample,
         "With --imu-secondary-accel-main-gyro: resample the secondary accelerometer at the body IMU's stamps as before the "
         "2026-12-10 hold-centre fix (default: off; the fix interpolates at t + (h_own - h_body) / 2, h = median sample "
         "periods, because every sample holds over the period ending at its stamp)")
      ->group("Factor Weighting");
  app.add_option("--inertial-diag-sigmas-extra", inertialDiagSigmasExtra,
         "With --inertial-diag-sigmas: 'g,a[,rotFloor,posFloor]' for the IMUs after the body IMU (eg a second IMU whose "
         "gyro is down-weighted); default: the same as the body IMU")
      ->group("Factor Weighting");
  app.add_option("--imu-clip-accel", imuClipAccel,
         "Accelerometer range [m/s^2] per IMU in the order of imu_ids, comma-separated (0 = no check for that IMU; eg "
         "0,39.2266; a single 0 = no check for any IMU): inertial factors using a clipped raw sample are de-weighted "
         "by --imu-clip-infl (default: profile, aria imu-left accel 39.2266 and gyro 8.7266, generic off)")
      ->group("Factor Weighting");
  app.add_option("--imu-clip-gyro", imuClipGyro,
         "Gyro range [rad/s] per IMU, same convention as --imu-clip-accel (default: off)")
      ->group("Factor Weighting");
  app.add_option("--imu-clip-margin", imuClipMargin,
         "A raw sample is clipped when |value| of any axis >= range * (1 - margin) (default 0.002; with the aria "
         "profile's ranges 0.005)")
      ->group("Factor Weighting");
  app.add_option("--imu-clip-infl", imuClipInfl,
         "Sigma factor of the inertial factors using a clipped sample: information / infl^2 (default 100)")
      ->group("Factor Weighting");
  app.add_option("--cam-intr-rw-group-infl", camIntrRwGroupInfl,
         "Factors of the camera intrinsics walk variances 'projection (f, cx, cy),distortion' (default 1,1)")
      ->group("Factor Weighting");
  app.add_option("--cam-extr-rw-group-infl", camExtrRwGroupInfl,
         "Factors of the camera extrinsics walk variances, all cameras, 'rotation,translation' (default 1,1)")
      ->group("Factor Weighting");
  app.add_option("--imu-temp-rw-pow", imuTempRwPow, "Power of |dT| in --imu-temp-rw-var (default 1)")
      ->group("IMU temperature");
  app.add_option("--cam-intr-fprio-free-cam", camIntrFactoryFreeCam,
         "Camera labels (comma-separated) to which --cam-intr-fprio-free-idx applies (1212a, default empty: every camera)")
      ->group("Factor Weighting");
  app.add_flag("--fprio-first-window-only", fprioFirstWindowOnly,
         "(1213a, default off) every factory prior (IMU calibration and extrinsics, camera intrinsics and extrinsics, "
         "focal coupling) on the first calibration window of its sensor only, with the summed information of the "
         "spread form; components held by --cam-intr-fprio-nonfocal-infl < 1 stay on every window")
      ->group("Factor Weighting");
  app.add_option("--point-cam-offset-std-px", pointCamOffsetStdPx,
         "(1214a, default 0 = off) per-(point, camera) constant 2-D image offset b for every camera of a landmark other "
         "than its reference camera (earliest observation; tie: lowest index): residual sqrtH (proj + b - obs), prior "
         "b / std; this std [px] for photometric (point, camera) pairs (kind of the pair's first observation)")
      ->group("Factor Weighting");
  app.add_option("--point-cam-offset-std-corner-px", pointCamOffsetStdCornerPx,
         "(1214a) std [px] of the --point-cam-offset-std-px prior for corner (point, camera) pairs (default < 0: the "
         "photometric value)")
      ->group("Factor Weighting");
  app.add_option("--point-cam-offset-cams", pointCamOffsetCams,
         "(1214a) cameras (comma-separated sensor indices) whose observations may carry a --point-cam-offset-std-px "
         "offset (default empty: all)")
      ->group("Factor Weighting");
  app.add_option("--cam-intr-fprio-free-infl", camIntrFactoryFreeInfl,
         "(1213b, default 1) std multiplier of the --cam-intr-fprio-free-idx indices: their prior std = turn-on x "
         "--cam-intr-fprio-infl x this (1: as before)")
      ->group("Factor Weighting");
  app.add_option("--cam-intr-fprio-free-idx", camIntrFactoryFreeIdx,
         "Intrinsics indices exempted from --cam-intr-fprio-nonfocal-infl, comma-separated (eg 2,3,4,5,6,7,8: cy and radial of Fisheye624)")
      ->group("Factor Weighting");
  app.add_option("--visual-row-weight-below", visualRowWeightBelow,
         "Diagnostic: observations below this image row get their cost scaled by --visual-row-weight (default off)")
      ->group("Diagnostics");
  app.add_option("--visual-row-weight", visualRowWeight, "Cost weight of --visual-row-weight-below (0: drop them)")
      ->group("Diagnostics");
  app.add_option("--visual-kind-weight", visualKindWeight,
         "Cost weight per observation kind (obs_kinds.csv of --pls-dir, required) and optionally camera, outside the "
         "robust loss (cost w x rho(s)): comma-separated kind:w or kind@cam:w (kind@cam wins over kind; unlisted: 1); "
         "control-point landmarks are never affected (default: off)")
      ->group("Factor Weighting");
  app.add_option("--visual-kind-sigma", visualKindSigma,
         "Sigma multiplier per observation kind (and camera), inside the robust loss: the sqrtH of those observations "
         "divided by the value (it enters the adaptive Cauchy median as any sqrtH); syntax as --visual-kind-weight "
         "(default: off)")
      ->group("Factor Weighting");
  app.add_option("--visual-kind-loss-scale", visualKindLossScale,
         "Robust-loss scale multiplier per observation kind (and camera): Cauchy scale (Huber radius and cutoff) "
         "times the value, applied after the adaptive rule and its clamp; syntax as --visual-kind-weight (default: off)")
      ->group("Factor Weighting");
  app.add_option("--pose-prior-csv", posePriorCsv,
         "Diagnostic: soft prior pulling the rig positions toward this trajectory (open_loop_trajectory.csv format); rotations free")
      ->group("Diagnostics");
  app.add_option("--pose-prior-pos-std", posePriorPosStd, "Std of --pose-prior-csv positions [m] (default 0.05)")
      ->group("Diagnostics");
  app.add_option("--segment-breaks", segmentBreaks,
         "Segment breaks (gaps of tracking; tools/viba_lc/bridge_to_viba.py --breaks): csv, one line per gap, "
         "t_ka_us,t_kd_us,c_xx,c_xy,c_xz,c_xpsi,c_yy,c_yz,c_ypsi,c_zz,c_zpsi,c_psipsi. ka, kd: consecutive key rigs "
         "(within 2 ms); the IMU is not integrated between them (no inertial factor, the scale-knot stage leaves "
         "that step alone, a drift-knot boundary in the gap and no other); a junction factor holds their relative "
         "pose in 4 dof (x, y, z, heading; error e = [Rz(-a_a)(p_d - p_a) - (p_d0 - p_a0); wrap(a_d - a_a)], "
         "a = yaw(R R0^T), reference = the pass's initial poses): stiff in the open-loop passes "
         "(--segment-break-sd-m / -rad), the file's 4x4 covariance (x, y, z [m], psi [rad]) in the loop stage");
  app.add_option("--segment-break-sd-m", segmentBreakSdM,
         "Junction of a segment break in the open-loop passes: sd of x, y, z [m] (default 1e-3)");
  app.add_option("--segment-break-sd-rad", segmentBreakSdRad,
         "Junction of a segment break in the open-loop passes: sd of the heading [rad] (default 1e-5)");
  app.add_option("--control-points", controlPointsCsv,
         "Control points (docs/control_points.md): csv point_id,name,x,y,z,sigma_x,sigma_y,sigma_z, a prior on the world "
         "position of each listed landmark (nan: no value on that axis); these landmarks stay in world coordinates and "
         "are exempt from all gates. Switches off the scale and yaw-drift knots and the --earth-rate-gps heading prior "
         "(default: none)")
      ->group("Factor Weighting");
  app.add_option("--control-points-sigma-infl", controlPointsSigmaInfl,
         "Factor on the sigmas of --control-points (default 1)")
      ->group("Factor Weighting");
  app.add_option("--imu-ext-gsens-rw-var", imuExtGSensRwVar,
         "Gyro g-sensitivity random walk variance per second ((rad/s)/(m/s^2))^2/s (default 1e-14; tiny = one global value)")
      ->group("IMU extended model");
  app.add_option("--imu-accel-scale-prior-std", imuAccelScalePriorStd,
         "Factory prior of each IMU's accelerometer scale as a total std over the whole recording (the per-window priors "
         "sum to it; not inflated by --imu-calib-fprio-infl); default <= 0: off (turn-on x fprio-infl per window)")
      ->group("IMU extended model");
  app.add_option("--imu2-extr-prior-std", imu2ExtrPriorStd,
         "IMUs after the body IMU: factory prior of the extrinsics as a total std over the recording, 'pos_m,rot_rad' "
         "(replaces their per-window turn-on x --imu-extr-fprio-infl; default: off)")
      ->group("IMU extended model");
  app.add_option("--imu2-accel-cal-prior-std", imu2AccelCalPriorStd,
         "IMUs after the body IMU: factory prior of the accelerometer scale and non-orthogonality as a total std over the "
         "recording (default <= 0: off)")
      ->group("IMU extended model");
  app.add_option("--imu2-accel-bias-tie-std", imu2AccelBiasTieStd,
         "IMUs after the body IMU: prior on b_accel(imu) - R_imu_body b_accel(body) per pair of calibration variables [m/s^2], "
         "R from the factory extrinsics (default <= 0: off)")
      ->group("IMU extended model");
  app.add_option("--imu-accel-nonorth-prior-std", imuAccelNonorthPriorStd,
         "As --imu-accel-scale-prior-std for the accelerometer non-orthogonality; default <= 0: off")
      ->group("IMU extended model");
  app.add_option("--imu-ext-gsens-prior-std", imuExtGSensPriorStd,
         "Gyro g-sensitivity prior std (rad/s)/(m/s^2) over the whole recording, not inflated (default: turn-on 1e-4 x fprio-infl per window)")
      ->group("IMU extended model");
  app.add_option("--imu-ext-gsens-mode", imuExtGSensMode,
         "Gyro g-sensitivity structure: full (9 elements), diagonal (off-diagonal elements 0), isotropic "
         "(G = k I, one number per window); prior and walk of each free number as for one element (default full)")
      ->check(CLI::IsMember({"full", "diagonal", "isotropic"}))
      ->group("IMU extended model");
  app.add_option(
         "--cam-intr-fprio-nonfocal-infl",
         camIntrFactoryNonFocalInfl,
         "Multiplies the factory-prior std of the principal point and distortion (all intrinsics "
         "but the first); eg 1e-4 holds them at factory (default 1)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-focal-couple-std",
         camFocalCoupleStd,
         "Prior on the difference of the two SLAM cameras' focal-length deviations from factory, std [px] "
         "over the whole recording (split over the calibration windows by their key rigs, as the factory "
         "prior) (default 0: off)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-focal-couple-rw-std",
         camFocalCoupleRwStd,
         "Random walk on the difference of the two SLAM cameras' focal-length changes between consecutive "
         "calibration windows, std [px/sqrt(s)] (default 0: off)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-baseline-prior-std",
         camBaselinePriorStd,
         "SLAM Dunk parity: prior on the stereo baseline length (distance of the centres of cameras 0 and 1) "
         "in every calibration window, centred on the factory length, std [m] (SLAM Dunk: 5e-4) (default 0: off)")
      ->group("Factor Weighting");
  app.add_option(
         "--imu-extr-fprio-infl",
         imuExtrFactorCalibInflate,
         "Inflate factor for IMU extrinsics factor calibration prior (default: 100.0)")
      ->group("Factor Weighting");
  app.add_option(
         "--cam-extr-fprio-infl",
         camExtrFactorCalibInflate,
         "Inflate factor for Cam extrinsics factor calibration prior (default: 100.0)")
      ->group("Factor Weighting");
  app.add_flag_function(
         "--no-fprio",
         [&](size_t /* something */) {
           imuFactorCalibInflate = camIntrFactorCalibInflate = imuExtrFactorCalibInflate =
               camExtrFactorCalibInflate = 0.0;
         },
         "Disable all factor calibration priors")
      ->group("Factor Weighting");

  app.add_option(
         "--tracking-obs-lrad",
         trackingObsLossRadius,
         fmt::format(
             "Radius for tracking observation loss (default: {:.02f})",
             kReprojectionErrorHuberLossWidth))
      ->group("Huber Soft Loss");
  app.add_option(
         "--tracking-obs-lcut",
         trackingObsLossCutoff,
         fmt::format(
             "Cutoff for tracking observation loss (default: {:.02f})",
             kReprojectionErrorHuberLossCutoff))
      ->group("Huber Soft Loss");
  app.add_option("--tracking-obs-loss", trackingObsLoss, "Reprojection loss: huber (default, with cutoff) or cauchy")
      ->check(CLI::IsMember({"huber", "cauchy"}))
      ->group("Huber Soft Loss");
  app.add_option(
         "--tracking-obs-loss-scale",
         trackingObsLossScale,
         "Scale of the cauchy reprojection loss, whitened units (default 1.04 = about 0.6 px at sqrtH 1.74)")
      ->group("Huber Soft Loss");
  app.add_flag(
         "--tracking-obs-loss-adaptive",
         trackingObsLossAdaptive,
         "cauchy: set the scale at each pass start from the median whitened residual (SLAM Dunk's rule)")
      ->group("Huber Soft Loss");
  app.add_option("--tracking-obs-loss-adaptive-min", trackingObsLossAdaptiveMin, "Lower bound of the adaptive scale (default 1.04)")
      ->group("Huber Soft Loss");
  app.add_option("--tracking-obs-loss-adaptive-max", trackingObsLossAdaptiveMax, "Upper bound of the adaptive scale (default 2.6)")
      ->group("Huber Soft Loss");
  app.add_option(
         "--visual-family-csv",
         visualFamilyCsv,
         "SLAM Dunk's visual weighting: csv 'point_id,family' (header line, point_id as in the observations). The input "
         "sqrtH of an observation is sqrt(family x precision) / sigma; the factor gets family x rho(precision r^2 / "
         "sigma^2), the point weight outside the robust loss (default: the loss acts on the whitened residual), and "
         "the adaptive Cauchy scale is computed from the median raw pixel residual (default: whitened). Points not "
         "in the file: family 1 (default: off)")
      ->group("Huber Soft Loss");
  app.add_option(
         "--tracking-obs-loss-adaptive-from-end",
         trackingObsLossAdaptiveFromEnd,
         "Adaptive Cauchy scale: from the median residual of the visual factors at the end of the previous pass "
         "(optimized state, all model terms; SLAM Dunk computes its scales there) instead of at the start of the pass "
         "(re-triangulated points); the first pass keeps the start rule. Residual: raw with --visual-family-csv, else "
         "whitened (with --visual-family-scale-whitened: whitened without the family) (default: 0)")
      ->group("Huber Soft Loss");
  app.add_option(
         "--visual-family-scale-whitened",
         visualFamilyScaleWhitened,
         "With --visual-family-csv: the adaptive Cauchy scale from the median of the whitened residual without the "
         "family, sqrt(precision) |r| / sigma (SLAM Dunk's final-pass rule) instead of the raw one (default: 0)")
      ->group("Huber Soft Loss");
  app.add_option(
         "--triang-inlier-px",
         triangInlierPx,
         "Re-triangulation at each pass: inlier threshold of the second refinement [px] (default 2.5)")
      ->group("Huber Soft Loss");
  app.add_option(
         "--triang-min-inliers",
         triangMinInliers,
         "Re-triangulation at each pass: minimum observations and inliers per track (default 3)")
      ->check(CLI::Range(2, 1000))
      ->group("Huber Soft Loss");
  app.add_option(
         "--imu-lrad",
         imuLossRadius,
         fmt::format("Radius for IMU factor loss (default: {:.02f})", kImuErrorHuberLossWidth))
      ->group("Huber Soft Loss");
  app.add_option(
         "--imu-lcut",
         imuLossCutoff,
         fmt::format("Cutoff for IMU factor loss (default: {:.02f})", kImuErrorHuberLossCutoff))
      ->group("Huber Soft Loss");
  app.add_option(
         "--calib-constant",
         calibConstant,
         "Set to constant. One or more comma-sep of:\n  " + std::string(CalibInitArgSpec))
      ->group("Calibration");
  app.add_option(
         "--calib-factory",
         calibFactory,
         "Set calib set to (constant) factory values. One or more comma-sep of:\n  " +
             std::string(CalibInitArgSpec))
      ->group("Calibration");
  app.add_option(
         "--imu-calib-estimation-options",
         imuCalibEstimationOptions,
         "Set individual IMU calib fields to (constant) override values. Comma-sep of:\n  " +
             std::string(ImuEstArgSpec))
      ->group("Calibration");
  app.add_option(
         "--imu-calib-fields-to-factory",
         imuCalibFieldsToFactory,
         "Set individual IMU calib fields to (constant) override values. Comma-sep of:\n  " +
             std::string(ImuEstArgSpec))
      ->group("Calibration");
  app.add_flag(
         "--eval-calib-vs-factory",
         evalCalibVsFactory,
         "Evaluate deviation of calibration parameters wrt factory calibration")
      ->group("Calibration");
  app.add_flag(
         "--estimate-readout-time",
         estimateReadoutTime,
         "Estimate readout-time for rolling shutter cameras")
      ->group("Calibration");
  app.add_flag(
         "--estimate-time-offset",
         estimateTimeOffset,
         "Estimate time-offset (only for rolling shutter cameras ATM)")
      ->group("Calibration");
  app.add_flag(
         "--recompute-preint",
         recomputedPreIntegrations,
         "Recompute pre-integration, at every optimization step")
      ->group("Calibration");

  app.add_option(
         "--trajectory-constant",
         trajectoryConstant,
         "Set trajectory components to constants. Comma-sep of: " +
             std::string(TrajectoryInitArgSpec))
      ->group("Trajectory");
  app.add_option(
         "--trajectory-to-gt",
         trajectoryToGt,
         "Set trajectory components to loading from GT. Comma-sep of: " +
             std::string(TrajectoryInitArgSpec))
      ->group("Trajectory");
  app.add_option(
         "--gt-trajectory-base-name",
         gtTrajectoryBaseName,
         "'base' filename of pre-downloaded trajectory GT file (inside session data dir)")
      ->group("Trajectory");
  app.add_option(
         "--gt-trajectory-type",
         gtTrajectoryType,
         "Type of trajectory GT, as defined in MapGtReader.cpp (default: frl_synthetic_spline)\n"
         "NOTE: must support querying arbitrary timestamps, to deduce linear/angular velocities")
      ->group("Trajectory");

  app.add_flag(
         "--optimize-detector-bias",
         optimizeDetectorBias,
         "Optimize image detector bias. Note: it correlates with intrinsics principal point")
      ->group("Debugging");

  app.add_option(
         "--point-param",
         pointParam,
         "How point variables are expressed: world, or in a host rig as host (position), "
         "hostinv (inverse depth), hostmix (inverse depth when far, default)")
      ->check(CLI::IsMember({"world", "host", "hostinv", "hostmix"}))
      ->group("Point parameterization");
  app.add_option(
         "--point-far-dist",
         pointFarDist,
         "hostmix: distance from the host (meters) beyond which a point is inverse depth "
         "(default: 20)")
      ->group("Point parameterization");

  app.add_option(
         "--sky-min-dist",
         skyMinDist,
         "Leave out tracks seen above the horizon and farther than this [m] (default: 0, off)")
      ->group("Sky points");
  app.add_option(
         "--sky-min-dist-over-baseline",
         skyMinDistOverBaseline,
         "Leave out tracks seen above the horizon and farther than this many times the largest "
         "distance between two of their cameras (default: 0, off)")
      ->group("Sky points");
  app.add_option(
         "--sky-min-elevation",
         skyMinElevationDeg,
         "Elevation above the horizon [deg] from which a far track counts as sky (default: 5)")
      ->group("Sky points");
  app.add_option(
         "--imu-half-sample",
         imuHalfSample,
         "Factory IMU time offsets are instantaneous sample times: use them minus half a sample "
         "period, as the pre-integration holds a sample over the interval ending at it "
         "(default: profile, aria 1, generic 0)");
  app.add_option(
         "--accel-later-ms",
         accelLaterMs,
         "The accelerometer samples are this much later than the factory time offset says [ms]; "
         "per device (default: 0)");
  app.add_option(
         "--sky-from-pass", skyFromPass, "First pass that leaves out sky points (default: 2)")
      ->group("Sky points");

  app.add_option(
         "--gravity-knot-sec",
         gravityKnotSec,
         "Gravity as a function of time, one vector every this many seconds, interpolated "
         "(default: 0, one constant gravity)")
      ->group("Gravity");
  app.add_option(
         "--gravity-mag-std", gravityMagStd, "Prior std of a knot's magnitude [m/s2] (default: 0.05)")
      ->group("Gravity");
  app.add_option(
         "--gravity-dir-std",
         gravityDirStd,
         "Prior std of a knot's horizontal components [m/s2] (default: 0, direction held)")
      ->group("Gravity");
  app.add_option(
         "--gravity-rw-mag-std",
         gravityRwMagStd,
         "Random walk std of the magnitude between two knots [m/s2] (default: 0.005)")
      ->group("Gravity");
  app.add_option(
         "--gravity-rw-dir-std",
         gravityRwDirStd,
         "Random walk std of the horizontal components between two knots [m/s2] (default: 0)")
      ->group("Gravity");
  app.add_option(
         "--gravity-scale", gravityScale, "Nominal gravity magnitude, in units of 9.81 m/s2")
      ->group("Gravity");
  app.add_option(
         "--earth-rate-up",
         earthRateUp,
         "Rotation of the Earth about the local vertical [rad/s], 7.292e-5 * sin(latitude): depends "
         "on the location of the recording; 0: not modelled (default: profile, aria 5.365e-5, the "
         "value at 47.4 deg north (Zurich, LaMAria); generic 0)")
      ->group("Gravity");
  app.add_option(
         "--earth-rate-world",
         earthRateWorld,
         "Angular velocity of the Earth in world coordinates x,y,z [rad/s] (z up); replaces "
         "--earth-rate-up; horizontal part = 7.292e-5 * cos(latitude) towards north (4.94e-5 at "
         "47.4 deg N)")
      ->group("Gravity");
  app.add_option(
         "--earth-rate-horizontal-std",
         earthRateHorizontalStd,
         "> 0: estimate the horizontal components (world x, y) of the Earth's angular velocity, "
         "with a zero-mean prior of this std on each [rad/s] (eg 1e-4), starting at the x, y of "
         "--earth-rate-world (or 0); the vertical one stays as given; switches the yaw-drift "
         "knots off (default: 0, not estimated)")
      ->group("Gravity");
  app.add_option(
         "--earth-rate-gps",
         earthRateGps,
         "CSV of GPS fixes (t_ns,lat_deg,lon_deg,alt_m,acc_m; device clock): at the start of "
         "every pass the key-rig positions are fitted to them (robust 2D rigid transform), which "
         "gives north in the world frame; the Earth rate is then the full vector at the mean "
         "latitude, fixed during the pass; replaces --earth-rate-up / --earth-rate-world; the "
         "yaw-drift knots stay on (default: empty, off)")
      ->group("Gravity");
  app.add_option(
         "--earth-rate-gps-max-acc",
         earthRateGpsMaxAcc,
         "--earth-rate-gps: fixes with a worse reported accuracy [m] are not used (default: 20)")
      ->group("Gravity");
  app.add_option(
         "--earth-rate-gps-yaw-prior-std",
         earthRateGpsYawPriorStd,
         "--earth-rate-gps: prior std [rad] on the heading (rotation about world z) of the first "
         "key rig at its value at the pass start, eg 1e-4 (default: 0, off: heading free)")
      ->group("Gravity");
  app.add_option(
         "--scale-knot-sec",
         scaleKnotSec,
         "Scale of the IMU's metric (gravity and integrated accelerometer together) as a function "
         "of time, one knot every this many seconds, interpolated; used in a stage at the start of "
         "each pass, after which the trajectory is divided by the knots (default: 60; 0: off)")
      ->group("Gravity");
  app.add_option("--scale-knot-std", scaleKnotStd, "Prior std of a scale knot (default: 0.05)")
      ->group("Gravity");
  app.add_option(
         "--scale-knot-rw-std",
         scaleKnotRwStd,
         "Random walk std between two scale knots (default: 0.003)")
      ->group("Gravity");
  app.add_option(
         "--scale-knot-iterations",
         scaleKnotIterations,
         "Iterations of a scale-knot stage (default: 1; 0: the knots stay in for the whole "
         "optimization and are written to scale_knots.csv)")
      ->group("Gravity");
  app.add_option(
         "--scale-knot-stages", scaleKnotStages, "Number of scale-knot stages (default: 1)")
      ->group("Gravity");
  app.add_option(
         "--yaw-knot-sec",
         yawKnotSec,
         "Yaw-drift knots: rate of turning of the trajectory about the vertical, constant on "
         "intervals of at least this many seconds (longer where the point tracks need it: no "
         "track covers more than two intervals); an over-parametrization of the trajectory, in "
         "the inertial factors and in the visual factors of hosted points for the whole "
         "optimization; open loop only (default: 30; 0: off)")
      ->group("Gravity");
  app.add_option(
         "--yaw-knot-rate-std",
         yawKnotRateStd,
         "Prior std of a yaw-drift knot [rad/s]; the knots are put into the trajectory before every "
         "iteration, so this limits the step of one iteration (default: 1.75e-5 = 3.6 deg/h)")
      ->group("Gravity");
  app.add_option(
         "--yaw-knot-rate-rw-std",
         yawKnotRateRwStd,
         "Random walk std between two yaw-drift knots [rad/s] (default: 0, none)")
      ->group("Gravity");
  app.add_option(
         "--yaw-knot-shift-std",
         yawKnotShiftStd,
         "> 0: the yaw-drift knots also hold a velocity [m/s] at which the positions drift, with "
         "this prior std, per iteration as for the rate (default: 3e-4; 0: no shift)")
      ->group("Gravity");

  app.add_option(
         "--pls-scale",
         plsScale,
         "Parasitic light row time of the Aria SLAM cameras: scale of the model's time (1: the "
         "model, 0: off; default: profile, aria 1, generic 0; off without expo_cam<k>.csv)")
      ->group("Parasitic light");
  app.add_option("--pls-eps", plsEps, "Parasitic light sensitivity (default: 1/89)")
      ->group("Parasitic light");
  app.add_option(
         "--pls-t0-ms",
         plsT0Ms,
         "Time from the end of the exposure to the first row (default: 0.35)")
      ->group("Parasitic light");
  app.add_option("--pls-row-us", plsRowUs, "Row time of the readout (default: 19)")
      ->group("Parasitic light");
  app.add_option(
         "--pls-smear-px",
         plsSmearPx,
         "Correlation length of photometric patches [pixels] (default: 0.8; 0: no attenuation)")
      ->group("Parasitic light");
  app.add_option(
         "--pls-smear-corner-px",
         plsSmearCornerPx,
         "Correlation length of corner tracks [pixels] (default: 5; 0: no attenuation)")
      ->group("Parasitic light");
  app.add_option(
         "--pls-dir",
         plsDir,
         "Folder of expo_cam<k>.csv and obs_kinds.csv (default: the input folder)")
      ->group("Parasitic light");

  app.add_option(
      "--json-report",
      jsonReport,
      "Path for JSON output containing a report on the optimization process");
  app.add_flag("--simple-stats", simpleStats, "Simplified histogram stats");
  app.add_flag("--verbose", verbose, "verbose: print residuals");

  app.add_flag("--no-rgb", noRgb, "Map KeyRigs were not constructed using RGB images");
}

// A Project Aria (Gen1) recording: the factory calibration has the two SLAM cameras
static bool isAriaRecording(const std::filesystem::path& inputDir, std::string& why) {
  const std::filesystem::path path = inputDir / "factory_calibration.json";
  std::ifstream ifs(path);
  if (!ifs) {
    why = "no " + path.string();
    return false;
  }
  bool left = false, right = false;
  try {
    const auto json = nlohmann::json::parse(ifs);
    if (json.contains("CameraCalibrations")) {
      for (const auto& cam : json["CameraCalibrations"]) {
        const std::string label = cam.value("Label", "");
        left = left || label == "camera-slam-left";
        right = right || label == "camera-slam-right";
      }
    }
  } catch (const std::exception& e) {
    why = fmt::format("{} not readable ({})", path.string(), e.what());
    return false;
  }
  why = left && right ? "factory calibration has camera-slam-left and camera-slam-right"
                      : "factory calibration has no camera-slam-left and camera-slam-right";
  return left && right;
}

std::string InitSettings::applyDeviceProfile(
    const CLI::App& app,
    const std::filesystem::path& inputDir) {
  std::string used = profile, why = "given";
  if (profile == "auto") {
    used = isAriaRecording(inputDir, why) ? "aria" : "generic";
    why = "auto: " + why;
  }
  const bool aria = used == "aria";
  std::string set, kept;
  auto setDefault = [&](const char* name, auto& field, auto value) {
    if (app.get_option(name)->count() > 0) {
      kept += fmt::format("{}{} {}", kept.empty() ? "" : ", ", name, field);
      return;
    }
    field = value;
    set += fmt::format("{}{} {}", set.empty() ? "" : ", ", name, value);
  };
  setDefault("--pls-scale", plsScale, aria ? 1.0 : 0.0);
  setDefault("--imu-half-sample", imuHalfSample, aria);
  setDefault("--earth-rate-up", earthRateUp, aria ? 5.365e-5 : 0.0);
  imuExtrParentCamGiven = app.get_option("--imu-extr-parent-cam")->count() > 0;
  setDefault(
      "--imu-extr-parent-cam",
      imuExtrParentCam,
      std::string(aria ? "imu-left:camera-slam-left" : "none"));
  // clipped IMU samples (2026-12-11): aria, unless a range option is given, takes the ranges from
  // the IMU labels (imu-left: 4 g, 500 deg/s; see imuClipFromProfile) with margin 0.005
  imuClipFromProfile = aria && app.get_option("--imu-clip-accel")->count() == 0 &&
      app.get_option("--imu-clip-gyro")->count() == 0;
  if (imuClipFromProfile) {
    set += fmt::format(
        "{}--imu-clip (imu-left accel 39.2266, gyro 8.7266)", set.empty() ? "" : ", ");
    setDefault("--imu-clip-margin", imuClipMargin, 0.005);
  }
  std::cout << fmt::format(
                   "Device profile: {} ({}); {}{}{}",
                   used,
                   why,
                   set.empty() ? "nothing set" : set,
                   kept.empty() ? "" : "; given: ",
                   kept)
            << std::endl;
  if (!controlPointsCsv.empty()) {
    // the survey pins the world frame (position, heading) and the scale: the knots, which move
    // the trajectory along those directions, and the heading prior would fight it
    std::string off;
    if (scaleKnotSec > 0.0) {
      off += fmt::format("scale knots (--scale-knot-sec {})", scaleKnotSec);
      scaleKnotSec = 0.0;
    }
    if (yawKnotSec > 0.0) {
      off += fmt::format("{}yaw-drift knots (--yaw-knot-sec {})", off.empty() ? "" : ", ", yawKnotSec);
      yawKnotSec = 0.0;
    }
    if (earthRateGpsYawPriorStd > 0.0) {
      off += fmt::format(
          "{}heading prior of --earth-rate-gps (--earth-rate-gps-yaw-prior-std {})",
          off.empty() ? "" : ", ",
          earthRateGpsYawPriorStd);
      earthRateGpsYawPriorStd = 0.0;
    }
    if (!off.empty()) {
      std::cout << fmt::format(
                       "Control points: switched off {} (the world frame and the scale are pinned "
                       "by the survey)",
                       off)
                << std::endl;
    }
  }
  return used;
}

using namespace small_thing;

static std::unordered_map<std::string, Optimizer::SolverType> argToSolver{
    {"direct", Optimizer::Solver_Direct},
    {"auto", Optimizer::Solver_Direct}, // (formerly: iterative from 20000 key rigs on)
    {"gauss-seidel", Optimizer::Solver_PCG_GaussSeidel},
    {"jacobi", Optimizer::Solver_PCG_Jacobi},
    {"lower-prec", Optimizer::Solver_PCG_LowerPrecSolve},
};
static const char* solverArgs = "direct|auto|gauss-seidel|jacobi|lower-prec";

void OptimizerSettings::addCommandLine(CLI::App& app, const std::string& group, bool skipAdvanced) {
  app.add_option(
         "--max-num-iterations", maxNumIterations, "Max number of iterations (default: 250)")
      ->group(group);
  app.add_flag(
         "--verify-jacobians",
         verifyJacobians,
         "Check the analytic Jacobians of all factors against finite differences before optimizing")
      ->group(group);
  app.add_option(
         "--linear-solver",
         linearSolverArg,
         "Linear solver (" + std::string(solverArgs) +
             "; default: direct, and auto is direct: no automatic switch to an iterative solver)")
      ->group(group);
  app.add_option(
         "--elimination-order",
         eliminationOrderArg,
         "Elimination order of the reduced system for the direct solver: time (default; key "
         "rigs by timestamp, a calibration window after its last key rig, global variables last) "
         "or amd (BaSpaCho's fill-reducing order)")
      ->check(CLI::IsMember({"time", "amd"}))
      ->group(group);
  app.add_option(
         "--pcg-max-iterations",
         pcgMaxIterations,
         "Max iterations for PCG iterative solvers (Gauss-Seidel or Jacobi), default: 40")
      ->group(group);
  app.add_flag("--dont-optimize", dontOptimize, "do not optimize (to just print histograms, etc)")
      ->group(group);
  app.add_option("--num-threads", numThreads, "Number of threads to use for optimization")
      ->group(group);
  app.add_option(
         "--initial-damping", initialDamping, "Damping at the start of the first pass (default: 1e-5)")
      ->group(group);
  app.add_option(
         "--later-pass-initial-damping",
         laterPassInitialDamping,
         "Damping at the start of the passes after the first (default: 1e-9)")
      ->group(group);
  app.add_option("--min-damping", minDamping, "Lowest damping (default: 1e-11)")->group(group);
  app.add_option(
         "--damping-good-factor",
         dampingGoodFactor,
         "The damping is multiplied by this after a good step (default: 0.1)")
      ->group(group);
  app.add_option(
         "--relative-cost-tolerance",
         relativeCostTolerance,
         "Converged when the cost falls by less than this fraction (counts at the damping floor "
         "only, 3 iterations in a row; default: 1e-8)")
      ->group(group);
  app.add_option(
         "--absolute-cost-tolerance",
         absoluteCostTolerance,
         "Converged when the cost falls by less than this (as the relative tolerance; default: "
         "0.02)")
      ->group(group);
  app.add_option(
         "--stop-step-mm",
         stopStepMm,
         "Converged when an iteration moves no key rig by more than this [mm] (as the cost "
         "tolerances; default: 0.5; 0: off)")
      ->group(group);
  app.add_option(
         "--stop-step-rad",
         stopStepRad,
         "With --stop-step-mm: the iteration must also turn no key rig by more than this [rad] "
         "(default: 0, no condition)")
      ->group(group);
  app.add_option(
         "--stop-step-min-iterations",
         stopStepMinIterations,
         "With --stop-step-mm: the step condition does not count before this iteration (default: 0)")
      ->group(group);
  app.add_option(
         "--variables-tolerance",
         variablesTolerance,
         "Converged when the rms of step / variable is below this (as the cost tolerances; "
         "default: 1e-5; 0: off)")
      ->group(group);
  if (!skipAdvanced) {
    app.add_option(
           "--debug-nonlinearities-at",
           triggerDebuggingOfNonlinearities,
           "Trigger debugging of factor non linearities at iteration, default: -1 (ie disabled)")
        ->group(group);
  }
  app.callback([&]() {
    XR_CHECK(
        argToSolver.count(linearSolverArg), "Linear solver option must be one of: {}", solverArgs);
  });
}

Optimizer::Settings OptimizerSettings::getSettings(int pass) const {
  auto solverIt = argToSolver.find(linearSolverArg);
  XR_CHECK(solverIt != argToSolver.end(), "Linear solver option must be one of: {}", solverArgs);

  // (see the header for the damping and stopping schedule)
  return {
      .maxNumIterations = maxNumIterations,
      .numThreads = numThreads,
      .solverType = solverIt->second,
      .eliminationOrder =
          eliminationOrderArg == "amd" ? Optimizer::Order_Amd : Optimizer::Order_Keyed,
      .pcgMaxIterations = pcgMaxIterations,
      .absoluteCostTolerance = absoluteCostTolerance,
      .relativeCostTolerance = relativeCostTolerance,
      .variablesTolerance = variablesTolerance,
      .damping = pass > 1 ? laterPassInitialDamping : initialDamping,
      .dampingAdjustOnGoodStep = dampingGoodFactor,
      .dampingMin = minDamping,
      .stopOnlyAtDampingFloor = true,
      .triggerDebuggingOfNonlinearities = triggerDebuggingOfNonlinearities,
  };
}

} // namespace visual_inertial_ba
