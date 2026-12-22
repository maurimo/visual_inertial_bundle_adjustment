/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Eigenvalues>
#include <fmt/format.h>
#include <io/SaveDeviceTrajectory.h>
#include <io/SaveOnlineCalib.h>
#include <aria_io/MpsReaders.h>
#include <limits>
#include <unordered_map>
#include <viba/common/Report.h>
#include <viba/common/Settings.h>
#include <viba/loop_closure/Bearing.h>
#include <viba/loop_closure/LoopClosure.h>
#include <viba/problem/LoopBundle.h>
#include <viba/problem/PointRefinement.h>
#include <viba/problem/Sensitivity.h>
#include <viba/problem/SingleSessionProblem.h>
#include <viba/single_session/Matcher.h>
#include <viba/single_session/SensitivityRun.h>
#include <viba/single_session/SingleSessionAdapter.h>

#include <CLI/CLI.hpp>

using namespace small_thing;
using namespace visual_inertial_ba;

// --pose-prior-csv: soft prior on the rig positions toward a reference trajectory (diagnostic)
static void addSoftPositionPriors(
    visual_inertial_ba::SingleSessionProblem& problem,
    const SessionData& fData,
    const Matcher& matcher,
    const std::string& csv,
    double posStd) {
  const auto ref = aria_io::readOpenLoopTrajectory(csv);
  std::unordered_map<int64_t, Sophus::SE3d> T_w_IMU_byTs;
  const Sophus::SE3d T_device_bodyImu = fData.slamInfo.T_bodyImu_device.inverse();
  for (const auto& pose : ref) {
    T_w_IMU_byTs[pose.trackingTimestampUs] = pose.T_odometry_device * T_device_bodyImu;
  }
  Mat66 H = Mat66::Zero();
  H.topLeftCorner<3, 3>() = Mat33::Identity() / (posStd * posStd); // SE3 tangent: translation first
  int64_t n = 0, missing = 0;
  double sumSq = 0;
  for (int64_t rigIndex : problem.sortedRigIndices()) {
    const auto& rig = fData.inertialPoses.at(matcher.rigIndexToEvolvingStateIndex.at(rigIndex));
    auto it = T_w_IMU_byTs.find(rig.timestamp_us);
    if (it == T_w_IMU_byTs.end()) {
      missing++;
      continue;
    }
    sumSq += (rig.T_w_IMU.translation() - it->second.translation()).squaredNorm();
    problem.addPosePrior(rigIndex, it->second.inverse(), H);
    n++;
  }
  std::cout << fmt::format(
                   "Soft position priors: {} rigs ({} without reference), std {:.3f} m, "
                   "initial rms offset {:.4f} m, from {}",
                   n,
                   missing,
                   posStd,
                   n > 0 ? std::sqrt(sumSq / n) : 0.0,
                   csv)
            << std::endl;
}

// One pass: load, triangulate, optimize, save.
//
// Device profile (--profile auto|aria|generic, InitSettings::applyDeviceProfile): the defaults of
// --pls-scale, --imu-half-sample and --earth-rate-up (on for Project Aria glasses, off otherwise)
// and of --imu-extr-parent-cam (aria: imu-left through camera-slam-left, otherwise none); options
// given on the command line are kept.
//
// The optimizer's damping and stopping schedule are options (OptimizerSettings):
// --damping-good-factor, --initial-damping, --later-pass-initial-damping, --min-damping,
// --relative-cost-tolerance, --absolute-cost-tolerance, --stop-step-mm. They replace the
// environment variables VIBA_DAMPING_GOOD, VIBA_PASS_INIT_DAMPING, VIBA_PASS_ABS_TOL,
// VIBA_PASS_REL_TOL, VIBA_STOP_POS_MM and VIBA_PASS_MAX_ITERS, which have no effect any more
// (nor have VIBA_ITER_DUMP, now --dump-iterations, and the removed VIBA_STEP_DIAG,
// VIBA_STEP_EXTEND, VIBA_PCG_RESIDUAL, VIBA_YAW_KNOT_FOLD).
//
// Test hooks of the yaw-drift knots (environment, off by default):
//   VIBA_YAW_GAUGE_TEST=<rad/s> yaw-drift knots away from 0 with the variables changed to
//                               compensate, before the optimization: the histogram printed after
//                               it has to be that printed before (neutrality of the knots)
//   VIBA_YAW_KNOT_INIT=<rad/s>  starts the knots away from 0, for --verify-jacobians
//                               (SingleSessionProblem.cpp; TestLoopBundle sets it)
//   VIBA_VERIFY_JAC_TOL=<rel>,<abs> tolerances of --verify-jacobians (default 1e-3,1e-3; an
//                               absolute tolerance of 0 prints the plain relative errors)
static int gPass = 1;
// the pass at whose end the loop stage runs (default: the last; --lc-joint-passes: the last of --num-passes)
static bool gLoopStageThisPass = false;
static double gAdaptiveEndMedian = -1.0; // --tracking-obs-loss-adaptive-from-end: carried to the next pass

// --earth-rate-horizontal-std: the estimate of the Earth's angular velocity after an optimizer call
static void logEarthRate(const visual_inertial_ba::SingleSessionProblem& problem, const char* when) {
  if (!problem.earthRateHorizontalOn()) {
    return;
  }
  const visual_inertial_ba::Vec3 w = problem.earthRateWorld();
  std::cout << fmt::format(
                   "Earth rate estimate (pass {}, {}): horizontal ({:.4e}, {:.4e}) rad/s, "
                   "magnitude {:.4e} rad/s, azimuth atan2(y, x) {:.2f} deg; vertical {:.4e} rad/s; "
                   "norm {:.4e} rad/s (Earth: 7.292e-5)",
                   gPass,
                   when,
                   w.x(),
                   w.y(),
                   std::hypot(w.x(), w.y()),
                   std::atan2(w.y(), w.x()) * 180.0 / M_PI,
                   w.z(),
                   w.norm())
            << std::endl;
}
static int gOptimizerCall = 0;
static std::string gDumpDir; // --dump-iterations
static std::string gFactorDump; // --dump-factor-costs

// --dump-factor-costs <prefix>: every factor's cost at the end of each pass, <prefix>_pass<k>.csv.
// kind: visual / inertial / other (store name); visual rows give the observing rig, its time, the
// track, the camera, the point's depth and projected pixel (u, v) and the unweighted residual
// (eu, ev); inertial rows give the two rigs.
static void dumpFactorCosts(
    const SingleSessionProblem& problem,
    small_thing::Optimizer& opt,
    const std::filesystem::path& outputsDir) {
  if (gFactorDump.empty()) {
    return;
  }
  std::filesystem::path prefix(gFactorDump); // relative: in the pass's output folder
  if (prefix.is_relative()) {
    prefix = outputsDir / prefix;
  }
  const std::string path = fmt::format("{}_pass{}.csv", prefix.string(), gPass);
  std::unordered_map<const small_thing::VarBase*, int64_t> rigOfVar, trackOfVar;
  std::unordered_map<const small_thing::VarBase*, int> camOfVar;
  for (const auto& [r, rig] : problem.inertialPoses()) {
    rigOfVar[&rig.T_bodyImu_world] = r;
    rigOfVar[&rig.vel_world] = r;
    rigOfVar[&rig.omega] = r;
  }
  for (int64_t k = 0; k < problem.numPointTrackVariables(); k++) {
    trackOfVar[&problem.pointTrack(k)] = k;
  }
  for (int64_t i = 0; i < problem.numCameraModelVariables(); i++) {
    camOfVar[&problem.cameraModel_at(i).var] = problem.cameraModel_at(i).sensorIndex;
  }
  // (camera extrinsics only: numExtrinsicsVariables() also counts the IMU extrinsics, which read
  // past the camera ones until 2026-12-04)
  for (int64_t i = 0; i < problem.numCameraExtrinsicsVariables(); i++) {
    camOfVar[&problem.T_Cam_BodyImu_at(i).var] = problem.T_Cam_BodyImu_at(i).sensorIndex;
  }
  std::ofstream ofs(path);
  ofs << "kind,cost,rig,t_s,track,cam,depth,u,v,eu,ev,rig2\n";
  // inertial factors also go to <prefix>_inertial_pass<N>.csv: the unweighted 9-vector error (rotation,
  // velocity, position) and the upper triangle of its precision matrix, for offline splits of the cost
  std::ofstream ofsI(fmt::format("{}_inertial_pass{}.csv", prefix.string(), gPass));
  ofsI << "rig,rig2,t_s";
  for (int k = 0; k < 9; k++) {
    ofsI << ",e" << k;
  }
  for (int r = 0; r < 9; r++) {
    for (int c = r; c < 9; c++) {
      ofsI << ",W" << r << c;
    }
  }
  ofsI << "\n";
  int64_t nRows = 0;
  for (const auto& [tid, store] : opt.factorStores.stores) {
    if (store->role() != small_thing::FactorStoreBase::kRoleNormal) {
      continue;
    }
    const std::string name = store->name();
    const bool visual = name.find("visual_inertial_ba::VisualFactor") != std::string::npos ||
        name.find("visual_inertial_ba::RollingShutterVisualFactor") != std::string::npos;
    const bool inertial = name.find("visual_inertial_ba::InertialFactor") != std::string::npos;
    std::string kind = visual ? "visual" : inertial ? "inertial" : "other";
    if (!visual && !inertial) { // short tag of the store: the enclosing function name
      auto p = name.find("SingleSessionProblem::");
      kind = p == std::string::npos ? "other" : name.substr(p + 22, name.find('(', p) - p - 22);
    }
    Eigen::VectorXd err(store->totalErrorDimensionality() / std::max<int64_t>(1, store->numCosts()));
    for (int64_t i = 0, n = store->numCosts(); i < n; i++) {
      std::vector<int64_t> rigs;
      int64_t track = -1;
      int cam = -1;
      for (int v = 0;; v++) {
        const small_thing::VarBase* var = store->costVar(i, v);
        if (!var) {
          break;
        }
        if (auto it = rigOfVar.find(var); it != rigOfVar.end()) {
          if (std::find(rigs.begin(), rigs.end(), it->second) == rigs.end()) {
            rigs.push_back(it->second);
          }
        } else if (auto it2 = trackOfVar.find(var); it2 != trackOfVar.end()) {
          track = it2->second;
        } else if (auto it3 = camOfVar.find(var); it3 != camOfVar.end()) {
          cam = it3->second;
        }
      }
      const auto cost = store->singleCost(i);
      int64_t rig = rigs.empty() ? -1 : rigs[0];
      int64_t rig2 = rigs.size() > 1 ? rigs[1] : -1;
      double depth = NAN, u = NAN, vv = NAN, eu = NAN, ev = NAN;
      if (visual && track >= 0) {
        const int64_t host = problem.pointTrack_host(track).rigIndex;
        if (rigs.size() > 1 && rig == host) {
          std::swap(rig, rig2);
        }
        if (rig < 0) { // observation in the host rig (factor without a rig variable)
          rig = host;
        }
        if (rig >= 0 && cam >= 0) {
          const SE3 T_cam_world = problem.T_Cam_BodyImu(rig, cam).var.value *
              problem.inertialPose(rig).T_bodyImu_world.value;
          const Vec3 pc = T_cam_world * problem.pointTrack_world(track);
          depth = pc.z();
          if (pc.z() > 1e-6) {
            const Eigen::Vector2d px =
                problem.cameraModel(rig, cam).var.value.model.projectNoChecks(pc);
            u = px.x();
            vv = px.y();
          }
        }
        if (err.size() == 2 && !store->unweightedError(i, err)) { // (returns true on failure)
          eu = err(0);
          ev = err(1);
        }
      }
      const double t =
          rig >= 0 ? problem.inertialPose(rig).timestampUs * 1e-6 : std::numeric_limits<double>::quiet_NaN();
      if (inertial && err.size() == 9) {
        Eigen::VectorXd e9(9);
        Eigen::MatrixXd W9(9, 9);
        if (!store->unweightedError(i, e9) && store->precisionMatrix(i, W9)) {
          ofsI << fmt::format("{},{},{:.6f}", rig, rig2, t);
          for (int k = 0; k < 9; k++) {
            ofsI << fmt::format(",{:.9g}", e9(k));
          }
          for (int r = 0; r < 9; r++) {
            for (int c = r; c < 9; c++) {
              ofsI << fmt::format(",{:.9g}", W9(r, c));
            }
          }
          ofsI << "\n";
        }
      }
      ofs << fmt::format(
          "{},{:.6g},{},{:.6f},{},{},{:.4g},{:.2f},{:.2f},{:.3g},{:.3g},{}\n",
          kind,
          cost.has_value() ? *cost : std::numeric_limits<double>::quiet_NaN(),
          rig,
          t,
          track,
          cam,
          depth,
          u,
          vv,
          eu,
          ev,
          rig2);
      nRows++;
    }
  }
  std::cout << fmt::format("Factor costs ({} rows) dumped to {}", nRows, path) << std::endl;
}

static std::string gVisualMotionDump; // --dump-visual-motion (1211l)

// --dump-visual-motion <prefix>: one row per visual factor (normal role) at the end of each pass,
// <prefix>_pass<k>.csv (relative prefix: in the pass's output folder), for fits of the residual
// against the image velocity of the point (time offset, row time). Columns in the file's header.
static void dumpVisualMotion(
    const SingleSessionProblem& problem,
    const SingleSessionAdapter& adapter,
    small_thing::Optimizer& opt,
    const std::filesystem::path& outputsDir) {
  if (gVisualMotionDump.empty()) {
    return;
  }
  std::filesystem::path prefix(gVisualMotionDump);
  if (prefix.is_relative()) {
    prefix = outputsDir / prefix;
  }
  const std::string path = fmt::format("{}_pass{}.csv", prefix.string(), gPass);
  std::ofstream ofs(path);
  ofs << "# --dump-visual-motion (VI-BA 1211l), pass " << gPass
      << ": one row per visual factor. point_id: session_observations.csv; track: internal index; "
         "rig: observing key rig, t_s its time; host_rig: the point's host rig (-1: world point); "
         "cam: sensor index; rs: 1 = factor with a time model (rolling shutter / camera time offset "
         "/ parasitic-light shift), 0 = global-shutter factor; yaw: 1 = yaw-drift-knot factor. "
         "u_obs v_obs: observed pixel; u_pred v_pred: the factor's projection; ru rv = pred - obs "
         "[px], not whitened; the factor's whitened residual (wu, wv) = sqrtH * (ru, rv), sqrtH = "
         "[h00 h01; h10 h11]; cost = 0.5 * rho(wu^2 + wv^2), rho1 = rho' there. dt_s = row_term_s + "
         "offset_term_s + pls_term_s: the time of the observation minus the rig time, as the factor "
         "applies it: row_term = readout * (v_obs / image_height - 0.5) (rows read top to bottom, "
         "v_obs = image_height / 2 at the rig time), offset_term = -(camera time offset "
         "Dev_Camera), pls_term = the parasitic-light shift; all 0 when rs = 0. du_dt dv_dt [px/s]: "
         "d(u_pred, v_pred) / d(dt), the point static in the world, central difference (+-1e-5 s on "
         "the extra time shift) through the factor's own code with the rig's inertial motion data "
         "(gyro-integrated rotation, accelerometer + rig velocity variable + gravity; "
         "RollingShutterData) around the rig time; rs = 0: the rolling-shutter counterpart of the "
         "factor on the same data (yaw = 1 and rs = 0: without the yaw drift)\n";
  ofs << "point_id,track,rig,host_rig,t_s,cam,rs,yaw,u_obs,v_obs,u_pred,v_pred,ru,rv,du_dt,dv_dt,"
         "dt_s,row_term_s,offset_term_s,pls_term_s,cost,rho1,image_height,wu,wv,h00,h01,h10,h11,"
         "xw,yw,zw\n"; // (1211n: xw yw zw = the point in world coordinates)
  const int64_t nRows = problem.dumpVisualMotion(opt, adapter.pointTrackInputIds(), ofs);
  std::cout << fmt::format("Visual motion ({} rows) dumped to {}", nRows, path) << std::endl;
}

// (1214a) --point-cam-offset-std-px: the per-(point, camera) image offsets at the end of each pass,
// <pass output folder>/point_cam_offsets_pass<k>.csv (point_id,camera,kind,n_rows,sigma_px,bu,bv) and a log summary
static void dumpPointCamOffsets(
    const SingleSessionProblem& problem,
    const SingleSessionAdapter& adapter,
    const std::filesystem::path& outputsDir) {
  if (problem.numPointCamOffsets() == 0) {
    return;
  }
  problem.logPointCamOffsets(fmt::format("pass {} end", gPass));
  std::filesystem::create_directories(outputsDir);
  const std::string path = (outputsDir / fmt::format("point_cam_offsets_pass{}.csv", gPass)).string();
  std::ofstream ofs(path);
  const int64_t n = problem.writePointCamOffsets(adapter.pointTrackInputIds(), ofs);
  std::cout << fmt::format("Point-cam offsets ({} rows) written to {}", n, path) << std::endl;
}

static std::string gPreintCheck; // --check-preint-lin

// --sensitivity-out (docs/sensitivity.md): at the end of the last pass's open-loop optimization
static SensitivityRunOptions gSens;
// the gauge anchor of the bridge covariance report (--lc-bridge-cov), as --sensitivity-gauge auto:
// none with control points, pos with a given Earth rate (heading observable), else posyaw
static std::string gBridgeCovGauge = "posyaw";
// --control-points-sigma-infl of a sensitivity run when none is given: the control-point priors
// then fix only the gauge (position and heading) at the least-squares alignment, without pulling
// the trajectory's soft modes (docs/sensitivity.md)
static constexpr double kSensitivityCpSigmaInfl = 1000.0;

// --check-preint-lin <prefix>: does the first-order compensation of the frozen pre-integrations (the
// factor's J * (calib boxMinus calibEvalPoint)) agree with an actual re-integration at the changed
// calibration? Runs after the optimization of each pass; everything (calibration values,
// pre-integrations) is put back as it was, so the run's results do not change.
//   A. every inertial factor's unweighted 9-vector error with the frozen pre-integrations (i) and after
//      regenerateAllPreintegrationsFromImuMeasurements() at the current calibration (ii), costs, and
//      the calibration correction (current boxMinus evaluation point): <prefix>_pass<k>_factors.csv
//   B. at the re-integrated state (linearization point = current calibration), one tangent component
//      at a time, every IMU calibration variable moved by +delta: error (a) of the frozen
//      pre-integrations with the compensation, (b) of pre-integrations regenerated at the moved
//      calibration; rms over the factors of a - r0, b - r0, a - b per block (rms = sqrt of the mean
//      squared norm of the 3-vector); also the same at the level of the pre-integration itself (J's
//      rotation row applied on the left, exp(J d) R, as combineJacs builds it, or on the right,
//      R exp(J d), as InertialFactor applied it until 2026-12-02): <prefix>_pass<k>_groups.csv
// Only the IMU calibration variables are touched: poses, velocities, gravity (knots), scale and drift
// knots, Earth rate and extrinsics stay as they are. The thermal coefficients (--imu-temp-*) enter the
// calibration random-walk factors only (RandomWalkFactor.cpp), not the inertial factors. See
// docs/preintegration_rotation_frame.md.
static void checkPreintLinearization(
    SingleSessionProblem& problem,
    SingleSessionAdapter& adapter,
    small_thing::Optimizer& opt,
    const std::filesystem::path& outputsDir) {
  if (gPreintCheck.empty()) {
    return;
  }
  std::filesystem::path prefix(gPreintCheck);
  if (prefix.is_relative()) {
    prefix = outputsDir / prefix;
  }
  if (!prefix.parent_path().empty()) {
    std::filesystem::create_directories(prefix.parent_path());
  }
  const auto tStart = std::chrono::steady_clock::now();

  // --- the inertial factors: store, index, rigs, IMU, calibration variable
  std::unordered_map<const small_thing::VarBase*, int64_t> rigOfVar;
  for (const auto& [r, rig] : problem.inertialPoses()) {
    rigOfVar[&rig.T_bodyImu_world] = r;
    rigOfVar[&rig.vel_world] = r;
    rigOfVar[&rig.omega] = r;
  }
  const int numCalib = int(problem.numImuCalibVariables());
  std::unordered_map<const small_thing::VarBase*, int> calibOfVar;
  for (int k = 0; k < numCalib; k++) {
    calibOfVar[&problem.imuCalib_at(k).var] = k;
  }
  struct InertialRef {
    small_thing::FactorStoreBase* store;
    int64_t i;
    int64_t rigA, rigB;
    int imu, calib;
  };
  std::vector<InertialRef> fs;
  int64_t numSkipped = 0, numCalibNotPrevRig = 0, numNoPreint = 0;
  for (const auto& [tid, store] : opt.factorStores.stores) {
    if (store->role() != small_thing::FactorStoreBase::kRoleNormal || store->numCosts() == 0) {
      continue;
    }
    const std::string name = store->name();
    if (name.find("InertialFactor") == std::string::npos ||
        store->totalErrorDimensionality() != 9 * store->numCosts()) {
      continue;
    }
    // (the factor type: the first template argument of the store)
    const auto p0 = name.find('<');
    std::string shortName = p0 == std::string::npos ? name : name.substr(p0 + 1, 160);
    int64_t numOther = 0, numVarsPerCost = 0;
    for (int64_t i = 0, n = store->numCosts(); i < n; i++) {
      std::vector<int64_t> rigs;
      int calib = -1, numCalibVars = 0;
      int v = 0;
      for (;; v++) {
        const small_thing::VarBase* var = store->costVar(i, v);
        if (!var) {
          break;
        }
        if (auto it = rigOfVar.find(var); it != rigOfVar.end()) {
          if (std::find(rigs.begin(), rigs.end(), it->second) == rigs.end()) {
            rigs.push_back(it->second);
          }
        } else if (auto it2 = calibOfVar.find(var); it2 != calibOfVar.end()) {
          calib = it2->second;
          numCalibVars++;
        } else {
          numOther += (i == 0);
        }
      }
      numVarsPerCost = v;
      if (rigs.size() != 2 || numCalibVars != 1) {
        numSkipped++;
        continue;
      }
      if (problem.inertialPose(rigs[0]).timestampUs > problem.inertialPose(rigs[1]).timestampUs) {
        std::swap(rigs[0], rigs[1]);
      }
      const int imu = problem.imuCalib_at(calib).sensorIndex;
      // the variable that generatePreintegration reads for this interval: that of the previous rig
      if (&problem.imuCalib(rigs[0], imu).var != &problem.imuCalib_at(calib).var) {
        numCalibNotPrevRig++;
      }
      if (adapter.findPreintegration(rigs[1], imu) == nullptr) {
        numNoPreint++;
        continue;
      }
      fs.push_back({store.get(), i, rigs[0], rigs[1], imu, calib});
    }
    std::cout << fmt::format(
                     "Pre-integration check: store {}...: {} factors, {} variables each ({} other than "
                     "rig states and the IMU calibration)",
                     shortName,
                     store->numCosts(),
                     numVarsPerCost,
                     numOther)
              << std::endl;
  }
  std::sort(fs.begin(), fs.end(), [&](const InertialRef& a, const InertialRef& b) {
    return std::make_pair(a.imu, problem.inertialPose(a.rigA).timestampUs) <
        std::make_pair(b.imu, problem.inertialPose(b.rigA).timestampUs);
  });
  const int64_t nF = int64_t(fs.size());
  std::cout << fmt::format(
                   "Pre-integration check (pass {}): {} inertial factors, {} skipped (not 2 rigs and 1 "
                   "IMU calibration), {} reading a calibration variable other than the previous rig's, "
                   "{} without a pre-integration of (next rig, IMU); {} IMU calibration variables",
                   gPass,
                   nF,
                   numSkipped,
                   numCalibNotPrevRig,
                   numNoPreint,
                   numCalib)
            << std::endl;
  if (nF == 0 || numCalib == 0) {
    return;
  }

  // --- tangent components of the IMU calibration and their perturbations
  const ImuCalibrationJacobianIndices& jac = *problem.imuCalib_at(0).var.value.jacInd;
  const int nT = jac.getErrorStateSize();
  struct Comp {
    std::string group;
    int k, t;
    double delta;
  };
  std::vector<Comp> comps;
  auto addGroup = [&](const std::string& g, int idx, int n, double delta) {
    if (idx >= 0) {
      for (int k = 0; k < n; k++) {
        comps.push_back({g, k, idx + k, delta});
      }
    }
  };
  addGroup("gyro_bias", jac.gyroBiasIdx(), 3, 1e-5);
  addGroup("accel_bias", jac.accelBiasIdx(), 3, 1e-3);
  addGroup("gyro_scale", jac.gyroScaleIdx(), 3, 1e-4); // (tangent: the inverse scale)
  addGroup("accel_scale", jac.accelScaleIdx(), 3, 1e-4);
  addGroup("gyro_nonorth", jac.gyroNonorthIdx(), 6, 1e-4);
  addGroup("accel_nonorth", jac.accelNonorthIdx(), 3, 1e-4);
  addGroup("ref_time_offset", jac.referenceImuTimeOffsetIdx(), 1, 2e-5);
  addGroup("gyro_accel_time_offset", jac.gyroAccelTimeOffsetIdx(), 1, 2e-5);
  addGroup("gyro_g_sensitivity", jac.gyroGSensitivityIdx(), 9, 1e-6); // rad/s per m/s^2
  addGroup("accel_axes_offset", jac.accelAxesOffsetIdx(), 6, 1e-3); // m
  for (int o = 0; o < jac.gyroNonLinearityOrds(); o++) {
    addGroup(fmt::format("gyro_nonlin_pow{}", o + 2), jac.gyroNonLinearityIdx() + 3 * o, 3, 1e-4);
  }
  for (int o = 0; o < jac.accelNonLinearityOrds(); o++) {
    addGroup(
        fmt::format("accel_nonlin_pow{}", o + 2),
        jac.accelNonLinearityIdx() + 3 * o,
        3,
        1e-5 * std::pow(0.1, o));
  }
  {
    std::string list;
    for (const auto& c : comps) {
      if (c.k == 0) {
        list += fmt::format(" {} (tangent {}, delta {:g})", c.group, c.t, c.delta);
      }
    }
    std::cout << fmt::format("Pre-integration check: error state size {}, groups:{}", nT, list)
              << std::endl;
  }

  // --- evaluation of all factors
  auto evalAll = [&](std::vector<Vec9>& e, std::vector<double>* cost, std::vector<double>* chi2) {
    e.assign(nF, Vec9::Constant(std::numeric_limits<double>::quiet_NaN()));
    if (cost) {
      cost->assign(nF, std::numeric_limits<double>::quiet_NaN());
    }
    if (chi2) {
      chi2->assign(nF, std::numeric_limits<double>::quiet_NaN());
    }
    Eigen::VectorXd err(9);
    Eigen::MatrixXd W(9, 9);
    for (int64_t f = 0; f < nF; f++) {
      if (fs[f].store->unweightedError(fs[f].i, err)) { // (true on failure)
        continue;
      }
      e[f] = err;
      if (cost) {
        const auto c = fs[f].store->singleCost(fs[f].i);
        (*cost)[f] = c.has_value() ? *c : std::numeric_limits<double>::quiet_NaN();
      }
      if (chi2 && fs[f].store->precisionMatrix(fs[f].i, W)) {
        (*chi2)[f] = err.dot(W * err);
      }
    }
  };
  // rms over the factors (of IMU `imu`, or all for -1) of the norm of block b of x - y
  auto rmsBlock = [&](const std::vector<Vec9>& x, const std::vector<Vec9>* y, int b, int imu) {
    double s = 0.0;
    int64_t n = 0;
    for (int64_t f = 0; f < nF; f++) {
      if (imu >= 0 && fs[f].imu != imu) {
        continue;
      }
      const Vec3 d = y ? Vec3(x[f].segment<3>(3 * b) - (*y)[f].segment<3>(3 * b))
                       : Vec3(x[f].segment<3>(3 * b));
      if (d.allFinite()) {
        s += d.squaredNorm();
        n++;
      }
    }
    return n > 0 ? std::sqrt(s / n) : std::numeric_limits<double>::quiet_NaN();
  };
  auto sumFinite = [](const std::vector<double>& v) {
    double s = 0.0;
    for (const double x : v) {
      s += std::isfinite(x) ? x : 0.0;
    }
    return s;
  };
  std::set<int> imus;
  for (const auto& f : fs) {
    imus.insert(f.imu);
  }

  // --- saved state (restored exactly at the end)
  std::vector<ImuCalibParam> savedCalib;
  for (int k = 0; k < numCalib; k++) {
    savedCalib.push_back(problem.imuCalib_at(k).var.value);
  }
  const auto savedPreints = adapter.preintegrationsCopy();

  // --- A. the actual jump
  std::vector<Vec9> eI, eII;
  std::vector<double> costI, costII, chiI, chiII;
  evalAll(eI, &costI, &chiI);
  std::vector<Eigen::VectorXd> corr(nF, Eigen::VectorXd::Zero(nT));
  for (int64_t f = 0; f < nF; f++) {
    const auto* pre = adapter.findPreintegration(fs[f].rigB, fs[f].imu);
    problem.imuCalib_at(fs[f].calib).var.value.boxMinus(pre->calibEvalPoint, corr[f]);
  }
  const auto tRegen0 = std::chrono::steady_clock::now();
  adapter.regenerateAllPreintegrationsFromImuMeasurements();
  const double regenSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tRegen0).count();
  evalAll(eII, &costII, &chiII);
  double maxCorrAfterRegen = 0.0;
  for (int64_t f = 0; f < nF; f++) {
    const auto* pre = adapter.findPreintegration(fs[f].rigB, fs[f].imu);
    Eigen::VectorXd d(nT);
    problem.imuCalib_at(fs[f].calib).var.value.boxMinus(pre->calibEvalPoint, d);
    maxCorrAfterRegen = std::max(maxCorrAfterRegen, d.cwiseAbs().maxCoeff());
  }
  {
    std::ofstream ofs(fmt::format("{}_pass{}_factors.csv", prefix.string(), gPass));
    ofs << "imu,rig,rig2,t_s,t2_s,dt_s,calib";
    for (const char* tag : {"i", "ii"}) {
      for (int k = 0; k < 9; k++) {
        ofs << ",e" << k << "_" << tag;
      }
    }
    ofs << ",cost_i,cost_ii,chi2_i,chi2_ii";
    for (const auto& c : comps) {
      ofs << ",d_" << c.group << c.k;
    }
    ofs << "\n";
    for (int64_t f = 0; f < nF; f++) {
      const int64_t ta = problem.inertialPose(fs[f].rigA).timestampUs;
      const int64_t tb = problem.inertialPose(fs[f].rigB).timestampUs;
      ofs << fmt::format(
          "{},{},{},{:.6f},{:.6f},{:.6f},{}",
          fs[f].imu,
          fs[f].rigA,
          fs[f].rigB,
          ta * 1e-6,
          tb * 1e-6,
          (tb - ta) * 1e-6,
          fs[f].calib);
      for (const auto* e : {&eI, &eII}) {
        for (int k = 0; k < 9; k++) {
          ofs << fmt::format(",{:.9g}", (*e)[f][k]);
        }
      }
      ofs << fmt::format(",{:.9g},{:.9g},{:.9g},{:.9g}", costI[f], costII[f], chiI[f], chiII[f]);
      for (const auto& c : comps) {
        ofs << fmt::format(",{:.9g}", corr[f][c.t]);
      }
      ofs << "\n";
    }
  }
  std::cout << fmt::format(
                   "Pre-integration check A (pass {}): re-integration at the current calibration took "
                   "{:.2f} s; largest |calib boxMinus evaluation point| after it {:.3g} (0: the factor "
                   "and the re-integration read the same variable)",
                   gPass,
                   regenSec,
                   maxCorrAfterRegen)
            << std::endl;
  std::cout << fmt::format(
                   "Pre-integration check A (pass {}): inertial cost (i) frozen + compensation {:.6g}, "
                   "(ii) re-integrated {:.6g}, change {:+.6g}; e^T W e (i) {:.6g}, (ii) {:.6g}",
                   gPass,
                   sumFinite(costI),
                   sumFinite(costII),
                   sumFinite(costII) - sumFinite(costI),
                   sumFinite(chiI),
                   sumFinite(chiII))
            << std::endl;
  for (const int imu : imus) {
    std::cout << fmt::format(
                     "Pre-integration check A (pass {}, IMU {}): rms error (i) rot {:.4e} vel {:.4e} "
                     "pos {:.4e}; (ii) rot {:.4e} vel {:.4e} pos {:.4e}; (ii)-(i) rot {:.4e} vel {:.4e} "
                     "pos {:.4e}",
                     gPass,
                     imu,
                     rmsBlock(eI, nullptr, 0, imu),
                     rmsBlock(eI, nullptr, 1, imu),
                     rmsBlock(eI, nullptr, 2, imu),
                     rmsBlock(eII, nullptr, 0, imu),
                     rmsBlock(eII, nullptr, 1, imu),
                     rmsBlock(eII, nullptr, 2, imu),
                     rmsBlock(eII, &eI, 0, imu),
                     rmsBlock(eII, &eI, 1, imu),
                     rmsBlock(eII, &eI, 2, imu))
              << std::endl;
    std::string moved;
    for (const auto& c : comps) {
      double s = 0.0, s2 = 0.0;
      int64_t n = 0;
      for (int64_t f = 0; f < nF; f++) {
        if (fs[f].imu == imu) {
          s += corr[f][c.t];
          s2 += corr[f][c.t] * corr[f][c.t];
          n++;
        }
      }
      moved += fmt::format(
          "\n    {}[{}]: mean {:+.4e} rms {:.4e} ({:.3g} deltas)",
          c.group,
          c.k,
          s / std::max<int64_t>(n, 1),
          std::sqrt(s2 / std::max<int64_t>(n, 1)),
          std::sqrt(s2 / std::max<int64_t>(n, 1)) / c.delta);
    }
    std::cout << fmt::format(
                     "Pre-integration check A (pass {}, IMU {}): calibration correction since the "
                     "pre-integration (over the factors):{}",
                     gPass,
                     imu,
                     moved)
              << std::endl;
  }

  // --- B. one component at a time, at the re-integrated state
  const auto linPreints = adapter.preintegrationsCopy(); // (evaluation point = current calibration)
  const std::vector<Vec9>& r0 = eII;
  std::ofstream gcsv(fmt::format("{}_pass{}_groups.csv", prefix.string(), gPass));
  gcsv << "group,comp,tangent,delta,imu,n";
  for (const char* b : {"rot", "vel", "pos"}) {
    gcsv << fmt::format(",{0}_a_r0,{0}_b_r0,{0}_a_b,{0}_ratio", b);
  }
  gcsv << ",pre_rot_b,pre_rot_left,pre_rot_right,pre_vel_b,pre_vel_mis,pre_pos_b,pre_pos_mis\n";
  std::cout << "Pre-integration check B (pass " << gPass
            << "): per component, rms over the factors of a-r0 / b-r0 / a-b and ratio |a-b|/|b-r0| "
               "per block (a: frozen + compensation, b: re-integrated); pre: the pre-integration "
               "alone, rms of the actual change b, of the mismatch with J applied on the left and on "
               "the right (rotation), of the mismatch (velocity, position)"
            << std::endl;
  std::vector<Vec9> eA, eB;
  for (const auto& c : comps) {
    for (int k = 0; k < numCalib; k++) {
      ImuCalibParam v = savedCalib[k];
      Eigen::VectorXd step = Eigen::VectorXd::Zero(nT);
      step[c.t] = c.delta;
      v.boxPlus(step);
      problem.imuCalib_at(k).var.value = v;
    }
    evalAll(eA, nullptr, nullptr);
    adapter.regenerateAllPreintegrationsFromImuMeasurements();
    evalAll(eB, nullptr, nullptr);
    // pre-integration level: P0 (at the current calibration) + J d against Pb (re-integrated)
    std::vector<Vec<7>> pre(nF, Vec<7>::Constant(std::numeric_limits<double>::quiet_NaN()));
    for (int64_t f = 0; f < nF; f++) {
      const auto& P0 = linPreints.at({fs[f].rigB, fs[f].imu});
      const auto* Pb = adapter.findPreintegration(fs[f].rigB, fs[f].imu);
      Eigen::VectorXd d(nT);
      problem.imuCalib_at(fs[f].calib).var.value.boxMinus(P0.calibEvalPoint, d);
      const Vec9 cJ = P0.J * d;
      const SO3 Rl = SO3::exp(cJ.head<3>()) * P0.rvp.R;
      const SO3 Rr = P0.rvp.R * SO3::exp(cJ.head<3>());
      pre[f] << (Pb->rvp.R * P0.rvp.R.inverse()).log().norm(), (Pb->rvp.R * Rl.inverse()).log().norm(),
          (Pb->rvp.R * Rr.inverse()).log().norm(), (Pb->rvp.dV - P0.rvp.dV).norm(),
          (Pb->rvp.dV - P0.rvp.dV - cJ.segment<3>(3)).norm(), (Pb->rvp.dP - P0.rvp.dP).norm(),
          (Pb->rvp.dP - P0.rvp.dP - cJ.segment<3>(6)).norm();
    }
    for (int k = 0; k < numCalib; k++) {
      problem.imuCalib_at(k).var.value = savedCalib[k];
    }
    adapter.restorePreintegrations(linPreints);
    std::vector<int> imuSel = {-1};
    if (imus.size() > 1) {
      imuSel.insert(imuSel.end(), imus.begin(), imus.end());
    }
    for (const int imu : imuSel) {
      int64_t n = 0;
      Vec<7> preRms = Vec<7>::Zero();
      for (int64_t f = 0; f < nF; f++) {
        if ((imu < 0 || fs[f].imu == imu) && pre[f].allFinite()) {
          preRms += pre[f].cwiseAbs2();
          n++;
        }
      }
      preRms = (preRms / std::max<int64_t>(n, 1)).cwiseSqrt();
      gcsv << fmt::format("{},{},{},{:g},{},{}", c.group, c.k, c.t, c.delta, imu < 0 ? "all" : std::to_string(imu), n);
      std::string line = fmt::format(
          "  {:>22}[{}] d={:<7g} imu {:>3}:", c.group, c.k, c.delta, imu < 0 ? "all" : std::to_string(imu));
      for (int b = 0; b < 3; b++) {
        const double ar = rmsBlock(eA, &r0, b, imu), br = rmsBlock(eB, &r0, b, imu),
                     ab = rmsBlock(eA, &eB, b, imu);
        const double ratio = br > 0.0 ? ab / br : std::numeric_limits<double>::quiet_NaN();
        gcsv << fmt::format(",{:.6g},{:.6g},{:.6g},{:.6g}", ar, br, ab, ratio);
        line += fmt::format(
            " | {} {:.3e} {:.3e} {:.3e} r={:.3g}", b == 0 ? "rot" : b == 1 ? "vel" : "pos", ar, br, ab, ratio);
      }
      for (int k = 0; k < 7; k++) {
        gcsv << fmt::format(",{:.6g}", preRms[k]);
      }
      gcsv << "\n";
      line += fmt::format(
          " || pre rot {:.3e} L {:.3e} R {:.3e} vel {:.3e} {:.3e} pos {:.3e} {:.3e}",
          preRms[0], preRms[1], preRms[2], preRms[3], preRms[4], preRms[5], preRms[6]);
      std::cout << line << std::endl;
    }
  }
  gcsv.close();

  // --- everything back as it was: the calibration values and the frozen pre-integrations
  for (int k = 0; k < numCalib; k++) {
    problem.imuCalib_at(k).var.value = savedCalib[k];
  }
  adapter.restorePreintegrations(savedPreints);
  std::vector<Vec9> eEnd;
  evalAll(eEnd, nullptr, nullptr);
  double maxDiff = 0.0;
  for (int64_t f = 0; f < nF; f++) {
    for (int k = 0; k < 9; k++) {
      if (std::isfinite(eI[f][k]) || std::isfinite(eEnd[f][k])) {
        maxDiff = std::max(maxDiff, std::abs(eEnd[f][k] - eI[f][k]));
      }
    }
  }
  std::cout << fmt::format(
                   "Pre-integration check (pass {}): state restored, largest change of an inertial "
                   "error against before the check {:.3g} (must be 0); {:.1f} s; written {}_pass{}_*.csv",
                   gPass,
                   maxDiff,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count(),
                   prefix.string(),
                   gPass)
            << std::endl;
}

// --dump-iterations <dir>: key-rig poses before every iteration and at the end of every optimizer
// call, <dir>/p<pass>_c<call>_i<iteration|end>.txt, 't[s] x y z qx qy qz qw' of the body (IMU) in
// the world
static void dumpRigPoses(const SingleSessionProblem& problem, const std::string& tag) {
  if (gDumpDir.empty()) {
    return;
  }
  const std::string& dir = gDumpDir;
  std::filesystem::create_directories(dir);
  // (the true states: the variables with the yaw-drift knots applied, if there are any)
  std::vector<std::pair<int64_t, SE3>> poses;
  for (const auto& s : problem.yawKnots_trueStates()) {
    poses.emplace_back(s.timestampUs, s.T_bodyImu_world.inverse());
  }
  std::ofstream out(
      std::filesystem::path(dir) / fmt::format("p{}_c{}_i{}.txt", gPass, gOptimizerCall, tag));
  for (const auto& [timestampUs, T_world_body] : poses) {
    const Eigen::Quaterniond q = T_world_body.unit_quaternion();
    const Vec3 p = T_world_body.translation();
    out << fmt::format(
        "{:.6f} {:.9f} {:.9f} {:.9f} {:.10f} {:.10f} {:.10f} {:.10f}\n",
        timestampUs * 1e-6, p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w());
  }
}

// factory IMU time offsets (instantaneous sample times) -> the pre-integration's convention
static void adjustImuTimeOffsets(SessionData& fData, const InitSettings& s) {
  if (!s.imuHalfSample && s.accelLaterMs == 0.0) {
    return;
  }
  auto& factory = fData.factoryCalibration;
  for (size_t f = 0; f < factory.calib.imuModelParameters.size(); f++) {
    // samples of this IMU (ordered as during SLAM): matched by label
    const auto& slamLabels = fData.slamInfo.imuLabels;
    size_t m = 0;
    for (size_t k = 0; k < slamLabels.size(); k++) {
      if (f < factory.imuLabels.size() && slamLabels[k] == factory.imuLabels[f]) {
        m = k;
      }
    }
    double halfPeriodSec = 0.0;
    if (s.imuHalfSample && m < fData.allImuMeasurements.size() &&
        fData.allImuMeasurements[m].size() > 100) {
      const auto& meas = fData.allImuMeasurements[m];
      std::vector<int64_t> periods;
      for (size_t i = 1; i < std::min<size_t>(meas.size(), 4000); i++) {
        periods.push_back(meas[i].timestampNs - meas[i - 1].timestampNs);
      }
      std::nth_element(periods.begin(), periods.begin() + periods.size() / 2, periods.end());
      halfPeriodSec = 0.5e-9 * periods[periods.size() / 2];
    }
    auto& p = factory.calib.imuModelParameters[f];
    const double oldGyro = p.dtReferenceGyroSec, oldAccel = p.dtReferenceAccelSec;
    p.dtReferenceGyroSec -= halfPeriodSec;
    p.dtReferenceAccelSec -= halfPeriodSec + 1e-3 * s.accelLaterMs;
    int64_t numOnline = 0;
    for (size_t o = 0; o < fData.onlineCalibration.imuLabels.size(); o++) {
      if (f >= factory.imuLabels.size() ||
          fData.onlineCalibration.imuLabels[o] != factory.imuLabels[f]) {
        continue;
      }
      for (auto& calib : fData.onlineCalibration.calibs) {
        if (o < calib.imuModelParameters.size()) {
          auto& q = calib.imuModelParameters[o];
          if (std::abs(q.dtReferenceGyroSec - oldGyro) < 1e-7 &&
              std::abs(q.dtReferenceAccelSec - oldAccel) < 1e-7) {
            q.dtReferenceGyroSec = p.dtReferenceGyroSec;
            q.dtReferenceAccelSec = p.dtReferenceAccelSec;
            numOnline++;
          }
        }
      }
    }
    std::cout << fmt::format(
                     "IMU {} time offsets: gyro {:.3f} -> {:.3f} ms, accel {:.3f} -> {:.3f} ms "
                     "(half a sample period {:.3f} ms, accelerometer later by {:.3f} ms); "
                     "{} online calibration states followed",
                     f,
                     1e3 * oldGyro,
                     1e3 * p.dtReferenceGyroSec,
                     1e3 * oldAccel,
                     1e3 * p.dtReferenceAccelSec,
                     1e3 * halfPeriodSec,
                     s.accelLaterMs,
                     numOnline)
              << std::endl;
  }
}


// ---------------------------------------------------------------------------------------------
// Loop closure: runs when loop data (--lc-matches / --lc-tracks) is given, and only then. See
// viba/loop_closure/LoopClosure.h and LC_IMPL.md in the main repository. Runs after the open-loop
// optimization of the last pass: LC-KRs and candidates, 5-point verification, pose graph stages 1
// and 2 (variant --lc-variant), the corrections put into the trajectory through the drift-knot
// transform, then the loop-closed bundle adjustment. The pose graph's correspondences are those of
// --lc-matches, or, without it, the pairs between consecutive visits of the loop tracks.
struct LcOptions {
  std::string matches; // match file (empty: derived from the loop tracks, if given)
  std::string mode = "ba"; // ba (or full): pose graph, then loop-closed BA; pg: pose graph only
  int trackPairs = 20; // without --lc-matches: correspondences per pair of visits of a loop track
  std::string variant = "poses"; // poses | knots
  double knotSec = 0.0; // knots variant: interval length; 0: the problem's drift-knot intervals
  loop::LoopClosureSettings s;
  // --lc-mode ba: the loop-closed bundle adjustment after the pose graph
  int baIterations = 50;
  int pcgIterations = 100;
  double pcgResidual = 1e-6; // relative residual of the reduced system
  int gncIterations = 5; // iterations with GNC weights on the loop pairs, then the exact form
  double gncThresholdSq = 9.0; // c^2 on the median squared whitened error of a pair
  std::string tracks; // loop tracks (ba): the loop points, instead of the pairs' matches
  bool pcgAdaptive = true; // Eisenstat-Walker tolerance of the PCG
  double pcgEtaMin = 1e-6;
  double pcgEtaMax = 0.1;
  // initial damping of the loop bundle adjustment (the pass's own one is often 1e-9; the loop
  // terms are new and the knot stage works at 1e-6); <= 0: that of the pass
  double baDamping = 1e-6;
  // with --lc-tracks: run the loop-closed BA also when the pose graph has no correction (no verified
  // pair); the loop points are then triangulated on the uncorrected trajectory
  bool baWithoutPairs = false;
  // sigma [px] of the loop observations in the loop-closed BA (<= 0: --lc-pixel-sigma)
  double baPixelSigma = 0.0;
  // --lc-joint-passes N (build_parity 2026-12-10, default 0): the loop stage only corrects (pose graph, no loop BA),
  // then N more passes with the loop tracks added to the observations as ordinary tracks
  int jointPasses = 0;
  // (1220lc, loop closing with SIFT revisit tracks; all off by default)
  // --lc-visit-gate-px: when the loop points are made from the loop tracks, the rows of each visit that do not agree
  // with the visit's own consensus point within this many pixels are left out (wrong links of the track chains;
  // the loop BA has no triangulation gate of its own). The test is inside a visit, so it does not depend on the loop
  // being closed. 0: off
  double visitGatePx = 0.0;
  // --lc-ba-cutoff: cut-off (whitened) of the loop observations' loss in the exact form, instead of the pass's
  // --tracking-obs-lcut (which the filter-exact line sets to 1e6: no cut-off). 0: off
  double baCutoff = 0.0;
  // --lc-gnc-auto: the GNC weights run until the control parameter mu has come down to 1 (then the exact form),
  // instead of the fixed --lc-gnc-iters iterations after which loops still open are switched off for good
  bool gncAuto = false;
  // --lc-ba-row-weights: the tracks file's sqrt_h column as each loop observation's weight (instead of one sigma)
  bool rowWeights = false;
  // bridge factors (LoopBridge in viba/problem/LoopBundle.h): file, Huber threshold of the GPS term
  // on the norm of its whitened 3-vector
  std::string bridge;
  double bridgeHuber = 2.0;
  // at the start of the loop-closed BA: the marginal covariance of every bridge's raw errors under
  // the open-loop problem (bridgeMarginalCovariances), logged
  bool bridgeCov = true;
  bool hasLoopData() const {
    return !matches.empty() || !tracks.empty();
  }
  bool runsLoopStage() const {
    return hasLoopData() || !bridge.empty();
  }
};
static LcOptions gLc;

static void addLcOptions(CLI::App& app, LcOptions& o) {
  auto& s = o.s;
  auto& d = s.odometry;
  app.add_option(
      "--lc-matches",
      o.matches,
      "Loop closure: runs when loop data (--lc-matches / --lc-tracks) is given. File of "
      "wide-baseline correspondences for the pose graph (t_a_us,cam_a,t_b_us,cam_b,u_a,v_a,u_b,v_b; "
      "tools/viba_lc); without it they are derived from --lc-tracks. Runs after the open-loop "
      "optimization of the last pass");
  app.add_option(
      "--lc-mode",
      o.mode,
      "ba (default; also: full): pose graph stages 1 and 2, corrections into the trajectory, then "
      "the loop-closed bundle adjustment (loop points with all their observations, PCG with the "
      "factor of the banded problem as preconditioner); pg: the pose graph only (diagnostic)")
      ->check(CLI::IsMember({"ba", "full", "pg"}));
  app.add_option("--lc-ba-iters", o.baIterations, "ba: iterations");
  app.add_option("--lc-pcg-iters", o.pcgIterations, "ba: PCG iterations per step");
  app.add_option("--lc-pcg-residual", o.pcgResidual, "ba: relative residual of the PCG");
  app.add_option("--lc-gnc-iters", o.gncIterations, "ba: iterations with GNC weights on the pairs");
  app.add_option("--lc-ba-gnc", o.gncThresholdSq, "ba: GNC threshold c^2");
  app.add_option(
      "--lc-tracks",
      o.tracks,
      "Loop closure: runs when loop data (--lc-matches / --lc-tracks) is given. Loop tracks "
      "(track,visit,t_us,cam,u,v; tools/viba_lc/lc_sift_tracks.py): the loop points of the "
      "loop-closed BA with all their observations, grouped by visit (instead of the matches of the "
      "pairs); without --lc-matches also the pose graph's correspondences (see --lc-track-pairs)");
  app.add_option(
      "--lc-track-pairs",
      o.trackPairs,
      "Without --lc-matches: the pose graph's correspondences from the loop tracks, at most this "
      "many observation pairs per pair of consecutive visits of a track (default: 20)");
  app.add_option("--lc-pcg-adaptive", o.pcgAdaptive, "ba: Eisenstat-Walker PCG tolerance (else --lc-pcg-residual)");
  app.add_option("--lc-pcg-eta-min", o.pcgEtaMin, "ba: floor of the adaptive PCG tolerance");
  app.add_option("--lc-pcg-eta-max", o.pcgEtaMax, "ba: cap of the adaptive PCG tolerance");
  app.add_option("--lc-ba-damping", o.baDamping, "ba: initial damping (<= 0: that of the pass)");
  app.add_flag(
      "--lc-ba-without-pairs",
      o.baWithoutPairs,
      "ba with --lc-tracks: run the loop-closed BA on all loop tracks also when the pose graph has no "
      "verified pair (trajectory uncorrected); default off: the BA is skipped then");
  app.add_option(
      "--lc-joint-passes",
      o.jointPasses,
      "With --lc-tracks: the loop stage corrects the trajectory only (pose graph, as --lc-mode pg; no loop-closed "
      "BA) at the end of the --num-passes passes, then this many further passes run with the loop tracks added to "
      "the observations as ordinary tracks (re-triangulated and gated like the others; sqrtH from an optional "
      "sqrt_h column of the tracks file, else 1 / --lc-ba-pixel-sigma, else 1 / --lc-pixel-sigma). Default 0: off");
  app.add_option(
      "--lc-ba-pixel-sigma",
      o.baPixelSigma,
      "ba: sigma [px] of the loop observations in the loop-closed BA (default <= 0: --lc-pixel-sigma)");
  app.add_option(
      "--lc-visit-gate-px",
      o.visitGatePx,
      "ba with --lc-tracks (1220lc, default 0: off): when the loop points are made, the rows of a visit that do not "
      "agree with the visit's own consensus point (best of the points of ray pairs and of far points) within this "
      "many pixels are left out, and a visit of 2 rows or more without 2 agreeing rows is left out whole: wrong "
      "links of the track chains. A test inside each visit: it does not need the loop to be closed");
  app.add_option(
      "--lc-ba-cutoff",
      o.baCutoff,
      "ba (1220lc, default 0: off): cut-off (whitened units) of the loop observations' loss once the GNC weights "
      "are in their exact form, instead of the pass's --tracking-obs-lcut");
  app.add_flag(
      "--lc-gnc-auto",
      o.gncAuto,
      "ba (1220lc, default off): the GNC weights run until their control parameter mu has come down to 1 (it starts "
      "at 2 max r^2 / c^2 and is divided by 1.4 per iteration), then the exact form; --lc-gnc-iters is not used. "
      "Default: the exact form after --lc-gnc-iters iterations whatever mu is");
  app.add_flag(
      "--lc-ba-row-weights",
      o.rowWeights,
      "ba with --lc-tracks (1220lc, default off): each loop observation weighted by the sqrt_h column (7th) of the "
      "tracks file where it is > 0, instead of 1 / --lc-ba-pixel-sigma");
  app.add_option(
      "--lc-bridge",
      o.bridge,
      "Bridge factors (one per gap of tracking; tools/viba_lc/bridge_to_viba.py): a precomputed relative "
      "condition (barometer dz; GPS x, y, yaw) between the IMU poses at two key rigs far apart, added to "
      "the loop-closed BA as matrix-free terms (never in the factorized matrix). CSV with a header: "
      "t_kb_us,t_kc_us, X_b (tx,ty,tz,qw,qx,qy,qz: IMU body -> device of key rig kb), X_c, qb0 (w,x,y,z), "
      "qc0, has_baro,baro_dz,baro_sd, has_gps,d_x,d_y,dpsi_rel,i_xx,i_xy,i_xpsi,i_yy,i_ypsi,i_psipsi. "
      "Without --lc-matches / --lc-tracks: no pose graph, the loop-closed BA with the bridges only");
  app.add_option(
      "--lc-bridge-huber",
      o.bridgeHuber,
      "Huber threshold of the bridges' GPS term on the norm of its whitened 3-vector (default 2.0)");
  app.add_option(
      "--lc-bridge-cov",
      o.bridgeCov,
      "With --lc-bridge (default true): at the start of the loop-closed BA, before any bridge acts, "
      "log per bridge the marginal covariance J H^-1 J^T of its raw errors (x, y in the yaw frame of b, "
      "yaw, z) under the open-loop problem (H: its Gauss-Newton Hessian at that state, all variables "
      "incl. drift knots; 4 solves with the factorized matrix): sds, correlations, current errors / "
      "sds, Mahalanobis norm of the GPS error under Sigma and under Sigma + the file's covariance");
  app.add_option("--lc-variant", o.variant, "poses: key-rig poses as variables; knots: drift knots only");
  app.add_option("--lc-knot-sec", o.knotSec, "knots variant: knot interval [s] (0: the drift knots' intervals)");
  app.add_option("--lc-lckr-sec", s.lckrSpacingSec, "spacing of the loop-closing key rigs [s]");
  app.add_option("--lc-radius", s.candidateRadiusM, "candidate radius [m]");
  app.add_option("--lc-min-gap", s.candidateMinGapSec, "candidate time gap [s]");
  app.add_option("--lc-partners", s.maxPartners, "verified partners per LC-KR");
  app.add_option("--lc-partner-sep", s.partnerSeparationSec, "time between partners [s]");
  app.add_option("--lc-min-matches", s.minMatches, "correspondences per camera combination");
  app.add_option(
      "--lc-grid-by-support",
      s.gridBySupport,
      "LC-KRs: in each grid slot the key rig with the most correspondences (one camera combination) to an earlier "
      "candidate partner, instead of the one nearest the slot time (default 0)");
  app.add_option("--lc-min-inliers", s.minInliers, "5-point inliers of a verified pair");
  app.add_option("--lc-ransac-thr", s.ransac.thresholdRad, "5-point inlier threshold [rad]");
  app.add_option("--lc-min-parallax-deg", s.minParallaxDeg, "below: no direction constraint");
  app.add_option("--lc-loop-yaw-sigma", s.loopYawSigma, "stage 1 loop edge, yaw [rad]");
  app.add_option("--lc-loop-dir-sigma", s.loopDirSigma, "stage 1 loop edge, direction [rad]");
  app.add_option("--lc-stage2", s.stage2, "run stage 2 (loop points)");
  app.add_option("--lc-pixel-sigma", s.pixelSigma, "stage 2 [px]");
  app.add_option("--lc-huber-px", s.huberPx, "stage 2 [px]");
  app.add_option("--lc-max-points", s.maxPointsPerPair, "stage 2 points per pair");
  app.add_option("--lc-gnc1", s.gnc1.thresholdSq, "stage 1 GNC threshold c^2");
  app.add_option("--lc-gnc2", s.gnc2.thresholdSq, "stage 2 GNC threshold c^2");
  app.add_option("--lc-knot-rate-sigma", s.knotRateSigma, "knots variant: prior [rad/s]");
  app.add_option("--lc-knot-vel-sigma", s.knotVelSigma, "knots variant: prior [m/s]");
  app.add_option("--lc-odo-yaw", d.yawPerSqrtSec, "odometry: yaw [rad/sqrt(s)]");
  app.add_option("--lc-odo-pos-h", d.posHPerSqrtSec, "odometry: horizontal [m/sqrt(s)]");
  app.add_option("--lc-odo-pos-v", d.posVPerSqrtSec, "odometry: vertical [m/sqrt(s)]");
  app.add_option("--lc-odo-pos-dist", d.posPerSqrtMeter, "odometry: [m/sqrt(m)]");
  app.add_option("--lc-odo-yaw-floor", d.yawFloor, "odometry: [rad]");
  app.add_option("--lc-odo-pos-floor", d.posFloor, "odometry: [m]");
  app.add_option("--lc-odo-ref-tracks", d.refNumTracks, "odometry: reference number of tracks");
  app.add_option("--lc-odo-tracks-exp", d.tracksExponent, "odometry: exponent of the track count");
  app.add_option("--lc-odo-ref-track-sec", d.refTrackSec, "odometry: reference track length [s]");
  app.add_option("--lc-odo-track-exp", d.trackLengthExponent, "odometry: exponent of the track length");
  app.add_option("--lc-odo-max-quality", d.maxQuality, "odometry: clamp of each quality ratio");
}

static bool runLoopBundle(
    SingleSessionProblem& problem,
    SingleSessionAdapter& adapter,
    Optimizer& opt,
    const Optimizer::Settings& baseSettings,
    const loop::LoopClosureResult& res,
    const SE3& T_bodyImu_device,
    bool withLoopPoints = true);
static int64_t addLoopBridges(
    SingleSessionProblem& problem,
    const SE3& T_bodyImu_device,
    std::vector<std::tuple<int64_t, int64_t, LoopBridge>>* collect = nullptr);

static bool runLoopClosureStage(
    SingleSessionProblem& problem,
    SingleSessionAdapter& adapter,
    Optimizer& opt,
    const Optimizer::Settings& baseSettings,
    const std::filesystem::path& outputsDir,
    const SE3& T_bodyImu_device) {
  using namespace visual_inertial_ba::loop;
  if (!gLc.hasLoopData()) {
    // bridges only: no pose graph
    if (gLc.mode == "pg") {
      std::cout << "Loop closure: --lc-bridge without loop data and --lc-mode pg: nothing to do" << std::endl;
      return true;
    }
    std::cout << "Loop closure: bridges only (no --lc-matches / --lc-tracks): no pose graph, the "
                 "loop-closed BA with the bridge factors"
              << std::endl;
    return runLoopBundle(problem, adapter, opt, baseSettings, LoopClosureResult{}, T_bodyImu_device, false);
  }
  std::string err;
  std::unique_ptr<CsvMatchSource> src;
  if (!gLc.matches.empty()) {
    src = CsvMatchSource::load(gLc.matches, &err);
  } else {
    std::vector<LoopTrackObs> obs;
    if (loadLoopTracks(gLc.tracks, obs, &err)) {
      src = CsvMatchSource::fromLoopTracks(obs, gLc.trackPairs);
    }
  }
  if (!src) {
    std::cerr << "Loop closure: " << err << std::endl;
    return false;
  }
  const std::string srcName = !gLc.matches.empty()
      ? gLc.matches
      : fmt::format("{} (pairs of consecutive visits, at most {})", gLc.tracks, gLc.trackPairs);
  LoopClosureSettings s = gLc.s;
  if (gLc.variant == "knots") {
    s.variant = PoseGraphVariant::Knots;
  } else if (gLc.variant != "poses") {
    std::cerr << "Loop closure: unknown --lc-variant " << gLc.variant << std::endl;
    return false;
  }
  if (gLc.mode != "pg" && gLc.mode != "ba" && gLc.mode != "full") {
    std::cerr << "Loop closure: --lc-mode " << gLc.mode << " is not implemented" << std::endl;
    return false;
  }
  std::vector<KeyRig> rigs;
  for (const auto& st : problem.yawKnots_trueStates()) {
    rigs.push_back({st.rigIndex, st.timestampUs, st.T_bodyImu_world.inverse()});
  }
  if (rigs.size() < 2) {
    return false;
  }
  const int numCams = adapter.numCameras();
  const CamerasAtRig cameras = [&](int64_t rigIndex) {
    std::vector<CameraAtRig> c;
    for (int k = 0; k < numCams; k++) {
      const auto* model = problem.cameraModel_find(rigIndex, k);
      const auto* extr = problem.T_Cam_BodyImu_find(rigIndex, k);
      c.push_back({model ? &model->var.value : nullptr, extr ? extr->var.value : SE3()});
    }
    return c;
  };
  const auto spans = adapter.trackSpansUs();
  const IntervalStatsFn stats = [&spans](int64_t t0, int64_t t1) {
    IntervalStats st;
    double sum = 0.0;
    for (const auto& [a, b] : spans) {
      if (b >= t0 && a <= t1) {
        st.numTracks += 1.0;
        sum += (b - a) * 1e-6;
      }
    }
    st.meanTrackSec = st.numTracks > 0.0 ? sum / st.numTracks : 0.0;
    return st;
  };
  if (s.variant == PoseGraphVariant::Knots) {
    if (gLc.knotSec > 0.0) {
      s.knotSec = gLc.knotSec;
    } else if (problem.numYawKnots() > 0) {
      for (int64_t k = 0; k <= problem.numYawKnots(); k++) {
        s.knotTimesSec.push_back((problem.yawKnotTimestampUs(k) - rigs.front().timestampUs) * 1e-6);
      }
    }
  }
  // segment breaks: the junction (loop-stage covariance) in place of the odometry edge ka -> kd
  for (int64_t i = 0; i < problem.numSegmentJunctions(); i++) {
    SegmentBreakEdge b;
    b.rigA = problem.segmentJunction_rigA(i);
    b.rigD = problem.segmentJunction_rigD(i);
    b.sqrtInfo = problem.segmentJunction_loopSqrtInfo(i);
    b.e0 = problem.segmentJunction_error(i);
    b.yawA = problem.segmentJunction_yawA(i);
    s.breaks.push_back(b);
  }
  // bridges (--lc-bridge): their GPS term (Huber --lc-bridge-huber on its whitened norm) and
  // barometer term as edges between their key rigs, so that the correction starts from the
  // placement they ask for (the loop-closed BA has them again, matrix-free)
  if (!gLc.bridge.empty()) {
    std::vector<std::tuple<int64_t, int64_t, LoopBridge>> bridges;
    if (addLoopBridges(problem, T_bodyImu_device, &bridges) < 0) {
      return false;
    }
    for (auto& [rb, rc, b] : bridges) {
      auto shared = std::make_shared<LoopBridge>(b);
      if (b.hasGps) {
        const Eigen::LLT<Mat33> llt(0.5 * (b.info + b.info.transpose()));
        if (llt.info() != Eigen::Success) {
          std::cerr << "Bridges: " << b.label << ": GPS information matrix not positive definite" << std::endl;
          return false;
        }
        const Mat33 A = Mat33(llt.matrixL()).transpose();
        PoseFunctionEdge e;
        e.rigA = rb;
        e.rigB = rc;
        e.dim = 3;
        e.huber = gLc.bridgeHuber;
        e.label = "bridge " + b.label + " GPS";
        e.residual = [shared, A](const SE3& Ta, const SE3& Tb) -> VecX {
          const Vec4 r = loopBridgeRawError(*shared, Ta.inverse(), Tb.inverse());
          return A * r.head<3>();
        };
        s.functionEdges.push_back(std::move(e));
      }
      if (b.hasBaro) {
        PoseFunctionEdge e;
        e.rigA = rb;
        e.rigB = rc;
        e.dim = 1;
        e.label = "bridge " + b.label + " barometer";
        const double sd = b.baroSd;
        e.residual = [shared, sd](const SE3& Ta, const SE3& Tb) -> VecX {
          const Vec4 r = loopBridgeRawError(*shared, Ta.inverse(), Tb.inverse());
          return VecX::Constant(1, r[3] / sd);
        };
        s.functionEdges.push_back(std::move(e));
      }
    }
  }
  std::cout << fmt::format(
                   "Loop closure: {} key rigs, {} correspondences in {}, variant {}",
                   rigs.size(),
                   src->numCorrespondences(),
                   srcName,
                   gLc.variant)
            << std::endl;
  const LoopClosureResult res = runLoopClosure(rigs, cameras, *src, stats, s, &std::cout);
  if (!res.ok) {
    std::cerr << "Loop closure failed: " << res.message << std::endl;
    return false;
  }
  if (!outputsDir.empty()) {
    std::filesystem::create_directories(outputsDir);
    std::ofstream pairs(outputsDir / "lc_pairs.csv");
    pairs << "rig_a,t_a_us,cam_a,rig_b,t_b_us,cam_b,inliers,parallax_deg,direction,weight1,weight2\n";
    for (size_t k = 0; k < res.pairs.size(); k++) {
      const auto& p = res.pairs[k];
      pairs << fmt::format(
          "{},{},{},{},{},{},{},{:.3f},{},{},{}\n",
          res.nodes[p.nodeA].rigIndex,
          res.nodes[p.nodeA].timestampUs,
          p.camA,
          res.nodes[p.nodeB].rigIndex,
          res.nodes[p.nodeB].timestampUs,
          p.camB,
          p.fA.size(),
          p.medianParallaxRad * 180.0 / M_PI,
          p.directionValid ? 1 : 0,
          res.weights1[k],
          k < res.weights2.size() ? res.weights2[k] : -1.0);
    }
    std::ofstream nodes(outputsDir / "lc_nodes.csv");
    nodes << "rig,t_us,yaw1_rad,x1,y1,z1,yaw2_rad,x2,y2,z2\n";
    for (size_t n = 0; n < res.nodes.size(); n++) {
      const Vec4 a = res.stage1[n], b = res.stage2.empty() ? a : res.stage2[n];
      nodes << fmt::format(
          "{},{},{:.9f},{:.6f},{:.6f},{:.6f},{:.9f},{:.6f},{:.6f},{:.6f}\n",
          res.nodes[n].rigIndex,
          res.nodes[n].timestampUs,
          a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
    }
  }
  if (res.correction.knots.empty()) {
    std::cout << "Loop closure: " << res.message << "; trajectory unchanged" << std::endl;
    if (gLc.baWithoutPairs && gLc.mode != "pg" && !gLc.tracks.empty()) {
      std::cout << "Loop closure: loop-closed BA on all loop tracks without a pose-graph correction "
                   "(--lc-ba-without-pairs)"
                << std::endl;
      return runLoopBundle(problem, adapter, opt, baseSettings, res, T_bodyImu_device);
    }
    if (!gLc.bridge.empty() && gLc.mode != "pg") {
      std::cout << "Loop closure: loop-closed BA with the bridge factors only (no pose-graph correction)"
                << std::endl;
      return runLoopBundle(problem, adapter, opt, baseSettings, res, T_bodyImu_device, false);
    }
    return true;
  }
  std::vector<SE3> T_world_body;
  std::vector<double> psi;
  correctedStates(res.correction, rigs, T_world_body, psi);
  // (control points, in world coordinates, follow the rig of their middle observation as hosted
  // points do: their observations stay consistent with the corrected trajectory)
  const auto controlPointsInRigs = adapter.controlPointsInAnchorRigs();
  double maxMove = 0.0, maxYaw = 0.0;
  for (size_t i = 0; i < rigs.size(); i++) {
    auto& rig = problem.inertialPose(rigs[i].rigIndex);
    maxMove = std::max(
        maxMove, (T_world_body[i].translation() - rigs[i].T_world_body.translation()).norm());
    maxYaw = std::max(maxYaw, std::abs(psi[i]));
    rig.T_bodyImu_world.value = T_world_body[i].inverse();
    rig.vel_world.value = SO3::rotZ(psi[i]) * rig.vel_world.value;
  }
  adapter.controlPointsFromAnchorRigs(controlPointsInRigs);
  // (the drift knots are 0 here: their frozen copy follows the corrected trajectory)
  problem.yawKnots_refreeze();
  adapter.updateRollingShutterData();
  std::cout << fmt::format(
                   "Loop closure: corrections put into the trajectory, largest move {:.3f} m, "
                   "largest yaw {:.4f} deg",
                   maxMove,
                   maxYaw * 180.0 / M_PI)
            << std::endl;
  if (gLc.mode != "pg") {
    return runLoopBundle(problem, adapter, opt, baseSettings, res, T_bodyImu_device);
  }
  return true;
}

// Bridge factors (--lc-bridge): the file's rows as LoopBridge, on the key rigs of the problem (time
// within 2 ms); X given body -> device, made body -> rig variable frame (T_bodyImu_device X). Returns
// the number of bridges, -1 on error.
// collect: the bridges (rig of t_b, rig of t_c, bridge) go there instead of into the problem (the pose
// graph's copy), silently
static int64_t addLoopBridges(
    SingleSessionProblem& problem,
    const SE3& T_bodyImu_device,
    std::vector<std::tuple<int64_t, int64_t, LoopBridge>>* collect) {
  std::ifstream in(gLc.bridge);
  if (!in) {
    std::cerr << "Bridges: cannot open " << gLc.bridge << std::endl;
    return -1;
  }
  std::vector<int64_t> rigTimes, rigOf;
  for (const int64_t r : problem.sortedRigIndices()) {
    rigTimes.push_back(problem.inertialPose(r).timestampUs);
    rigOf.push_back(r);
  }
  auto rigAt = [&](int64_t t) -> int64_t {
    const auto it = std::lower_bound(rigTimes.begin(), rigTimes.end(), t);
    int64_t best = -1, bestDt = 2001;
    for (auto c : {it, it == rigTimes.begin() ? rigTimes.end() : std::prev(it)}) {
      if (c != rigTimes.end() && std::llabs(*c - t) < bestDt) {
        bestDt = std::llabs(*c - t);
        best = rigOf[c - rigTimes.begin()];
      }
    }
    return best;
  };
  if (!collect) {
    problem.loopBridgeStore()->loss().setSize(gLc.bridgeHuber);
  }
  std::string line;
  int lineNo = 0;
  int64_t n = 0;
  while (std::getline(in, line)) {
    lineNo++;
    if (line.empty() || line[0] == '#' || line.find("t_kb_us") != std::string::npos) {
      continue;
    }
    std::vector<double> v;
    std::vector<int64_t> ts;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ',')) {
      if (ts.size() < 2) {
        ts.push_back(std::stoll(cell));
      } else {
        v.push_back(std::stod(cell));
      }
    }
    // X_b 7, X_c 7, qb0 4, qc0 4, baro 3, gps 10
    if (ts.size() != 2 || v.size() != 35) {
      std::cerr << fmt::format("Bridges: {} line {}: {} columns, expected 37", gLc.bridge, lineNo, ts.size() + v.size())
                << std::endl;
      return -1;
    }
    auto pose = [&](int o) {
      return SE3(SO3(Eigen::Quaterniond(v[o + 3], v[o + 4], v[o + 5], v[o + 6]).normalized()),
                 Vec3(v[o], v[o + 1], v[o + 2]));
    };
    auto rot = [&](int o) { return SO3(Eigen::Quaterniond(v[o], v[o + 1], v[o + 2], v[o + 3]).normalized()); };
    const int64_t rb = rigAt(ts[0]), rc = rigAt(ts[1]);
    if (rb < 0 || rc < 0 || rb == rc) {
      std::cerr << fmt::format(
                       "Bridges: {} line {}: key rigs at {} / {} us not found (or the same)", gLc.bridge, lineNo, ts[0], ts[1])
                << std::endl;
      return -1;
    }
    LoopBridge b;
    b.X_b = T_bodyImu_device * pose(0);
    b.X_c = T_bodyImu_device * pose(7);
    b.R_b0 = rot(14);
    b.R_c0 = rot(18);
    b.hasBaro = v[22] != 0.0;
    b.baroDz = v[23];
    b.baroSd = v[24];
    b.hasGps = v[25] != 0.0;
    b.d = Vec2(v[26], v[27]);
    b.dpsiRel = v[28];
    b.info << v[29], v[30], v[31], v[30], v[32], v[33], v[31], v[33], v[34];
    b.label = fmt::format("gap {} ({:.1f} s .. {:.1f} s)", n, ts[0] * 1e-6, ts[1] * 1e-6);
    if (!b.hasBaro && !b.hasGps) {
      std::cout << fmt::format("Bridges: {}: no term, left out", b.label) << std::endl;
      continue;
    }
    if (collect) {
      collect->emplace_back(rb, rc, std::move(b));
    } else {
      problem.addLoopBridge(rb, rc, std::move(b));
    }
    n++;
  }
  if (!collect) {
    std::cout << fmt::format("Bridges: {} from {}, GPS-term Huber threshold {}", n, gLc.bridge, gLc.bridgeHuber)
              << std::endl;
  }
  return n;
}

// per bridge: e_gps (x m, y m, yaw deg), its whitened norm, e_z (m), the factor's cost
static void logLoopBridges(SingleSessionProblem& problem, const char* when) {
  auto* store = problem.loopBridgeStore();
  for (int64_t i = 0; i < store->numCosts(); i++) {
    const auto& b = store->bridges()[i];
    const auto st = store->state(i);
    std::cout << fmt::format(
                     "Bridge {} [{}]: e_gps {} | e_z {} | cost {:.4f} | a_b {:.4f} deg, a_c {:.4f} deg",
                     b.label,
                     when,
                     b.hasGps ? fmt::format(
                                    "x {:+.4f} m, y {:+.4f} m, yaw {:+.4f} deg, whitened norm {:.4f}",
                                    st.eXY.x(),
                                    st.eXY.y(),
                                    st.ePsi * 180.0 / M_PI,
                                    st.gpsNorm)
                              : std::string("-"),
                     b.hasBaro ? fmt::format("{:+.4f} m", st.eZ) : std::string("-"),
                     st.cost,
                     st.aB * 180.0 / M_PI,
                     st.aC * 180.0 / M_PI)
              << std::endl;
  }
}

// --segment-breaks: per junction the raw error (x, y, z [m], heading [deg]) on the true states and the
// relative pose of its two key rigs (horizontal distance, height difference, heading change)
static void logSegmentJunctions(const SingleSessionProblem& problem, const char* when) {
  std::unordered_map<int64_t, SE3> T;
  for (const auto& s : problem.yawKnots_trueStates()) {
    T[s.rigIndex] = s.T_bodyImu_world.inverse();
  }
  for (int64_t i = 0; i < problem.numSegmentJunctions(); i++) {
    const Vec4 e = problem.segmentJunction_error(i);
    const int64_t a = problem.segmentJunction_rigA(i), d = problem.segmentJunction_rigD(i);
    const Vec3 dp = T.at(d).translation() - T.at(a).translation();
    std::cout << fmt::format(
                     "Segment junction {} (rigs {} -> {}, {:.1f} s) [{}]: error x {:+.5f} m, y {:+.5f} m, z {:+.5f} m, "
                     "heading {:+.5f} deg; rigs {:.3f} m apart horizontally, dz {:+.3f} m",
                     i,
                     a,
                     d,
                     (problem.inertialPose(d).timestampUs - problem.inertialPose(a).timestampUs) * 1e-6,
                     when,
                     e[0],
                     e[1],
                     e[2],
                     e[3] * 180.0 / M_PI,
                     dp.head<2>().norm(),
                     dp.z())
              << std::endl;
  }
}

// --lc-bridge-cov: per bridge the marginal covariance Sigma = J H^-1 J^T of its raw errors (x, y [m]
// in the yaw frame of b, yaw [rad], z [m]) under the problem as it is (the bridges are matrix-free:
// not in H), at the current values. Logged: sds (m, m, deg, m), correlations, errors / sds,
// Mahalanobis norm of the GPS error (x, y, yaw) under Sigma_3 and under Sigma_3 + S (S = the
// inverse of the file's information), and the barometer analogue e_z / sqrt(Sigma_zz + sd^2).
static void logBridgeCovariances(SingleSessionProblem& problem, Optimizer& opt, const Optimizer::Settings& settings) {
  auto* store = problem.loopBridgeStore();
  sensitivity::Options so;
  so.hessian = sensitivity::HessianKind::GaussNewton;
  so.damping = 1e-14; // (the tries below)
  so.maxRefinements = 10;
  so.refineTolerance = 1e-10;
  so.numThreads = settings.numThreads;
  so.eliminationOrder = settings.eliminationOrder;
  // gauge anchor (as SensitivityRun): the bridge errors are invariant under the gauge (a shift, and
  // a turn about world z when the heading is free), so their covariance does not depend on it; the
  // anchor only makes the factorized matrix regular and lets the refinement converge (without it
  // the damping's solution has large gauge components the undamped H cannot refine)
  int64_t anchorRig = -1;
  if (gBridgeCovGauge != "none") {
    for (const int64_t r : problem.sortedRigIndices()) {
      if (!problem.inertialPose(r).T_bodyImu_world.isSetToConstant()) {
        anchorRig = r;
        break;
      }
    }
    if (anchorRig >= 0) {
      const auto& var = problem.inertialPose(anchorRig).T_bodyImu_world;
      sensitivity::Options::Anchor an;
      an.var = &var;
      an.A = Eigen::MatrixXd::Zero(gBridgeCovGauge == "posyaw" ? 4 : 3, 6);
      an.A.block<3, 3>(0, 0).setIdentity();
      if (gBridgeCovGauge == "posyaw") {
        an.A.block<1, 3>(3, 3) = (var.value.so3().matrix() * Vec3::UnitZ()).transpose();
      }
      so.anchors.push_back(an);
    }
  }
  if (std::getenv("VIBA_BRIDGE_COV_DIAG") != nullptr) {
    // diagnostic: the report under other dampings and without the anchor, and where the
    // refinement residual's share of the covariance error sits (by variable kind)
    const auto rigs = problem.sortedRigIndices();
    for (const double damp : {1e-14, 1e-12, 1e-10, 1e-8}) {
      for (const bool anch : {true, false}) {
        sensitivity::Options sv = so;
        sv.damping = damp;
        if (!anch) {
          sv.anchors.clear();
        }
        std::string rep;
        std::string where;
        auto d = [&](const std::function<int64_t(int64_t)>& startOf,
                     const std::vector<Eigen::VectorXd>& rhs,
                     const std::vector<Eigen::VectorXd>& x,
                     const std::vector<Eigen::VectorXd>& res) {
          if (rhs.size() < 4) {
            return;
          }
          // worst (r, s) of bridge 0 by |x_r . res_s| / (sd_r sd_s)
          double worst = -1.0;
          int wr = 0, ws = 0;
          for (int r = 0; r < 4; r++) {
            for (int s = 0; s < 4; s++) {
              const double v = std::abs(x[r].dot(res[s])) /
                  std::sqrt(std::abs(rhs[r].dot(x[r]) * rhs[s].dot(x[s])));
              if (v > worst) {
                worst = v;
                wr = r;
                ws = s;
              }
            }
          }
          Eigen::VectorXd c = x[wr].cwiseProduct(res[ws]);
          const double total = c.sum();
          double pose = 0, vel = 0, om = 0;
          std::vector<std::pair<double, std::string>> top;
          Eigen::VectorXd rest = c;
          for (const int64_t r : rigs) {
            const auto& ip = problem.inertialPose(r);
            auto take = [&](const small_thing::VarBase& v, int dim, double& acc, const char* what) {
              const int64_t s0 = startOf(v.index);
              if (s0 < 0) {
                return;
              }
              const double q = c.segment(s0, dim).sum();
              acc += q;
              rest.segment(s0, dim).setZero();
              top.emplace_back(std::abs(q), fmt::format("{} {} {:+.3e}", what, r, q));
            };
            take(ip.T_bodyImu_world, 6, pose, "pose");
            take(ip.vel_world, 3, vel, "vel");
            take(ip.omega, 3, om, "omega");
          }
          std::sort(top.rbegin(), top.rend());
          int64_t iMax = 0;
          rest.cwiseAbs().maxCoeff(&iMax);
          where = fmt::format(
              "worst (r {}, s {}) {:.2e}: x_r . res_s = {:+.3e}: rig poses {:+.3e}, velocities {:+.3e}, "
              "omegas {:+.3e}, other variables {:+.3e} (largest entry {:+.3e} at solver index {}); "
              "|res_s| {:.3e}, |x_r| {:.3e}; top:",
              wr, ws, worst, total, pose, vel, om, rest.sum(), rest[iMax], iMax, res[ws].norm(), x[wr].norm());
          for (size_t k = 0; k < std::min<size_t>(6, top.size()); k++) {
            where += " | " + top[k].second;
          }
        };
        const auto cv = bridgeMarginalCovariances(opt, *store, sv, &rep, d);
        for (size_t i = 0; i < cv.size(); i++) {
          const Vec4 sd = cv[i].cov.diagonal().cwiseMax(0.0).cwiseSqrt();
          std::cout << fmt::format(
                           "Bridge covariance diag (damping {:g}, anchor {}): {} sd {:.4f} {:.4f} {:.5f} deg "
                           "{:.4f} | refinement residual {:.1e}, estimated error {:.1e}, asymmetry {:.1e} | {}",
                           damp, anch ? gBridgeCovGauge : std::string("none"), store->bridges()[i].label,
                           sd[0], sd[1], sd[2] * 180.0 / M_PI, sd[3], cv[i].refineResidual, cv[i].covError,
                           cv[i].asymmetry, rep)
                    << std::endl;
        }
        std::cout << "Bridge covariance diag: " << where << std::endl;
      }
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  // the damping is relative to each diagonal entry (diag *= 1 + d): on the stiff blocks (rig poses
  // under the IMU's random walks) 1e-12 already outweighs a weak junction's precision, and the
  // refinement (which stops when a step no longer halves the residual) cannot recover it (R_01_easy
  // with a 20 m / 5 deg junction: 1e-12 gave sds 15 m and an estimated error of 0.45, 1e-14 gave
  // 20.1 m and 7e-6). Tried in turn until the estimated error of the covariance is below 1e-4; else
  // the try with the smallest one is kept.
  std::vector<BridgeMarginal> cov;
  std::string report, tries;
  double bestErr = std::numeric_limits<double>::infinity();
  for (const double damp : {1e-14, 1e-16, 1e-12, 1e-10}) {
    so.damping = damp;
    std::string rep;
    auto cv = bridgeMarginalCovariances(opt, *store, so, &rep);
    double err = 0.0;
    for (const auto& m : cv) {
      err = std::max(err, m.ok ? m.covError : std::numeric_limits<double>::infinity());
    }
    tries += fmt::format("{}{:g}: {:.1e}", tries.empty() ? "" : ", ", damp, err);
    if (err < bestErr) {
      bestErr = err;
      cov = std::move(cv);
      report = rep;
    }
    if (bestErr <= 1e-4) {
      break;
    }
  }
  std::cout << fmt::format(
                   "Bridge covariance (open-loop problem, Gauss-Newton H at the start of the loop-closed BA): {}; "
                   "gauge anchor {}{}; estimated error of the covariance by damping (kept: the smallest): {}; {:.1f} s",
                   report,
                   gBridgeCovGauge,
                   anchorRig >= 0 ? fmt::format(" at key rig {}", anchorRig) : std::string(),
                   tries,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count())
            << std::endl;
  const double deg = 180.0 / M_PI;
  for (size_t i = 0; i < cov.size(); i++) {
    const auto& b = store->bridges()[i];
    const auto& m = cov[i];
    if (!m.ok) {
      std::cout << fmt::format("Bridge covariance {}: failed", b.label) << std::endl;
      continue;
    }
    const Vec4 sd = m.cov.diagonal().cwiseMax(0.0).cwiseSqrt();
    Mat<4, 4> corr;
    for (int r = 0; r < 4; r++) {
      for (int s = 0; s < 4; s++) {
        corr(r, s) = sd[r] > 0.0 && sd[s] > 0.0 ? m.cov(r, s) / (sd[r] * sd[s]) : 0.0;
      }
    }
    const Vec4 z = m.e.cwiseQuotient(sd.cwiseMax(1e-300));
    std::string maha = "-";
    if (b.hasGps) {
      const Vec3 e3 = m.e.head<3>();
      const Mat33 C3 = m.cov.topLeftCorner<3, 3>();
      const Mat33 S = b.info.inverse();
      const double d1 = std::sqrt(std::max(e3.dot(C3.ldlt().solve(e3)), 0.0));
      const double d2 = std::sqrt(std::max(e3.dot((C3 + S).ldlt().solve(e3)), 0.0));
      maha = fmt::format("{:.3f} under Sigma, {:.3f} under Sigma + S (file: sd x {:.3f} m, y {:.3f} m, yaw {:.4f} deg)",
                         d1, d2, std::sqrt(S(0, 0)), std::sqrt(S(1, 1)), std::sqrt(S(2, 2)) * deg);
    }
    const std::string baro = b.hasBaro
        ? fmt::format("{:.3f}", m.e[3] / std::sqrt(m.cov(3, 3) + b.baroSd * b.baroSd))
        : std::string("-");
    std::cout << fmt::format(
                     "Bridge covariance {}: sd x {:.4f} m, y {:.4f} m, yaw {:.5f} deg, z {:.4f} m | "
                     "errors x {:+.4f} m, y {:+.4f} m, yaw {:+.5f} deg, z {:+.4f} m | errors / sd {:+.2f} "
                     "{:+.2f} {:+.2f} {:+.2f} | GPS Mahalanobis {} | baro e_z / sqrt(Szz + sd^2) {} | "
                     "refinement residual {:.1e}, estimated error of the covariance / (sd sd) {:.1e}, asymmetry {:.1e}",
                     b.label,
                     sd[0], sd[1], sd[2] * deg, sd[3],
                     m.e[0], m.e[1], m.e[2] * deg, m.e[3],
                     z[0], z[1], z[2], z[3],
                     maha,
                     baro,
                     m.refineResidual,
                     m.covError,
                     m.asymmetry)
              << std::endl;
    std::cout << fmt::format(
                     "Bridge covariance {}: correlations (x, y, yaw, z): [{:+.3f} {:+.3f} {:+.3f} | "
                     "{:+.3f} {:+.3f} | {:+.3f}] (xy xyaw xz | yyaw yz | yawz)",
                     b.label,
                     corr(0, 1), corr(0, 2), corr(0, 3), corr(1, 2), corr(1, 3), corr(2, 3))
              << std::endl;
  }
}

// Loop points from loop tracks (--lc-tracks): observations kept on key rigs (within 2 ms), visits
// with at least one of them, tracks with 2 visits at least; host = the rig of the first observation;
// triangulated from all rays on the current (corrected) trajectory, or far along the host ray if
// that fails; GNC group = the pair of 20 s bins of the first and the last visit. Returns the number of
// points (-1: file error).
static int64_t addLoopTrackPoints(
    SingleSessionProblem& problem,
    SingleSessionAdapter& adapter,
    const Mat22& sqrtH) {
  using namespace visual_inertial_ba::loop;
  std::vector<LoopTrackObs> all;
  std::string err;
  if (!loadLoopTracks(gLc.tracks, all, &err)) {
    std::cerr << "Loop tracks: " << err << std::endl;
    return -1;
  }
  std::vector<int64_t> rigTimes, rigOf;
  for (const int64_t r : problem.sortedRigIndices()) {
    rigTimes.push_back(problem.inertialPose(r).timestampUs);
    rigOf.push_back(r);
  }
  auto rigAt = [&](int64_t t) -> int64_t {
    const auto it = std::lower_bound(rigTimes.begin(), rigTimes.end(), t);
    int64_t best = -1, bestDt = 2001;
    for (auto c : {it, it == rigTimes.begin() ? rigTimes.end() : std::prev(it)}) {
      if (c != rigTimes.end() && std::llabs(*c - t) < bestDt) {
        bestDt = std::llabs(*c - t);
        best = rigOf[c - rigTimes.begin()];
      }
    }
    return best;
  };
  struct Ob {
    int64_t rig;
    int cam, visit;
    int64_t t;
    Vec2 px;
    Vec3 ray, centre; // world ray of the observation, camera centre
    double sqrtH = 0.0; // (1220lc) the row's own weight (0: none)
  };
  std::map<int64_t, std::vector<Ob>> tracks;
  int64_t numKeptObs = 0;
  for (const auto& o : all) {
    const int64_t rig = rigAt(o.tUs);
    if (rig < 0 || o.cam < 0 || o.cam >= adapter.numCameras()) {
      continue;
    }
    const auto* cam = problem.cameraModel_find(rig, o.cam);
    const auto* extr = problem.T_Cam_BodyImu_find(rig, o.cam);
    Vec3 f;
    if (cam == nullptr || extr == nullptr || !bearingFromPixel(cam->var.value, o.px, f)) {
      continue;
    }
    const SE3 T_world_cam = problem.inertialPose(rig).T_bodyImu_world.value.inverse() *
        extr->var.value.inverse();
    tracks[o.track].push_back(
        {rig, o.cam, o.visit, o.tUs, o.px, T_world_cam.so3() * f, T_world_cam.translation(), o.sqrtH});
    numKeptObs++;
  }
  // (1220lc) --lc-visit-gate-px: pixel residual of an observation against a world point (-1: does not project)
  const auto pixelResidual = [&](const Ob& o, const Vec3& X) -> double {
    const SE3 T_cam_world =
        problem.T_Cam_BodyImu(o.rig, o.cam).var.value * problem.inertialPose(o.rig).T_bodyImu_world.value;
    const Vec3 Xc = T_cam_world * X;
    Vec2 px;
    if (!(Xc.z() > 0.05 * Xc.norm()) || !problem.cameraModel(o.rig, o.cam).var.value.project(Xc.normalized(), px)) {
      return -1.0;
    }
    return (px - o.px).norm();
  };
  int64_t gateRows = 0, gateRowsOut = 0, gateVisits = 0, gateVisitsOut = 0, gateTracksOut = 0;
  std::map<std::pair<int64_t, int64_t>, int> groupOf;
  int64_t numPoints = 0, numObs = 0, numVisits = 0, numVisitsTwoRigs = 0, numFar = 0, numDropped = 0;
  for (auto& [id, obs] : tracks) {
    std::sort(obs.begin(), obs.end(), [](const Ob& a, const Ob& b) { return a.t < b.t; });
    if (gLc.visitGatePx > 0.0) {
      // (1220lc) per visit: the rows that agree with the visit's consensus point. Candidates: the midpoint of the
      // rays of row i and of the row half the visit away, and a far point (10 km) along the ray of row i; at most
      // about 40 rows of a visit give candidates. A visit of 1 row cannot be tested and is kept.
      std::map<int, std::vector<size_t>> byVisit;
      for (size_t i = 0; i < obs.size(); i++) {
        byVisit[obs[i].visit].push_back(i);
      }
      std::vector<Ob> keptRows;
      size_t visitsLeft = 0;
      for (const auto& [visit, idx] : byVisit) {
        const size_t n = idx.size();
        gateRows += n;
        gateVisits++;
        if (n < 2) {
          keptRows.push_back(obs[idx[0]]);
          visitsLeft++;
          continue;
        }
        std::vector<Vec3> cand;
        const size_t stride = std::max<size_t>(1, n / 40);
        for (size_t a = 0; a < n; a += stride) {
          const Ob& A = obs[idx[a]];
          cand.push_back(A.centre + 1e4 * A.ray);
          const Ob& B = obs[idx[(a + std::max<size_t>(1, n / 2)) % n]];
          const Vec3 d = B.centre - A.centre;
          const double ab = -A.ray.dot(B.ray), det = 1.0 - ab * ab;
          if (det > 1e-8) {
            const double x = (d.dot(A.ray) - ab * (-d.dot(B.ray))) / det;
            const double y = (-d.dot(B.ray) - ab * d.dot(A.ray)) / det;
            if (x > 0.3 && y > 0.3) {
              cand.push_back(0.5 * (A.centre + x * A.ray + B.centre + y * B.ray));
            }
          }
        }
        size_t bestCount = 0;
        double bestSum = 0.0;
        std::vector<size_t> best;
        for (const Vec3& X : cand) {
          std::vector<size_t> in;
          double sum = 0.0;
          for (const size_t i : idx) {
            const double r = pixelResidual(obs[i], X);
            if (r >= 0.0 && r < gLc.visitGatePx) {
              in.push_back(i);
              sum += r;
            }
          }
          if (in.size() > bestCount || (in.size() == bestCount && !in.empty() && sum < bestSum)) {
            bestCount = in.size();
            bestSum = sum;
            best = in;
          }
        }
        if (bestCount < 2) {
          gateRowsOut += n;
          gateVisitsOut++;
          continue;
        }
        gateRowsOut += n - bestCount;
        for (const size_t i : best) {
          keptRows.push_back(obs[i]);
        }
        visitsLeft++;
      }
      if (visitsLeft < 2) {
        gateTracksOut += byVisit.size() >= 2;
        continue;
      }
      obs.swap(keptRows);
      std::sort(obs.begin(), obs.end(), [](const Ob& a, const Ob& b) { return a.t < b.t; });
    }
    std::map<int, std::set<int64_t>> visitRigs;
    for (const auto& o : obs) {
      visitRigs[o.visit].insert(o.rig);
    }
    if (visitRigs.size() < 2) {
      continue;
    }
    // triangulation: least squares of the distances to all rays
    Mat33 A = Mat33::Zero();
    Vec3 b = Vec3::Zero();
    for (const auto& o : obs) {
      const Mat33 P = Mat33::Identity() - o.ray * o.ray.transpose();
      A += P;
      b += P * o.centre;
    }
    const Ob& h = obs.front();
    Vec3 X = h.centre + 1000.0 * h.ray;
    const Eigen::SelfAdjointEigenSolver<Mat33> es(A);
    if (es.eigenvalues().minCoeff() > 1e-6 * es.eigenvalues().maxCoeff()) {
      const Vec3 Y = A.ldlt().solve(b);
      if ((Y - h.centre).dot(h.ray) > 0.3) {
        X = Y;
      } else {
        numFar++;
      }
    } else {
      numFar++;
    }
    // observations that do not project at the start are left out (a store with more than 3 % of
    // failing factors makes the optimizer refuse every step); the track needs 2 visits after that
    std::vector<Ob> kept;
    std::map<int, std::set<int64_t>> keptVisits;
    for (const auto& o : obs) {
      const SE3 T_cam_world = problem.T_Cam_BodyImu(o.rig, o.cam).var.value *
          problem.inertialPose(o.rig).T_bodyImu_world.value;
      const Vec3 Xc = T_cam_world * X;
      Vec2 px;
      if (Xc.z() > 0.05 * Xc.norm() &&
          problem.cameraModel(o.rig, o.cam).var.value.project(Xc.normalized(), px)) {
        kept.push_back(o);
        keptVisits[o.visit].insert(o.rig);
      }
    }
    numDropped += obs.size() - kept.size();
    if (keptVisits.size() < 2 || kept.front().rig != h.rig) {
      continue;
    }
    obs.swap(kept);
    visitRigs.swap(keptVisits);
    const int64_t lp = problem.loopPoint_addNew(X, h.rig, true);
    const int64_t bin0 = obs.front().t / 20000000, bin1 = obs.back().t / 20000000;
    const auto key = std::make_pair(bin0, bin1);
    if (groupOf.count(key) == 0) {
      const int next = int(groupOf.size());
      groupOf[key] = next;
    }
    for (const auto& o : obs) {
      const Mat22 rowSqrtH = (gLc.rowWeights && o.sqrtH > 0.0) ? Mat22(Mat22::Identity() * o.sqrtH) : sqrtH; // (1220lc)
      problem.addLoopObservation(o.rig, o.cam, lp, o.px, rowSqrtH, o.visit, groupOf[key]);
      numObs++;
    }
    numPoints++;
    numVisits += visitRigs.size();
    for (const auto& [_, rigs] : visitRigs) {
      numVisitsTwoRigs += rigs.size() >= 2;
    }
  }
  std::cout << fmt::format(
                   "Loop tracks: {} observations in the file, {} on key rigs; {} loop points with "
                   "{} observations, {} visits ({} seen from 2 rigs or more), {} GNC groups, {} "
                   "points started far (no triangulation), {} observations left out (not projecting)",
                   all.size(),
                   numKeptObs,
                   numPoints,
                   numObs,
                   numVisits,
                   numVisitsTwoRigs,
                   groupOf.size(),
                   numFar,
                   numDropped)
            << std::endl;
  if (gLc.visitGatePx > 0.0) {
    std::cout << fmt::format(
                     "Loop tracks: visit gate {} px (--lc-visit-gate-px): {} of {} rows left out, {} of {} visits "
                     "left out whole (2 rows or more, no 2 agreeing), {} tracks left with fewer than 2 visits",
                     gLc.visitGatePx,
                     gateRowsOut,
                     gateRows,
                     gateVisitsOut,
                     gateVisits,
                     gateTracksOut)
              << std::endl;
  }
  if (gLc.rowWeights) {
    std::cout << "Loop tracks: observations weighted by the file's sqrt_h column (--lc-ba-row-weights)" << std::endl;
  }
  return numPoints;
}

// The loop-closed bundle adjustment: the inlier matches of the accepted pairs become loop points
// (one variable each, in inverse depth in the earlier rig) with an observation in each visit; their
// observations are kept out of the factorized matrix (LoopBundle.h); PCG with the factor of the
// banded problem as preconditioner; drift knots active; GNC weights on the pairs for the first
// iterations, then the exact form (weight 1 or 0).
static bool runLoopBundle(
    SingleSessionProblem& problem,
    SingleSessionAdapter& adapter,
    Optimizer& opt,
    const Optimizer::Settings& baseSettings,
    const loop::LoopClosureResult& res,
    const SE3& T_bodyImu_device,
    bool withLoopPoints) {
  using namespace visual_inertial_ba::loop;
  const Mat22 sqrtH = Mat22::Identity() / (gLc.baPixelSigma > 0.0 ? gLc.baPixelSigma : gLc.s.pixelSigma);
  // segment breaks: the junctions from the stiff open-loop prior to the file's covariance (the
  // bridges then decide the placement of the segments)
  if (problem.numSegmentJunctions() > 0) {
    logSegmentJunctions(problem, "before the loop stage");
    problem.segmentJunctions_useLoopPrior(true);
    std::cout << fmt::format(
                     "Segment breaks: {} junction(s) switched to the loop-stage prior (the file's covariance)",
                     problem.numSegmentJunctions())
              << std::endl;
  }
  // the bridges first: their covariance report is on the problem without loop points
  int64_t numBridges = 0;
  if (!gLc.bridge.empty()) {
    numBridges = addLoopBridges(problem, T_bodyImu_device);
    if (numBridges < 0) {
      return false;
    }
    if (numBridges > 0 && gLc.bridgeCov) {
      // the state the optimizer linearizes at (drift knots folded, pre-integrations and
      // rolling-shutter data refreshed: its pre-step callback; with --dump-iterations that writes
      // one pose file, tag i-1)
      if (baseSettings.preStepCallback) {
        baseSettings.preStepCallback(-1);
      }
      logBridgeCovariances(problem, opt, baseSettings);
    }
  }
  int64_t numPoints = 0;
  if (!gLc.tracks.empty() && withLoopPoints) {
    numPoints = addLoopTrackPoints(problem, adapter, sqrtH);
    if (numPoints < 0) {
      return false;
    }
  }
  for (size_t k = 0; k < res.pairs.size() && gLc.tracks.empty() && withLoopPoints; k++) {
    const double w = res.weights2.empty() ? res.weights1[k] : res.weights2[k];
    if (w <= 0.0) {
      continue;
    }
    const LoopPair& p = res.pairs[k];
    const int64_t a = res.nodes[p.nodeA].rigIndex, b = res.nodes[p.nodeB].rigIndex;
    const SE3 T_wa = problem.inertialPose(a).T_bodyImu_world.value.inverse() *
        problem.T_Cam_BodyImu(a, p.camA).var.value.inverse();
    const SE3 T_wb = problem.inertialPose(b).T_bodyImu_world.value.inverse() *
        problem.T_Cam_BodyImu(b, p.camB).var.value.inverse();
    const size_t n = p.fA.size();
    const size_t m = gLc.s.maxPointsPerPair > 0 ? std::min<size_t>(n, gLc.s.maxPointsPerPair) : n;
    for (size_t j = 0; j < m; j++) {
      const size_t i = j * n / m;
      // midpoint of the two rays on the corrected trajectory; far (1 km) if it fails
      const Vec3 ra = T_wa.so3() * p.fA[i], rb = T_wb.so3() * p.fB[i];
      const Vec3 d = T_wb.translation() - T_wa.translation();
      const double ab = -ra.dot(rb), det = 1.0 - ab * ab;
      double da = 1000.0;
      if (det > 1e-8) {
        const double x = (d.dot(ra) - ab * (-d.dot(rb))) / det;
        const double y = (-d.dot(rb) - ab * d.dot(ra)) / det;
        if (x > 0.3 && y > 0.3) {
          da = x;
        }
      }
      const int64_t lp = problem.loopPoint_addNew(T_wa.translation() + da * ra, a, true);
      problem.addLoopObservation(a, p.camA, lp, p.pxA[i], sqrtH, 0, int(k));
      problem.addLoopObservation(b, p.camB, lp, p.pxB[i], sqrtH, 1, int(k));
      numPoints++;
    }
  }
  if (numPoints == 0 && numBridges == 0) {
    std::cout << "Loop bundle adjustment: no loop point" << std::endl;
    return true;
  }
  problem.loopVirtual_build();
  // the loop points (and virtual points) join the elimination range
  opt.unregisterAllVariables();
  if (problem.numPointCamOffsets() > 0) { // (1214a) the offsets first, in their own range
    problem.registerPointCamOffsetVariables();
    opt.registeredVariablesToEliminationRange();
  }
  problem.registerPointVariables();
  opt.registeredVariablesToEliminationRange();

  auto* store = problem.loopStore();
  Optimizer::Settings s = baseSettings;
  s.solverType = Optimizer::Solver_PCG_MatrixFree;
  s.matrixFree = store;
  s.maxNumIterations = gLc.baIterations;
  s.pcgMaxIterations = gLc.pcgIterations;
  s.pcgDesiredResidual = gLc.pcgResidual;
  if (gLc.baDamping > 0.0) {
    s.damping = gLc.baDamping;
  }
  s.pcgAdaptive = gLc.pcgAdaptive;
  s.pcgEtaMin = gLc.pcgEtaMin;
  s.pcgEtaMax = gLc.pcgEtaMax;
  // the robust kernel of the loop observations: widened while GNC runs, VI-BA's reprojection loss
  // in the exact form
  const double lossWidth = problem.reprojErrorLoss().a;
  const double lossCutoff = std::sqrt(problem.reprojErrorLoss().k2);
  const auto basePreStep = baseSettings.preStepCallback;
  double mu0 = -1.0;
  // (1220lc) --lc-gnc-auto: the exact form when mu has reached 1 (at the latest 3 iterations before the end);
  // --lc-ba-cutoff: the cut-off of the exact form
  bool exactDone = false;
  double muAuto = -1.0;
  const double exactCutoff = gLc.baCutoff > 0.0 ? std::max(gLc.baCutoff, lossWidth) : lossCutoff;
  s.preStepCallback = [&, basePreStep](int it) {
    if (basePreStep) {
      basePreStep(it); // (drift knots folded, rolling-shutter data)
    }
    problem.loopVirtual_sync();
    if (store->numPairs() == 0) {
      return; // (bridges only: no GNC; the bridges never get pair weights)
    }
    const double c2 = gLc.gncThresholdSq;
    const auto r2 = store->pairErrors();
    int on = 0;
    bool gncPhase = it < gLc.gncIterations;
    if (gLc.gncAuto) {
      gncPhase = !exactDone && it < gLc.baIterations - 3 && (muAuto < 0.0 || muAuto > 1.0);
    }
    if (gncPhase) {
      if (mu0 < 0.0) {
        double maxR2 = 0.0;
        for (const double e : r2) {
          maxR2 = std::max(maxR2, e);
        }
        mu0 = std::max(2.0 * maxR2 / c2, 1.0);
      }
      double mu = std::max(mu0 / std::pow(1.4, it), 1.0);
      if (gLc.gncAuto) {
        // (1220lc) mu also follows the pairs as they close: never above 2 max r^2 / c^2 of the current state
        double maxNow = 0.0;
        for (const double e : r2) {
          maxNow = std::max(maxNow, e);
        }
        muAuto = muAuto < 0.0 ? mu0 : std::max(1.0, std::min(muAuto / 1.4, 2.0 * maxNow / c2));
        mu = muAuto;
      }
      store->loss().setSize(lossWidth, lossCutoff * std::sqrt(mu));
      for (size_t k = 0; k < r2.size(); k++) {
        const double a = r2[k] < 0.0 ? 1.0 : mu * c2 / (r2[k] + mu * c2);
        store->setPairWeight(int(k), a * a);
        on += a * a > 0.5;
      }
      std::cout << fmt::format("Loop pairs: GNC mu {:.3g}, {} of {} pairs above weight 0.5", mu, on, r2.size())
                << std::endl;
    } else if (gLc.gncAuto ? !exactDone : it == gLc.gncIterations) {
      exactDone = true;
      store->loss().setSize(lossWidth, exactCutoff);
      for (size_t k = 0; k < r2.size(); k++) {
        const bool in = r2[k] >= 0.0 && r2[k] < c2;
        store->setPairWeight(int(k), in ? 1.0 : 0.0);
        on += in;
      }
      std::cout << fmt::format("Loop pairs: exact form, {} of {} pairs kept", on, r2.size())
                << std::endl;
    }
  };
  std::cout << fmt::format(
                   "Loop bundle adjustment: {} loop points, {} observations, {} bridges",
                   numPoints,
                   store->observations().size(),
                   numBridges)
            << std::endl;
  if (numBridges > 0) {
    logLoopBridges(problem, "before the loop-closed BA");
  }
  gOptimizerCall++;
  opt.optimize(s);
  dumpRigPoses(problem, "end");
  adapter.applyYawKnots();
  logEarthRate(problem, "loop bundle adjustment");
  std::cout << fmt::format("Loop bundle adjustment: loop observations cost {:.3f}", store->computeCost(false))
            << std::endl;
  if (problem.numSegmentJunctions() > 0) {
    logSegmentJunctions(problem, "after the loop-closed BA");
  }
  if (numBridges > 0) {
    logLoopBridges(problem, "after the loop-closed BA");
    std::cout << fmt::format(
                     "Loop bundle adjustment: bridge factors cost {:.4f}",
                     problem.loopBridgeStore()->computeCost(false))
              << std::endl;
  }
  return true;
}

// --raw-obs ...: the observations from a causal estimator's raw log (docs/raw_observation_log.md)
static RawObservationLogSettings gRawObs;
// --obs-checksum, --dump-observations: the observation list as loaded
static bool gObsChecksum = false;
static std::string gObsDump;

static void reportObservations(const SessionData& fData) {
  if (!gObsChecksum && gObsDump.empty()) {
    return;
  }
  uint64_t hash = 14695981039346656037ull; // FNV-1a over the values, in order
  const auto add = [&hash](const auto& value) {
    unsigned char bytes[sizeof(value)];
    std::memcpy(bytes, &value, sizeof(value));
    for (const unsigned char b : bytes) {
      hash = (hash ^ b) * 1099511628211ull;
    }
  };
  std::ofstream out;
  if (!gObsDump.empty()) {
    out.open(gObsDump);
    out << "point_id,t_us,camera,x,y,h00,h01,h10,h11,kind\n";
  }
  for (size_t i = 0; i < fData.trackingObservations.size(); i++) {
    const auto& o = fData.trackingObservations[i];
    add(o.pointId);
    add(o.captureTimestampUs);
    add(o.cameraIndex);
    for (int k = 0; k < 2; k++) {
      add(o.projectionBaseRes[k]);
    }
    for (int k = 0; k < 4; k++) {
      add(o.sqrtH_BaseRes(k / 2, k % 2));
    }
    if (out.is_open()) {
      const auto& h = o.sqrtH_BaseRes;
      out << fmt::format(
          "{},{},{},{:.9g},{:.9g},{:.9g},{:.9g},{:.9g},{:.9g},{}\n",
          o.pointId, o.captureTimestampUs, o.cameraIndex, o.projectionBaseRes.x(), o.projectionBaseRes.y(),
          h(0, 0), h(0, 1), h(1, 0), h(1, 1),
          fData.trackingObservationKinds.empty() ? -1 : int(fData.trackingObservationKinds[i]));
    }
  }
  std::cout << fmt::format(
                   "Observation list: {} observations, checksum {:016x} (ids, times, cameras, pixels, sqrtH; in order)",
                   fData.trackingObservations.size(),
                   hash)
            << std::endl;
}

static int runPass(
    const InitSettings& initSettings,
    const OptimizerSettings& optSettings,
    const std::filesystem::path& filterPathIn,
    const std::filesystem::path& outputsDir,
    int64_t rigIndexStart,
    int64_t rigIndexEnd,
    bool lastPass,
    visual_inertial_ba::Vec3* earthRateOut) {
  std::cout << "Loading..." << std::endl;
  SessionData fData;
  fData.load(filterPathIn, /* loadImuMeasurements = */ true, /* verbose = */ true, &gRawObs);
  reportObservations(fData);
  adjustImuTimeOffsets(fData, initSettings);

  std::cout << "Building indices..." << std::endl;
  Matcher matcher;
  matcher.buildIndices(fData);

  Optimizer opt;

  std::cout << "Creating problem..." << std::endl;
  visual_inertial_ba::SingleSessionProblem problem(opt);
  visual_inertial_ba::SingleSessionAdapter adapter(problem, fData, matcher);
  adapter.setAdaptiveEndMedian(gAdaptiveEndMedian); // (adapter is per pass; only used with the option)

  adapter.initAllVariablesAndFactors(initSettings, rigIndexStart, rigIndexEnd, nullptr);
  // the result files of a pass (the output folder, pass<k>/, and preloop/ before the loop stage)
  const auto saveResults = [&](const std::filesystem::path& dir, bool logThermal) {
    std::filesystem::create_directories(dir);

    saveOnlineCalib(problem, fData, matcher, dir / "online_calibration.jsonl");
    adapter.saveControlPointsFit(dir / "control_points_fit.csv");
    if (problem.earthRateHorizontalOn()) {
      const Vec3 w = problem.earthRateWorld();
      std::ofstream ofs(dir / "earth_rate.txt");
      ofs << fmt::format("{:.9e} {:.9e} {:.9e}\n", w.x(), w.y(), w.z());
    }
    for (int imu = 0; logThermal && imu < problem.numImuThermal(); imu++) {
      const auto& c = problem.imuThermalCoeffs(imu);
      auto v3 = [&c](int k) { return fmt::format("{:.4g} {:.4g} {:.4g}", c[k], c[k + 1], c[k + 2]); };
      fmt::print(
          "IMU temperature curves {} (per degC; scales as inverse scale): linear gyro bias {} | accel bias {} | "
          "gyro scale {} | accel scale {}; quadratic (per degC^2) gyro bias {} | accel bias {} | gyro scale {} | accel scale {}\n",
          fData.slamInfo.imuLabels.at(imu), v3(0), v3(3), v3(6), v3(9), v3(12), v3(15), v3(18), v3(21));
    }

    saveOpenLoopTrajectory(problem, fData, matcher, dir / "open_loop_framerate_trajectory.csv");

    saveCloseLoopTrajectory(problem, fData, matcher, dir / "closed_loop_framerate_trajectory.csv");

    if (problem.numScaleKnots() > 0 && initSettings.scaleKnotIterations <= 0) {
      std::ofstream knots(dir / "scale_knots.csv");
      knots << "timestamp_us,scale\n";
      for (int64_t i = 0; i < problem.numScaleKnots(); i++) {
        knots << fmt::format(
            "{},{:.12f}\n", problem.scaleKnotTimestampUs(i), problem.scaleKnot(i));
      }
    }
    if (problem.numGravityKnots() > 0) {
      std::ofstream knots(dir / "gravity_knots.csv");
      knots << "timestamp_us,gravity_x,gravity_y,gravity_z\n";
      for (int64_t i = 0; i < problem.numGravityKnots(); i++) {
        const Vec3& g = problem.gravityKnot(i);
        knots << fmt::format(
            "{},{:.9f},{:.9f},{:.9f}\n", problem.gravityKnotTimestampUs(i), g[0], g[1], g[2]);
      }
    }
  };
  if (!initSettings.posePriorCsv.empty()) {
    addSoftPositionPriors(
        problem, fData, matcher, initSettings.posePriorCsv, initSettings.posePriorPosStd);
  }

  // needed to compute factors in pt-refinement, histograms and optionally verifying jacobians
  adapter.updateRollingShutterData();

  if (optSettings.verifyJacobians) {
    std::cout << "Verifying Jacobians..." << std::endl;
    double relTol = 1e-3, absTol = 1e-3;
    if (const char* e = std::getenv("VIBA_VERIFY_JAC_TOL")) {
      char* end = nullptr;
      relTol = std::strtod(e, &end);
      if (end != nullptr && *end == ',') {
        absTol = std::strtod(end + 1, nullptr);
      }
    }
    opt.verifyJacobians(1e-7, relTol, absTol);
  }

  // do point refinement (control points started at the surveyed position are left there)
  refinePoints(opt, false, adapter.controlPointVarsFromSurvey());

  std::cout << "Showing histogram..." << std::endl;
  problem.showHistogram(false);
  if (const char* e = std::getenv("VIBA_YAW_GAUGE_TEST")) {
    // knots away from 0 and variables changed to compensate: the histogram has to be the same
    problem.yawKnots_gaugeTest(std::atof(e));
    std::cout << "Showing histogram (yaw-drift gauge test)..." << std::endl;
    problem.showHistogram(false);
  }
  adapter.logControlPointsSummary(opt, fmt::format("pass {} start", gPass));

  if (!optSettings.dontOptimize) {
    // register points as elimination range (Schur complement trick)
    if (problem.numPointCamOffsets() > 0) {
      // (1214a) the per-(point, camera) offsets: their own elimination range before the points (no two offsets share
      // a factor; eliminating one couples only its point with variables the point is coupled with already)
      problem.registerPointCamOffsetVariables();
      opt.registeredVariablesToEliminationRange();
      std::cout << fmt::format("(1214a) point-cam offsets: {} variables eliminated before the points",
                               problem.numPointCamOffsets())
                << std::endl;
    }
    problem.registerPointVariables();
    opt.registeredVariablesToEliminationRange(); // eliminate points

    std::cout << fmt::format(
        "Optimizing:\n"
        "tot recording.: {}\n"
        "#rigs.........: {}\n"
        "#point tracks.: {}\n"
        "#cameras......: {}\n"
        "#extrinsics...: {}\n"
        "#imu calibs...: {}\n",
        microsecondsString(adapter.usedRecordingLengthUs()),
        problem.numRigVariables(),
        problem.numPointTrackVariables(),
        problem.numCameraModelVariables(),
        problem.numExtrinsicsVariables(),
        problem.numImuCalibVariables());

    auto settings = optSettings.getSettings(gPass);
    std::unordered_map<int64_t, Vec3> lastRigPositions;
    std::unordered_map<int64_t, Mat33> lastRigRotations;
    double lastMaxRigStepMm = 1e30;
    const double stopStepMm = optSettings.stopStepMm;
    const double stopStepRad = optSettings.stopStepRad;
    const int stopStepMinIterations = optSettings.stopStepMinIterations;
    if (stopStepMm > 0) {
      settings.userConvergedCallback = [&](int nIt) {
        double maxStep = 0.0, maxAngle = 0.0;
        for (const auto& s : problem.yawKnots_trueStates()) {
          const Vec3 p = s.T_bodyImu_world.inverse().translation();
          const Mat33 Rm = s.T_bodyImu_world.so3().matrix();
          auto it = lastRigPositions.find(s.rigIndex);
          if (it == lastRigPositions.end()) {
            maxStep = maxAngle = 1e30;
          } else {
            maxStep = std::max(maxStep, (p - it->second).norm());
            // rotation between the two iterations: |R - R'|_F = 2 sqrt(2) sin(angle / 2)
            maxAngle = std::max(
                maxAngle, (Rm - lastRigRotations[s.rigIndex]).norm() / std::sqrt(2.0));
          }
          lastRigPositions[s.rigIndex] = p;
          lastRigRotations[s.rigIndex] = Rm;
        }
        lastMaxRigStepMm = 1e3 * maxStep;
        std::cout << fmt::format(
                         "    largest key-rig position step: {:.4f} mm, rotation: {:.3e} rad",
                         lastMaxRigStepMm,
                         maxAngle)
                  << std::endl;
        return nIt >= stopStepMinIterations && lastMaxRigStepMm < stopStepMm &&
            (stopStepRad <= 0 || maxAngle < stopStepRad);
      };
    }
    // the yaw-drift knots go into the trajectory before every iteration (variables = true
    // states, knots = 0, frozen copy taken again): left to accumulate over a call they take the
    // variables far from the copy and steps start to fail
    settings.preStepCallback = [&](int nIt) {
      dumpRigPoses(problem, std::to_string(nIt));
      problem.yawKnots_apply();
      if (initSettings.recomputedPreIntegrations) {
        const int64_t nRecomp = adapter.regenerateAllPreintegrationsFromImuMeasurements();
        std::cout << fmt::format("Re-computed {} preintegrations", nRecomp) << std::endl;
      }
      adapter.updateRollingShutterData();
    };
    // --sensitivity-only: the last pass is not optimized (the analysis at its start state)
    const bool sensitivityOnly = lastPass && gSens.only && !gSens.outDir.empty();
    if (problem.numScaleKnots() > 0 && initSettings.scaleKnotIterations > 0) {
      // scale-knot stage(s): a few iterations with the knots, then trajectory and points are
      // divided by them; the optimization proper runs without them
      auto stageSettings = settings;
      stageSettings.maxNumIterations = initSettings.scaleKnotIterations;
      for (int stage = 0; !sensitivityOnly && stage < initSettings.scaleKnotStages; stage++) {
        std::cout << fmt::format("Scale-knot stage {}", stage + 1) << std::endl;
        gOptimizerCall++;
        opt.optimize(stageSettings);
        dumpRigPoses(problem, "end");
        logEarthRate(problem, fmt::format("scale-knot stage {}", stage + 1).c_str());
        // (the yaw-drift knots first: the scale knots work on the variables)
        adapter.applyYawKnots();
        adapter.applyScaleKnots();
        problem.yawKnots_refreeze();
      }
      problem.scaleKnots_setActive(false);
    }
    Optimizer::Summary summary{};
    if (sensitivityOnly) {
      std::cout << "--sensitivity-only: no optimization in this pass" << std::endl;
    } else {
      gOptimizerCall++;
      summary = opt.optimize(settings);
    }
    dumpRigPoses(problem, "end");
    adapter.applyYawKnots();
    logEarthRate(problem, "optimization");
    if (problem.numSegmentJunctions() > 0) {
      logSegmentJunctions(problem, fmt::format("pass {} end", gPass).c_str());
    }
    if (adapter.adaptiveFromEnd()) {
      // --tracking-obs-loss-adaptive-from-end: median visual residual of the optimized state, for the next pass
      const int kindR = adapter.adaptiveEndResidualKind();
      std::vector<double> r;
      for (const auto& [tid, store] : opt.factorStores.stores) {
        if (store->role() != small_thing::FactorStoreBase::kRoleNormal) {
          continue;
        }
        const std::string name = store->name();
        if (name.find("visual_inertial_ba::VisualFactor") == std::string::npos &&
            name.find("visual_inertial_ba::RollingShutterVisualFactor") == std::string::npos) {
          continue;
        }
        for (int64_t i = 0, n = store->numCosts(); i < n; i++) {
          // (both return half the squared norm)
          const double e2 = kindR == 1 ? store->unweightedSquaredError(i) : store->covWeightedSquaredError(i);
          if (std::isfinite(e2)) {
            r.push_back(std::sqrt(2.0 * e2));
          }
        }
      }
      if (r.size() > 100) {
        std::nth_element(r.begin(), r.begin() + r.size() / 2, r.end());
        gAdaptiveEndMedian = r[r.size() / 2];
        std::cout << fmt::format(
                         "Adaptive loss: median {} visual residual at the pass end {:.4f} ({} factors)",
                         kindR == 1 ? "raw" : "whitened",
                         r[r.size() / 2],
                         r.size())
                  << std::endl;
      }
    }
    dumpFactorCosts(problem, opt, outputsDir);
    dumpVisualMotion(problem, adapter, opt, outputsDir);
    dumpPointCamOffsets(problem, adapter, outputsDir); // (1214a)
    checkPreintLinearization(problem, adapter, opt, outputsDir);
    if (lastPass && !gSens.outDir.empty()) {
      SensitivityRunOptions so = gSens;
      if (std::filesystem::path(so.outDir).is_relative() && !outputsDir.empty()) {
        so.outDir = (outputsDir / so.outDir).string();
      }
      // the state the optimizer linearizes at: its pre-step callback without the pose dump
      const auto refresh = [&]() {
        problem.yawKnots_apply();
        if (initSettings.recomputedPreIntegrations) {
          adapter.regenerateAllPreintegrationsFromImuMeasurements();
        }
        adapter.updateRollingShutterData();
      };
      const auto optimizeFn = [&](const Optimizer::Settings& s) {
        gOptimizerCall++;
        opt.optimize(s);
        dumpRigPoses(problem, "end");
        adapter.applyYawKnots();
      };
      if (!runSensitivity(problem, adapter, opt, settings, so, refresh, optimizeFn)) {
        return 1;
      }
    }
    if (gLoopStageThisPass && gLc.runsLoopStage()) {
      // the open-loop result of the last pass, as the pass<k>/ folders have it
      if (!outputsDir.empty()) {
        saveResults(outputsDir / "preloop", false);
        std::cout << "Saved the state before the loop stage in " << (outputsDir / "preloop") << std::endl;
      }
      if (!runLoopClosureStage(problem, adapter, opt, settings, outputsDir, fData.slamInfo.T_bodyImu_device)) {
        return 1;
      }
    }
    adapter.logControlPointsSummary(opt, fmt::format("pass {} end", gPass));
    if (optSettings.triggerDebuggingOfNonlinearities > 0) {
      std::cout << "Exiting... happy debugging!" << std::endl;
      return 0;
    }

    if (!initSettings.jsonReport.empty()) {
      writeJsonReport(initSettings.jsonReport, summary);
    }

    std::cout << "Showing histogram..." << std::endl;
    problem.showHistogram(initSettings.simpleStats);
  }

  if (initSettings.evalCalibVsFactory) {
    std::map<std::string, StatsValueContainer> allStats;
    adapter.compareCalibrationVsFactory(allStats);
    SingleSessionAdapter::showCalibrationCompResults(allStats);
  }

  if (!outputsDir.empty()) {
    saveResults(outputsDir, true);
  }
  if (problem.camRigRotOn()) {
    const auto th = problem.camRigRotValue();
    std::cout << fmt::format(
                     "Camera rig rotation offset (--cam-rig-rot-std): {:.4f} {:.4f} {:.4f} mrad, |.| {:.4f} mrad",
                     1e3 * th[0], 1e3 * th[1], 1e3 * th[2], 1e3 * th.norm())
              << std::endl;
  }
  if (problem.numImuCalibVariables() > 0) {
    // (2026-12-11) the final IMU-walk cost per IMU, and the calibrated omega priors' cost per IMU (if any)
    const int nImu = int(problem.numImuThermal() > 0 ? problem.numImuThermal() : 4);
    const auto w = problem.imuWalkCostPerImu(nImu), o = problem.omegaPriorCostPerImu(nImu);
    std::string ws, os;
    for (int k = 0; k < nImu; k++) {
      ws += fmt::format("{}{:.4g}", k ? " " : "", w[k]);
      os += fmt::format("{}{:.4g}", k ? " " : "", o[k]);
    }
    std::cout << fmt::format("IMU walk cost per IMU: {}; omega prior (calibrated) cost per IMU: {}", ws, os)
              << std::endl;
  }
  if (problem.camIntrTempOn() || problem.camExtrTempOn()) {
    // (2026-12-11) thermal groups: K printed and carried to the next pass (ThermalGroupFactors.cpp)
    visual_inertial_ba::reportCamThermalGroups(problem);
  }
  if (problem.camFocalTempOn()) {
    // --cam-focal-temp-std: k_cam printed, and carried to the next pass (independent of --pass-carry)
    visual_inertial_ba::gCamFocalTempCarry.clear();
    std::string ks;
    for (int c = 0; c < problem.numCamFocalTemp(); c++) {
      visual_inertial_ba::gCamFocalTempCarry.push_back(problem.camFocalTempValue(c));
      ks += fmt::format("{}{:.5f}", c ? " " : "", problem.camFocalTempValue(c));
    }
    std::cout << fmt::format("Thermal focal coefficients k_cam (cameras 0..): {} px/degC", ks) << std::endl;
  }
  if (visual_inertial_ba::gPassCarry.on) {
    // --pass-carry: the next pass starts from this pass's gravity knots, thermal coefficients, ...
    problem.passCarrySave();
    std::cout << fmt::format(
                     "Pass carry: {} gravity knots, {} IMU thermal coefficient sets, {} scale knots, {} detector "
                     "biases saved for the next pass",
                     visual_inertial_ba::gPassCarry.gravityKnots.size(),
                     visual_inertial_ba::gPassCarry.imuThermal.size(),
                     visual_inertial_ba::gPassCarry.scaleKnots.size(),
                     visual_inertial_ba::gPassCarry.detectorBiases.size())
              << std::endl;
  }

  if (earthRateOut != nullptr) {
    *earthRateOut = problem.earthRateWorld();
  }
  return 0;
}

// --lc-joint-passes: the loop tracks (--lc-tracks: track,visit,t_us,cam,u,v; the time column in the units of the
// observation file's capture times) appended to the pass input's session_observations.csv as ordinary tracks
// (point id = track id, shifted past the largest id if they collide; isotropic sqrtH 1 / sigma). The symlink to
// the original file is replaced by the merged file. Returns false on a read error.
static bool mergeLoopTracksIntoInput(const std::filesystem::path& dir, double sigmaPx) {
  namespace fs = std::filesystem;
  const fs::path obsPath = dir / "session_observations.csv";
  const fs::path src = fs::is_symlink(obsPath) ? fs::read_symlink(obsPath) : obsPath;
  std::ifstream in(src);
  std::string header, line;
  if (!in.good() || !std::getline(in, header)) {
    std::cerr << "--lc-joint-passes: cannot read " << src << std::endl;
    return false;
  }
  if (header.rfind(
          "point_id,capture_timestamp_ns,camera_index,projection_base_res_x,projection_base_res_y,"
          "sqrt_h_base_res_00,sqrt_h_base_res_01,sqrt_h_base_res_10,sqrt_h_base_res_11",
          0) != 0) {
    std::cerr << "--lc-joint-passes: unexpected header of " << src << ": " << header << std::endl;
    return false;
  }
  std::vector<std::string> lines;
  std::set<int64_t> ids;
  int64_t maxId = -1;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const int64_t id = std::stoll(line.substr(0, line.find(',')));
    ids.insert(id);
    maxId = std::max(maxId, id);
    lines.push_back(std::move(line));
  }
  std::ifstream lt(gLc.tracks);
  std::string ltHeader;
  if (!lt.good() || !std::getline(lt, ltHeader)) {
    std::cerr << "--lc-joint-passes: cannot read " << gLc.tracks << std::endl;
    return false;
  }
  std::vector<std::string> cols;
  for (size_t a = 0, b; a <= ltHeader.size(); a = b + 1) {
    b = ltHeader.find(',', a);
    if (b == std::string::npos) {
      b = ltHeader.size();
    }
    cols.push_back(ltHeader.substr(a, b - a));
  }
  const auto col = [&](const char* n) {
    return int(std::find(cols.begin(), cols.end(), n) - cols.begin());
  };
  const int cTrack = col("track"), cT = col("t_us"), cCam = col("cam"), cU = col("u"), cV = col("v");
  if (std::max({cTrack, cT, cCam, cU, cV}) >= int(cols.size())) {
    std::cerr << "--lc-joint-passes: " << gLc.tracks << " needs columns track,t_us,cam,u,v" << std::endl;
    return false;
  }
  // optional column sqrt_h: the observation's own isotropic sqrtH (eg the input's weights) instead of 1 / sigma
  const int cW = col("sqrt_h");
  const bool perObsWeight = cW < int(cols.size());
  struct Row {
    int64_t track;
    std::string t, cam, u, v, w;
  };
  std::vector<Row> rows;
  bool collide = false;
  while (std::getline(lt, line)) {
    if (line.empty()) {
      continue;
    }
    std::vector<std::string> f;
    for (size_t a = 0, b; a <= line.size(); a = b + 1) {
      b = line.find(',', a);
      if (b == std::string::npos) {
        b = line.size();
      }
      f.push_back(line.substr(a, b - a));
    }
    Row r{std::stoll(f.at(cTrack)), f.at(cT), f.at(cCam), f.at(cU), f.at(cV), perObsWeight ? f.at(cW) : std::string()};
    collide |= ids.count(r.track) > 0;
    rows.push_back(std::move(r));
  }
  const int64_t shift = collide ? maxId + 1 : 0;
  fs::remove(obsPath);
  std::ofstream out(obsPath);
  out << header << "\n";
  for (const auto& l : lines) {
    out << l << "\n";
  }
  const std::string w = fmt::format("{:.6f}", 1.0 / sigmaPx);
  std::set<int64_t> tracks;
  for (const auto& r : rows) {
    const std::string& rw = perObsWeight ? r.w : w;
    out << (r.track + shift) << "," << r.t << "," << r.cam << "," << r.u << "," << r.v << "," << rw << ",0," << "0,"
        << rw << "\n";
    tracks.insert(r.track);
  }
  out.close();
  std::cout << fmt::format(
                   "Loop tracks into the joint passes (--lc-joint-passes): {} observations of {} tracks appended to "
                   "{} observations ({}; point ids {}), file {}",
                   rows.size(),
                   tracks.size(),
                   lines.size(),
                   perObsWeight ? std::string("sqrtH from the file's sqrt_h column") : fmt::format("sigma {} px", sigmaPx),
                   collide ? fmt::format("shifted by {}", shift) : std::string("= track ids"),
                   obsPath.string())
            << std::endl;
  return out.good() || true;
}

// Input folder of the next pass: the given input, with the trajectory and the calibration found by
// the previous pass in place of the initial ones (everything else is linked).
static std::filesystem::path makeNextPassInput(
    const std::filesystem::path& input,
    const std::filesystem::path& prevOutput,
    const std::filesystem::path& next) {
  namespace fs = std::filesystem;
  const char* kTrajectory = "open_loop_trajectory.csv";
  const char* kCalibration = "online_calibration.jsonl";
  fs::create_directories(next);
  for (const auto& entry : fs::directory_iterator(input)) {
    const fs::path name = entry.path().filename();
    if (name == kTrajectory || name == kCalibration) {
      continue;
    }
    fs::remove(next / name);
    fs::create_symlink(fs::absolute(entry.path()), next / name);
  }
  fs::copy_file(
      prevOutput / "open_loop_framerate_trajectory.csv",
      next / kTrajectory,
      fs::copy_options::overwrite_existing);
  fs::copy_file(
      prevOutput / kCalibration, next / kCalibration, fs::copy_options::overwrite_existing);
  return next;
}

int main(int argc, const char* argv[]) {
  std::filesystem::path filterPathIn;
  std::filesystem::path outputsDir;
  InitSettings initSettings;
  OptimizerSettings optSettings;
  int64_t rigIndexStart = -1, rigIndexEnd = -1;
  int numPasses = 1;

  CLI::App app{"Test of loading filter data"};
  initSettings.addCommandLine(app);
  optSettings.addCommandLine(app);
  addLcOptions(app, gLc);
  app.add_option(
      "--imu-temp-init",
      visual_inertial_ba::gInitStart.imuThermal,
      "Start values of IMU 0's thermal-curve coefficients (24, comma-separated: linear gyro bias, accel bias, gyro "
      "scale, accel scale, then the quadratic ones; priors unchanged) (build_parity 2026-12-10, default off)")
      ->delimiter(',');
  app.add_option(
      "--gravity-knot-init-mag",
      visual_inertial_ba::gInitStart.gravityMag,
      "Start value of the gravity knots' magnitude [m/s2] (prior unchanged) (build_parity 2026-12-10, default off)");
  app.add_flag(
      "--pass-carry",
      visual_inertial_ba::gPassCarry.on,
      "Hand the problem-level variables that the pass input files do not hold (gravity knots, IMU thermal-curve "
      "coefficients, scale knots, detector biases) from one pass to the next as starting values (build_parity "
      "2026-12-10 bug fix, default off: they restart at nominal every pass)");
  app.add_option(
      "--dump-iterations",
      gDumpDir,
      "Diagnostic: key-rig poses before every iteration and at the end of every optimizer call, "
      "<dir>/p<pass>_c<call>_i<iteration|end>.txt ('t[s] x y z qx qy qz qw' of the body IMU in "
      "the world)");
  app.add_option(
      "--dump-factor-costs",
      gFactorDump,
      "Diagnostic: every factor's cost (visual: rig, time, track, camera, depth, pixel, residual; "
      "inertial: rigs) at the end of each pass, <prefix>_pass<k>.csv (relative prefix: in the pass's output folder)");
  app.add_option(
      "--dump-visual-motion",
      gVisualMotionDump,
      "Diagnostic (1211l, default off): one row per visual factor at the end of each pass, "
      "<prefix>_pass<k>.csv (relative prefix: in the pass's output folder): input point_id, rig, camera, "
      "observed and predicted pixel, pixel residual (pred - obs), the time shift the factor applies "
      "(row, camera time offset, parasitic-light terms), the image velocity of the point d(pred)/d(time "
      "shift) in px/s, cost, rho' and the whitening; columns described in the file's '#' header. The "
      "run's results are not changed");
  app.add_option(
      "--check-preint-lin",
      gPreintCheck,
      "Diagnostic: after the optimization of each pass, the inertial errors with the frozen "
      "pre-integrations + first-order calibration compensation against re-integrated ones (the actual "
      "jump, and one calibration tangent component at a time); <prefix>_pass<k>_factors.csv and "
      "_groups.csv (relative prefix: in the pass's output folder). The run's results are not changed");
  app.add_option(
      "--sensitivity-out",
      gSens.outDir,
      "Diagnostic (docs/sensitivity.md): at the end of the last pass's open-loop optimization "
      "(before the loop stage), the sensitivity of the heading rate and scale of the trajectory "
      "(and with --control-points of the error against the survey) to the weights of the cost, by "
      "implicit differentiation: factors.csv, groups.csv, dx_<group>.csv, lambda_<f>.csv, "
      "summary.txt in this folder (relative: in the output folder). With --control-points and "
      "without --control-points-sigma-infl it sets that to 1000 (the priors fix only the gauge)");
  app.add_option(
         "--sensitivity-gauge",
         gSens.gauge,
         "--sensitivity-out: gauge fix of the Hessian: auto (default: none with control points, pos "
         "with a horizontal Earth rate, else posyaw), none, pos (first key rig's position), posyaw "
         "(and its rotation about world z)")
      ->check(CLI::IsMember({"auto", "none", "pos", "posyaw"}));
  app.add_option(
      "--sensitivity-anchor-scale",
      gSens.anchorScale,
      "--sensitivity-out: stiffness of the gauge anchor relative to the anchored block's diagonal (1)");
  app.add_option(
      "--sensitivity-gauge-check",
      gSens.gaugeCheck,
      "--sensitivity-out: > 0: the sensitivities again with the anchor scale multiplied and divided "
      "by this factor (gauge_check.csv, summary.txt)");
  app.add_option(
         "--sensitivity-hessian",
         gSens.hessian,
         "--sensitivity-out: exact (default: the Gauss-Newton matrix plus the loss's second-order "
         "term 2 rho'' u u^T, the true derivative of the gradient up to the residuals' own second "
         "derivatives) or gn (the optimizer's Gauss-Newton matrix); the other one is computed too "
         "and compared in summary.txt")
      ->check(CLI::IsMember({"exact", "gn", "robust"}));
  app.add_option(
      "--sensitivity-damping",
      gSens.damping,
      "--sensitivity-out: first damping tried for the factorization (default 0; larger ones are "
      "tried if it fails; iterative refinement solves with the undamped matrix)");
  app.add_option(
      "--sensitivity-fd",
      gSens.fd,
      "--sensitivity-out: finite-difference checks, comma-separated huber:<radius>, visw:<factor> "
      "(weight of the visual factors), imuw:<factor> (inertial factors); each re-optimized from the "
      "converged state and compared with a re-optimization with nothing changed; the state is "
      "restored afterwards");
  app.add_option(
      "--sensitivity-fd-iters", gSens.fdIterations, "--sensitivity-fd: iterations per re-optimization (50)");
  app.add_option(
      "--sensitivity-fd-damping",
      gSens.fdDamping,
      "--sensitivity-fd: initial damping of the re-optimizations (1e-9)");
  app.add_flag(
      "--sensitivity-fd-full-iterations",
      gSens.fdFullIterations,
      "--sensitivity-fd: run every re-optimization for all --sensitivity-fd-iters iterations (the step "
      "stop rule is not applied to them)");
  app.add_flag(
      "--sensitivity-only",
      gSens.only,
      "--sensitivity-out: the last pass does not optimize (no iterations, no scale-knot stages): the "
      "analysis and factors.csv at the state the pass starts from (with --num-passes 1: the input "
      "trajectory and calibration, points as triangulated and refined at the start)");
  app.add_flag(
      "--sensitivity-groups-ext",
      gSens.groupsExt,
      "--sensitivity-out: also groups_ext.csv (docs/sensitivity.md): the derivatives of every functional by "
      "visual observation kind and camera (log weight, log sigma, log loss scale), by IMU and inertial block (log "
      "weights; with --inertial-diag-sigmas the chain to log g, log a and the floors) and by store, sensor and "
      "whitened row of every other factor (log weight), as sums over the factors; checks in groups_ext_check.txt");
  app.add_flag(
      "--sensitivity-no-factors-csv",
      gSens.noFactorsCsv,
      "--sensitivity-out: do not write factors.csv (large); everything else is computed and written");
  app.add_flag(
      "--sensitivity-nonvisual-dump",
      gSens.nonVisualDump,
      "--sensitivity-out (1211m, diagnostic, default off): nonvisual.csv, one row per non-visual factor "
      "(inertial, walks, priors): group, index, rigs and times, dimension, raw error (unweightedError), "
      "whitened error, and the precision matrix W (upper triangle, row-major) where the store has one");
  app.add_option("-i,--input-dir", filterPathIn, "input folder path")->required();
  app.add_option("-o,--output-dir", outputsDir, "Output folder path");
  const char* rawGroup = "Raw observation log (docs/raw_observation_log.md)";
  auto* rawLog =
      app.add_option(
             "--raw-obs",
             gRawObs.log,
             "Observations from a causal estimator's raw log ('frame id camera px py kind code [h00 h01 h11]', text or "
             ".zst) in place of session_observations.csv and obs_kinds.csv of the input folder (default: off)")
          ->check(CLI::ExistingFile)
          ->group(rawGroup);
  auto* rawFrames =
      app.add_option(
             "--raw-obs-frames",
             gRawObs.frameTable,
             "Frame table of the log: 'frame t_ns line_causal line_smoothed [skip_cameras [keep]]' (required)")
          ->check(CLI::ExistingFile)
          ->needs(rawLog)
          ->group(rawGroup);
  auto* rawFocal =
      app.add_option(
             "--raw-obs-focal",
             gRawObs.idealFocal,
             "Focal [px] of the ideal image plane on which the estimator whitens its residuals (required)")
          ->check(CLI::PositiveNumber)
          ->needs(rawLog)
          ->group(rawGroup);
  rawLog->needs(rawFrames)->needs(rawFocal);
  app.add_option("--raw-obs-sigma-px", gRawObs.sigmaPx, "Sigma [px] of an observation on that plane (default: 0.3)")
      ->check(CLI::PositiveNumber)
      ->needs(rawLog)
      ->group(rawGroup);
  app.add_flag(
         "--raw-obs-used-only",
         gRawObs.usedOnly,
         "Only the observations the estimator used: code 1 (linearized) or 4 (in its window at the end) (default: "
         "every row)")
      ->needs(rawLog)
      ->group(rawGroup);
  app.add_option(
         "--raw-obs-every",
         gRawObs.every,
         "Only the frames whose line in the causal trajectory (third column of the frame table, from 0) is a multiple "
         "of this, and the frames the table marks 'keep' (default: 1)")
      ->check(CLI::PositiveNumber)
      ->needs(rawLog)
      ->group(rawGroup);
  auto* rawSkip = app.add_option(
         "--raw-obs-skip-ids",
         gRawObs.skipIds,
         "Point ids to leave out: one per line, or a tie log (second field of its lines of 6 fields); text or .zst")
      ->check(CLI::ExistingFile)
      ->needs(rawLog)
      ->group(rawGroup);
  app.add_option(
         "--raw-obs-min-rigs",
         gRawObs.minRigs,
         "Only the points seen in at least this many key rigs (default: 1)")
      ->check(CLI::PositiveNumber)
      ->needs(rawLog)
      ->group(rawGroup);
  auto* rawTies =
      app.add_option(
             "--raw-obs-ties",
             gRawObs.ties,
             "Tie tracks ('track frame cam px py sigma role code ...', text or .zst): one landmark per track, seen in an "
             "old frame (role 1) and again later (role 0), added to the observations of the log; needs "
             "--raw-obs-skip-ids, as the log holds the same measurements under other ids (default: off)")
          ->check(CLI::ExistingFile)
          ->needs(rawLog)
          ->needs(rawSkip)
          ->group(rawGroup);
  app.add_option(
         "--raw-obs-tie-sigma-factor",
         gRawObs.tieSigmaFactor,
         "Factor on the sigma of the tie rows (default: 1.45)")
      ->check(CLI::PositiveNumber)
      ->needs(rawTies)
      ->group(rawGroup);
  app.add_flag(
         "--raw-obs-tie-used-only",
         gRawObs.tieUsedOnly,
         "Of the tie rows only those the estimator used: role 1, and role 0 with code 1 or 4 (default: every row)")
      ->needs(rawTies)
      ->group(rawGroup);
  app.add_option(
         "--raw-obs-tie-gate-px",
         initSettings.tieGatePx,
         "Drop the observations of a tie track farther than this from its triangulated point, in place of "
         "--triang-inlier-px (default: 0, none: the robust loss judges them)")
      ->check(CLI::NonNegativeNumber)
      ->needs(rawTies)
      ->group(rawGroup);
  app.add_flag(
      "--obs-checksum",
      gObsChecksum,
      "Diagnostic: print the number and a checksum of the observations as loaded, from either source");
  app.add_option(
      "--dump-observations",
      gObsDump,
      "Diagnostic: write the observations as loaded to this csv file (last pass wins) and print the checksum");
  app.add_option("--rig-start", rigIndexStart, "Index of starting rig in recording");
  app.add_option("--rig-end", rigIndexEnd, "Index of ending rig in recording");
  app.add_option(
      "--num-passes",
      numPasses,
      "Number of passes (default: 1). Each further pass starts from the trajectory and calibration "
      "of the previous one and triangulates all tracks again, so that observations rejected "
      "because they disagreed with the initial trajectory can come back. Needs --output-dir "
      "(intermediate results go to pass<k>/ and pass<k>_input/ inside it)");

  CLI11_PARSE(app, argc, argv);
  initSettings.applyDeviceProfile(app, filterPathIn);
  gBridgeCovGauge = !initSettings.controlPointsCsv.empty()                                  ? "none"
      : (!initSettings.earthRateGps.empty() || !initSettings.earthRateWorld.empty()) ? "pos"
                                                                                       : "posyaw";

  if (!gSens.outDir.empty()) {
    gSens.hasControlPoints = !initSettings.controlPointsCsv.empty();
    gSens.yawObservable = !initSettings.earthRateGps.empty() || !initSettings.earthRateWorld.empty();
    if (gSens.hasControlPoints && app.count("--control-points-sigma-infl") == 0) {
      initSettings.controlPointsSigmaInfl = kSensitivityCpSigmaInfl;
      std::cout << fmt::format(
                       "Sensitivity: --control-points-sigma-infl {:g} (the control points fix only "
                       "the gauge; give the option to change it)",
                       kSensitivityCpSigmaInfl)
                << std::endl;
    }
    gSens.controlPointsSigmaInfl = initSettings.controlPointsSigmaInfl;
  } else if (gSens.only) {
    std::cerr << "--sensitivity-only needs --sensitivity-out" << std::endl;
    return 1;
  }
  if (gSens.outDir.empty() && (gSens.groupsExt || gSens.noFactorsCsv)) {
    std::cerr << "--sensitivity-groups-ext and --sensitivity-no-factors-csv need --sensitivity-out" << std::endl;
    return 1;
  }

  gRawObs.numThreads = static_cast<int>(optSettings.numThreads);
  if (gRawObs.enabled() && gLc.jointPasses > 0) {
    std::cerr << "--raw-obs: not with --lc-joint-passes, which adds the loop tracks to session_observations.csv"
              << std::endl;
    return 1;
  }

  if (numPasses > 1 && outputsDir.empty()) {
    std::cerr << "--num-passes needs --output-dir" << std::endl;
    return 1;
  }

  std::filesystem::path passInput = filterPathIn;
  // --lc-joint-passes: the loop stage (pose graph only) at the end of pass numPasses, then the joint passes
  const int numJoint = (gLc.jointPasses > 0 && !gLc.tracks.empty()) ? gLc.jointPasses : 0;
  if (gLc.jointPasses > 0 && gLc.tracks.empty()) {
    std::cerr << "--lc-joint-passes needs --lc-tracks" << std::endl;
    return 1;
  }
  if (numJoint > 0) {
    if (outputsDir.empty()) {
      std::cerr << "--lc-joint-passes needs --output-dir" << std::endl;
      return 1;
    }
    gLc.mode = "pg";
    std::cout << fmt::format(
                     "Loop closure with --lc-joint-passes {}: the loop stage corrects only (as --lc-mode pg) at the "
                     "end of pass {}; passes {}-{} carry the loop tracks as ordinary tracks",
                     numJoint,
                     numPasses,
                     numPasses + 1,
                     numPasses + numJoint)
              << std::endl;
  }
  const int totalPasses = numPasses + numJoint;
  for (int pass = 1; pass <= totalPasses; pass++) {
    const bool last = pass == totalPasses;
    gLoopStageThisPass = pass == numPasses;
    const std::filesystem::path passOutput =
        last ? outputsDir : outputsDir / fmt::format("pass{}", pass);
    if (totalPasses > 1) {
      std::cout << fmt::format("=== Pass {} of {} ===", pass, totalPasses) << std::endl;
    }
    gPass = pass;
    gOptimizerCall = 0;
    InitSettings passSettings = initSettings;
    if (passSettings.plsDir.empty()) {
      passSettings.plsDir = filterPathIn.string();
    }
    if (pass < initSettings.skyFromPass) {
      passSettings.skyMinDist = passSettings.skyMinDistOverBaseline = 0.0;
    }
    if (pass > 1) {
      passSettings.pointInitCsv.clear(); // (1211o) --point-init-csv: first pass only, later passes re-triangulate
    }
    visual_inertial_ba::Vec3 earthRate = visual_inertial_ba::Vec3::Zero();
    const int rc =
        runPass(
            passSettings,
            optSettings,
            passInput,
            passOutput,
            pass == 1 ? rigIndexStart : -1, // the next pass's input holds only the rigs of the range
            pass == 1 ? rigIndexEnd : -1,
            last,
            &earthRate);
    if (rc != 0 || last) {
      return rc;
    }
    if (initSettings.earthRateHorizontalStd > 0.0) {
      // the estimate is the next pass's starting value (same prior); its vertical part is the
      // given one
      initSettings.earthRateWorld =
          fmt::format("{:.17g},{:.17g},{:.17g}", earthRate.x(), earthRate.y(), earthRate.z());
      std::cout << fmt::format(
                       "Earth rate: pass {} starts from the estimate of pass {} ({})",
                       pass + 1,
                       pass,
                       initSettings.earthRateWorld)
                << std::endl;
    }
    if (!initSettings.earthRateGps.empty()) {
      // (the next pass aligns its own input to the GPS again; this one's azimuth for its log)
      initSettings.earthRateGpsPrevAzimuthDeg =
          std::atan2(earthRate.y(), earthRate.x()) * 180.0 / M_PI;
    }
    passInput = makeNextPassInput(
        filterPathIn, passOutput, outputsDir / fmt::format("pass{}_input", pass + 1));
    if (numJoint > 0 && pass >= numPasses &&
        !mergeLoopTracksIntoInput(passInput, gLc.baPixelSigma > 0.0 ? gLc.baPixelSigma : gLc.s.pixelSigma)) {
      return 1;
    }
  }

  return 0;
}
