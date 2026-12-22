/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// --sensitivity-out: see SensitivityRun.h and docs/sensitivity.md.

#include <viba/single_session/SensitivityRun.h>

#include <viba/problem/ControlPointPrior.h>
#include <viba/problem/Sensitivity.h>
#include <viba/problem/SingleSessionProblem.h>
#include <viba/single_session/SingleSessionAdapter.h>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace visual_inertial_ba {

namespace {

using sensitivity::FactorEval;
using sensitivity::Linearization;
using small_thing::FactorStoreBase;
using small_thing::Optimizer;
using small_thing::VarBase;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// the group of a store, as the cost histograms classify them (Histograms::show, same order)
std::pair<std::string, std::string> storeGroup(const std::string& name) {
  auto has = [&](const char* s) { return name.find(s) != std::string::npos; };
  if (has("visual_inertial_ba::VisualFactor") ||
      has("visual_inertial_ba::RollingShutterVisualFactor")) {
    return {"visual", "visual factors"};
  }
  if (has("visual_inertial_ba::BaseMapVisualFactor")) {
    return {"base_map", "Base map factors"};
  }
  if (has("visual_inertial_ba::InertialFactor")) {
    return {"main_inertial", "main inertial factors"};
  }
  if (has("visual_inertial_ba::SecondaryImuInertialFactor")) {
    return {"secondary_inertial", "secondary inertial factors"};
  }
  const std::pair<const char*, std::pair<const char*, const char*>> fns[] = {
      {"addImuCalibRWFactor(", {"imu_calib_rw", "IMU calibration random-walk factors"}},
      {"addCamIntrRWFactor(", {"cam_intr_rw", "Cam intrinsics random-walk factors"}},
      {"addImuExtrRWFactor(", {"imu_extr_rw", "IMU extrinsics random-walk factors"}},
      {"addCamExtrRWFactor(", {"cam_extr_rw", "Cam extrinsics random-walk factors"}},
      {"addOmegaPriorFactor(", {"omega_priors", "omega priors"}},
      {"addImuPrior(", {"imu_calib_fprio", "IMU calibration factory-calib prior factors"}},
      {"addCamIntrinsicsPrior(", {"cam_intr_fprio", "Cam intrinsics factory-calib prior factors"}},
      {"addImuExtrinsicsPrior(", {"imu_extr_fprio", "IMU extrinsics factory-calib prior factors"}},
      {"addCamExtrinsicsPrior(", {"cam_extr_fprio", "Cam extrinsics factory-calib prior factors"}},
      {"addControlPointPrior(", {"control_point_priors", "control-point priors"}},
  };
  for (const auto& [fn, g] : fns) {
    if (name.find(std::string("visual_inertial_ba::SingleSessionProblem::") + fn) !=
        std::string::npos) {
      return {g.first, g.second};
    }
  }
  // not in the histograms: the enclosing function, as --dump-factor-costs names it
  std::string kind = "other";
  const auto p = name.find("SingleSessionProblem::");
  if (p != std::string::npos) {
    const auto q = name.find('(', p);
    kind = name.substr(p + 22, q == std::string::npos ? std::string::npos : q - p - 22);
  }
  std::string slug = "other_";
  for (const char c : kind) {
    slug += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
  }
  return {slug, kind + " (not in the cost histograms)"};
}

// ---- functionals
// linear ones: f(dx) = sum over the key rigs of wpsi_j * (rotation about world z) + wp_j . (position
// change), both in the world frame; control-point ones: E = sum over the control-point landmarks
// of |p - x_survey|^2 on the surveyed axes [m^2]
struct Tag {
  int64_t track = -1;
  int64_t pointId = 0;
  std::string name;
  int ordinal = 0; // 1-based, order of first appearance of the name in the control-point file
  Vec3 xyz = Vec3::Zero();
  bool axis[3] = {false, false, false};
};

struct Functional {
  std::string name, unit, what;
  bool linear = true;
  std::vector<double> wpsi; // per sorted key rig
  std::vector<Vec3> wp;
  int parity = 0; // control points: 0 all, 1 odd tag ordinal, 2 even
  bool horizontal = false;
  Eigen::VectorXd grad; // solver order
};

bool inFunctional(const Tag& t, const Functional& f) {
  return f.parity == 0 || (f.parity == 1) == (t.ordinal % 2 == 1);
}

double evalE(const SingleSessionProblem& problem, const std::vector<Tag>& tags, const Functional& f) {
  double e = 0.0;
  for (const auto& t : tags) {
    if (!inFunctional(t, f)) {
      continue;
    }
    const Vec3 p = problem.pointTrack_world(t.track);
    for (int k = 0; k < (f.horizontal ? 2 : 3); k++) {
      if (t.axis[k]) {
        e += (p[k] - t.xyz[k]) * (p[k] - t.xyz[k]);
      }
    }
  }
  return e;
}

int numAxes(const std::vector<Tag>& tags, const Functional& f) {
  int n = 0;
  for (const auto& t : tags) {
    if (inFunctional(t, f)) {
      for (int k = 0; k < (f.horizontal ? 2 : 3); k++) {
        n += t.axis[k];
      }
    }
  }
  return n;
}

// least-squares slope of the heading against time over the rigs with lo <= t < hi
void yawSlopeWeights(const std::vector<double>& t, double lo, double hi, std::vector<double>& w) {
  w.assign(t.size(), 0.0);
  double mean = 0.0;
  int n = 0;
  for (const double ti : t) {
    if (ti >= lo && ti < hi) {
      mean += ti;
      n++;
    }
  }
  if (n < 2) {
    return;
  }
  mean /= n;
  double ss = 0.0;
  for (const double ti : t) {
    if (ti >= lo && ti < hi) {
      ss += (ti - mean) * (ti - mean);
    }
  }
  for (size_t j = 0; j < t.size(); j++) {
    if (t[j] >= lo && t[j] < hi) {
      w[j] = (t[j] - mean) / ss;
    }
  }
}

struct Group {
  std::string slug, label;
  int64_t n = 0;
  double cost = 0.0;
  Eigen::VectorXd g;
};

// what the variables of a factor are (store->costVar, constant ones included)
struct VarMaps {
  std::unordered_map<const VarBase*, int64_t> rig, track;
  std::unordered_map<const VarBase*, int> cam, imu;
  std::unordered_map<const VarBase*, int64_t> calibTimeUs;
};

struct FactorMeta {
  std::vector<int64_t> rigs;
  int64_t track = -1;
  int cam = -1, imu = -1, imuFromExtr = -1;
  std::vector<int64_t> calibTimesUs;
};

FactorMeta factorMeta(const VarMaps& m, const FactorStoreBase* store, int64_t k) {
  FactorMeta r;
  for (int v = 0;; v++) {
    const VarBase* var = store->costVar(k, v);
    if (!var) {
      break;
    }
    if (auto it = m.rig.find(var); it != m.rig.end()) {
      if (std::find(r.rigs.begin(), r.rigs.end(), it->second) == r.rigs.end()) {
        r.rigs.push_back(it->second);
      }
    } else if (auto it2 = m.track.find(var); it2 != m.track.end()) {
      r.track = it2->second;
    } else if (auto it3 = m.cam.find(var); it3 != m.cam.end()) {
      r.cam = it3->second;
    } else if (auto it4 = m.imu.find(var); it4 != m.imu.end()) {
      r.imu = it4->second;
    }
    if (auto it5 = m.calibTimeUs.find(var); it5 != m.calibTimeUs.end()) {
      r.calibTimesUs.push_back(it5->second);
    }
  }
  return r;
}

std::string slugFile(const std::string& slug) {
  return slug;
}

// [--sensitivity-groups-ext] names of the whitened rows of the calibration walks and priors
std::string imuCalibRowName(const imu_types::ImuCalibrationJacobianIndices& j, int r) {
  const std::pair<int, std::pair<int, const char*>> parts[] = {
      {j.gyroBiasIdx(), {3, "gyro_bias"}},
      {j.accelBiasIdx(), {3, "accel_bias"}},
      {j.gyroScaleIdx(), {3, "gyro_scale"}},
      {j.accelScaleIdx(), {3, "accel_scale"}},
      {j.gyroNonorthIdx(), {6, "gyro_nonorth"}},
      {j.accelNonorthIdx(), {3, "accel_nonorth"}},
      {j.referenceImuTimeOffsetIdx(), {1, "ref_time_offset"}},
      {j.gyroAccelTimeOffsetIdx(), {1, "gyro_accel_time_offset"}},
      {j.gyroGSensitivityIdx(), {9, "gyro_g_sensitivity"}},
      {j.accelAxesOffsetIdx(), {6, "accel_axes_offset"}},
      {j.gyroNonLinearityIdx(), {3 * j.gyroNonLinearityOrds(), "gyro_nonlin"}},
      {j.accelNonLinearityIdx(), {3 * j.accelNonLinearityOrds(), "accel_nonlin"}},
  };
  for (const auto& [idx, p] : parts) {
    if (idx >= 0 && r >= idx && r < idx + p.first) {
      const int k = r - idx;
      if (p.first == 3) {
        return fmt::format("{}_{}", p.second, "xyz"[k]);
      }
      if (p.first == 1) {
        return p.second;
      }
      return fmt::format("{}_{}", p.second, k);
    }
  }
  return fmt::format("r{}", r);
}

std::string camIntrRowName(const CameraModelParam& c, int r) {
  const int nProj = c.model.numProjectionParameters();
  const int nIntr = c.model.numParameters();
  const int nFocal = nProj - 2;
  if (r < nFocal) {
    return nFocal == 1 ? std::string("focal") : fmt::format("focal_{}", "xy"[std::min(r, 1)]);
  }
  if (r < nProj) {
    return r == nFocal ? "cx" : "cy";
  }
  if (r < nIntr) {
    const int k = r - nProj;
    using MT = calibration::CameraProjection::ModelType;
    const auto m = c.model.modelName();
    if (m == MT::Fisheye624 || m == MT::Fisheye62) {
      if (k < 6) {
        return fmt::format("k{}", k);
      }
      if (k < 8) {
        return fmt::format("p{}", k - 6);
      }
      return fmt::format("s{}", k - 8);
    }
    return fmt::format("dist{}", k);
  }
  int t = nIntr;
  if (c.estimateReadoutTime) {
    if (r == t) {
      return "readout_time";
    }
    t++;
  }
  if (c.estimateTimeOffset && r == t) {
    return "time_offset";
  }
  return fmt::format("r{}", r);
}

// the tangent of an SE3 (Sophus log: translation part first, then rotation)
std::string se3RowName(int r) {
  if (r < 6) {
    return fmt::format("{}_{}", r < 3 ? "tr" : "rot", "xyz"[r % 3]);
  }
  return fmt::format("r{}", r);
}

} // namespace

bool runSensitivity(
    SingleSessionProblem& problem,
    SingleSessionAdapter& adapter,
    Optimizer& opt,
    const Optimizer::Settings& passSettings,
    const SensitivityRunOptions& o,
    const std::function<void()>& refresh,
    const std::function<void(const Optimizer::Settings&)>& optimize) {
  namespace fs = std::filesystem;
  const auto tStart = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  };
  const fs::path dir(o.outDir);
  fs::create_directories(dir);
  if (o.hessian != "gn" && o.hessian != "exact" && o.hessian != "robust") {
    std::cerr << "--sensitivity-hessian: exact or gn, not " << o.hessian << std::endl;
    return false;
  }
  const bool exactH = o.hessian != "gn";
  const char* hessName = exactH ? "exact" : "gn";
  const char* otherName = exactH ? "gn" : "exact";
  std::string gauge = o.gauge;
  if (gauge == "auto") {
    gauge = o.hasControlPoints ? "none" : o.yawObservable ? "pos" : "posyaw";
  }
  if (gauge != "none" && gauge != "pos" && gauge != "posyaw") {
    std::cerr << "--sensitivity-gauge: auto, none, pos or posyaw, not " << o.gauge << std::endl;
    return false;
  }

  // ---- the control points (optional)
  std::vector<Tag> tags;
  {
    std::map<std::string, int> ordinalOf;
    for (const auto& cp : adapter.controlPoints()) {
      if (ordinalOf.count(cp.name) == 0) {
        const int next = int(ordinalOf.size()) + 1;
        ordinalOf[cp.name] = next;
      }
      if (cp.varIndex < 0) {
        continue;
      }
      Tag t;
      t.track = cp.varIndex;
      t.pointId = cp.pointId;
      t.name = cp.name;
      t.ordinal = ordinalOf[cp.name];
      for (int k = 0; k < 3; k++) {
        t.axis[k] = ControlPointPrior::axisActive(cp.xyz[k], cp.sigma[k]);
        t.xyz[k] = t.axis[k] ? cp.xyz[k] : 0.0;
      }
      if (problem.pointTrack_host(t.track).rigIndex >= 0) {
        std::cerr << "Sensitivity: control-point landmark " << t.track
                  << " is not in world coordinates" << std::endl;
        return false;
      }
      tags.push_back(t);
    }
  }
  std::unordered_map<int64_t, int> tagOfTrack; // track -> ordinal
  for (const auto& t : tags) {
    tagOfTrack[t.track] = t.ordinal;
  }

  // ---- the state the optimizer linearizes at (knots put into the trajectory: 0 / 1)
  refresh();

  // ---- variable maps
  VarMaps vm;
  for (const auto& [r, rig] : problem.inertialPoses()) {
    vm.rig[&rig.T_bodyImu_world] = r;
    vm.rig[&rig.vel_world] = r;
    vm.rig[&rig.omega] = r;
  }
  for (int64_t k = 0; k < problem.numPointTrackVariables(); k++) {
    vm.track[&problem.pointTrack(k)] = k;
  }
  for (int64_t i = 0; i < problem.numCameraModelVariables(); i++) {
    const auto& v = problem.cameraModel_at(i);
    vm.cam[&v.var] = v.sensorIndex;
    vm.calibTimeUs[&v.var] = v.averageTimestampUs;
  }
  for (int64_t i = 0; i < problem.numCameraExtrinsicsVariables(); i++) {
    const auto& v = problem.T_Cam_BodyImu_at(i);
    vm.cam[&v.var] = v.sensorIndex;
    vm.calibTimeUs[&v.var] = v.averageTimestampUs;
  }
  for (int64_t i = 0; i < problem.numImuCalibVariables(); i++) {
    const auto& v = problem.imuCalib_at(int(i));
    vm.imu[&v.var] = v.sensorIndex;
    vm.calibTimeUs[&v.var] = v.averageTimestampUs;
  }
  for (int64_t i = 0; i < problem.numImuExtrinsicsVariables(); i++) {
    const auto& v = problem.T_Imu_BodyImu_at(i);
    vm.imu[&v.var] = v.sensorIndex;
    vm.calibTimeUs[&v.var] = v.averageTimestampUs;
  }
  const std::vector<int64_t> rigsSorted = problem.sortedRigIndices();
  const int64_t numRigs = int64_t(rigsSorted.size());
  auto rigTimeS = [&](int64_t rig) {
    return rig >= 0 ? problem.inertialPose(rig).timestampUs * 1e-6 : kNaN;
  };
  std::vector<double> rigT(numRigs);
  std::vector<Vec3> rigP(numRigs);
  for (int64_t j = 0; j < numRigs; j++) {
    rigT[j] = rigTimeS(rigsSorted[j]);
    rigP[j] = problem.inertialPose(rigsSorted[j]).T_bodyImu_world.value.inverse().translation();
  }

  // ---- the functionals
  std::vector<Functional> funs;
  {
    const double t0 = rigT.front(), t1 = rigT.back(), tm = 0.5 * (t0 + t1);
    const double inf = std::numeric_limits<double>::infinity();
    const std::array<std::tuple<const char*, double, double, const char*>, 3> yaws = {{
        {"yawrate", -inf, inf, "slope of the least-squares line of the key rigs' heading (rotation about world z) against time"},
        {"yawrate_h1", -inf, tm, "the same over the first half of the recording"},
        {"yawrate_h2", tm, inf, "the same over the second half"},
    }};
    for (const auto& [name, lo, hi, what] : yaws) {
      Functional f;
      f.name = name;
      f.unit = "rad/s";
      f.what = what;
      yawSlopeWeights(rigT, lo, hi, f.wpsi);
      f.wp.assign(numRigs, Vec3::Zero());
      funs.push_back(std::move(f));
    }
    Functional f;
    f.name = "scale";
    f.unit = "1";
    f.what = "similarity scale of the horizontal position change about the centroid, sum (p - p_c).dp / sum |p - p_c|^2";
    f.wpsi.assign(numRigs, 0.0);
    f.wp.assign(numRigs, Vec3::Zero());
    Vec3 pc = Vec3::Zero();
    for (const auto& p : rigP) {
      pc += p;
    }
    pc /= double(numRigs);
    double den = 0.0;
    for (int64_t j = 0; j < numRigs; j++) {
      const Vec3 d(rigP[j].x() - pc.x(), rigP[j].y() - pc.y(), 0.0);
      f.wp[j] = d;
      den += d.squaredNorm();
    }
    for (auto& w : f.wp) {
      w /= den;
    }
    funs.push_back(std::move(f));
  }
  const int numLinear = int(funs.size());
  if (!tags.empty()) {
    const std::array<std::tuple<const char*, int, bool>, 6> cps = {{
        {"all", 0, false},
        {"odd", 1, false},
        {"even", 2, false},
        {"allh", 0, true},
        {"oddh", 1, true},
        {"evenh", 2, true},
    }};
    for (const auto& [name, parity, horizontal] : cps) {
      Functional f;
      f.name = name;
      f.unit = "m^2";
      f.what = fmt::format(
          "sum over the {} control-point landmarks of |p - x_survey|^2 on the surveyed {}axes",
          parity == 0 ? "" : parity == 1 ? "odd" : "even",
          horizontal ? "horizontal " : "");
      f.linear = false;
      f.parity = parity;
      f.horizontal = horizontal;
      funs.push_back(std::move(f));
    }
  }
  const int nF = int(funs.size());

  // ---- loss of the visual factors (zones of the Huber kernel, whitened units)
  const auto& loss = problem.reprojErrorLoss();
  const bool cauchy = loss.cauchy;
  const double lossA = loss.a, lossK = std::sqrt(loss.k2);
  auto zoneOf = [&](double s) -> const char* {
    if (cauchy) {
      return "all";
    }
    const double r = std::sqrt(s);
    return r <= lossA ? "in" : r <= lossK ? "tail" : "out";
  };

  // ---- linearization options: knots held, gauge anchor on the first free key rig
  sensitivity::Options so;
  so.hessian = exactH ? sensitivity::HessianKind::Robust
                                     : sensitivity::HessianKind::GaussNewton;
  so.damping = o.damping;
  so.numThreads = std::max(1u, passSettings.numThreads);
  so.eliminationOrder = passSettings.eliminationOrder;
  so.heldConstant = problem.knotVariables();
  so.anchorScale = o.anchorScale;
  int64_t anchorRig = -1;
  if (gauge != "none") {
    for (const int64_t r : rigsSorted) {
      const auto& var = problem.inertialPose(r).T_bodyImu_world;
      if (!var.isSetToConstant()) {
        anchorRig = r;
        break;
      }
    }
    if (anchorRig >= 0) {
      const auto& var = problem.inertialPose(anchorRig).T_bodyImu_world;
      const Mat33 R_bw = var.value.so3().matrix();
      sensitivity::Options::Anchor an;
      an.var = &var;
      an.A = Eigen::MatrixXd::Zero(gauge == "posyaw" ? 4 : 3, 6);
      an.A.block<3, 3>(0, 0).setIdentity(); // the position (dp = -R_wb d_trans)
      if (gauge == "posyaw") {
        an.A.block<1, 3>(3, 3) = (R_bw * Vec3::UnitZ()).transpose(); // rotation about world z
      }
      so.anchors.push_back(an);
    }
  }
  std::cout << fmt::format(
                   "Sensitivity: linearizing ({} Hessian, {} knot variables held, gauge {}{}) and factorizing...",
                   exactH ? "exact-kernel" : "Gauss-Newton",
                   so.heldConstant.size(),
                   gauge,
                   anchorRig >= 0 ? fmt::format(" at key rig {}", anchorRig) : std::string())
            << std::endl;
  auto lin = std::make_unique<Linearization>(opt, so);
  const auto& acc = lin->accessor();
  const int64_t order = lin->order();
  std::cout << fmt::format(
                   "Sensitivity: {} (damping {:g}), {:.1f} s", lin->report(), lin->dampingUsed(), elapsed())
            << std::endl;

  // gradients of the functionals in the solver order
  std::vector<int64_t> rigStart(numRigs, -1);
  std::vector<Mat33> rigRwb(numRigs);
  for (int64_t j = 0; j < numRigs; j++) {
    const auto& var = problem.inertialPose(rigsSorted[j]).T_bodyImu_world;
    rigStart[j] = var.index >= 0 ? acc.paramStart(var.index) : -1;
    rigRwb[j] = var.value.so3().inverse().matrix();
  }
  for (auto& f : funs) {
    f.grad = Eigen::VectorXd::Zero(order);
    if (f.linear) {
      for (int64_t j = 0; j < numRigs; j++) {
        if (rigStart[j] < 0) {
          continue;
        }
        const Mat33 R_bw = rigRwb[j].transpose();
        f.grad.segment<3>(rigStart[j]) -= R_bw * f.wp[j];
        f.grad.segment<3>(rigStart[j] + 3) -= f.wpsi[j] * (R_bw * Vec3::UnitZ());
      }
    } else {
      for (const auto& t : tags) {
        const auto& var = problem.pointTrack(t.track);
        if (!inFunctional(t, f) || var.index < 0) {
          continue;
        }
        const Vec3 p = var.value;
        const int64_t start = acc.paramStart(var.index);
        for (int k = 0; k < (f.horizontal ? 2 : 3); k++) {
          if (t.axis[k]) {
            f.grad[start + k] += 2.0 * (p[k] - t.xyz[k]);
          }
        }
      }
    }
    lin->project(f.grad);
  }

  // per key rig: position and rotation deltas in the world frame (T_bodyImu_world is moved by
  // exp(d) T: the body position by -R_wb d_trans, the attitude by the world vector -R_wb d_rot)
  auto rigDeltaJ = [&](const Eigen::VectorXd& v, int64_t j, Vec3& dp, Vec3& dth) {
    if (rigStart[j] < 0) {
      dp.setZero();
      dth.setZero();
      return;
    }
    dp = -rigRwb[j] * v.segment<3>(rigStart[j]);
    dth = -rigRwb[j] * v.segment<3>(rigStart[j] + 3);
  };
  auto linearValue = [&](const Functional& f, const std::vector<Vec3>& dp, const std::vector<Vec3>& dth) {
    double s = 0.0;
    for (int64_t j = 0; j < numRigs; j++) {
      s += f.wpsi[j] * dth[j].z() + f.wp[j].dot(dp[j]);
    }
    return s;
  };

  // ---- sweep 1: groups, their gradients, track statistics
  std::vector<Group> groups;
  std::map<std::string, int> groupIdx;
  auto groupId = [&](const std::string& slug, const std::string& label) {
    auto it = groupIdx.find(slug);
    if (it != groupIdx.end()) {
      return it->second;
    }
    const int id = int(groups.size());
    groups.push_back({slug, label, 0, 0.0, Eigen::VectorXd::Zero(order)});
    groupIdx[slug] = id;
    return id;
  };
  std::unordered_map<const FactorStoreBase*, std::pair<std::string, std::string>> groupOfStore;
  std::unordered_map<const FactorStoreBase*, int> storeIndex;
  std::vector<std::pair<std::string, int64_t>> storeList;
  for (const auto& [_, store] : opt.factorStores.stores) {
    if (store->role() == FactorStoreBase::kRoleNormal) {
      groupOfStore[store.get()] = storeGroup(store->name());
      storeIndex[store.get()] = int(storeList.size());
      storeList.emplace_back(store->name(), store->numCosts());
    }
  }
  const int64_t numTracks = problem.numPointTrackVariables();
  // input point_id of every track (session_observations.csv), for factors.csv
  const std::vector<int64_t> trackPointId = adapter.pointTrackInputIds();
  std::vector<int> trackLen(numTracks, 0);
  std::vector<double> trackT0(numTracks, std::numeric_limits<double>::infinity()),
      trackT1(numTracks, -std::numeric_limits<double>::infinity());

  struct Membership {
    int ids[6];
    int n = 0;
  };
  auto memberships = [&](const FactorEval& e, const FactorMeta& meta) {
    Membership m;
    const auto& sg = groupOfStore.at(e.store);
    m.ids[m.n++] = groupId(sg.first, sg.second);
    if (sg.first == "visual") {
      const char* z = zoneOf(e.s);
      const int cam = meta.cam;
      m.ids[m.n++] = groupId(fmt::format("visual_cam{}", cam), fmt::format("visual factors, camera {}", cam));
      m.ids[m.n++] = groupId(
          fmt::format("visual_cam{}_{}", cam, z),
          fmt::format("visual factors, camera {}, kernel zone '{}'", cam, z));
      m.ids[m.n++] =
          groupId(fmt::format("visual_{}", z), fmt::format("visual factors, kernel zone '{}'", z));
      if (meta.track >= 0 && tagOfTrack.count(meta.track)) {
        m.ids[m.n++] = groupId("visual_tags", "visual factors of the control-point landmarks");
      }
    } else if (sg.first == "main_inertial" || sg.first == "secondary_inertial") {
      m.ids[m.n++] = groupId("inertial", "main and secondary inertial factors");
    }
    return m;
  };
  Eigen::VectorXd gSum = Eigen::VectorXd::Zero(order); // sum over the store groups
  double costSum = 0.0;
  int64_t numFactors = 0, numFailing = 0;
  lin->forEachFactor([&](const FactorEval& e) {
    numFactors++;
    if (!e.ok) {
      numFailing++;
      return;
    }
    const FactorMeta meta = factorMeta(vm, e.store, e.k);
    const Membership m = memberships(e, meta);
    const double cost = 0.5 * e.rho;
    costSum += cost;
    for (int q = 0; q < m.n; q++) {
      auto& g = groups[m.ids[q]];
      g.n++;
      g.cost += cost;
      if (e.rho1 != 0.0) {
        e.addTo(g.g, e.rho1);
      }
    }
    if (e.rho1 != 0.0) {
      e.addTo(gSum, e.rho1);
    }
    if (groupOfStore.at(e.store).first == "visual" && meta.track >= 0) {
      trackLen[meta.track]++;
      int64_t rig = meta.rigs.empty() ? -1 : meta.rigs[0];
      const int64_t host = problem.pointTrack_host(meta.track).rigIndex;
      if (meta.rigs.size() > 1 && rig == host) {
        rig = meta.rigs[1];
      }
      if (rig < 0) {
        rig = host;
      }
      const double t = rigTimeS(rig);
      trackT0[meta.track] = std::min(trackT0[meta.track], t);
      trackT1[meta.track] = std::max(trackT1[meta.track], t);
    }
  });
  const double gHeldNorm = (gSum - [&] {
                             Eigen::VectorXd p = gSum;
                             lin->project(p);
                             return p;
                           }())
                               .norm();
  lin->project(gSum);
  for (auto& gr : groups) {
    lin->project(gr.g);
  }
  std::cout << fmt::format(
                   "Sensitivity: {} factors ({} failing), {} groups, {:.1f} s",
                   numFactors,
                   numFailing,
                   groups.size(),
                   elapsed())
            << std::endl;

  // ---- right-hand sides: grad f, the group gradients, the total gradient
  std::vector<Eigen::VectorXd> rhs;
  for (const auto& f : funs) {
    rhs.push_back(f.grad);
  }
  std::vector<int> groupRhs(groups.size(), -1);
  for (size_t q = 0; q < groups.size(); q++) {
    if (groups[q].g.squaredNorm() > 0.0) {
      groupRhs[q] = int(rhs.size());
      rhs.push_back(groups[q].g);
    }
  }
  const int remainingRhs = int(rhs.size());
  rhs.push_back(lin->gradient());
  std::vector<double> residuals;
  int refinements = 0;
  std::cout << fmt::format("Sensitivity: solving {} right-hand sides...", rhs.size()) << std::endl;
  std::vector<Eigen::VectorXd> sol = lin->solve(rhs, &residuals, &refinements);
  // lambda_f = H^-1 grad f; dx_k = -H^-1 g_k (response to d log(weight of group k)); remaining
  // Gauss-Newton step -H^-1 g
  for (size_t j = nF; j < sol.size(); j++) {
    sol[j] = -sol[j];
  }
  double maxRes = 0.0;
  for (const double r : residuals) {
    maxRes = std::max(maxRes, r);
  }
  std::cout << fmt::format(
                   "Sensitivity: solved, {} refinement sweeps, largest relative residual {:.2e}, {:.1f} s",
                   refinements,
                   maxRes,
                   elapsed())
            << std::endl;

  // df / d log(weight of group q) = -lambda_f^T g_q (= grad f . dx_q)
  std::vector<std::vector<double>> dF(groups.size(), std::vector<double>(nF, 0.0));
  for (size_t q = 0; q < groups.size(); q++) {
    for (int f = 0; f < nF; f++) {
      dF[q][f] = -sol[f].dot(groups[q].g);
    }
  }

  auto writeRigFile = [&](const fs::path& path, const Eigen::VectorXd& v, const std::string& what) {
    std::ofstream out(path);
    out << "# " << what << "\n";
    out << "rig,t_s,px,py,pz,dpx,dpy,dpz,dthx,dthy,dthz\n";
    Vec3 dp, dth;
    for (int64_t j = 0; j < numRigs; j++) {
      rigDeltaJ(v, j, dp, dth);
      out << fmt::format(
          "{},{:.6f},{:.4f},{:.4f},{:.4f},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g}\n",
          rigsSorted[j],
          rigT[j],
          rigP[j].x(),
          rigP[j].y(),
          rigP[j].z(),
          dp.x(),
          dp.y(),
          dp.z(),
          dth.x(),
          dth.y(),
          dth.z());
    }
  };
  auto rigStats = [&](const Eigen::VectorXd& v) {
    double s2 = 0.0, mx = 0.0, r2 = 0.0, rmx = 0.0;
    Vec3 dp, dth;
    for (int64_t j = 0; j < numRigs; j++) {
      rigDeltaJ(v, j, dp, dth);
      s2 += dp.squaredNorm();
      mx = std::max(mx, dp.norm());
      r2 += dth.squaredNorm();
      rmx = std::max(rmx, dth.norm());
    }
    const double n = std::max<double>(1.0, double(numRigs));
    return std::array<double, 4>{std::sqrt(s2 / n), mx, std::sqrt(r2 / n), rmx};
  };
  auto rigDeltas = [&](const Eigen::VectorXd& v, std::vector<Vec3>& dp, std::vector<Vec3>& dth) {
    dp.resize(numRigs);
    dth.resize(numRigs);
    for (int64_t j = 0; j < numRigs; j++) {
      rigDeltaJ(v, j, dp[j], dth[j]);
    }
  };

  // ---- outputs: vectors per key rig, the response of the control-point landmarks
  std::ofstream tagResp;
  if (!tags.empty()) {
    tagResp.open(dir / "tags_response.csv");
    tagResp << "vector,track,ordinal,name,dx,dy,dz\n";
  }
  auto writeTagResponse = [&](const std::string& name, const Eigen::VectorXd& v) {
    for (const auto& t : tags) {
      const auto& var = problem.pointTrack(t.track);
      if (var.index < 0) {
        continue;
      }
      const Vec3 d = v.segment<3>(acc.paramStart(var.index));
      tagResp << fmt::format(
          "{},{},{},{},{:.6g},{:.6g},{:.6g}\n", name, t.track, t.ordinal, t.name, d.x(), d.y(), d.z());
    }
  };
  for (int f = 0; f < nF; f++) {
    const std::string name = "lambda_" + funs[f].name;
    writeRigFile(
        dir / (name + ".csv"),
        sol[f],
        fmt::format("lambda = H^-1 grad f, f = {} [{}]: {}; per key rig in the world frame", funs[f].name, funs[f].unit, funs[f].what));
    writeTagResponse(name, sol[f]);
  }
  for (size_t q = 0; q < groups.size(); q++) {
    if (groupRhs[q] < 0) {
      continue;
    }
    const std::string name = "dx_" + slugFile(groups[q].slug);
    writeRigFile(
        dir / (name + ".csv"),
        sol[groupRhs[q]],
        fmt::format(
            "dx = -H^-1 g_k: response of the estimate to d log(weight) of the group '{}' [m, rad per unit log-weight]",
            groups[q].label));
    writeTagResponse(name, sol[groupRhs[q]]);
  }
  writeRigFile(
      dir / "dx_remaining.csv",
      sol[remainingRhs],
      "remaining Gauss-Newton step -H^-1 g at the final values (how far from converged) [m, rad]");
  writeTagResponse("dx_remaining", sol[remainingRhs]);
  if (tagResp.is_open()) {
    tagResp.close();
  }

  // values of the control-point functionals; every functional's first-order change along the
  // remaining step
  std::vector<double> Fval(nF, kNaN), dFRemaining(nF, 0.0);
  for (int f = 0; f < nF; f++) {
    if (!funs[f].linear) {
      Fval[f] = evalE(problem, tags, funs[f]);
    }
    dFRemaining[f] = rhs[f].dot(sol[remainingRhs]);
  }

  {
    std::ofstream out(dir / "groups.csv");
    out << "group,label,n,cost,grad_norm,dx_rig_pos_rms_m,dx_rig_pos_max_m,dx_rig_rot_rms_rad,dx_rig_rot_max_rad";
    for (const auto& f : funs) {
      out << ",dF_" << f.name;
    }
    out << "\n";
    for (size_t q = 0; q < groups.size(); q++) {
      const auto st = groupRhs[q] >= 0 ? rigStats(sol[groupRhs[q]]) : std::array<double, 4>{0.0, 0.0, 0.0, 0.0};
      out << fmt::format(
          "{},\"{}\",{},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g}",
          groups[q].slug,
          groups[q].label,
          groups[q].n,
          groups[q].cost,
          groups[q].g.norm(),
          st[0],
          st[1],
          st[2],
          st[3]);
      for (int f = 0; f < nF; f++) {
        out << fmt::format(",{:.6g}", dF[q][f]);
      }
      out << "\n";
    }
  }
  {
    std::ofstream out(dir / "stores.csv");
    out << "store,group,n,name\n";
    std::vector<std::string> groupOfIndex(storeList.size());
    for (const auto& [store, idx] : storeIndex) {
      groupOfIndex[idx] = groupOfStore.at(store).first;
    }
    for (size_t i = 0; i < storeList.size(); i++) {
      std::string name = storeList[i].first;
      std::replace(name.begin(), name.end(), '"', '\'');
      out << fmt::format("{},{},{},\"{}\"\n", i, groupOfIndex[i], storeList[i].second, name);
    }
  }
  if (!tags.empty()) {
    std::ofstream out(dir / "tags.csv");
    out << "track,point_id,name,ordinal,parity,x,y,z,px,py,pz,n_obs\n";
    for (const auto& t : tags) {
      const Vec3 p = problem.pointTrack_world(t.track);
      out << fmt::format(
          "{},{},{},{},{},{:.6f},{:.6f},{},{:.6f},{:.6f},{:.6f},{}\n",
          t.track,
          t.pointId,
          t.name,
          t.ordinal,
          t.ordinal % 2 == 1 ? "odd" : "even",
          t.xyz.x(),
          t.xyz.y(),
          t.axis[2] ? fmt::format("{:.6f}", t.xyz.z()) : std::string("nan"),
          p.x(),
          p.y(),
          p.z(),
          trackLen[t.track]);
    }
  }

  // ---- sweep 2: factors.csv
  std::vector<double> checkVisual(nF, 0.0);
  int64_t visMatched = 0, visUnmatched = 0, visAmbiguous = 0;
  // self-check of the influence vectors per group: sum_c r_c u_c against gl_f (rounding only),
  // the raw split per inertial block against gl_f_b (different splits of the same sum: A is lower
  // triangular, not block diagonal), and A r against the whitened error
  struct UCheck {
    int64_t n = 0, nNoRaw = 0;
    double maxRel = 0.0; // max |sum r u - gl| / sum |r_c u_c|
    double maxAbs = 0.0; // max |sum r u - gl|
    double maxGl = 0.0; // max |gl|
    double maxRelBlock = 0.0; // max |sum_{c in b} r_c u_c - gl_b| / sum |r_c u_c|
    double maxWhite = 0.0; // max |A r - A e| / |A e|
  };
  std::map<std::string, UCheck> uCheck;
  // ---- --sensitivity-groups-ext: accumulators (docs/sensitivity.md)
  const bool ext = o.groupsExt;
  struct ExtVis { // per (kind or -2: tags, camera)
    int64_t n = 0;
    double cost = 0.0, rho1 = 0.0;
    std::vector<double> dw, ds, dl; // d / d log weight, log sigma, log loss scale
  };
  struct ExtImu { // per (0 main / 1 secondary, IMU index)
    int64_t n = 0;
    double cost = 0.0, rho1 = 0.0;
    double blockCost[3] = {0.0, 0.0, 0.0};
    std::vector<double> dBlock[3]; // d / d log weight of the rot / vel / pos rows
    std::vector<double> dChain[4]; // d / d log g, log a, log rotFloor, log posFloor
    std::vector<double> chainRef[2]; // 2 sum (p + q) over the rot rows and over the vel + pos rows (check)
    int64_t nChain = 0, nNoChain = 0; // factors with / without the chain (diagonal mode, two rigs)
    int64_t nWNotDiag = 0; // diagonal mode: W not diag(sigma^-2) / infl^2
    double maxWRel = 0.0;
    std::map<double, int64_t> infl; // diagonal mode: inflation of the sigmas (W = diag(sigma^-2) / infl^2)
  };
  struct ExtStoreRow {
    bool any = false;
    double cost = 0.0; // 1/2 sum of the squared whitened row
    std::vector<double> d;
  };
  struct ExtStore { // per (store group, sensor)
    int64_t n = 0;
    double cost = 0.0, rho1 = 0.0;
    bool nondiag = false;
    std::vector<ExtStoreRow> rows;
  };
  std::map<std::pair<int, int>, ExtVis> extVis;
  std::map<std::pair<int, int>, ExtImu> extImu;
  std::map<std::pair<std::string, std::string>, ExtStore> extStore;
  std::unordered_map<const FactorStoreBase*, bool> storeNondiagByName;
  int64_t extVisNoObs = 0, extVisNoLoss = 0, extVisLossMismatch = 0;
  double extVisLossMaxRel = 0.0;
  std::map<int, std::optional<InertialDiagSigmas>> diagOfImu;
  auto zeros = [&]() { return std::vector<double>(nF, 0.0); };
  Eigen::MatrixXd Wext;
  // one factor's contributions (jvs[f] = A J lambda_f, ul[f] = (A e) . jvs[f]): with p_r = rho1 (Ae)_r
  // (AJ lambda_f)_r the split of gl_f over the whitened rows and q_r = rho2 (Ae)_r^2 ul_f, scaling the
  // precision of row r by e^c moves f by -c (p_r + q_r); scaling the cost by e^theta moves it by -gl_f
  auto extFactor = [&](const FactorEval& e,
                       const FactorMeta& meta,
                       const std::string& group,
                       bool visual,
                       int rows,
                       int tag,
                       const SingleSessionAdapter::VisualObservation* ob,
                       const std::vector<Eigen::VectorXd>& jvs,
                       const std::vector<double>& ul) {
    const double cost = 0.5 * e.rho;
    if (visual) {
      const int key = tag > 0 ? -2 : (ob ? ob->kind : -1);
      auto& a = extVis[{key, meta.cam}];
      if (a.dw.empty()) {
        a.dw = zeros();
        a.ds = zeros();
        a.dl = zeros();
      }
      a.n++;
      a.cost += cost;
      a.rho1 += e.rho1;
      if (!ob) {
        extVisNoObs++;
      }
      const SoftLossType* loss = ob ? ob->loss : nullptr;
      if (!loss) {
        extVisNoLoss++;
        loss = &problem.reprojErrorLoss();
      }
      // the loss's unit-weight rho'(s) and d rho' / d log(scale) (Cauchy: scale b, rho' = w / (1 + s / b^2);
      // Huber with cutoff: radius and cutoff scaled together, rho' = w a / r in the tail, the cutoff's
      // shell term left out)
      double unit = 1.0, drho1 = 0.0;
      if (loss->cauchy) {
        unit = 1.0 / (1.0 + e.s * loss->cc);
        drho1 = 2.0 * e.rho1 * (1.0 - unit);
      } else {
        const bool tail = e.s > loss->b && e.s <= loss->k2;
        unit = e.s > loss->k2 ? 0.0 : tail ? loss->a / std::sqrt(e.s) : 1.0;
        drho1 = tail ? e.rho1 : 0.0;
      }
      const double dev = std::abs(loss->weight * unit - e.rho1);
      const double rel = dev / std::max({std::abs(e.rho1), std::abs(loss->weight * unit), 1e-300});
      extVisLossMaxRel = std::max(extVisLossMaxRel, dev > 0.0 ? rel : 0.0);
      if (rel > 1e-9) {
        extVisLossMismatch++;
      }
      for (int f = 0; f < nF; f++) {
        a.dw[f] -= e.rho1 * ul[f];
        a.ds[f] += 2.0 * (e.rho1 + e.s * e.rho2) * ul[f];
        a.dl[f] -= drho1 * ul[f];
      }
      return;
    }
    if ((group == "main_inertial" || group == "secondary_inertial") && rows == 9) {
      const int gi = group == "main_inertial" ? 0 : 1;
      const int imu = meta.imu >= 0 ? meta.imu : 0;
      auto& a = extImu[{gi, imu}];
      if (a.dBlock[0].empty()) {
        for (auto& v : a.dBlock) {
          v = zeros();
        }
        for (auto& v : a.dChain) {
          v = zeros();
        }
        for (auto& v : a.chainRef) {
          v = zeros();
        }
      }
      a.n++;
      a.cost += cost;
      a.rho1 += e.rho1;
      for (int b = 0; b < 3; b++) {
        a.blockCost[b] += 0.5 * e.wErr.segment<3>(3 * b).squaredNorm();
      }
      auto it = diagOfImu.find(imu);
      if (it == diagOfImu.end()) {
        it = diagOfImu.emplace(imu, adapter.inertialDiagSigmasOf(imu)).first;
      }
      const auto& sig = it->second;
      const bool chain = sig.has_value() && meta.rigs.size() >= 2;
      double dt = 0.0;
      Vec3 sigma = Vec3::Ones();
      if (chain) {
        // the span the problem built the sigmas from (addInertialFactor: next - prev time stamp)
        dt = double(std::llabs(
                 problem.inertialPose(meta.rigs[1]).timestampUs - problem.inertialPose(meta.rigs[0]).timestampUs)) *
            1e-6;
        sigma = sig->sigmas(dt);
        Wext.resize(9, 9);
        if (e.store->precisionMatrix(e.k, Wext)) {
          const double r0 = Wext(0, 0) * sigma[0] * sigma[0];
          double dmax = 0.0;
          for (int i = 0; i < 9; i++) {
            for (int j = 0; j < 9; j++) {
              if (i == j) {
                dmax = std::max(dmax, std::abs(Wext(i, i) * sigma[i / 3] * sigma[i / 3] / r0 - 1.0));
              } else {
                dmax = std::max(dmax, std::abs(Wext(i, j)) / std::sqrt(std::abs(Wext(i, i) * Wext(j, j))));
              }
            }
          }
          a.maxWRel = std::max(a.maxWRel, dmax);
          if (!(dmax < 1e-9)) {
            a.nWNotDiag++;
          }
          a.infl[std::stod(fmt::format("{:.6g}", 1.0 / std::sqrt(r0)))]++;
        } else {
          a.nWNotDiag++;
        }
      }
      (chain ? a.nChain : a.nNoChain)++;
      const double sdt = std::sqrt(dt);
      for (int f = 0; f < nF; f++) {
        const Eigen::VectorXd& jv = jvs[f];
        double tot[3] = {0.0, 0.0, 0.0};
        for (int r = 0; r < 9; r++) {
          const double pr = e.rho1 * e.wErr[r] * jv[r];
          const double qr = e.rho2 * e.wErr[r] * e.wErr[r] * ul[f];
          a.dBlock[r / 3][f] -= pr;
          tot[r / 3] += pr + qr;
        }
        if (chain) {
          // sigma_rot = g sqrt(dt) + rotFloor, sigma_vel = a sqrt(dt), sigma_pos = a sqrt(dt) dt / 2 + posFloor;
          // the precision of a row scales as sigma^-2 (the clipped-sample inflation is a constant factor)
          const double cG = -2.0 * sig->gyro * sdt / sigma[0];
          const double cRotFloor = -2.0 * sig->rotFloor / sigma[0];
          const double cAVel = -2.0 * sig->accel * sdt / sigma[1];
          const double cAPos = -2.0 * 0.5 * sig->accel * sdt * dt / sigma[2];
          const double cPosFloor = -2.0 * sig->posFloor / sigma[2];
          a.dChain[0][f] -= cG * tot[0];
          a.dChain[1][f] -= cAVel * tot[1] + cAPos * tot[2];
          a.dChain[2][f] -= cRotFloor * tot[0];
          a.dChain[3][f] -= cPosFloor * tot[2];
          a.chainRef[0][f] += 2.0 * tot[0];
          a.chainRef[1][f] += 2.0 * (tot[1] + tot[2]);
        }
      }
      return;
    }
    // every other store: by sensor (camera variables first, then IMU ones; -1 none) and whitened row
    const int code = meta.cam >= 0 ? meta.cam : meta.imu >= 0 ? 1000 + meta.imu : -1;
    auto& a = extStore[{group, code == -1 ? std::string("-") : code >= 1000 ? fmt::format("imu{}", code - 1000) : fmt::format("cam{}", code)}];
    if (int(a.rows.size()) < rows) {
      const size_t old = a.rows.size();
      a.rows.resize(rows);
      for (size_t r = old; r < a.rows.size(); r++) {
        a.rows[r].d = zeros();
      }
    }
    a.n++;
    a.cost += cost;
    a.rho1 += e.rho1;
    if (!a.nondiag) {
      auto it = storeNondiagByName.find(e.store);
      if (it == storeNondiagByName.end()) {
        const std::string name = e.store->name();
        const bool nd = name.find("Full(") != std::string::npos ||
            name.find("ExtrinsicsPriorThermal(") != std::string::npos ||
            name.find("ExtrRWFactorThermal(") != std::string::npos;
        it = storeNondiagByName.emplace(e.store, nd).first;
      }
      a.nondiag = it->second;
      Wext.resize(rows, rows);
      if (!a.nondiag && e.store->precisionMatrix(e.k, Wext)) {
        for (int i = 0; i < rows && !a.nondiag; i++) {
          for (int j = 0; j < rows; j++) {
            if (i != j && Wext(i, j) != 0.0) {
              a.nondiag = true;
              break;
            }
          }
        }
      }
    }
    for (int r = 0; r < rows; r++) {
      auto& row = a.rows[r];
      row.cost += 0.5 * e.wErr[r] * e.wErr[r];
      row.any = row.any || e.wErr[r] != 0.0;
      for (int f = 0; f < nF; f++) {
        const double jr = jvs[f][r];
        row.any = row.any || jr != 0.0;
        row.d[f] -= e.rho1 * e.wErr[r] * jr;
      }
    }
  };
  const bool writeFactors = !o.noFactorsCsv;
  {
    std::ofstream out;
    if (writeFactors) {
      out.open(dir / "factors.csv");
    }
    if (writeFactors) {
    out << "# one row per factor; s = e^T W e (whitened squared error before the loss), rho1 = rho'(s), "
           "cost = rho(s)/2; gl_f = g_i^T lambda_f (g_i = rho1 J^T W e, the factor's gradient), ul_f = "
           "J^T W e . lambda_f (unit kernel weight: gl = rho1 ul); df/dtheta = -sum_i c_i(theta) gl_f,i. "
           "b0..b2: for 9-row factors (inertial: rotation, velocity, position) the split over the whitened "
           "rows (A = C^-1, C C^T = W^-1, C lower): s_b and gl_f_b. Visual rows: rig = observing key rig, "
           "host = host rig (-1: world), tag = control-point ordinal (0: none). e_*: inertial rows only "
           "(empty on the others), the factor's raw (unwhitened) error, e^T W e = s: e_rot = "
           "Log(R_pred^-1 R_meas) [rad], R_meas = preintegrated R_prevImu_nextImu (calibration "
           "correction applied), R_pred = R_prevImu_world exp(earthRate dt) R_world_nextImu, in the "
           "frame of this IMU at the later key rig (next); e_rot_w = R_world_nextImu e_rot, world "
           "frame: R_world_prevImu R_meas = exp(e_rot_w) R_world_prevImu R_pred, so e_rot_wz > 0: the "
           "gyro turned MORE counter-clockwise seen from above (about world +z) over the interval than "
           "the trajectory (plus the Earth rate); e_vel [m/s], e_pos [m] = measured minus predicted, "
           "in the frame of this IMU at the earlier key rig (prev): dV_meas - R_prevImu_world (v_next - "
           "v_prev - g dt), dP_meas - R_prevImu_world (p_next - p_prev - v_prev dt - g dt^2/2). "
           "Appended columns: rho2 = rho''(s). u_<f>_*: the factor's influence vector on f in the "
           "coordinates of its raw residual r (the e_* error for inertial rows, e_0/e_1 for visual "
           "rows), u_f = rho1 W J lambda_f = rho1 A^T (A J lambda_f) (W = A^T A the precision matrix, "
           "W = I for visual factors): a change dr of the residual moves f by -u_f . dr (to first "
           "order with the Gauss-Newton Hessian; with the exact-kernel one add 2 rho2 ul_f W r), and "
           "sum_c r_c u_f,c = gl_f; empty on the other groups. Inertial rows: u_<f>_rot_x..z, "
           "u_<f>_vel_x..z, u_<f>_pos_x..z, same components and order as e_rot/e_vel/e_pos. Visual rows: "
           "u_<f>_0, u_<f>_1; e_0, e_1 = the raw residual = sqrtH (proj - obs) [whitened by the "
           "observation's sqrtH, units of its pixel sigma], proj = the predicted pixel (rolling shutter "
           "and time shift included), obs = (px_u, px_v) the observed pixel (projectionBaseRes, pixels); "
           "sqrth_* = that sqrtH (row weight applied; empty: observation not found): a pixel shift "
           "d_obs of the observation moves f by (sqrtH^T u_f) . d_obs\n";
    out << "group,store,k,s,rho1,cost,rig,t_s,rig2,t2_s,cam,imu,track,host,invdepth,tracklen,trackspan_s,tag";
    for (const char* pre : {"gl_", "ul_"}) {
      for (const auto& f : funs) {
        out << "," << pre << f.name;
      }
    }
    out << ",s_b0,s_b1,s_b2";
    for (const auto& f : funs) {
      for (int b = 0; b < 3; b++) {
        out << fmt::format(",gl_{}_b{}", f.name, b);
      }
    }
    out << ",point_id";
    out << ",e_rot_x,e_rot_y,e_rot_z,e_vel_x,e_vel_y,e_vel_z,e_pos_x,e_pos_y,e_pos_z,e_rot_wx,e_rot_wy,"
           "e_rot_wz";
    out << ",rho2";
    for (const auto& f : funs) {
      for (const char* c : {"rot_x", "rot_y", "rot_z", "vel_x", "vel_y", "vel_z", "pos_x", "pos_y", "pos_z"}) {
        out << ",u_" << f.name << "_" << c;
      }
    }
    for (const auto& f : funs) {
      out << ",u_" << f.name << "_0,u_" << f.name << "_1";
    }
    out << ",e_0,e_1,px_u,px_v,sqrth_00,sqrth_01,sqrth_10,sqrth_11\n";
    } // (writeFactors)
    // --sensitivity-nonvisual-dump (1211m)
    std::ofstream nvOut;
    std::string nvBuf;
    Eigen::MatrixXd nvW;
    Eigen::VectorXd nvRaw;
    if (o.nonVisualDump) {
      nvOut.open(dir / "nonvisual.csv");
      nvOut << "# --sensitivity-nonvisual-dump (1211m): one row per non-visual factor. k: index in its store; "
               "rig / rig2 and t_s / t2_s as factors.csv (calibration walks and priors: the calibration "
               "times); dim; raw_0..: the unweighted error (empty when not available); w_0..: the whitened "
               "error A e (W = A^T A); hasW: 1 when the store has a precision matrix, then W upper triangle "
               "row-major (dim (dim+1)/2 values); s = sum w^2, cost = rho(s)/2, rho1\n";
      nvOut << "group,k,rig,rig2,t_s,t2_s,dim,s,cost,rho1,hasW,raw...,w...,W...\n";
    }
    std::string buf;
    buf.reserve(1 << 22);
    Eigen::VectorXd vl;
    std::vector<double> ul(nF);
    std::vector<Vec3> blocks(nF);
    // influence vectors: the whitened-row vectors A J lambda_f, the raw residual, A^T
    std::vector<Eigen::VectorXd> jvs(nF), us(nF);
    Eigen::VectorXd rawErr;
    Eigen::MatrixXd Wbuf, At;
    // the observations of the visual factors, by track (pixel and sqrtH for the visual rows)
    const std::vector<SingleSessionAdapter::VisualObservation> visObs = adapter.visualObservations();
    std::vector<std::vector<int32_t>> visObsOfTrack(numTracks);
    for (size_t i = 0; i < visObs.size(); i++) {
      if (visObs[i].track >= 0 && visObs[i].track < numTracks) {
        visObsOfTrack[visObs[i].track].push_back(int32_t(i));
      }
    }
    lin->forEachFactor([&](const FactorEval& e) {
      if (!e.ok) {
        return;
      }
      const FactorMeta meta = factorMeta(vm, e.store, e.k);
      const std::string& group = groupOfStore.at(e.store).first;
      const bool visual = group == "visual";
      int64_t rig = meta.rigs.empty() ? -1 : meta.rigs[0];
      int64_t rig2 = meta.rigs.size() > 1 ? meta.rigs[1] : -1;
      int64_t host = -1;
      int invDepth = -1;
      if (meta.track >= 0) {
        const auto& h = problem.pointTrack_host(meta.track);
        host = h.rigIndex;
        invDepth = h.inverseDepth ? 1 : 0;
      }
      if (visual) {
        if (meta.rigs.size() > 1 && rig == host) {
          std::swap(rig, rig2);
        }
        if (rig < 0) {
          rig = host;
        }
      }
      double t = rigTimeS(rig), t2 = rigTimeS(rig2);
      if (rig < 0 && !meta.calibTimesUs.empty()) { // (calibration walks and priors)
        t = meta.calibTimesUs[0] * 1e-6;
        t2 = meta.calibTimesUs.size() > 1 ? meta.calibTimesUs[1] * 1e-6 : kNaN;
      }
      if (!visual && rig >= 0 && rig2 >= 0 && t2 < t) {
        std::swap(rig, rig2);
        std::swap(t, t2);
      }
      const int tag = meta.track >= 0 && tagOfTrack.count(meta.track) ? tagOfTrack.at(meta.track) : 0;
      const int rows = int(e.wErr.size());
      if (o.nonVisualDump && !visual) {
        nvW.resize(rows, rows);
        const bool hasW = e.store->precisionMatrix(e.k, nvW);
        nvRaw.resize(rows);
        const bool hasRaw = !e.store->unweightedError(e.k, nvRaw); // (true: the factor fails)
        const double s2 = e.s;
        fmt::format_to(
            std::back_inserter(nvBuf), "{},{},{},{},{:.9f},{:.9f},{},{:.9g},{:.9g},{:.9g},{}", group, e.k, rig, rig2,
            t, t2, rows, s2, 0.5 * e.rho, e.rho1, hasW ? 1 : 0);
        for (int r = 0; r < rows; r++) {
          if (hasRaw) {
            fmt::format_to(std::back_inserter(nvBuf), ",{:.12g}", nvRaw[r]);
          } else {
            nvBuf += ',';
          }
        }
        for (int r = 0; r < rows; r++) {
          fmt::format_to(std::back_inserter(nvBuf), ",{:.12g}", e.wErr[r]);
        }
        if (hasW) {
          for (int r = 0; r < rows; r++) {
            for (int c = r; c < rows; c++) {
              fmt::format_to(std::back_inserter(nvBuf), ",{:.12g}", nvW(r, c));
            }
          }
        }
        nvBuf += '\n';
        if (nvBuf.size() > (1 << 22) - 65536) {
          nvOut << nvBuf;
          nvBuf.clear();
        }
      }
      for (int f = 0; f < nF; f++) {
        e.gather(sol[f], vl);
        jvs[f] = e.wJac * vl;
        const Eigen::VectorXd& jv = jvs[f];
        ul[f] = e.wErr.dot(jv);
        if (rows == 9) {
          for (int b = 0; b < 3; b++) {
            blocks[f][b] = e.rho1 * e.wErr.segment<3>(3 * b).dot(jv.segment<3>(3 * b));
          }
        }
      }
      // influence vectors u_f = rho1 A^T (A J lambda_f) in the raw residual's coordinates
      const bool inertialU = (group == "main_inertial" || group == "secondary_inertial") && rows == 9;
      const bool visualU = visual && rows == 2;
      bool haveU = false;
      if (inertialU || visualU) {
        Wbuf.resize(rows, rows);
        const bool whitened = e.store->precisionMatrix(e.k, Wbuf);
        if (whitened) {
          At = sensitivity::whiteningMatrix(Wbuf).transpose();
          rawErr.resize(rows);
          haveU = !e.store->unweightedError(e.k, rawErr); // (true: the factor fails)
        } else {
          rawErr = e.wErr; // (A = I)
          haveU = true;
        }
        UCheck& ck = uCheck[group];
        if (!haveU) {
          ck.nNoRaw++;
        } else {
          ck.n++;
          if (whitened) {
            ck.maxWhite = std::max(
                ck.maxWhite,
                (At.transpose() * rawErr - e.wErr).norm() / std::max(e.wErr.norm(), 1e-300));
          }
          for (int f = 0; f < nF; f++) {
            us[f] = whitened ? Eigen::VectorXd(e.rho1 * (At * jvs[f])) : Eigen::VectorXd(e.rho1 * jvs[f]);
            const double gl = e.rho1 * ul[f];
            double dot = 0.0, absSum = 0.0;
            for (int c = 0; c < rows; c++) {
              const double p = rawErr[c] * us[f][c];
              dot += p;
              absSum += std::abs(p);
            }
            const double dev = std::abs(dot - gl);
            ck.maxAbs = std::max(ck.maxAbs, dev);
            ck.maxGl = std::max(ck.maxGl, std::abs(gl));
            if (absSum > 0.0) {
              ck.maxRel = std::max(ck.maxRel, dev / absSum);
            }
            if (rows == 9 && absSum > 0.0) {
              for (int b = 0; b < 3; b++) {
                const double pb = rawErr.segment<3>(3 * b).dot(us[f].segment<3>(3 * b));
                ck.maxRelBlock = std::max(ck.maxRelBlock, std::abs(pb - blocks[f][b]) / absSum);
              }
            }
          }
        }
      }
      if (visual) {
        for (int f = 0; f < nF; f++) {
          checkVisual[f] -= e.rho1 * ul[f];
        }
      }
      // the observation of a visual row (track, observing key rig, camera)
      const SingleSessionAdapter::VisualObservation* ob = nullptr;
      if (visual && meta.track >= 0 && meta.track < numTracks) {
        int found = 0;
        for (const int32_t i : visObsOfTrack[meta.track]) {
          if (visObs[i].rig == rig && visObs[i].camera == meta.cam) {
            ob = &visObs[i];
            found++;
          }
        }
        if (found == 1) {
          visMatched++;
        } else {
          (found == 0 ? visUnmatched : visAmbiguous)++;
          ob = nullptr;
        }
      }
      if (ext) {
        extFactor(e, meta, group, visual, rows, tag, ob, jvs, ul);
      }
      if (!writeFactors) {
        return;
      }
      const double tl = meta.track >= 0 && meta.track < numTracks ? trackLen[meta.track] : -1;
      const double tspan = meta.track >= 0 && meta.track < numTracks && trackLen[meta.track] > 0
          ? trackT1[meta.track] - trackT0[meta.track]
          : kNaN;
      fmt::format_to(
          std::back_inserter(buf),
          "{},{},{},{:.7g},{:.7g},{:.6g},{},{:.6f},{},{:.6f},{},{},{},{},{},{},{:.4g},{}",
          group,
          storeIndex.at(e.store),
          e.k,
          e.s,
          e.rho1,
          0.5 * e.rho,
          rig,
          t,
          rig2,
          t2,
          meta.cam,
          meta.imu,
          meta.track,
          host,
          invDepth,
          tl,
          tspan,
          tag);
      for (int f = 0; f < nF; f++) {
        fmt::format_to(std::back_inserter(buf), ",{:.6g}", e.rho1 * ul[f]);
      }
      for (int f = 0; f < nF; f++) {
        fmt::format_to(std::back_inserter(buf), ",{:.6g}", ul[f]);
      }
      if (rows == 9) {
        for (int b = 0; b < 3; b++) {
          fmt::format_to(std::back_inserter(buf), ",{:.6g}", e.wErr.segment<3>(3 * b).squaredNorm());
        }
        for (int f = 0; f < nF; f++) {
          for (int b = 0; b < 3; b++) {
            fmt::format_to(std::back_inserter(buf), ",{:.6g}", blocks[f][b]);
          }
        }
      } else {
        buf += std::string(3 + 3 * nF, ',');
      }
      const int64_t pointId = visual && meta.track >= 0 && meta.track < int64_t(trackPointId.size())
          ? trackPointId[meta.track]
          : -1;
      fmt::format_to(std::back_inserter(buf), ",{}", pointId);
      // raw inertial residual (the factor's second rig = the second distinct rig among its
      // variables, which every inertial factor lists prev first; the body IMU for the main group)
      sensitivity::InertialResidual ir;
      const bool inertial = group == "main_inertial" || group == "secondary_inertial";
      const int irImu = group == "main_inertial" ? 0 : meta.imu;
      if (inertial && rows == 9 && meta.rigs.size() >= 2 && (group == "main_inertial" || irImu >= 1) &&
          sensitivity::inertialResidual(problem, *e.store, e.k, meta.rigs[1], irImu, ir)) {
        for (int r = 0; r < 9; r++) {
          fmt::format_to(std::back_inserter(buf), ",{:.9g}", ir.e[r]);
        }
        fmt::format_to(
            std::back_inserter(buf), ",{:.9g},{:.9g},{:.9g}", ir.rotWorld.x(), ir.rotWorld.y(), ir.rotWorld.z());
      } else {
        buf += std::string(12, ',');
      }
      // appended: rho2, the influence vectors, the visual residual, pixel and sqrtH
      fmt::format_to(std::back_inserter(buf), ",{:.7g}", e.rho2);
      if (inertialU && haveU) {
        for (int f = 0; f < nF; f++) {
          for (int c = 0; c < 9; c++) {
            fmt::format_to(std::back_inserter(buf), ",{:.6g}", us[f][c]);
          }
        }
      } else {
        buf += std::string(9 * nF, ',');
      }
      if (visualU && haveU) {
        for (int f = 0; f < nF; f++) {
          fmt::format_to(std::back_inserter(buf), ",{:.6g},{:.6g}", us[f][0], us[f][1]);
        }
        fmt::format_to(std::back_inserter(buf), ",{:.9g},{:.9g}", rawErr[0], rawErr[1]);
      } else {
        buf += std::string(2 * nF + 2, ',');
      }
      if (ob) {
        fmt::format_to(
            std::back_inserter(buf),
            ",{:.4f},{:.4f},{:.6g},{:.6g},{:.6g},{:.6g}\n",
            ob->pixel.x(),
            ob->pixel.y(),
            ob->sqrtH(0, 0),
            ob->sqrtH(0, 1),
            ob->sqrtH(1, 0),
            ob->sqrtH(1, 1));
      } else {
        buf += std::string(6, ',');
        buf += '\n';
      }
      if (buf.size() > (1 << 22) - 4096) {
        out << buf;
        buf.clear();
      }
    });
    if (writeFactors) {
      out << buf;
    }
    if (o.nonVisualDump) {
      nvOut << nvBuf;
    }
  }

  // ---- --sensitivity-groups-ext: groups_ext.csv and its checks against groups.csv
  std::ostringstream extCheck;
  if (ext) {
    auto imuJac = [&](int imu) -> const imu_types::ImuCalibrationJacobianIndices* {
      for (int64_t i = 0; i < problem.numImuCalibVariables(); i++) {
        if (problem.imuCalib_at(int(i)).sensorIndex == imu) {
          return problem.imuCalib_at(int(i)).var.value.jacInd;
        }
      }
      return nullptr;
    };
    auto camParam = [&](int cam) -> const CameraModelParam* {
      for (int64_t i = 0; i < problem.numCameraModelVariables(); i++) {
        if (problem.cameraModel_at(i).sensorIndex == cam) {
          return &problem.cameraModel_at(i).var.value;
        }
      }
      return nullptr;
    };
    auto rowName = [&](const std::string& slug, const std::string& sensor, int r) -> std::string {
      const bool isImu = sensor.rfind("imu", 0) == 0, isCam = sensor.rfind("cam", 0) == 0;
      const int idx = (isImu || isCam) ? std::stoi(sensor.substr(3)) : -1;
      if ((slug == "imu_calib_rw" || slug == "imu_calib_fprio") && isImu) {
        if (const auto* j = imuJac(idx)) {
          return imuCalibRowName(*j, r);
        }
      }
      if ((slug.rfind("cam_intr", 0) == 0 || slug.find("CamIntr") != std::string::npos) && isCam) {
        if (const auto* c = camParam(idx)) {
          return camIntrRowName(*c, r);
        }
      }
      if (slug == "cam_extr_rw" || slug == "cam_extr_fprio" || slug == "imu_extr_rw" || slug == "imu_extr_fprio") {
        return se3RowName(r);
      }
      if (slug == "omega_priors" && r < 3) {
        return fmt::format("omega_{}", "xyz"[r]);
      }
      return fmt::format("r{}", r);
    };
    std::ofstream out(dir / "groups_ext.csv");
    out << "# df/dtheta (f = the functionals of groups.csv) by hyper-parameter, as direct sums over the factors "
           "-sum_i c_i gl_f,i (docs/sensitivity.md, --sensitivity-groups-ext). family visual: key kind<k> "
           "(obs_kinds.csv; kind_unknown: no kind) or tags (control-point landmarks, any kind), sensor = camera; "
           "theta logw (log cost weight, c = 1), logsigma (log observation sigma, residual x e^-theta inside the "
           "loss: c = -2 (1 + s rho''/rho')), logscale (log robust-loss scale: Cauchy c = 2 (1 - rho'_unit), Huber "
           "radius and cutoff together c = 1 in the tail, cutoff shell left out); = the derivatives with respect to "
           "the log of --visual-kind-weight / -sigma / -loss-scale. family inertial: key main or secondary, sensor = "
           "IMU; logw_rot/vel/pos (log weight of those whitened rows, -sum rho1 wErr_r jv_r: the split of the "
           "group's log weight; exact as precision scaling when rho'' = 0), with --inertial-diag-sigmas "
           "log_gyro_sigma, log_accel_sigma, log_rot_floor, log_pos_floor of that IMU's g, a, rotFloor, posFloor "
           "(sigma_rot = g sqrt(dt) + rotFloor, sigma_vel = a sqrt(dt), sigma_pos = a sqrt(dt) dt / 2 + posFloor; "
           "rho'' term included). family store: key = store group of groups.csv, sensor (cam<k>, imu<k>, - none), "
           "theta logw_<whitened row> (log weight of that row of every factor, -sum rho1 wErr_r jv_r); note "
           "nondiag: the store's sqrt-information is not diagonal (the row mixes components). n: factors; cost: "
           "visual and inertial chain rows sum of rho(s)/2, inertial block and store rows 1/2 sum of the squared "
           "whitened rows (before the loss); rho1_sum: sum of rho'(s)\n";
    out << "family,key,sensor,theta,n,cost";
    for (const auto& f : funs) {
      out << ",d_" << f.name;
    }
    out << ",rho1_sum,note\n";
    auto row = [&](const std::string& family,
                   const std::string& key,
                   const std::string& sensor,
                   const std::string& theta,
                   int64_t n,
                   double cost,
                   const std::vector<double>& d,
                   double rho1,
                   const std::string& note) {
      out << fmt::format("{},{},{},{},{},{:.9g}", family, key, sensor, theta, n, cost);
      for (int f = 0; f < nF; f++) {
        out << fmt::format(",{:.9g}", d[f]);
      }
      out << fmt::format(",{:.9g},{}\n", rho1, note);
    };
    // sums for the checks, per groups.csv group
    std::map<std::string, std::vector<double>> sums;
    std::map<std::string, int64_t> sumN;
    auto addSum = [&](const std::string& g, const std::vector<double>& d) {
      auto& v = sums[g];
      if (v.empty()) {
        v = zeros();
      }
      for (int f = 0; f < nF; f++) {
        v[f] += d[f];
      }
    };
    for (const auto& [kc, a] : extVis) {
      const std::string key = kc.first == -2 ? "tags" : kc.first < 0 ? "kind_unknown" : fmt::format("kind{}", kc.first);
      const std::string sensor = fmt::format("cam{}", kc.second);
      row("visual", key, sensor, "logw", a.n, a.cost, a.dw, a.rho1, "");
      row("visual", key, sensor, "logsigma", a.n, a.cost, a.ds, a.rho1, "");
      row("visual", key, sensor, "logscale", a.n, a.cost, a.dl, a.rho1, "");
      addSum("visual", a.dw);
      sumN["visual"] += a.n;
    }
    std::ostringstream chainCk;
    for (const auto& [gk, a] : extImu) {
      const std::string key = gk.first == 0 ? "main" : "secondary";
      const std::string g = gk.first == 0 ? "main_inertial" : "secondary_inertial";
      const std::string sensor = fmt::format("imu{}", gk.second);
      const char* blocks[3] = {"rot", "vel", "pos"};
      for (int b = 0; b < 3; b++) {
        row("inertial", key, sensor, fmt::format("logw_{}", blocks[b]), a.n, a.blockCost[b], a.dBlock[b], a.rho1, "");
        addSum(g, a.dBlock[b]);
      }
      sumN[g] += a.n;
      const auto sig = adapter.inertialDiagSigmasOf(gk.second);
      if (a.nChain > 0 && sig) {
        const std::string note = fmt::format(
            "g={:g} a={:g} rot_floor={:g} pos_floor={:g}{}",
            sig->gyro,
            sig->accel,
            sig->rotFloor,
            sig->posFloor,
            a.nNoChain > 0 ? fmt::format(" ({} factors without the chain)", a.nNoChain) : std::string());
        const char* names[4] = {"log_gyro_sigma", "log_accel_sigma", "log_rot_floor", "log_pos_floor"};
        for (int c = 0; c < 4; c++) {
          row("inertial", key, sensor, names[c], a.nChain, a.cost, a.dChain[c], a.rho1, note);
        }
        double m0 = 0.0, m1 = 0.0;
        for (int f = 0; f < nF; f++) {
          const double s0 = a.dChain[0][f] + a.dChain[2][f], s1 = a.dChain[1][f] + a.dChain[3][f];
          m0 = std::max(m0, std::abs(s0 - a.chainRef[0][f]) / std::max({std::abs(s0), std::abs(a.chainRef[0][f]), 1e-300}));
          m1 = std::max(m1, std::abs(s1 - a.chainRef[1][f]) / std::max({std::abs(s1), std::abs(a.chainRef[1][f]), 1e-300}));
        }
        std::string infl;
        for (const auto& [v, n] : a.infl) {
          infl += fmt::format(" x{:g}: {}", v, n);
        }
        chainCk << fmt::format(
            "  {} {}: {} factors in the chain, {} without; W = diag(sigma^-2) / infl^2 reproduced in {} (largest "
            "deviation {:.2e}), inflations:{}; (log g + log rotFloor) = d/dlog sigma_rot: max rel {:.2e}; (log a + "
            "log posFloor) = d/dlog sigma_vel,pos: max rel {:.2e}\n",
            key,
            sensor,
            a.nChain,
            a.nNoChain,
            a.nChain - a.nWNotDiag,
            a.maxWRel,
            infl,
            m0,
            m1);
      }
    }
    for (const auto& [ks, a] : extStore) {
      for (size_t r = 0; r < a.rows.size(); r++) {
        const auto& rw = a.rows[r];
        addSum(ks.first, rw.d);
        if (!rw.any) {
          continue;
        }
        row("store",
            ks.first,
            ks.second,
            "logw_" + (a.nondiag ? fmt::format("r{}", r) : rowName(ks.first, ks.second, int(r))),
            a.n,
            rw.cost,
            rw.d,
            a.rho1,
            a.nondiag ? "nondiag" : "");
      }
      sumN[ks.first] += a.n;
    }
    out.close();

    // checks
    extCheck << "groups_ext.csv (--sensitivity-groups-ext): sums of its log-weight rows against groups.csv (rel = "
                "|sum - group| / max(|sum|, |group|), max over the functionals):\n";
    for (const auto& [g, v] : sums) {
      const auto it = groupIdx.find(g);
      if (it == groupIdx.end()) {
        extCheck << fmt::format("  {:<28} not in groups.csv\n", g);
        continue;
      }
      double mrel = 0.0;
      std::string vals;
      for (int f = 0; f < nF; f++) {
        const double gv = dF[it->second][f];
        const double dev = std::abs(v[f] - gv);
        mrel = std::max(mrel, dev > 0.0 ? dev / std::max({std::abs(v[f]), std::abs(gv), 1e-300}) : 0.0);
        if (g == "visual" || g == "main_inertial" || g == "secondary_inertial") {
          vals += fmt::format(" {} {:.9e}/{:.9e}", funs[f].name, v[f], gv);
        }
      }
      extCheck << fmt::format(
          "  {:<28} n {} / {}: max rel {:.2e}{}{}\n",
          g,
          sumN[g],
          groups[it->second].n,
          mrel,
          vals.empty() ? "" : "; sum/group:",
          vals);
    }
    if (!chainCk.str().empty()) {
      extCheck << "inertial diagonal-sigma chain:\n" << chainCk.str();
    }
    extCheck << fmt::format(
        "visual factors: {} without their observation (kind unknown), {} without the loss object (base loss "
        "used); rho' of the loss object vs the factor's: {} differ (> 1e-9 relative), largest relative "
        "difference {:.2e}\n",
        extVisNoObs,
        extVisNoLoss,
        extVisLossMismatch,
        extVisLossMaxRel);
    {
      std::ofstream ck(dir / "groups_ext_check.txt");
      ck << extCheck.str();
    }
  }

  // ---- summary
  const Eigen::VectorXd& g = lin->gradient();
  const double gSumErr = (gSum - g).norm() / std::max(g.norm(), 1e-300);
  const auto remSt = rigStats(sol[remainingRhs]);
  const double modelDecrease = 0.5 * g.dot(-sol[remainingRhs]);
  const int visualGroup = groupIdx.count("visual") ? groupIdx.at("visual") : -1;
  auto fmtF = [&](int f, double v) {
    return funs[f].unit == "rad/s" ? fmt::format("{:+.4e} rad/s ({:+.4f} deg/h)", v, v * 180.0 / M_PI * 3600.0)
                                   : fmt::format("{:+.4e} {}", v, funs[f].unit);
  };
  std::ostringstream sum;
  sum << "sensitivity analysis (docs/sensitivity.md), pass end, before the loop stage\n";
  sum << fmt::format(
      "Hessian: {}\n",
      exactH ? "exact kernel (Gauss-Newton + 2 rho'' u u^T, the loss's second-order term)"
             : "Gauss-Newton (the optimizer's)");
  sum << fmt::format(
      "knot variables held constant (drift / scale knots, at 0 / 1 here): {}; norm of the gradient on them {:.3e}\n",
      so.heldConstant.size(),
      gHeldNorm);
  {
    std::string kap;
    for (const double k : lin->anchorKappa()) {
      kap += fmt::format(" {:.4g}", k);
    }
    sum << fmt::format(
        "gauge: {}{} (anchor scale {:g}, kappa{}); control points: {} landmarks (sigma inflation {:g})\n",
        gauge,
        anchorRig >= 0 ? fmt::format(", anchor at key rig {} (t {:.3f} s)", anchorRig, rigTimeS(anchorRig)) : std::string(),
        o.anchorScale,
        kap.empty() ? " -" : kap,
        tags.size(),
        o.controlPointsSigmaInfl);
  }
  sum << fmt::format(
      "damping of the factorized matrix: {:g} (iterative refinement against the undamped H)\n", lin->dampingUsed());
  sum << fmt::format("solver: {}\n", lin->report());
  sum << fmt::format(
      "refinement sweeps: {}, largest relative residual |b - H x|/|b| over the {} right-hand sides: {:.3e}\n",
      refinements,
      rhs.size(),
      maxRes);
  {
    sum << "  relative residual per right-hand side:";
    for (int f = 0; f < nF; f++) {
      sum << fmt::format(" {} {:.1e}", funs[f].name, residuals[f]);
    }
    for (size_t q = 0; q < groups.size(); q++) {
      if (groupRhs[q] >= 0) {
        sum << fmt::format(" {} {:.1e}", groups[q].slug, residuals[groupRhs[q]]);
      }
    }
    sum << fmt::format(" remaining {:.1e}\n", residuals[remainingRhs]);
  }
  {
    // where the residual of a poorly converged solve sits: the largest blocks of b - H x
    std::unordered_map<int64_t, std::string> what;
    for (const auto& [v, r] : vm.rig) {
      if (v->index >= 0) {
        what[v->index] = fmt::format("rig {} {}", r, v == &problem.inertialPose(r).T_bodyImu_world ? "pose" : v == &problem.inertialPose(r).vel_world ? "vel" : "omega");
      }
    }
    for (const auto& [v, t] : vm.track) {
      if (v->index >= 0) {
        what[v->index] = fmt::format("track {}", t);
      }
    }
    for (const auto& [v, c] : vm.cam) {
      if (v->index >= 0) {
        what[v->index] = fmt::format("camera {} calibration", c);
      }
    }
    for (const auto& [v, c] : vm.imu) {
      if (v->index >= 0) {
        what[v->index] = fmt::format("imu {} calibration", c);
      }
    }
    const auto& lr = lin->lastResiduals();
    for (size_t j = 0; j < lr.size() && j < rhs.size(); j++) {
      if (residuals[j] < 1e-4 || lr[j].size() != order) {
        continue;
      }
      std::vector<std::pair<double, int64_t>> blocks;
      for (int64_t i = 0; i < int64_t(opt.paramSizes.size()); i++) {
        blocks.emplace_back(lr[j].segment(acc.paramStart(i), acc.paramSize(i)).norm(), i);
      }
      std::partial_sort(blocks.begin(), blocks.begin() + std::min<size_t>(5, blocks.size()), blocks.end(), std::greater<>());
      sum << fmt::format("  residual of right-hand side {} (|r| {:.3e}, |b| {:.3e}), largest blocks:", j < size_t(nF) ? funs[j].name : std::to_string(j), lr[j].norm(), rhs[j].norm());
      for (size_t q = 0; q < std::min<size_t>(5, blocks.size()); q++) {
        const auto it = what.find(blocks[q].second);
        sum << fmt::format(" [{} {:.2e}]", it != what.end() ? it->second : fmt::format("var {}", blocks[q].second), blocks[q].first);
      }
      sum << "\n";
    }
  }
  sum << fmt::format(
      "factors with negative curvature along the residual (exact kernel): {}; factors without linearizeWhitened: {}\n",
      lin->numNegative(),
      lin->numUnsupported());
  sum << fmt::format(
      "visual loss: {} (whitened units): {}\n",
      cauchy ? "cauchy" : "huber with cutoff",
      cauchy ? fmt::format("scale {:.6g}", std::sqrt(loss.cb))
             : fmt::format("radius a = {:g}, cutoff k = {:g}", lossA, lossK));
  sum << fmt::format(
      "factors: {} ({} failing), key rigs: {}, variables (tangent dim): {}\n", numFactors, numFailing, numRigs, order);
  sum << fmt::format("cost: {:.9g} (optimizer), {:.9g} (sum over factors)\n", lin->cost(), costSum);
  sum << fmt::format(
      "|g| (knots out): {:.6e}; check sum of the store groups' gradients = g: |sum - g| / |g| = {:.3e}\n",
      g.norm(),
      gSumErr);
  sum << fmt::format(
      "remaining Gauss-Newton step -H^-1 g: key-rig position rms {:.4e} m, max {:.4e} m; rotation rms {:.4e} rad, max "
      "{:.4e} rad; model cost decrease {:.6e}\n",
      remSt[0],
      remSt[1],
      remSt[2],
      remSt[3],
      modelDecrease);
  sum << "functionals (value; first-order change along the remaining step = how much of it is not converged):\n";
  for (int f = 0; f < nF; f++) {
    if (funs[f].linear) {
      sum << fmt::format(
          "  {:<10} [{}] {}; along the remaining step: {}\n",
          funs[f].name,
          funs[f].unit,
          funs[f].what,
          fmtF(f, dFRemaining[f]));
    } else {
      const int na = numAxes(tags, funs[f]);
      sum << fmt::format(
          "  {:<10} [m^2] = {:.6e} over {} axes (rms {:.4f} m); along the remaining step: {:+.4e}\n",
          funs[f].name,
          Fval[f],
          na,
          na > 0 ? std::sqrt(Fval[f] / na) : kNaN,
          dFRemaining[f]);
    }
  }
  if (visualGroup >= 0) {
    sum << "check: df/dlog(visual weight) from the group vector vs the factor rows:";
    for (int f = 0; f < nF; f++) {
      sum << fmt::format(" {}: {:.6e} / {:.6e}", funs[f].name, dF[visualGroup][f], checkVisual[f]);
    }
    sum << "\n";
  }
  sum << "check of the influence vectors u_f of factors.csv (sum_c r_c u_f,c = gl_f; max over the rows and "
         "functionals; rel = |difference| / sum_c |r_c u_f,c|; block: the raw split per inertial residual "
         "block against gl_f_b, which split the same sum differently, not a rounding check; white: |A r - "
         "wErr| / |wErr|):\n";
  for (const auto& [g, ck] : uCheck) {
    sum << fmt::format(
        "  {:<20} rows {} (raw error failing {}): rel {:.3e}, abs {:.3e} (max |gl| {:.3e}){}\n",
        g,
        ck.n,
        ck.nNoRaw,
        ck.maxRel,
        ck.maxAbs,
        ck.maxGl,
        g == "visual" ? std::string()
                      : fmt::format(", block {:.3e}, white {:.3e}", ck.maxRelBlock, ck.maxWhite));
  }
  sum << fmt::format(
      "visual rows and their observation (track, observing key rig, camera): {} found, {} not found, {} "
      "ambiguous (pixel and sqrtH left empty)\n",
      visMatched,
      visUnmatched,
      visAmbiguous);
  sum << "df / d log(weight of the group) [unit of f] (yawrate in rad/s; negative: raising the weight lowers f):\n";
  sum << fmt::format("  {:<28} {:>9}", "group", "n");
  for (const auto& f : funs) {
    sum << fmt::format(" {:>12}", f.name);
  }
  sum << "\n";
  for (size_t q = 0; q < groups.size(); q++) {
    sum << fmt::format("  {:<28} {:>9}", groups[q].slug, groups[q].n);
    for (int f = 0; f < nF; f++) {
      sum << fmt::format(" {:>12.4e}", dF[q][f]);
    }
    sum << "\n";
  }
  sum << fmt::format("  {:<28} {:>9}", "(remaining step)", "");
  for (int f = 0; f < nF; f++) {
    sum << fmt::format(" {:>12.4e}", dFRemaining[f]);
  }
  sum << "\n";
  if (ext) {
    sum << extCheck.str();
  }
  sum << fmt::format("written in {:.1f} s\n", elapsed());
  {
    std::ofstream out(dir / "summary.txt");
    out << sum.str();
  }
  {
    std::ofstream out(dir / "meta.json");
    out << "{\n";
    out << fmt::format("  \"hessian\": \"{}\",\n", hessName);
    out << fmt::format("  \"damping\": {:.6g},\n", lin->dampingUsed());
    out << fmt::format("  \"gauge\": \"{}\",\n", gauge);
    out << fmt::format("  \"anchor_scale\": {:.6g},\n", o.anchorScale);
    out << fmt::format("  \"held_knot_variables\": {},\n", so.heldConstant.size());
    out << fmt::format("  \"loss\": \"{}\",\n", cauchy ? "cauchy" : "huber_cutoff");
    out << fmt::format("  \"huber_radius\": {:.9g},\n", lossA);
    out << fmt::format("  \"huber_cutoff\": {:.9g},\n", lossK);
    out << fmt::format("  \"cauchy_scale\": {:.9g},\n", cauchy ? std::sqrt(loss.cb) : -1.0);
    out << fmt::format("  \"control_points\": {},\n", tags.size());
    out << fmt::format("  \"control_points_sigma_infl\": {:.9g},\n", o.controlPointsSigmaInfl);
    out << fmt::format("  \"cost\": {:.12g},\n", lin->cost());
    out << fmt::format("  \"grad_norm\": {:.9g},\n", g.norm());
    out << fmt::format("  \"t0_s\": {:.6f}, \"t1_s\": {:.6f},\n", rigT.front(), rigT.back());
    out << "  \"functionals\": {";
    for (int f = 0; f < nF; f++) {
      out << fmt::format(
          "{}\n    \"{}\": {{\"linear\": {}, \"unit\": \"{}\", \"value\": {}, \"n_axes\": {}, \"dF_remaining\": {:.9g}}}",
          f ? "," : "",
          funs[f].name,
          funs[f].linear ? "true" : "false",
          funs[f].unit,
          funs[f].linear ? std::string("null") : fmt::format("{:.12g}", Fval[f]),
          funs[f].linear ? 0 : numAxes(tags, funs[f]),
          dFRemaining[f]);
    }
    out << "\n  }\n}\n";
  }
  std::cout << "Sensitivity summary:\n" << sum.str() << std::flush;

  std::vector<int64_t> startsMain(opt.paramSizes.size());
  for (size_t i = 0; i < startsMain.size(); i++) {
    startsMain[i] = lin->accessor().paramStart(int64_t(i));
  }
  // ---- other linearizations at the same state: the gauge check and the other Hessian (lambda
  // only; the group gradients are the same)
  auto lambdasWith = [&](sensitivity::HessianKind kind, double anchorScale, double* maxResOut) {
    lin.reset();
    sensitivity::Options s2 = so;
    s2.hessian = kind;
    s2.anchorScale = anchorScale;
    lin = std::make_unique<Linearization>(opt, s2);
    // (the vectors kept are in the first factorization's order: the same ordering is required)
    for (size_t i = 0; i < startsMain.size(); i++) {
      if (lin->accessor().paramStart(int64_t(i)) != startsMain[i]) {
        throw std::runtime_error("sensitivity: a new factorization has another variable order");
      }
    }
    std::vector<Eigen::VectorXd> b;
    for (int f = 0; f < nF; f++) {
      b.push_back(rhs[f]);
    }
    std::vector<double> res;
    auto out = lin->solve(b, &res);
    *maxResOut = 0.0;
    for (const double r : res) {
      *maxResOut = std::max(*maxResOut, r);
    }
    return out;
  };
  auto groupTable = [&](const std::vector<Eigen::VectorXd>& lam) {
    std::vector<std::vector<double>> t(groups.size(), std::vector<double>(nF, 0.0));
    for (size_t q = 0; q < groups.size(); q++) {
      for (int f = 0; f < nF; f++) {
        t[q][f] = -lam[f].dot(groups[q].g);
      }
    }
    return t;
  };
  std::vector<std::vector<double>> dFOther; // with the other Hessian, for the finite differences
  {
    sol.clear();
    std::ostringstream gc;
    if (o.gaugeCheck > 0.0 && gauge != "none") {
      std::ofstream out(dir / "gauge_check.csv");
      out << "anchor_scale,group";
      for (const auto& f : funs) {
        out << ",dF_" << f.name;
      }
      out << "\n";
      gc << fmt::format(
          "gauge check: the same with the anchor scale x{:g} and /{:g} (max over the store groups of |difference| / "
          "max |df/dlog w| of that functional):\n",
          o.gaugeCheck,
          o.gaugeCheck);
      for (const double sc : {o.anchorScale / o.gaugeCheck, o.anchorScale * o.gaugeCheck}) {
        double mr = 0.0;
        const auto lam = lambdasWith(so.hessian, sc, &mr);
        const auto t = groupTable(lam);
        gc << fmt::format("  anchor scale {:g} (largest solve residual {:.1e}):", sc, mr);
        for (int f = 0; f < nF; f++) {
          double mx = 0.0, dmax = 0.0;
          for (size_t q = 0; q < groups.size(); q++) {
            mx = std::max(mx, std::abs(dF[q][f]));
            dmax = std::max(dmax, std::abs(t[q][f] - dF[q][f]));
          }
          gc << fmt::format(" {} {:.2e}", funs[f].name, mx > 0.0 ? dmax / mx : 0.0);
        }
        gc << "\n";
        for (size_t q = 0; q < groups.size(); q++) {
          out << fmt::format("{:g},{}", sc, groups[q].slug);
          for (int f = 0; f < nF; f++) {
            out << fmt::format(",{:.6g}", t[q][f]);
          }
          out << "\n";
        }
      }
    }
    {
      // the other Hessian (always: the size of the loss's second-order term on these numbers)
      double mr = 0.0;
      const auto lam = lambdasWith(
          exactH ? sensitivity::HessianKind::GaussNewton : sensitivity::HessianKind::Robust, so.anchorScale, &mr);
      dFOther = groupTable(lam);
      gc << fmt::format(
          "the same with the {} Hessian (largest solve residual {:.1e}{}), df / d log(weight of the group), and the "
          "ratio {} / {}:\n",
          otherName,
          mr,
          exactH ? std::string() : fmt::format(", {} factors with negative curvature", lin->numNegative()),
          hessName,
          otherName);
      std::ofstream out(dir / fmt::format("groups_{}.csv", otherName));
      out << "group";
      for (const auto& f : funs) {
        out << ",dF_" << f.name;
      }
      out << "\n";
      gc << fmt::format("  {:<28}", "group");
      for (int f = 0; f < std::min(nF, numLinear); f++) {
        gc << fmt::format(" {:>12} {:>7}", funs[f].name, "ratio");
      }
      gc << "\n";
      for (size_t q = 0; q < groups.size(); q++) {
        out << groups[q].slug;
        for (int f = 0; f < nF; f++) {
          out << fmt::format(",{:.6g}", dFOther[q][f]);
        }
        out << "\n";
        if (groups[q].g.size() == 0 || groupRhs[q] < 0) {
          continue;
        }
        gc << fmt::format("  {:<28}", groups[q].slug);
        for (int f = 0; f < std::min(nF, numLinear); f++) {
          gc << fmt::format(
              " {:>12.4e} {:>7.3f}", dFOther[q][f], dFOther[q][f] != 0.0 ? dF[q][f] / dFOther[q][f] : kNaN);
        }
        gc << "\n";
      }
    }
    lin.reset();
    if (!gc.str().empty()) {
      std::ofstream out(dir / "summary.txt", std::ios::app);
      out << gc.str();
      std::cout << gc.str() << std::flush;
    }
  }

  // ---- finite differences
  if (o.fd.empty()) {
    lin.reset();
    std::cout << fmt::format("Sensitivity: written to {} ({:.1f} s)", dir.string(), elapsed()) << std::endl;
    return true;
  }
  struct Fd {
    std::string kind;
    double value = 1.0;
    double dtheta = 0.0;
    std::vector<double> pred, predOther;
    std::vector<Vec3> predDp;
  };
  std::vector<Fd> fds;
  {
    std::stringstream ss(o.fd);
    std::string item;
    while (std::getline(ss, item, ',')) {
      const auto c = item.find(':');
      if (c == std::string::npos) {
        std::cerr << "--sensitivity-fd: bad item '" << item << "' (kind:value)" << std::endl;
        return false;
      }
      Fd fd;
      fd.kind = item.substr(0, c);
      fd.value = std::stod(item.substr(c + 1));
      fd.pred.assign(nF, 0.0);
      fd.predOther.assign(nF, 0.0);
      std::string gname;
      if (fd.kind == "huber") {
        if (cauchy) {
          std::cerr << "--sensitivity-fd huber: the visual loss is Cauchy" << std::endl;
          return false;
        }
        fd.dtheta = std::log(fd.value / lossA);
        gname = "visual_tail";
      } else if (fd.kind == "visw") {
        fd.dtheta = std::log(fd.value);
        gname = "visual";
      } else if (fd.kind == "imuw") {
        fd.dtheta = std::log(fd.value);
        gname = "inertial";
      } else {
        std::cerr << "--sensitivity-fd: unknown kind '" << fd.kind << "' (huber, visw, imuw)" << std::endl;
        return false;
      }
      std::vector<Vec3> dth;
      if (groupIdx.count(gname) && groupRhs[groupIdx.at(gname)] >= 0) {
        const int q = groupIdx.at(gname);
        for (int f = 0; f < nF; f++) {
          fd.pred[f] = fd.dtheta * dF[q][f];
          fd.predOther[f] = dFOther.empty() ? kNaN : fd.dtheta * dFOther[q][f];
        }
        // (the group's dx is not kept: the position prediction from the rig file written above)
        std::ifstream in(dir / ("dx_" + gname + ".csv"));
        std::string line;
        std::getline(in, line);
        std::getline(in, line);
        while (std::getline(in, line)) {
          double v[11];
          if (std::sscanf(
                  line.c_str(),
                  "%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf",
                  v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6, v + 7, v + 8, v + 9, v + 10) == 11) {
            fd.predDp.push_back(fd.dtheta * Vec3(v[5], v[6], v[7]));
          }
        }
      }
      fds.push_back(fd);
    }
  }
  rhs.clear();
  for (auto& gr : groups) {
    gr.g.resize(0);
  }

  std::vector<double> backup(opt.variableBackupSize());
  opt.backupVariables(backup);
  auto& reproj = problem.reprojErrorLoss();
  auto& imuLoss = problem.imuErrorLoss();
  const double k0 = std::sqrt(reproj.k2), a0 = reproj.a, w0 = reproj.weight, wi0 = imuLoss.weight;
  Optimizer::Settings fsSettings = passSettings;
  fsSettings.maxNumIterations = o.fdIterations;
  fsSettings.damping = o.fdDamping;
  if (o.fdFullIterations && fsSettings.userConvergedCallback) {
    // the pass's stop rule still runs (it prints the steps) but never ends a re-optimization
    auto stopRule = fsSettings.userConvergedCallback;
    fsSettings.userConvergedCallback = [stopRule](int nIt) {
      stopRule(nIt);
      return false;
    };
  }
  auto rigPoses = [&]() {
    std::vector<SE3> out;
    for (const int64_t r : rigsSorted) {
      out.push_back(problem.inertialPose(r).T_bodyImu_world.value.inverse());
    }
    return out;
  };
  auto runOne = [&](const Fd* fd, std::vector<double>& E, std::vector<SE3>& poses) {
    opt.restoreVariables(backup);
    refresh();
    if (fd) {
      if (fd->kind == "huber") {
        reproj.setSize(fd->value, k0);
      } else if (fd->kind == "visw") {
        reproj.weight = w0 * fd->value;
      } else if (fd->kind == "imuw") {
        imuLoss.weight = wi0 * fd->value;
      }
    }
    std::cout << fmt::format(
                     "Sensitivity, finite difference: re-optimization {} ({:.1f} s)",
                     fd ? fmt::format("{}:{:g}", fd->kind, fd->value) : std::string("base (nothing changed)"),
                     elapsed())
              << std::endl;
    optimize(fsSettings);
    E.assign(nF, kNaN);
    for (int f = 0; f < nF; f++) {
      if (!funs[f].linear) {
        E[f] = evalE(problem, tags, funs[f]);
      }
    }
    poses = rigPoses();
    reproj.setSize(a0, k0);
    reproj.weight = w0;
    imuLoss.weight = wi0;
  };
  std::vector<double> Ebase;
  std::vector<SE3> posesBase;
  runOne(nullptr, Ebase, posesBase);
  // the base's own drift from the converged state (should be small against the measured changes)
  std::vector<double> baseDrift(nF, kNaN);
  {
    const auto p0 = [&] {
      opt.restoreVariables(backup);
      refresh();
      return rigPoses();
    }();
    std::vector<Vec3> dp(numRigs), dth(numRigs);
    for (int64_t j = 0; j < numRigs; j++) {
      dp[j] = posesBase[j].translation() - p0[j].translation();
      dth[j] = (posesBase[j].so3() * p0[j].so3().inverse()).log();
    }
    for (int f = 0; f < nF; f++) {
      baseDrift[f] = funs[f].linear ? linearValue(funs[f], dp, dth) : Ebase[f] - Fval[f];
    }
  }
  std::ofstream fdOut(dir / "fd.csv");
  fdOut << "kind,value,dtheta,functional,unit,base_drift,measured,predicted,ratio,predicted_" << otherName
        << ",ratio_" << otherName << ",traj_pred_rms_m,traj_meas_rms_m,traj_diff_rms_m,traj_slope\n";
  std::ostringstream fdLog;
  fdLog << fmt::format(
      "finite differences (re-optimized from the converged state, {} iterations at most; measured = perturbed - base; "
      "predicted with the {} Hessian, and with the {} one):\n",
      o.fdIterations,
      hessName,
      otherName);
  for (int f = 0; f < nF; f++) {
    fdLog << fmt::format("  base re-optimization moved {} by {}\n", funs[f].name, fmtF(f, baseDrift[f]));
  }
  for (const auto& fd : fds) {
    std::vector<double> E;
    std::vector<SE3> poses;
    runOne(&fd, E, poses);
    std::vector<Vec3> dp(numRigs), dth(numRigs);
    for (int64_t j = 0; j < numRigs; j++) {
      dp[j] = poses[j].translation() - posesBase[j].translation();
      dth[j] = (poses[j].so3() * posesBase[j].so3().inverse()).log();
    }
    // key-rig positions compared without their gauge part (the prediction is in the anchored gauge,
    // the re-optimization drifts in its own): least-squares translation and yaw about the centroid
    // removed from both
    auto degauge = [&](std::vector<Vec3> v) {
      Vec3 pc = Vec3::Zero(), t = Vec3::Zero();
      for (int64_t j = 0; j < numRigs; j++) {
        pc += rigP[j];
        t += v[j];
      }
      pc /= double(numRigs);
      t /= double(numRigs);
      double num = 0.0, den = 0.0;
      for (int64_t j = 0; j < numRigs; j++) {
        const Vec3 r = Vec3::UnitZ().cross(rigP[j] - pc);
        num += r.dot(v[j] - t);
        den += r.squaredNorm();
      }
      const double psi = den > 0.0 ? num / den : 0.0;
      for (int64_t j = 0; j < numRigs; j++) {
        v[j] -= t + psi * Vec3::UnitZ().cross(rigP[j] - pc);
      }
      return v;
    };
    double sp = 0.0, sm = 0.0, sd = 0.0, smp = 0.0;
    if (fd.predDp.size() == size_t(numRigs)) {
      const auto pg = degauge(fd.predDp), mg = degauge(dp);
      for (int64_t j = 0; j < numRigs; j++) {
        sp += pg[j].squaredNorm();
        sm += mg[j].squaredNorm();
        sd += (mg[j] - pg[j]).squaredNorm();
        smp += mg[j].dot(pg[j]);
      }
    }
    const double n = std::max<double>(1.0, double(numRigs));
    const double slope = sp > 0.0 ? smp / sp : kNaN;
    for (int f = 0; f < nF; f++) {
      const double meas = funs[f].linear ? linearValue(funs[f], dp, dth) : E[f] - Ebase[f];
      const double ratio = fd.pred[f] != 0.0 ? meas / fd.pred[f] : kNaN;
      const double ratioO = fd.predOther[f] != 0.0 ? meas / fd.predOther[f] : kNaN;
      fdOut << fmt::format(
          "{},{:g},{:.6g},{},{},{:.6e},{:.6e},{:.6e},{:.4f},{:.6e},{:.4f},{:.6e},{:.6e},{:.6e},{:.4f}\n",
          fd.kind,
          fd.value,
          fd.dtheta,
          funs[f].name,
          funs[f].unit,
          baseDrift[f],
          meas,
          fd.pred[f],
          ratio,
          fd.predOther[f],
          ratioO,
          std::sqrt(sp / n),
          std::sqrt(sm / n),
          std::sqrt(sd / n),
          slope);
      fdLog << fmt::format(
          "  {}:{:g} (d theta {:+.5f}): {:<10} measured {}, predicted {} (ratio {:.3f}), {} {} (ratio {:.3f})\n",
          fd.kind,
          fd.value,
          fd.dtheta,
          funs[f].name,
          fmtF(f, meas),
          fmtF(f, fd.pred[f]),
          ratio,
          otherName,
          fmtF(f, fd.predOther[f]),
          ratioO);
    }
    fdLog << fmt::format(
        "  {}:{:g}: key-rig positions (translation and yaw removed), predicted rms {:.4e} m, measured rms {:.4e} m, "
        "difference rms {:.4e} m, slope measured/predicted {:.3f}\n",
        fd.kind,
        fd.value,
        std::sqrt(sp / n),
        std::sqrt(sm / n),
        std::sqrt(sd / n),
        slope);
  }
  fdOut.close();
  {
    std::ofstream out(dir / "summary.txt", std::ios::app);
    out << fdLog.str();
  }
  std::cout << fdLog.str() << std::flush;

  // back to the converged state
  opt.restoreVariables(backup);
  refresh();
  std::cout << fmt::format("Sensitivity: written to {}, state restored ({:.1f} s)", dir.string(), elapsed())
            << std::endl;
  return true;
}

} // namespace visual_inertial_ba
