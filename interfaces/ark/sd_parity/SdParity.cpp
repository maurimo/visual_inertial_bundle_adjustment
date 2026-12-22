// sd_parity (2026-12-10, parity work SD_VIBA_MAPPING.md): SLAM Dunk's batch problem (batch_joint.cpp in
// ~/vio_ref/slam_dunk_parity/native), built and solved with VI-BA's optimizer (small_thing).
//
// The same data (SLAM Dunk's input.bin with its .weights/.obsweights/.meta/.stereo/.camtime/.candidates), the same
// variables (key-frame pose 7-blocks with Ceres' quaternion manifold, velocities, SD's points, 5 s chunks of biases,
// stereo extrinsics and focals, global gravity / accelerometer alignment and scale / gyro matrix / time offsets /
// gyro thermal scale / bias temperature slope), the same factors (formulas ported from SD's sources, same
// operation order), the same losses (Huber / Cauchy on the raw residual, point weight and precision outside:
// family * rho(precision * s)), and SD's three-pass schedule (outlier cut, adaptive and late loss scales, track
// recovery, final pass on frozen calibration, acceptance).
//
// Configuration: SD's environment variables with SD's defaults (pass the receipt's native environment); switches
// this port does not implement abort the run.
//
// Modes:
//   sd_parity eval  <input.bin> <build.state> <values.state|-> <out prefix>
//       problem of the build state's pass, at the values of values.state (default: the build state);
//       writes <out>.totals.txt / .visual.csv / .inertial.csv / .other.csv like SD's PARITY_DUMP
//   sd_parity pass  <input.bin> <build.state> <out prefix>
//       solve that pass from the build state; writes <out>.state and the dumps at its end
//   sd_parity run   <input.bin> <work out dir> [start.state]
//       SD's whole schedule from SD's input state (or from a state); writes ba.txt and its sidecars in SD's
//       formats into the directory (for SD's fuse.py), plus <dir>/sdp.p<k>{s,e}.* dumps and states
// Bisection switches (VI-BA's pieces in SD's problem; all off by default = SD exactly):
//   SDP_TIE_LEFT=1   VI-BA's camera layout: the left camera (SD's camera 1) rigid to the body at factory, the right
//                    camera (SD's camera 0) per chunk in body axes, walking (EXTR_RW rad, 0.5 mm) with its baseline
//                    prior |t_B1 - t_B0| = factory; SD: right camera rigid, left camera = right camera x T_01 per chunk
//   SDP_GYRO_SCALE_RW=<std per chunk>  VI-BA's per-window gyro scale: a 3-vector per chunk added to the diagonal of
//                    the global gyro matrix in the inertial factor (and its re-integration), walk of this std from
//                    chunk to chunk (VI-BA stock 1e-10 /s: 2.236e-5 per 5 s), chunk 0 held at 0 (prior 1e-9); frozen
//                    with the calibration in the final pass. Kept in memory only (not in the SDST1 files; fuse.py's
//                    dense interpolation uses the global matrix).
//   SDP_IMU_SHIFT_MS=<ms>  constant added to the camera-IMU offset tm0 where the IMU series is re-sampled (VI-BA's
//                    half-sample hold = a constant time shift of the held samples; tm0 and its prior unchanged)
//   SDP_VIBA_WEIGHT=1  VI-BA's visual weighting in every pass: loss on the whitened residual, rho(pw ow r^2) (SD: passes
//                    0, 1 pw rho(r^2), final pass pw rho(ow r^2)); robust scales as SD's
//   SDP_PLS_STATE_VEL=1  PLS displacement from the velocity state at the start of each pass (VI-BA estimates it; SD:
//                    the input VIO velocity, the pass-1 velocity in the final pass)
//   SDP_NO_FREEZE=1  the final pass keeps the calibration free (VI-BA has no frozen-calibration pass)
//   SDP_HOLD_POSES=1 (diagnostic) every key-frame pose and velocity held at the start state's values (eg another
//                    estimator's trajectory written into an SD state by par/viba2sd_state.py); the rest free
// Options (environment): SDP_ITERS (max iterations per pass, default 250), SDP_THREADS (4),
//   SDP_REL_TOL (1e-12), SDP_ABS_TOL (0), SDP_VAR_TOL (1e-10), SDP_DAMPING (1e-5), SDP_MAX_SECONDS (per pass, 600)

#include "SdMath.h"

#include <small_thing/Optimizer.h>
#include <small_thing/SoftLoss.h>

#include <chrono>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>

namespace sdp {

// key-frame pose: SD's 7-block (q w,x,y,z ; p) with ceres::ProductManifold<QuaternionManifold, Euclidean<3>>
struct SdPose {
  Q q;
  V3 p;
};
// stereo chunk rotation / translation (camera 1 into camera 0): SD's StereoRotationManifold /
// StereoTranslationManifold, increments in body axes (bfs = body_from_stereo = reference rotation)
struct SdRotB {
  Q q;
  M3 bfs;
};
struct SdTransB {
  V3 t;
  M3 bfs;
};

// ceres::QuaternionManifold::Plus
inline Q ceresQuatPlus(const Q& x, const V3& d) {
  const double n = d.norm();
  if (std::fpclassify(n) == FP_ZERO) {
    return x;
  }
  const double s = std::sin(n) / n;
  Q qd(std::cos(n), s * d.x(), s * d.y(), s * d.z());
  return qd * x;
}
inline V3 ceresQuatMinus(const Q& y, const Q& x) {
  Q qd = y * x.conjugate();
  const double sn = qd.vec().norm();
  if (sn == 0.0) {
    return V3::Zero();
  }
  const double n = std::atan2(sn, qd.w());
  return qd.vec() * (n / sn);
}

} // namespace sdp

namespace small_thing {

template <>
struct VarSpec<sdp::SdPose> {
  static constexpr int DataDimSpec = 7;
  static constexpr int TangentDimSpec = 6;
  using DataType = sdp::SdPose;
  template <typename Derived>
  static double applyBoxPlus(DataType& value, const Eigen::MatrixBase<Derived>& step) {
    const Eigen::Vector3d dq = step.template head<3>(), dp = step.template tail<3>();
    value.q = sdp::ceresQuatPlus(value.q, dq);
    value.p += dp;
    return std::max(
        dq.template lpNorm<Eigen::Infinity>(),
        dp.template lpNorm<Eigen::Infinity>() / (1.0 + value.p.template lpNorm<Eigen::Infinity>()));
  }
  template <typename Derived>
  static void boxMinus(const DataType& value, const DataType& base, Eigen::MatrixBase<Derived>& delta) {
    delta.template head<3>() = sdp::ceresQuatMinus(value.q, base.q);
    delta.template tail<3>() = value.p - base.p;
  }
  template <typename Derived>
  static void getData(const DataType& value, Eigen::MatrixBase<Derived>& data) {
    data << value.q.w(), value.q.x(), value.q.y(), value.q.z(), value.p;
  }
  template <typename Derived>
  static void setData(DataType& value, const Eigen::MatrixBase<Derived>& data) {
    value.q = sdp::Q(data[0], data[1], data[2], data[3]);
    value.p = data.template tail<3>();
  }
};

template <>
struct VarSpec<sdp::SdRotB> {
  static constexpr int DataDimSpec = 4;
  static constexpr int TangentDimSpec = 3;
  using DataType = sdp::SdRotB;
  template <typename Derived>
  static double applyBoxPlus(DataType& value, const Eigen::MatrixBase<Derived>& step) {
    const Eigen::Vector3d local = value.bfs.transpose() * Eigen::Vector3d(step);
    value.q = sdp::ceresQuatPlus(value.q, local);
    return step.template lpNorm<Eigen::Infinity>();
  }
  template <typename Derived>
  static void boxMinus(const DataType& value, const DataType& base, Eigen::MatrixBase<Derived>& delta) {
    delta = base.bfs * sdp::ceresQuatMinus(value.q, base.q);
  }
  template <typename Derived>
  static void getData(const DataType& value, Eigen::MatrixBase<Derived>& data) {
    data << value.q.w(), value.q.x(), value.q.y(), value.q.z();
  }
  template <typename Derived>
  static void setData(DataType& value, const Eigen::MatrixBase<Derived>& data) {
    value.q = sdp::Q(data[0], data[1], data[2], data[3]);
  }
};

template <>
struct VarSpec<sdp::SdTransB> {
  static constexpr int DataDimSpec = 3;
  static constexpr int TangentDimSpec = 3;
  using DataType = sdp::SdTransB;
  template <typename Derived>
  static double applyBoxPlus(DataType& value, const Eigen::MatrixBase<Derived>& step) {
    value.t += value.bfs.transpose() * Eigen::Vector3d(step);
    return step.template lpNorm<Eigen::Infinity>() / (1.0 + value.t.template lpNorm<Eigen::Infinity>());
  }
  template <typename Derived>
  static void boxMinus(const DataType& value, const DataType& base, Eigen::MatrixBase<Derived>& delta) {
    delta = base.bfs * (value.t - base.t);
  }
  template <typename Derived>
  static void getData(const DataType& value, Eigen::MatrixBase<Derived>& data) {
    data = value.t;
  }
  template <typename Derived>
  static void setData(DataType& value, const Eigen::MatrixBase<Derived>& data) {
    value.t = data;
  }
};

} // namespace small_thing

namespace sdp {

using small_thing::isNull;
using small_thing::NullRef;
using small_thing::Variable;
template <int R, int C>
using JRef = Eigen::Ref<Eigen::Matrix<double, R, C>>;

[[noreturn]] void fatal(const std::string& msg) {
  std::cerr << "sd_parity: " << msg << std::endl;
  std::exit(2);
}

// Ceres' Huber / Cauchy losses; the scaled and precision-weighted forms of SD:
// rho(s) = family * base(precision * s) (ScaledLoss: precision = 1; PrecisionLoss: precision = observation weight)
struct SdLoss : small_thing::Loss {
  int kind = 0; // 0 none, 1 Huber, 2 Cauchy
  double a = 1, b = 1, c = 1, family = 1, precision = 1;
  static SdLoss make(int kind, double scale, double family, double precision) {
    SdLoss l;
    l.kind = kind;
    l.a = scale;
    l.b = scale * scale;
    l.c = 1.0 / l.b;
    l.family = family;
    l.precision = precision;
    return l;
  }
  inline void base(double s, double* rho) const {
    if (kind == 1) {
      if (s > b) {
        const double r = std::sqrt(s);
        rho[0] = 2.0 * a * r - b;
        rho[1] = std::max(std::numeric_limits<double>::min(), a / r);
        rho[2] = -rho[1] / (2.0 * s);
      } else {
        rho[0] = s;
        rho[1] = 1.0;
        rho[2] = 0.0;
      }
    } else if (kind == 2) {
      const double sum = 1.0 + s * c;
      const double inv = 1.0 / sum;
      rho[0] = b * std::log(sum);
      rho[1] = std::max(std::numeric_limits<double>::min(), inv);
      rho[2] = -c * (inv * inv);
    } else {
      rho[0] = s;
      rho[1] = 1.0;
      rho[2] = 0.0;
    }
  }
  inline void full(double s, double* rho) const {
    if (precision != 1.0) {
      base(precision * s, rho);
      rho[0] *= family;
      rho[1] *= family * precision;
      rho[2] *= family * precision * precision;
    } else {
      base(s, rho);
      if (family != 1.0) {
        rho[0] *= family;
        rho[1] *= family;
        rho[2] *= family;
      }
    }
  }
  inline double val(double s) const {
    double r[3];
    full(s, r);
    return r[0];
  }
  inline double der(double s) const {
    double r[3];
    full(s, r);
    return r[1];
  }
  inline std::pair<double, double> jet2(double s) const {
    double r[3];
    full(s, r);
    return {r[0], r[1]};
  }
  inline std::tuple<double, double, double> jet3(double s) const {
    double r[3];
    full(s, r);
    return {r[0], r[1], r[2]};
  }
};

template <typename T>
void rd(std::ifstream& f, T* p, size_t n) {
  f.read(reinterpret_cast<char*>(p), n * sizeof(T));
}

// ---------------------------------------------------------------------------------------------------------------
// SD's input packet and the derived constants
struct Input {
  std::string path;
  int N = 0, P0 = 0, O0 = 0, I = 0;
  double K[32], ext[14];
  std::vector<double> times;
  std::vector<Pose> poses; // input key-frame states (SD: initialposes)
  std::vector<std::array<double, 3>> points;
  std::vector<std::array<double, 5>> obs;
  std::vector<Imu> baseimu;
  std::vector<double> point_weights, observation_weights;
  std::vector<std::array<double, 7>> metadata;
  double heights[2] = {480, 480};
  std::vector<std::array<double, 2>> camera_offsets;
  bool usepls = false, usetemp = false;
  double chunkdt = 30;
  int NC = 0;
  std::vector<int> ci;
  std::vector<double> chunk_temperature;
  double B = 0; // factory stereo baseline length
};

void checkUnsupported() {
  for (const char* n :
       {"HOLD_POSES", "SPLIT_STEREO", "CAMERA_ONLY", "FACTORIAL_STATIC_CAMERA", "PRINCIPAL_ONLY", "REFINE_INTR",
        "EARTH", "POINT_PRIOR", "AUTODIFF", "BLUR_OUTLIER", "PLS_REFINE", "BIAS_LINEAR", "MIDPOINT", "OBS_MOTION",
        "OBS_VELOCITY", "LOSS_SCALE_FIXED", "LATE_LOSS_SCALE_FIXED", "FIXED_OBS", "RECOVER", "CAMERA_TIME"}) {
    if (envset(n)) {
      fatal(std::string("switch not implemented in the port: ") + n);
    }
  }
  if (envset("ACC_SCALE") && !envset("ACC_CROSS")) {
    fatal("ACC_SCALE without ACC_CROSS (subset manifold) not implemented");
  }
  if (envset("BG_PRIOR") || envset("GSENS_PRIOR")) {
    // BG_PRIOR is read below with SD's default; GSENS_PRIOR is unused by SD's GyroPrior
  }
}

Input loadInput(const std::string& path) {
  Input in;
  in.path = path;
  {
    std::ifstream convention(path + ".stereo");
    std::string schema;
    convention >> schema;
    if (schema != "stereo-reference-v1") {
      fatal("expected a stereo-reference-v1 packet");
    }
  }
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    fatal("cannot read " + path);
  }
  int64_t H[4];
  rd(f, H, 4);
  in.N = H[0];
  in.P0 = H[1];
  in.O0 = H[2];
  in.I = H[3];
  rd(f, in.K, 32);
  rd(f, in.ext, 14);
  in.times.resize(in.N);
  rd(f, in.times.data(), in.N);
  in.poses.resize(in.N);
  for (auto& s : in.poses) {
    rd(f, s.q, 4);
    rd(f, s.p, 3);
  }
  for (auto& s : in.poses) {
    rd(f, s.v, 3);
  }
  in.points.resize(in.P0);
  for (auto& p : in.points) {
    rd(f, p.data(), 3);
  }
  in.obs.resize(in.O0);
  for (auto& o : in.obs) {
    rd(f, o.data(), 5);
  }
  imu.resize(in.I);
  for (auto& s : imu) {
    double x[7];
    rd(f, x, 7);
    s.t = x[0];
    s.w = Map<V3>(x + 1);
    s.a = Map<V3>(x + 4);
  }
  if (!f) {
    fatal("short read of " + path);
  }
  std::cerr << "LOADED " << in.N << " " << in.P0 << " " << in.O0 << " " << in.I << std::endl;
  in.point_weights.assign(in.P0, 1.0);
  in.observation_weights.assign(in.O0, 1.0);
  if (envset("SCALE_WEIGHT")) {
    std::ifstream wf(path + ".obsweights", std::ios::binary);
    if (wf) {
      rd(wf, in.observation_weights.data(), in.O0);
    }
  }
  {
    std::ifstream wf(path + ".weights", std::ios::binary);
    if (wf) {
      rd(wf, in.point_weights.data(), in.P0);
    }
  }
  for (double& w : in.point_weights) {
    if (!std::isfinite(w) || w <= 0 || w > 1) {
      w = 1;
    }
  }
  in.metadata.assign(in.N, {0, 0, 0, 0, 0, 0, 0});
  in.usepls = envset("PLS_REFINE") || envset("PLS_FIXED") || envset("PLS_FROZEN");
  in.usetemp = envset("THERMAL");
  if (in.usepls || in.usetemp || envset("BIAS_THERMAL")) {
    std::ifstream meta(path + ".meta", std::ios::binary);
    if (!meta) {
      fatal("missing image metadata");
    }
    rd(meta, in.heights, 2);
    for (auto& x : in.metadata) {
      rd(meta, x.data(), 7);
    }
  }
  if (in.usetemp) {
    const int N = in.N;
    auto& times = in.times;
    auto& metadata = in.metadata;
    for (auto& m : metadata) {
      gyroTref += .5 * (m[5] + m[6]) / N;
    }
    size_t j = 0;
    for (auto& z : imu) {
      while (j + 2 < times.size() && times[j + 1] < z.t) {
        j++;
      }
      double w = std::clamp(
          (z.t - times[j]) / (times[std::min(j + 1, times.size() - 1)] - times[j]), 0., 1.);
      double a = .5 * (metadata[j][5] + metadata[j][6]),
             b = .5 * (metadata[std::min(j + 1, times.size() - 1)][5] +
                       metadata[std::min(j + 1, times.size() - 1)][6]);
      z.temp = (1 - w) * a + w * b - gyroTref;
    }
  }
  in.camera_offsets.assign(in.N, {0, 0});
  {
    std::ifstream offsets(path + ".camtime", std::ios::binary);
    if (offsets) {
      for (auto& x : in.camera_offsets) {
        rd(offsets, x.data(), 2);
      }
    }
  }
  in.chunkdt = envd("CHUNK_DT", 30);
  const double duration = in.times.back() - in.times.front();
  in.NC = int(duration / in.chunkdt) + 1;
  in.ci.resize(in.N);
  for (int i = 0; i < in.N; i++) {
    in.ci[i] = std::min(in.NC - 1, int((in.times[i] - in.times.front()) / in.chunkdt));
  }
  in.B = (Map<const V3>(in.ext + 4) - Map<const V3>(in.ext + 11)).norm();
  in.chunk_temperature.assign(in.NC, 0);
  std::vector<double> chunk_count(in.NC, 0);
  for (int i = 0; i < in.N; i++) {
    in.chunk_temperature[in.ci[i]] += .5 * (in.metadata[i][5] + in.metadata[i][6]);
    chunk_count[in.ci[i]]++;
  }
  for (int k = 0; k < in.NC; k++) {
    in.chunk_temperature[k] = chunk_count[k] > 0 ? in.chunk_temperature[k] / chunk_count[k]
                                                 : (k ? in.chunk_temperature[k - 1] : 0);
  }
  in.baseimu = imu;
  return in;
}

// ---------------------------------------------------------------------------------------------------------------
// The estimator state (SD's arrays), and its file format (written by SD's PARITY_STAGES dumps, "SDST1")
struct State {
  int pass = 0;
  std::vector<Pose> poses;
  std::vector<std::array<double, 3>> points;
  std::vector<std::array<double, 5>> obs;
  std::vector<double> observation_weights, point_weights;
  std::vector<char> used;
  std::vector<std::array<double, 3>> bg, ba, stereo_t;
  std::vector<std::array<double, 4>> stereo_q, fcs;
  double g[3], ar[3], sc[6], gm[9], gt[3], tm[2], bias_temp[3], earth[3], intr[12], pls[1];
  double robust_scale = 1, gyroTref = 0;
  bool whiten = false;
  std::vector<std::array<double, 3>> gsc; // SDP_GYRO_SCALE_RW only (empty otherwise; not in the file)
};

State readState(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    fatal("cannot read state " + path);
  }
  int64_t h[6];
  rd(f, h, 6);
  if (h[0] != 0x5344535431LL) {
    fatal("not an SDST1 state: " + path);
  }
  const int64_t N = h[1], P = h[2], O = h[3], NC = h[4];
  State s;
  s.pass = int(h[5]);
  s.poses.resize(N);
  for (auto& x : s.poses) {
    rd(f, x.q, 4);
    rd(f, x.p, 3);
    rd(f, x.v, 3);
  }
  s.points.resize(P);
  for (auto& x : s.points) {
    rd(f, x.data(), 3);
  }
  s.obs.resize(O);
  for (auto& x : s.obs) {
    rd(f, x.data(), 5);
  }
  s.observation_weights.resize(O);
  rd(f, s.observation_weights.data(), O);
  s.point_weights.resize(P);
  rd(f, s.point_weights.data(), P);
  s.used.resize(P);
  for (int64_t p = 0; p < P; p++) {
    double u;
    rd(f, &u, 1);
    s.used[p] = u != 0;
  }
  s.bg.resize(NC);
  s.ba.resize(NC);
  s.stereo_q.resize(NC);
  s.stereo_t.resize(NC);
  s.fcs.resize(NC);
  for (auto& x : s.bg) {
    rd(f, x.data(), 3);
  }
  for (auto& x : s.ba) {
    rd(f, x.data(), 3);
  }
  for (auto& x : s.stereo_q) {
    rd(f, x.data(), 4);
  }
  for (auto& x : s.stereo_t) {
    rd(f, x.data(), 3);
  }
  for (auto& x : s.fcs) {
    rd(f, x.data(), 4);
  }
  rd(f, s.g, 3);
  rd(f, s.ar, 3);
  rd(f, s.sc, 6);
  rd(f, s.gm, 9);
  rd(f, s.gt, 3);
  rd(f, s.tm, 2);
  rd(f, s.bias_temp, 3);
  rd(f, s.earth, 3);
  rd(f, s.intr, 12);
  rd(f, s.pls, 1);
  rd(f, &s.robust_scale, 1);
  rd(f, &s.gyroTref, 1);
  double wa;
  rd(f, &wa, 1);
  s.whiten = wa != 0;
  if (!f) {
    fatal("short state " + path);
  }
  return s;
}

void writeState(const State& s, const std::string& path) {
  std::ofstream sf(path, std::ios::binary);
  auto wi = [&](int64_t x) { sf.write((const char*)&x, sizeof x); };
  auto wd = [&](const double* x, size_t n) { sf.write((const char*)x, n * sizeof(double)); };
  wi(0x5344535431LL);
  wi(s.poses.size());
  wi(s.points.size());
  wi(s.obs.size());
  wi(s.bg.size());
  wi(s.pass);
  for (auto& x : s.poses) {
    wd(x.q, 4);
    wd(x.p, 3);
    wd(x.v, 3);
  }
  for (auto& x : s.points) {
    wd(x.data(), 3);
  }
  for (auto& o : s.obs) {
    wd(o.data(), 5);
  }
  wd(s.observation_weights.data(), s.obs.size());
  wd(s.point_weights.data(), s.points.size());
  for (char u : s.used) {
    double d = u ? 1. : 0.;
    wd(&d, 1);
  }
  for (auto& x : s.bg) {
    wd(x.data(), 3);
  }
  for (auto& x : s.ba) {
    wd(x.data(), 3);
  }
  for (auto& x : s.stereo_q) {
    wd(x.data(), 4);
  }
  for (auto& x : s.stereo_t) {
    wd(x.data(), 3);
  }
  for (auto& x : s.fcs) {
    wd(x.data(), 4);
  }
  wd(s.g, 3);
  wd(s.ar, 3);
  wd(s.sc, 6);
  wd(s.gm, 9);
  wd(s.gt, 3);
  wd(s.tm, 2);
  wd(s.bias_temp, 3);
  wd(s.earth, 3);
  wd(s.intr, 12);
  wd(s.pls, 1);
  wd(&s.robust_scale, 1);
  wd(&s.gyroTref, 1);
  double wa = s.whiten ? 1. : 0.;
  wd(&wa, 1);
}

// SD's initial state from its input packet (batch_joint.cpp before the pass loop)
State initialState(const Input& in) {
  State s;
  s.pass = 0;
  s.poses = in.poses;
  s.points = in.points;
  s.obs = in.obs;
  s.observation_weights = in.observation_weights;
  s.point_weights = in.point_weights;
  s.used.assign(in.P0, 0);
  for (auto& o : s.obs) {
    s.used[int(o[2])] = 1;
  }
  const int NC = in.NC;
  const StereoReference ref(in.ext);
  s.stereo_q.resize(NC);
  s.stereo_t.resize(NC);
  s.bg.assign(NC, {0, 0, 0});
  s.ba.assign(NC, {0, 0, 0});
  s.fcs.resize(NC);
  for (int k = 0; k < NC; k++) {
    if (envset("SDP_TIE_LEFT")) {
      std::copy(in.ext, in.ext + 4, s.stereo_q[k].begin());
      std::copy(in.ext + 4, in.ext + 7, s.stereo_t[k].begin());
    } else {
      ref.relative(in.ext + 7, in.ext + 11, s.stereo_q[k].data(), s.stereo_t[k].data());
    }
    s.fcs[k] = {in.K[0], in.K[1], in.K[16], in.K[17]};
  }
  // gravity from the zero-bias integrals of the unshifted series
  V3 av = V3::Zero();
  for (int i = 0; i < in.N - 1; i++) {
    const Pre z = integ_left(in.times[i], in.times[i + 1], V3::Zero(), V3::Zero());
    av += in.poses[i].rot() * z.v;
  }
  V3 grav = -av.normalized() * 9.806;
  s.g[0] = grav.x();
  s.g[1] = grav.y();
  s.g[2] = grav.z();
  s.tm[0] = 0;
  s.tm[1] = envd("ACC_TIME_INITIAL", 0);
  for (double* x : {s.ar, s.gt, s.bias_temp, s.earth}) {
    std::fill(x, x + 3, 0.);
  }
  std::fill(s.sc, s.sc + 6, 0.);
  std::fill(s.gm, s.gm + 9, 0.);
  std::fill(s.intr, s.intr + 12, 0.);
  s.pls[0] = envd("PLS_INITIAL", 1);
  s.robust_scale = envd("SOFT_CAUCHY", 1.);
  s.gyroTref = gyroTref;
  s.whiten = false;
  return s;
}

// ---------------------------------------------------------------------------------------------------------------
// one pass of SD's problem
enum Family {
  F_INERTIAL,
  F_VISUAL,
  F_PLS_PRIOR,
  F_BIAS_TEMP_SLOPE,
  F_EARTH,
  F_FIRST_VEL,
  F_BASELINE,
  F_BG_PRIOR,
  F_BA_PRIOR,
  F_STEREO_ROT_WALK,
  F_STEREO_TRANS_WALK,
  F_BG_WALK,
  F_BA_WALK,
  F_GRAVITY_NORM,
  F_ACC_ALIGN,
  F_FOCAL_PRIOR,
  F_FOCAL_ASPECT,
  F_FOCAL_WALK,
  F_INTR_PRIOR,
  F_TIME_PRIOR,
  F_GYRO_THERMAL,
  F_GYRO_MATRIX,
  F_ACC_SCALE,
  F_GSC_PRIOR,
  F_GSC_WALK,
  F_COUNT
};
const char* familyName[F_COUNT] = {
    "inertial",
    "visual",
    "pls_prior",
    "gyro_bias_temp_slope_prior",
    "earth_rate_prior",
    "first_velocity_prior",
    "stereo_baseline_norm",
    "gyro_bias_prior",
    "accel_bias_prior",
    "stereo_rotation_walk",
    "stereo_translation_walk",
    "gyro_bias_walk",
    "accel_bias_walk",
    "gravity_norm_prior",
    "accel_alignment_prior",
    "focal_prior",
    "focal_aspect",
    "focal_walk",
    "intrinsics_prior",
    "time_offset_prior",
    "gyro_thermal_scale_prior",
    "gyro_matrix_prior",
    "accel_scale_cross_prior",
    "gyro_scale_chunk_prior",
    "gyro_scale_chunk_walk"};

struct Term {
  int fam, k, c;
  int64_t j; // observation index (visual), key-frame index (inertial)
  const SdLoss* loss;
  std::function<Eigen::VectorXd()> resid;
};

using V3Var = Variable<V3>;

struct PassProblem {
  const Input& in;
  State st; // build state (pass, observation set, losses, linearization points)
  int pass;
  bool finalRefine;
  StereoReference ref;
  std::unique_ptr<small_thing::Optimizer> opt;
  std::deque<Variable<SdPose>> poseVars;
  std::deque<V3Var> velVars, pointVars, bgVars, baVars;
  std::deque<Variable<SdRotB>> sqVars;
  std::deque<Variable<SdTransB>> stVars;
  std::deque<Variable<V2>> focVars; // 2 per chunk (camera 0, 1)
  std::unique_ptr<V3Var> gVar, arVar, gtVar, btVar;
  std::unique_ptr<Variable<V6>> scVar;
  std::unique_ptr<Variable<V9>> gmVar;
  std::unique_ptr<Variable<V2>> tmVar;
  std::deque<V3Var> gscVars; // SDP_GYRO_SCALE_RW
  double gscRw = envd("SDP_GYRO_SCALE_RW", 0.);
  std::deque<SdLoss> losses;
  std::vector<Term> terms;
  std::vector<Pre> integrals;
  int64_t numFactors = 0;
  // per observation, for the outlier step: residual function without the loss (index = observation index)
  std::vector<int64_t> visualTerm;

  bool tieLeft = envset("SDP_TIE_LEFT");

  PassProblem(const Input& input, const State& s)
      : in(input), st(s), pass(s.pass), finalRefine(envset("FINAL_REFINE")), ref(input.ext) {
    build();
  }

  template <typename F, typename... Vars>
  void addTerm(int fam, int k, int c, int64_t j, const SdLoss* loss, F f, Vars&... vars) {
    auto ptrs = std::make_tuple(&vars...);
    terms.push_back(Term{fam, k, c, j, loss, [f, ptrs]() -> Eigen::VectorXd {
                           return std::apply(
                               [&](auto*... p) -> Eigen::VectorXd {
                                 return Eigen::VectorXd(f(p->value..., ((void)p, NullRef())...));
                               },
                               ptrs);
                         }});
    const bool anyFree = (... || !vars.isSetToConstant());
    if (anyFree) {
      // an rvalue copy: an lvalue would make the store hold a reference to this local
      if (loss) {
        opt->addFactor(F(f), *loss, vars...);
      } else {
        opt->addFactor(F(f), vars...);
      }
      numFactors++;
    }
  }

  void build() {
    const int N = in.N, NC = in.NC;
    opt = std::make_unique<small_thing::Optimizer>();
    shift_imu(in.baseimu, st.tm[0] + 1e-3 * envd("SDP_IMU_SHIFT_MS", 0.), st.tm[1]);

    // ---- variables
    for (int i = 0; i < N; i++) {
      const auto& s = st.poses[i];
      poseVars.emplace_back(SdPose{Q(s.q[0], s.q[1], s.q[2], s.q[3]), V3(s.p[0], s.p[1], s.p[2])});
      velVars.emplace_back(V3(s.v[0], s.v[1], s.v[2]));
      poseVars.back().orderingKey = in.times[i];
      velVars.back().orderingKey = in.times[i];
    }
    poseVars[0].setConstant(); // SD: pr.SetParameterBlockConstant(poses[0].q) (the 7-block)
    if (envset("SDP_HOLD_POSES")) { // (diagnostic: the trajectory of the start state held, everything else free)
      for (auto& v : poseVars) {
        v.setConstant();
      }
      for (auto& v : velVars) {
        v.setConstant();
      }
    }
    for (auto& x : st.points) {
      pointVars.emplace_back(V3(x[0], x[1], x[2]));
    }
    const M3 bfs = tieLeft ? M3::Identity() : M3(ref.rotation.toRotationMatrix());
    for (int k = 0; k < NC; k++) {
      const double key = in.times.front() + k * in.chunkdt;
      bgVars.emplace_back(Map<const V3>(st.bg[k].data()));
      baVars.emplace_back(Map<const V3>(st.ba[k].data()));
      sqVars.emplace_back(SdRotB{Q(st.stereo_q[k][0], st.stereo_q[k][1], st.stereo_q[k][2], st.stereo_q[k][3]), bfs});
      stVars.emplace_back(SdTransB{Map<const V3>(st.stereo_t[k].data()), bfs});
      focVars.emplace_back(V2(st.fcs[k][0], st.fcs[k][1]));
      focVars.emplace_back(V2(st.fcs[k][2], st.fcs[k][3]));
      for (small_thing::VarBase* v : {(small_thing::VarBase*)&bgVars.back(), (small_thing::VarBase*)&baVars.back(),
                                      (small_thing::VarBase*)&sqVars.back(), (small_thing::VarBase*)&stVars.back(),
                                      (small_thing::VarBase*)&focVars[2 * k], (small_thing::VarBase*)&focVars[2 * k + 1]}) {
        v->orderingKey = key;
      }
    }
    gVar = std::make_unique<V3Var>(Map<const V3>(st.g));
    arVar = std::make_unique<V3Var>(Map<const V3>(st.ar));
    gtVar = std::make_unique<V3Var>(Map<const V3>(st.gt));
    btVar = std::make_unique<V3Var>(Map<const V3>(st.bias_temp));
    scVar = std::make_unique<Variable<V6>>(Map<const V6>(st.sc));
    gmVar = std::make_unique<Variable<V9>>(Map<const V9>(st.gm));
    tmVar = std::make_unique<Variable<V2>>(Map<const V2>(st.tm));
    if (gscRw > 0) {
      if (st.gsc.empty()) {
        st.gsc.assign(NC, {0, 0, 0});
      }
      for (int k = 0; k < NC; k++) {
        gscVars.emplace_back(Map<const V3>(st.gsc[k].data()));
        gscVars.back().orderingKey = in.times.front() + k * in.chunkdt;
      }
    }

    // ---- constness (SD's switches)
    const bool frozenCalib = finalRefine && pass == 2 && !envset("SDP_NO_FREEZE");
    if (!envset("BIAS_THERMAL") || frozenCalib) {
      btVar->setConstant();
    }
    if (!envset("ACC_ALIGN") || frozenCalib) {
      arVar->setConstant();
    }
    if (!envset("TIME_REFINE") || frozenCalib) {
      tmVar->setConstant();
    }
    if (!in.usetemp || frozenCalib) {
      gtVar->setConstant();
    }
    if (!envset("GYRO_REFINE") || frozenCalib) {
      gmVar->setConstant();
    }
    if (frozenCalib) {
      for (auto& v : gscVars) {
        v.setConstant();
      }
    }
    if (!envset("ACC_SCALE") || frozenCalib) {
      scVar->setConstant();
    }
    if (frozenCalib) {
      gVar->setConstant();
    }
    for (int k = 0; k < NC; k++) {
      if (envset("FIX_EXTR") || frozenCalib) {
        sqVars[k].setConstant();
        stVars[k].setConstant();
      }
      if (!envset("REFINE_FOCAL") || frozenCalib) {
        focVars[2 * k].setConstant();
        focVars[2 * k + 1].setConstant();
      }
    }

    // points are eliminated first (SD: ordering group 0)
    std::vector<char> usedNow(st.points.size(), 0);
    for (auto& o : st.obs) {
      usedNow[int(o[2])] = 1;
    }
    for (size_t p = 0; p < st.points.size(); p++) {
      if (usedNow[p]) {
        opt->registerVariable(pointVars[p]);
      }
    }
    opt->registeredVariablesToEliminationRange();

    addVisual();
    addPriors();
    addInertial();
  }

  // ---- visual factors (SD: VisualTimed with PLS_FROZEN, StereoVisual for camera 1, PoseVisual)
  void addVisual() {
    const bool cauchy = pass > 0 && envset("SOFT_CAUCHY");
    const int kind = cauchy ? 2 : 1;
    const double scale = cauchy ? st.robust_scale : envd("HUBER_PX", 1.);
    const bool whitenActive = envset("WHITEN_VISUAL") && (!envset("LATE_PRECISION") || pass == 2);
    std::map<double, const SdLoss*> scaled;
    auto scaledLoss = [&](double w) -> const SdLoss* {
      auto& l = scaled[w];
      if (!l) {
        losses.push_back(SdLoss::make(kind, scale, w, 1.0));
        l = &losses.back();
      }
      return l;
    };
    // the fixed camera (SD: camera 0 at ext[0..6]; tie-left: camera 1 at ext[7..13]) and the composition of the
    // chunk variables (SD: T_B1 = T_B0 T_01; tie-left: T_B0 = the variable itself)
    const int fixedCam = tieLeft ? 1 : 0;
    const double* fx = in.ext + 7 * fixedCam;
    const M3 C0 = Q(fx[0], fx[1], fx[2], fx[3]).toRotationMatrix().transpose();
    const V3 et0 = Map<const V3>(fx + 4);
    const V3 refT = tieLeft ? V3::Zero() : ref.translation;
    const Q refQ = tieLeft ? Q::Identity() : ref.rotation;
    visualTerm.assign(st.obs.size(), -1);
    for (size_t j = 0; j < st.obs.size(); j++) {
      const auto& o = st.obs[j];
      const int i = int(o[0]), c = int(o[1]), p = int(o[2]);
      const int k = in.ci[i];
      // loss
      const double ow = st.observation_weights[j], pw = st.point_weights[p];
      const SdLoss* loss;
      if (envset("SDP_VIBA_WEIGHT")) {
        losses.push_back(SdLoss::make(kind, scale, 1.0, pw * ow));
        loss = &losses.back();
      } else if (whitenActive && ow != 1.) {
        losses.push_back(SdLoss::make(kind, scale, pw, ow));
        loss = &losses.back();
      } else {
        loss = scaledLoss(pw * (envset("WHITEN_VISUAL") ? 1. : ow));
      }
      // timing model (SD: timed_visual)
      M3 motion = M3::Identity();
      V3 disp = V3::Zero();
      if (in.usepls) {
        const double ro = .00912 * std::clamp(o[4] / in.heights[c], 0., 1.),
                     ex = std::max(in.metadata[i][c], 1e-6),
                     delay0 = .5 * ro * .01 * (1 + ro / ex) / (1 + .01 * ro / ex);
        double delay = delay0 * st.pls[0];
        delay += in.camera_offsets[i][c];
        const V3 velocity = ((finalRefine && pass == 2 && envset("FINAL_TIMING_VELOCITY")) || envset("SDP_PLS_STATE_VEL"))
            ? Map<const V3>(st.poses[i].v).eval()
            : Map<const V3>(in.poses[i].v).eval();
        const V3 omega(in.metadata[i][2], in.metadata[i][3], in.metadata[i][4]);
        motion = expq(-omega * delay).toRotationMatrix();
        disp = velocity * delay;
      }
      const Visual vis(in.K + 16 * c, o[3], o[4]);
      const double* dd = st.intr + 6 * c; // constant (REFINE_INTR / PRINCIPAL_ONLY not supported)
      std::array<double, 6> ddc;
      std::copy(dd, dd + 6, ddc.begin());
      visualTerm[j] = int64_t(terms.size());
      if (c == fixedCam) {
        auto f = [vis, ddc, motion, disp, C0, et0](
                     const SdPose& T, const V3& X, const V2& ff, JRef<2, 6>&& dT, JRef<2, 3>&& dX,
                     JRef<2, 2>&& dF) -> V2 {
          const M3 Bm = motion * T.q.toRotationMatrix().transpose();
          const V3 delta = X - T.p - disp, body = Bm * delta - et0, pt = C0 * body;
          V2 r;
          const bool needJ = !isNull(dT) || !isNull(dX) || !isNull(dF);
          Matrix<double, 2, 3> G;
          manualProject(vis, pt, ff.data(), ddc.data(), r.data(), needJ ? &G : nullptr);
          if (!isNull(dT)) {
            dT.leftCols<3>() = 2 * G * C0 * Bm * skew(delta);
            dT.rightCols<3>() = -G * C0 * Bm;
          }
          if (!isNull(dX)) {
            dX = G * C0 * Bm;
          }
          if (!isNull(dF)) {
            dF.setZero();
            dF(0, 0) = (r[0] - vis.K[2] + vis.u - ddc[0]) / ff[0];
            dF(1, 1) = (r[1] - vis.K[3] + vis.v - ddc[1]) / ff[1];
          }
          return r;
        };
        addTerm(F_VISUAL, i, c, j, loss, f, poseVars[i], pointVars[p], focVars[2 * k + c]);
      } else {
        auto f = [vis, ddc, motion, disp, refQ, refT](
                     const SdPose& T, const V3& X, const SdRotB& sq, const SdTransB& stt, const V2& ff,
                     JRef<2, 6>&& dT, JRef<2, 3>&& dX, JRef<2, 3>&& dQ, JRef<2, 3>&& dTt,
                     JRef<2, 2>&& dF) -> V2 {
          // StereoReference::compose
          const Q bq = refQ * sq.q;
          const V3 bt = refT + refQ * stt.t;
          const M3 C = Q(bq.w(), bq.x(), bq.y(), bq.z()).toRotationMatrix().transpose();
          const M3 Bm = motion * T.q.toRotationMatrix().transpose();
          const V3 delta = X - T.p - disp, body = Bm * delta - bt, pt = C * body;
          V2 r;
          const bool needJ = !isNull(dT) || !isNull(dX) || !isNull(dQ) || !isNull(dTt) || !isNull(dF);
          Matrix<double, 2, 3> G;
          manualProject(vis, pt, ff.data(), ddc.data(), r.data(), needJ ? &G : nullptr);
          if (!isNull(dT)) {
            dT.leftCols<3>() = 2 * G * C * Bm * skew(delta);
            dT.rightCols<3>() = -G * C * Bm;
          }
          if (!isNull(dX)) {
            dX = G * C * Bm;
          }
          if (!isNull(dQ)) {
            dQ = 2 * G * C * skew(body); // body-axes increment of the composed rotation
          }
          if (!isNull(dTt)) {
            dTt = -G * C;
          }
          if (!isNull(dF)) {
            dF.setZero();
            dF(0, 0) = (r[0] - vis.K[2] + vis.u - ddc[0]) / ff[0];
            dF(1, 1) = (r[1] - vis.K[3] + vis.v - ddc[1]) / ff[1];
          }
          return r;
        };
        addTerm(F_VISUAL, i, c, j, loss, f, poseVars[i], pointVars[p], sqVars[k], stVars[k], focVars[2 * k + c]);
      }
    }
  }

  // ---- priors and walks, in SD's order
  void addPriors() {
    const int NC = in.NC;
    // VecPrior-type: (x - x0) / sig on a 3-vector
    auto vecPrior = [&](int fam, int k, V3Var& v, V3 x0, double sig) {
      auto f = [x0, sig](const V3& x, JRef<3, 3>&& d) -> V3 {
        if (!isNull(d)) {
          d = M3::Identity() / sig;
        }
        V3 r;
        for (int a = 0; a < 3; a++) {
          r[a] = (x[a] - x0[a]) / sig;
        }
        return r;
      };
      addTerm(fam, k, -1, -1, nullptr, f, v);
    };
    auto diff3 = [&](int fam, int k, V3Var& a, V3Var& b, double sig) {
      auto f = [sig](const V3& xa, const V3& xb, JRef<3, 3>&& da, JRef<3, 3>&& db) -> V3 {
        if (!isNull(da)) {
          da = -M3::Identity() / sig;
        }
        if (!isNull(db)) {
          db = M3::Identity() / sig;
        }
        V3 r;
        for (int q = 0; q < 3; q++) {
          r[q] = (xb[q] - xa[q]) / sig;
        }
        return r;
      };
      addTerm(fam, k, -1, -1, nullptr, f, a, b);
    };
    // pls prior (pls constant: PLS_FROZEN / PLS_FIXED; PLS_REFINE not supported) -> constant cost
    if (in.usepls) {
      const double r0 = (st.pls[0] - 1) / envd("PLS_PRIOR", .5);
      constCost[F_PLS_PRIOR] += .5 * r0 * r0;
      constCount[F_PLS_PRIOR] += 1;
    }
    vecPrior(F_BIAS_TEMP_SLOPE, -1, *btVar, V3::Zero(), envd("BIAS_TEMP_SIG", .00005));
    {
      // earth rate: constant (EARTH not supported)
      const double sig = envd("EARTH_SIG", .00005);
      double c = 0;
      for (int a = 0; a < 3; a++) {
        const double r = st.earth[a] / sig;
        c += r * r;
      }
      constCost[F_EARTH] += .5 * c;
      constCount[F_EARTH] += 1;
    }
    vecPrior(F_FIRST_VEL, 0, velVars[0], Map<const V3>(st.poses[0].v), .3);
    const double B = in.B;
    for (int k = 0; k < NC; k++) {
      {
        auto f = [B](const SdTransB& t, JRef<1, 3>&& d) -> Matrix<double, 1, 1> {
          // NormPrior(0, B, .0005) on the relative translation; increment in body axes
          double sum = 0;
          for (int a = 0; a < 3; a++) {
            sum += t.t[a] * t.t[a];
          }
          const double n = std::sqrt(sum);
          if (!isNull(d)) {
            d = (t.t.transpose() / (n * .0005)) * t.bfs.transpose();
          }
          return Matrix<double, 1, 1>((n - B) / .0005);
        };
        if (!envset("NO_BASELINE_PRIOR")) {
          if (tieLeft) {
            const V3 t1 = Map<const V3>(in.ext + 11);
            auto fl = [B, t1](const SdTransB& t, JRef<1, 3>&& d) -> Matrix<double, 1, 1> {
              const V3 dv = t1 - t.t;
              const double n = dv.norm();
              if (!isNull(d)) {
                d = -(dv.transpose() / (n * .0005)) * t.bfs.transpose();
              }
              return Matrix<double, 1, 1>((n - B) / .0005);
            };
            addTerm(F_BASELINE, k, -1, -1, nullptr, fl, stVars[k]);
          } else {
            addTerm(F_BASELINE, k, -1, -1, nullptr, f, stVars[k]);
          }
        }
      }
      vecPrior(
          F_BG_PRIOR, k, bgVars[k], V3::Zero(),
          envd("BG_PRIOR", .002) * (envset("BG_NORMALIZE") ? std::sqrt(double(NC)) : 1.));
      vecPrior(F_BA_PRIOR, k, baVars[k], V3::Zero(), .4);
      if (k > 0) {
        {
          const double sig = envd("EXTR_RW", .001);
          auto f = [sig](const SdRotB& a, const SdRotB& b, JRef<3, 3>&& da, JRef<3, 3>&& db) -> V3 {
            const Q d = a.q.conjugate() * b.q;
            const double sg = d.w() < 0 ? -1. : 1.;
            V3 r;
            for (int q = 0; q < 3; q++) {
              r[q] = (2 / sig) * sg * d.vec()[q];
            }
            if (!isNull(da) || !isNull(db)) {
              const M3 Jw = (2 / sig) * sg * (d.w() * M3::Identity() - skew(d.vec())) *
                  a.q.toRotationMatrix().transpose() * a.bfs.transpose();
              if (!isNull(da)) {
                da = -Jw;
              }
              if (!isNull(db)) {
                db = Jw;
              }
            }
            return r;
          };
          addTerm(F_STEREO_ROT_WALK, k, -1, -1, nullptr, f, sqVars[k - 1], sqVars[k]);
        }
        {
          auto f = [](const SdTransB& a, const SdTransB& b, JRef<3, 3>&& da, JRef<3, 3>&& db) -> V3 {
            if (!isNull(da)) {
              da = -a.bfs.transpose() / .0005;
            }
            if (!isNull(db)) {
              db = b.bfs.transpose() / .0005;
            }
            V3 r;
            for (int q = 0; q < 3; q++) {
              r[q] = (b.t[q] - a.t[q]) / .0005;
            }
            return r;
          };
          addTerm(F_STEREO_TRANS_WALK, k, -1, -1, nullptr, f, stVars[k - 1], stVars[k]);
        }
        {
          const double change = in.chunk_temperature[k] - in.chunk_temperature[k - 1],
                       sig = envd("BIAS_RW", .00015);
          auto f = [change, sig](const V3& a, const V3& b, const V3& slope, JRef<3, 3>&& da, JRef<3, 3>&& db,
                                 JRef<3, 3>&& ds) -> V3 {
            if (!isNull(da)) {
              da = -M3::Identity() / sig;
            }
            if (!isNull(db)) {
              db = M3::Identity() / sig;
            }
            if (!isNull(ds)) {
              ds = -change * M3::Identity() / sig;
            }
            V3 r;
            for (int q = 0; q < 3; q++) {
              r[q] = (b[q] - a[q] - change * slope[q]) / sig;
            }
            return r;
          };
          addTerm(F_BG_WALK, k, -1, -1, nullptr, f, bgVars[k - 1], bgVars[k], *btVar);
        }
        diff3(F_BA_WALK, k, baVars[k - 1], baVars[k], envd("ACC_BIAS_RW", .04));
      }
    }
    {
      auto f = [](const V3& g, JRef<1, 3>&& d) -> Matrix<double, 1, 1> {
        double sum = 0;
        for (int a = 0; a < 3; a++) {
          sum += g[a] * g[a];
        }
        const double n = std::sqrt(sum);
        if (!isNull(d)) {
          d = g.transpose() / (n * .01);
        }
        return Matrix<double, 1, 1>((n - 9.806) / .01);
      };
      addTerm(F_GRAVITY_NORM, -1, -1, -1, nullptr, f, *gVar);
    }
    vecPrior(F_ACC_ALIGN, -1, *arVar, V3::Zero(), envd("ACC_ALIGN_SIG", .01));
    const double fprior = envd("FOCAL_PRIOR", .5) * std::sqrt(double(NC)), frw = envd("FOCAL_RW", .05);
    for (int k = 0; k < NC; k++) {
      for (int c = 0; c < 2; c++) {
        auto& fk = focVars[2 * k + c];
        {
          const double a0 = in.K[16 * c], b0 = in.K[16 * c + 1];
          auto f = [a0, b0, fprior](const V2& x, JRef<2, 2>&& d) -> V2 {
            if (!isNull(d)) {
              d = Eigen::Matrix2d::Identity() / fprior;
            }
            return V2((x[0] - a0) / fprior, (x[1] - b0) / fprior);
          };
          addTerm(F_FOCAL_PRIOR, k, c, -1, nullptr, f, fk);
        }
        if (envset("FOCAL_EQUAL")) {
          auto f = [](const V2& x, JRef<1, 2>&& d) -> Matrix<double, 1, 1> {
            if (!isNull(d)) {
              d(0, 0) = 1 / .05;
              d(0, 1) = -1 / .05;
            }
            return Matrix<double, 1, 1>((x[0] - x[1]) / .05);
          };
          addTerm(F_FOCAL_ASPECT, k, c, -1, nullptr, f, fk);
        }
        if (k > 0) {
          auto f = [frw](const V2& a, const V2& b, JRef<2, 2>&& da, JRef<2, 2>&& db) -> V2 {
            if (!isNull(da)) {
              da = -Eigen::Matrix2d::Identity() / frw;
            }
            if (!isNull(db)) {
              db = Eigen::Matrix2d::Identity() / frw;
            }
            return V2((b[0] - a[0]) / frw, (b[1] - a[1]) / frw);
          };
          addTerm(F_FOCAL_WALK, k, c, -1, nullptr, f, focVars[2 * (k - 1) + c], fk);
        }
      }
    }
    for (int c = 0; c < 2; c++) {
      // intrinsics constant
      const double sig[6] = {.5, .5, .001, .001, .0003, .0003};
      double s = 0;
      for (int q = 0; q < 6; q++) {
        const double r = st.intr[6 * c + q] / sig[q];
        s += r * r;
      }
      constCost[F_INTR_PRIOR] += .5 * s;
      constCount[F_INTR_PRIOR] += 1;
    }
    {
      const double tinitial = envd("ACC_TIME_INITIAL", 0);
      auto f = [tinitial](const V2& x, JRef<2, 2>&& d) -> V2 {
        if (!isNull(d)) {
          d = Eigen::Matrix2d::Identity() / .001;
        }
        return V2(x[0] / .001, (x[1] - tinitial) / .001);
      };
      addTerm(F_TIME_PRIOR, -1, -1, -1, nullptr, f, *tmVar);
    }
    vecPrior(F_GYRO_THERMAL, -1, *gtVar, V3::Zero(), envd("GYRO_TEMP_SIG", .00003));
    {
      const double sig = envd("GYRO_PRIOR", .002);
      auto f = [sig](const V9& x, JRef<9, 9>&& d) -> V9 {
        if (!isNull(d)) {
          d = Eigen::Matrix<double, 9, 9>::Identity() / sig;
        }
        V9 r;
        for (int q = 0; q < 9; q++) {
          r[q] = x[q] / sig;
        }
        return r;
      };
      addTerm(F_GYRO_MATRIX, -1, -1, -1, nullptr, f, *gmVar);
    }
    if (gscRw > 0) {
      vecPrior(F_GSC_PRIOR, 0, gscVars[0], V3::Zero(), 1e-9);
      for (int k = 1; k < in.NC; k++) {
        const double sig = gscRw;
        auto f = [sig](const V3& a, const V3& b, JRef<3, 3>&& da, JRef<3, 3>&& db) -> V3 {
          if (!isNull(da)) {
            da = -M3::Identity() / sig;
          }
          if (!isNull(db)) {
            db = M3::Identity() / sig;
          }
          return (b - a) / sig;
        };
        addTerm(F_GSC_WALK, k, -1, -1, nullptr, f, gscVars[k - 1], gscVars[k]);
      }
    }
    {
      const double a = envd("ACC_SCALE_SIG", .003), b = envd("ACC_CROSS_SIG", .001);
      auto f = [a, b](const V6& x, JRef<6, 6>&& d) -> V6 {
        if (!isNull(d)) {
          d.setZero();
          for (int q = 0; q < 6; q++) {
            d(q, q) = 1 / (q < 3 ? a : b);
          }
        }
        V6 r;
        for (int q = 0; q < 6; q++) {
          r[q] = x[q] / (q < 3 ? a : b);
        }
        return r;
      };
      addTerm(F_ACC_SCALE, -1, -1, -1, nullptr, f, *scVar);
    }
  }

  // ---- inertial factors (SD: PoseInertial(EarthInertial(InertialAnalytic)))
  void addInertial() {
    const int N = in.N;
    const double gs = envd("SIGMA_G", .0025), as = envd("SIGMA_A", .10);
    integrals.resize(N - 1);
    const bool initial = pass == 0 && st.tm[0] == 0 && st.tm[1] == 0;
    for (int i = 0; i < N - 1; i++) {
      const int k = in.ci[i];
      double gme[9];
      std::copy(st.gm, st.gm + 9, gme);
      if (gscRw > 0) {
        gme[0] += st.gsc[k][0];
        gme[4] += st.gsc[k][1];
        gme[8] += st.gsc[k][2];
      }
      // (the initial integrals have gm = 0: SDP_GYRO_SCALE_RW starts at 0 too)
      integrals[i] = initial
          ? integ_left(in.times[i], in.times[i + 1], V3::Zero(), V3::Zero())
          : integ_left(
                in.times[i], in.times[i + 1], Map<const V3>(st.bg[k].data()), Map<const V3>(st.ba[k].data()),
                Map<const V3>(st.ar), Map<const V6>(st.sc), gme, st.tm, st.gt);
    }
    const V3 earth = Map<const V3>(st.earth);
    for (int i = 0; i < N - 1; i++) {
      const int k = in.ci[i];
      const Pre z = integrals[i];
      Matrix<double, 9, 9> W = Matrix<double, 9, 9>::Zero();
      const double sr = gs * std::sqrt(z.dt) + .0001, sv = as * std::sqrt(z.dt),
                   sp = .5 * as * std::sqrt(z.dt) * z.dt + .001;
      W.block<3, 3>(0, 0) = M3::Identity() / sr;
      W.block<3, 3>(3, 3) = M3::Identity() / sv;
      W.block<3, 3>(6, 6) = M3::Identity() / sp;
      const Q qe = expq(earth * z.dt);
      const M3 Rqe = qe.toRotationMatrix();
      auto f = [z, W, qe, Rqe](
                   const SdPose& Ti, const V3& vi, const SdPose& Tj, const V3& vj, const V3& bgv, const V3& bav,
                   const V3& g, const V3& arv, const V6& scv, const V9& gmv, const V2& tmv, const V3& gtv,
                   JRef<9, 6>&& dTi, JRef<9, 3>&& dvi, JRef<9, 6>&& dTj, JRef<9, 3>&& dvj, JRef<9, 3>&& dbg,
                   JRef<9, 3>&& dba, JRef<9, 3>&& dg, JRef<9, 3>&& dar, JRef<9, 6>&& dsc, JRef<9, 9>&& dgm,
                   JRef<9, 2>&& dtm, JRef<9, 3>&& dgt) -> V9 {
        // EarthInertial: q_j -> qe q_j
        const Q qjE = qe * Tj.q;
        const Q qi(Ti.q.w(), Ti.q.x(), Ti.q.y(), Ti.q.z()), qj(qjE.w(), qjE.x(), qjE.y(), qjE.z());
        const M3 Bm = qi.toRotationMatrix().transpose();
        const V3 db = bgv - z.bg, da = bav - z.ba, dar_ = arv - z.ar, dgt_ = gtv - z.gt;
        const V6 dsc_ = scv - z.sc;
        const V9 dg_ = gmv - z.gm;
        const V2 dtime = tmv - z.tm;
        const V3 dr = z.Jr * db + z.Jrg * dg_ + z.Jtr * dtime + z.Jrt * dgt_;
        const Q dq(1., dr[0] * .5, dr[1] * .5, dr[2] * .5), D = z.r * dq,
            er = D.conjugate() * (qi.conjugate() * qj);
        const double sn = er.w() < 0 ? -1. : 1.;
        const V3 U = Tj.p - Ti.p - vi * z.dt - g * (z.dt * z.dt * .5), Vv = vj - vi - g * z.dt;
        const V3 ep = Bm * U - z.p - z.Jpg * db - z.Jpa * da - z.Jarp * dar_ - z.Jscp * dsc_ - z.Jpgm * dg_ -
            z.Jtp * dtime - z.Jpt * dgt_;
        const V3 ev = Bm * Vv - z.v - z.Jvg * db - z.Jva * da - z.Jarv * dar_ - z.Jscv * dsc_ - z.Jvgm * dg_ -
            z.Jtv * dtime - z.Jvt * dgt_;
        V9 raw;
        raw.segment<3>(0) = 2 * sn * er.vec();
        raw.segment<3>(3) = ev;
        raw.segment<3>(6) = ep;
        const V9 out = W * raw;
        const bool anyJ = !isNull(dTi) || !isNull(dvi) || !isNull(dTj) || !isNull(dvj) || !isNull(dbg) ||
            !isNull(dba) || !isNull(dg) || !isNull(dar) || !isNull(dsc) || !isNull(dgm) || !isNull(dtm) ||
            !isNull(dgt);
        if (!anyJ) {
          return out;
        }
        using M93 = Matrix<double, 9, 3>;
        M93 J = M93::Zero();
        const Q cq = D.conjugate() * qi.conjugate();
        M3 Z;
        for (int a = 0; a < 3; a++) {
          Q b(0., a == 0 ? 1. : 0., a == 1 ? 1. : 0., a == 2 ? 1. : 0.);
          Z.col(a) = 2 * sn * (cq * b * qj).vec();
        }
        if (!isNull(dTi)) {
          J.setZero();
          J.block<3, 3>(0, 0) = -Z;
          J.block<3, 3>(3, 0) = 2 * Bm * skew(Vv);
          J.block<3, 3>(6, 0) = 2 * Bm * skew(U);
          dTi.leftCols<3>() = W * J;
          J.setZero();
          J.block<3, 3>(6, 0) = -Bm;
          dTi.rightCols<3>() = W * J;
        }
        if (!isNull(dTj)) {
          J.setZero();
          J.block<3, 3>(0, 0) = Z * Rqe;
          dTj.leftCols<3>() = W * J;
          J.setZero();
          J.block<3, 3>(6, 0) = Bm;
          dTj.rightCols<3>() = W * J;
        }
        if (!isNull(dvi)) {
          J.setZero();
          J.block<3, 3>(3, 0) = -Bm;
          J.block<3, 3>(6, 0) = -Bm * z.dt;
          dvi = W * J;
        }
        if (!isNull(dvj)) {
          J.setZero();
          J.block<3, 3>(3, 0) = Bm;
          dvj = W * J;
        }
        if (!isNull(dg)) {
          J.setZero();
          J.block<3, 3>(3, 0) = -Bm * z.dt;
          J.block<3, 3>(6, 0) = -Bm * (z.dt * z.dt * .5);
          dg = W * J;
        }
        const Q h = z.r.conjugate() * (qi.conjugate() * qj);
        const M3 Hm = -sn * (h.w() * M3::Identity() - skew(h.vec()));
        if (!isNull(dbg)) {
          J.setZero();
          J.block<3, 3>(0, 0) = Hm * z.Jr;
          J.block<3, 3>(3, 0) = -z.Jvg;
          J.block<3, 3>(6, 0) = -z.Jpg;
          dbg = W * J;
        }
        if (!isNull(dba)) {
          J.setZero();
          J.block<3, 3>(3, 0) = -z.Jva;
          J.block<3, 3>(6, 0) = -z.Jpa;
          dba = W * J;
        }
        if (!isNull(dar)) {
          J.setZero();
          J.block<3, 3>(3, 0) = -z.Jarv;
          J.block<3, 3>(6, 0) = -z.Jarp;
          dar = W * J;
        }
        if (!isNull(dsc)) {
          Matrix<double, 9, 6> JS = Matrix<double, 9, 6>::Zero();
          JS.block<3, 6>(3, 0) = -z.Jscv;
          JS.block<3, 6>(6, 0) = -z.Jscp;
          dsc = W * JS;
        }
        if (!isNull(dgt)) {
          J.setZero();
          J.block<3, 3>(0, 0) = Hm * z.Jrt;
          J.block<3, 3>(3, 0) = -z.Jvt;
          J.block<3, 3>(6, 0) = -z.Jpt;
          dgt = W * J;
        }
        if (!isNull(dgm)) {
          Matrix<double, 9, 9> G;
          G.block<3, 9>(0, 0) = Hm * z.Jrg;
          G.block<3, 9>(3, 0) = -z.Jvgm;
          G.block<3, 9>(6, 0) = -z.Jpgm;
          dgm = W * G;
        }
        if (!isNull(dtm)) {
          Matrix<double, 9, 2> T;
          T.block<3, 2>(0, 0) = Hm * z.Jtr;
          T.block<3, 2>(3, 0) = -z.Jtv;
          T.block<3, 2>(6, 0) = -z.Jtp;
          dtm = W * T;
        }
        return out;
      };
      if (gscRw > 0) {
        // the same factor with gm -> gm + diag(gsc_k)
        auto f2 = [f](const SdPose& Ti, const V3& vi, const SdPose& Tj, const V3& vj, const V3& bgv, const V3& bav,
                      const V3& g, const V3& arv, const V6& scv, const V9& gmv, const V2& tmv, const V3& gtv,
                      const V3& gsv, JRef<9, 6>&& dTi, JRef<9, 3>&& dvi, JRef<9, 6>&& dTj, JRef<9, 3>&& dvj,
                      JRef<9, 3>&& dbg, JRef<9, 3>&& dba, JRef<9, 3>&& dg, JRef<9, 3>&& dar, JRef<9, 6>&& dsc,
                      JRef<9, 9>&& dgm, JRef<9, 2>&& dtm, JRef<9, 3>&& dgt, JRef<9, 3>&& dgs) -> V9 {
          V9 ge = gmv;
          ge[0] += gsv[0];
          ge[4] += gsv[1];
          ge[8] += gsv[2];
          if (isNull(dgm) && isNull(dgs)) {
            return f(Ti, vi, Tj, vj, bgv, bav, g, arv, scv, ge, tmv, gtv, std::move(dTi), std::move(dvi),
                     std::move(dTj), std::move(dvj), std::move(dbg), std::move(dba), std::move(dg),
                     std::move(dar), std::move(dsc), NullRef(), std::move(dtm), std::move(dgt));
          }
          Matrix<double, 9, 9> G;
          const V9 r = f(Ti, vi, Tj, vj, bgv, bav, g, arv, scv, ge, tmv, gtv, std::move(dTi), std::move(dvi),
                         std::move(dTj), std::move(dvj), std::move(dbg), std::move(dba), std::move(dg),
                         std::move(dar), std::move(dsc), JRef<9, 9>(G), std::move(dtm), std::move(dgt));
          if (!isNull(dgm)) {
            dgm = G;
          }
          if (!isNull(dgs)) {
            dgs.col(0) = G.col(0);
            dgs.col(1) = G.col(4);
            dgs.col(2) = G.col(8);
          }
          return r;
        };
        addTerm(
            F_INERTIAL, k, -1, i, nullptr, f2, poseVars[i], velVars[i], poseVars[i + 1], velVars[i + 1],
            bgVars[k], baVars[k], *gVar, *arVar, *scVar, *gmVar, *tmVar, *gtVar, gscVars[k]);
      } else {
        addTerm(
            F_INERTIAL, k, -1, i, nullptr, f, poseVars[i], velVars[i], poseVars[i + 1], velVars[i + 1], bgVars[k],
            baVars[k], *gVar, *arVar, *scVar, *gmVar, *tmVar, *gtVar);
      }
    }
  }

  double constCost[F_COUNT] = {0};
  int64_t constCount[F_COUNT] = {0};

  // values of another state (same pass, same observation set) into the variables
  void setValues(const State& v) {
    if (v.obs.size() != st.obs.size() || v.poses.size() != st.poses.size()) {
      fatal("value state does not match the build state (observations / key frames)");
    }
    for (size_t i = 0; i < v.poses.size(); i++) {
      const auto& s = v.poses[i];
      poseVars[i].value = SdPose{Q(s.q[0], s.q[1], s.q[2], s.q[3]), V3(s.p[0], s.p[1], s.p[2])};
      velVars[i].value = V3(s.v[0], s.v[1], s.v[2]);
    }
    for (size_t p = 0; p < v.points.size() && p < pointVars.size(); p++) {
      pointVars[p].value = V3(v.points[p][0], v.points[p][1], v.points[p][2]);
    }
    for (int k = 0; k < in.NC; k++) {
      bgVars[k].value = Map<const V3>(v.bg[k].data());
      baVars[k].value = Map<const V3>(v.ba[k].data());
      sqVars[k].value.q = Q(v.stereo_q[k][0], v.stereo_q[k][1], v.stereo_q[k][2], v.stereo_q[k][3]);
      stVars[k].value.t = Map<const V3>(v.stereo_t[k].data());
      focVars[2 * k].value = V2(v.fcs[k][0], v.fcs[k][1]);
      focVars[2 * k + 1].value = V2(v.fcs[k][2], v.fcs[k][3]);
    }
    gVar->value = Map<const V3>(v.g);
    arVar->value = Map<const V3>(v.ar);
    gtVar->value = Map<const V3>(v.gt);
    btVar->value = Map<const V3>(v.bias_temp);
    scVar->value = Map<const V6>(v.sc);
    gmVar->value = Map<const V9>(v.gm);
    tmVar->value = Map<const V2>(v.tm);
  }

  State extract() const {
    State s = st;
    for (size_t i = 0; i < s.poses.size(); i++) {
      auto& x = s.poses[i];
      const auto& T = poseVars[i].value;
      x.q[0] = T.q.w();
      x.q[1] = T.q.x();
      x.q[2] = T.q.y();
      x.q[3] = T.q.z();
      Map<V3>(x.p) = T.p;
      Map<V3>(x.v) = velVars[i].value;
    }
    for (size_t p = 0; p < s.points.size(); p++) {
      Map<V3>(s.points[p].data()) = pointVars[p].value;
    }
    for (int k = 0; k < in.NC; k++) {
      Map<V3>(s.bg[k].data()) = bgVars[k].value;
      Map<V3>(s.ba[k].data()) = baVars[k].value;
      const Q& q = sqVars[k].value.q;
      s.stereo_q[k] = {q.w(), q.x(), q.y(), q.z()};
      Map<V3>(s.stereo_t[k].data()) = stVars[k].value.t;
      s.fcs[k] = {focVars[2 * k].value[0], focVars[2 * k].value[1], focVars[2 * k + 1].value[0],
                  focVars[2 * k + 1].value[1]};
    }
    Map<V3>(s.g) = gVar->value;
    Map<V3>(s.ar) = arVar->value;
    Map<V3>(s.gt) = gtVar->value;
    Map<V3>(s.bias_temp) = btVar->value;
    Map<V6>(s.sc) = scVar->value;
    Map<V9>(s.gm) = gmVar->value;
    Map<V2>(s.tm) = tmVar->value;
    for (size_t k = 0; k < gscVars.size(); k++) {
      Map<V3>(s.gsc[k].data()) = gscVars[k].value;
    }
    return s;
  }

  struct Totals {
    double cost[F_COUNT] = {0};
    int64_t count[F_COUNT] = {0};
    double grand = 0;
  };

  // evaluate every term at the current variable values; optional dumps in SD's PARITY_DUMP layout
  Totals evaluate(const std::string& prefix, const std::string& label) const {
    Totals t;
    std::vector<double> costs(terms.size());
    std::vector<Eigen::VectorXd> res(terms.size());
    // parallel over chunks of terms (pure functions of the variables)
    const int nThreads = int(envd("SDP_THREADS", 4));
    std::vector<std::thread> pool;
    for (int w = 0; w < nThreads; w++) {
      pool.emplace_back([&, w] {
        for (size_t q = w; q < terms.size(); q += nThreads) {
          res[q] = terms[q].resid();
          const double s = res[q].squaredNorm();
          costs[q] = .5 * (terms[q].loss ? terms[q].loss->val(s) : s);
        }
      });
    }
    for (auto& th : pool) {
      th.join();
    }
    for (size_t q = 0; q < terms.size(); q++) {
      t.cost[terms[q].fam] += costs[q];
      t.count[terms[q].fam]++;
    }
    for (int f = 0; f < F_COUNT; f++) {
      t.cost[f] += constCost[f];
      t.count[f] += constCount[f];
      t.grand += t.cost[f];
    }
    if (!prefix.empty()) {
      FILE* fv = std::fopen((prefix + ".visual.csv").c_str(), "w");
      FILE* fi = std::fopen((prefix + ".inertial.csv").c_str(), "w");
      FILE* fo = std::fopen((prefix + ".other.csv").c_str(), "w");
      std::fprintf(fv, "obs_index,point,kf,cam,u_obs,v_obs,r_u_px,r_v_px,cost,depth_m\n");
      std::fprintf(fi, "i,chunk,r0,r1,r2,r3,r4,r5,r6,r7,r8,cost\n");
      std::fprintf(fo, "type,index,cam,n,cost\n");
      for (size_t q = 0; q < terms.size(); q++) {
        const auto& T = terms[q];
        if (T.fam == F_VISUAL) {
          const auto& o = st.obs[T.j];
          std::fprintf(
              fv, "%lld,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", (long long)T.j, int(o[2]), int(o[0]),
              int(o[1]), o[3], o[4], res[q][0], res[q][1], costs[q], depth(T.j));
        } else if (T.fam == F_INERTIAL) {
          std::fprintf(fi, "%lld,%d", (long long)T.j, T.k);
          for (int a = 0; a < 9; a++) {
            std::fprintf(fi, ",%.17g", res[q][a]);
          }
          std::fprintf(fi, ",%.17g\n", costs[q]);
        } else {
          std::fprintf(fo, "%s,%d,%d,%d,%.17g\n", familyName[T.fam], T.k, T.c, int(res[q].size()), costs[q]);
        }
      }
      std::fclose(fv);
      std::fclose(fi);
      std::fclose(fo);
      FILE* f = std::fopen((prefix + ".totals.txt").c_str(), "w");
      std::fprintf(f, "label %s\nproblem_pass %d\n", label.c_str(), pass);
      std::fprintf(f, "inertial %lld %.17g\n", (long long)t.count[F_INERTIAL], t.cost[F_INERTIAL]);
      std::fprintf(f, "visual %lld %.17g\n", (long long)t.count[F_VISUAL], t.cost[F_VISUAL]);
      std::map<std::string, int> sorted;
      for (int fm = 2; fm < F_COUNT; fm++) {
        sorted[familyName[fm]] = fm;
      }
      double other = 0;
      int64_t nother = 0;
      for (auto& [name, fm] : sorted) {
        if (t.count[fm] > 0) {
          std::fprintf(f, "%s %lld %.17g\n", name.c_str(), (long long)t.count[fm], t.cost[fm]);
          other += t.cost[fm];
          nother += t.count[fm];
        }
      }
      std::fprintf(f, "other_total %lld %.17g\n", (long long)nother, other);
      std::fprintf(f, "grand_total_dump %.17g\n", t.grand);
      std::fprintf(f, "robust_scale_at_problem_build %.17g\n", st.robust_scale);
      std::fprintf(f, "optimizer_factors %lld\n", (long long)numFactors);
      std::fclose(f);
    }
    return t;
  }

  // depth of an observation's point in its camera, without the timing model (SD's outlier step)
  double depth(int64_t j) const {
    const auto& o = st.obs[j];
    const int i = int(o[0]), c = int(o[1]), p = int(o[2]);
    Q rc;
    V3 et;
    if (tieLeft) {
      if (c == 0) {
        rc = sqVars[in.ci[i]].value.q;
        et = stVars[in.ci[i]].value.t;
      } else {
        rc = Q(in.ext[7], in.ext[8], in.ext[9], in.ext[10]);
        et = Map<const V3>(in.ext + 11);
      }
    } else if (c == 1) {
      const auto& sq = sqVars[in.ci[i]].value.q;
      const auto& tt = stVars[in.ci[i]].value.t;
      double bq[4], bt[3], rq[4] = {sq.w(), sq.x(), sq.y(), sq.z()}, rt[3] = {tt.x(), tt.y(), tt.z()};
      ref.compose(rq, rt, bq, bt);
      rc = Q(bq[0], bq[1], bq[2], bq[3]);
      et = Map<V3>(bt);
    } else {
      rc = Q(in.ext[0], in.ext[1], in.ext[2], in.ext[3]);
      et = Map<const V3>(in.ext + 4);
    }
    const auto& T = poseVars[i].value;
    const V3 pt = rc.conjugate() * (T.q.conjugate() * (pointVars[p].value - T.p) - et);
    return pt.z();
  }

  // raw residual (without the loss) of observation j
  V2 rawResidual(int64_t j) const {
    return V2(terms[visualTerm[j]].resid());
  }

  // SD's PoseMonitor: steps of the key-frame poses between accepted iterations
  struct Monitor {
    std::vector<SdPose> previous;
    double max_step = 1e9, mean_step = 1e9, max_angle = 1e9;
    int stable = 0;
  };

  small_thing::Optimizer::Summary solve(Monitor& mon, double damping) {
    small_thing::Optimizer::Settings s;
    s.maxNumIterations = int(envd("SDP_ITERS", 250));
    s.numThreads = unsigned(envd("SDP_THREADS", 4));
    s.solverType = small_thing::Optimizer::Solver_Direct;
    s.eliminationOrder = small_thing::Optimizer::Order_Keyed;
    s.relativeCostTolerance = envd("SDP_REL_TOL", 1e-12);
    s.absoluteCostTolerance = envd("SDP_ABS_TOL", 0);
    s.variablesTolerance = envd("SDP_VAR_TOL", 1e-10);
    s.damping = damping;
    s.dampingAdjustOnGoodStep = envd("SDP_DAMPING_GOOD", 0.1);
    s.dampingMin = envd("SDP_DAMPING_MIN", 1e-11);
    s.stopOnlyAtDampingFloor = envset("SDP_DAMPING_FLOOR_STOP");
    const auto t0 = std::chrono::steady_clock::now();
    const double maxSeconds = envd("SDP_MAX_SECONDS", 600);
    mon.previous.clear();
    for (auto& v : poseVars) {
      mon.previous.push_back(v.value);
    }
    bool timeUp = false;
    s.userConvergedCallback = [&](int nIt) {
      mon.max_step = mon.mean_step = mon.max_angle = 0;
      for (size_t i = 0; i < poseVars.size(); i++) {
        const auto& cur = poseVars[i].value;
        const auto& prev = mon.previous[i];
        const double d = (cur.p - prev.p).norm();
        mon.max_step = std::max(mon.max_step, d);
        mon.mean_step += d;
        mon.max_angle = std::max(mon.max_angle, 2 * (prev.q.conjugate() * cur.q).vec().norm());
        mon.previous[i] = cur;
      }
      mon.mean_step /= poseVars.size();
      std::cerr << "  it " << nIt << " pose step max " << mon.max_step << " mean " << mon.mean_step << " angle "
                << mon.max_angle << std::endl;
      const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (el > maxSeconds) {
        timeUp = true;
        return true;
      }
      if (envset("POSE_STOP") && nIt > 12 && mon.max_step < envd("POSE_STOP_STEP", 1e-5) &&
          mon.max_angle < envd("POSE_STOP_ANGLE", 1e-7)) {
        if (++mon.stable >= 3) {
          return true;
        }
      } else {
        mon.stable = 0;
      }
      return false;
    };
    s.log = [](const std::string& str) { std::cerr << str << std::endl; };
    if (envset("SDP_VERIFY_JAC")) {
      // numerical check of every factor's Jacobians (diagnostic)
      opt->verifyJacobians(
          envd("SDP_VERIFY_EPS", 1e-7), 1e-3, 1e-3, false, [](const std::string& str) { std::cerr << str << std::endl; });
    }
    auto summary = opt->optimize(s);
    if (timeUp) {
      std::cerr << "SDP_TIME_LIMIT reached" << std::endl;
    }
    return summary;
  }
};

// SD's recover_tracks (RECOVER_OLD_ONLY / RECOVER_GATE set by the caller as SD does)
void recover_tracks(const Input& in, State& s, bool refresh_velocity) {
  const StereoReference reference(in.ext);
  std::ifstream f(in.path + ".candidates", std::ios::binary);
  if (!f) {
    return;
  }
  int64_t H[2];
  f.read((char*)H, sizeof(H));
  int M = H[0], O = H[1];
  if (M < 0 || M > 2000000 || O < 0 || O > 10000000) {
    return;
  }
  std::vector<int64_t> old(M);
  f.read((char*)old.data(), M * sizeof(int64_t));
  std::vector<std::array<double, 8>> rows(O);
  for (auto& x : rows) {
    rd(f, x.data(), 8);
  }
  if (!f) {
    return;
  }
  std::vector<double> candidate_precision(O, 1.);
  if (envset("SCALE_WEIGHT")) {
    std::ifstream wf(in.path + ".candidateweights", std::ios::binary);
    if (wf) {
      rd(wf, candidate_precision.data(), O);
    }
  }
  for (double& w : candidate_precision) {
    if (!std::isfinite(w) || w <= 0) {
      w = 1.;
    }
  }
  std::vector<std::vector<int>> groups(M);
  for (int n = 0; n < O; n++) {
    int k = int(rows[n][0]);
    if (k >= 0 && k < M) {
      groups[k].push_back(n);
    }
  }
  struct Ray {
    int i, c;
    V3 o, d;
    M3 R;
    double u, v, precision = 1.;
  };
  auto& poses = s.poses;
  auto& points = s.points;
  auto& obs = s.obs;
  const auto& ci = in.ci;
  auto ray = [&](const std::array<double, 8>& x) {
    Ray z;
    z.i = int(x[1]);
    z.c = int(x[2]);
    z.u = x[3];
    z.v = x[4];
    int k = ci[z.i], c = z.c;
    double body_q[4], body_t[3];
    const double *eq = in.ext, *et = in.ext + 4;
    if (envset("SDP_TIE_LEFT")) {
      if (c == 0) {
        eq = s.stereo_q[k].data();
        et = s.stereo_t[k].data();
      } else {
        eq = in.ext + 7;
        et = in.ext + 11;
      }
    } else if (c == 1) {
      reference.compose(s.stereo_q[k].data(), s.stereo_t[k].data(), body_q, body_t);
      eq = body_q;
      et = body_t;
    }
    Q rc(eq[0], eq[1], eq[2], eq[3]), rb = poses[z.i].rot();
    V3 pp = Map<V3>(poses[z.i].p);
    if (in.usepls) {
      double ro = .00912 * std::clamp(z.v / in.heights[c], 0., 1.), ex = std::max(in.metadata[z.i][c], 1e-6),
             delay = .5 * ro * .01 * (1 + ro / ex) / (1 + .01 * ro / ex) * s.pls[0];
      V3 w(in.metadata[z.i][2], in.metadata[z.i][3], in.metadata[z.i][4]);
      rb = rb * expq(w * delay);
      pp += Map<const V3>(refresh_velocity ? poses[z.i].v : in.poses[z.i].v) * delay;
    }
    V3 local(x[5], x[6], 1.);
    Visual m(in.K + 16 * c, z.u, z.v);
    for (int it = 0; it < 4; it++) {
      double r[2];
      Matrix<double, 2, 3> J;
      manualProject(m, local, s.fcs[k].data() + 2 * c, s.intr + 6 * c, r, &J);
      double det = J(0, 0) * J(1, 1) - J(0, 1) * J(1, 0);
      if (std::abs(det) < 1e-8) {
        break;
      }
      local[0] -= (J(1, 1) * r[0] - J(0, 1) * r[1]) / det;
      local[1] -= (-J(1, 0) * r[0] + J(0, 0) * r[1]) / det;
    }
    z.R = (rb * rc).toRotationMatrix();
    z.o = pp + rb * Map<const V3>(et);
    z.d = z.R * local.normalized();
    return z;
  };
  double maxdepth = envd("RECOVER_DEPTH", 250);
  auto error = [&](const Ray& z, const V3& X) {
    V3 p = z.R.transpose() * (X - z.o);
    if (p.z() <= .2 || p.norm() > maxdepth) {
      return 1e9;
    }
    double r[2];
    manualProject(Visual(in.K + 16 * z.c, z.u, z.v), p, s.fcs[ci[z.i]].data() + 2 * z.c, s.intr + 6 * z.c, r, nullptr);
    return std::hypot(r[0], r[1]);
  };
  std::vector<std::vector<int>> present(points.size());
  for (auto& o : obs) {
    present[int(o[2])].push_back(2 * int(o[0]) + int(o[1]));
  }
  for (auto& v : present) {
    std::sort(v.begin(), v.end());
  }
  int added = 0, newpoints = 0;
  double gate = envd("RECOVER_GATE", 1.5);
  for (int k = 0; k < M; k++) {
    auto& ix = groups[k];
    if (ix.size() < 4) {
      continue;
    }
    if (envset("RECOVER_OLD_ONLY") && old[k] < 0) {
      continue;
    }
    if (envset("RECOVER_NEW_ONLY") && old[k] >= 0) {
      continue;
    }
    std::vector<Ray> rays;
    for (int n : ix) {
      Ray z = ray(rows[n]);
      z.precision = candidate_precision[n];
      rays.push_back(z);
    }
    int p = old[k];
    V3 X;
    if (p >= 0 && p < int(points.size())) {
      if (present[p].size() < 2) {
        continue;
      }
      X = Map<V3>(points[p].data());
      for (auto& z : rays) {
        if (!std::binary_search(present[p].begin(), present[p].end(), 2 * z.i + z.c) && error(z, X) < gate) {
          obs.push_back({double(z.i), double(z.c), double(p), z.u, z.v});
          s.observation_weights.push_back(z.precision);
          s.used[p] = 1;
          added++;
        }
      }
    } else {
      fatal("recovery of new points (RECOVER_OLD_ONLY unset) not ported");
    }
  }
  std::cerr << "RECOVERED " << added << " observations " << newpoints << " points" << std::endl;
}

// ---------------------------------------------------------------------------------------------------------------
// SD's per-pass sidecar files (the subset fuse.py reads, plus the diagnostics)
void writeSidecars(const Input& in, const State& s, const std::string& path) {
  auto put = [&](const std::string& suffix, int prec, auto render) {
    std::ofstream o(path + suffix);
    o << std::setprecision(prec);
    render(o);
  };
  const int N = in.N, NC = in.NC;
  put(".vel", 15, [&](std::ostream& o) {
    for (int i = 0; i < N; i++) {
      o << llround(in.times[i] * 1e9) << " " << Map<const V3>(s.poses[i].v).transpose() << "\n";
    }
  });
  put(".gravity", 12, [&](std::ostream& o) { o << s.g[0] << " " << s.g[1] << " " << s.g[2] << "\n"; });
  put(".timing", 12, [&](std::ostream& o) { o << s.tm[0] << " " << s.tm[1] << "\n"; });
  put(".gyromat", 12, [&](std::ostream& o) { o << Map<const M3r>(s.gm) << "\n"; });
  put(".gyrot", 12, [&](std::ostream& o) {
    o << s.gt[0] << " " << s.gt[1] << " " << s.gt[2] << " " << s.gyroTref << "\n";
  });
  put(".accalign", 12, [&](std::ostream& o) { o << s.ar[0] << " " << s.ar[1] << " " << s.ar[2] << "\n"; });
  put(".accscale", 12, [&](std::ostream& o) { o << Map<const V6>(s.sc).transpose() << "\n"; });
  put(".pls", 12, [&](std::ostream& o) { o << s.pls[0] << "\n"; });
  put(".diag", 10, [&](std::ostream& o) {
    const bool tieLeft = envset("SDP_TIE_LEFT");
    for (int k = 0; k < NC; k++) {
      std::array<double, 4> q = s.stereo_q[k];
      V3 t = Map<const V3>(s.stereo_t[k].data());
      if (tieLeft) {
        // SD's export (nominal_rig.py) rotates the attitude by half of reference * q * nominal1^-1, the deviation of
        // the moving camera from factory; here the right camera moves: q = R0f^-1 (R0 R0f^-1) R1f, so that the
        // export takes half of the right camera's deviation (t: T_01 for the record)
        const Q R0f(in.ext[0], in.ext[1], in.ext[2], in.ext[3]), R1f(in.ext[7], in.ext[8], in.ext[9], in.ext[10]);
        const Q R0(q[0], q[1], q[2], q[3]);
        const Q e = R0f.conjugate() * (R0 * R0f.conjugate()) * R1f;
        q = {e.w(), e.x(), e.y(), e.z()};
        t = R0.conjugate() * (Map<const V3>(in.ext + 11) - t);
      }
      o << k << " " << Map<const V3>(s.bg[k].data()).transpose() << " " << Map<const V3>(s.ba[k].data()).transpose()
        << " " << q[0] << " " << q[1] << " " << q[2] << " " << q[3] << " " << t.transpose() << "\n";
    }
  });
  put(".focals", 15, [&](std::ostream& o) {
    for (int k = 0; k < NC; k++) {
      o << s.fcs[k][0] << " " << s.fcs[k][1] << " " << s.fcs[k][2] << " " << s.fcs[k][3] << "\n";
    }
  });
  put("", 12, [&](std::ostream& o) {
    for (int i = 0; i < N; i++) {
      const auto& x = s.poses[i];
      o << llround(in.times[i] * 1e9) << " " << x.p[0] << " " << x.p[1] << " " << x.p[2] << " " << x.q[1] << " "
        << x.q[2] << " " << x.q[3] << " " << x.q[0] << "\n";
    }
  });
}

void printTotals(const PassProblem::Totals& t, const std::string& label) {
  std::cerr << "SDP_TOTALS " << label << std::setprecision(12) << " grand " << t.grand << " inertial "
            << t.cost[F_INERTIAL] << " visual " << t.cost[F_VISUAL] << " (" << t.count[F_VISUAL] << ")"
            << std::setprecision(6) << std::endl;
}

// SD's outlier step after pass 0 (and the adaptive Cauchy scale)
void outlierStep(const PassProblem& pp, State& s) {
  const double threshold = envd("OUTLIER", 4);
  const size_t old = s.obs.size();
  std::vector<double> visual_errors;
  std::vector<std::array<double, 5>> kept;
  std::vector<double> kept_weights;
  std::vector<int> cnt(s.points.size(), 0);
  for (size_t j = 0; j < s.obs.size(); j++) {
    const auto& o = s.obs[j];
    const int p = int(o[2]);
    const double z = pp.depth(j);
    const V2 rr = pp.rawResidual(j);
    if (z > .05 && std::isfinite(rr[0]) && std::isfinite(rr[1])) {
      visual_errors.push_back(
          std::hypot(rr[0], rr[1]) *
          ((envset("WHITEN_VISUAL") && !envset("LATE_PRECISION")) ? std::sqrt(s.observation_weights[j]) : 1.));
    }
    if (z > .05 && std::isfinite(rr[0]) && std::isfinite(rr[1]) && std::hypot(rr[0], rr[1]) <= threshold) {
      kept.push_back(o);
      kept_weights.push_back(s.observation_weights[j]);
      cnt[p]++;
    }
  }
  if (envset("ADAPTIVE_LOSS") && visual_errors.size() > 100) {
    size_t mid = visual_errors.size() / 2;
    std::nth_element(visual_errors.begin(), visual_errors.begin() + mid, visual_errors.end());
    s.robust_scale = std::clamp(
        2.3849 * visual_errors[mid] / std::sqrt(2 * std::log(2.)),
        (envset("LATE_PRECISION") ? .6 : envd("ADAPTIVE_MIN", .6)), envd("ADAPTIVE_MAX", 1.5));
    std::cerr << "LOSS_SCALE " << s.robust_scale << " median_residual " << visual_errors[mid] << std::endl;
  }
  s.obs.clear();
  s.observation_weights.clear();
  std::fill(s.used.begin(), s.used.end(), 0);
  for (size_t j = 0; j < kept.size(); j++) {
    auto& o = kept[j];
    if (cnt[int(o[2])] >= int(envd("KEEP_OBS", 3))) {
      s.obs.push_back(o);
      s.observation_weights.push_back(kept_weights[j]);
      s.used[int(o[2])] = 1;
    }
  }
  std::cerr << "OUTLIERS removed " << old - s.obs.size() << " remain " << s.obs.size() << std::endl;
}

// SD's step after pass 1: the late Cauchy scale from the whitened residuals, then the track recovery (0.8 px)
void lateScaleAndRecovery(const Input& in, const PassProblem& pp, State& s) {
  if (envset("LATE_PRECISION") && envset("WHITEN_VISUAL") && envset("ADAPTIVE_LOSS")) {
    std::vector<double> standardized;
    for (size_t j = 0; j < s.obs.size(); j++) {
      const V2 rr = pp.rawResidual(j);
      const double e2 = std::hypot(rr[0], rr[1]) * std::sqrt(s.observation_weights[j]);
      if (std::isfinite(e2)) {
        standardized.push_back(e2);
      }
    }
    if (standardized.size() > 100) {
      size_t mid = standardized.size() / 2;
      std::nth_element(standardized.begin(), standardized.begin() + mid, standardized.end());
      s.robust_scale = std::clamp(
          2.3849 * standardized[mid] / std::sqrt(2 * std::log(2.)), envd("ADAPTIVE_MIN", .45),
          envd("ADAPTIVE_MAX", 1.5));
      std::cerr << "LATE_LOSS_SCALE " << s.robust_scale << " standardized_median " << standardized[mid]
                << std::endl;
    }
  }
  const size_t before = s.obs.size();
  setenv("RECOVER_OLD_ONLY", "1", 1);
  setenv("RECOVER_GATE", ".8", 1);
  recover_tracks(in, s, envset("FINAL_TIMING_VELOCITY"));
  std::cerr << "FINAL_ADDED_OBSERVATIONS " << s.obs.size() - before << std::endl;
  s.point_weights.resize(s.points.size(), 1.);
}

int runSchedule(const Input& in, State s, const std::string& dir) {
  const bool final_refine = envset("FINAL_REFINE");
  const int outer = final_refine ? 3 : int(envd("OUTER", 2));
  std::filesystem::create_directories(dir);
  const std::string path = dir + "/ba.txt";
  State base;
  bool haveBase = false;
  for (int pass = s.pass; pass < outer; pass++) {
    s.pass = pass;
    s.whiten = envset("WHITEN_VISUAL") && (!envset("LATE_PRECISION") || pass == 2);
    const auto tb = std::chrono::steady_clock::now();
    PassProblem pp(in, s);
    const std::string lab = "p" + std::to_string(pass);
    writeState(s, dir + "/sdp." + lab + "s.state");
    printTotals(pp.evaluate(dir + "/sdp." + lab + "s", lab + "s"), lab + "s");
    PassProblem::Monitor mon;
    auto sum = pp.solve(mon, pass ? envd("SDP_DAMPING_LATER", 1e-5) : envd("SDP_DAMPING", 1e-5));
    std::cerr << "PASS " << pass << " iterations " << sum.numIterations << " cost " << sum.initialCost << " -> "
              << sum.finalCost << " seconds "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count() << std::endl;
    std::cerr << "POSE_STABILITY " << mon.max_step << " " << mon.mean_step << " " << mon.max_angle << std::endl;
    State e = pp.extract();
    writeState(e, dir + "/sdp." + lab + "e.state");
    printTotals(pp.evaluate(dir + "/sdp." + lab + "e", lab + "e"), lab + "e");
    writeSidecars(in, e, path);
    s = e;
    if (pass + 1 < outer && (!final_refine || pass == 0) && envd("OUTLIER", 0) > 0) {
      outlierStep(pp, s);
    }
    if (final_refine && pass == 1) {
      base = e;
      haveBase = true;
      if (!(mon.max_step < .0001 && mon.max_angle < .00001)) {
        std::cerr << "FINAL_SELECTION baseline reason=unsettled_main_solve" << std::endl;
        break;
      }
      const size_t before = s.obs.size();
      lateScaleAndRecovery(in, pp, s);
      if (s.obs.size() == before) {
        std::cerr << "FINAL_SELECTION baseline reason=no_additions" << std::endl;
        break;
      }
    }
    if (final_refine && pass == 2) {
      bool ok = std::isfinite(sum.finalCost) && sum.finalCost <= sum.initialCost && mon.max_step < .001 &&
          mon.max_angle < .0001;
      for (auto& p : e.poses) {
        for (double x : p.p) {
          ok = ok && std::isfinite(x);
        }
        for (double x : p.q) {
          ok = ok && std::isfinite(x);
        }
        ok = ok && std::abs(p.rot().norm() - 1) < 1e-6;
      }
      if (!ok && haveBase) {
        writeSidecars(in, base, path);
      }
      std::cerr << "FINAL_SELECTION " << (ok ? "refined" : "baseline") << std::endl;
    }
  }
  return 0;
}

} // namespace sdp

int main(int argc, char** argv) {
  using namespace sdp;
  if (argc < 4) {
    std::cerr << "usage: sd_parity eval <input.bin> <build.state> <values.state|-> <out>\n"
                 "       sd_parity pass <input.bin> <build.state> <out>\n"
                 "       sd_parity run  <input.bin> <out dir> [start.state]"
              << std::endl;
    return 1;
  }
  checkUnsupported();
  const std::string mode = argv[1];
  const Input in = loadInput(argv[2]);
  std::cerr << std::setprecision(12);
  if (mode == "eval" && argc >= 6) {
    State b = readState(argv[3]);
    PassProblem pp(in, b);
    if (std::string(argv[4]) != "-") {
      pp.setValues(readState(argv[4]));
    }
    printTotals(pp.evaluate(argv[5], "eval"), "eval");
    return 0;
  }
  if (mode == "pass" && argc >= 5) {
    State b = readState(argv[3]);
    PassProblem pp(in, b);
    printTotals(pp.evaluate(std::string(argv[4]) + ".start", "start"), "start");
    PassProblem::Monitor mon;
    auto sum = pp.solve(mon, b.pass ? envd("SDP_DAMPING_LATER", 1e-5) : envd("SDP_DAMPING", 1e-5));
    std::cerr << "PASS iterations " << sum.numIterations << " cost " << sum.initialCost << " -> " << sum.finalCost
              << std::endl;
    std::cerr << "POSE_STABILITY " << mon.max_step << " " << mon.mean_step << " " << mon.max_angle << std::endl;
    writeState(pp.extract(), std::string(argv[4]) + ".state");
    printTotals(pp.evaluate(std::string(argv[4]) + ".end", "end"), "end");
    return 0;
  }
  if (mode == "step" && argc >= 6) {
    // SD's step between passes at a given end-of-pass state: after pass 0 the outlier cut and the adaptive
    // Cauchy scale, after pass 1 the late (whitened) scale and the track recovery; writes <out>.state
    State b = readState(argv[3]);
    PassProblem pp(in, b);
    pp.setValues(readState(argv[4]));
    State s = pp.extract();
    if (b.pass == 0) {
      outlierStep(pp, s);
    } else if (b.pass == 1) {
      lateScaleAndRecovery(in, pp, s);
    }
    s.pass = b.pass + 1;
    writeState(s, std::string(argv[5]) + ".state");
    return 0;
  }
  if (mode == "run") {
    State s = argc >= 5 ? readState(argv[4]) : initialState(in);
    return runSchedule(in, s, argv[3]);
  }
  std::cerr << "bad arguments" << std::endl;
  return 1;
}
