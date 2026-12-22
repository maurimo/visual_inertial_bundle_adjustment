// sd_parity (2026-12-10): SLAM Dunk's batch model (batch_joint.cpp of ~/vio_ref/slam_dunk_parity/native, the
// configuration of the LaMAria receipts) ported verbatim for the parity build of VI-BA. Only the formulas: the
// geometry helpers, the IMU preintegration (integ_left), the IMU time shift, the fisheye projection and the
// stereo composition. Every expression keeps SLAM Dunk's operation order, so that costs agree to rounding.
#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace sdp {

using Eigen::Map;
using Eigen::Matrix;
using Eigen::RowMajor;
using V2 = Eigen::Vector2d;
using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using Q = Eigen::Quaterniond;
using V6 = Matrix<double, 6, 1>;
using V9 = Matrix<double, 9, 1>;
using M39 = Matrix<double, 3, 9>;
using M3r = Matrix<double, 3, 3, RowMajor>;
using M36 = Matrix<double, 3, 6>;
using M32 = Matrix<double, 3, 2>;

inline double envd(const char* n, double d) {
  const char* p = std::getenv(n);
  return p ? std::atof(p) : d;
}
inline bool envset(const char* n) {
  return std::getenv(n) != nullptr;
}

inline M3 skew(V3 v) {
  M3 s;
  s << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return s;
}
inline Q expq(V3 v) {
  double a = v.norm();
  return a < 1e-12 ? Q::Identity() : Q(Eigen::AngleAxisd(a, v / a));
}
inline M3 symmetric(const V6& s) {
  M3 m;
  m << s[0], s[3], s[4], s[3], s[1], s[5], s[4], s[5], s[2];
  return m;
}
inline M36 accDesign(const V3& a) {
  M36 m;
  m << a.x(), 0, 0, a.y(), a.z(), 0, 0, a.y(), 0, a.x(), 0, a.z(), 0, 0, a.z(), 0, a.x(), a.y();
  return m;
}
struct Pose {
  double q[4], p[3], v[3];
  Q rot() const {
    return Q(q[0], q[1], q[2], q[3]);
  }
};

struct Imu {
  double t;
  V3 w, a;
  double temp = 0;
};
// SLAM Dunk keeps the (time-shifted) IMU series in a global; so does the port
inline std::vector<Imu> imu;
inline double gyroTref = 0;

struct Pre {
  M3 Jrt = M3::Zero(), Jvt = M3::Zero(), Jpt = M3::Zero();
  V3 gt = V3::Zero();
  M32 Jtr = M32::Zero(), Jtv = M32::Zero(), Jtp = M32::Zero();
  V2 tm = V2::Zero();
  M39 Jrg = M39::Zero(), Jvgm = M39::Zero(), Jpgm = M39::Zero();
  V9 gm = V9::Zero();
  Q r = Q::Identity();
  V3 v = V3::Zero(), p = V3::Zero(), bg = V3::Zero(), ba = V3::Zero(), ar = V3::Zero();
  V6 sc = V6::Zero();
  M36 Jscv = M36::Zero(), Jscp = M36::Zero();
  M3 Jarv = M3::Zero(), Jarp = M3::Zero();
  M3 Jr = M3::Zero(), Jvg = M3::Zero(), Jva = M3::Zero(), Jpg = M3::Zero(), Jpa = M3::Zero();
  double dt = 0;
};

inline Pre integ_left(
    double t0,
    double t1,
    V3 bg,
    V3 ba,
    V3 ar = V3::Zero(),
    V6 sc = V6::Zero(),
    const double* gm = nullptr,
    const double* tm = nullptr,
    const double* gt = nullptr) {
  Pre z;
  if (gt)
    z.gt = Map<const V3>(gt);
  if (tm)
    z.tm = Map<const V2>(tm);
  V3 wstart = V3::Zero(), astart = V3::Zero(), wend = V3::Zero(), aend = V3::Zero();
  bool started = false;
  if (gm)
    z.gm = Map<const V9>(gm);
  z.bg = bg;
  z.ba = ba;
  z.ar = ar;
  z.sc = sc;
  auto it = std::lower_bound(
      imu.begin(), imu.end(), t0, [](const Imu& s, double t) { return s.t < t; });
  if (it != imu.begin())
    --it;
  for (; it != imu.end() && it->t < t1; ++it) {
    double a = std::max(t0, it->t), b = std::min(t1, (it + 1 == imu.end() ? t1 : (it + 1)->t)),
           dt = b - a;
    if (dt <= 0)
      continue;
    V3 w = it->w + Map<const M3r>(z.gm.data()) * it->w + it->temp * z.gt.cwiseProduct(it->w) - bg,
       ac = it->a + skew(ar) * it->a + symmetric(sc) * it->a - ba;
    if (!started) {
      wstart = w;
      astart = ac;
      started = true;
    }
    wend = w;
    aend = ac;
    M3 R = z.r.toRotationMatrix();
    V3 adot = V3::Zero();
    if (it + 1 != imu.end()) {
      V3 rawad = ((it + 1)->a - it->a) / ((it + 1)->t - it->t);
      adot = rawad + skew(ar) * rawad + symmetric(sc) * rawad;
    }
    z.Jtp.col(1) += z.Jtv.col(1) * dt + .5 * R * adot * dt * dt;
    z.Jtv.col(1) += R * adot * dt;
    z.Jpt += z.Jvt * dt - .5 * R * skew(ac) * z.Jrt * dt * dt;
    z.Jvt -= R * skew(ac) * z.Jrt * dt;
    z.Jpgm += z.Jvgm * dt - .5 * R * skew(ac) * z.Jrg * dt * dt;
    z.Jvgm -= R * skew(ac) * z.Jrg * dt;
    z.p += z.v * dt + .5 * R * ac * dt * dt;
    z.Jscp += z.Jscv * dt + .5 * R * accDesign(it->a) * dt * dt;
    z.Jscv += R * accDesign(it->a) * dt;
    z.Jarp += z.Jarv * dt - .5 * R * skew(it->a) * dt * dt;
    z.Jarv -= R * skew(it->a) * dt;
    z.Jpa += z.Jva * dt - .5 * R * dt * dt;
    z.Jpg += z.Jvg * dt - .5 * R * skew(ac) * z.Jr * dt * dt;
    z.v += R * ac * dt;
    z.Jvg -= R * skew(ac) * z.Jr * dt;
    z.Jva -= R * dt;
    Q d = expq(w * dt);
    z.Jr = d.toRotationMatrix().transpose() * z.Jr - M3::Identity() * dt;
    M39 Jw = M39::Zero();
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++)
        Jw(a, 3 * a + b) = it->w[b];
    z.Jrg = d.toRotationMatrix().transpose() * z.Jrg + Jw * dt;
    z.Jrt = d.toRotationMatrix().transpose() * z.Jrt;
    z.Jrt.diagonal() += it->temp * dt * it->w;
    z.r = (z.r * d).normalized();
    z.dt += dt;
  }
  z.Jtr.col(0) = wend - z.r.conjugate() * wstart;
  z.Jtv.col(0) = -skew(wstart) * z.v - astart + z.r * aend;
  z.Jtp.col(0) = -skew(wstart) * z.p - astart * z.dt + z.v;
  return z;
}

inline void shift_imu(const std::vector<Imu>& base, double tg, double ta) {
  size_t jg = 0, ja = 0;
  for (size_t i = 0; i < base.size(); i++) {
    double x = base[i].t + tg, y = x + ta;
    while (jg + 2 < base.size() && base[jg + 1].t < x)
      jg++;
    while (ja + 2 < base.size() && base[ja + 1].t < y)
      ja++;
    double wg = std::clamp((x - base[jg].t) / (base[jg + 1].t - base[jg].t), 0., 1.),
           wa = std::clamp((y - base[ja].t) / (base[ja + 1].t - base[ja].t), 0., 1.);
    imu[i].w = (1 - wg) * base[jg].w + wg * base[jg + 1].w;
    imu[i].a = (1 - wa) * base[ja].a + wa * base[ja + 1].a;
    imu[i].temp = (1 - wg) * base[jg].temp + wg * base[jg + 1].temp;
  }
}

struct Visual {
  std::array<double, 16> K;
  double u, v;
  Visual(const double* kp, double uu, double vv) : u(uu), v(vv) {
    std::copy(kp, kp + 16, K.begin());
  }
};

inline void manualProject(
    const Visual& m,
    const V3& pt,
    const double* ff,
    const double* dd,
    double* r,
    Matrix<double, 2, 3>* J) {
  const auto& K = m.K;
  double aa = pt.x() / pt.z(), bb = pt.y() / pt.z(), rad = std::sqrt(aa * aa + bb * bb + 1e-16),
         theta = std::atan(rad), tt = theta * theta;
  double td = theta *
      (1 +
       tt *
           ((K[4] + dd[2]) +
            tt * ((K[5] + dd[3]) + tt * (K[6] + tt * (K[7] + tt * (K[8] + tt * K[9]))))));
  double un = aa * td / rad, vn = bb * td / rad, rr = un * un + vn * vn, p1 = K[10] + dd[4],
         p2 = K[11] + dd[5];
  double up = un + p1 * (rr + 2 * un * un) + 2 * p2 * un * vn + K[12] * rr + K[13] * rr * rr;
  double vp = vn + p2 * (rr + 2 * vn * vn) + 2 * p1 * un * vn + K[14] * rr + K[15] * rr * rr;
  r[0] = ff[0] * up + K[2] - m.u + dd[0];
  r[1] = ff[1] * vp + K[3] - m.v + dd[1];
  if (!J)
    return;
  double power = tt, deriv = 1.;
  for (int k = 0; k < 6; k++) {
    deriv += (2 * k + 3) * (K[4 + k] + (k < 2 ? dd[k + 2] : 0)) * power;
    power *= tt;
  }
  Eigen::Matrix2d D;
  D << 1 + 6 * p1 * un + 2 * p2 * vn + 2 * K[12] * un + 4 * K[13] * rr * un,
      2 * p1 * vn + 2 * p2 * un + 2 * K[12] * vn + 4 * K[13] * rr * vn,
      2 * p2 * un + 2 * p1 * vn + 2 * K[14] * un + 4 * K[15] * rr * un,
      1 + 6 * p2 * vn + 2 * p1 * un + 2 * K[14] * vn + 4 * K[15] * rr * vn;
  D.row(0) *= ff[0];
  D.row(1) *= ff[1];
  V2 v(aa, bb);
  Eigen::Matrix2d Jn = td / rad * Eigen::Matrix2d::Identity() +
      (deriv / (1 + rad * rad) - td / rad) / (rad * rad) * (v * v.transpose());
  Matrix<double, 2, 3> persp;
  persp << 1 / pt.z(), 0, -aa / pt.z(), 0, 1 / pt.z(), -bb / pt.z();
  *J = D * Jn * persp;
}

// T_B0 is fixed. Chunk states are T_01 = (stereo_q, stereo_t), mapping camera 1 into camera 0.
struct StereoReference {
  Q rotation;
  V3 translation;
  explicit StereoReference(const double* body_from_camera0)
      : rotation(body_from_camera0[0], body_from_camera0[1], body_from_camera0[2], body_from_camera0[3]),
        translation(Map<const V3>(body_from_camera0 + 4)) {}
  void compose(const double* relative_q, const double* relative_t, double* body_q, double* body_t)
      const {
    Q q = rotation * Q(relative_q[0], relative_q[1], relative_q[2], relative_q[3]);
    body_q[0] = q.w();
    body_q[1] = q.x();
    body_q[2] = q.y();
    body_q[3] = q.z();
    Map<V3> t(body_t);
    t = translation + rotation * Map<const V3>(relative_t);
  }
  void relative(const double* body_q, const double* body_t, double* relative_q, double* relative_t)
      const {
    Q q = rotation.conjugate() * Q(body_q[0], body_q[1], body_q[2], body_q[3]);
    relative_q[0] = q.w();
    relative_q[1] = q.x();
    relative_q[2] = q.y();
    relative_q[3] = q.z();
    Map<V3> t(relative_t);
    t = rotation.conjugate() * (Map<const V3>(body_t) - translation);
  }
};

} // namespace sdp
