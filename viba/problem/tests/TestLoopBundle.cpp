/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Synthetic tests of the loop-closed bundle adjustment (LoopBundle.h):
//  - the generalized drift-knot wrap equals YawDrifted where both apply;
//  - neutrality of the knots for loop factors spanning many intervals (the mechanism of
//    VIBA_YAW_GAUGE_TEST), and that a plain (unwrapped) loop factor would not be neutral;
//  - Jacobians with the knots away from 0 (the mechanism of --verify-jacobians with
//    VIBA_YAW_KNOT_INIT);
//  - L (L^T v) on BaSpaCho's factor equals the product with the matrix that was factorized;
//  - one PCG step with the matrix-free loop term equals the dense solve of the true system;
//    with virtual points it is the same step;
//  - a short Levenberg-Marquardt run with the new solver.

#include <viba/problem/Sensitivity.h>
#include <viba/problem/SingleSessionProblem.h>

#include <baspacho/baspacho/Solver.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>

using namespace visual_inertial_ba;

namespace {

CameraModelParam makeCamera() {
  Eigen::VectorXd p(15); // Fisheye624: f, cx, cy, 6 radial, 2 tangential, 4 thin prism
  p << 241.1, 318.2, 238.9, -0.025, 0.098, -0.067, 0.0059, 0.0012, -0.0003, 0.0004, -0.0002, 0.0007,
      -0.0001, -0.0003, 0.0001;
  const calibration::CameraCalibration calib(
      "camera-test",
      calibration::CameraProjection::ModelType::Fisheye624,
      p,
      SE3(),
      640,
      480,
      std::nullopt,
      M_PI);
  return CameraModelParam(calib, false, false);
}

struct Options {
  double knotInit = 0.0; // VIBA_YAW_KNOT_INIT
  bool priors = false; // pose priors (well-posed linear systems; not knot-neutral)
  bool virtualPoints = false;
  bool shortLoopTwin = false; // one ordinary hosted point and one loop point, same geometry
  double perturb = 1.0; // scale of the errors of the starting values (2 cm, 3 mrad, 5 cm)
  uint32_t seed = 7;
  // bridge factors (LoopBridge): 10 -> 100 both terms, 95 -> 25 GPS only, 40 -> 70 barometer
  // only; conditions = the truth plus bridgeOffset (x, y, z [m]) and bridgeOffsetPsi [rad]
  bool bridges = false;
  Vec3 bridgeOffset = Vec3(2.0, -1.5, 0.7);
  double bridgeOffsetPsi = 0.015;
  // > 0: a gap after this rig: no point track crosses it, no loop points; the pose priors (with
  // `priors`) weak after it; the rigs and points after it start moved by gapMove (a turn about
  // the vertical and a shift); one bridge 40 -> 80 with the condition of the truth
  int gapAt = -1;
  // `priors` on the first rig only (the knots do not move it: such a prior is knot-neutral)
  bool priorRig0Only = false;
  double gapMovePsi = 1.0 * M_PI / 180.0;
  Vec3 gapMoveT = Vec3(2.5, -1.8, 0.6);
  // with gapAt: false leaves out the bridge 40 -> 80
  bool gapBridge = true;
  // with gapAt: the time stamps of the rigs after the gap later by this much (several drift-knot
  // intervals inside the gap: segmentBreaks_set keeps one boundary there)
  double gapExtraSec = 0.0;
  // with gapAt: a segment break between rigs gapAt and gapAt + 1 and its junction factor (reference:
  // the starting values; stiff 1e-3 m / 1e-5 rad, loop-stage prior junctionLoopSd (x, y, z [m], psi
  // [rad]))
  bool junction = false;
  Vec4 junctionLoopSd = Vec4(10.0, 10.0, 10.0, 1.0 * M_PI / 180.0);
  // with gapAt: loop points seen from rigs around t (before the gap) and t + 60 s (after it), at the
  // truth; NOT added (Problem::pendingLoop): the test adds them for its loop stage
  bool gapLoop = false;
};

// a bridge between rigs rb and rc of the truth: X_b, X_c fixed transforms, R_b0, R_c0 the truth's
// body rotations, conditions = the truth's relative pose plus the offsets
LoopBridge makeBridge(
    const std::vector<SE3>& truth,
    int rb,
    int rc,
    bool gps,
    bool baro,
    const Vec3& off,
    double offPsi) {
  LoopBridge br;
  br.X_b = SE3(SO3::exp(Vec3(0.1, -0.2, 0.3)), Vec3(0.05, -0.02, 0.1));
  br.X_c = SE3(SO3::exp(Vec3(-0.15, 0.05, -0.4)), Vec3(-0.03, 0.04, -0.06));
  const SE3 Tb = truth[rb].inverse() * br.X_b, Tc = truth[rc].inverse() * br.X_c;
  br.R_b0 = Tb.so3();
  br.R_c0 = Tc.so3();
  const Vec3 dp = Tc.translation() - Tb.translation();
  br.hasGps = gps;
  br.d = dp.head<2>() + off.head<2>();
  br.dpsiRel = offPsi;
  Mat33 S;
  S << 1.0, 0.3, 0.002, 0.3, 2.0, -0.001, 0.002, -0.001, 4e-4;
  br.info = S.inverse();
  br.hasBaro = baro;
  br.baroDz = dp.z() + off.z();
  br.baroSd = 0.5;
  br.label = std::to_string(rb) + "->" + std::to_string(rc);
  return br;
}

struct Problem {
  std::unique_ptr<small_thing::Optimizer> opt;
  std::unique_ptr<SingleSessionProblem> prob;
  std::vector<SE3> truth; // T_bodyImu_world
  int64_t twinTrack = -1, twinLoop = -1;
  struct PendingLoop {
    Vec3 X;
    int host;
    std::vector<std::pair<int, Vec2>> v1, v2;
    int pair;
  };
  std::vector<PendingLoop> pendingLoop;
};

// 121 rigs at 1 s on a ring of 8 m walked in 60 s (two visits of the same places), one camera
// looking forward; ordinary points seen over +-2 s, loop points seen around t and t + 60 s
std::unique_ptr<Problem> build(const Options& o) {
  auto P = std::make_unique<Problem>();
  P->opt = std::make_unique<small_thing::Optimizer>();
  P->prob = std::make_unique<SingleSessionProblem>(*P->opt, Muted);
  auto& prob = *P->prob;
  std::mt19937 gen(o.seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  const int numRigs = 121;
  const int64_t t0 = 1000000;
  const SE3 T_cam_body(SO3::exp(Vec3(0.02, -0.03, 0.01)), Vec3(0.01, -0.005, 0.02));
  for (int i = 0; i < numRigs; i++) {
    const double t = double(i);
    const double phi = 2.0 * M_PI * t / 60.0;
    const double r = 8.0 + 0.7 * std::sin(2.0 * M_PI * t / 37.0);
    const Vec3 p(r * std::cos(phi), r * std::sin(phi), 0.3 * std::sin(t / 9.0));
    const Vec3 fwd(-std::sin(phi), std::cos(phi), 0.0), down(0.0, 0.0, -1.0);
    Mat33 R;
    R.col(0) = down.cross(fwd);
    R.col(1) = down;
    R.col(2) = fwd;
    const SE3 T_world_body(SO3(Eigen::Quaterniond(R).normalized()), p);
    P->truth.push_back(T_world_body.inverse());
    // the variables: the truth perturbed
    SE3 noisy = SE3::exp(
                          o.perturb *
                          (Vec6() << 0.02 * N(gen), 0.02 * N(gen), 0.02 * N(gen), 0.003 * N(gen),
                           0.003 * N(gen), 0.003 * N(gen))
                              .finished()) *
        P->truth.back();
    if (o.gapAt >= 0 && i > o.gapAt) {
      noisy = noisy * SE3(SO3::rotZ(o.gapMovePsi), o.gapMoveT).inverse();
    }
    const int64_t extraUs = o.gapAt >= 0 && i > o.gapAt ? int64_t(o.gapExtraSec * 1e6) : 0;
    prob.inertialPose_set(i, noisy, Vec3::Zero(), Vec3::Zero(), t0 + int64_t(i) * 1000000 + extraUs);
  }
  const int64_t camIdx = prob.cameraModel_addNew(makeCamera(), t0, -1, 0, true);
  const int64_t extIdx = prob.T_Cam_BodyImu_addNew(T_cam_body, t0, -1, 0, true);
  for (int i = 0; i < numRigs; i++) {
    prob.cameraModel_setRef(i, 0, int(camIdx));
    prob.T_Cam_BodyImu_setRef(i, 0, int(extIdx));
  }
  const CameraModelParam cam = makeCamera();
  auto project = [&](int rig, const Vec3& X, Vec2& px) {
    const Vec3 Xc = T_cam_body * (P->truth[rig] * X);
    if (Xc.z() < 0.5 || Xc.norm() > 25.0 || !cam.project(Xc, px)) {
      return false;
    }
    return px.x() > 5.0 && px.x() < 635.0 && px.y() > 5.0 && px.y() < 475.0;
  };
  auto randomLandmark = [&]() {
    const double a = 2.0 * M_PI * U(gen);
    const double rad = U(gen) < 0.3 ? 4.0 + U(gen) : 12.0 + 3.0 * U(gen);
    return Vec3(rad * std::cos(a), rad * std::sin(a), -1.5 + 4.0 * U(gen));
  };
  const Mat22 sqrtH = Mat22::Identity() * 2.0; // 0.5 px

  // ordinary points: observations within +-2 s of the host
  struct Track {
    Vec3 X;
    int host;
    std::vector<std::pair<int, Vec2>> obs;
    bool inverseDepth;
  };
  std::vector<Track> tracks;
  for (int h = 2; h + 2 < numRigs; h++) {
    for (int k = 0; k < 6; k++) {
      Track tr{randomLandmark(), h, {}, k % 2 == 0};
      for (int r = h - 2; r <= h + 2; r++) {
        Vec2 px;
        if (project(r, tr.X, px)) {
          tr.obs.emplace_back(r, px + 0.3 * Vec2(N(gen), N(gen)));
        }
      }
      bool hostSees = false, before = false, after = false;
      for (const auto& ob : tr.obs) {
        hostSees |= ob.first == h;
        before |= ob.first <= o.gapAt;
        after |= ob.first > o.gapAt;
      }
      if (o.gapAt >= 0 && before && after) {
        continue; // (crosses the gap)
      }
      if (tr.obs.size() >= 3 && hostSees) {
        tracks.push_back(tr);
      }
    }
  }
  // the loop twin: an ordinary point and a loop point with the same geometry (one interval)
  Track twin{Vec3::Zero(), 30, {}, true};
  if (o.shortLoopTwin) {
    for (int attempt = 0; attempt < 1000 && twin.obs.size() < 3; attempt++) {
      twin.X = randomLandmark();
      twin.obs.clear();
      for (const int r : {30, 31, 33}) {
        Vec2 px;
        if (project(r, twin.X, px)) {
          twin.obs.emplace_back(r, px + 0.3 * Vec2(N(gen), N(gen)));
        }
      }
    }
    tracks.push_back(twin);
  }
  std::vector<std::pair<int64_t, int64_t>> spans;
  for (const auto& tr : tracks) {
    spans.emplace_back(
        prob.inertialPose(tr.obs.front().first).timestampUs,
        prob.inertialPose(tr.obs.back().first).timestampUs);
  }
  if (o.junction && o.gapAt >= 0) {
    prob.segmentBreaks_set({{o.gapAt, o.gapAt + 1}});
  }
  if (o.knotInit != 0.0) {
    setenv("VIBA_YAW_KNOT_INIT", std::to_string(o.knotInit).c_str(), 1);
  }
  prob.yawKnots_init(10.0, spans, 1.0 / 0.01, 0.0, 1.0 / 1.0);
  unsetenv("VIBA_YAW_KNOT_INIT");
  // all point tracks first (the factors keep pointers to them)
  for (const auto& tr : tracks) {
    Vec3 X0 = tr.X + o.perturb * 0.05 * Vec3(N(gen), N(gen), N(gen));
    if (o.gapAt >= 0 && tr.host > o.gapAt) {
      X0 = SE3(SO3::rotZ(o.gapMovePsi), o.gapMoveT) * X0; // (moved with its rigs)
    }
    const int64_t idx = prob.pointTrack_addNew(X0);
    prob.pointTrack_setHost(idx, tr.host, tr.inverseDepth);
  }
  for (size_t k = 0; k < tracks.size(); k++) {
    for (const auto& [r, px] : tracks[k].obs) {
      prob.addVisualFactor(r, 0, int64_t(k), px, sqrtH, prob.reprojErrorLoss());
    }
  }
  if (o.shortLoopTwin) {
    P->twinTrack = int64_t(tracks.size()) - 1;
    P->twinLoop = prob.loopPoint_addNew(prob.pointTrack_world(P->twinTrack), twin.host, true);
    for (const auto& [r, px] : twin.obs) {
      prob.addLoopObservation(r, 0, P->twinLoop, px, sqrtH, 0, 0);
    }
  }
  // loop points: seen from 3 rigs around t and from 3 rigs around t + 60 s
  int pair = 0;
  for (int t = 8; o.gapAt >= 0 && o.gapLoop && t + 1 <= o.gapAt && t + 61 < numRigs; t += 6, pair++) {
    for (int k = 0; k < 4; k++) {
      const Vec3 X = randomLandmark();
      std::vector<std::pair<int, Vec2>> v1, v2;
      for (int r = t - 1; r <= t + 1; r++) {
        Vec2 px;
        if (project(r, X, px)) {
          v1.emplace_back(r, px + 0.3 * Vec2(N(gen), N(gen)));
        }
        if (r + 60 > o.gapAt && project(r + 60, X, px)) {
          v2.emplace_back(r + 60, px + 0.3 * Vec2(N(gen), N(gen)));
        }
      }
      if (v1.size() >= 2 && v2.size() >= 2) {
        P->pendingLoop.push_back({X + o.perturb * 0.05 * Vec3(N(gen), N(gen), N(gen)), v1.front().first, v1, v2, pair});
      }
    }
  }
  for (int t = 8; t + 61 < numRigs && o.gapAt < 0; t += 6, pair++) {
    for (int k = 0; k < 4; k++) {
      const Vec3 X = randomLandmark();
      std::vector<std::pair<int, Vec2>> v1, v2;
      for (int r = t - 1; r <= t + 1; r++) {
        Vec2 px;
        if (project(r, X, px)) {
          v1.emplace_back(r, px + 0.3 * Vec2(N(gen), N(gen)));
        }
        if (project(r + 60, X, px)) {
          v2.emplace_back(r + 60, px + 0.3 * Vec2(N(gen), N(gen)));
        }
      }
      if (v1.size() < 2 || v2.size() < 2) {
        continue;
      }
      const int64_t lp =
          prob.loopPoint_addNew(X + o.perturb * 0.05 * Vec3(N(gen), N(gen), N(gen)), v1.front().first, k % 2 == 0);
      for (const auto& [r, px] : v1) {
        prob.addLoopObservation(r, 0, lp, px, sqrtH, 0, pair);
      }
      for (const auto& [r, px] : v2) {
        prob.addLoopObservation(r, 0, lp, px, sqrtH, 1, pair);
      }
    }
  }
  if (o.bridges) {
    prob.addLoopBridge(10, 100, makeBridge(P->truth, 10, 100, true, true, o.bridgeOffset, o.bridgeOffsetPsi));
    prob.addLoopBridge(95, 25, makeBridge(P->truth, 95, 25, true, false, -o.bridgeOffset, -o.bridgeOffsetPsi));
    prob.addLoopBridge(40, 70, makeBridge(P->truth, 40, 70, false, true, o.bridgeOffset, 0.0));
  }
  if (o.gapAt >= 0 && o.gapBridge) {
    prob.addLoopBridge(40, 80, makeBridge(P->truth, 40, 80, true, true, Vec3::Zero(), 0.0));
  }
  if (o.junction && o.gapAt >= 0) {
    const Mat<4, 4> stiff = Vec4(1e6, 1e6, 1e6, 1e10).asDiagonal();
    const Mat<4, 4> loop = o.junctionLoopSd.cwiseProduct(o.junctionLoopSd).cwiseInverse().asDiagonal();
    prob.addSegmentJunction(o.gapAt, o.gapAt + 1, stiff, loop);
  }
  if (o.virtualPoints) {
    prob.loopVirtual_build();
  }
  if (o.priors) {
    Mat66 H = Mat66::Identity();
    H.topLeftCorner<3, 3>() *= 1.0 / (0.1 * 0.1);
    H.bottomRightCorner<3, 3>() *= 1.0 / (0.02 * 0.02);
    Mat66 Hweak = Mat66::Identity(); // (after a gap: 10 m, 0.3 rad)
    Hweak.topLeftCorner<3, 3>() *= 1.0 / (10.0 * 10.0);
    Hweak.bottomRightCorner<3, 3>() *= 1.0 / (0.3 * 0.3);
    for (int i = 0; i < (o.priorRig0Only ? 1 : numRigs); i++) {
      prob.addPosePrior(i, P->truth[i], o.gapAt >= 0 && i > o.gapAt ? Hweak : H);
    }
  }
  prob.registerPointVariables();
  P->opt->registeredVariablesToEliminationRange();
  return P;
}

// cost of the visual factors and of the loop observations (the knot priors left out: they are
// not invariant, by design)
double visualCost(const small_thing::Optimizer& opt) {
  double c = 0.0;
  for (const auto& [_, st] : opt.factorStores.stores) {
    const std::string name = st->name();
    if (name.find("VisualFactor") != std::string::npos ||
        name.find("LoopObservationStore") != std::string::npos) {
      if (st->role() != small_thing::FactorStoreBase::kRolePreconditionerOnly) {
        c += st->computeCost(false);
      }
    }
  }
  return c;
}

int maxSpanIntervals(SingleSessionProblem& prob) {
  int m = 0;
  for (const auto& o : prob.loopStore()->observations()) {
    m = std::max(m, o.kHi - o.kLo + 1);
  }
  return m;
}

} // namespace

TEST(LoopBundle, WrapEqualsYawDrifted) {
  Options o;
  o.knotInit = 2e-3;
  o.shortLoopTwin = true;
  auto P = build(o);
  auto& prob = *P->prob;
  // the twin's observations from rigs other than the host, both ways
  std::vector<Vec2> plain, loop;
  for (const auto& [_, st] : P->opt->factorStores.stores) {
    if (st->name().find("YawDrifted<visual_inertial_ba::VisualFactorHosted") == std::string::npos ||
        st->role() != small_thing::FactorStoreBase::kRoleNormal) {
      continue;
    }
    for (int64_t k = 0; k < st->numCosts(); k++) {
      if (st->costVar(k, 0) == &prob.pointTrack(P->twinTrack)) {
        Eigen::VectorXd e(2);
        st->unweightedError(k, e);
        plain.push_back(e);
      }
    }
  }
  const auto* store = prob.loopStore();
  for (int64_t k = 0; k < store->numCosts(); k++) {
    const auto& ob = store->observations()[k];
    if (ob.point == P->twinLoop && ob.kHi >= ob.kLo) {
      Eigen::VectorXd e(2);
      store->unweightedError(k, e);
      loop.push_back(e);
    }
  }
  ASSERT_EQ(plain.size(), loop.size());
  ASSERT_GE(plain.size(), 1u);
  for (size_t k = 0; k < plain.size(); k++) {
    EXPECT_LT((plain[k] - loop[k]).norm(), 1e-9) << plain[k].transpose() << " / " << loop[k].transpose();
  }
}

TEST(LoopBundle, GaugeNeutralManyIntervals) {
  Options o;
  auto P = build(o);
  auto& prob = *P->prob;
  const int span = maxSpanIntervals(prob);
  std::cout << "knots " << prob.numYawKnots() << ", loop observations span up to " << span
            << " knot intervals" << std::endl;
  ASSERT_GE(span, 5);
  const double before = visualCost(*P->opt);
  prob.yawKnots_gaugeTest(3.4 / 60.0 * M_PI / 180.0); // 3.4 deg/min (+ 30 x that in m/s)
  const double after = visualCost(*P->opt);
  std::cout << "visual + loop cost " << before << " -> " << after << " with the knots moved"
            << std::endl;
  EXPECT_NEAR(after, before, 1e-9 * before);
  // without the wrap the same move is not neutral (the test sees it)
  prob.yawKnots_setActive(false);
  const double plain = visualCost(*P->opt);
  std::cout << "  the same without the knots in the factors: " << plain << std::endl;
  EXPECT_GT(std::abs(plain - before), 1e-3 * before);
  prob.yawKnots_setActive(true);
}

TEST(LoopBundle, Jacobians) {
  Options o;
  o.knotInit = 1e-3; // as --verify-jacobians with VIBA_YAW_KNOT_INIT
  o.virtualPoints = true;
  auto P = build(o);
  ASSERT_GE(maxSpanIntervals(*P->prob), 5);
  std::string failures;
  const bool ok = P->opt->verifyJacobians(1e-7, 1e-3, 1e-3, false, [&](const std::string& m) {
    if (m.find("FAILED") != std::string::npos || m.find("LoopObservationStore") != std::string::npos) {
      std::cout << m;
    }
    if (m.find("FAILED") != std::string::npos) {
      failures += m;
    }
  });
  EXPECT_TRUE(ok) << failures;
}

TEST(LoopBundle, FactorProduct) {
  Options o;
  o.priors = true;
  auto P = build(o);
  auto& opt = *P->opt;
  auto solver = opt.initSolver(1, true);
  const auto& acc = solver->accessor();
  Eigen::VectorXd grad = Eigen::VectorXd::Zero(solver->order());
  Eigen::VectorXd hess = Eigen::VectorXd::Zero(solver->dataSize());
  opt.computeGradHess(grad.data(), acc, hess.data(), false, false, nullptr);
  opt.addDamping(hess, acc, 1e-4);
  const int64_t start = opt.elimRanges.back();
  solver->factorUpTo(hess.data(), start);
  std::mt19937 gen(3);
  std::normal_distribution<double> N(0.0, 1.0);
  Eigen::VectorXd v(solver->order());
  for (int i = 0; i < v.size(); i++) {
    v[i] = N(gen);
  }
  const int64_t off = solver->spanVectorOffset(start);
  Eigen::VectorXd ref = Eigen::VectorXd::Zero(solver->order());
  solver->addMvFrom(hess.data(), start, v.data(), solver->order(), ref.data(), solver->order(), 1);
  solver->factorFrom(hess.data(), start);
  Eigen::VectorXd out = Eigen::VectorXd::Zero(solver->order());
  small_thing::addFactorProductFrom(*solver, hess.data(), start, v.data(), out.data());
  const double rel = (out - ref).tail(solver->order() - off).norm() / ref.tail(solver->order() - off).norm();
  std::cout << "L (L^T v) against M v: relative difference " << rel << " (reduced size "
            << solver->order() - off << ")" << std::endl;
  EXPECT_LT(rel, 1e-10);
  // the same with 4 threads
  dispenso::ThreadPool pool(4);
  Eigen::VectorXd out4 = Eigen::VectorXd::Zero(solver->order());
  small_thing::addFactorProductFrom(*solver, hess.data(), start, v.data(), out4.data(), &pool);
  const double rel4 = (out4 - out).tail(solver->order() - off).norm() / out.tail(solver->order() - off).norm();
  std::cout << "4 threads against 1: relative difference " << rel4 << std::endl;
  EXPECT_LT(rel4, 1e-13);
}

namespace {
small_thing::Optimizer::Settings pcgSettings(SingleSessionProblem& prob) {
  small_thing::Optimizer::Settings s;
  s.numThreads = 1;
  s.solverType = small_thing::Optimizer::Solver_PCG_MatrixFree;
  s.matrixFree = prob.loopStore();
  s.pcgMaxIterations = 500;
  s.pcgDesiredResidual = 1e-13;
  s.log = nullptr;
  return s;
}
} // namespace

TEST(LoopBundle, PcgStepEqualsDenseSolve) {
  for (const double damping : {1e-4, 1e-8}) {
    Options o;
    o.priors = true;
    auto P = build(o);
    auto& prob = *P->prob;
    auto r = P->opt->linearSolveForTest(pcgSettings(prob), damping, /* densify = */ true);
    prob.loopStore()->addTrueHessianDense(r.dense, damping);
    const Eigen::VectorXd ref = r.dense.ldlt().solve(r.grad);
    const double rel = (r.step - ref).norm() / ref.norm();
    std::cout << "damping " << damping << ": PCG step against the dense solve of the true system: "
              << rel << "\n  " << r.report << std::endl;
    EXPECT_LT(rel, 1e-7);
  }
}

TEST(LoopBundle, VirtualPointsSameStep) {
  // the same true system with and without virtual points: only the preconditioner changes
  Options o;
  o.priors = true;
  auto A = build(o);
  o.virtualPoints = true;
  auto B = build(o);
  // (small: the damping of the rigs is relative to the diagonal of the factorized matrix, which
  // the virtual points change)
  const double damping = 1e-10;
  auto ra = A->opt->linearSolveForTest(pcgSettings(*A->prob), damping);
  auto rb = B->opt->linearSolveForTest(pcgSettings(*B->prob), damping);
  std::cout << "without virtual points:\n  " << ra.report << "\nwith virtual points:\n  "
            << rb.report << std::endl;
  // compare the steps of the rigs (the vector orders of the two problems differ)
  auto rigStep = [](small_thing::Optimizer& opt, SingleSessionProblem& prob,
                    const Eigen::VectorXd& step) {
    auto solver = opt.initSolver(1, true);
    Eigen::VectorXd out(6 * prob.numRigVariables());
    for (int64_t i = 0; i < prob.numRigVariables(); i++) {
      out.segment<6>(6 * i) =
          step.segment<6>(solver->accessor().paramStart(prob.inertialPose(i).T_bodyImu_world.index));
    }
    return out;
  };
  const Eigen::VectorXd sa = rigStep(*A->opt, *A->prob, ra.step);
  const Eigen::VectorXd sb = rigStep(*B->opt, *B->prob, rb.step);
  const double rel = (sa - sb).norm() / sa.norm();
  std::cout << "rig steps: relative difference " << rel << std::endl;
  EXPECT_LT(rel, 1e-5);
}

TEST(LoopBundle, LevenbergMarquardt) {
  // (errors of the start small enough for the truncated Huber loss of the observations: beyond
  // 3 sigma an observation has no gradient and does not come back)
  Options o;
  o.priors = true;
  o.virtualPoints = true;
  o.perturb = 0.25;
  auto P = build(o);
  auto& prob = *P->prob;
  auto s = pcgSettings(prob);
  s.maxNumIterations = 15;
  s.pcgDesiredResidual = 1e-8;
  s.pcgMaxIterations = 200;
  s.preStepCallback = [&](int) {
    prob.yawKnots_apply();
    prob.loopVirtual_sync();
  };
  const auto summary = P->opt->optimize(s);
  std::cout << "LM with the matrix-free loop term: cost " << summary.initialCost << " -> "
            << summary.finalCost << " in " << summary.numIterations << " iterations" << std::endl;
  // noise floor: 0.3 px of noise against a sigma of 0.5 px, 2 components per observation
  int64_t numObs = 0;
  for (const auto& [_, st] : P->opt->factorStores.stores) {
    const std::string name = st->name();
    if ((name.find("VisualFactor") != std::string::npos ||
         name.find("LoopObservationStore") != std::string::npos) &&
        st->role() != small_thing::FactorStoreBase::kRolePreconditionerOnly) {
      numObs += st->numCosts();
    }
  }
  const double floor = 0.5 * 2.0 * (0.3 / 0.5) * (0.3 / 0.5) * numObs;
  std::cout << "noise floor of the cost about " << floor << " (" << numObs << " observations)"
            << std::endl;
  EXPECT_LT(summary.finalCost, 1.3 * floor);
  // the rigs near the truth
  double worst = 0.0;
  for (int64_t i = 0; i < prob.numRigVariables(); i++) {
    worst = std::max(
        worst,
        (prob.inertialPose(i).T_bodyImu_world.value.inverse().translation() -
         P->truth[i].inverse().translation())
            .norm());
  }
  // (printed only: without inertial factors the scale and the drift of this problem are held by
  // the pose priors alone, 10 cm, so a few cm from the truth are within the model)
  std::cout << "largest rig position error " << worst << " m" << std::endl;
}

// the adaptive PCG tolerance (Eisenstat-Walker) against the fixed one: the same end, fewer PCG
// iterations in all; 4 threads for the product
TEST(LoopBundle, LevenbergMarquardtAdaptivePcg) {
  double cost[2];
  int pcgIters[2];
  for (const bool adaptive : {false, true}) {
    Options o;
    o.priors = true;
    o.virtualPoints = true;
    o.perturb = 0.25;
    auto P = build(o);
    auto& prob = *P->prob;
    auto s = pcgSettings(prob);
    s.numThreads = 4;
    s.maxNumIterations = 15;
    s.pcgDesiredResidual = 1e-8;
    s.pcgMaxIterations = 200;
    s.pcgAdaptive = adaptive;
    s.pcgEtaMin = 1e-8;
    s.pcgEtaMax = 0.1;
    int total = 0;
    s.log = [&](const std::string& m) {
      const size_t at = m.find("iters: ");
      if (at != std::string::npos) {
        total += std::atoi(m.c_str() + at + 7);
      }
    };
    s.preStepCallback = [&](int) {
      prob.yawKnots_apply();
      prob.loopVirtual_sync();
    };
    const auto summary = P->opt->optimize(s);
    cost[adaptive] = summary.finalCost;
    pcgIters[adaptive] = total;
    std::cout << (adaptive ? "adaptive" : "fixed 1e-8") << ": cost " << summary.initialCost << " -> "
              << summary.finalCost << ", " << summary.numIterations << " iterations, " << total
              << " PCG iterations in all" << std::endl;
  }
  EXPECT_NEAR(cost[1], cost[0], 1e-3 * cost[0]);
  EXPECT_LT(pcgIters[1], pcgIters[0]);
}

// ---------------------------------------------------------------------------------------------
// Bridge factors (LoopBridge): matrix-free relative conditions between two far key rigs

namespace {
void printBridges(SingleSessionProblem& prob, const char* when) {
  const auto* store = prob.loopBridgeStore();
  for (int64_t i = 0; i < store->numCosts(); i++) {
    const auto& b = store->bridges()[i];
    const auto st = store->state(i);
    std::cout << "bridge " << b.label << " [" << when << "]: e_gps " << st.eXY.transpose() << " m, "
              << st.ePsi * 180.0 / M_PI << " deg (whitened " << st.gpsNorm << "), e_z " << st.eZ
              << " m, cost " << st.cost << ", knot intervals " << (b.kHi - b.kLo + 1) << std::endl;
  }
}
} // namespace

TEST(LoopBundle, BridgeJacobians) {
  Options o;
  o.knotInit = 1e-3; // knots away from 0
  o.virtualPoints = true;
  o.bridges = true;
  auto P = build(o);
  auto& prob = *P->prob;
  const auto& bridges = prob.loopBridgeStore()->bridges();
  ASSERT_EQ(bridges.size(), 3u);
  ASSERT_GE(bridges[0].kHi - bridges[0].kLo + 1, 5);
  printBridges(prob, "start");
  std::string failures;
  bool sawBridge = false;
  const bool ok = P->opt->verifyJacobians(1e-7, 1e-3, 1e-3, false, [&](const std::string& m) {
    if (m.find("FAILED") != std::string::npos || m.find("LoopBridgeStore") != std::string::npos) {
      std::cout << m;
    }
    sawBridge |= m.find("LoopBridgeStore") != std::string::npos;
    if (m.find("FAILED") != std::string::npos) {
      failures += m;
    }
  });
  EXPECT_TRUE(ok) << failures;
  EXPECT_TRUE(sawBridge);
}

TEST(LoopBundle, BridgeGaugeNeutral) {
  Options o;
  o.bridges = true;
  auto P = build(o);
  auto& prob = *P->prob;
  const auto* store = prob.loopBridgeStore();
  ASSERT_GE(store->bridges()[0].kHi - store->bridges()[0].kLo + 1, 5);
  std::vector<Eigen::VectorXd> r0;
  for (int64_t i = 0; i < store->numCosts(); i++) {
    Eigen::VectorXd e(4);
    ASSERT_FALSE(store->unweightedError(i, e));
    r0.push_back(e);
  }
  const double before = store->computeCost(false);
  prob.yawKnots_gaugeTest(3.4 / 60.0 * M_PI / 180.0); // 3.4 deg/min (+ 30 x that in m/s)
  const double after = store->computeCost(false);
  double worst = 0.0;
  for (int64_t i = 0; i < store->numCosts(); i++) {
    Eigen::VectorXd e(4);
    ASSERT_FALSE(store->unweightedError(i, e));
    worst = std::max(worst, (e - r0[i]).norm());
  }
  std::cout << "bridge cost " << before << " -> " << after
            << " with the knots moved; largest change of a whitened error " << worst << std::endl;
  EXPECT_NEAR(after, before, 1e-9 * before);
  EXPECT_LT(worst, 1e-9);
  // without the wrap the same move is not neutral (the test sees it)
  prob.yawKnots_setActive(false);
  const double plain = store->computeCost(false);
  std::cout << "  the same without the knots in the factors: " << plain << std::endl;
  EXPECT_GT(std::abs(plain - before), 1e-3 * before);
  prob.yawKnots_setActive(true);
}

TEST(LoopBundle, BridgePcgStepEqualsDenseSolve) {
  for (const double damping : {1e-4, 1e-8}) {
    Options o;
    o.priors = true;
    o.bridges = true;
    auto P = build(o);
    auto& prob = *P->prob;
    auto r = P->opt->linearSolveForTest(pcgSettings(prob), damping, /* densify = */ true);
    Eigen::MatrixXd noBridge = r.dense;
    prob.loopStore()->addTrueHessianDense(r.dense, damping);
    prob.loopStore()->setBridges(nullptr);
    prob.loopStore()->addTrueHessianDense(noBridge, damping);
    prob.loopStore()->setBridges(prob.loopBridgeStore());
    const Eigen::VectorXd ref = r.dense.ldlt().solve(r.grad);
    const Eigen::VectorXd refNo = noBridge.ldlt().solve(r.grad);
    const double rel = (r.step - ref).norm() / ref.norm();
    std::cout << "damping " << damping << ": PCG step with bridges against the dense solve of the true system: "
              << rel << " (without the bridges' curvature the dense step differs by "
              << (refNo - ref).norm() / ref.norm() << ")\n  " << r.report << std::endl;
    EXPECT_LT(rel, 1e-7);
    EXPECT_GT((refNo - ref).norm() / ref.norm(), 1e-4); // (the bridges' curvature matters)
  }
}

// a gap after rig 55: the rigs and points after it start 2.5 m / 1.8 m / 0.6 m and 1 deg away; a
// bridge 40 -> 80 with the truth's relative pose pulls them back. Two variants:
//  - plain: drift knots inactive, pose priors at the truth (weak after the gap): the truth is the
//    minimum up to the weakly held tilt and scale of the part after the gap; the bridge's far rig
//    comes back to it;
//  - knots: drift knots active (the bridge spans 5 intervals), a prior on the first rig only (pose
//    priors on other rigs are not knot-neutral: the knots would move the rigs past them and the
//    fold of the knots before each iteration would raise their cost); flat directions remain
//    (scale, tilt of the part after the gap), so only the bridge's residual is checked.
// Both: the cost at the start of every iteration (after the knots are folded) never goes up, the
// bridge's residual goes to (about) 0.
TEST(LoopBundle, BridgeLevenbergMarquardt) {
  for (const bool knots : {false, true}) {
    Options o;
    o.priors = true;
    o.priorRig0Only = knots;
    o.perturb = 0.25;
    o.gapAt = 55;
    auto P = build(o);
    auto& prob = *P->prob;
    prob.yawKnots_setActive(knots);
    std::cout << (knots ? "--- drift knots active, prior on the first rig" : "--- drift knots inactive, pose priors")
              << std::endl;
    printBridges(prob, "start");
    const auto s0 = prob.loopBridgeStore()->state(0);
    EXPECT_GT(s0.gpsNorm, 2.0); // (robust part of the Huber loss at the start)
    auto s = pcgSettings(prob);
    s.maxNumIterations = 80;
    s.pcgDesiredResidual = 1e-10;
    s.pcgMaxIterations = 300;
    std::vector<double> costs;
    s.preStepCallback = [&](int) {
      prob.yawKnots_apply();
      prob.loopVirtual_sync();
      costs.push_back(P->opt->computeCost(false));
    };
    const auto summary = P->opt->optimize(s);
    prob.yawKnots_apply();
    printBridges(prob, "end");
    std::cout << "LM with a bridge over the gap: cost " << summary.initialCost << " -> " << summary.finalCost
              << " in " << summary.numIterations << " iterations; at the start of each:";
    for (const double c : costs) {
      std::cout << " " << c;
    }
    std::cout << std::endl;
    for (size_t k = 1; k < costs.size(); k++) {
      EXPECT_LE(costs[k], costs[k - 1] * (1.0 + 1e-12)) << "iteration " << k;
    }
    EXPECT_LE(P->opt->computeCost(false), costs.back() * (1.0 + 1e-12));
    const auto s1 = prob.loopBridgeStore()->state(0);
    EXPECT_LT(s1.gpsNorm, 0.05);
    EXPECT_LT(std::abs(s1.eZ), 0.02);
    EXPECT_LT(s1.eXY.norm(), 0.05);
    EXPECT_LT(std::abs(s1.ePsi), 0.05 * M_PI / 180.0);
    double worst = 0.0;
    for (int64_t i = o.gapAt + 1; i < prob.numRigVariables(); i++) {
      worst = std::max(
          worst,
          (prob.inertialPose(i).T_bodyImu_world.value.inverse().translation() - P->truth[i].inverse().translation())
              .norm());
    }
    auto posErr = [&](int i) {
      return (prob.inertialPose(i).T_bodyImu_world.value.inverse().translation() - P->truth[i].inverse().translation())
          .norm();
    };
    std::cout << "largest rig position error after the gap " << worst << " m (start: moved by "
              << o.gapMoveT.norm() << " m and " << o.gapMovePsi * 180.0 / M_PI << " deg); rig 40 " << posErr(40)
              << " m, rig 80 " << posErr(80) << " m, rig 56 " << posErr(56) << " m, rig 120 " << posErr(120) << " m"
              << std::endl;
    if (!knots) {
      // the bridge's far rig back at the truth (the part before the gap is held by its priors); the
      // other rigs after the gap only as far as the weak priors hold the tilt and scale of that part
      // (0.3 rad on each of 65 rigs: about 2 deg, i.e. decimetres to a metre at 15 m)
      EXPECT_LT(posErr(80), 0.05);
      EXPECT_LT(worst, 1.5);
    }
  }
}

// --lc-bridge-cov: the marginal covariance J H^-1 J^T of the raw bridge errors under the problem
// without the matrix-free terms (one sparse factorization with damping 1e-12 plus iterative
// refinement, sensitivity::Linearization) against the dense inverse of the same undamped H. With a
// gap after rig 55 (no loop points, no track across it, weak pose priors after it) and the drift
// knots away from 0. Also: the raw Jacobian whitened by W is the store's own Jacobian.
TEST(LoopBundle, BridgeMarginalCovariance) {
  // (second round: a segment break at the gap, its junction with the loop-stage prior in H)
  double sdGapNoJunction = 0.0;
  for (const bool junction : {false, true}) {
  Options o;
  o.priors = true;
  o.bridges = true;
  o.gapAt = 55;
  o.knotInit = 1e-3;
  o.junction = junction;
  auto P = build(o);
  auto& prob = *P->prob;
  auto& opt = *P->opt;
  prob.segmentJunctions_useLoopPrior(true);
  std::cout << (junction ? "--- with the junction (loop-stage prior 10 m, 1 deg)" : "--- no junction") << std::endl;
  const auto* store = prob.loopBridgeStore();
  ASSERT_EQ(store->numCosts(), 4);
  sensitivity::Options so;
  so.damping = 1e-12;
  so.numThreads = 1;
  std::string report;
  const auto cov = bridgeMarginalCovariances(opt, *store, so, &report);
  std::cout << report << std::endl;
  // dense reference: the undamped Gauss-Newton H of every non-matrix-free store
  auto solver = opt.initSolver(1, true, {}, small_thing::Optimizer::Order_Amd);
  const auto& acc = solver->accessor();
  Eigen::VectorXd grad = Eigen::VectorXd::Zero(solver->order());
  Eigen::VectorXd hess = Eigen::VectorXd::Zero(solver->dataSize());
  opt.computeGradHess(grad.data(), acc, hess.data(), false, false, nullptr);
  Eigen::MatrixXd H;
  solver->skel().densify(H, hess.data(), /* fillUpperHalf = */ true, 0);
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(H);
  ASSERT_EQ(eig.info(), Eigen::Success);
  std::cout << "dense H: " << H.rows() << " x " << H.cols() << ", eigenvalues " << eig.eigenvalues().minCoeff()
            << " .. " << eig.eigenvalues().maxCoeff() << std::endl;
  // null directions of H (relative eigenvalue < 1e-12): which variables carry them (variable index,
  // its tangent dim); the pseudo-inverse leaves them out, and the bridges' J has to be orthogonal
  // to them (checked below)
  const double lmax = eig.eigenvalues().maxCoeff();
  Eigen::VectorXd invEig = Eigen::VectorXd::Zero(H.rows());
  std::vector<int> nullCols;
  for (int k = 0; k < H.rows(); k++) {
    if (eig.eigenvalues()[k] > 1e-12 * lmax) {
      invEig[k] = 1.0 / eig.eigenvalues()[k];
    } else {
      nullCols.push_back(k);
      Eigen::Index top;
      eig.eigenvectors().col(k).cwiseAbs().maxCoeff(&top);
      int64_t var = -1;
      for (int64_t v = 0; v < int64_t(opt.paramSizes.size()); v++) {
        if (top >= acc.paramStart(v) && top < acc.paramStart(v) + acc.paramSize(v)) {
          var = v;
        }
      }
      std::cout << "null direction " << k << " (eigenvalue " << eig.eigenvalues()[k] << "): largest entry at "
                << top << ", variable " << var << " of dim " << (var >= 0 ? acc.paramSize(var) : -1)
                << ", entries there " << eig.eigenvectors().col(k).segment(acc.paramStart(var), acc.paramSize(var)).transpose()
                << std::endl;
    }
  }
  const Eigen::MatrixXd Hinv = eig.eigenvectors() * invEig.asDiagonal() * eig.eigenvectors().transpose();
  for (int64_t i = 0; i < store->numCosts(); i++) {
    const auto& b = store->bridges()[i];
    Vec4 e;
    Mat<4, Eigen::Dynamic> J;
    std::vector<std::pair<int64_t, int>> cols;
    ASSERT_TRUE(store->rawLinearization(i, acc, e, J, cols));
    Eigen::MatrixXd Jd = Eigen::MatrixXd::Zero(4, H.rows());
    int xc = 0;
    for (const auto& [off, dim] : cols) {
      Jd.middleCols(off, dim) += J.middleCols(xc, dim);
      xc += dim;
    }
    const Mat<4, 4> ref = Jd * Hinv * Jd.transpose();
    for (const int k : nullCols) {
      // (relative to the row norms of J)
      EXPECT_LT((Jd * eig.eigenvectors().col(k)).norm() / Jd.norm(), 1e-6) << "bridge " << i << ", null direction " << k;
    }
    const Vec4 sd = ref.diagonal().cwiseSqrt();
    double worst = 0.0;
    for (int r = 0; r < 4; r++) {
      for (int s = 0; s < 4; s++) {
        worst = std::max(worst, std::abs(cov[i].cov(r, s) - ref(r, s)) / (sd[r] * sd[s]));
      }
    }
    std::cout << "bridge " << b.label << ": sd (x, y, yaw deg, z) " << sd[0] << " " << sd[1] << " "
              << sd[2] * 180.0 / M_PI << " " << sd[3] << "; errors " << e.transpose()
              << "; largest difference to the dense inverse / (sd_r sd_s) " << worst << ", refinement residual "
              << cov[i].refineResidual << ", estimated error " << cov[i].covError << std::endl;
    EXPECT_TRUE(cov[i].ok);
    EXPECT_LT(cov[i].covError, 1e-8);
    // (limited by the dense reference itself: eigen-decomposition of an H with eigenvalues from 1e-9
    // to 1e7, its null directions on point variables, printed above)
    EXPECT_LT(worst, 1e-6);
    EXPECT_LT((cov[i].e - e).norm(), 1e-12);
    // whitened = W raw (rows of absent terms 0)
    Vec4 rw;
    Mat<4, Eigen::Dynamic> Jw, Jraw;
    ASSERT_TRUE(store->evaluate(b, rw, &Jw));
    Vec4 rr;
    ASSERT_TRUE(store->evaluate(b, rr, &Jraw, nullptr, false));
    Mat<4, 4> W = Mat<4, 4>::Zero();
    if (b.hasGps) {
      W.topLeftCorner<3, 3>() = b.sqrtInfo;
    }
    if (b.hasBaro) {
      W(3, 3) = 1.0 / b.baroSd;
    }
    EXPECT_LT((W * rr - rw).norm(), 1e-12);
    EXPECT_LT((W * Jraw - Jw).norm(), 1e-9 * (1.0 + Jw.norm()));
  }
  // the junction (10 m) adds to the weak priors that hold the part after the gap
  if (junction) {
    EXPECT_LT(std::sqrt(cov[3].cov(0, 0)), sdGapNoJunction);
  } else {
    sdGapNoJunction = std::sqrt(cov[3].cov(0, 0));
  }
  // the bridge over the gap is held by the weak priors only: metres
  EXPECT_GT(std::sqrt(cov[3].cov(0, 0)), 0.5);
  }
}

// ---------------------------------------------------------------------------------------------
// Segment breaks (--segment-breaks): no IMU between two consecutive key rigs, a junction factor on
// their relative pose in 4 dof (x, y, z, heading), stiff in the open-loop passes, the file's
// covariance in the loop stage

namespace {
small_thing::FactorStoreBase* junctionStore(small_thing::Optimizer& opt) {
  for (auto& [_, st] : opt.factorStores.stores) {
    if (st->name().find("SegmentJunction") != std::string::npos) {
      return st.get();
    }
  }
  return nullptr;
}

std::vector<SE3> trueStates(const SingleSessionProblem& prob) {
  std::vector<SE3> out;
  for (const auto& s : prob.yawKnots_trueStates()) {
    out.push_back(s.T_bodyImu_world);
  }
  return out;
}
} // namespace

// the knots' boundaries: one inside the 45 s gap (the gap spans 4 intervals of 10 s otherwise); the
// junction's Jacobians (numeric check of every store) with the knots away from 0, with the stiff
// and with the loop-stage prior
TEST(LoopBundle, BreakJunctionJacobians) {
  Options o;
  o.knotInit = 1e-3;
  o.gapAt = 55;
  o.gapBridge = false;
  o.gapExtraSec = 45.0;
  o.junction = true;
  auto P = build(o);
  auto& prob = *P->prob;
  ASSERT_NE(junctionStore(*P->opt), nullptr);
  const auto lengths = prob.yawKnotIntervalsSec();
  double longest = 0.0;
  for (const double l : lengths) {
    longest = std::max(longest, l);
  }
  std::cout << prob.numYawKnots() << " knots, longest interval " << longest << " s (gap 46 s)" << std::endl;
  EXPECT_GT(longest, 20.0); // (the boundaries inside the gap but one are gone)
  for (const bool loop : {false, true}) {
    prob.segmentJunctions_useLoopPrior(loop);
    std::string failures;
    bool saw = false;
    const bool ok = P->opt->verifyJacobians(1e-7, 1e-3, 1e-3, false, [&](const std::string& m) {
      if (m.find("SegmentJunction") != std::string::npos) {
        saw = true;
        std::cout << m;
      }
      if (m.find("FAILED") != std::string::npos) {
        failures += m;
      }
    });
    EXPECT_TRUE(ok) << failures;
    EXPECT_TRUE(saw);
  }
}

// the knots moved (variables changed to compensate): the junction's whitened error is the same;
// without the wrap it is not
TEST(LoopBundle, BreakJunctionGaugeNeutral) {
  Options o;
  o.gapAt = 55;
  o.gapBridge = false;
  o.gapExtraSec = 45.0;
  o.junction = true;
  o.perturb = 0.5;
  auto P = build(o);
  auto& prob = *P->prob;
  auto* st = junctionStore(*P->opt);
  ASSERT_NE(st, nullptr);
  prob.segmentJunctions_useLoopPrior(true); // (moderate whitening: the numbers are readable)
  // a start away from the reference
  prob.inertialPose(o.gapAt + 1).T_bodyImu_world.value =
      prob.inertialPose(o.gapAt + 1).T_bodyImu_world.value * SE3(SO3::rotZ(0.02), Vec3(0.3, -0.2, 0.1));
  Eigen::VectorXd e0(4), e1(4), e2(4);
  ASSERT_FALSE(st->unweightedError(0, e0));
  const Vec4 raw0 = prob.segmentJunction_error(0);
  prob.yawKnots_gaugeTest(3.4 / 60.0 * M_PI / 180.0);
  ASSERT_FALSE(st->unweightedError(0, e1));
  const Vec4 raw1 = prob.segmentJunction_error(0);
  std::cout << "junction whitened error " << e0.transpose() << " -> " << e1.transpose()
            << " with the knots moved; raw " << raw0.transpose() << " -> " << raw1.transpose() << std::endl;
  EXPECT_LT((e1 - e0).norm(), 1e-9 * (1.0 + e0.norm()));
  EXPECT_LT((raw1 - raw0).norm(), 1e-9);
  prob.yawKnots_setActive(false);
  ASSERT_FALSE(st->unweightedError(0, e2));
  std::cout << "  the same without the knots in the factor: " << e2.transpose() << std::endl;
  EXPECT_GT((e2 - e0).norm(), 1e-3);
  prob.yawKnots_setActive(true);
}

// the IMU-like factors of the two-segment tests (see the comment inside); knots off
void addImuLikeFactors(Problem& P, const Options& o) {
  auto& prob = *P.prob;
  auto& opt = *P.opt;
  // what the IMU gives each segment in VI-BA and this visual-only problem lacks (without it the scale
  // and the tilt of each segment are free and absorb any bridge at no cost): the tilt of every rig
  // (a pose prior on the rotation about the body x and z axes, body y being the vertical here) and the
  // distance between consecutive rigs of a segment (sd 1 cm), both at the truth (the move of the later
  // segment is a turn about the vertical and a shift: it keeps them). Not knot-neutral: knots off.
  prob.yawKnots_setActive(false);
  {
    Mat66 Htilt = Mat66::Identity() * 1e-8;
    Htilt(3, 3) = Htilt(5, 5) = 1.0 / (0.003 * 0.003);
    for (int i = 0; i < prob.numRigVariables(); i++) {
      prob.addPosePrior(i, P.truth[i], Htilt);
    }
    for (int i = 0; i + 1 < prob.numRigVariables(); i++) {
      if (i == o.gapAt) {
        continue;
      }
      const double d = (P.truth[i + 1].inverse().translation() - P.truth[i].inverse().translation()).norm();
      opt.addFactor(
          [d](const SE3& Ti, const SE3& Tj, Ref<Mat<1, 6>> Ji, Ref<Mat<1, 6>> Jj) -> Vec<1> {
            const double s = 1.0 / 0.01;
            const Mat33 Ri = Ti.so3().inverse().matrix(), Rj = Tj.so3().inverse().matrix();
            const Vec3 dp = -(Rj * Tj.translation()) + Ri * Ti.translation();
            const Vec3 u = dp.normalized();
            if (!small_thing::isNull(Ji)) {
              Ji.setZero();
              Ji.leftCols<3>() = s * u.transpose() * Ri; // (p_i -> p_i - R_i dt)
            }
            if (!small_thing::isNull(Jj)) {
              Jj.setZero();
              Jj.leftCols<3>() = -s * u.transpose() * Rj;
            }
            return Vec<1>(s * (dp.norm() - d));
          },
          prob.inertialPose(i).T_bodyImu_world,
          prob.inertialPose(i + 1).T_bodyImu_world);
      // the gyro: the relative rotation of consecutive rigs (sd 0.2 mrad), e = Log(R_j R_i^T E0^T)
      // with R = R_rig_world; left perturbations R -> Exp(w) R
      const SO3 E0 = P.truth[i + 1].so3() * P.truth[i].so3().inverse();
      opt.addFactor(
          [E0](const SE3& Ti, const SE3& Tj, Ref<Mat<3, 6>> Ji, Ref<Mat<3, 6>> Jj) -> Vec3 {
            const double s = 1.0 / 2e-4;
            const SO3 E = Tj.so3() * Ti.so3().inverse();
            const Vec3 e = (E * E0.inverse()).log();
            const Mat33 JlInv = SO3::leftJacobianInverse(e);
            if (!small_thing::isNull(Ji)) {
              Ji.setZero();
              Ji.rightCols<3>() = -s * JlInv * E.matrix();
            }
            if (!small_thing::isNull(Jj)) {
              Jj.setZero();
              Jj.rightCols<3>() = s * JlInv;
            }
            return s * e;
          },
          prob.inertialPose(i).T_bodyImu_world,
          prob.inertialPose(i + 1).T_bodyImu_world);
    }
    opt.unregisterAllVariables();
    prob.registerPointVariables();
    opt.registeredVariablesToEliminationRange();
    std::string failures;
    EXPECT_TRUE(opt.verifyJacobians(1e-7, 1e-3, 1e-3, false, [&](const std::string& m) {
      if (m.find("FAILED") != std::string::npos) {
        failures += m;
      }
    })) << failures;
  }
}

// Two segments: after rig 55 a 46 s gap, the rigs and points after it start 2.5 m / 1 deg away from
// the truth; a prior on the first rig only, IMU-like tilt and step-length priors (see below), drift
// knots off. Open-loop stage (direct solver, no
// bridge): the junction holds the relative pose of rigs 55 and 56 where it started. Loop stage: the
// junction's weak prior (10 m, 1 deg), a bridge 40 -> 80 asking for the relative pose after the
// open-loop stage plus (3, -2, 0.5) m and 1 deg (sd 0.1 m / 0.11 deg, Huber 1e9): the later segment
// moves, the bridge's residual goes to about 0, the junction takes the offset.
TEST(LoopBundle, BreakTwoSegments) {
  Options o;
  o.priors = true;
  o.priorRig0Only = true;
  o.perturb = 0.25;
  o.gapAt = 55;
  o.gapBridge = false;
  o.gapExtraSec = 45.0;
  o.junction = true;
  auto P = build(o);
  auto& prob = *P->prob;
  auto& opt = *P->opt;
  addImuLikeFactors(*P, o);
  ASSERT_EQ(prob.numSegmentJunctions(), 1);
  const Vec4 j0 = prob.segmentJunction_error(0);
  std::cout << "junction error at the start " << j0.transpose() << std::endl;
  EXPECT_LT(j0.norm(), 1e-12);
  // open-loop stage
  small_thing::Optimizer::Settings s1;
  s1.numThreads = 1;
  s1.solverType = small_thing::Optimizer::Solver_Direct;
  s1.maxNumIterations = 40;
  s1.log = nullptr;
  std::vector<double> costs1;
  s1.preStepCallback = [&](int) {
    prob.yawKnots_apply();
    costs1.push_back(opt.computeCost(false));
  };
  const auto sum1 = opt.optimize(s1);
  prob.yawKnots_apply();
  const Vec4 j1 = prob.segmentJunction_error(0);
  std::cout << "open-loop stage: cost " << sum1.initialCost << " -> " << sum1.finalCost << " in "
            << sum1.numIterations << " iterations; junction error " << j1.head<3>().transpose() << " m, "
            << j1[3] * 180.0 / M_PI << " deg" << std::endl;
  EXPECT_LT(j1.head<3>().norm(), 1e-4);
  EXPECT_LT(std::abs(j1[3]), 1e-6);
  for (size_t k = 1; k < costs1.size(); k++) {
    EXPECT_LE(costs1[k], costs1[k - 1] * (1.0 + 1e-12)) << "open loop, iteration " << k;
  }
  // loop stage
  const std::vector<SE3> after1 = trueStates(prob);
  const Vec3 offset(3.0, -2.0, 0.5);
  const double offsetPsi = 1.0 * M_PI / 180.0;
  LoopBridge br = makeBridge(after1, 40, 80, true, true, offset, offsetPsi);
  br.info *= 100.0;
  br.baroSd = 0.05;
  prob.addLoopBridge(40, 80, std::move(br));
  prob.loopBridgeStore()->loss().setSize(1e9);
  prob.segmentJunctions_useLoopPrior(true);
  opt.unregisterAllVariables();
  prob.registerPointVariables();
  opt.registeredVariablesToEliminationRange();
  printBridges(prob, "loop stage start");
  auto s2 = pcgSettings(prob);
  s2.maxNumIterations = 80;
  s2.pcgDesiredResidual = 1e-10;
  s2.pcgMaxIterations = 300;
  std::vector<double> costs2;
  s2.preStepCallback = [&](int) {
    prob.yawKnots_apply();
    prob.loopVirtual_sync();
    costs2.push_back(opt.computeCost(false));
  };
  const auto sum2 = opt.optimize(s2);
  prob.yawKnots_apply();
  printBridges(prob, "loop stage end");
  const auto st = prob.loopBridgeStore()->state(0);
  const Vec4 j2 = prob.segmentJunction_error(0);
  // where rig 80 went relative to rig 40 (in the frame of rig 40's heading after the open-loop stage)
  const std::vector<SE3> after2 = trueStates(prob);
  const Vec3 d1 = after1[80].inverse().translation() - after1[40].inverse().translation();
  const Vec3 d2 = after2[80].inverse().translation() - after2[40].inverse().translation();
  std::cout << "loop stage: cost " << sum2.initialCost << " -> " << sum2.finalCost << " in " << sum2.numIterations
            << " iterations; bridge e_xy " << st.eXY.transpose() << " m, yaw " << st.ePsi * 180.0 / M_PI
            << " deg, e_z " << st.eZ << " m; junction error " << j2.head<3>().transpose() << " m, "
            << j2[3] * 180.0 / M_PI << " deg; rig 80 - rig 40 moved by " << (d2 - d1).transpose() << " m"
            << std::endl;
  for (size_t k = 1; k < costs2.size(); k++) {
    EXPECT_LE(costs2[k], costs2[k - 1] * (1.0 + 1e-8)) << "loop stage, iteration " << k; // (inexact PCG steps near the end)
  }
  EXPECT_LT(st.eXY.norm(), 0.01);
  EXPECT_LT(std::abs(st.eZ), 0.01);
  EXPECT_LT(std::abs(st.ePsi), 0.02 * M_PI / 180.0);
  EXPECT_GT(j2.head<2>().norm(), 2.0); // (the junction took the offset)
  EXPECT_NEAR(j2[3], offsetPsi, 0.2 * M_PI / 180.0);
  EXPECT_GT((d2 - d1).norm(), 2.5);
}

// Loops + bridges + breaks together. Two segments as in BreakTwoSegments (the later one starts moved
// by 2.5 m / 1 deg, the junction holds that through the open-loop stage). Loop stage: the junction's
// weak prior (10 m, 1 deg), loop points seen from rigs before the break and 60 s later after it (at
// the truth, matrix-free), and a bridge 40 -> 80 at the truth (matrix-free): the loop points put the
// later segment back at the truth, the junction takes the move, the bridge agrees (residual about 0).
// The bridge covariance report (bridgeMarginalCovariances) on this problem: it runs with the loop
// store present (left out of H as every matrix-free store).
TEST(LoopBundle, BreakTwoSegmentsLoop) {
  Options o;
  o.priors = true;
  o.priorRig0Only = true;
  o.perturb = 0.25;
  o.gapAt = 55;
  o.gapBridge = false;
  o.gapExtraSec = 45.0;
  o.junction = true;
  o.gapLoop = true;
  auto P = build(o);
  auto& prob = *P->prob;
  auto& opt = *P->opt;
  addImuLikeFactors(*P, o);
  ASSERT_GE(P->pendingLoop.size(), 10u);
  // open-loop stage (no loop points, no bridge)
  small_thing::Optimizer::Settings s1;
  s1.numThreads = 1;
  s1.solverType = small_thing::Optimizer::Solver_Direct;
  s1.maxNumIterations = 40;
  s1.log = nullptr;
  s1.preStepCallback = [&](int) { prob.yawKnots_apply(); };
  opt.optimize(s1);
  prob.yawKnots_apply();
  const Vec4 j1 = prob.segmentJunction_error(0);
  EXPECT_LT(j1.head<3>().norm(), 1e-4);
  // where the open loop left the later segment: rig 80 against rig 40 vs the truth
  auto rel = [](const std::vector<SE3>& T, int a, int b) {
    const SE3 A = T[a].inverse(), B = T[b].inverse();
    const Vec3 ga = A.so3() * Vec3::UnitZ(), gb = B.so3() * Vec3::UnitZ(); // (body z: forward)
    const double ya = std::atan2(ga.y(), ga.x()), yb = std::atan2(gb.y(), gb.x());
    const Vec3 d = B.translation() - A.translation();
    const Vec2 f = Eigen::Rotation2Dd(-ya).toRotationMatrix() * d.head<2>();
    return Vec4(f.x(), f.y(), d.z(), std::remainder(yb - ya, 2.0 * M_PI));
  };
  const Vec4 relTruth = rel(P->truth, 40, 80);
  const Vec4 relOpen = rel(trueStates(prob), 40, 80);
  std::cout << "open loop: rig 80 against rig 40 off the truth by " << (relOpen - relTruth).head<3>().transpose()
            << " m, " << (relOpen - relTruth)[3] * 180.0 / M_PI << " deg" << std::endl;
  EXPECT_GT((relOpen - relTruth).head<2>().norm(), 2.0);
  // loop stage: loop points, the bridge (at the truth), the junction's weak prior
  const Mat22 sqrtH = Mat22::Identity() * 2.0;
  for (const auto& L : P->pendingLoop) {
    const int64_t lp = prob.loopPoint_addNew(L.X, L.host, true);
    for (const auto& [r, px] : L.v1) {
      prob.addLoopObservation(r, 0, lp, px, sqrtH, 0, L.pair);
    }
    for (const auto& [r, px] : L.v2) {
      prob.addLoopObservation(r, 0, lp, px, sqrtH, 1, L.pair);
    }
  }
  LoopBridge br = makeBridge(P->truth, 40, 80, true, true, Vec3::Zero(), 0.0);
  prob.addLoopBridge(40, 80, std::move(br));
  prob.loopBridgeStore()->loss().setSize(1e9);
  prob.segmentJunctions_useLoopPrior(true);
  opt.unregisterAllVariables();
  prob.registerPointVariables();
  opt.registeredVariablesToEliminationRange();
  // the covariance report with everything present
  {
    sensitivity::Options so;
    so.damping = 1e-14;
    so.maxRefinements = 10;
    std::string rep;
    const auto cov = bridgeMarginalCovariances(opt, *prob.loopBridgeStore(), so, &rep);
    ASSERT_EQ(cov.size(), 1u);
    const Vec4 sd = cov[0].cov.diagonal().cwiseSqrt();
    std::cout << "bridge covariance with loop points present (left out of H): sd " << sd.head<2>().transpose()
              << " m, " << sd[2] * 180.0 / M_PI << " deg, " << sd[3] << " m; errors " << cov[0].e.transpose()
              << "; estimated error " << cov[0].covError << "; " << rep << std::endl;
    EXPECT_TRUE(cov[0].ok);
    EXPECT_LT(cov[0].covError, 1e-6);
    EXPECT_GT(sd[0], 5.0); // (the junction's 10 m: the loop points are not in H)
  }
  printBridges(prob, "loop stage start");
  auto s2 = pcgSettings(prob);
  s2.maxNumIterations = 80;
  s2.pcgDesiredResidual = 1e-10;
  s2.pcgMaxIterations = 300;
  s2.preStepCallback = [&](int) {
    prob.yawKnots_apply();
    prob.loopVirtual_sync();
  };
  const auto sum2 = opt.optimize(s2);
  prob.yawKnots_apply();
  printBridges(prob, "loop stage end");
  const auto st = prob.loopBridgeStore()->state(0);
  const Vec4 j2 = prob.segmentJunction_error(0);
  const Vec4 relLoop = rel(trueStates(prob), 40, 80);
  std::cout << "loop stage: cost " << sum2.initialCost << " -> " << sum2.finalCost << " in " << sum2.numIterations
            << " iterations; rig 80 against rig 40 off the truth by " << (relLoop - relTruth).head<3>().transpose()
            << " m, " << (relLoop - relTruth)[3] * 180.0 / M_PI << " deg; junction error " << j2.head<3>().transpose()
            << " m, " << j2[3] * 180.0 / M_PI << " deg; bridge e_xy " << st.eXY.transpose() << " m, yaw "
            << st.ePsi * 180.0 / M_PI << " deg, e_z " << st.eZ << " m" << std::endl;
  // (the bridge is loose: GPS sd 1-1.4 m and 1.15 deg, baro 0.5 m; the loop points carry 0.3 px of
  // noise: the segment comes back from > 2 m to a few cm and ~0.2 deg, the bridge well inside its sds)
  EXPECT_LT((relLoop - relTruth).head<3>().norm(), 0.15);
  EXPECT_LT(std::abs((relLoop - relTruth)[3]), 0.4 * M_PI / 180.0);
  EXPECT_GT(j2.head<2>().norm(), 2.0); // (the junction took the move back)
  EXPECT_LT(st.eXY.norm(), 0.15);
  EXPECT_LT(std::abs(st.eZ), 0.1);
  EXPECT_LT(std::abs(st.ePsi), 0.4 * M_PI / 180.0);
}

// loopBridgeRawError (the pose graph's evaluation of a bridge) equals the store's raw errors when
// the knots are 0
TEST(LoopBundle, BridgeRawErrorFunction) {
  Options o;
  o.bridges = true;
  auto P = build(o);
  auto& prob = *P->prob;
  auto* store = prob.loopBridgeStore();
  ASSERT_GE(store->numCosts(), 3);
  for (int64_t i = 0; i < store->numCosts(); i++) {
    const auto& b = store->bridges()[i];
    const auto st = store->state(i);
    const Vec4 r = loopBridgeRawError(b, b.rigB->value, b.rigC->value);
    const Vec4 ref(st.eXY.x(), st.eXY.y(), st.ePsi, st.eZ);
    EXPECT_LT((r - ref).norm(), 1e-12) << b.label << ": " << r.transpose() << " vs " << ref.transpose();
  }
}
