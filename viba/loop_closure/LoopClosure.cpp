/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <viba/loop_closure/LoopClosure.h>

#include <viba/loop_closure/Bearing.h>

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace visual_inertial_ba::loop {

namespace {

// index of the element of the sorted vector nearest to t, within tol (-1: none)
int nearestWithin(const std::vector<int64_t>& sorted, int64_t t, int64_t tol) {
  const auto it = std::lower_bound(sorted.begin(), sorted.end(), t);
  int best = -1;
  int64_t bestDt = tol + 1;
  for (auto c : {it, it == sorted.begin() ? sorted.end() : std::prev(it)}) {
    if (c != sorted.end() && std::llabs(*c - t) < bestDt) {
      bestDt = std::llabs(*c - t);
      best = int(c - sorted.begin());
    }
  }
  return best;
}

} // namespace

std::vector<double> uniformKnotTimes(double lengthSec, double knotSec) {
  std::vector<double> t{0.0};
  if (!(knotSec > 0.0) || lengthSec <= 0.0) {
    t.push_back(std::max(lengthSec, 1e-3));
    return t;
  }
  double end = knotSec;
  while (lengthSec - end >= knotSec) {
    t.push_back(end);
    end += knotSec;
  }
  t.push_back(lengthSec);
  return t;
}

void correctedStates(
    const DriftCorrection& correction,
    const std::vector<KeyRig>& rigs,
    std::vector<SE3>& T_world_body,
    std::vector<double>& psi) {
  T_world_body.resize(rigs.size());
  psi.assign(rigs.size(), 0.0);
  if (correction.knots.empty()) {
    for (size_t i = 0; i < rigs.size(); i++) {
      T_world_body[i] = rigs[i].T_world_body;
    }
    return;
  }
  std::vector<Vec3> q;
  driftStates(correction, psi, q);
  for (size_t i = 0; i < rigs.size(); i++) {
    const SO3 R = SO3::rotZ(psi[i]) * rigs[i].T_world_body.so3();
    T_world_body[i] = SE3(R, q[i]);
  }
}

LoopClosureResult runLoopClosure(
    const std::vector<KeyRig>& rigs,
    const CamerasAtRig& cameras,
    const MatchSource& matchSource,
    const IntervalStatsFn& stats,
    const LoopClosureSettings& s,
    std::ostream* log) {
  LoopClosureResult res;
  auto say = [&](const std::string& msg) {
    if (log) {
      *log << "Loop closure: " << msg << std::endl;
    }
  };
  if (rigs.size() < 2) {
    res.message = "fewer than two key rigs";
    return res;
  }
  for (size_t i = 1; i < rigs.size(); i++) {
    if (rigs[i].timestampUs <= rigs[i - 1].timestampUs) {
      res.message = "key rigs not in time order";
      return res;
    }
  }
  const int nRigs = int(rigs.size());
  auto pos = [&](int i) -> Vec3 { return rigs[i].T_world_body.translation(); };

  // segment breaks and function edges on the key rigs
  std::map<int64_t, int> rigOfIndex;
  for (int i = 0; i < nRigs; i++) {
    rigOfIndex[rigs[i].rigIndex] = i;
  }
  struct Brk {
    int ia, id;
    Mat<4, 4> C; // covariance (x, y, z, psi)
    const SegmentBreakEdge* e;
  };
  std::vector<Brk> brks;
  for (const auto& b : s.breaks) {
    const auto ia = rigOfIndex.find(b.rigA), id = rigOfIndex.find(b.rigD);
    if (ia == rigOfIndex.end() || id == rigOfIndex.end() || id->second != ia->second + 1) {
      res.message = fmt::format(
          "segment break between rigs {} and {}: not two consecutive key rigs", b.rigA, b.rigD);
      return res;
    }
    const Mat<4, 4> I = b.sqrtInfo.transpose() * b.sqrtInfo;
    brks.push_back({ia->second, id->second, I.inverse(), &b});
  }
  struct Fed {
    int ia, ib;
    const PoseFunctionEdge* e;
  };
  std::vector<Fed> feds;
  for (const auto& f : s.functionEdges) {
    const auto ia = rigOfIndex.find(f.rigA), ib = rigOfIndex.find(f.rigB);
    if (ia == rigOfIndex.end() || ib == rigOfIndex.end() || ia->second == ib->second || !f.residual ||
        (f.dim != 1 && f.dim != 3)) {
      res.message = fmt::format("edge {}: key rigs {} / {} not found (or the same), or no residual", f.label, f.rigA, f.rigB);
      return res;
    }
    feds.push_back({ia->second, ib->second, &f});
  }
  // what the breaks between rigs a < b leave uncertain: horizontal position variance of b against a
  // (C_xx + C_yy + C_psipsi |p_b - p_kd|^2 per break) and heading variance
  auto acrossBreaks = [&](int a, int b, double& varH, double& varPsi) {
    varH = varPsi = 0.0;
    for (const auto& k : brks) {
      if (a <= k.ia && k.id <= b) {
        const double lever = (pos(b) - pos(k.id)).head<2>().squaredNorm();
        varH += k.C(0, 0) + k.C(1, 1) + k.C(3, 3) * lever;
        varPsi += k.C(3, 3);
      }
    }
  };
  for (const auto& k : brks) {
    say(fmt::format(
        "segment break: key rigs {} and {} ({:.1f} s apart), junction sd x {:.3f} m, y {:.3f} m, z {:.3f} m, "
        "heading {:.4f} deg: a junction edge in place of the odometry edge; candidates across it searched "
        "and gated with its uncertainty ({} sds)",
        rigs[k.ia].rigIndex,
        rigs[k.id].rigIndex,
        (rigs[k.id].timestampUs - rigs[k.ia].timestampUs) * 1e-6,
        std::sqrt(k.C(0, 0)),
        std::sqrt(k.C(1, 1)),
        std::sqrt(k.C(2, 2)),
        std::sqrt(k.C(3, 3)) * 180.0 / M_PI,
        s.breakGateSigmas));
  }

  // key rigs with images in the match source
  const std::vector<int64_t> srcTimes = matchSource.imageTimesUs();
  std::vector<int64_t> rigSrcTime(nRigs, -1);
  std::map<int64_t, int> srcTimeToRig;
  for (int i = 0; i < nRigs; i++) {
    const int k = nearestWithin(srcTimes, rigs[i].timestampUs, s.timeToleranceUs);
    if (k >= 0) {
      rigSrcTime[i] = srcTimes[k];
      srcTimeToRig[srcTimes[k]] = i;
    }
  }

  // 1. the grid of LC-KRs
  std::vector<int> grid;
  {
    const int64_t t0 = rigs.front().timestampUs, t1 = rigs.back().timestampUs;
    const int64_t spacing = std::llround(s.lckrSpacingSec * 1e6);
    std::vector<int64_t> matchable;
    std::vector<int> matchableRig;
    for (int i = 0; i < nRigs; i++) {
      if (rigSrcTime[i] >= 0) {
        matchable.push_back(rigs[i].timestampUs);
        matchableRig.push_back(i);
      }
    }
    // support of a key rig: the largest number of correspondences on one camera combination to an earlier
    // partner more than candidateMinGapSec before and within candidateRadiusM (--lc-grid-by-support)
    auto support = [&](int i) {
      size_t best = 0;
      for (const int64_t tA : matchSource.partnersBefore(rigSrcTime[i])) {
        const auto it = srcTimeToRig.find(tA);
        if (it == srcTimeToRig.end()) {
          continue;
        }
        const int a = it->second;
        if ((rigs[i].timestampUs - rigs[a].timestampUs) * 1e-6 <= s.candidateMinGapSec ||
            (pos(a) - pos(i)).norm() >= s.candidateRadiusM) {
          continue;
        }
        for (const ImageMatches& m : matchSource.matches(tA, rigSrcTime[i])) {
          best = std::max(best, m.pxA.size());
        }
      }
      return best;
    };
    for (int64_t t = t0; spacing > 0 && t <= t1; t += spacing) {
      int k = nearestWithin(matchable, t, spacing / 2);
      if (s.gridBySupport && k >= 0) {
        size_t bestSupport = support(matchableRig[k]);
        for (size_t j = 0; j < matchable.size(); j++) {
          if (matchable[j] < t - spacing / 2 || matchable[j] >= t + spacing / 2) {
            continue;
          }
          const size_t sj = support(matchableRig[j]);
          if (sj > bestSupport) {
            bestSupport = sj;
            k = int(j);
          }
        }
      }
      if (k >= 0 && (grid.empty() || grid.back() != matchableRig[k])) {
        grid.push_back(matchableRig[k]);
      }
    }
  }
  res.numGrid = int(grid.size());

  // verification of a candidate pair (rig a earlier than rig b)
  auto verify = [&](int a, int b, LoopPair& out) {
    const auto camsA = cameras(rigs[a].rigIndex), camsB = cameras(rigs[b].rigIndex);
    bool found = false;
    for (const ImageMatches& m : matchSource.matches(rigSrcTime[a], rigSrcTime[b])) {
      if (int(m.pxA.size()) < s.minMatches || m.camA < 0 || m.camB < 0 ||
          m.camA >= int(camsA.size()) || m.camB >= int(camsB.size()) ||
          camsA[m.camA].model == nullptr || camsB[m.camB].model == nullptr) {
        continue;
      }
      std::vector<Vec3> fA, fB;
      std::vector<Vec2> pxA, pxB;
      for (size_t k = 0; k < m.pxA.size(); k++) {
        Vec3 a, b;
        if (bearingFromPixel(*camsA[m.camA].model, m.pxA[k], a) &&
            bearingFromPixel(*camsB[m.camB].model, m.pxB[k], b)) {
          fA.push_back(a);
          fB.push_back(b);
          pxA.push_back(m.pxA[k]);
          pxB.push_back(m.pxB[k]);
        }
      }
      if (int(fA.size()) < s.minMatches) {
        continue;
      }
      // the relative rotation of the two cameras on the open-loop trajectory as the prior
      RansacSettings rs = s.ransac;
      rs.useRotationPrior = s.useRotationPrior;
      double varH = 0.0, varPsi = 0.0;
      acrossBreaks(a, b, varH, varPsi);
      rs.maxPriorAngleRad = s.maxRotationPriorDeg * M_PI / 180.0 + s.breakGateSigmas * std::sqrt(varPsi);
      const SE3 T_ba = camsB[m.camB].T_cam_body * rigs[b].T_world_body.inverse() *
          rigs[a].T_world_body * camsA[m.camA].T_cam_body.inverse();
      rs.rotationPrior = T_ba.so3().matrix();
      rs.useTranslationPrior = s.useRotationPrior && T_ba.translation().norm() > 1e-3;
      if (rs.useTranslationPrior) {
        rs.translationPrior = T_ba.translation().normalized();
      }
      const RansacResult r = ransacRelativePose(fA, fB, rs);
      if (!r.ok || int(r.inliers.size()) < s.minInliers ||
          (found && r.inliers.size() <= out.fA.size())) {
        continue;
      }
      found = true;
      out = LoopPair();
      out.camA = m.camA;
      out.camB = m.camB;
      out.pose = r.pose;
      out.medianParallaxRad = r.medianParallaxRad;
      out.directionValid = r.medianParallaxRad >= s.minParallaxDeg * M_PI / 180.0;
      out.sigmaRotationRad = r.sigmaRotationRad;
      out.sigmaDirectionRad = r.sigmaDirectionRad;
      for (const int k : r.inliers) {
        out.pxA.push_back(pxA[k]);
        out.pxB.push_back(pxB[k]);
        out.fA.push_back(fA[k]);
        out.fB.push_back(fB[k]);
      }
    }
    return found;
  };

  // candidates and verified pairs
  std::vector<std::pair<int, int>> pairRigs; // (a, b) rig indices
  int numAcross = 0;
  for (const int b : grid) {
    std::vector<std::pair<double, int>> cand;
    for (const int64_t tA : matchSource.partnersBefore(rigSrcTime[b])) {
      const auto it = srcTimeToRig.find(tA);
      if (it == srcTimeToRig.end()) {
        continue;
      }
      const int a = it->second;
      const double dist = (pos(a) - pos(b)).norm();
      double varH = 0.0, varPsi = 0.0;
      acrossBreaks(a, b, varH, varPsi);
      if ((rigs[b].timestampUs - rigs[a].timestampUs) * 1e-6 > s.candidateMinGapSec &&
          dist < s.candidateRadiusM + s.breakGateSigmas * std::sqrt(varH)) {
        // (across a break: nearest first by the distance in units of the radius it got)
        cand.emplace_back(dist * s.candidateRadiusM / (s.candidateRadiusM + s.breakGateSigmas * std::sqrt(varH)), a);
        numAcross += varH > 0.0;
      }
    }
    std::sort(cand.begin(), cand.end());
    res.numCandidates += int(cand.size());
    std::vector<int> accepted;
    for (const auto& [dist, a] : cand) {
      if (int(accepted.size()) >= s.maxPartners) {
        break;
      }
      bool tooClose = false;
      for (const int other : accepted) {
        tooClose |= std::llabs(rigs[other].timestampUs - rigs[a].timestampUs) * 1e-6 <
            s.partnerSeparationSec;
      }
      if (tooClose) {
        continue;
      }
      LoopPair p;
      if (verify(a, b, p)) {
        accepted.push_back(a);
        pairRigs.emplace_back(a, b);
        res.pairs.push_back(std::move(p));
      }
    }
  }
  res.numVerified = int(res.pairs.size());
  int verifiedAcross = 0;
  for (const auto& [a, b] : pairRigs) {
    double varH = 0.0, varPsi = 0.0;
    acrossBreaks(a, b, varH, varPsi);
    verifiedAcross += varH > 0.0;
  }
  say(fmt::format(
      "{} LC-KRs on the grid, {} pose-prior candidates, {} verified pairs{}",
      res.numGrid,
      res.numCandidates,
      res.numVerified,
      brks.empty() ? std::string()
                   : fmt::format(" ({} candidates and {} verified pairs across segment breaks)", numAcross, verifiedAcross)));
  if (res.pairs.empty()) {
    res.ok = true;
    res.message = "no verified loop pair";
    return res;
  }

  // nodes: the grid and the partners
  std::set<int> nodeSet(grid.begin(), grid.end());
  for (const auto& [a, b] : pairRigs) {
    nodeSet.insert(a);
    nodeSet.insert(b);
  }
  for (const auto& k : brks) { // (so that the edge ka -> kd is the junction alone)
    nodeSet.insert(k.ia);
    nodeSet.insert(k.id);
  }
  for (const auto& f : feds) {
    nodeSet.insert(f.ia);
    nodeSet.insert(f.ib);
  }
  res.nodeRig.assign(nodeSet.begin(), nodeSet.end());
  std::map<int, int> rigToNode;
  for (size_t n = 0; n < res.nodeRig.size(); n++) {
    const int i = res.nodeRig[n];
    rigToNode[i] = int(n);
    LcNode node;
    node.rigIndex = rigs[i].rigIndex;
    node.timestampUs = rigs[i].timestampUs;
    node.T_world_body = rigs[i].T_world_body;
    node.cameras = cameras(rigs[i].rigIndex);
    res.nodes.push_back(std::move(node));
  }
  for (size_t k = 0; k < res.pairs.size(); k++) {
    res.pairs[k].nodeA = rigToNode[pairRigs[k].first];
    res.pairs[k].nodeB = rigToNode[pairRigs[k].second];
  }
  const int nNodes = int(res.nodes.size());

  // odometry edges
  struct Odo {
    int i, j;
    OdometryNoiseModel::Sigmas sig;
    int brk = -1; // a segment break: the junction edge instead
  };
  std::vector<Odo> odo;
  for (int n = 0; n + 1 < nNodes; n++) {
    const int a = res.nodeRig[n], b = res.nodeRig[n + 1];
    int brk = -1;
    for (size_t k = 0; k < brks.size(); k++) {
      if (brks[k].ia == a && brks[k].id == b) {
        brk = int(k);
      }
    }
    if (brk >= 0) {
      odo.push_back({n, n + 1, OdometryNoiseModel::Sigmas{}, brk});
      continue;
    }
    double dist = 0.0;
    for (int r = a; r < b; r++) {
      dist += (pos(r + 1) - pos(r)).norm();
    }
    const double dt = (rigs[b].timestampUs - rigs[a].timestampUs) * 1e-6;
    // (without statistics: the reference quality of the model)
    const IntervalStats st = stats ? stats(rigs[a].timestampUs, rigs[b].timestampUs)
                                   : IntervalStats{s.odometry.refNumTracks, s.odometry.refTrackSec};
    odo.push_back({n, n + 1, s.odometry.sigmas(dt, dist, st)});
  }

  // the knot layout of the Knots variant
  KnotLayout layout;
  if (s.variant == PoseGraphVariant::Knots) {
    for (const auto& r : rigs) {
      layout.rigTimesUs.push_back(r.timestampUs);
      layout.rigPos.push_back(r.T_world_body.translation());
    }
    const double lengthSec = (rigs.back().timestampUs - rigs.front().timestampUs) * 1e-6;
    layout.knotTimeSec =
        s.knotTimesSec.size() >= 2 ? s.knotTimesSec : uniformKnotTimes(lengthSec, s.knotSec);
    layout.knotTimeSec.back() = std::max(layout.knotTimeSec.back(), lengthSec);
    // a segment break: knot boundaries at ka and kd, none between them, and that interval's knot
    // without the prior (the junction edge constrains the jump it carries)
    for (const auto& k : brks) {
      const double tA = (rigs[k.ia].timestampUs - rigs.front().timestampUs) * 1e-6;
      const double tD = (rigs[k.id].timestampUs - rigs.front().timestampUs) * 1e-6;
      auto& kt = layout.knotTimeSec;
      kt.erase(std::remove_if(kt.begin(), kt.end(), [&](double t) { return t > tA && t < tD; }), kt.end());
      for (const double t : {tA, tD}) {
        if (std::find(kt.begin(), kt.end(), t) == kt.end()) {
          kt.insert(std::upper_bound(kt.begin(), kt.end(), t), t);
        }
      }
    }
    for (const auto& k : brks) {
      const double tA = (rigs[k.ia].timestampUs - rigs.front().timestampUs) * 1e-6;
      const auto& kt = layout.knotTimeSec;
      layout.knotsWithoutPrior.push_back(int(std::find(kt.begin(), kt.end(), tA) - kt.begin()));
    }
    layout.nodeRig = res.nodeRig;
    layout.rateSigma = s.knotRateSigma;
    layout.velSigma = s.knotVelSigma;
  }
  auto makeGraph = [&]() {
    return s.variant == PoseGraphVariant::Knots ? std::make_unique<PoseGraph>(res.nodes, layout)
                                                : std::make_unique<PoseGraph>(res.nodes);
  };
  auto states = [&](const PoseGraph& g) {
    std::vector<Vec4> out;
    for (int n = 0; n < g.numNodes(); n++) {
      out.push_back(g.nodeState(n));
    }
    return out;
  };

  std::map<int, int> nodeOf; // rig -> node
  for (int n = 0; n < nNodes; n++) {
    nodeOf[res.nodeRig[n]] = n;
  }
  // the odometry (and junction) edges and the function edges
  auto addChain = [&](PoseGraph& g) {
    for (const auto& e : odo) {
      if (e.brk >= 0) {
        const auto& b = *brks[e.brk].e;
        g.addJunction(e.i, e.j, b.sqrtInfo, b.e0, b.yawA);
      } else {
        g.addOdometry(e.i, e.j, e.sig.yaw, e.sig.pos);
      }
    }
    for (const auto& f : feds) {
      g.addPoseFunctionEdge(nodeOf.at(f.ia), nodeOf.at(f.ib), f.e->dim, f.e->residual, f.e->huber);
    }
  };
  // the junctions' raw errors and the function edges' whitened norms on a graph's current states
  auto report = [&](const PoseGraph& g, const char* when) {
    for (const auto& k : brks) {
      const int i = nodeOf.at(k.ia), j = nodeOf.at(k.id);
      const JunctionEdgeFactor f(
          pos(k.id) - pos(k.ia), Mat<4, 4>::Identity(), k.e->e0, k.e->yawA);
      const Vec4 e = f(g.nodeState(i), g.nodeState(j), small_thing::NullRef(), small_thing::NullRef());
      const Vec4 w = k.e->sqrtInfo * e;
      say(fmt::format(
          "segment break {} -> {} [{}]: junction error x {:+.3f} m, y {:+.3f} m, z {:+.3f} m, heading "
          "{:+.4f} deg (whitened norm {:.3f})",
          rigs[k.ia].rigIndex, rigs[k.id].rigIndex, when, e[0], e[1], e[2], e[3] * 180.0 / M_PI, w.norm()));
    }
    for (const auto& f : feds) {
      const VecX r = f.e->residual(g.T_world_body(nodeOf.at(f.ia)), g.T_world_body(nodeOf.at(f.ib)));
      say(fmt::format("edge {} [{}]: whitened residual norm {:.4f}", f.e->label, when, r.norm()));
    }
  };

  // 2. stage 1
  auto g1 = makeGraph();
  addChain(*g1);
  report(*g1, "start");
  for (const auto& p : res.pairs) {
    const double kr = s.fitInflation * p.sigmaRotationRad, kd = s.fitInflation * p.sigmaDirectionRad;
    g1->addLoopEdge(
        p,
        std::sqrt(s.loopYawSigma * s.loopYawSigma + kr * kr),
        std::sqrt(s.loopDirSigma * s.loopDirSigma + kd * kd));
  }
  if (!g1->solve(s.gnc1, s.numThreads)) {
    res.message = "stage 1 failed";
    return res;
  }
  res.stage1 = states(*g1);
  int accepted1 = 0;
  for (int g = 0; g < g1->numGroups(); g++) {
    res.weights1.push_back(g1->groupWeight(g));
    accepted1 += g1->groupWeight(g) > 0.0;
  }
  say(fmt::format("stage 1: {} of {} pairs accepted", accepted1, res.pairs.size()));
  report(*g1, "after stage 1");
  std::vector<Vec4> finalStates = res.stage1;
  const PoseGraph* finalGraph = g1.get();

  // 3. stage 2
  std::unique_ptr<PoseGraph> g2;
  if (s.stage2) {
    g2 = makeGraph();
    if (s.variant == PoseGraphVariant::Knots) {
      g2->setStartKnots(g1->knots());
    } else {
      std::vector<double> yaw;
      std::vector<Vec3> p;
      for (const auto& x : res.stage1) {
        yaw.push_back(x[0]);
        p.push_back(x.tail<3>());
      }
      g2->setStart(yaw, p);
    }
    addChain(*g2);
    std::vector<int> pairOfGroup;
    res.weights2.assign(res.pairs.size(), -1.0);
    for (size_t k = 0; k < res.pairs.size(); k++) {
      if (res.weights1[k] <= 0.0) {
        continue;
      }
      LoopPair p = res.pairs[k];
      if (s.maxPointsPerPair > 0 && int(p.fA.size()) > s.maxPointsPerPair) {
        LoopPair sub = p;
        sub.pxA.clear();
        sub.pxB.clear();
        sub.fA.clear();
        sub.fB.clear();
        for (int m = 0; m < s.maxPointsPerPair; m++) {
          const size_t idx = size_t(m) * p.fA.size() / s.maxPointsPerPair;
          sub.pxA.push_back(p.pxA[idx]);
          sub.pxB.push_back(p.pxB[idx]);
          sub.fA.push_back(p.fA[idx]);
          sub.fB.push_back(p.fB[idx]);
        }
        p = std::move(sub);
      }
      if (g2->addLoopPoints(p, s.pixelSigma, s.huberPx) >= 0) {
        pairOfGroup.push_back(int(k));
      }
    }
    res.numPoints = g2->numPoints();
    if (!g2->solve(s.gnc2, s.numThreads)) {
      res.message = "stage 2 failed";
      return res;
    }
    res.stage2 = states(*g2);
    int accepted2 = 0;
    for (int g = 0; g < g2->numGroups(); g++) {
      res.weights2[pairOfGroup[g]] = g2->groupWeight(g);
      accepted2 += g2->groupWeight(g) > 0.0;
    }
    say(fmt::format(
        "stage 2: {} points, {} of {} pairs accepted", res.numPoints, accepted2, g2->numGroups()));
    report(*g2, "after stage 2");
    finalStates = res.stage2;
    finalGraph = g2.get();
  }

  // 4. the correction
  if (s.variant == PoseGraphVariant::Knots) {
    DriftCorrection& c = res.correction;
    c.path.active = true;
    c.path.shift = true;
    for (const auto& r : rigs) {
      c.path.timeSec.push_back((r.timestampUs - rigs.front().timestampUs) * 1e-6);
      c.path.refPos.push_back(r.T_world_body.translation());
    }
    c.path.knotTimeSec = layout.knotTimeSec;
    const VecX& k = finalGraph->knots();
    for (int n = 0; n + 3 < int(k.size()); n += 4) {
      c.knots.push_back(k.segment<4>(n));
    }
  } else {
    std::vector<int64_t> times;
    std::vector<Vec3> p;
    for (const auto& r : rigs) {
      times.push_back(r.timestampUs);
      p.push_back(r.T_world_body.translation());
    }
    std::vector<double> nodeYaw;
    std::vector<Vec3> nodePos;
    for (const auto& x : finalStates) {
      nodeYaw.push_back(x[0]);
      nodePos.push_back(x.tail<3>());
    }
    res.correction = fitDriftCorrection(times, p, res.nodeRig, nodeYaw, nodePos);
  }
  res.ok = true;
  return res;
}

} // namespace visual_inertial_ba::loop
